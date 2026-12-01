# Excerpt from Tamrat Damtew's private portfolio-agent repository (full source on request).
# © 2026 Tamrat Damtew. All rights reserved.

"""OpenTelemetry tracing: one trace per request, across processes.

What is traced (when APP_OTEL_ENABLED=true):
  - every HTTP request (FastAPI), except /health and /ready
  - every outgoing HTTP call (httpx): each Claude API call, Telegram, Gmail
  - every SQL statement (statement text only, via trace_engine)
  - our own spans: MCP tool calls (continued INSIDE the MCP subprocess via the
    W3C traceparent in the MCP request's _meta), retrieval, Gmail checks,
    Telegram updates, automated agent runs
Spans go over OTLP/HTTP to a collector (Jaeger on the droplet, private).

Privacy: secrets live in some URLs (Telegram puts the bot token in the path;
transcript links carry their key in the path). RedactingExporter cleans every
span's name and attributes on the way out, and query strings are dropped
entirely. Tests scan exported spans for the secrets.

Log <-> trace: add_trace_context puts trace_id/span_id on every log line
written inside a span, so a log line leads straight to its trace.

Off by default (and in tests): the API is then a no-op and costs nothing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

from opentelemetry import context, propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import SpanKind, Status, StatusCode
from sqlalchemy import event
from sqlalchemy.engine import Engine

from app.config import Settings

tracer = trace.get_tracer("app")

# /bot123456:AAH...secret/sendMessage -> /bot<redacted>/sendMessage
TELEGRAM_TOKEN = re.compile(r"/bot[0-9]+:[A-Za-z0-9_-]+")
# /api/v1/transcript/download/<token> -> /api/v1/transcript/download/<secret>
TRANSCRIPT_TOKEN = re.compile(r"(/api/(?:v\d+/)?transcript/(?:requests|download)/)[A-Za-z0-9_-]+")
QUERY_KEYS = {"url.query", "http.query"}
URL_KEYS = {"url.full", "http.url", "http.target"}

_instrumented = False


def redact(value: str) -> str:
    value = TELEGRAM_TOKEN.sub("/bot<redacted>", value)
    return TRANSCRIPT_TOKEN.sub(r"\1<secret>", value)


def redact_attribute(key: str, value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if key in QUERY_KEYS:
        return "<redacted>"  # e.g. the Gmail search query
    if key in URL_KEYS and "?" in value:
        value = value.split("?", 1)[0] + "?<redacted>"
    return redact(value)


def _clean(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    return {key: redact_attribute(key, value) for key, value in (attributes or {}).items()}


class RedactingExporter(SpanExporter):
    """Wraps the real exporter: every finished span is rebuilt with cleaned name,
    attributes and event attributes, at the ONE point all spans pass through.

    (Cleaning when a span STARTS is not enough: instrumentations add attributes
    later, e.g. FastAPI's http.url. A test caught exactly that leak.)"""

    def __init__(self, inner: SpanExporter) -> None:
        self.inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self.inner.export([self._redacted(s) for s in spans])

    @staticmethod
    def _redacted(span: ReadableSpan) -> ReadableSpan:
        return ReadableSpan(
            name=redact(span.name),
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=_clean(span.attributes),
            events=[Event(e.name, _clean(e.attributes), e.timestamp) for e in span.events],
            links=span.links,
            kind=span.kind,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )

    def shutdown(self) -> None:
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.inner.force_flush(timeout_millis)


def build_provider(settings: Settings, service_name: str, exporter: SpanExporter) -> TracerProvider:
    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": settings.version,
            "deployment.environment.name": settings.env,
        }
    )
    # ParentBased: a child process (MCP) follows the caller's sampling decision.
    provider = TracerProvider(
        resource=resource, sampler=ParentBased(TraceIdRatioBased(settings.otel_sample_ratio))
    )
    # Batched, in a background thread: exporting never slows a request, and if
    # the collector is down spans are dropped (bounded queue), not retried forever.
    # Every span is redacted on its way out (RedactingExporter).
    provider.add_span_processor(BatchSpanProcessor(RedactingExporter(exporter)))
    return provider


def instrument_libraries(provider: TracerProvider) -> None:
    """Patch httpx process-wide (once). SQL is traced by trace_engine() below."""
    global _instrumented
    if _instrumented:
        return
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    HTTPXClientInstrumentor().instrument(tracer_provider=provider)
    _instrumented = True


# ---- SQL ----
# Our own ~20 lines instead of opentelemetry-instrumentation-sqlalchemy: that
# package supports SQLAlchemy < 2.1 and silently does NOTHING on 2.1 (found by a
# test). SQLAlchemy's cursor events are stable public API, and doing it here
# also guarantees only the statement text (with ? placeholders) is recorded,
# never parameter values (which hold job notes and requester details).

_SPAN_KEY = "_otel_span"


def trace_engine(engine: Engine) -> None:
    """A span per SQL statement, as a child of whatever span is current.
    Costs ~nothing while tracing is off (the global tracer is then a no-op)."""

    @event.listens_for(engine, "before_cursor_execute")
    def _before(_conn, _cursor, statement, _params, context, _many) -> None:  # type: ignore[no-untyped-def]
        # Only inside an existing trace: SQL outside any request or job (pool
        # setup PRAGMAs, idle bookkeeping) would otherwise be one trace each.
        if not trace.get_current_span().get_span_context().is_valid:
            return
        operation = statement.split(None, 1)[0].upper() if statement.strip() else "SQL"
        span = tracer.start_span(
            f"db {operation}",
            kind=SpanKind.CLIENT,
            attributes={
                "db.system.name": engine.dialect.name,
                "db.operation.name": operation,
                "db.query.text": statement[:2000],
            },
        )
        setattr(context, _SPAN_KEY, span)

    @event.listens_for(engine, "after_cursor_execute")
    def _after(_conn, _cursor, _statement, _params, context, _many) -> None:  # type: ignore[no-untyped-def]
        if span := getattr(context, _SPAN_KEY, None):
            span.end()

    @event.listens_for(engine, "handle_error")
    def _error(exception_context) -> None:  # type: ignore[no-untyped-def]
        ctx = exception_context.execution_context
        if ctx is not None and (span := getattr(ctx, _SPAN_KEY, None)):
            error = type(exception_context.original_exception).__name__
            span.set_status(Status(StatusCode.ERROR, error))
            span.end()


def setup_tracing(settings: Settings, service_name: str) -> TracerProvider | None:
    if not settings.otel_enabled:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    exporter = OTLPSpanExporter(endpoint=f"{settings.otel_endpoint}/v1/traces", timeout=5)
    provider = build_provider(settings, service_name, exporter)
    trace.set_tracer_provider(provider)
    instrument_libraries(provider)
    return provider


def instrument_app(app: Any, provider: TracerProvider) -> None:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    # Health checks run every 30 s (Docker): tracing them would bury real traffic.
    # exclude_spans: no child span per ASGI send/receive event (one per streamed
    # chunk for SSE replies) - pure noise next to the request span.
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
        excluded_urls="/health,/ready",
        exclude_spans=["receive", "send"],
    )


def suppressed() -> Any:
    """Context manager: no spans for calls inside (e.g. Telegram long-polling)."""
    from opentelemetry.instrumentation.utils import suppress_instrumentation

    return suppress_instrumentation()


# ---- trace context across the MCP stdio boundary ----


def inject_trace_context(carrier: MutableMapping[str, Any]) -> None:
    """Adds W3C `traceparent` (and `tracestate`) for the CURRENT span."""
    propagate.inject(carrier)


def extract_trace_context(carrier: Mapping[str, Any]) -> context.Context:
    # Only string values are considered; anything else from a client is ignored.
    clean = {k: v for k, v in carrier.items() if isinstance(v, str) and len(v) <= 512}
    return propagate.extract(clean)


# ---- logs <-> traces ----


def add_trace_context(_logger: Any, _method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """structlog processor: trace_id/span_id of the current span, if any."""
    ctx = trace.get_current_span().get_span_context()
    if ctx.is_valid:
        event_dict["trace_id"] = format(ctx.trace_id, "032x")
        event_dict["span_id"] = format(ctx.span_id, "016x")
    return event_dict
