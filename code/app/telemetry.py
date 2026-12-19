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

Every span also carries (RequestIdProcessor + RedactingExporter):
  - app.request_id: the request id (X-Correlation-ID header, `correlation_id`
    in logs and error responses). Background work (Gmail checks, Telegram taps)
    gets its own, e.g. "gmail-3f2a...". Search Jaeger by tag app.request_id=...
  - app.component: which system the step belongs to (FastAPI, LangGraph, Claude
    API, MCP server, SQLite, Chroma, Embedding model, Telegram, Gmail API, ...),
    so a trace reads as a flow of systems, like an integration canvas.

Step details are SAFE by design: ids, statuses, counts, models, tokens and
timings. Free text (email bodies, notes, questions, job descriptions) is
recorded only as its length (safe_args).

Off by default (and in tests): the API is then a no-op and costs nothing.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

import structlog
from opentelemetry import context, propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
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
# Never exported: who the visitor is (the privacy page promises no IP or browser
# logging). Jaeger deletes the same keys from Caddy's spans (deploy/jaeger.yaml).
DROPPED_KEYS = frozenset(
    {
        "client.address",
        "client.port",
        "network.peer.address",
        "network.peer.port",
        "net.peer.ip",
        "net.peer.port",
        "http.client_ip",
        "http.user_agent",
        "user_agent.original",
    }
)
# Demo-only step payloads (the visitor's own messages and fictional data): kept
# in memory for the visitor's "Show how this ran" panel, never sent to Jaeger.
DEMO_PAYLOAD = "demo.payload."
URL_KEYS = {"url.full", "http.url", "http.target"}

REQUEST_ID = "app.request_id"
COMPONENT = "app.component"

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
    return {
        key: redact_attribute(key, value)
        for key, value in (attributes or {}).items()
        if key not in DROPPED_KEYS and not key.startswith(DEMO_PAYLOAD)
    }


# ---- which system a step belongs to ----

_URL_COMPONENTS = (
    ("api.anthropic.com", "Claude API"),
    ("api.telegram.org", "Telegram"),
    ("googleapis.com", "Gmail API"),
)
_NAME_COMPONENTS = (
    ("anthropic.", "Claude API"),
    ("checkpoint ", "LangGraph memory"),
    ("chroma.", "Chroma"),
    ("embedding.", "Embedding model"),
    ("rag.", "RAG"),
    ("ask.", "Ask service"),
    ("langgraph.", "LangGraph"),
    ("agent.", "LangGraph"),
    ("tool ", "Agent tool"),
    ("mcp.call_tool", "MCP client"),
    ("mcp.tool", "MCP server"),
    ("gmail.", "Gmail watcher"),
    ("telegram.", "Telegram"),
    ("approval.", "Approvals"),
    ("match.", "Job matching"),
    ("alert.", "Alerts"),
)


def component_of(name: str, attributes: Mapping[str, Any], kind: SpanKind) -> str:
    """The system a span belongs to, for reading a trace as a flow of systems."""
    if explicit := attributes.get(COMPONENT):
        return str(explicit)
    if attributes.get("db.system.name") == "sqlite":
        return "SQLite"
    url = str(attributes.get("url.full") or attributes.get("http.url") or "")
    for host, component in _URL_COMPONENTS:
        if host in url:
            return component
    for prefix, component in _NAME_COMPONENTS:
        if name.startswith(prefix):
            return component
    if kind == SpanKind.SERVER or attributes.get("http.route"):
        return "FastAPI"
    return "App"


# ---- request id on every span ----


class RequestIdProcessor(SpanProcessor):
    """Stamps the current request id on EVERY span when it starts, so clicking
    any step (a SQL statement, a Claude call, a tool) shows which request it
    belongs to. The id comes from structlog's context: bound by the HTTP
    middleware, by request_id_scope() for background work, and inside the MCP
    tool server from the caller's MCP _meta."""

    def on_start(self, span: Span, parent_context: context.Context | None = None) -> None:
        if cid := structlog.contextvars.get_contextvars().get("correlation_id"):
            span.set_attribute(REQUEST_ID, str(cid))

    def on_end(self, span: ReadableSpan) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# ---- recent traces kept in memory for the public demo's flow panel ----


class TraceCollector(SpanProcessor):
    """Keeps the finished spans of WATCHED traces in memory, so the demo can show
    a visitor how their own request ran (app/demo/flow.py). Only traces the demo
    registers are kept, each tied to the visitor's session (owner), bounded in
    number and size, and dropped with the session. Thread-safe: spans end on
    worker threads too (embedding, Chroma)."""

    def __init__(self, max_traces: int = 100, max_spans: int = 400) -> None:
        import threading
        from collections import OrderedDict

        self.max_traces, self.max_spans = max_traces, max_spans
        self._lock = threading.Lock()
        # trace_id -> (owner, spans); insertion order = age (oldest evicted first)
        self._traces: OrderedDict[int, tuple[str, list[ReadableSpan]]] = OrderedDict()

    def watch(self, trace_id: int, owner: str) -> None:
        with self._lock:
            if trace_id not in self._traces:
                self._traces[trace_id] = (owner, [])
            while len(self._traces) > self.max_traces:
                self._traces.popitem(last=False)

    def get(self, trace_id: int, owner: str) -> list[ReadableSpan] | None:
        """The trace's spans, only for its owner (anyone else gets None)."""
        with self._lock:
            entry = self._traces.get(trace_id)
            if entry is None or entry[0] != owner:
                return None
            return list(entry[1])

    def forget(self, owner: str) -> None:
        with self._lock:
            for trace_id in [t for t, (o, _) in self._traces.items() if o == owner]:
                del self._traces[trace_id]

    def on_start(self, span: Span, parent_context: context.Context | None = None) -> None:
        pass

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            entry = self._traces.get(span.context.trace_id)
            if entry is not None and len(entry[1]) < self.max_spans:
                entry[1].append(span)

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


collector = TraceCollector()


def current_trace_id() -> int | None:
    ctx = trace.get_current_span().get_span_context()
    return ctx.trace_id if ctx.is_valid and ctx.trace_flags.sampled else None


@contextmanager
def request_id_scope(prefix: str) -> Iterator[str]:
    """Give background work (no HTTP request) its own request id, e.g.
    "gmail-3f2a9c1b7d4e". Keeps an id that is already bound (an admin's
    POST /gmail/check is one request, start to finish)."""
    if existing := structlog.contextvars.get_contextvars().get("correlation_id"):
        yield str(existing)
        return
    cid = f"{prefix}-{uuid.uuid4().hex[:12]}"
    with structlog.contextvars.bound_contextvars(correlation_id=cid):
        yield cid


# ---- safe step details ----

SAFE_TEXT_ARGS = frozenset({"status", "posting_id", "mode"})
MAX_SAFE_TEXT = 100


def safe_value(key: str, value: Any) -> Any:
    """Numbers, booleans, enums and a few known-safe fields as they are; any
    other text only as its length (notes, emails, descriptions stay private)."""
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str) and key in SAFE_TEXT_ARGS:
        return value[:MAX_SAFE_TEXT]
    return f"<{len(str(value))} chars>"


def safe_args(args: Mapping[str, Any], prefix: str = "tool.args") -> dict[str, Any]:
    return {f"{prefix}.{k}": safe_value(k, v) for k, v in args.items() if v is not None}


def set_attributes(**attributes: Any) -> None:
    """Add details to the CURRENT step (no-op while tracing is off). Dots in
    keys are written as __ in Python: llm__model -> llm.model. None is skipped."""
    span = trace.get_current_span()
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key.replace("__", "."), value)


def ids(values: Sequence[Any], limit: int = 10) -> list[str]:
    """A short list of ids for an attribute (first `limit`)."""
    return [str(v) for v in list(values)[:limit]]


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
            attributes={
                **_clean(span.attributes),
                COMPONENT: component_of(span.name, span.attributes or {}, span.kind),
            },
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
    provider.add_span_processor(RequestIdProcessor())
    provider.add_span_processor(collector)  # keeps only traces the demo asks for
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
    database = engine.url.database or ""
    namespace = Path(database).name if database not in ("", ":memory:") else "in-memory"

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
                "db.namespace": namespace,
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


# ---- LangGraph checkpointer (conversation memory) ----

_CHECKPOINT_METHODS = (("aget_tuple", "load"), ("aput", "save"), ("aput_writes", "save writes"))


def trace_checkpointer(saver: Any, system: str, namespace: str) -> Any:
    """A span per checkpoint load/save: the agent's memory store shows up in the
    flow (agent.db, SQLite; the demo's is in memory). Wraps THIS instance's
    async methods only (no library code is patched), like propagate_correlation_id.
    Only inside an existing trace, like SQL."""
    for method, operation in _CHECKPOINT_METHODS:
        original = getattr(saver, method)

        async def wrapped(
            *args: Any, _original: Any = original, _op: str = operation, **kwargs: Any
        ) -> Any:
            if not trace.get_current_span().get_span_context().is_valid:
                return await _original(*args, **kwargs)
            with tracer.start_as_current_span(
                f"checkpoint {_op}",
                kind=SpanKind.CLIENT,
                attributes={
                    "db.system.name": system,
                    "db.namespace": namespace,
                    "db.operation.name": _op,
                },
            ) as span:
                result = await _original(*args, **kwargs)
                if _op == "load":
                    span.set_attribute("checkpoint.found", result is not None)
                return result

        setattr(saver, method, wrapped)
    return saver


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
