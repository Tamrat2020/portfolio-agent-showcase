# Excerpt from Tamrat Damtew's private portfolio-agent repository (full source on request).
# © 2026 Tamrat Damtew. All rights reserved.

"""Alerts for quick fixes: every ERROR-level log line pings Tamrat.

How it works:
  - alert_processor is a structlog processor. Any log line at level "error" (that
    includes log.exception) is queued as an alert. Hooking the logger instead of
    sprinkling alert calls means code added later is covered automatically.
  - A background task sends each alert to Telegram and, if configured, email.
    The message carries the event name, the exception TYPE, the correlation id
    and a trace link. It never contains the exception message or request data
    (they can hold user input or SQL); the correlation id finds those in the logs.
  - Throttled: one alert per event name per `cooldown`, and a global hourly cap.
    Suppressed repeats are counted and reported in the next alert, so an error
    storm sends a few messages, not hundreds.

Email is a SEPARATE send-only channel (SMTP), deliberately not Gmail: the Gmail
integration is read-only by design, and giving it send rights would widen what a
leaked token could do.

The alerter's own failures are logged at WARNING (never ERROR), so a broken
channel can't trigger alerts about itself in a loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import smtplib
import ssl
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from typing import Any

import anyio
import structlog
from opentelemetry.trace import SpanKind

from app.config import Settings
from app.telemetry import tracer

log = structlog.get_logger("app.alerts")

# Errors that already notify through their own, more specific message.
ALREADY_NOTIFIED = frozenset({"gmail_auth_failed"})


@dataclass(frozen=True)
class Alert:
    event: str
    error_type: str | None
    correlation_id: str | None
    trace_id: str | None
    logger: str | None
    at: datetime


class Alerter:
    def __init__(
        self,
        settings: Settings,
        telegram: Any = None,  # TelegramClient | None (only .send(text) is used)
        clock: Any = time.monotonic,
        max_queue: int = 100,
    ) -> None:
        self.settings = settings
        self.telegram = telegram
        self.clock = clock
        self.cooldown_s = settings.alert_cooldown_minutes * 60
        self.max_per_hour = settings.alert_max_per_hour
        self._queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=max_queue)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_sent: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}
        self._sent_times: list[float] = []

    @property
    def email_enabled(self) -> bool:
        s = self.settings
        return bool(s.alert_smtp_host and s.alert_email_to and s.alert_email_from)

    # ---- intake (any thread) ----

    def submit(self, alert: Alert) -> None:
        """Called from the logging pipeline, possibly from a worker thread."""
        if self._loop is None or self._loop.is_closed():
            return
        try:
            self._loop.call_soon_threadsafe(self._enqueue, alert)
        except RuntimeError:  # loop shutting down
            pass

    def _enqueue(self, alert: Alert) -> None:
        try:
            self._queue.put_nowait(alert)
        except asyncio.QueueFull:
            self._suppressed[alert.event] = self._suppressed.get(alert.event, 0) + 1

    # ---- throttling ----

    def should_send(self, event: str) -> bool:
        now = self.clock()
        self._sent_times = [t for t in self._sent_times if now - t < 3600]
        last = self._last_sent.get(event)
        if (last is not None and now - last < self.cooldown_s) or len(
            self._sent_times
        ) >= self.max_per_hour:
            self._suppressed[event] = self._suppressed.get(event, 0) + 1
            return False
        self._last_sent[event] = now
        self._sent_times.append(now)
        return True

    # ---- delivery ----

    def format(self, alert: Alert) -> tuple[str, str]:
        """(subject, body). Only safe fields: no exception message, no user data."""
        s = self.settings
        repeats = self._suppressed.pop(alert.event, 0)
        subject = f"[{s.env}] Error: {alert.event}"
        lines = [
            f"🚨 Error in Portfolio Agent ({s.env})",
            f"Event: {alert.event}",
        ]
        if alert.error_type:
            lines.append(f"Exception: {alert.error_type}")
        if alert.logger:
            lines.append(f"Where: {alert.logger}")
        lines.append(f"When: {alert.at:%Y-%m-%d %H:%M:%S} UTC")
        if alert.correlation_id:
            lines.append(f"Correlation ID: {alert.correlation_id}")
        if alert.trace_id:
            lines.append(f"Trace: {s.alert_trace_url}{alert.trace_id}")
            lines.append("(open the SSH tunnel to Jaeger first; see README > Deploy)")
        if repeats:
            lines.append(f"+ {repeats} similar alert(s) suppressed since the last one")
        lines.append("Search the logs by correlation ID for the full details.")
        return subject, "\n".join(lines)

    async def deliver(self, alert: Alert) -> list[str]:
        """Send on every channel; returns the channels that succeeded."""
        subject, body = self.format(alert)
        sent: list[str] = []
        if self.telegram is not None:
            try:
                await self.telegram.send(body)
                sent.append("telegram")
            except Exception as exc:  # noqa: BLE001 - never ERROR (would loop)
                log.warning("alert_telegram_failed", error=type(exc).__name__)
        if self.email_enabled:
            try:
                await anyio.to_thread.run_sync(self._send_email, subject, body)
                sent.append("email")
            except Exception as exc:  # noqa: BLE001
                log.warning("alert_email_failed", error=type(exc).__name__)
        # Success is logged too: an alert that silently went nowhere is
        # indistinguishable from one that was never raised.
        log.info("alert_sent", alert_event=alert.event, channels=sent)
        return sent

    def _send_email(self, subject: str, body: str) -> None:
        s = self.settings
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = s.alert_email_from
        msg["To"] = s.alert_email_to
        msg.set_content(body)
        context = ssl.create_default_context()  # verifies the server certificate
        with (
            tracer.start_as_current_span(
                "alert.email",
                kind=SpanKind.CLIENT,
                attributes={
                    "server.address": s.alert_smtp_host,
                    "server.port": s.alert_smtp_port,
                    "alert.channel": "email (SMTP, STARTTLS)",
                },
            ),
            smtplib.SMTP(s.alert_smtp_host, s.alert_smtp_port, timeout=15) as smtp,
        ):
            smtp.starttls(context=context)  # never send credentials in clear text
            if s.alert_smtp_user and s.alert_smtp_password:
                smtp.login(s.alert_smtp_user, s.alert_smtp_password.get_secret_value())
            smtp.send_message(msg)

    async def run(self) -> None:
        """Background task: deliver queued alerts until cancelled."""
        self._loop = self._loop or asyncio.get_running_loop()
        while True:
            alert = await self._queue.get()
            try:
                if self.should_send(alert.event):
                    await self.deliver(alert)
                else:
                    log.info("alert_suppressed", alert_event=alert.event)
            except Exception as exc:  # noqa: BLE001 - the worker must never die
                log.warning("alert_worker_error", error=type(exc).__name__)


# ---- the logging hook ----

_alerter: Alerter | None = None


def set_alerter(alerter: Alerter | None) -> None:
    global _alerter
    _alerter = alerter


def alert_processor(_logger: Any, method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """structlog processor: queue an alert for every error-level line."""
    if _alerter is None or method not in ("error", "exception", "critical"):
        return event_dict
    event = str(event_dict.get("event", "error"))
    if event in ALREADY_NOTIFIED or event_dict.get("no_alert"):
        return event_dict
    # Inside log.exception the active exception is still available here.
    exc_type = sys.exc_info()[0]
    _alerter.submit(
        Alert(
            event=event,
            error_type=exc_type.__name__ if exc_type else None,
            correlation_id=event_dict.get("correlation_id"),
            trace_id=event_dict.get("trace_id"),
            logger=getattr(_logger, "name", None) or event_dict.get("logger"),
            at=datetime.now(UTC),
        )
    )
    return event_dict


async def start_alert_worker(alerter: Alerter, stack: Any) -> None:
    """Start delivering, hook the logger, and undo both at shutdown (`stack` is
    the app's AsyncExitStack). The loop is captured BEFORE hooking the logger,
    so no alert submitted during startup is lost."""
    alerter._loop = asyncio.get_running_loop()
    task = asyncio.create_task(alerter.run(), name="alerts")
    set_alerter(alerter)

    async def stop() -> None:
        set_alerter(None)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    stack.push_async_callback(stop)


def start_alerts(settings: Settings, telegram: Any) -> Alerter | None:
    """An alerter if at least one channel exists (Telegram or email)."""
    alerter = Alerter(settings, telegram)
    if telegram is None and not alerter.email_enabled:
        log.info("alerts_disabled", reason="no Telegram and no SMTP configured")
        return None
    log.info("alerts_ready", telegram=telegram is not None, email=alerter.email_enabled)
    return alerter
