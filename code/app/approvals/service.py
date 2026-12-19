# Excerpt from Tamrat Damtew's private portfolio-agent repository (full source on request).
# © 2026 Tamrat Damtew. All rights reserved.

"""Human approval through Telegram: request -> Approve/Reject buttons -> handler.

    request("job_update", "Mark Acme as interviewing?", {...})
        -> row (pending) + Telegram message with two buttons
    Tamrat taps a button
        -> handle_update(): sender must be Tamrat; ONE atomic UPDATE decides
           (double taps and stale buttons can't decide twice)
        -> the message is edited to show the decision (buttons removed)
        -> the handler registered for that kind runs with approved=True/False

Nothing outward-facing or data-changing that came from an automated source (an
email, a web visitor) happens without this.
"""

import json
import secrets
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any

import anyio
import structlog
from sqlalchemy import update
from sqlalchemy.engine import Engine
from sqlmodel import Session, col

from app.models import Approval, utcnow
from app.notify.telegram import Button, TelegramClient, TelegramError
from app.telemetry import request_id_scope, set_attributes, suppressed, tracer

log = structlog.get_logger("app.approvals")

Handler = Callable[[Approval, bool], Awaitable[str | None]]  # returns an optional note

APPROVE, REJECT = "ok", "no"  # callback_data prefixes: "ok:<id>" / "no:<id>"


class Approvals:
    def __init__(self, engine: Engine, telegram: TelegramClient, ttl_hours: int) -> None:
        self.engine = engine
        self.telegram = telegram
        self.ttl = timedelta(hours=ttl_hours)
        self._handlers: dict[str, Handler] = {}

    def on(self, kind: str, handler: Handler) -> None:
        """Register what happens when an approval of this kind is decided."""
        self._handlers[kind] = handler

    # ---------- asking ----------

    async def request(self, kind: str, summary: str, payload: dict[str, Any]) -> Approval:
        if kind not in self._handlers:
            raise ValueError(f"no handler registered for approval kind {kind!r}")
        now = utcnow()
        approval = Approval(
            id=secrets.token_urlsafe(9),  # 12 chars, ~72 bits: unguessable
            kind=kind,
            summary=summary,
            payload_json=json.dumps(payload),
            created_at=now,
            expires_at=now + self.ttl,
        )
        await anyio.to_thread.run_sync(self._save, approval)
        with tracer.start_as_current_span(
            "approval.request",
            attributes={"approval.id": approval.id, "approval.kind": kind, "approval.buttons": 2},
        ):
            message_id = await self._send_request(summary, approval)
        approval.message_id = message_id
        await anyio.to_thread.run_sync(self._save, approval)
        log.info("approval_requested", approval_id=approval.id, kind=kind)
        return approval

    async def _send_request(self, summary: str, approval: Approval) -> int:
        return await self.telegram.send(
            f"Approval needed\n\n{summary}",
            [
                Button("✅ Approve", f"{APPROVE}:{approval.id}"),
                Button("❌ Reject", f"{REJECT}:{approval.id}"),
            ],
        )

    def _save(self, approval: Approval) -> None:
        with Session(self.engine) as s:
            s.merge(approval)
            s.commit()

    def get(self, approval_id: str) -> Approval | None:
        with Session(self.engine) as s:
            return s.get(Approval, approval_id)

    # ---------- deciding ----------

    def _decide(self, approval_id: str, approved: bool) -> bool:
        """ONE atomic UPDATE: only a pending, unexpired approval can be decided.
        Returns False if it was already decided, expired or unknown."""
        now = utcnow()
        stmt = (
            update(Approval)
            .where(
                col(Approval.id) == approval_id,
                col(Approval.status) == "pending",
                col(Approval.expires_at) > now,
            )
            .values(status="approved" if approved else "rejected", decided_at=now)
        )
        with Session(self.engine) as s:
            changed = s.exec(stmt).rowcount  # type: ignore[call-overload]
            s.commit()
        return changed == 1

    async def handle_update(self, update_: dict[str, Any]) -> None:
        """Dispatch one Telegram update. Anything not from Tamrat is ignored."""
        if callback := update_.get("callback_query"):
            await self._handle_button(callback)
        elif message := update_.get("message"):
            sender = (message.get("from") or {}).get("id")
            if sender != self.telegram.chat_id:
                log.warning("telegram_ignored", reason="message from unknown user", user_id=sender)
                return
            if (message.get("text") or "").strip() in ("/start", "/help"):
                await self.telegram.send(
                    "I'm your job-search agent. I'll send you approvals and updates here."
                )

    async def _handle_button(self, callback: dict[str, Any]) -> None:
        sender = (callback.get("from") or {}).get("id")
        callback_id = callback["id"]
        if sender != self.telegram.chat_id:
            log.warning("telegram_ignored", reason="button tap from unknown user", user_id=sender)
            set_attributes(telegram__sender_allowed=False)
            await self.telegram.answer_callback(callback_id, "Not allowed.")
            return
        action, _, approval_id = (callback.get("data") or "").partition(":")
        if action not in (APPROVE, REJECT) or not approval_id:
            await self.telegram.answer_callback(callback_id, "Unknown action.")
            return

        approved = action == APPROVE
        set_attributes(approval__id=approval_id, approval__decision=action)
        decided = await anyio.to_thread.run_sync(self._decide, approval_id, approved)
        approval = await anyio.to_thread.run_sync(self.get, approval_id)
        if not decided or approval is None:
            state = approval.status if approval else "unknown"
            if approval and state == "pending":  # still pending => it expired
                state = "expired"
            await self.telegram.answer_callback(callback_id, f"No change: this request is {state}.")
            return

        set_attributes(approval__kind=approval.kind)
        await self.telegram.answer_callback(callback_id, "Approved" if approved else "Rejected")
        log.info("approval_decided", approval_id=approval.id, kind=approval.kind, approved=approved)
        note = await self._run_handler(approval, approved)
        mark = "✅ Approved" if approved else "❌ Rejected"
        if approval.message_id:
            text = f"{mark}\n\n{approval.summary}" + (f"\n\n{note}" if note else "")
            try:
                await self.telegram.edit(approval.message_id, text)
            except TelegramError:
                log.warning("approval_message_edit_failed", approval_id=approval.id)

    async def _run_handler(self, approval: Approval, approved: bool) -> str | None:
        handler = self._handlers.get(approval.kind)
        if handler is None:
            log.error("approval_no_handler", kind=approval.kind)
            return "Recorded, but nothing is configured to act on it."
        try:
            return await handler(approval, approved)
        except Exception:
            # The decision is recorded either way; tell Tamrat the action failed.
            log.exception("approval_handler_failed", approval_id=approval.id, kind=approval.kind)
            return "⚠️ The decision was recorded, but carrying it out failed (see logs)."


async def poll_forever(approvals: Approvals) -> None:
    """Long-poll Telegram for updates until cancelled (at app shutdown).

    Only ONE poller may run per bot token: Telegram returns 409 Conflict to a second
    one, which is why this app has its own bot. Errors back off exponentially (1s,
    2s, 4s ... 60s) so a network outage doesn't become a tight retry loop.
    """
    offset: int | None = None
    delay = 1.0
    log.info("telegram_polling_started")
    while True:
        try:
            # Not traced: an idle long-poll every ~30 s would bury real traces.
            with suppressed():
                updates = await approvals.telegram.get_updates(offset)
            delay = 1.0
        except TelegramError as exc:
            log.warning("telegram_poll_failed", error=str(exc), retry_in_s=delay)
            await anyio.sleep(delay)
            delay = min(delay * 2, 60.0)
            continue
        for update_ in updates:
            offset = update_["update_id"] + 1  # acknowledge: never redelivered
            try:
                # A real event (e.g. Tamrat's tap): its own trace, covering the
                # decision and whatever it triggers (resuming the agent, etc.).
                with (
                    request_id_scope("telegram"),
                    tracer.start_as_current_span(
                        "telegram.update",
                        attributes={
                            "telegram.update_type": next(
                                (k for k in update_ if k != "update_id"), "unknown"
                            )
                        },
                    ),
                ):
                    await approvals.handle_update(update_)
            except Exception:  # one bad update must not stop the loop
                log.exception("telegram_update_failed", update_id=update_.get("update_id"))
