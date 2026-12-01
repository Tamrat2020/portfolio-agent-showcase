# Excerpt from Tamrat Damtew's private portfolio-agent repository (full source on request).
# © 2026 Tamrat Damtew. All rights reserved.

"""Per-visitor rate limiting and a cap on simultaneous model calls.

The public assistant has no login, so the visitor's IP address is the only key we
have. Limits are SLIDING windows (the last 10 minutes, the last 24 hours), so
there's no "reset at :00" moment for a script to exploit.

Memory is bounded: at most `max_visitors` IPs are tracked, least-recently-seen
evicted first. Without a cap, a flood of requests from many addresses (or spoofed
ones) would grow this dict until the server ran out of memory.

In-process, like the agent's busy-thread registry: correct for one uvicorn
worker. Several workers or servers would need a shared store (e.g. Redis).
"""

import time
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    seconds: int
    max_requests: int


@dataclass(frozen=True)
class Decision:
    allowed: bool
    retry_after_s: int = 0  # for the Retry-After header when refused
    # The TIGHTEST window after this request: how many are allowed in it, how many
    # are left, and when (seconds) its oldest request ages out and frees a slot.
    limit: int = 0
    remaining: int = 0
    reset_s: int = 0

    def headers(self) -> dict[str, str]:
        """Tell clients their quota on EVERY response (IETF RateLimit header
        fields), so a UI can show "7 left" before anyone hits a wall."""
        headers = {
            "RateLimit-Limit": str(self.limit),
            "RateLimit-Remaining": str(self.remaining),
            "RateLimit-Reset": str(self.reset_s),
        }
        if not self.allowed:
            headers["Retry-After"] = str(self.retry_after_s)
        return headers


def wait_text(seconds: int) -> str:
    """Human wording for a wait: '45 seconds', '4 minutes', '2 hours 5 minutes'."""
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    minutes = (seconds + 59) // 60
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    hours, minutes = divmod(minutes, 60)
    text = f"{hours} hour{'s' if hours != 1 else ''}"
    return f"{text} {minutes} minute{'s' if minutes != 1 else ''}" if minutes else text


class RateLimiter:
    def __init__(self, windows: list[Window], max_visitors: int = 10_000, clock=time.monotonic):
        self.windows = sorted(windows, key=lambda w: w.seconds)
        self.longest = self.windows[-1].seconds
        self.max_visitors = max_visitors
        self.clock = clock  # injectable, so tests don't have to sleep
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, key: str) -> Decision:
        """Record one request for `key` if it is within every window's limit."""
        now = self.clock()
        hits = self._hits.pop(key, None) or deque()
        while hits and hits[0] <= now - self.longest:  # forget what no window needs
            hits.popleft()

        for window in self.windows:
            in_window = [t for t in hits if t > now - window.seconds]
            if len(in_window) >= window.max_requests:
                # Allowed again once the oldest request in this window ages out.
                retry = max(1, int(in_window[0] + window.seconds - now) + 1)
                self._remember(key, hits)
                return Decision(False, retry, window.max_requests, 0, retry)

        hits.append(now)
        self._remember(key, hits)
        return self._quota(hits, now)

    def _quota(self, hits: deque[float], now: float) -> Decision:
        """Allowed; report the window with the fewest requests left."""
        tightest: tuple[int, int, int] | None = None  # (remaining, limit, reset_s)
        for window in self.windows:
            in_window = [t for t in hits if t > now - window.seconds]
            remaining = window.max_requests - len(in_window)
            reset = max(1, int(in_window[0] + window.seconds - now) + 1)
            if tightest is None or remaining < tightest[0]:
                tightest = (remaining, window.max_requests, reset)
        assert tightest is not None  # at least one window (constructor sorts them)
        remaining, limit, reset = tightest
        return Decision(True, 0, limit, remaining, reset)

    def _remember(self, key: str, hits: deque[float]) -> None:
        self._hits[key] = hits  # (re)inserted at the end = most recently seen
        while len(self._hits) > self.max_visitors:
            self._hits.popitem(last=False)  # evict the least recently seen visitor

    def tracked_visitors(self) -> int:
        return len(self._hits)
