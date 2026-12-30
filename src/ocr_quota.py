"""Bounded admission and a single retry for Vertex throttling per OCR pass."""
from email.utils import parsedate_to_datetime
import math
import random
import re
import threading
import time


def throttled(error):
    for code in (getattr(error, "code", None), getattr(error, "status_code", None),
                 getattr(getattr(error, "response", None), "status_code", None)):
        if str(code).isdigit():
            return int(code) == 429
    return bool(re.search(r"\b(?:429|RESOURCE_EXHAUSTED|TOO MANY REQUESTS)\b", str(error), re.I))


def _delay(error):
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    seconds = 1.
    if value:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                pass
    return max(1., seconds if math.isfinite(seconds) else 1.) + random.uniform(.05, .35)


class QuotaGate:
    """Share a cooldown across tracks. No sleep under a lock or on the normal path."""
    def __init__(self):
        self.lock = threading.Lock()
        self.resume_at = 0.
        self.next_slot = 0.

    def _wait(self, bump):
        started = time.monotonic()
        while True:
            with self.lock:
                now = time.monotonic()
                slot = max(self.resume_at, self.next_slot)
                if slot <= now:
                    if self.resume_at and now < self.resume_at + 1.:
                        self.next_slot = now + .1
                    return
                if slot - started > 10.:
                    bump("cooldown_skips")
                    raise RuntimeError("RESOURCE_EXHAUSTED: pausa de Vertex fuera del presupuesto")
            time.sleep(slot - now)
            bump("cooldown_worker_ms", round((slot - now)*1000))

    def call(self, invoke, stage, bump):
        for attempt in range(2):
            self._wait(bump)
            if attempt:
                bump("retry_requests")
            bump("requests")
            bump(f"pass{stage}_requests")
            started = time.monotonic()
            try:
                result = invoke()
            except Exception as exc:
                if not throttled(exc):
                    raise
                bump("rate_limit_events")
                delay = _delay(exc)
                with self.lock:
                    self.resume_at = max(self.resume_at, time.monotonic() + delay)
                if attempt or delay > 10.:
                    raise
            else:
                if attempt:
                    bump("retry_recoveries")
                return result
            finally:
                # Concurrent worker time, not elapsed time for the whole run.
                bump(f"pass{stage}_worker_ms", round((time.monotonic() - started)*1000))
