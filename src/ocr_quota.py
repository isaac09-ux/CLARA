"""Bounded admission and retry for Vertex throttling per OCR pass."""
from email.utils import parsedate_to_datetime
import math
import os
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


def _delay(error, attempt=0):
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    seconds = 1. if attempt == 0 else min(60., float(1 << attempt))
    if value:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                pass
    return max(1., seconds if math.isfinite(seconds) else 1.) + random.uniform(.05, .35)


def _env_float(name, default):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) and val > 0 else default
    except ValueError:
        return default


def _env_int(name, default):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(1, val)
    except ValueError:
        return default


class QuotaGate:
    """Share a cooldown across tracks. No sleep under a lock or on the normal path.

    Defaults (10s max wait, 2 attempts) keep short benchmarks fail-fast.
    Full-match runs set `CLARA_OCR_QUOTA_MAX_WAIT_S=65` and
    `CLARA_OCR_QUOTA_MAX_ATTEMPTS=4` to survive 60s Vertex RPM resets cleanly.
    """
    def __init__(self, *, max_wait_s=None, max_attempts=None):
        self.lock = threading.Lock()
        self.resume_at = 0.
        self.next_slot = 0.
        self.max_wait_s = (
            float(max_wait_s) if max_wait_s is not None
            else _env_float("CLARA_OCR_QUOTA_MAX_WAIT_S", 10.)
        )
        self.max_attempts = (
            max(1, int(max_attempts)) if max_attempts is not None
            else _env_int("CLARA_OCR_QUOTA_MAX_ATTEMPTS", 2)
        )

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
                if slot - started > self.max_wait_s:
                    bump("cooldown_skips")
                    raise RuntimeError("RESOURCE_EXHAUSTED: pausa de Vertex fuera del presupuesto")
            time.sleep(slot - now)
            bump("cooldown_worker_ms", round((slot - now)*1000))

    def call(self, invoke, stage, bump):
        for attempt in range(self.max_attempts):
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
                delay = _delay(exc, attempt=attempt)
                with self.lock:
                    self.resume_at = max(self.resume_at, time.monotonic() + delay)
                if attempt >= self.max_attempts - 1 or delay > self.max_wait_s:
                    raise
            else:
                if attempt:
                    bump("retry_recoveries")
                return result
            finally:
                # Concurrent worker time, not elapsed time for the whole run.
                bump(f"pass{stage}_worker_ms", round((time.monotonic() - started)*1000))
