"""Release RAM-only conversation snapshots under sustained pressure in an idle desktop service."""
from __future__ import annotations

from math import isfinite


class IdleCacheGuard:
    """Called by the host's idle loop with monotonic time and a fresh view of pending HTTP requests."""

    def __init__(self, entry):
        self.enabled = bool(entry.get("conversation-cache-mib") and
                            not entry.get("conversation-cache-disk-mib") and
                            not entry.get("conversation-cache-dir"))
        self.min_commit = entry.get("conversation-cache-min-commit-mib", 0)
        self.min_ram = entry.get("conversation-cache-min-free-mib", 0)
        self.low_since = None
        self.retry_after = 0.0

    def _idle(self, service, incoming):
        engine = service.engine
        facts = getattr(engine, "conversation", {}) or {}
        if (facts.get("bytes", 0) < 64 * 1024**2 or any(key.startswith("disk_") for key in facts)
                or service.loading or not service.loaded() or service.stopping.is_set()
                or getattr(engine, "asleep", False) or not hasattr(engine, "clear_cache")):
            return False
        # CACHE CLEAR also deletes disk snapshots. Check command-line overrides as well as the host config.
        spawn = getattr(engine, "spawn", None)
        if spawn and any(word.split("=", 1)[0] in ("--conversation-cache-dir", "--conversation-cache-disk-mib")
                         for word in spawn[1]):
            return False
        with service.status_lock:
            if service.live_reqs or service.status.get("busy") or service.status.get("queued") or service.waiting:
                return False
        return not incoming()

    def check(self, service, now, available_mib, incoming):
        """available_mib returns (physical, commit). Skip missing samples and reset the quiet period on work."""
        if not self.enabled or now < self.retry_after:
            return
        if not self._idle(service, incoming):
            self.low_since = None
            return
        ram, commit = available_mib()
        if (not all(x is not None and isfinite(x) and x > 0 for x in (ram, commit))
                or (ram >= self.min_ram and commit >= self.min_commit)):
            self.low_since = None
            return
        if self.low_since is None:
            self.low_since = now
        if now - self.low_since < 5:
            return
        self.low_since = None
        if not self._idle(service, incoming):
            return
        # A timed-out command may still be queued at the engine.
        self.retry_after = now + 60
        return service.engine.clear_cache(timeout=3)
