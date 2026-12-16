"""First-come admission to the batch slots among eligible requests."""
from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Set


class LongDecode:
    """Compare recent two- and three-way decode windows. Called under slot_cv.

    Measure the tokens from all slots over one clock interval. Prompt reads,
    changes of membership and stalls do not contribute partial windows.
    """

    MIN_PROMPT = 98304
    MAX_DELAY = 1.5
    FRESH = 120.0

    def __init__(self):
        self.active = {}
        self.prompts = {}
        self.waiting = 0
        self.samples = {2: deque(maxlen=3), 3: deque(maxlen=3)}
        self.delays = 0
        self.reset()

    def reset(self):
        self.start = self.last = None
        self.tokens = {}

    def arm(self, key, prompt):
        self.prompts[key] = prompt
        self.active.pop(key, None)
        self.reset()

    def leave(self, key):
        self.prompts.pop(key, None)
        if key in self.active:
            del self.active[key]
            self.reset()

    def observe(self, key, tokens, now):
        if key in self.prompts and key not in self.active:
            self.active[key] = self.prompts[key]
            self.reset()
        width = len(self.active)
        if (key not in self.active or width not in self.samples or width != len(self.prompts)
                or min(self.active.values()) < self.MIN_PROMPT):
            return
        if self.last is None or now - self.last > 0.5:
            self.start = self.last = now
            self.tokens = dict.fromkeys(self.active, 0)
            return
        self.last = now
        self.tokens[key] += tokens
        elapsed = now - self.start
        if elapsed >= 2.0:
            if min(self.tokens.values()) >= 16:
                self.samples[width].append((now, sum(self.tokens.values()) / elapsed,
                                            sum(self.active.values()) / width))
            # The final token is also the next window's time origin.
            self.start = now
            self.tokens = dict.fromkeys(self.active, 0)

    def recent(self, width, now):
        return [s for s in self.samples[width] if now - s[0] <= self.FRESH]

    def delay(self, prompt, now):
        if (prompt < self.MIN_PROMPT or len(self.active) != 2 or len(self.prompts) != 2
                or min(self.active.values()) < self.MIN_PROMPT
                or self.last is None or now - self.last > 0.5):
            return False
        mean = (sum(self.active.values()) + prompt) / 3
        pair, triple = ([rate for _, rate, size in self.recent(w, now)
                         if abs(size - mean) <= mean * 0.15] for w in (2, 3))
        # Require separate, consistently slow windows before delaying a new arrival.
        return min(len(pair), len(triple)) >= 2 and max(triple) < 0.85 * min(pair)

    def status(self, now):
        rates = {str(w): [round(rate, 1) for _, rate, _ in self.recent(w, now)] for w in self.samples}
        return {"min_prompt": self.MIN_PROMPT, "max_delay_s": self.MAX_DELAY,
                "delayed": self.delays, "waiting": self.waiting, "recent_decode_tps": rates}


class Waiter:
    __slots__ = ("ticket", "pinned_session")

    def __init__(self, ticket: int, pinned_session: str | None):
        self.ticket = ticket
        self.pinned_session = pinned_session


class RoomWaiter:
    """A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends")

    def __init__(self, arrival: int):
        self.arrival, self.ends = arrival, None


class AdmissionQueue:
    """The oldest eligible request takes the next free slot. All calls are made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()

    def join(self, pinned_session: str | None = None) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session)
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset()) -> bool:
        """Waiters pinned to a busy session keep their place without blocking free slots."""
        if not self.waiters:
            return True
        first = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions), None)
        return first is w

    def arrive(self) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals))

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: x.arrival)

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the oldest asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
