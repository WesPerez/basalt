"""Bounded detection of exact, short cycles inside a reasoning block."""
from collections import deque


class ThinkingCycle:
    """Check only short motifs, after at least 32 identical repeats."""

    def __init__(self, limit: int):
        self.window = max(512, limit * 2)
        self.ids = deque(maxlen=min(self.window, 16384))
        self.check_in = self.window

    def reset(self) -> None:
        self.ids.clear()
        self.check_in = self.window

    def feed(self, token: int) -> int:
        self.ids.append(token)
        self.check_in -= 1
        if self.check_in:
            return 0
        self.check_in = 32
        ids = list(self.ids)
        for period in range(2, 17):
            if ids[-1] == ids[-1 - period] and ids[-2] == ids[-2 - period] and ids[period:] == ids[:-period]:
                return period
        return 0
