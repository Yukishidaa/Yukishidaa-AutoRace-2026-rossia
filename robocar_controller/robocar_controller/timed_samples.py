"""Small bounded buffer for sensor messages arriving before the ROS clock."""
from collections import deque


class TimedSamples:
    def __init__(self, capacity, timeout):
        self.items = deque(maxlen=capacity)
        self.timeout = timeout
        self.last = 0

    def clear(self):
        self.items.clear()
        self.last = 0

    def add(self, stamp, received, data):
        if stamp > self.last:
            self.items.append((stamp, received, data))

    def latest(self, now_ns, steady, *, consume=False):
        # Never extrapolate, restamp, or extend either freshness deadline.
        best = max((item for item in self.items
                    if self.last < item[0] <= now_ns
                    and now_ns - item[0] < self.timeout * 1e9
                    and steady - item[1] < self.timeout),
                   key=lambda item: item[0], default=None)
        if best is None:
            return None
        if consume:
            self.last = best[0]
            while self.items and self.items[0][0] <= self.last:
                self.items.popleft()
        return best[2]
