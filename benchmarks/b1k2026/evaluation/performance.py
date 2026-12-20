"""Inclusive host-wall timing; no additional sim calls or GPU synchronization."""
from contextlib import contextmanager
import time


class RolloutPerformance:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.started = clock()
        self.totals = {}
        self.steps = 0
        self.milestones = {}

    @contextmanager
    def measure(self, name, *, first_as=None):
        start = self.clock()
        try:
            yield
        finally:
            elapsed = max(0., self.clock() - start)
            row = self.totals.setdefault(name, [0, 0.])
            if first_as is not None and not row[0]:
                self.totals[first_as] = [1, elapsed]
            row[0] += 1
            row[1] += elapsed

    def mark(self, name):
        self.milestones[name] = max(0., self.clock() - self.started)

    def snapshot(self):
        report = dict(schema="native-wall-time-v1",
            semantics="inclusive host wall times; overlapping scopes, no CUDA synchronization",
            batch_steps=self.steps, elapsed_wall_s=max(0., self.clock()-self.started),
            scopes={name: dict(calls=n, total_s=seconds, mean_ms=1000*seconds/n)
                    for name,(n,seconds) in sorted(self.totals.items())})
        if self.milestones:
            report["milestones_wall_s"] = dict(self.milestones)
        return report
