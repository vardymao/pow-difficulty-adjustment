"""Piecewise-constant hash-rate schedules.

Hash rate is relative to the calibration where difficulty 1 produces mean
block time ``tau``. Boundaries are the instants at which the rate jumps.
The miner uses them to simulate an inhomogeneous Poisson process by the
memoryless property: if a candidate block would fall past a boundary, no
block is emitted and the clock restarts at the boundary with the new rate.
"""

from __future__ import annotations

import math


class Schedule:
    def hash_rate(self, t: float) -> float:
        raise NotImplementedError

    def next_boundary(self, t: float) -> float | None:
        """Smallest change-point strictly after ``t``, or None."""
        raise NotImplementedError


class Constant(Schedule):
    def __init__(self, hash_rate_value: float) -> None:
        if hash_rate_value <= 0:
            raise ValueError("hash rate must be positive")
        self._h = float(hash_rate_value)

    def hash_rate(self, t: float) -> float:
        del t
        return self._h

    def next_boundary(self, t: float) -> float | None:
        del t
        return None


class Step(Schedule):
    """Hold ``h_before`` until ``shock_time``, then hold ``h_after``."""

    def __init__(self, shock_time: float, h_before: float, h_after: float) -> None:
        if h_before <= 0 or h_after <= 0:
            raise ValueError("hash rate must be positive")
        if shock_time < 0:
            raise ValueError("shock time must be non-negative")
        self.shock_time = float(shock_time)
        self.h_before = float(h_before)
        self.h_after = float(h_after)

    def hash_rate(self, t: float) -> float:
        if t < self.shock_time:
            return self.h_before
        return self.h_after

    def next_boundary(self, t: float) -> float | None:
        if t < self.shock_time:
            return self.shock_time
        return None


class SquareWave(Schedule):
    """Alternate ``high`` and ``low`` every half period, starting with ``high``."""

    def __init__(self, period: float, high: float, low: float) -> None:
        if period <= 0 or high <= 0 or low <= 0:
            raise ValueError("period and hash rates must be positive")
        self.period = float(period)
        self.half = float(period) / 2.0
        self.high = float(high)
        self.low = float(low)

    def hash_rate(self, t: float) -> float:
        phase = int(math.floor(t / self.half))
        if phase % 2 == 0:
            return self.high
        return self.low

    def next_boundary(self, t: float) -> float | None:
        k = int(math.floor(t / self.half)) + 1
        return k * self.half
