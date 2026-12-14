"""Inhomogeneous Poisson block production under a difficulty controller."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from powdaa.rules import Controller
from powdaa.schedules import Schedule


@dataclass
class Trace:
    """One simulated chain.

    ``difficulty[i]`` was in force while block ``i`` was mined.
    ``next_difficulty[i]`` is the difficulty the controller assigned for the
    following block, at the moment block ``i`` was recorded.
    ``hash_rate[i]`` is the rate during the successful exponential draw.
    """

    time: np.ndarray
    interval: np.ndarray
    difficulty: np.ndarray
    next_difficulty: np.ndarray
    hash_rate: np.ndarray
    clamp_events: int
    updates: int

    def __len__(self) -> int:
        return int(self.time.shape[0])


def _draw_block(
    t: float,
    difficulty: float,
    tau: float,
    rng: np.random.Generator,
    schedule: Schedule,
) -> tuple[float, float]:
    """Advance to the next block. Returns ``(timestamp, hash rate used)``."""
    while True:
        rate = schedule.hash_rate(t)
        if rate <= 0 or difficulty <= 0:
            raise RuntimeError("non-positive difficulty or hash rate")
        mean = tau * difficulty / rate
        wait = float(rng.exponential(mean))
        if not math.isfinite(wait) or wait < 0:
            raise RuntimeError("exponential draw was not a finite waiting time")
        boundary = schedule.next_boundary(t)
        if boundary is not None and t + wait > boundary:
            # No block before the rate change. Memoryless restart.
            t = boundary
            continue
        return t + wait, rate


def simulate(
    controller: Controller,
    schedule: Schedule,
    tau: float,
    end_time: float,
    rng: np.random.Generator,
    max_blocks: int = 1_000_000,
    stop_blocks: int | None = None,
) -> Trace:
    """Mine until a block is completed at or after ``end_time``.

    The loop is the standard piecewise-constant thinning of a Poisson process:
    the instantaneous mean inter-block time is ``tau * difficulty / hash_rate``.
    ``stop_blocks``, when set, stops after that many blocks even if ``end_time``
    has not been reached. ``max_blocks`` is a safety limit and raises.
    """
    if end_time <= 0:
        raise ValueError("end_time must be positive")
    times: list[float] = []
    intervals: list[float] = []
    difficulties: list[float] = []
    next_diffs: list[float] = []
    rates: list[float] = []
    t = 0.0
    prev = 0.0
    height = 0
    while not times or times[-1] < end_time:
        if stop_blocks is not None and height >= stop_blocks:
            break
        if height >= max_blocks:
            raise RuntimeError(
                f"stopped at {max_blocks} blocks before time {end_time}"
            )
        difficulty = controller.difficulty_for_next_block()
        t_block, rate = _draw_block(t, difficulty, tau, rng, schedule)
        interval = t_block - prev
        controller.observe_block(height, t_block, interval, difficulty)
        times.append(t_block)
        intervals.append(interval)
        difficulties.append(difficulty)
        next_diffs.append(controller.difficulty_for_next_block())
        rates.append(rate)
        prev = t_block
        t = t_block
        height += 1
    return Trace(
        time=np.asarray(times, dtype=float),
        interval=np.asarray(intervals, dtype=float),
        difficulty=np.asarray(difficulties, dtype=float),
        next_difficulty=np.asarray(next_diffs, dtype=float),
        hash_rate=np.asarray(rates, dtype=float),
        clamp_events=int(controller.clamp_events),
        updates=int(controller.updates),
    )
