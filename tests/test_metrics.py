"""Metric definitions on synthetic chains, with hand-computed answers."""

import math

import numpy as np
import pytest

from powdaa.metrics import WindowSpec, evaluate, rolling_mean
from powdaa.simulate import Trace


def _trace(intervals, difficulty, hash_rate, clamps=0):
    intervals = np.asarray(intervals, dtype=float)
    times = np.cumsum(intervals)
    difficulty = np.asarray(difficulty, dtype=float)
    hash_rate = np.asarray(hash_rate, dtype=float)
    return Trace(
        time=times,
        interval=intervals,
        difficulty=difficulty,
        next_difficulty=np.concatenate([difficulty[1:], difficulty[-1:]]),
        hash_rate=hash_rate,
        clamp_events=clamps,
        updates=0,
    )


def test_rolling_mean_matches_a_direct_window():
    values = np.arange(10, dtype=float)
    got = rolling_mean(values, 4)
    direct = np.array([np.mean(values[i : i + 4]) for i in range(7)])
    assert got == pytest.approx(direct)


def test_recovery_time_on_a_deterministic_slow_then_fast_chain():
    slow, fast = 200, 400
    intervals = [2400.0] * slow + [600.0] * fast
    difficulty = [1.0] * slow + [0.25] * fast
    trace = _trace(intervals, difficulty, [0.25] * (slow + fast))
    spec = WindowSpec(
        eval_start=0.0,
        eval_end=float(np.sum(intervals)),
        tau=600.0,
        rolling=144,
        sustain=36,
        settle_blocks=144,
        epsilon=0.20,
        tail_seconds=10_000.0,
        kind="step",
        h_before=1.0,
        h_after=0.25,
    )
    metrics = evaluate(trace, spec)
    # The 144-block mean is 600 + 12.5*k where k is the number of slow
    # intervals still in the window. It enters ±20% at k = 9, i.e. when the
    # window ends at index 334, timestamp 561000.
    assert metrics["recovery_seconds"] == pytest.approx(561_000.0)
    assert metrics["recovery_censored"] == 0.0


def test_overshoot_measures_the_crossing_past_equilibrium():
    intervals = [600.0] * 20
    # Equilibrium for h = 0.25 is D = 0.25. The path touches 0.20.
    difficulty = [1.0, 0.5, 0.25, 0.20, 0.22] + [0.25] * 15
    trace = _trace(intervals, difficulty, [0.25] * 20)
    spec = WindowSpec(
        eval_start=0.0,
        eval_end=float(np.sum(intervals)),
        tau=600.0,
        rolling=5,
        sustain=2,
        settle_blocks=3,
        epsilon=0.20,
        tail_seconds=1000.0,
        kind="step",
        h_before=1.0,
        h_after=0.25,
    )
    metrics = evaluate(trace, spec)
    assert metrics["overshoot"] == pytest.approx((0.25 - 0.20) / 0.25)


def test_square_gap_is_one_when_difficulty_stays_at_one():
    # Equal number of blocks is not equal time, but the metric averages
    # intervals by block. Build equal counts on each side.
    intervals = [300.0] * 10 + [1200.0] * 10
    rates = [2.0] * 10 + [0.5] * 10
    trace = _trace(intervals, [1.0] * 20, rates)
    spec = WindowSpec(
        eval_start=0.0,
        eval_end=float(np.sum(intervals)),
        tau=600.0,
        rolling=5,
        sustain=2,
        settle_blocks=2,
        epsilon=0.20,
        tail_seconds=100.0,
        kind="square",
        h_before=1.0,
        h_after=1.0,
        square_high=2.0,
        square_low=0.5,
    )
    metrics = evaluate(trace, spec)
    open_loop = 600.0 / 0.5 - 600.0 / 2.0
    assert metrics["state_gap"] == pytest.approx(1200.0 - 300.0)
    assert metrics["state_gap_norm"] == pytest.approx(900.0 / open_loop)
    # D=1, h in {2, 0.5}: |log(D/h)| = log(2) on every block.
    assert metrics["tracking_rmse"] == pytest.approx(math.log(2.0))
