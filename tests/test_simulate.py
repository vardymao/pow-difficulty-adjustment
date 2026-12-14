"""Poisson loop: boundaries, reproducibility, and the sign of a hash-rate drop."""

import numpy as np
import pytest

from powdaa.rules import Bitcoin2016, make_controller
from powdaa.schedules import Constant, SquareWave, Step
from powdaa.simulate import simulate


class FixedMean:
    """Stand-in for Generator.exponential that returns the mean itself."""

    def exponential(self, scale):
        return float(scale)


def test_constant_rate_with_deterministic_waits_is_a_regular_clock():
    trace = simulate(
        Bitcoin2016(),
        Constant(1.0),
        tau=600.0,
        end_time=10 * 600.0,
        rng=FixedMean(),
    )
    assert len(trace) == 10
    assert trace.time[-1] == pytest.approx(6000.0)
    assert np.all(trace.interval == pytest.approx(600.0))


def test_memoryless_boundary_restarts_at_the_new_rate():
    # A wait of 600 from t=0 crosses the shock at t=100. The successful draw
    # is then exponential with mean tau * D / h_after = 2400, from t=100.
    trace = simulate(
        Bitcoin2016(),
        Step(shock_time=100.0, h_before=1.0, h_after=0.25),
        tau=600.0,
        end_time=2500.0,
        rng=FixedMean(),
        stop_blocks=1,
    )
    assert trace.time[0] == pytest.approx(2500.0)
    assert trace.hash_rate[0] == pytest.approx(0.25)
    assert trace.interval[0] == pytest.approx(2500.0)


def test_square_wave_uses_the_rate_of_the_half_period():
    schedule = SquareWave(period=1000.0, high=2.0, low=0.5)
    assert schedule.hash_rate(0.0) == 2.0
    assert schedule.hash_rate(500.0) == 0.5
    assert schedule.hash_rate(1000.0) == 2.0
    assert schedule.next_boundary(0.0) == pytest.approx(500.0)
    assert schedule.next_boundary(500.0) == pytest.approx(1000.0)


def test_same_seed_reproduces_the_trace():
    def once():
        return simulate(
            make_controller("asert"),
            Step(1000.0, 1.0, 2.0),
            tau=600.0,
            end_time=20_000.0,
            rng=np.random.default_rng(12345),
        )

    first, second = once(), once()
    assert np.array_equal(first.time, second.time)
    assert np.array_equal(first.difficulty, second.difficulty)


def test_a_hash_rate_drop_lengthens_blocks_before_bitcoin_can_retarget():
    trace = simulate(
        Bitcoin2016(),
        Constant(0.25),
        tau=600.0,
        end_time=1.0e12,
        rng=np.random.default_rng(7),
        stop_blocks=400,
    )
    # Difficulty is still 1 for the whole prefix: the first retarget is at
    # height 2016. Mean interval should sit near 2400s, far above 600s.
    assert np.all(trace.difficulty == pytest.approx(1.0))
    assert float(np.mean(trace.interval)) > 1800.0


def test_constant_hash_rate_mean_stays_near_the_target():
    trace = simulate(
        make_controller("cw144"),
        Constant(1.0),
        tau=600.0,
        end_time=1.0e12,
        rng=np.random.default_rng(11),
        stop_blocks=3000,
    )
    assert 520.0 < float(np.mean(trace.interval)) < 680.0
    assert np.all(np.diff(trace.time) > 0)
    assert np.all(trace.difficulty > 0)
