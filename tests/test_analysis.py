"""Closed forms against direct iteration, not against a long Monte Carlo."""

import math

import pytest

from powdaa.analysis import (
    asert_alpha,
    asert_blocks_between,
    bitcoin_retarget_expectation,
    iterate_asert_mean,
    skeleton_settling_seconds,
)
from powdaa.config import ASERT_HALFLIFE


def test_asert_half_life_is_288_blocks():
    alpha = asert_alpha()
    assert ASERT_HALFLIFE / 600.0 == 288.0
    assert math.log(2.0) / alpha == pytest.approx(288.0)


def test_asert_ode_block_count_matches_the_discrete_skeleton():
    alpha = asert_alpha()
    y0 = math.log(4.0)
    y1 = math.log(1.2)
    closed = asert_blocks_between(y0, y1, alpha)
    path = iterate_asert_mean(y0, 5000, alpha)
    discrete = next(i for i, y in enumerate(path) if y <= y1)
    assert abs(discrete - closed) < 2.0


def test_bitcoin_inverse_gamma_expectation_for_the_factor_of_two_epoch():
    # k = 2015 intervals, mean 1200s, target timespan 2016*600.
    got = bitcoin_retarget_expectation(1.0, 2015, 1200.0)
    assert got == pytest.approx(2016.0 / (2.0 * 2014.0))


def test_skeleton_wall_clock_charges_the_conditional_mean_interval():
    alpha = asert_alpha()
    # y = 0 is already inside any positive band, so no time is charged.
    elapsed, steps = skeleton_settling_seconds(0.0, math.log(1.2), alpha, 600.0)
    assert elapsed == 0.0
    assert steps == 0
    elapsed, steps = skeleton_settling_seconds(math.log(4.0), math.log(1.2), alpha, 600.0)
    assert steps > 100
    # Every charged block is longer than the target and shorter than the
    # initial 4x mean, so the wall time sits strictly between those extremes.
    assert steps * 600.0 < elapsed < steps * 2400.0
