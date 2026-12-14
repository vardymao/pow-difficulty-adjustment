"""Controllers against the public update rules, with hand-computed targets."""

import math

import pytest

from powdaa.config import ASERT_HALFLIFE, BITCOIN_TARGET_TIMESPAN
from powdaa.rules import Asert, Bitcoin2016, Cw144, suitable_block_index


def test_bitcoin_timespan_is_2015_intervals_and_scales_difficulty():
    rule = Bitcoin2016()
    # Mean interval 1200s. Timestamp of block i is (i+1)*1200.
    # Timespan = time[2015] - time[0] = 2015 * 1200.
    t = 0.0
    for height in range(2016):
        assert rule.difficulty_for_next_block() == pytest.approx(1.0)
        t += 1200.0
        rule.observe_block(height, t, 1200.0, 1.0)
    expected = BITCOIN_TARGET_TIMESPAN / (2015 * 1200.0)
    assert rule.difficulty_for_next_block() == pytest.approx(expected)
    assert rule.clamp_events == 0
    assert rule.updates == 1


def test_bitcoin_does_not_retarget_inside_an_epoch():
    rule = Bitcoin2016()
    t = 0.0
    for height in range(2015):
        t += 600.0
        rule.observe_block(height, t, 600.0, 1.0)
    assert rule.difficulty_for_next_block() == 1.0
    assert rule.updates == 0


def test_bitcoin_clamp_limits_an_eightfold_slowdown_to_four():
    rule = Bitcoin2016()
    t = 0.0
    interval = 8 * 600.0
    for height in range(2016):
        t += interval
        rule.observe_block(height, t, interval, 1.0)
    # 2015 intervals of 8*600 exceed 4 * 2016 * 600, so the clamp binds.
    assert rule.clamp_events == 1
    assert rule.difficulty_for_next_block() == pytest.approx(0.25)


def test_bitcoin_second_epoch_uses_the_new_anchor():
    rule = Bitcoin2016()
    t = 0.0
    for height in range(2016):
        t += 600.0
        rule.observe_block(height, t, 600.0, 1.0)
    # On schedule, 2015 gaps of 600 against a 2016*600 target.
    first = rule.difficulty_for_next_block()
    assert first == pytest.approx(BITCOIN_TARGET_TIMESPAN / (2015 * 600.0))
    # A second epoch of exact 600s gaps. The anchor is time[2016], the tip
    # is time[4031], and the gap count is again 2015.
    for height in range(2016, 4032):
        t += 600.0
        rule.observe_block(height, t, 600.0, first)
    assert rule.difficulty_for_next_block() == pytest.approx(first * first)


def test_suitable_block_is_the_middle_when_timestamps_increase():
    times = [float(i) for i in range(20)]
    assert suitable_block_index(times, 12) == 11
    assert suitable_block_index(times, 12 - 144 + 144) == 11


def test_suitable_block_sorting_network_picks_the_median_timestamp():
    times = [0.0] * 13
    times[10], times[11], times[12] = 100.0, 50.0, 80.0
    # Median of 100, 50, 80 is 80, which sits at index 12.
    assert suitable_block_index(times, 12) == 12


def test_cw144_on_schedule_holds_difficulty():
    rule = Cw144()
    t = 0.0
    for height in range(147):
        difficulty = rule.difficulty_for_next_block()
        t += 600.0
        rule.observe_block(height, t, 600.0, difficulty)
    # First update happens when height 146 is observed, and a window of
    # on-schedule blocks at difficulty 1 projects difficulty 1.
    assert rule.difficulty_for_next_block() == pytest.approx(1.0)
    assert rule.updates == 1


def test_cw144_clamp_halves_difficulty_on_a_fourfold_slowdown():
    rule = Cw144()
    t = 0.0
    interval = 4 * 600.0
    for height in range(147):
        difficulty = rule.difficulty_for_next_block()
        assert difficulty == pytest.approx(1.0)
        t += interval
        rule.observe_block(height, t, interval, difficulty)
    # W = 144, clamped timespan = 288 * 600, next D = 144/288 = 1/2.
    assert rule.clamp_events == 1
    assert rule.difficulty_for_next_block() == pytest.approx(0.5)


def test_cw144_clamp_doubles_difficulty_on_a_fourfold_speedup():
    rule = Cw144()
    t = 0.0
    interval = 600.0 / 4.0
    for height in range(147):
        difficulty = rule.difficulty_for_next_block()
        t += interval
        rule.observe_block(height, t, interval, difficulty)
    assert rule.difficulty_for_next_block() == pytest.approx(2.0)


def test_asert_on_schedule_holds_the_target():
    rule = Asert()
    t = 0.0
    for height in range(50):
        assert rule.difficulty_for_next_block() == pytest.approx(1.0)
        t += 600.0
        rule.observe_block(height, t, 600.0, 1.0)
    assert rule.difficulty_for_next_block() == pytest.approx(1.0)


def test_asert_one_halflife_behind_schedule_halves_difficulty():
    rule = Asert()
    late = 600.0 + ASERT_HALFLIFE
    rule.observe_block(0, late, late, 1.0)
    assert rule.difficulty_for_next_block() == pytest.approx(0.5)


def test_asert_one_halflife_ahead_doubles_difficulty():
    rule = Asert()
    # Block 0's scheduled timestamp is tau. An extra minus one halflife
    # would be negative, so use a later block whose schedule is past one
    # halflife: height 288 is scheduled at 289 * 600 = 173400, and
    # 173400 - 172800 = 600.
    scheduled = 600.0 * (288 + 1)
    early = scheduled - ASERT_HALFLIFE
    t = 0.0
    for height in range(288):
        t += 600.0
        rule.observe_block(height, t, 600.0, rule.difficulty_for_next_block())
    # Replace the clock: observe height 288 at the early timestamp. The
    # absolute formula depends only on that timestamp and the height.
    rule.observe_block(288, early, early - t, 1.0)
    assert rule.difficulty_for_next_block() == pytest.approx(2.0)


def test_asert_per_block_ratio_matches_the_absolute_formula():
    rule = Asert()
    intervals = [100.0, 600.0, 2000.0, 600.0, 50.0]
    t = 0.0
    previous = rule.difficulty_for_next_block()
    for height, interval in enumerate(intervals):
        t += interval
        used = rule.difficulty_for_next_block()
        rule.observe_block(height, t, interval, used)
        updated = rule.difficulty_for_next_block()
        ratio = math.pow(2.0, (600.0 - interval) / ASERT_HALFLIFE)
        assert updated == pytest.approx(previous * ratio)
        previous = updated
