"""Three difficulty controllers.

Bitcoin 2016 and Bitcoin Cash cw-144 and ASERT are implemented from their
public specifications. Each class docstring states the deviations: real
arithmetic instead of 256-bit integer targets, no compact ``nBits`` rounding,
and no proof-of-work limit. Those omissions are small next to the effects
studied here (order-1 changes in hash rate) but they mean this is not a
bit-level reproduction of a client, and it is not a reproduction of the
security proofs that analyze these rules.
"""

from __future__ import annotations

import math

from powdaa.config import (
    ASERT_HALFLIFE,
    BITCOIN_INTERVAL,
    BITCOIN_TARGET_TIMESPAN,
    CW_TIMESPAN_MAX,
    CW_TIMESPAN_MIN,
)


class Controller:
    """Stateful map from observed blocks to the difficulty of the next block."""

    name = "base"

    def __init__(self) -> None:
        self.clamp_events = 0
        self.updates = 0

    def difficulty_for_next_block(self) -> float:
        raise NotImplementedError

    def observe_block(
        self,
        height: int,
        time: float,
        interval: float,
        difficulty_used: float,
    ) -> None:
        """Record a block that has just been mined and update the controller.

        ``height`` is 0-based. ``time`` is the block's timestamp in seconds
        from the start of the experiment. ``interval`` is ``time`` minus the
        previous timestamp (or zero at the origin). ``difficulty_used`` is the
        difficulty that was in force while the block was mined.
        """
        raise NotImplementedError


class Bitcoin2016(Controller):
    """Bitcoin mainnet retarget, from ``GetNextWorkRequired``.

    The public rule, followed here:

    - Difficulty is constant except when the height of the block about to be
      mined is a multiple of 2016.
    - The actual timespan is the timestamp difference between the last block
      of the finishing epoch and the block 2015 steps before it. That is 2015
      inter-block gaps, not 2016.
    - The timespan is compared with ``nPowTargetTimespan`` = 14 days
      = 2016 * 600 seconds, and clamped to the factor-of-four window
      ``[T/4, 4T]``.
    - The new target scales by ``actual / expected``. In difficulty, which is
      the reciprocal of the target, the update is
      ``D <- D * expected / clamped_actual``.

    Simplified: real division instead of integer division on a 256-bit target;
    no ``nBits`` compact encoding; no ``powLimit``; no testnet minimum
    difficulty and no testnet4/BIP94 special case. Mainnet uses the last
    block's target as the old target, which is what this class does.
    """

    name = "bitcoin"
    INTERVAL = BITCOIN_INTERVAL
    TARGET_TIMESPAN = float(BITCOIN_TARGET_TIMESPAN)

    def __init__(self) -> None:
        super().__init__()
        self.difficulty = 1.0
        self.times: list[float] = []

    def difficulty_for_next_block(self) -> float:
        return self.difficulty

    def observe_block(
        self,
        height: int,
        time: float,
        interval: float,
        difficulty_used: float,
    ) -> None:
        del interval, difficulty_used
        self.times.append(time)
        next_height = height + 1
        if next_height % self.INTERVAL != 0:
            return
        if height < self.INTERVAL - 1:
            return
        # pindexLast->nHeight - (interval - 1), with pindexLast = height.
        first = height - (self.INTERVAL - 1)
        actual = self.times[height] - self.times[first]
        lo = self.TARGET_TIMESPAN / 4.0
        hi = self.TARGET_TIMESPAN * 4.0
        if actual < lo or actual > hi:
            self.clamp_events += 1
        clamped = min(max(actual, lo), hi)
        self.updates += 1
        self.difficulty *= self.TARGET_TIMESPAN / clamped


def suitable_block_index(times: list[float], end: int) -> int:
    """Index of the median-timestamp block in ``[end-2, end-1, end]``.

    This is the three-comparator sorting network in the 13 November 2017
    Bitcoin Cash specification, not a library median. Comparisons are strict,
    so tied timestamps keep the order the network already has.
    """
    if end < 2:
        raise ValueError("suitable block requires three ancestors")
    chosen = [end - 2, end - 1, end]
    if times[chosen[0]] > times[chosen[2]]:
        chosen[0], chosen[2] = chosen[2], chosen[0]
    if times[chosen[0]] > times[chosen[1]]:
        chosen[0], chosen[1] = chosen[1], chosen[0]
    if times[chosen[1]] > times[chosen[2]]:
        chosen[1], chosen[2] = chosen[2], chosen[1]
    return chosen[1]


class Cw144(Controller):
    """Bitcoin Cash cw-144, the 13 November 2017 difficulty adjustment.

    For the block after ``B_n`` the specification does the following:

    1. ``B_last`` is the median timestamp among ``B_n, B_{n-1}, B_{n-2}``.
    2. ``B_first`` is the median timestamp among
       ``B_{n-144}, B_{n-145}, B_{n-146}``.
    3. The timespan is ``time(B_last) - time(B_first)``, clamped to
       ``[72 * 600, 288 * 600]`` seconds.
    4. Work ``W`` is the chainwork of ``B_last`` minus the chainwork of
       ``B_first`` (the work of the blocks strictly after ``B_first`` and up
       to ``B_last``).
    5. Projected work is ``W * 600 / timespan``, and the next target is the
       reciprocal of that projected work.

    With strictly increasing honest timestamps the median of each triple is
    the middle block, the window is exactly 144 blocks, and it lags the tip
    by one block. The median-of-three rule is still executed, so a
    non-monotonic triple selects a different block. The Monte Carlo itself
    feeds honest timestamps.

    Simplified: relative work of a block is its difficulty, not the exact
    Bitcoin block proof ``2^256 / (target + 1)``; real division instead of
    integer division; no maximum target. Until block ``n = 146`` exists there
    is no legal window, and difficulty stays at 1. On a live chain, cw-144
    activated on top of an existing history; that startup hold is a
    simulation boundary, not part of the consensus rule.
    """

    name = "cw144"

    def __init__(self, tau: float = 600.0) -> None:
        super().__init__()
        self.tau = tau
        self.times: list[float] = []
        self.diffs: list[float] = []
        self._next = 1.0
        self.inverted_windows = 0

    def difficulty_for_next_block(self) -> float:
        return self._next

    def observe_block(
        self,
        height: int,
        time: float,
        interval: float,
        difficulty_used: float,
    ) -> None:
        del interval
        self.times.append(time)
        self.diffs.append(difficulty_used)
        # Need B_{n-146}, so n >= 146.
        if height < 146:
            return
        last = suitable_block_index(self.times, height)
        first = suitable_block_index(self.times, height - 144)
        if last <= first:
            self.inverted_windows += 1
            return
        raw = self.times[last] - self.times[first]
        if raw < CW_TIMESPAN_MIN or raw > CW_TIMESPAN_MAX:
            self.clamp_events += 1
        timespan = min(max(raw, CW_TIMESPAN_MIN), CW_TIMESPAN_MAX)
        work = math.fsum(self.diffs[first + 1 : last + 1])
        self.updates += 1
        self._next = work * self.tau / timespan


class Asert(Controller):
    """Absolute exponential schedule, the ASERT formula, in real arithmetic.

    The 15 November 2020 aserti3-2d specification computes

        next_target = anchor_target * 2 ** (
            (time_delta - ideal_block_time * (height_delta + 1)) / halflife
        )

    with ``ideal_block_time = 600`` and mainnet ``halflife = 172800``.
    ``time_delta`` is the current block's timestamp minus the anchor parent's
    timestamp, and ``height_delta`` is the current height minus the anchor
    height. The value is the target of the block after the current one.
    One halflife behind schedule doubles the target (halves the difficulty);
    one halflife ahead halves the target.

    The anchor here is the experiment's time origin: anchor height 0, anchor
    parent time 0, anchor target 1. The per-block ratio does not depend on
    that choice. It is ``2**((interval - 600) / 172800)`` on the target.

    Simplified: the exponential is evaluated in floating point. Production
    aserti3-2d uses a fixed-point cubic approximation, integer division, and
    compact ``nBits``, anchored at a checkpoint block rather than at the
    origin of a simulation. There is no difficulty clamp in the formula.
    """

    name = "asert"
    HALFLIFE = ASERT_HALFLIFE

    def __init__(
        self,
        tau: float = 600.0,
        anchor_target: float = 1.0,
        anchor_parent_time: float = 0.0,
        anchor_height: int = 0,
    ) -> None:
        super().__init__()
        self.tau = tau
        self.anchor_target = anchor_target
        self.anchor_parent_time = anchor_parent_time
        self.anchor_height = anchor_height
        self._next = 1.0 / anchor_target

    def difficulty_for_next_block(self) -> float:
        return self._next

    def observe_block(
        self,
        height: int,
        time: float,
        interval: float,
        difficulty_used: float,
    ) -> None:
        del interval, difficulty_used
        height_delta = height - self.anchor_height
        time_delta = time - self.anchor_parent_time
        exponent = (time_delta - self.tau * (height_delta + 1)) / self.HALFLIFE
        theta = self.anchor_target * math.pow(2.0, exponent)
        self.updates += 1
        self._next = 1.0 / theta


def make_controller(name: str, tau: float = 600.0) -> Controller:
    if name == "bitcoin":
        return Bitcoin2016()
    if name == "cw144":
        return Cw144(tau=tau)
    if name == "asert":
        return Asert(tau=tau)
    raise KeyError(name)
