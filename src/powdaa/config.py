"""Study parameters. Seeds and windows live here so the report and the code cannot drift."""

from __future__ import annotations

from dataclasses import dataclass


# Bitcoin mainnet: 2016 blocks, 14 days of 10-minute blocks.
BITCOIN_INTERVAL = 2016
BITCOIN_TARGET_TIMESPAN = 14 * 24 * 60 * 60  # 1_209_600 seconds

# Bitcoin Cash ASERT mainnet halflife (aserti3-2d): 2 days.
ASERT_HALFLIFE = 172_800.0

# Bitcoin Cash cw-144 timespan clamp, in seconds.
CW_TIMESPAN_MIN = 72 * 600
CW_TIMESPAN_MAX = 288 * 600

# Master seed. Child streams are numpy SeedSequence([seed, stream, ...]).
# stream 1: main Monte Carlo (scenario index, rule index, replication)
# stream 2: analytical checks
DEFAULT_SEED = 20261214


@dataclass(frozen=True)
class StudyConfig:
    """Numerical design of the Monte Carlo.

    Hash rate is normalized so that difficulty 1 and hash rate 1 produce
    mean inter-block time ``tau``. A step from 1 to ``drop_factor`` is a
    permanent change in participation, not a change of the target.
    """

    seed: int = DEFAULT_SEED
    tau: float = 600.0
    n_reps: int = 30
    shock_time: float = 4 * BITCOIN_INTERVAL * 600.0
    drop_factor: float = 0.25
    rise_factor: float = 4.0
    horizon_constant: float = 28 * 86_400.0
    horizon_drop: float = 84 * 86_400.0
    horizon_rise: float = 42 * 86_400.0
    square_high: float = 2.0
    square_low: float = 0.5
    square_periods: tuple[float, ...] = (4 * 86_400.0, 16 * 86_400.0)
    square_n_periods: int = 4
    square_skip_periods: int = 1
    rolling: int = 144
    sustain: int = 36
    settle_blocks: int = 144
    epsilon: float = 0.20
    tail_seconds: float = 14 * 86_400.0
    grid_step: float = 3600.0
    phase_bins: int = 32

    def stream(self, *parts: int) -> list[int]:
        return [self.seed, *parts]


RULE_ORDER: tuple[str, ...] = ("bitcoin", "cw144", "asert")

RULE_LABELS: dict[str, str] = {
    "bitcoin": "Bitcoin 2016",
    "cw144": "BCH cw-144",
    "asert": "BCH ASERT",
}
