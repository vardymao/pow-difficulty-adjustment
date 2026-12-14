"""Closed-form checks for the three controllers.

The identities here are properties of the mining model and of the update
maps. They are not theorems from the cryptographic analyses of these rules.
The Monte Carlo is used only to see whether the simulator lands on the
identity it is supposed to implement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from powdaa.config import ASERT_HALFLIFE, BITCOIN_TARGET_TIMESPAN, StudyConfig
from powdaa.rules import Asert, Bitcoin2016, Cw144, make_controller
from powdaa.schedules import Constant
from powdaa.simulate import simulate


def asert_alpha(tau: float = 600.0, halflife: float = ASERT_HALFLIFE) -> float:
    """Linear gain of log-difficulty error, per block, at the ASERT halflife.

    If ``y = log(D/h)`` is small and the latest block time is exponential with
    mean ``tau * exp(y)``, the ASERT update satisfies

        E[y_next | y] = y + alpha * (1 - exp(y)),    alpha = tau * ln(2) / halflife.

    The derivative at 0 is ``1 - alpha``. The error therefore halves in
    ``ln(2) / alpha = halflife / tau`` blocks, which is 288 blocks, two days
    of target time, for the mainnet constants.
    """
    return tau * math.log(2.0) / halflife


def asert_blocks_between(y0: float, y1: float, alpha: float) -> float:
    """Continuous-time block count of the ASERT drift from ``y0`` down to ``y1``.

    The conditional-mean recursion is Euler's method with step 1 on the ODE
    ``dy/dn = alpha * (1 - exp(y))``. For ``y0 > y1 > 0`` the ODE takes

        n = (1 / alpha) * log( (1 - exp(-y0)) / (1 - exp(-y1)) )

    blocks. The discrete recursion differs from this integral by a fraction of
    a block when ``alpha`` is a few thousandths.
    """
    if not (y0 > y1 > 0):
        raise ValueError("requires y0 > y1 > 0")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    return (1.0 / alpha) * math.log((1.0 - math.exp(-y0)) / (1.0 - math.exp(-y1)))


def iterate_asert_mean(y0: float, steps: int, alpha: float) -> np.ndarray:
    """Deterministic skeleton ``y <- y + alpha * (1 - exp(y))``."""
    y = float(y0)
    out = np.empty(steps, dtype=float)
    for i in range(steps):
        out[i] = y
        y = y + alpha * (1.0 - math.exp(y))
    return out


def bitcoin_retarget_expectation(
    old_difficulty: float,
    n_intervals: int,
    mean_interval: float,
    target_timespan: float = float(BITCOIN_TARGET_TIMESPAN),
) -> float:
    """Expected difficulty after one unclamped Bitcoin retarget.

    The timespan is the sum of ``n_intervals`` i.i.d. exponential random
    variables with mean ``mean_interval``, i.e. Gamma(shape=n_intervals,
    scale=mean_interval). For shape ``k > 1``, ``E[1/S] = 1/((k-1) E[S]/k)``
    ``= 1/((k-1) * mean_interval)``. The update multiplies difficulty by
    ``target_timespan / S``, so

        E[D_new] = old_difficulty * target_timespan / ((k - 1) * mean_interval).

    Bitcoin uses ``k = 2015`` intervals and a target timespan of ``2016 * 600``.
    The factor ``k / (k - 1)`` is the Jensen bias from inverting a random
    timespan. The clamp is assumed not to bind; otherwise the identity is for
    a censored Gamma and this function does not apply.
    """
    if n_intervals < 2:
        raise ValueError("need at least two intervals")
    if mean_interval <= 0 or old_difficulty <= 0:
        raise ValueError("difficulty and mean interval must be positive")
    return old_difficulty * target_timespan / ((n_intervals - 1) * mean_interval)


def bitcoin_expected_timespan(n_intervals: int, mean_interval: float) -> float:
    return n_intervals * mean_interval


@dataclass
class AnalyticalResult:
    rows: list[dict[str, float | str]]
    asert_block: np.ndarray
    asert_mean_y: np.ndarray
    asert_q25: np.ndarray
    asert_q75: np.ndarray
    asert_skeleton: np.ndarray
    bitcoin_difficulties: np.ndarray
    cold_height: np.ndarray
    cold_median_difficulty: dict[str, np.ndarray]


def _record(
    rows: list[dict[str, float | str]],
    name: str,
    predicted: float,
    estimate: float,
    se: float,
    n: int,
) -> None:
    rows.append(
        {
            "check": name,
            "predicted": predicted,
            "estimate": estimate,
            "se": se,
            "abs_error": abs(estimate - predicted),
            "n": n,
        }
    )


def run_analytical(cfg: StudyConfig, rng_factory) -> AnalyticalResult:
    """Monte Carlo checks. ``rng_factory(parts...)`` returns a Generator."""
    rows: list[dict[str, float | str]] = []
    tau = cfg.tau

    # --- Bitcoin, factor-of-two epoch, clamp does not bind ---
    # h = 1/2, D = 1, so each of the 2015 intervals has mean 2 * tau.
    n_reps_btc = max(20, cfg.n_reps)
    timespans = []
    difficulties = []
    for rep in range(n_reps_btc):
        controller = Bitcoin2016()
        trace = simulate(
            controller,
            Constant(0.5),
            tau,
            end_time=1.0e12,
            rng=rng_factory(2, 1, rep),
            stop_blocks=2017,
        )
        # First retarget is consumed by block 2016. The timespan is
        # time[2015] - time[0], and block 2016 is mined at the new difficulty.
        if len(trace) <= 2016:
            raise RuntimeError("Bitcoin analytical run did not reach the retarget")
        timespans.append(float(trace.time[2015] - trace.time[0]))
        difficulties.append(float(trace.difficulty[2016]))
    ts = np.asarray(timespans)
    ds = np.asarray(difficulties)
    ts_hat = float(np.mean(ts))
    d_hat = float(np.mean(ds))
    ts_se = float(np.std(ts, ddof=1) / math.sqrt(len(ts)))
    d_se = float(np.std(ds, ddof=1) / math.sqrt(len(ds)))
    ts_pred = bitcoin_expected_timespan(2015, 2.0 * tau)
    d_pred = bitcoin_retarget_expectation(1.0, 2015, 2.0 * tau)
    _record(rows, "bitcoin_timespan", ts_pred, ts_hat, ts_se, len(ts))
    _record(rows, "bitcoin_difficulty", d_pred, d_hat, d_se, len(ds))
    if abs(ts_hat - ts_pred) / ts_pred > 0.02:
        raise RuntimeError(
            f"Bitcoin timespan check failed: estimate {ts_hat} vs {ts_pred}"
        )

    # --- ASERT one-step identity and the mean path at a 25% hash-rate rise ---
    alpha = asert_alpha(tau)
    rows.append(
        {
            "check": "asert_linear_half_life_blocks",
            "predicted": ASERT_HALFLIFE / tau,
            "estimate": math.log(2.0) / alpha,
            "se": 0.0,
            "abs_error": 0.0,
            "n": 0,
        }
    )
    h_asert = 1.25
    y0 = math.log(1.0 / h_asert)  # D starts at 1
    n_blocks = 600
    n_reps_asert = max(20, cfg.n_reps)
    y_paths = np.empty((n_reps_asert, n_blocks), dtype=float)
    residuals = []
    for rep in range(n_reps_asert):
        controller = Asert(tau=tau)
        # End time long enough for 600 blocks even if they are somewhat fast.
        trace = simulate(
            controller,
            Constant(h_asert),
            tau,
            end_time=1.0e12,
            rng=rng_factory(2, 2, rep),
            stop_blocks=n_blocks,
        )
        if len(trace) < n_blocks:
            raise RuntimeError("ASERT analytical run produced too few blocks")
        difficulty = trace.difficulty[:n_blocks]
        y = np.log(difficulty / h_asert)
        y_paths[rep] = y
        # One-step residual against the conditional expectation. The next
        # difficulty is stored at the block that caused the update.
        y_next = np.log(trace.next_difficulty[: n_blocks - 1] / h_asert)
        predicted = y[:-1] + alpha * (1.0 - np.exp(y[:-1]))
        residuals.append(y_next - predicted)
    resid = np.concatenate(residuals)
    resid_mean = float(np.mean(resid))
    resid_se = float(np.std(resid, ddof=1) / math.sqrt(len(resid)))
    _record(rows, "asert_one_step_residual", 0.0, resid_mean, resid_se, len(resid))
    if abs(resid_mean) > 0.01:
        raise RuntimeError(f"ASERT one-step residual mean is {resid_mean}")

    mean_y = np.mean(y_paths, axis=0)
    skeleton = iterate_asert_mean(y0, n_blocks, alpha)
    rmse = float(np.sqrt(np.mean((mean_y - skeleton) ** 2)))
    rows.append(
        {
            "check": "asert_mean_path_rmse",
            "predicted": 0.0,
            "estimate": rmse,
            "se": float("nan"),
            "abs_error": rmse,
            "n": n_blocks,
        }
    )
    y_band = math.log(1.2)
    # y0 is negative (difficulty too low after a hash-rate rise). Half-life
    # crossing uses the absolute error. The closed form above is for y > 0;
    # the crossing below is read off the skeleton, which is the object the
    # formula approximates on the other side by symmetry of the linearization.
    half = abs(y0) / 2.0
    sk_cross = next((i for i, y in enumerate(skeleton) if abs(y) <= half), -1)
    sim_cross = next((i for i, y in enumerate(mean_y) if abs(y) <= half), -1)
    rows.append(
        {
            "check": "asert_skeleton_half_crossing_block",
            "predicted": float(sk_cross),
            "estimate": float(sim_cross),
            "se": float("nan"),
            "abs_error": float(abs(sim_cross - sk_cross)),
            "n": n_reps_asert,
        }
    )
    # Drop side of the same ODE, used as a prediction for difficulty settling
    # after a factor-of-4 hash-rate fall. y: log(D/h) goes from log(4) toward 0.
    y_drop_0 = math.log(4.0)
    y_drop_1 = math.log(1.0 + cfg.epsilon)
    n_ode = asert_blocks_between(y_drop_0, y_drop_1, alpha)
    skeleton_drop = iterate_asert_mean(y_drop_0, int(n_ode) + 5, alpha)
    n_discrete = next((i for i, y in enumerate(skeleton_drop) if y <= y_drop_1), -1)
    rows.append(
        {
            "check": "asert_drop_blocks_ode",
            "predicted": n_ode,
            "estimate": float(n_discrete),
            "se": 0.0,
            "abs_error": abs(n_discrete - n_ode),
            "n": 0,
        }
    )
    wall, wall_steps = skeleton_settling_seconds(y_drop_0, y_drop_1, alpha, tau)
    # Deterministic skeleton: there is no Monte Carlo estimate. ``n`` is the
    # number of mean-field blocks charged to reach the band.
    rows.append(
        {
            "check": "asert_drop_skeleton_seconds",
            "predicted": wall,
            "estimate": wall,
            "se": 0.0,
            "abs_error": 0.0,
            "n": wall_steps,
        }
    )

    # --- cw-144 first update under a cold factor-of-4 drop ---
    # The first legal window is 144 blocks mined at difficulty 1. Their
    # expected timespan is 576 * tau, far above the clamp at 288 * tau, so the
    # first projected difficulty is exactly 144 * tau / (288 * tau) = 1/2.
    firsts = []
    for rep in range(max(10, cfg.n_reps // 2)):
        controller = Cw144(tau=tau)
        trace = simulate(
            controller,
            Constant(0.25),
            tau,
            end_time=1.0e12,
            rng=rng_factory(2, 4, rep),
            stop_blocks=160,
        )
        if len(trace) <= 147:
            raise RuntimeError("cw-144 analytical run did not reach the first update")
        firsts.append(float(trace.difficulty[147]))
    first = np.asarray(firsts)
    _record(rows, "cw144_first_difficulty", 0.5, float(np.mean(first)), float(np.std(first, ddof=1) / math.sqrt(len(first))), len(first))
    if np.max(np.abs(first - 0.5)) > 1e-9:
        raise RuntimeError("cw-144 first difficulty was not exactly 1/2; the clamp did not bind")

    # --- Cold factor-of-4 paths, for the figure ---
    cold_blocks = 2500
    n_cold = max(15, cfg.n_reps // 2)
    cold: dict[str, np.ndarray] = {}
    for rule_index, name in enumerate(("bitcoin", "cw144", "asert")):
        paths = []
        for rep in range(n_cold):
            trace = simulate(
                make_controller(name, tau),
                Constant(0.25),
                tau,
                end_time=1.0e12,
                rng=rng_factory(2, 3, rule_index, rep),
                stop_blocks=cold_blocks,
            )
            if len(trace) < cold_blocks:
                raise RuntimeError(f"cold start for {name} was short")
            paths.append(trace.difficulty[:cold_blocks])
        cold[name] = np.median(np.vstack(paths), axis=0)

    return AnalyticalResult(
        rows=rows,
        asert_block=np.arange(n_blocks),
        asert_mean_y=mean_y,
        asert_q25=np.percentile(y_paths, 25, axis=0),
        asert_q75=np.percentile(y_paths, 75, axis=0),
        asert_skeleton=skeleton,
        bitcoin_difficulties=ds,
        cold_height=np.arange(cold_blocks),
        cold_median_difficulty=cold,
    )


def skeleton_settling_seconds(
    y0: float,
    y_stop: float,
    alpha: float,
    tau: float,
    max_steps: int = 100_000,
) -> tuple[float, int]:
    """Wall-clock time along the ASERT conditional-mean recursion.

    Each block is charged its conditional mean length ``tau * exp(y)``, and
    ``y`` is then updated by the exact one-step expectation. This is the
    deterministic skeleton, not ``E[wall time]``, because the recursion is
    nonlinear.
    """
    if y0 == 0:
        return 0.0, 0
    y = y0
    elapsed = 0.0
    steps = 0
    downward = y0 > 0
    while steps < max_steps:
        if downward and y <= y_stop:
            break
        if not downward and y >= y_stop:
            break
        elapsed += tau * math.exp(y)
        y = y + alpha * (1.0 - math.exp(y))
        steps += 1
    return elapsed, steps
