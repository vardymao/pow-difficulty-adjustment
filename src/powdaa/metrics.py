"""Block-time deviation, recovery, and oscillation from one chain.

Definitions (also stated in the report):

- Block-time deviation is the root-mean-square of ``rolling_mean / tau - 1``,
  where the rolling mean uses ``rolling`` consecutive inter-block times inside
  the evaluation window. Raw interval RMS is near 1 for any exponential clock
  with the right mean, so it does not see the controller. The rolling mean does.
- Relative bias is ``mean(interval) / tau - 1`` over blocks completed in the
  window. That is the systematic part of the deviation.
- Recovery time is the timestamp, measured from the start of the window, at
  which the rolling mean first enters ``[tau(1-ε), tau(1+ε)]`` and the next
  ``sustain - 1`` rolling means stay inside. If that run never happens, the
  replication is censored.
- Difficulty settling time is the same idea for the controller state: the
  first time ``|D/h - 1| <= ε`` for ``settle_blocks`` consecutive blocks.
- Overshoot, after a step whose new equilibrium is ``D* = h_after``, is how
  far difficulty passes that equilibrium, divided by ``D*``. It is zero when
  the path never crosses the equilibrium.
- Oscillation under a square wave is the normalized gap between mean block
  time in the low-hash state and the high-hash state. The denominator is the
  gap that fixed difficulty 1 would produce, ``tau/h_low - tau/h_high``.
  Zero is a flat block time. One is an unadjusted clock. A negative value
  means the block-time oscillation has flipped sign.
- Difficulty CV is the time-weighted coefficient of variation of difficulty
  inside the window: noise-driven oscillation of the controller when the hash
  rate is constant, and tracking ripple when it is not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from powdaa.simulate import Trace


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window < 1:
        raise ValueError("window must be positive")
    if len(values) < window:
        return np.asarray([], dtype=float)
    cumulative = np.cumsum(values, dtype=float)
    totals = cumulative[window - 1 :].copy()
    totals[1:] -= cumulative[: -window]
    return totals / window


def rms(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return math.nan
    return float(np.sqrt(np.mean(finite * finite)))


def _first_sustained(inside: np.ndarray, times: np.ndarray, sustain: int) -> float:
    if sustain < 1:
        raise ValueError("sustain must be positive")
    if len(inside) < sustain:
        return math.nan
    # A short run of consecutive True values. The windows are strongly
    # overlapping, so a Python scan is clearer than a convolution here.
    run = 0
    for i, flag in enumerate(inside.tolist()):
        run = run + 1 if flag else 0
        if run >= sustain:
            start = i - sustain + 1
            return float(times[start])
    return math.nan


@dataclass(frozen=True)
class WindowSpec:
    eval_start: float
    eval_end: float
    tau: float
    rolling: int
    sustain: int
    settle_blocks: int
    epsilon: float
    tail_seconds: float
    kind: str
    h_before: float
    h_after: float
    square_high: float | None = None
    square_low: float | None = None


def evaluate(trace: Trace, spec: WindowSpec) -> dict[str, float]:
    """Metrics for blocks completed in ``(eval_start, eval_end]``."""
    in_window = (trace.time > spec.eval_start) & (trace.time <= spec.eval_end + 1e-9)
    if not np.any(in_window):
        raise RuntimeError("evaluation window contains no blocks")
    times = trace.time[in_window]
    intervals = trace.interval[in_window]
    difficulty = trace.difficulty[in_window]
    hash_rate = trace.hash_rate[in_window]
    horizon = spec.eval_end - spec.eval_start

    mean_interval = float(np.mean(intervals))
    rel_bias = mean_interval / spec.tau - 1.0
    rolled = rolling_mean(intervals, spec.rolling)
    rolled_times = times[spec.rolling - 1 :] if len(rolled) else np.asarray([])
    rolling_rms = rms(rolled / spec.tau - 1.0) if len(rolled) else math.nan
    if len(rolled):
        tail = rolled_times > spec.eval_end - spec.tail_seconds
        rolling_rms_tail = rms(rolled[tail] / spec.tau - 1.0)
    else:
        rolling_rms_tail = math.nan

    recovery = math.nan
    recovery_censored = math.nan
    settle = math.nan
    settle_censored = math.nan
    overshoot = math.nan
    if spec.kind == "step":
        lo = spec.tau * (1.0 - spec.epsilon)
        hi = spec.tau * (1.0 + spec.epsilon)
        if len(rolled):
            inside = (rolled >= lo) & (rolled <= hi)
            hit = _first_sustained(inside, rolled_times, spec.sustain)
            if math.isnan(hit):
                recovery_censored = 1.0
            else:
                recovery = hit - spec.eval_start
                recovery_censored = 0.0
        else:
            recovery_censored = 1.0

        relative = np.abs(difficulty / hash_rate - 1.0)
        settle_inside = relative <= spec.epsilon
        hit_s = _first_sustained(settle_inside, times, spec.settle_blocks)
        if math.isnan(hit_s):
            settle_censored = 1.0
        else:
            settle = hit_s - spec.eval_start
            settle_censored = 0.0

        star = spec.h_after
        if spec.h_after < spec.h_before:
            overshoot = max(0.0, float(star - np.min(difficulty)) / star)
        elif spec.h_after > spec.h_before:
            overshoot = max(0.0, float(np.max(difficulty) - star) / star)
        else:
            overshoot = 0.0

    weights = intervals
    weight_sum = float(np.sum(weights))
    d_mean = float(np.sum(weights * difficulty) / weight_sum)
    d_var = float(np.sum(weights * (difficulty - d_mean) ** 2) / weight_sum)
    difficulty_cv = math.sqrt(d_var) / d_mean if d_mean > 0 else math.nan

    tracking = math.nan
    state_gap = math.nan
    state_gap_norm = math.nan
    mean_high = math.nan
    mean_low = math.nan
    diff_high = math.nan
    diff_low = math.nan
    if spec.kind == "square":
        if spec.square_high is None or spec.square_low is None:
            raise ValueError("square metrics need both hash-rate levels")
        log_error = np.log(difficulty / hash_rate)
        tracking = float(np.sqrt(np.sum(weights * log_error**2) / weight_sum))
        high = np.isclose(hash_rate, spec.square_high)
        low = np.isclose(hash_rate, spec.square_low)
        if np.any(high) and np.any(low):
            mean_high = float(np.mean(intervals[high]))
            mean_low = float(np.mean(intervals[low]))
            diff_high = float(np.average(difficulty[high], weights=weights[high]))
            diff_low = float(np.average(difficulty[low], weights=weights[low]))
            state_gap = mean_low - mean_high
            open_loop = spec.tau / spec.square_low - spec.tau / spec.square_high
            state_gap_norm = state_gap / open_loop

    changes = 0
    if len(difficulty) >= 2:
        changes = int(np.sum(np.abs(np.diff(difficulty)) > 1e-8))

    return {
        "mean_interval": mean_interval,
        "rel_bias": rel_bias,
        "rolling_rms": rolling_rms,
        "rolling_rms_tail": rolling_rms_tail,
        "recovery_seconds": recovery,
        "recovery_censored": recovery_censored,
        "settle_seconds": settle,
        "settle_censored": settle_censored,
        "overshoot": overshoot,
        "difficulty_cv": difficulty_cv,
        "tracking_rmse": tracking,
        "state_gap": state_gap,
        "state_gap_norm": state_gap_norm,
        "mean_interval_high": mean_high,
        "mean_interval_low": mean_low,
        "mean_difficulty_high": diff_high,
        "mean_difficulty_low": diff_low,
        "clamp_events": float(trace.clamp_events),
        "n_blocks": float(np.sum(in_window)),
        "n_difficulty_changes": float(changes),
        "horizon_seconds": horizon,
        "covered": 1.0 if trace.time[-1] >= spec.eval_end - 1e-6 else 0.0,
    }
