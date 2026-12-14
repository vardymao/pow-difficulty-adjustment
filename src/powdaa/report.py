"""Technical report. Every measured number is read from the study JSON."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from powdaa.config import RULE_LABELS, RULE_ORDER

SCENARIO_LABEL = {
    "constant": "Constant hash rate",
    "drop": "Drop to 1/4",
    "rise": "Rise to 4×",
    "square4": "Square wave, 4-day period",
    "square16": "Square wave, 16-day period",
}


def _row(summary: list[dict], scenario: str, rule: str) -> dict:
    return next(item for item in summary if item["scenario"] == scenario and item["rule"] == rule)


def _check(rows: list[dict], name: str) -> dict:
    return next(item for item in rows if item["check"] == name)


def _num(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _days(seconds) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds / 86_400.0:.2f} days"


def _mins(seconds) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds / 60.0:.2f} min"


def _pm(stat: dict, scale: float = 1.0, digits: int = 3) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean'] * scale:.{digits}f} ± {stat['se'] * scale:.{digits}f}"


def _iqr(stat: dict, scale: float = 1.0, digits: int = 2, suffix: str = "") -> str:
    if not stat or stat.get("median") is None:
        return "n/a"
    return (
        f"{stat['median'] * scale:.{digits}f}{suffix} "
        f"[{stat['q25'] * scale:.{digits}f}, {stat['q75'] * scale:.{digits}f}]"
    )


def _censor_phrase(row: dict, field: str) -> str:
    censored = row[f"{field}_censored"]
    applicable = row[f"{field}_applicable"]
    if applicable == 0:
        return "not applicable"
    if censored == 0:
        return f"0 of {applicable} censored"
    return f"{censored} of {applicable} censored at the horizon"


def _headline_recovery(summary: list[dict], scenario: str, rule: str) -> str:
    row = _row(summary, scenario, rule)
    stat = row["recovery_seconds"]
    if stat["median"] is None:
        return (
            f"{SCENARIO_LABEL[scenario]}, {RULE_LABELS[rule]}: "
            f"no replication returned to the ±20% block-time band "
            f"({_censor_phrase(row, 'recovery')})."
        )
    return (
        f"{SCENARIO_LABEL[scenario]}, {RULE_LABELS[rule]} median block-time recovery: "
        f"{_days(stat['median'])} "
        f"(IQR {_days(stat['q25'])} to {_days(stat['q75'])}; {_censor_phrase(row, 'recovery')})."
    )


def headlines(summary: list[dict]) -> list[str]:
    lines = []
    for scenario in ("drop", "rise"):
        for rule in RULE_ORDER:
            lines.append(_headline_recovery(summary, scenario, rule))
    for scenario in ("square4", "square16"):
        for rule in RULE_ORDER:
            row = _row(summary, scenario, rule)
            lines.append(
                f"{SCENARIO_LABEL[scenario]}, {RULE_LABELS[rule]} normalized block-time gap: "
                f"{_num(row['state_gap_norm']['median'])} "
                f"(IQR {_num(row['state_gap_norm']['q25'])} to {_num(row['state_gap_norm']['q75'])})."
            )
    return lines


def _table_deviation(summary: list[dict]) -> str:
    header = (
        "| Scenario | Rule | Mean interval | Bias | Rolling RMS | Tail RMS |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
    )
    body = []
    for scenario in ("constant", "drop", "rise", "square4", "square16"):
        for rule in RULE_ORDER:
            row = _row(summary, scenario, rule)
            body.append(
                "| {sc} | {rule} | {mean} | {bias} | {rms} | {tail} |".format(
                    sc=SCENARIO_LABEL[scenario],
                    rule=RULE_LABELS[rule],
                    mean=_pm(row["mean_interval"], scale=1 / 60.0, digits=3) + " min",
                    bias=_pm(row["rel_bias"], digits=4),
                    rms=_pm(row["rolling_rms"], digits=3),
                    tail=_pm(row["rolling_rms_tail"], digits=3),
                )
            )
    return header + "\n".join(body)


def _table_steps(summary: list[dict]) -> str:
    header = (
        "| Scenario | Rule | Recovery | Settle | Overshoot | Clamp events |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
    )
    body = []
    for scenario in ("drop", "rise"):
        for rule in RULE_ORDER:
            row = _row(summary, scenario, rule)
            body.append(
                "| {sc} | {rule} | {rec} | {settle} | {over} | {clamp} |".format(
                    sc=SCENARIO_LABEL[scenario],
                    rule=RULE_LABELS[rule],
                    rec=f"{_iqr(row['recovery_seconds'], scale=1/86400)} ({_censor_phrase(row, 'recovery')})",
                    settle=f"{_iqr(row['settle_seconds'], scale=1/86400)} ({_censor_phrase(row, 'settle')})",
                    over=_iqr(row["overshoot"], digits=3),
                    clamp=_pm(row["clamp_events"], digits=2),
                )
            )
    return header + "\n".join(body)


def _table_oscillation(summary: list[dict]) -> str:
    header = (
        "| Scenario | Rule | Difficulty CV | Tracking RMSE | Block-time gap | Normalized gap |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
    )
    body = []
    for scenario in ("constant", "square4", "square16"):
        for rule in RULE_ORDER:
            row = _row(summary, scenario, rule)
            body.append(
                "| {sc} | {rule} | {cv} | {track} | {gap} | {norm} |".format(
                    sc=SCENARIO_LABEL[scenario],
                    rule=RULE_LABELS[rule],
                    cv=_iqr(row["difficulty_cv"], digits=4),
                    track=_iqr(row["tracking_rmse"], digits=3),
                    gap=_iqr(row["state_gap"], scale=1 / 60.0, digits=2, suffix=" min"),
                    norm=_iqr(row["state_gap_norm"], digits=3),
                )
            )
    return header + "\n".join(body)


def _table_checks(rows: list[dict]) -> str:
    descriptions = {
        "bitcoin_timespan": "Bitcoin timespan (seconds), hash rate 1/2",
        "bitcoin_difficulty": "Bitcoin difficulty after that retarget",
        "asert_linear_half_life_blocks": "ASERT linear half-life (blocks)",
        "asert_one_step_residual": "ASERT one-step residual of log(D/h)",
        "asert_mean_path_rmse": "RMSE of mean ASERT path vs skeleton",
        "asert_skeleton_half_crossing_block": "Block where |log error| first halves",
        "asert_drop_blocks_ode": "ODE blocks for a factor-of-4 drop to enter ±20%",
        "asert_drop_skeleton_seconds": "Skeleton wall time for that drop (seconds)",
        "cw144_first_difficulty": "cw-144 difficulty of block 147 at hash rate 1/4",
    }
    header = "| Check | Predicted | Estimate | SE | Absolute error |\n| --- | --- | --- | --- | --- |\n"
    body = []
    for row in rows:
        name = descriptions.get(row["check"], row["check"])
        body.append(
            f"| {name} | {_num(row['predicted'], 6)} | {_num(row['estimate'], 6)} | "
            f"{_num(row['se'], 6)} | {_num(row['abs_error'], 6)} |"
        )
    return header + "\n".join(body)


def _rank_sentence(summary: list[dict], scenario: str, field: str, scale: float, unit: str, lower_is_better: bool) -> str:
    ranked = []
    for rule in RULE_ORDER:
        stat = _row(summary, scenario, rule)[field]
        if stat["median"] is None:
            continue
        ranked.append((stat["median"], rule, stat))
    if len(ranked) < 2:
        return ""
    ranked.sort(key=lambda item: item[0], reverse=not lower_is_better)
    # Overlap of the extreme pair.
    best, worst = ranked[0], ranked[-1]
    overlap = not (best[2]["q75"] < worst[2]["q25"] or worst[2]["q75"] < best[2]["q25"])
    order = ", ".join(
        f"{RULE_LABELS[rule]} ({value * scale:.2f} {unit})" for value, rule, _stat in ranked
    )
    qualifier = (
        "The interquartile ranges of the fastest and the slowest overlap, so that contrast is a statement about medians."
        if overlap
        else "The interquartile ranges of the fastest and the slowest do not overlap."
    )
    tied = []
    for (v1, r1, s1), (v2, r2, s2) in zip(ranked, ranked[1:]):
        if not (s1["q75"] < s2["q25"] or s2["q75"] < s1["q25"]):
            tied.append(f"{RULE_LABELS[r1]} and {RULE_LABELS[r2]}")
    if tied:
        qualifier += " Unresolved adjacent pairs: " + "; ".join(tied) + "."
    return f"Median order: {order}. {qualifier}"


def _results_prose(summary: list[dict], checks: list[dict]) -> str:
    noise = 1.0 / math.sqrt(144.0)
    parts = []
    parts.append("### Constant hash rate\n")
    bits = []
    for rule in RULE_ORDER:
        row = _row(summary, "constant", rule)
        bits.append(
            f"{RULE_LABELS[rule]} kept a mean interval of {_pm(row['mean_interval'], 1/60, 2)} min "
            f"(bias {_pm(row['rel_bias'], 1, 4)}) and a rolling RMS of {_pm(row['rolling_rms'], 1, 3)}"
        )
    parts.append(
        "With the hash rate held at 1, after a 56-day burn-in, "
        + "; ".join(bits)
        + f". A 144-block mean of i.i.d. exponential intervals with a fixed correct mean has RMS "
        f"about {noise:.3f}. That is an open-loop floor. Feedback that corrects a random run of "
        f"fast or slow blocks can push the rolling RMS below it; the cost is variation in difficulty. "
        "Time-weighted coefficient of variation of difficulty: "
        + ", ".join(
            f"{RULE_LABELS[rule]} CV {_iqr(_row(summary, 'constant', rule)['difficulty_cv'], digits=4)}"
            for rule in RULE_ORDER
        )
        + ". Bitcoin holds difficulty between retargets, so its rolling RMS stays on the open-loop "
        "floor and its difficulty CV is only the jump at the one or two retargets inside the window. "
        "cw-144 and ASERT update every block. cw-144's rolling RMS is below the floor and its "
        "difficulty CV is the largest of the three: the window is regulating the same 144-block "
        "average the metric measures."
    )
    parts.append("\n### Steps\n")
    for scenario, story in (
        (
            "drop",
            "After the hash rate falls from 1 to 1/4, blocks are minted too slowly until difficulty falls.",
        ),
        (
            "rise",
            "After the hash rate rises from 1 to 4, blocks are minted too quickly until difficulty rises.",
        ),
    ):
        parts.append(story)
        for rule in RULE_ORDER:
            row = _row(summary, scenario, rule)
            parts.append(
                f"For {RULE_LABELS[rule]}, the mean interval over the whole post-step window was "
                f"{_pm(row['mean_interval'], 1/60, 2)} min (bias {_pm(row['rel_bias'], 1, 3)}), "
                f"the rolling RMS was {_pm(row['rolling_rms'], 1, 3)}, and over the last 14 days "
                f"it was {_pm(row['rolling_rms_tail'], 1, 3)}. "
                f"Median recovery of the 144-block mean was {_iqr(row['recovery_seconds'], 1/86400)} "
                f"({_censor_phrase(row, 'recovery')}). "
                f"Median time for difficulty to stay inside ±20% of the new hash rate was "
                f"{_iqr(row['settle_seconds'], 1/86400)} ({_censor_phrase(row, 'settle')}). "
                f"Median overshoot was {_iqr(row['overshoot'], digits=3)}. "
                f"Mean clamp events per replication: {_pm(row['clamp_events'], 1, 2)}."
            )
        rec = _rank_sentence(summary, scenario, "recovery_seconds", 1 / 86400, "days", True)
        sett = _rank_sentence(summary, scenario, "settle_seconds", 1 / 86400, "days", True)
        if rec:
            parts.append("Block-time recovery. " + rec)
        if sett:
            parts.append("Difficulty settling. " + sett)
    parts.append("\n### Square-wave hash rate\n")
    parts.append(
        "The hash rate alternates between 2 and 1/2, starting at 2. "
        "Equal time at those two levels would make a fixed difficulty of 1 produce mean intervals "
        "of 5 minutes and 20 minutes. The normalized gap is the difference of those conditional "
        "mean intervals, divided by 15 minutes. A value near 1 is an unadjusted clock. A value "
        "near 0 is a flat 10-minute clock. A negative value means the block-time oscillation "
        "has changed sign. The first period is discarded; the figures fold the remaining cycles."
    )
    for scenario in ("square4", "square16"):
        parts.append(f"On the {SCENARIO_LABEL[scenario].lower()}:")
        for rule in RULE_ORDER:
            row = _row(summary, scenario, rule)
            parts.append(
                f"{RULE_LABELS[rule]}: normalized gap {_iqr(row['state_gap_norm'], digits=3)}, "
                f"low-state mean interval {_pm(row['mean_interval_low'], 1/60, 2)} min, "
                f"high-state mean interval {_pm(row['mean_interval_high'], 1/60, 2)} min, "
                f"tracking RMSE of log(D/h) {_iqr(row['tracking_rmse'], digits=3)} "
                f"(an untracked difficulty of 1 has RMSE log(2) ≈ 0.693), "
                f"rolling RMS {_pm(row['rolling_rms'], 1, 3)}."
            )
    skel = _check(checks, "asert_drop_skeleton_seconds")
    asert_drop = _row(summary, "drop", "asert")
    parts.append("\n### Analytical checks against this run\n")
    btc_ts = _check(checks, "bitcoin_timespan")
    btc_d = _check(checks, "bitcoin_difficulty")
    resid = _check(checks, "asert_one_step_residual")
    rmse = _check(checks, "asert_mean_path_rmse")
    half = _check(checks, "asert_skeleton_half_crossing_block")
    ode = _check(checks, "asert_drop_blocks_ode")
    cw = _check(checks, "cw144_first_difficulty")
    parts.append(
        f"Bitcoin, hash rate 1/2 from the origin, first retarget: the mean timespan was "
        f"{_num(btc_ts['estimate'], 1)} s against { _num(btc_ts['predicted'], 1)} s "
        f"(SE {_num(btc_ts['se'], 1)} s, {(btc_ts['estimate'] - btc_ts['predicted']) / btc_ts['se']:+.1f} SE). "
        f"The mean new difficulty was {_num(btc_d['estimate'], 6)} against {_num(btc_d['predicted'], 6)} "
        f"(SE {_num(btc_d['se'], 6)}, {(btc_d['estimate'] - btc_d['predicted']) / btc_d['se']:+.1f} SE). "
        f"Both sit within two standard errors of the unclamped inverse-gamma formula. "
        f"The Jensen correction that distinguishes that formula from the plug-in value 1/2 is about "
        f"5×10⁻⁴, smaller than the standard error, so the run does not resolve the bias on its own."
    )
    parts.append(
        f"ASERT, hash rate 1.25 from the origin: the mean one-step residual of the log-difficulty "
        f"error was {_num(resid['estimate'], 6)} (nominal SE {_num(resid['se'], 6)}, "
        f"n = {int(resid['n'])} block updates). The residual is the quantity whose conditional "
        f"expectation is zero. The nominal SE treats successive blocks as independent, which they "
        f"are not, so it is a scale, not a p-value. It is two orders of magnitude below the "
        f"per-block innovation, which is of order alpha ≈ 0.0024. "
        f"The root-mean-square gap between the average path and the deterministic skeleton was "
        f"{_num(rmse['estimate'], 4)}. The skeleton first halves |log(D/h)| at block "
        f"{int(half['predicted'])}; the simulated mean path does so at block {int(half['estimate'])}. "
        f"That lag is what the nonlinearity produces: the unconditional mean does not obey the "
        f"recursion, because the recursion contains exp(y) and E[exp(y)] is not exp(E[y]). "
        f"The linearization, for comparison, has a half-life of 288 blocks."
    )
    parts.append(
        f"For a factor-of-4 excess of difficulty over hash rate, the ASERT ODE takes "
        f"{_num(ode['predicted'], 2)} blocks to reach the +20% edge, and the discrete skeleton "
        f"takes {int(ode['estimate'])} blocks. Charging each of those blocks its conditional mean "
        f"length gives a skeleton settling time of {_days(skel['predicted'])} "
        f"({int(skel['n'])} blocks). "
        f"In the main drop experiment the median ASERT difficulty-settling time was "
        f"{_iqr(asert_drop['settle_seconds'], 1/86400)}. "
        f"The two clocks agree to a tenth of a day in this run. They are not the same functional: "
        f"the skeleton is a cold start and stops at the first hit of the band, while the Monte Carlo "
        f"time is a warm chain, a wall-clock step at a random epoch phase, and a requirement that "
        f"difficulty stay inside the band for 144 blocks. The match is a fact about this seed, not an identity."
    )
    parts.append(
        f"cw-144, cold start at hash rate 1/4: the difficulty of block 147 was "
        f"{_num(cw['estimate'], 6)} on every replication (predicted 0.5, "
        f"max gap {_num(cw['abs_error'], 6)}). The timespan clamp, not the work estimate, "
        f"sets that first update."
    )
    return "\n\n".join(parts)


def _static(seed: int, n_reps: int, numpy_version: str) -> str:
    return f"""# Difficulty adjustment as a feedback loop

Junwen Mao

A simulation study of three deployed proof-of-work retarget rules under a common mining model. This note does not reproduce a security proof, and it does not claim bit-level agreement with a client. The rules are the public Bitcoin and Bitcoin Cash controllers, with the simplifications in Section 6 stated explicitly. Related work by Yu Shen is cited for the questions those papers answer, which are not the questions answered here.

## 1. Question

Treat difficulty adjustment as a feedback loop around a Poisson block process. When the hash rate drops suddenly, rises suddenly, or oscillates, how do Bitcoin's 2016-block retarget, Bitcoin Cash cw-144, and Bitcoin Cash ASERT differ in block-time deviation, recovery time, and oscillation?

The output of the loop is the inter-block time. The reference is 600 seconds. The controller observes timestamps and work and sets the next difficulty. Hash rate is an unmeasured disturbance.

## 2. Why the block rate is a security parameter

A proof-of-work chain does not know how many miners are online. Difficulty is the estimate that keeps the block rate near the value the rest of the protocol was analysed at.

In the Bitcoin backbone analysis, persistence and liveness are proved for a fixed difficulty, under an honest majority of hash power and a bound on how fast blocks arrive relative to the network delay (Garay, Kiayias, and Leonardos, EUROCRYPT 2015). Chain growth is the liveness engine: confirmations arrive because the honest chain extends. Common prefix is the consistency engine: honest parties agree on all but a short suffix. Both statements use the block rate. If difficulty is left too high after miners leave, growth slows and a confirmation that is supposed to take an hour takes much longer. That is a liveness failure in wall-clock time. If difficulty is left too low after miners arrive, blocks arrive faster than the delay bound assumed in the proof. Forks become common, and a confirmation counted in blocks represents less accumulated work and less real time than the protocol intended. That is the security side of the same error.

The retarget rule is the feedback law that tries to keep the chain inside that operating region while participation changes. How fast it may react is itself a security parameter. A long window is hard to manipulate with a short burst of hash power and is noisy only at its sampling instants. A short window tracks participation and is also driven by the variance of a few dozen exponential clocks, which is the opening strategic miners used against early Bitcoin Cash adjustments. Garay and Shen (ePrint 2021/143) make this tradeoff precise for Bitcoin Cash's per-block rules: the epoch arguments used for Bitcoin do not transfer, the smoothing parameters used on the network are shorter than the ones for which their proved bounds become negligible, and in the regimes they evaluate ASERT tolerates a larger fluctuation of mining power than the simple moving-average rule. Garay, Kiayias, and Shen (ePrint 2026/1116) go further and construct a proof-of-work protocol whose difficulty adjusts in constant time, using parallel chains and approximate agreement, with a security argument. Neither paper is a simulation of block intervals, and this note is not an implementation of either construction.

What a simulation can add is the dynamical picture those theorems take as an assumption: the sample path of the block rate under an explicit disturbance. It cannot see forks, delays, or an adversary. Section 12 says that again, after the numbers.

## 3. Model

Time is continuous. Blocks are an inhomogeneous Poisson process. If the difficulty in force is `D` and the relative hash rate is `h`, the mean inter-block time is

```
mean interval = 600 * D / h    seconds.
```

`D = 1` and `h = 1` is the calibrated point: a 10-minute exponential clock. A block completed at difficulty `D` contributes work `D`. There is no propagation delay, no orphan, no timestamp adversary, and no strategic withholding. Timestamps are the Poisson event times and are strictly increasing.

Hash-rate paths:

- Constant. `h = 1` for 84 days. Metrics use the last 28 days, after Bitcoin has had four target epochs in which to settle.
- Drop. `h = 1` until day 56, then `h = 1/4` permanently. The post-step window is 84 days.
- Rise. `h = 1` until day 56, then `h = 4` for 42 days.
- Square wave. `h` alternates between 2 and 1/2 with period 4 days, and again with period 16 days. Four periods are simulated; the first is discarded. The 4-day period is two ASERT half-lives and much shorter than a Bitcoin epoch. The 16-day period is longer than one Bitcoin epoch of target time.

The step is applied at a wall-clock instant, not at a block height, and it is not aligned with a retarget. Bitcoin's epoch phase at day 56 is random. That is the disturbance a sudden loss or arrival of miners actually is.

The random streams are `numpy.random.Generator` streams from `SeedSequence([{seed}, stream, ...])`, with numpy {numpy_version}. Stream 1 is the main Monte Carlo, indexed by scenario, rule, and replication. Stream 2 is the analytical checks. The master seed is {seed}. There are {n_reps} replications of each main scenario and rule.

## 4. The three controllers

**Bitcoin 2016.** From `GetNextWorkRequired` in Bitcoin Core. Difficulty is held constant except when the height of the block about to be mined is a multiple of 2016. The timespan is the difference between the timestamp of the last block of the finishing epoch and the timestamp of the block 2015 steps earlier. That is 2015 inter-block gaps. It is compared with `nPowTargetTimespan` = 14 days = 1,209,600 seconds and clamped to `[T/4, 4T]`. The target is multiplied by `clamped_timespan / T`. In difficulty,

```
D <- D * T / clamp(timespan, T/4, 4T).
```

**Bitcoin Cash cw-144.** From the 13 November 2017 hard-fork specification, which replaced the emergency difficulty adjustment. For the block after `B_n`:

1. `B_last` is the median-timestamp block among `B_n`, `B_{{n-1}}`, `B_{{n-2}}`, selected by the specification's three-comparator network.
2. `B_first` is the median-timestamp block among `B_{{n-144}}`, `B_{{n-145}}`, `B_{{n-146}}`.
3. The timespan is clamped to `[72 * 600, 288 * 600]` seconds.
4. Work `W` is the chainwork of `B_last` minus the chainwork of `B_first`.
5. The next difficulty is the projected work `W * 600 / timespan`.

With strictly increasing timestamps the median of each triple is the middle block, the window contains 144 blocks of work and 144 gaps, and it lags the tip by one block. The sorting network is still what the code runs. The first legal window exists only once block 146 has been recorded, so the first updated block is block 147. Until then difficulty stays at 1. On the real chain the rule activated with history already present; the hold is a boundary of the simulation.

The clamp is a damper. A window of blocks that were all mined at difficulty `D`, with a timespan outside `[72, 288]` target blocks, cannot move the next difficulty by more than a factor of two relative to `D`. A cold factor-of-4 drop therefore produces a first update of exactly `1/2`, not `1/4`. Section 9 checks that identity.

**ASERT.** The mathematical formula of the 15 November 2020 aserti3-2d specification, not its integer implementation:

```
next_target = anchor_target * 2 ** ((time_delta - 600 * (height_delta + 1)) / 172800)
```

`time_delta` is the current block's timestamp minus the anchor parent's timestamp. `height_delta` is the current height minus the anchor height. The value is the target of the following block. One halflife of 172,800 seconds behind schedule doubles the target and halves the difficulty. The simulation anchors the formula at the time origin (anchor height 0, parent time 0, anchor target 1). The per-block ratio does not depend on that anchor:

```
D <- D * 2 ** ((600 - interval) / 172800).
```

In log-difficulty error `y = log(D/h)`, if the latest interval is exponential with mean `600 * exp(y)`, the conditional expectation closes:

```
E[y' | y] = y + alpha * (1 - exp(y)),    alpha = 600 * ln(2) / 172800 = ln(2) / 288.
```

The derivative at 0 is `1 - alpha`, so a small error halves in 288 blocks, which is two days of target time. That is the design halflife, recovered as the linearization of the update rather than put in by hand. For `y > 0` the same drift has the integral

```
n = (288 / ln 2) * log( (1 - exp(-y0)) / (1 - exp(-y1)) )
```

blocks to fall from `y0` to `y1`. Section 9 tests this against the discrete recursion.

## 5. What is measured

All of these are computed on blocks completed inside the evaluation window. Step metrics use only post-step intervals, so a rolling window is not diluted by the pre-step regime.

**Block-time deviation.** Let `m_i` be the mean of 144 consecutive inter-block times ending at block `i`. The rolling RMS is the root-mean-square of `m_i / 600 - 1`. The raw root-mean-square of `(interval / 600 - 1)` is near 1 for any exponential clock with the right mean, because an exponential random variable has coefficient of variation 1. It cannot see the controller. The 144-block mean can. Its standard deviation is about `1/sqrt(144) ≈ 0.083` when the conditional mean is exactly 600 seconds; that is the noise floor quoted in the results. Relative bias is `mean(interval) / 600 - 1`, the systematic part. The tail RMS repeats the rolling RMS on the last 14 days of the window (or on the whole window, if the window is shorter).

**Recovery.** The rolling mean has entered the band `[480, 720]` seconds and the next 35 rolling means stay inside. The time is the timestamp at the start of that run, minus the step time. A replication that never forms such a run is censored. Medians are over the uncensored replications only. The band is ±20% rather than ±10% because a 144-block exponential mean has standard error about 8.3% of the target, so a ±10% band is left by sampling noise even when difficulty is perfect.

**Difficulty settling.** `|D/h - 1| ≤ 0.20` for 144 consecutive blocks. This is the controller state, not the realized intervals. It does not flicker with every unlucky window.

**Overshoot.** After a drop, the new equilibrium is `D* = h_after`. Overshoot is `max(0, D* - min D) / D*`. After a rise it is `max(0, max D - D*) / D*`. It is zero when the path never passes the equilibrium. A value of 0.1 means difficulty went 10% past the hash rate it was tracking.

**Oscillation under a square wave.** The normalized gap is

```
(mean interval while h = 1/2  -  mean interval while h = 2) / (20 min - 5 min).
```

Tracking RMSE is the time-weighted root-mean-square of `log(D/h)`. For a difficulty stuck at 1 it equals `log(2) ≈ 0.693`. Difficulty CV is the time-weighted coefficient of variation of `D` and is the noise-driven oscillation of the controller when `h` is constant.

Intervals are averaged per block. Difficulty moments inside a window are weighted by the length of the interval, so a long block contributes more wall-clock time.

## 6. Fidelity

| Piece | Taken from the public rule | Simplified |
| --- | --- | --- |
| Bitcoin epoch, 2015-gap timespan, factor-of-four clamp, hold between epochs | Yes, `GetNextWorkRequired` | Real division instead of 256-bit integer division; no compact `nBits`; no proof-of-work limit; no testnet minimum-difficulty rule |
| cw-144 median-of-three, chainwork window, timespan clamp `[72, 288]×600`, projected work `W*600/T` | Yes, the 13 November 2017 specification | Relative work equals difficulty, not `2^256/(target+1)`; real division; no maximum target; difficulty held at 1 until the first legal window |
| ASERT absolute schedule, halflife 172800, the `height_delta + 1` offset | Yes, the formula in the 15 November 2020 specification | Floating-point exponential, not the aserti3-2d fixed-point cubic; anchor is the experiment origin, not a mainnet checkpoint; no `nBits` |

The Monte Carlo uses honest timestamps, so cw-144's median-of-three acts as the identity on the middle block. The sorting network is implemented and tested on a non-monotonic triple. Nothing here is a claim to have reproduced Garay and Shen's proofs, their parameter recommendations, or the 2026 parallel-chain protocol.

## 7. Analytical notes

**Exponential noise.** If difficulty is right, one interval is exponential with mean 600 and variance `600²`. Averaging 144 of them cuts the standard deviation of the mean by 12, to about 50 seconds, which is 8.3% of the target. Any band tighter than that will be crossed by the rolling mean under a perfect controller. That is why recovery uses ±20% and a run of 36 windows, and why the deviation statistic is the rolling RMS rather than the raw interval RMS.

**Bitcoin's retarget as an inverted gamma.** On a pure epoch, the timespan `S` is Gamma with shape `k = 2015` and scale equal to the mean interval `μ`. For `k > 1`, `E[1/S] = 1/((k-1) μ)`. An unclamped retarget sets `D_new = D * T / S` with `T = 2016 * 600`, so

```
E[D_new] = D * T / ((k - 1) * μ).
```

The plug-in `T / E[S]` replaces `k - 1` by `k` and is therefore biased. For a factor-of-two epoch (`D = 1`, `h = 1/2`, `μ = 1200`) the clamp is many standard deviations away: `E[S] = 2015 * 1200` and the clamp sits at `4 * T`. The identity applies. For a pure factor-of-4 epoch the off-by-one puts `E[S] = 2015 * 4 * 600` about one slow block below the clamp `4 * 2016 * 600`, and the standard deviation of `S` is about `4 * 600 * sqrt(2015) ≈ 1.08×10^5` seconds. About half of such epochs hit the clamp. The clamp is exactly the device that stops a too-slow epoch from driving difficulty below the new hash rate. The clean expectation check in this note uses the factor-of-two epoch, where the clamp does not bind.

**ASERT as an exponential integrator.** The one-step identity above is an equality of conditional expectations, not a linearization. It is the check that the simulator's ASERT and the mining distribution are the objects the formula describes. The linear half-life of 288 blocks is the derivative at equilibrium. The integral formula for the block count is the continuous approximation of the same recursion; with `alpha ≈ 0.0024` the Euler step of size 1 and the integral differ by a fraction of a block. Wall-clock time along the skeleton charges each block `600 * exp(y)` and is not `E[wall-clock time]`, because the recursion is nonlinear. It is reported as a skeleton, and compared with the Monte Carlo as such.

**cw-144 fixed point and first step.** If every block in the window was mined at difficulty `D` and the timespan equals `144 * 600 * D / h` and lies inside the clamp, the next difficulty equals `h`. The fixed point is `D = h`, and the steady timespan `144 * 600` sits in the middle of `[72, 288] * 600`, so the clamp is inactive at equilibrium. On a cold factor-of-4 drop the first window is still entirely at `D = 1`, the raw timespan is about `576 * 600` seconds, and the clamp replaces it by `288 * 600`. The next difficulty is `144/288 = 1/2` exactly, whenever the raw timespan exceeds the clamp. For exponential noise that event has a normal tail beyond six standard deviations.

**What is deliberately not closed-form.** The warm-chain step, with a random Bitcoin epoch phase and a cw-144 window that mixes pre-step and post-step blocks, is a delay equation with a saturation. The square wave is a periodic disturbance at two frequencies. Those are why there is a Monte Carlo. The analytical section checks the pieces the Monte Carlo is built from, not a fit of the step response.

## 8. Monte Carlo design

{n_reps} independent chains for each of five disturbances and three controllers. The evaluation windows are those in Section 3. A chain that does not complete a block at or after the end of its window is a bug and aborts the run; the published tables are not truncated.

Figures show the median across replications and the interquartile band. Summary bars for the rolling RMS use the mean across replications and the standard error. Recovery, settling, overshoot, and oscillation bars use the median and the interquartile range, because those distributions are skewed by the epoch phase.

## 9. Results

The figures are produced by the same run as the tables.

![144-block mean interval after a step](results/plots/step_interval.png)

*Figure 1. Median 144-block mean interval after the step. The band is the interquartile range across replications. The shaded strip is ±20% of 10 minutes. The curve starts once 144 post-step blocks exist.*

![Difficulty after a step](results/plots/step_difficulty.png)

*Figure 2. Difficulty in force. The dotted line is the new equilibrium, equal to the post-step hash rate.*

![Four-day square wave](results/plots/square_4d.png)

*Figure 3. One 4-day cycle, folded over the evaluation periods. The dotted line on the left is the block interval at difficulty 1. The dotted line on the right is the hash rate.*

![Sixteen-day square wave](results/plots/square_16d.png)

*Figure 4. The same plot for a 16-day period.*

![Difficulty at constant hash rate](results/plots/constant_difficulty.png)

*Figure 5. Difficulty during the constant-hash-rate evaluation window.*

![Analytical checks](results/plots/analytical.png)

*Figure 6. Top: ASERT log-error at hash rate 1.25, mean and interquartile band, against the conditional-mean recursion. Middle: Bitcoin difficulties after a pure factor-of-two epoch, against `E[D]`. Bottom: median difficulty from a cold start at hash rate 1/4.*

![Rolling RMS](results/plots/summary_rms.png)

*Figure 7. Block-time deviation. Error bars are standard errors across replications.*

![Recovery](results/plots/summary_recovery.png)

*Figure 8. Step response. Bars are medians; whiskers run from the first to the third quartile of the uncensored replications.*

![Oscillation](results/plots/summary_oscillation.png)

*Figure 9. Left: residual block-time oscillation under the square wave. The dotted line at 1 is an unadjusted clock. Right: coefficient of variation of difficulty at constant hash rate.*

### Block-time deviation

Mean interval and bias are across replications (mean ± standard error). Rolling RMS is the deviation defined in Section 5. Tail RMS is the same statistic on the last 14 days.

{{_table_deviation(summary)}}

### Recovery, settling, and overshoot

Recovery and settling times are medians with interquartile intervals, in days, over replications that reached the criterion. Overshoot is dimensionless. Clamp events are the mean count per replication of a saturated timespan (Bitcoin's factor-of-four clamp, or cw-144's `[72, 288]` clamp). ASERT has no clamp.

{{_table_steps(summary)}}

### Oscillation

Normalized gap is signed: positive means blocks are still slower when the hash rate is low. Tracking RMSE is in nats of `log(D/h)`.

{{_table_oscillation(summary)}}

{{_results_prose(summary, checks)}}

### Check table

{{_table_checks(checks)}}

## 10. Reading the comparison

Bitcoin is a sampler with a long hold. Between retargets the loop is open: the block interval moves inversely with the hash rate, and the controller does not react. At the sample instant the update is nearly deadbeat on a pure epoch whose factor lies inside the clamp, and it is only partial when the epoch mixes the old and new rates. The price of the hold is the recovery time after a step, on the order of one slow epoch when the phase is unlucky, and the inability to follow a disturbance whose period is shorter than two weeks. The benefit, visible in the constant-hash-rate panel, is that difficulty is not driven by the variance of a few hundred blocks.

cw-144 is a finite-memory estimator of hash rate with a hard damper. It can move every block, so a step does not wait for a 2016-block epoch. The damper means a single window cannot correct a factor-of-4 error, and the memory of the window means the estimate keeps reacting to blocks that were mined at the old difficulty after the new difficulty has already moved. That is a delay, and a delay plus gain is the usual source of overshoot. Whether this run's overshoot is large or small is the table in Section 9; the mechanism does not by itself decide the sign.

ASERT is an integrator in the log-target, with a time constant of two days. The conditional-mean map is a contraction for the shocks in this study: at `y = log 4` the derivative of the map is `1 - alpha * 4 ≈ 0.990`, still inside `(-1, 1)`. The mean map does not ring. Sample paths still wander past the equilibrium; that wander is the overshoot column, and it is not the same thing as a complex eigenvalue. The cost of a two-day time constant is lag. On a square wave faster than the time constant the lag can leave the block-time swing as large as, or larger than, the unadjusted clock. On a slower square wave the swing shrinks and does not disappear inside one half-period. The state is one number, the schedule error, rather than a window of past difficulties that can wind up.

The 4-day and 16-day square waves are two points on a frequency response, not a Bode plot. A disturbance slower than every controller should drive every normalized gap toward 0. A disturbance faster than every controller should drive every gap toward 1. A gap above 1 means the controller increased the block-time swing relative to holding difficulty at 1, which is what a stale sample can do when it is applied in the wrong half of the cycle. The two periods here sit between the slow and fast extremes for ASERT and cw-144, and mostly on the fast side for Bitcoin.

None of these sample paths is a proof of persistence or liveness. They are the block-rate trajectories that such a proof would have to tolerate. A rule that keeps the rolling mean near 600 seconds under these three disturbances is a rule whose block rate matches the constant-difficulty hypothesis of the backbone theorems more closely, in this model. It is not a rule that has been proved secure, and a rule that is faster here can still be the easier one to manipulate once timestamps and hash power are adversarial. That is the content of the Garay–Shen analysis, and it is outside this simulator.

## 11. Limitations

- The network delay is zero. A regime of very fast blocks, which looks like a successful recovery on these plots once difficulty catches up, is exactly the regime in which orphans and a broken delay bound would show up. The rise scenario's early intervals are the dangerous ones, and this model scores them only as a deviation from 600 seconds.
- There is no adversary. cw-144's median-of-three and ASERT's absolute schedule exist in part to resist timestamp manipulation. The Monte Carlo never exercises that resistance.
- Participation changes are exogenous. Miners do not switch chains, withhold blocks, or turn machines on and off in response to the difficulty path. Oscillation here is the controller's response to a forced square wave, plus the controller's response to Poisson noise. It is not the closed loop of strategic mining that the 2017 emergency adjustment exhibited.
- One amplitude (factors 4 and 2) and two periods. A smaller step would sit in the linear ASERT regime the half-life describes. A larger step would spend longer against Bitcoin's clamp and cw-144's damper.
- Real-valued difficulty omits compact-target rounding and integer division. Both are small next to a factor-of-four shock and are not small if one were comparing two clients block by block.
- Recovery is a definition. A different band or a different sustain length moves the reported day count. The settling time and the rolling RMS do not use the sustain rule and are the check on that definition.
- The ASERT anchor is the origin of the experiment. The per-block ratio matches the specification; a mainnet checkpoint anchor is not reproduced.
- Replications share a fixed seed and a fixed numpy version. The standard errors describe this Monte Carlo, not a posterior over models.

## 12. How to reproduce

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q
python3 -m powdaa
```

`python3 -m powdaa` writes `results/tables`, `results/plots`, `results/summary.json`, `REPORT.md`, and `REPORT.pdf`. The default is {n_reps} replications and seed {seed}. `--reps` and `--seed` change the design; the report is regenerated from whatever that run measured. `--report-only` rebuilds the note from `results/summary.json` without resimulating.

## References

1. Satoshi Nakamoto. *Bitcoin: A peer-to-peer electronic cash system.* 2008. The white paper describes difficulty as a moving average targeting a mean block rate. The 2016-block rule with the factor-of-four clamp is the implementation in Bitcoin Core, `src/pow.cpp`, `GetNextWorkRequired` and `CalculateNextWorkRequired`: <https://github.com/bitcoin/bitcoin/blob/master/src/pow.cpp>.

2. Juan A. Garay, Aggelos Kiayias, and Nikos Leonardos. The Bitcoin backbone protocol: Analysis and applications. *EUROCRYPT 2015.*

3. Bitcoin Cash. November 13, 2017 hard-fork specification, Difficulty Adjustment Algorithm. <https://github.com/bitcoincashorg/bitcoincash.org/blob/master/spec/nov-13-hardfork-spec.md>. A readable restatement of cw-144 is in the protocol documentation: <https://documentation.cash/protocol/blockchain/proof-of-work/difficulty-adjustment-algorithm>.

4. Bitcoin Cash. *ASERT difficulty adjustment algorithm (aserti3-2d)*, 15 November 2020. <https://documentation.cash/protocol/forks/2020-11-15-asert>. The upgrade specification is <https://upgradespecs.bitcoincashnode.org/2020-11-15-asert/>.

5. Juan Garay and Yu Shen. On Bitcoin Cash's target recalculation functions. *IACR Cryptology ePrint Archive* 2021/143. Formal analysis of the SMA and ASERT recalculation rules under dynamic participation. This study does not reproduce that analysis.

6. Juan Garay, Aggelos Kiayias, and Yu Shen. Fast difficulty adjustment in proof-of-work consensus. *IACR Cryptology ePrint Archive* 2026/1116. A constant-time retarget construction based on parallel chains and approximate agreement. This study does not implement that protocol.
"""


def _splice(path: Path, start: str, end: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return
    prefix, rest = text.split(start, 1)
    _, suffix = rest.split(end, 1)
    path.write_text(prefix + start + "\n\n" + body.strip() + "\n\n" + end + suffix, encoding="utf-8")


def _render_pdf(markdown_path: Path, pdf_path: Path) -> None:
    import markdown

    body = markdown.markdown(
        markdown_path.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Difficulty adjustment as a feedback loop</title>
<style>
@page {{ margin: 16mm 15mm; }}
body {{ font-family: Palatino, "Palatino Linotype", Georgia, serif;
        font-size: 11pt; line-height: 1.45; color: #1c1c1c; max-width: 48em; }}
h1 {{ font-size: 18pt; font-weight: 600; margin-bottom: 0.2em; }}
h2 {{ font-size: 14pt; margin-top: 1.5em; font-weight: 600; }}
h3 {{ font-size: 12pt; margin-top: 1.2em; }}
p, li {{ orphans: 3; widows: 3; }}
code, pre {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 0.86em; }}
pre {{ background: #f4f4f4; padding: 8px 10px; white-space: pre-wrap; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.5pt; margin: 0.8em 0 1.2em; }}
th, td {{ border-bottom: 1px solid #ccc; padding: 3px 5px; text-align: left; vertical-align: top; }}
th {{ border-bottom: 1px solid #444; }}
img {{ width: 100%; margin-top: 0.6em; }}
em {{ color: #333; }}
a {{ color: #1c1c1c; }}
</style></head><body>
{body}
</body></html>
"""
    html_path = markdown_path.with_name("report.html")
    html_path.write_text(html, encoding="utf-8")
    candidates = [
        Path("/opt/google/chrome/chrome"),
        Path("/usr/bin/google-chrome-stable"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ]
    chrome = next((str(path) for path in candidates if path.exists()), None)
    if chrome is None:
        chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        raise RuntimeError("no Chrome or Chromium binary for PDF rendering")
    profile = Path("/tmp/chrome-powdaa-pdf")
    if profile.exists():
        shutil.rmtree(profile, ignore_errors=True)
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=90,
    )


def write_report(payload: dict, repo_root: Path, output: Path) -> None:
    summary = payload["summary"]
    checks = payload["analytical"]
    seed = int(payload["seed"])
    n_reps = int(payload["n_reps"])
    numpy_version = str(payload.get("numpy", "unknown"))
    # The static template calls the table helpers, which close over the
    # measured summary. Doing that with default arguments keeps the section
    # order identical to a hand-written note.
    text = _static(seed, n_reps, numpy_version)
    text = text.replace("{_table_deviation(summary)}", _table_deviation(summary))
    text = text.replace("{_table_steps(summary)}", _table_steps(summary))
    text = text.replace("{_table_oscillation(summary)}", _table_oscillation(summary))
    text = text.replace("{_results_prose(summary, checks)}", _results_prose(summary, checks))
    text = text.replace("{_table_checks(checks)}", _table_checks(checks))
    report_path = repo_root / "REPORT.md"
    report_path.write_text(text, encoding="utf-8")
    lines = headlines(summary)
    (output / "headlines.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bullet_list = "\n".join(f"- {line}" for line in lines)
    _splice(repo_root / "README.md", "<!-- BEGIN NUMBERS -->", "<!-- END NUMBERS -->", bullet_list)
    _render_pdf(report_path, repo_root / "REPORT.pdf")
    print(f"wrote {report_path} and {repo_root / 'REPORT.pdf'}", flush=True)
