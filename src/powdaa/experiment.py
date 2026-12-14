"""Run the seeded study, write tables, figures, and the technical report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from powdaa.analysis import AnalyticalResult, run_analytical
from powdaa.config import RULE_ORDER, StudyConfig
from powdaa.metrics import WindowSpec, evaluate, rolling_mean
from powdaa.plotting import plot_all
from powdaa.report import write_report
from powdaa.rules import make_controller
from powdaa.schedules import Constant, Schedule, SquareWave, Step
from powdaa.simulate import Trace, simulate


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str
    schedule: Schedule
    eval_start: float
    eval_end: float
    h_before: float
    h_after: float
    period: float | None = None


def build_scenarios(cfg: StudyConfig) -> list[Scenario]:
    shock = cfg.shock_time
    scenarios = [
        Scenario(
            "constant",
            "constant",
            Constant(1.0),
            shock,
            shock + cfg.horizon_constant,
            1.0,
            1.0,
        ),
        Scenario(
            "drop",
            "step",
            Step(shock, 1.0, cfg.drop_factor),
            shock,
            shock + cfg.horizon_drop,
            1.0,
            cfg.drop_factor,
        ),
        Scenario(
            "rise",
            "step",
            Step(shock, 1.0, cfg.rise_factor),
            shock,
            shock + cfg.horizon_rise,
            1.0,
            cfg.rise_factor,
        ),
    ]
    for period in cfg.square_periods:
        days = int(round(period / 86_400.0))
        end = cfg.square_n_periods * period
        start = cfg.square_skip_periods * period
        scenarios.append(
            Scenario(
                f"square{days}",
                "square",
                SquareWave(period, cfg.square_high, cfg.square_low),
                start,
                end,
                cfg.square_high,
                cfg.square_low,
                period=period,
            )
        )
    return scenarios


def _rng(cfg: StudyConfig, *parts: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(cfg.stream(*parts)))


def _quantiles(samples: list[np.ndarray]) -> dict[str, np.ndarray]:
    stack = np.vstack(samples)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {
            "median": np.nanmedian(stack, axis=0),
            "q25": np.nanpercentile(stack, 25, axis=0),
            "q75": np.nanpercentile(stack, 75, axis=0),
        }


def _locf(event_t: np.ndarray, event_v: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    out = np.full(query_t.shape, np.nan)
    if len(event_t) == 0:
        return out
    idx = np.searchsorted(event_t, query_t, side="right") - 1
    ok = idx >= 0
    out[ok] = event_v[idx[ok]]
    return out


def _grid(duration: float, step: float) -> np.ndarray:
    n = int(math.floor(duration / step))
    return np.arange(n + 1, dtype=float) * step


def _rolling_curve(trace: Trace, scenario: Scenario, cfg: StudyConfig, grid: np.ndarray) -> np.ndarray:
    mask = (trace.time > scenario.eval_start) & (trace.time <= scenario.eval_end + 1e-6)
    times = trace.time[mask]
    intervals = trace.interval[mask]
    rolled = rolling_mean(intervals, cfg.rolling)
    if len(rolled) == 0:
        return np.full(grid.shape, np.nan)
    rolled_t = times[cfg.rolling - 1 :]
    return _locf(rolled_t, rolled, scenario.eval_start + grid)


def _difficulty_curve(trace: Trace, scenario: Scenario, grid: np.ndarray) -> np.ndarray:
    query = scenario.eval_start + grid
    idx = np.searchsorted(trace.time, query, side="right") - 1
    out = np.full(grid.shape, np.nan)
    before = idx < 0
    out[before] = 1.0
    ok = idx >= 0
    out[ok] = trace.next_difficulty[idx[ok]]
    return out


def _phase_means(trace: Trace, scenario: Scenario, cfg: StudyConfig) -> tuple[np.ndarray, np.ndarray]:
    assert scenario.period is not None
    mask = (trace.time > scenario.eval_start) & (trace.time <= scenario.eval_end + 1e-6)
    times = trace.time[mask]
    phase = np.mod(times, scenario.period) / scenario.period
    edges = np.linspace(0.0, 1.0, cfg.phase_bins + 1)
    interval_means = np.full(cfg.phase_bins, np.nan)
    difficulty_means = np.full(cfg.phase_bins, np.nan)
    for b in range(cfg.phase_bins):
        if b < cfg.phase_bins - 1:
            chosen = (phase >= edges[b]) & (phase < edges[b + 1])
        else:
            chosen = (phase >= edges[b]) & (phase <= edges[b + 1])
        if np.any(chosen):
            interval_means[b] = float(np.mean(trace.interval[mask][chosen]))
            difficulty_means[b] = float(np.mean(trace.difficulty[mask][chosen]))
    return interval_means, difficulty_means


def _stat(values: list[float]) -> dict:
    array = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if len(array) == 0:
        return {"mean": None, "se": None, "median": None, "q25": None, "q75": None, "n": 0}
    sd = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(np.mean(array)),
        "se": sd / math.sqrt(len(array)),
        "median": float(np.median(array)),
        "q25": float(np.percentile(array, 25)),
        "q75": float(np.percentile(array, 75)),
        "n": int(len(array)),
    }


def _aggregate(rows: list[dict], scenario: Scenario, rule_name: str) -> dict:
    def col(key: str) -> list[float]:
        return [float(row[key]) for row in rows]

    recovery_flags = [row["recovery_censored"] for row in rows if math.isfinite(row["recovery_censored"])]
    settle_flags = [row["settle_censored"] for row in rows if math.isfinite(row["settle_censored"])]
    observed_recovery = [
        float(row["recovery_seconds"])
        for row in rows
        if row["recovery_censored"] == 0.0 and math.isfinite(row["recovery_seconds"])
    ]
    observed_settle = [
        float(row["settle_seconds"])
        for row in rows
        if row["settle_censored"] == 0.0 and math.isfinite(row["settle_seconds"])
    ]
    summary = {
        "scenario": scenario.name,
        "kind": scenario.kind,
        "rule": rule_name,
        "n_reps": len(rows),
        "horizon_seconds": scenario.eval_end - scenario.eval_start,
        "h_before": scenario.h_before,
        "h_after": scenario.h_after,
        "mean_interval": _stat(col("mean_interval")),
        "rel_bias": _stat(col("rel_bias")),
        "rolling_rms": _stat(col("rolling_rms")),
        "rolling_rms_tail": _stat(col("rolling_rms_tail")),
        "recovery_seconds": _stat(observed_recovery),
        "recovery_censored": int(sum(flag == 1.0 for flag in recovery_flags)),
        "recovery_applicable": int(len(recovery_flags)),
        "settle_seconds": _stat(observed_settle),
        "settle_censored": int(sum(flag == 1.0 for flag in settle_flags)),
        "settle_applicable": int(len(settle_flags)),
        "overshoot": _stat(col("overshoot")),
        "difficulty_cv": _stat(col("difficulty_cv")),
        "tracking_rmse": _stat(col("tracking_rmse")),
        "state_gap": _stat(col("state_gap")),
        "state_gap_norm": _stat(col("state_gap_norm")),
        "mean_interval_high": _stat(col("mean_interval_high")),
        "mean_interval_low": _stat(col("mean_interval_low")),
        "mean_difficulty_high": _stat(col("mean_difficulty_high")),
        "mean_difficulty_low": _stat(col("mean_difficulty_low")),
        "clamp_events": _stat(col("clamp_events")),
        "n_blocks": _stat(col("n_blocks")),
    }
    return summary


METRIC_FIELDS = [
    "mean_interval",
    "rel_bias",
    "rolling_rms",
    "rolling_rms_tail",
    "recovery_seconds",
    "recovery_censored",
    "settle_seconds",
    "settle_censored",
    "overshoot",
    "difficulty_cv",
    "tracking_rmse",
    "state_gap",
    "state_gap_norm",
    "mean_interval_high",
    "mean_interval_low",
    "mean_difficulty_high",
    "mean_difficulty_low",
    "clamp_events",
    "n_blocks",
    "n_difficulty_changes",
    "covered",
]


def run_study(cfg: StudyConfig) -> dict:
    scenarios = build_scenarios(cfg)
    replications: list[dict] = []
    summary: list[dict] = []
    step_interval: dict = {}
    step_difficulty: dict = {}
    squares: dict = {}
    constant_difficulty: dict = {}
    curve_rows: list[dict] = []

    started = time.perf_counter()
    for s_index, scenario in enumerate(scenarios):
        duration = scenario.eval_end - scenario.eval_start
        grid = _grid(duration, cfg.grid_step)
        rule_interval: dict = {}
        rule_difficulty: dict = {}
        rule_phase_interval: dict = {}
        rule_phase_difficulty: dict = {}
        for r_index, rule_name in enumerate(RULE_ORDER):
            tick = time.perf_counter()
            rep_metrics = []
            interval_samples = []
            difficulty_samples = []
            phase_intervals = []
            phase_difficulties = []
            for rep in range(cfg.n_reps):
                trace = simulate(
                    make_controller(rule_name, cfg.tau),
                    scenario.schedule,
                    cfg.tau,
                    scenario.eval_end,
                    _rng(cfg, 1, s_index, r_index, rep),
                )
                window = WindowSpec(
                    eval_start=scenario.eval_start,
                    eval_end=scenario.eval_end,
                    tau=cfg.tau,
                    rolling=cfg.rolling,
                    sustain=cfg.sustain,
                    settle_blocks=cfg.settle_blocks,
                    epsilon=cfg.epsilon,
                    tail_seconds=min(cfg.tail_seconds, duration),
                    kind="step" if scenario.kind == "step" else scenario.kind,
                    h_before=scenario.h_before,
                    h_after=scenario.h_after,
                    square_high=cfg.square_high if scenario.kind == "square" else None,
                    square_low=cfg.square_low if scenario.kind == "square" else None,
                )
                # Constant hash rate is not a step. Square is not a step.
                if scenario.kind == "constant":
                    window = WindowSpec(
                        eval_start=scenario.eval_start,
                        eval_end=scenario.eval_end,
                        tau=cfg.tau,
                        rolling=cfg.rolling,
                        sustain=cfg.sustain,
                        settle_blocks=cfg.settle_blocks,
                        epsilon=cfg.epsilon,
                        tail_seconds=min(cfg.tail_seconds, duration),
                        kind="constant",
                        h_before=1.0,
                        h_after=1.0,
                    )
                metrics = evaluate(trace, window)
                if metrics["covered"] < 1.0:
                    raise RuntimeError(
                        f"{scenario.name}/{rule_name} rep {rep} ended at "
                        f"{trace.time[-1]:.0f}s before {scenario.eval_end:.0f}s"
                    )
                row = {"scenario": scenario.name, "rule": rule_name, "rep": rep}
                row.update(metrics)
                replications.append(row)
                rep_metrics.append(metrics)
                interval_samples.append(_rolling_curve(trace, scenario, cfg, grid))
                difficulty_samples.append(_difficulty_curve(trace, scenario, grid))
                if scenario.kind == "square":
                    iv, diff = _phase_means(trace, scenario, cfg)
                    phase_intervals.append(iv)
                    phase_difficulties.append(diff)
            summary.append(_aggregate(rep_metrics, scenario, rule_name))
            rule_interval[rule_name] = _quantiles(interval_samples)
            rule_difficulty[rule_name] = _quantiles(difficulty_samples)
            if scenario.kind == "square":
                rule_phase_interval[rule_name] = _quantiles(phase_intervals)
                rule_phase_difficulty[rule_name] = _quantiles(phase_difficulties)
            elapsed = time.perf_counter() - tick
            mean_block = summary[-1]["mean_interval"]["mean"]
            print(
                f"{scenario.name:10s} {rule_name:8s}  "
                f"mean interval {mean_block/60:.2f} min  ({elapsed:.1f}s)",
                flush=True,
            )
        days = grid / 86_400.0
        if scenario.kind in {"step", "constant"}:
            for name in RULE_ORDER:
                for series_name, series in (
                    ("rolling_seconds", rule_interval[name]),
                    ("difficulty", rule_difficulty[name]),
                ):
                    for i, t_days in enumerate(days):
                        curve_rows.append(
                            {
                                "scenario": scenario.name,
                                "rule": name,
                                "series": series_name,
                                "t_days": float(t_days),
                                "median": float(series["median"][i]),
                                "q25": float(series["q25"][i]),
                                "q75": float(series["q75"][i]),
                            }
                        )
        if scenario.kind == "step":
            step_interval[scenario.name] = {"days": days, "rules": rule_interval}
            step_difficulty[scenario.name] = {"days": days, "rules": rule_difficulty}
        if scenario.name == "constant":
            constant_difficulty = {"days": days, "rules": rule_difficulty}
        if scenario.kind == "square":
            phase = (np.arange(cfg.phase_bins) + 0.5) / cfg.phase_bins
            squares[scenario.name] = {
                "phase": phase,
                "period_days": scenario.period / 86_400.0,
                "tau": cfg.tau,
                "high": cfg.square_high,
                "low": cfg.square_low,
                "rules": {
                    name: {
                        "interval": rule_phase_interval[name],
                        "difficulty": rule_phase_difficulty[name],
                    }
                    for name in RULE_ORDER
                },
            }
            for name in RULE_ORDER:
                for series_name, series in (
                    ("phase_interval", rule_phase_interval[name]),
                    ("phase_difficulty", rule_phase_difficulty[name]),
                ):
                    for i, p in enumerate(phase):
                        curve_rows.append(
                            {
                                "scenario": scenario.name,
                                "rule": name,
                                "series": series_name,
                                "t_days": float(p * scenario.period / 86_400.0),
                                "median": float(series["median"][i]),
                                "q25": float(series["q25"][i]),
                                "q75": float(series["q75"][i]),
                            }
                        )

    print("analytical checks", flush=True)
    analytical = run_analytical(cfg, lambda *parts: _rng(cfg, *parts))
    print(f"study finished in {time.perf_counter() - started:.1f}s", flush=True)
    return {
        "config": cfg,
        "replications": replications,
        "summary": summary,
        "curves": curve_rows,
        "bundle": {
            "tau": cfg.tau,
            "epsilon": cfg.epsilon,
            "step_interval": step_interval,
            "step_difficulty": step_difficulty,
            "square": squares,
            "constant_difficulty": constant_difficulty,
            "analytical": analytical,
            "summary": summary,
        },
        "analytical": analytical,
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            encoded = {}
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, float) and not math.isfinite(value):
                    encoded[key] = ""
                else:
                    encoded[key] = value
            writer.writerow(encoded)


def _flat_summary(summary: list[dict]) -> list[dict]:
    flat = []
    stat_names = [
        "mean_interval",
        "rel_bias",
        "rolling_rms",
        "rolling_rms_tail",
        "overshoot",
        "difficulty_cv",
        "tracking_rmse",
        "state_gap",
        "state_gap_norm",
        "clamp_events",
        "n_blocks",
        "mean_interval_high",
        "mean_interval_low",
        "mean_difficulty_high",
        "mean_difficulty_low",
    ]
    for row in summary:
        out = {
            "scenario": row["scenario"],
            "kind": row["kind"],
            "rule": row["rule"],
            "n_reps": row["n_reps"],
            "horizon_seconds": row["horizon_seconds"],
            "recovery_median": (row["recovery_seconds"]["median"] or ""),
            "recovery_q25": (row["recovery_seconds"]["q25"] or ""),
            "recovery_q75": (row["recovery_seconds"]["q75"] or ""),
            "recovery_censored": row["recovery_censored"],
            "recovery_applicable": row["recovery_applicable"],
            "settle_median": (row["settle_seconds"]["median"] or ""),
            "settle_q25": (row["settle_seconds"]["q25"] or ""),
            "settle_q75": (row["settle_seconds"]["q75"] or ""),
            "settle_censored": row["settle_censored"],
            "settle_applicable": row["settle_applicable"],
        }
        for name in stat_names:
            stat = row[name]
            out[f"{name}_mean"] = stat["mean"] if stat["mean"] is not None else ""
            out[f"{name}_se"] = stat["se"] if stat["se"] is not None else ""
            out[f"{name}_median"] = stat["median"] if stat["median"] is not None else ""
        flat.append(out)
    return flat


def write_outputs(study: dict, output: Path, repo_root: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    tables = output / "tables"
    cfg: StudyConfig = study["config"]
    analytical: AnalyticalResult = study["analytical"]

    _write_csv(
        tables / "replications.csv",
        study["replications"],
        ["scenario", "rule", "rep", *METRIC_FIELDS],
    )
    flat = _flat_summary(study["summary"])
    _write_csv(tables / "summary.csv", flat, list(flat[0].keys()))
    _write_csv(
        tables / "curves.csv",
        study["curves"],
        ["scenario", "rule", "series", "t_days", "median", "q25", "q75"],
    )
    _write_csv(
        tables / "analytical_checks.csv",
        analytical.rows,
        ["check", "predicted", "estimate", "se", "abs_error", "n"],
    )
    with (tables / "asert_path.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["block", "mean_log_error", "q25", "q75", "skeleton"])
        for i, block in enumerate(analytical.asert_block):
            writer.writerow(
                [
                    int(block),
                    float(analytical.asert_mean_y[i]),
                    float(analytical.asert_q25[i]),
                    float(analytical.asert_q75[i]),
                    float(analytical.asert_skeleton[i]),
                ]
            )
    with (tables / "cold_start.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["height", *RULE_ORDER])
        for i, height in enumerate(analytical.cold_height):
            writer.writerow(
                [int(height), *[float(analytical.cold_median_difficulty[name][i]) for name in RULE_ORDER]]
            )

    payload = {
        "seed": cfg.seed,
        "n_reps": cfg.n_reps,
        "tau": cfg.tau,
        "epsilon": cfg.epsilon,
        "rolling": cfg.rolling,
        "sustain": cfg.sustain,
        "settle_blocks": cfg.settle_blocks,
        "shock_time": cfg.shock_time,
        "numpy": np.__version__,
        "summary": _jsonable(study["summary"]),
        "analytical": _jsonable(analytical.rows),
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_all(study["bundle"], output)
    write_report(payload, repo_root, output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the difficulty-adjustment simulation study.")
    parser.add_argument("--output", default="results", help="Directory for tables, plots, and summary.json")
    parser.add_argument("--reps", type=int, default=None, help="Replications per scenario and rule")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild REPORT.md and REPORT.pdf from results/summary.json",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    output = Path(args.output)
    if not output.is_absolute():
        output = repo_root / output
    if args.report_only:
        payload = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        write_report(payload, repo_root, output)
        return
    cfg = StudyConfig(
        seed=args.seed if args.seed is not None else StudyConfig.seed,
        n_reps=args.reps if args.reps is not None else StudyConfig.n_reps,
    )
    study = run_study(cfg)
    write_outputs(study, output, repo_root)
