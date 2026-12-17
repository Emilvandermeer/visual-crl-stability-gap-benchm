"""Zero-shot dissimilarity calibration.

``D(m) = 1 - (R_m - R_rand) / (R_0 - R_rand)`` for a reference policy trained at m = 0 and
evaluated, without any adaptation, on the task shifted by magnitude m. D(0) = 0 by definition,
D = 1 means "as bad as random", and values outside [0, 1] are kept.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from stabgap.calibration.reference_policy import (
    load_policy,
    random_return,
    reference_config,
    train_reference,
)
from stabgap.config import load_task_config, provenance
from stabgap.evaluation.rollout import evaluate_policy, fixed_eval_seeds, make_eval_env
from stabgap.shifts.pixel import CALIBRATED_SHIFTS
from stabgap.viz.plots import (
    TASK_LABELS,
    plot_calibration,
    plot_learning_curves,
    shift_label,
    write_csv,
)

# LunarLander gets no pixel agent in this phase.
OBSERVATIONS_BY_TASK = {
    "cartpole": ("state", "pixels"),
    "acrobot": ("state", "pixels"),
    "lunarlander": ("state",),
}


def shift_variants(task: str, observation: str) -> dict[str, dict[str, Any]]:
    """Shift name -> :class:`ShiftWrapper` keyword arguments for one kind of reference policy.

    State policies get the combined physics shift and each parameter group on its own
    (``physics-<group>``); pixel policies get the ``CALIBRATED_SHIFTS``.
    """
    if observation == "pixels":
        return {name: {"shift_type": name} for name in CALIBRATED_SHIFTS}
    variants: dict[str, dict[str, Any]] = {"physics": {"shift_type": "physics"}}
    for group, signs in load_task_config(task)["physics"]["groups"].items():
        variants[f"physics-{group}"] = {
            "shift_type": "physics",
            "physics_params": list(signs),
            "physics_signs": list(signs.values()),
        }
    return variants


def dissimilarity(r_m: np.ndarray, r_0: np.ndarray | float, r_rand: float) -> np.ndarray:
    """``D(m)`` from mean returns; never clipped."""
    return 1.0 - (np.asarray(r_m, float) - r_rand) / (np.asarray(r_0, float) - r_rand)


def bootstrap_ci(values: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    """95% percentile bootstrap CI of the mean over axis 0 (reference seeds), shape (2, ...).

    NaN with fewer than two seeds. With three seeds the interval is close to [min, max].
    """
    values = np.asarray(values, float)
    if len(values) < 2:
        return np.full((2, *values.shape[1:]), np.nan)
    idx = np.random.default_rng(seed).integers(len(values), size=(n_samples, len(values)))
    return np.percentile(values[idx].mean(axis=1), [2.5, 97.5], axis=0)


def crossing(m: Sequence[float], d: Sequence[float], target: float) -> float | None:
    """Smallest m at which the piecewise-linear D(m) first reaches ``target``; None if never."""
    m, d = np.asarray(m, float), np.asarray(d, float)
    if d[0] >= target:
        return float(m[0])
    for i in range(1, len(m)):
        if d[i] >= target:
            return float(m[i - 1] + (target - d[i - 1]) * (m[i] - m[i - 1]) / (d[i] - d[i - 1]))
    return None


# ------------------------------------------------------------------------------ worker processes
def _limit_threads(n: int) -> None:
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(n)


def _eval_job(job: dict[str, Any]) -> list[float]:
    """Episode returns of one checkpoint at one (shift, m); runs in a worker, on the CPU."""
    policy = load_policy(Path(job["checkpoint"]), device="cpu")
    returns = evaluate_policy(
        policy,
        lambda lam: make_eval_env(
            job["task"],
            m=job["m"],
            lam=lam,
            seed=job["shift_seed"],
            observation=job["observation"],
            **job["variant"],
        ),
        1.0,
        job["seeds"],
        job["frame_stack"],
    )
    return returns.tolist()


def _pool(workers: int, threads: int) -> ProcessPoolExecutor:
    # spawn: forking a process that has initialised CUDA or SDL is unsafe.
    return ProcessPoolExecutor(
        workers, mp.get_context("spawn"), initializer=_limit_threads, initargs=(threads,)
    )


# -------------------------------------------------------------------------------------- protocol
def calibrate(
    task: str,
    observation: str,
    calib: dict[str, Any],
    out: Path,
    results_root: Path,
    budget: int | None = None,
    workers: int = 6,
    train_workers: int = 2,
) -> dict[str, Any]:
    """Train (or load) the reference policies, check the gate, and measure D(m).

    Policies below the gate are reported and excluded; if none passes, no D(m) is produced but
    the learning curves are still saved. Writes ``<task>_<shift>.csv``, per-episode returns and
    ``raw/<task>_<observation>.json``, and returns the content of the latter.
    """
    start = time.perf_counter()
    cfg = load_task_config(task)
    ref_cfg = reference_config(task, observation, calib, budget)
    run_cfg = {"calibration": calib, "reference": ref_cfg, "task": cfg}
    seeds = list(range(calib["n_ref_seeds"]))
    print(f"{task}/{observation}: {len(seeds)} reference seed(s)", flush=True)

    r_rand = random_return(task, calib["n_random_episodes"], results_root)
    # Pixel agents share one GPU: training two at once is slower in total, not faster.
    train_workers = 1 if observation == "pixels" else min(train_workers, len(seeds))
    if train_workers > 1:
        with _pool(train_workers, 2) as pool:
            n = len(seeds)
            trained = list(pool.map(train_reference, [ref_cfg] * n, seeds, [results_root] * n))
    else:
        trained = [train_reference(ref_cfg, s, results_root) for s in seeds]
    train_wall = time.perf_counter() - start

    eval_start = time.perf_counter()
    variants = shift_variants(task, observation)
    grid = [float(m) for m in calib["m_grid"][observation]]
    if grid[0] != 0.0 or sorted(set(grid)) != grid:
        raise ValueError("m_grid must be strictly increasing and start at 0")

    def job(i: int, name: str, m: float) -> dict[str, Any]:
        return {
            "checkpoint": str(trained[i][0]),
            "task": task,
            "observation": observation,
            "variant": variants[name],
            "m": m,
            "shift_seed": calib["shift_seed"],
            "seeds": fixed_eval_seeds(calib["n_eval_episodes"]),
            "frame_stack": cfg["frame_stack"],
        }

    result: dict[str, Any] = {
        "task": task,
        "observation": observation,
        "gate": cfg["gate"],
        "r_rand": r_rand,
        "n_eval_episodes": calib["n_eval_episodes"],
        "m_grid": grid,
        "targets": calib["targets"],
        "policies": [],
        "shifts": {},
    }
    first = next(iter(variants))
    with _pool(workers, 1) as pool:
        # All shifts are an exact identity at m = 0, so R_0 is measured once per policy.
        at_zero = list(pool.map(_eval_job, [job(i, first, 0.0) for i in range(len(seeds))]))
        for (path, meta), returns in zip(trained, at_zero, strict=True):
            r_0 = float(np.mean(returns))
            passed = r_0 >= cfg["gate"]
            keys = ("seed", "steps", "stopped_early", "train_seconds", "best_selection_return")
            result["policies"].append(
                {
                    "checkpoint": path.name,
                    "reference_return": r_0,
                    "passed_gate": passed,
                    **{k: meta[k] for k in keys},
                    "history": meta["history"],
                }
            )
            print(
                f"  seed {meta['seed']}: reference return {r_0:.1f}, gate {cfg['gate']}: "
                f"{'PASSED' if passed else 'FAILED, excluded from D(m)'} "
                f"({meta['steps']} steps, {meta['train_seconds']:.0f} s training)",
                flush=True,
            )
        kept = [i for i, p in enumerate(result["policies"]) if p["passed_gate"]]
        jobs = [(i, name, m) for i in kept for name in variants for m in grid[1:]]
        returns = list(pool.map(_eval_job, [job(*j) for j in jobs]))
    by_key = dict(zip(jobs, returns, strict=True))
    by_key |= {(i, name, 0.0): at_zero[i] for i in kept for name in variants}

    if kept:
        episodes = []
        for name in variants:
            per_seed = np.array([[np.mean(by_key[i, name, m]) for m in grid] for i in kept])
            d = dissimilarity(per_seed, per_seed[:, :1], r_rand)
            r_lo, r_hi = bootstrap_ci(per_seed, calib["bootstrap_samples"])
            d_lo, d_hi = bootstrap_ci(d, calib["bootstrap_samples"])
            df = pd.DataFrame({"m": grid})
            for i, row in zip(kept, per_seed, strict=True):
                df[f"return_seed{seeds[i]}"] = row
            df["return_mean"], df["return_lo"], df["return_hi"] = per_seed.mean(0), r_lo, r_hi
            df["D"], df["D_lo"], df["D_hi"] = d.mean(0), d_lo, d_hi
            write_csv(df, out / f"{task}_{name}.csv", run_cfg)
            mean_d = d.mean(0)
            result["shifts"][name] = {
                "D": mean_d.tolist(),
                "D_lo": d_lo.tolist(),
                "D_hi": d_hi.tolist(),
                "calibrated_m": {str(t): crossing(grid, mean_d, t) for t in calib["targets"]},
            }
            episodes += [
                {"shift": name, "m": m, "ref_seed": seeds[i], "eval_seed": s, "return": r}
                for i in kept
                for m in grid
                for s, r in zip(
                    fixed_eval_seeds(calib["n_eval_episodes"]), by_key[i, name, m], strict=True
                )
            ]
        write_csv(pd.DataFrame(episodes), out / "raw" / f"{task}_{observation}.csv", run_cfg)
    else:
        print(f"  SKIPPED {task}/{observation}: no reference policy passed the gate", flush=True)

    result["train_wall_seconds"] = round(train_wall, 1)
    result["eval_wall_seconds"] = round(time.perf_counter() - eval_start, 1)
    result |= provenance(run_cfg)
    path = out / "raw" / f"{task}_{observation}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return result


# ---------------------------------------------------------------------------------------- report
def _load_results(out: Path) -> dict[str, dict[str, dict]]:
    """Task -> observation -> saved result, in canonical order."""
    results: dict[str, dict[str, dict]] = {}
    for task, observations in OBSERVATIONS_BY_TASK.items():
        for obs in observations:
            path = out / "raw" / f"{task}_{obs}.json"
            if path.exists():
                results.setdefault(task, {})[obs] = json.loads(path.read_text())
    return results


def _fmt_m(value: float | None) -> str:
    return "not reached" if value is None else f"{value:.3f}"


def write_report(out: Path) -> list[Path]:
    """Rebuild figures, ``calibrated_magnitudes.yaml`` and ``SUMMARY.md`` from saved results."""
    results = _load_results(out)
    paths, magnitudes, rows, policies, notes = [], {}, [], [], []
    for task, by_obs in results.items():
        label = TASK_LABELS[task]
        source = {obs: r["config_hash"] for obs, r in by_obs.items()}
        panels = {}
        for obs, r in by_obs.items():
            passed = [p for p in r["policies"] if p["passed_gate"]]
            for p in r["policies"]:
                policies.append(
                    f"| {label} | {obs} | {p['seed']} | {p['reference_return']:.1f} | "
                    f"{r['gate']} | {'passed' if p['passed_gate'] else '**failed**'} | "
                    f"{p['steps']:,} | {p['train_seconds'] / 60:.1f} |"
                )
            n = f"{len(passed)}/{len(r['policies'])}"
            if not passed:
                best = max(p["reference_return"] for p in r["policies"])
                notes.append(
                    f"- **{label}, {obs}: skipped.** No reference policy reached the gate of "
                    f"{r['gate']} (best {best:.1f}). See `{task}_learning_curves.png`."
                )
                continue
            if len(passed) < len(r["policies"]):
                notes.append(f"- {label}, {obs}: only {n} reference policies passed the gate.")
            kind = "Observation shifts, pixel" if obs == "pixels" else "Physics shifts, state"
            policies_used = "policy" if len(passed) == 1 else "policies"
            panels[f"{kind} {policies_used} (n = {len(passed)})"] = {
                s: pd.DataFrame({"m": r["m_grid"], **{k: v[k] for k in ("D", "D_lo", "D_hi")}})
                for s, v in r["shifts"].items()
            }
            ref = np.mean([p["reference_return"] for p in passed])
            steps = np.mean([p["steps"] for p in passed])
            for s, v in r["shifts"].items():
                cal = v["calibrated_m"]
                magnitudes.setdefault(task, {})[s] = {
                    f"D={t}": None if x is None else round(x, 3) for t, x in cal.items()
                }
                rows.append(
                    f"| {label} | {shift_label(s)} | {v['D'][-1]:.2f} | "
                    + " | ".join(_fmt_m(x) for x in cal.values())
                    + f" | {ref:.1f} | {n} | {steps:,.0f} |"
                )
        if panels:
            n_ep = max(r["n_eval_episodes"] for r in by_obs.values())
            subtitle = (
                f"n policies that passed the gate, {n_ep} episodes each per point; "
                "bands: 95% bootstrap CI"
            )
            title = f"{label}: zero-shot return loss by shift magnitude"
            paths.append(
                plot_calibration(panels, title, subtitle, out / f"{task}_calibration.png", source)
            )
        histories = {
            obs: {p["seed"]: p["history"] for p in r["policies"]} for obs, r in by_obs.items()
        }
        gate = next(iter(by_obs.values()))["gate"]
        paths.append(
            plot_learning_curves(
                histories,
                gate,
                f"{label}: reference-policy training",
                out / f"{task}_learning_curves.png",
                source,
            )
        )

    sources = {t: {o: r["config_hash"] for o, r in v.items()} for t, v in results.items()}
    meta = provenance(sources)
    targets = next(iter(next(iter(results.values())).values()))["targets"]
    yaml_path = out / "calibrated_magnitudes.yaml"
    yaml_path.write_text(
        "# Shift magnitude m where D(m) first crosses each target (linear interpolation).\n"
        "# null: the target is never reached for m in [0, 1].\n"
        f"# git_hash: {meta['git_hash']}\n# source config hashes: {json.dumps(sources)}\n"
        + yaml.safe_dump(magnitudes, sort_keys=False)
    )
    head = " | ".join(f"m at D = {t}" for t in targets)
    lines = [
        "# Zero-shot dissimilarity calibration",
        "",
        "D(m) = 1 - (R_m - R_rand) / (R_0 - R_rand): 0 means no loss, 1 means as bad as a random "
        "policy. Values are not clipped. Calibrated m is the first crossing, by linear "
        "interpolation.",
        "",
        f"| Task | Shift | D at m = 1 | {head} | Reference return | Seeds passed | Mean steps |",
        "| --- | --- | ---: |" + " ---: |" * len(targets) + " ---: | ---: | ---: |",
        *rows,
        "",
        "## Reference policies",
        "",
        "| Task | Observation | Seed | Return at m = 0 | Gate | Result | Steps | Training (min) |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
        *policies,
    ]
    if notes:
        lines += ["", "## Failed or partial", "", *notes]
    rand = ", ".join(
        f"{TASK_LABELS[t]} {next(iter(v.values()))['r_rand']:.1f}" for t, v in results.items()
    )
    lines += [
        "",
        f"Random-policy return (unshifted task): {rand}.",
        "",
        f"git `{meta['git_hash']}`, {meta['created']}. Full configs are in the CSV headers.",
    ]
    summary = out / "SUMMARY.md"
    summary.write_text("\n".join(lines) + "\n")
    return [*paths, yaml_path, summary]
