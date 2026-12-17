"""Command line: ``python -m stabgap.cli <command>``; see ``--help`` for the commands."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from stabgap.config import task_names
from stabgap.envs import available_tasks


def _tasks(choice: str) -> list[str]:
    if choice != "all":
        return [choice]
    tasks = available_tasks()
    for t in sorted(set(task_names()) - set(tasks)):
        print(f"SKIPPED {t}: Box2D is not installed (see README)")
    return tasks


def cmd_gallery(args: argparse.Namespace) -> None:
    from stabgap.viz.gallery import make_gallery

    for task in _tasks(args.task):
        for path in make_gallery(task, args.out):
            print(f"  wrote {path}")


def cmd_presentation(args: argparse.Namespace) -> None:
    from stabgap.viz.gallery import make_presentation

    for path in make_presentation(_tasks(args.task), args.out):
        print(f"  wrote {path}")


def cmd_bench(args: argparse.Namespace) -> None:
    from stabgap.viz.bench import run_bench

    cost = {
        "n_points": args.eval_points,
        "n_episodes": args.eval_episodes,
        "steps": args.eval_steps,
        "n_tasks": args.eval_tasks,
    }
    run_bench(_tasks(args.task), args.out, args.seconds, cost)


def cmd_calibrate(args: argparse.Namespace) -> None:
    from stabgap.calibration.zero_shot import OBSERVATIONS_BY_TASK, calibrate, write_report
    from stabgap.config import load_calibration_config

    calib = load_calibration_config(quick=args.quick)
    if args.seeds is not None:
        calib["n_ref_seeds"] = args.seeds
    # Quick results go to a subfolder so that they never overwrite a full run.
    out = args.out / "quick" if args.quick else args.out
    start = time.perf_counter()
    for task in _tasks(args.task):
        for obs in OBSERVATIONS_BY_TASK[task]:
            if args.obs in ("all", obs):
                calibrate(
                    task,
                    obs,
                    calib,
                    out,
                    results_root=args.out.parent,
                    budget=args.budget,
                    workers=args.workers,
                    train_workers=args.train_workers,
                )
                write_report(out)  # after every stage, so an interrupted run leaves a report
    summary = out / "SUMMARY.md"
    print(summary.read_text() if summary.exists() else "nothing to calibrate for this selection")
    print(f"finished in {(time.perf_counter() - start) / 60:.1f} min; results in {out}")


def cmd_metrics_demo(args: argparse.Namespace) -> None:
    from stabgap.viz.metrics_demo import metrics_demo

    for path in metrics_demo(args.out):
        print(f"  wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one subcommand per deliverable."""
    parser = argparse.ArgumentParser(prog="stabgap", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    choices = ["all", *task_names()]

    p = sub.add_parser("gallery", help="shift gallery figures")
    p.add_argument("--task", choices=choices, default="all")
    p.add_argument("--out", type=Path, default=Path("results/gallery"))
    p.set_defaults(func=cmd_gallery)

    p = sub.add_parser("presentation", help="16:9 shift figures for slides")
    p.add_argument("--task", choices=choices, default="all")
    p.add_argument("--out", type=Path, default=Path("results/gallery"))
    p.set_defaults(func=cmd_presentation)

    p = sub.add_parser("bench-render", help="render throughput and evaluation cost")
    p.add_argument("--task", choices=choices, default="all")
    p.add_argument("--out", type=Path, default=Path("results/render_bench.md"))
    p.add_argument("--seconds", type=float, default=2.0, help="measurement time per case")
    p.add_argument("--eval-points", type=int, default=590, help="P, evaluations per transition")
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--eval-steps", type=int, default=250, help="T, agent steps per episode")
    p.add_argument("--eval-tasks", type=int, default=3, help="K, tasks evaluated at each point")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("calibrate", help="zero-shot dissimilarity D(m)")
    p.add_argument("--task", choices=choices, default="all")
    p.add_argument("--obs", choices=["all", "state", "pixels"], default="all")
    p.add_argument("--out", type=Path, default=Path("results/calibration"))
    p.add_argument("--quick", action="store_true", help="1 reference seed, 8 episodes per point")
    p.add_argument("--budget", type=int, help="training steps per policy (overrides the config)")
    p.add_argument("--seeds", type=int, help="reference seeds (overrides the config)")
    p.add_argument("--workers", type=int, default=6, help="parallel evaluation processes")
    p.add_argument(
        "--train-workers",
        type=int,
        default=2,
        help="parallel training processes for state policies",
    )
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("metrics-demo", help="metrics on synthetic curves with a known gap")
    p.add_argument("--out", type=Path, default=Path("results/metrics_demo"))
    p.set_defaults(func=cmd_metrics_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
