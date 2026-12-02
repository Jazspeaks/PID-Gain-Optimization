"""Command-line interface for the PID gain optimisation project.

Usage
-----
    python main.py --mode quick
    python main.py --mode benchmark
    python main.py --mode benchmark --skip-sensitivity
    python main.py --mode robustness
    python main.py --mode figures
    python main.py --mode report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# make ``src`` importable when running from the repo root
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pid_optimization.utils import get_logger, load_config  # noqa: E402

logger = get_logger("main")


def _config_path(mode: str, override: str | None) -> str:
    if override:
        return override
    if mode == "quick":
        return "configs/quick.yaml"
    return "configs/benchmark.yaml"


def main(argv=None):
    ap = argparse.ArgumentParser(description="PID gain optimisation framework")
    ap.add_argument("--mode", default="quick",
                    choices=["quick", "benchmark", "robustness", "figures", "report", "all"])
    ap.add_argument("--config", default=None, help="path to a YAML config")
    ap.add_argument("--no-resume", action="store_true", help="do not resume from checkpoint")
    ap.add_argument("--skip-sensitivity", action="store_true",
                    help="benchmark mode: skip the 100/300/500 budget sweep")
    ap.add_argument("--budget", type=int, default=None, help="override main budget")
    args = ap.parse_args(argv)

    if args.mode in ("quick", "benchmark"):
        from pid_optimization.experiment import run_experiment
        cfg_path = _config_path(args.mode, args.config)
        cfg = load_config(cfg_path)
        if args.budget:
            cfg["experiment"]["main_budget"] = args.budget
        logger.info("Running %s mode with %s", args.mode, cfg_path)
        run_experiment(cfg, mode=args.mode, budget_sensitivity=False, resume=not args.no_resume)
        if args.mode == "benchmark" and not args.skip_sensitivity:
            logger.info("Running budget-sensitivity sweep (100/300/500)...")
            run_experiment(cfg, mode=args.mode, budget_sensitivity=True, resume=not args.no_resume)
        return

    # analysis modes use an existing runs file (prefer benchmark, fall back to quick)
    from pid_optimization.analysis import generate_outputs
    cfg = load_config(args.config or "configs/benchmark.yaml")
    results_dir = ROOT / "results" / "tables"
    mode = "benchmark" if (results_dir / "runs_benchmark.csv").exists() else "quick"
    if args.mode == "robustness":
        generate_outputs(cfg, mode=mode, budget=args.budget or cfg["experiment"]["main_budget"],
                         detail_plants=[], do_robustness=True, do_surrogates=False)
    elif args.mode == "figures":
        generate_outputs(cfg, mode=mode, budget=args.budget or cfg["experiment"]["main_budget"])
    elif args.mode == "report":
        from pid_optimization.report import build_report
        generate_outputs(cfg, mode=mode, budget=args.budget or cfg["experiment"]["main_budget"])
        build_report(cfg, mode=mode, budget=args.budget or cfg["experiment"]["main_budget"])
    elif args.mode == "all":
        from pid_optimization.report import build_report
        run_experiment(cfg, mode="benchmark", budget_sensitivity=True, resume=not args.no_resume)
        generate_outputs(cfg, mode="benchmark", budget=cfg["experiment"]["main_budget"])
        build_report(cfg, mode="benchmark", budget=cfg["experiment"]["main_budget"])


if __name__ == "__main__":
    main()