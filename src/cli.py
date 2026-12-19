"""Unified CLI entrypoint for warehouse-flow-optimization.

Run any pipeline stage, experiment, replay exporter, ERP importer, or dashboard
from a single command::

    python -m src.cli compare --workers 8
    python -m src.cli loading-study --reps 3 --workers 8
    python -m src.cli replay-export tests/fixtures/replay_mini --out ./out
    python -m src.cli dashboard
"""

from __future__ import annotations

import argparse
import runpy
import subprocess
import sys
from pathlib import Path

__all__ = ["COMMANDS", "build_parser", "main"]

COMMANDS: dict[str, tuple[str, str]] = {
    "calibrate": ("src.calibration.fit_parameters", "Download, clean, and fit demand parameters"),
    "generate": ("src.simulation.generate", "Generate simulation dataset tables"),
    "evaluate": ("src.models.evaluate", "Evaluate ML-1, ML-2, and ML-3 against baselines"),
    "compare": ("src.experiments.run_comparison", "Run scenario comparison and ablation"),
    "dispatch-study": ("src.experiments.dispatch_study", "Run dispatch rule comparison"),
    "stress-test": ("src.experiments.stress_test", "Run robustness stress tests"),
    "load-curve": ("src.experiments.load_curve", "Run arrival-rate capacity sweep"),
    "loading-study": ("src.experiments.loading_study", "Run loading crew & cross-training study"),
    "slotting-study": ("src.experiments.slotting_study", "Run slotting horizon backtest & affinity study"),
    "ml3-study": ("src.experiments.ml3_study", "Run ML-3 calibration & on-policy study"),
    "routing-reslotting-study": (
        "src.experiments.routing_reslotting_study",
        "Run Or-opt/congestion routing and costed rolling re-slotting study",
    ),
    "operations-study": (
        "src.experiments.operations_study",
        "Run wave schedule, zone picking, shared labor, and replenishment study",
    ),
    "profile-study": (
        "src.experiments.profile_and_bottleneck_study",
        "Run proactive replenishment, load-balanced zones, and B2C vs B2B study",
    ),
    "report": (
        "src.reporting.executive",
        "Generate standalone HTML/Markdown/JSON executive summary report",
    ),
    "replay-export": ("src.replay.export", "Export replay.json and offline replay.html"),
    "erp-import": ("src.erp.io", "Import and validate ERP CSV tables"),
    "api": ("src.api.app", "Launch the Starlette/Uvicorn REST API server"),
    "dashboard": ("app/dashboard.py", "Launch the interactive Streamlit dashboard"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Unified CLI for Warehouse Flow Optimization.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args, remainder = parser.parse_known_args(argv)
    target, _ = COMMANDS[args.command]

    if args.command == "dashboard":
        dash_path = Path(__file__).resolve().parents[1] / target
        cmd = [sys.executable, "-m", "streamlit", "run", str(dash_path), *remainder]
        raise SystemExit(subprocess.call(cmd))

    sys.argv = [target, *remainder]
    runpy.run_module(target, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
