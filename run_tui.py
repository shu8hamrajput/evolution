#!/usr/bin/env python3
"""
run_tui.py  —  Textual TUI entry point for the causal world simulator.

Usage
-----
    python run_tui.py                                    # scenario picker
    python run_tui.py scenarios/sandbox.json             # jump to simulation
    python run_tui.py scenarios/sandbox.json --intervene # with injection
    python run_tui.py scenarios/sandbox.json --no-summary --generations 2

    # Fork comparison — opens ComparisonScreen after running all branches
    python run_tui.py scenarios/sandbox.json \\
      --fork "baseline" \\
      --fork "peaceful|iron_kingdom.aggression=0.30"

    # Load a saved comparison
    python run_tui.py --compare results/comparison.json

The console CLI (run_scenario.py) and run_fork.py remain unchanged.

Requires
--------
    pip install anthropic pydantic textual
    ANTHROPIC_API_KEY env var
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

try:
    from textual.app import App
except ImportError:
    sys.exit(
        "textual not installed — run:  pip install textual\n"
        "Console mode still works:     python run_scenario.py"
    )

try:
    import anthropic
except ImportError:
    sys.exit("anthropic not installed — run:  pip install anthropic")

from scenario.runner import load_scenario
from scenario.models import PersonalityMode
from tui.app import SimulationApp


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Causal world simulator — Textual TUI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python run_tui.py
  python run_tui.py scenarios/sandbox.json
  python run_tui.py scenarios/sandbox.json --intervene
  python run_tui.py scenarios/sandbox.json --generations 5 --no-summary
        """,
    )
    p.add_argument(
        "scenario",
        nargs="?",
        default=None,
        help="Path to scenario JSON (opens picker if omitted)",
    )
    p.add_argument(
        "--generations", type=int, default=None,
        help="Override number of generations to run",
    )
    p.add_argument(
        "--personality-mode",
        choices=["fixed", "evolve", "reassign"],
        default=None,
    )
    p.add_argument(
        "--intervene", action="store_true",
        help="Pause after each generation for event injection",
    )
    p.add_argument(
        "--no-summary", action="store_true",
        help="Skip LLM narrative summaries (faster)",
    )
    p.add_argument(
        "--fork", action="append", dest="forks", default=[],
        metavar="SPEC",
        help="Fork spec string — triggers comparison mode (repeatable, min 2)",
    )
    p.add_argument(
        "--compare", default=None, metavar="PATH",
        help="Load a saved comparison JSON and show ComparisonScreen directly",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # ── Load saved comparison ────────────────────────────────────────
    if args.compare:
        from scenario.fork import load_results
        from tui.screens.comparison import ComparisonScreen

        path = Path(args.compare)
        if not path.exists():
            sys.exit(f"Comparison file not found: {path}")
        results, scenario = load_results(path)

        class _CompareApp(SimulationApp):
            def on_mount(self) -> None:
                self.push_screen(ComparisonScreen(results, scenario))

        _CompareApp().run()
        return

    # ── Fork comparison mode ─────────────────────────────────────────
    if args.forks:
        if len(args.forks) < 2:
            sys.exit("At least 2 --fork specs required.")

        if not args.scenario:
            sys.exit("--scenario is required when using --fork.")

        path = Path(args.scenario)
        if not path.exists():
            sys.exit(f"Scenario file not found: {path}")
        scenario = load_scenario(path)
        if args.personality_mode:
            scenario = scenario.model_copy(
                update={"personality_mode": PersonalityMode(args.personality_mode)}
            )

        from scenario.models import WorldSnapshot
        from scenario.fork import parse_fork_spec, run_all_branches
        from tui.screens.comparison import ComparisonScreen

        fork_point = WorldSnapshot(
            generation=0,
            actors={a.id: a for a in scenario.actors},
        )
        specs = []
        for raw in args.forks:
            try:
                specs.append(parse_fork_spec(raw, fork_point))
            except ValueError as e:
                sys.exit(f"Invalid fork spec {raw!r}: {e}")

        # Run branches (blocking — outside TUI, then show results)
        print("\nRunning fork branches (this may take a while)…")
        results = run_all_branches(
            scenario=scenario,
            specs=specs,
            from_snapshot=fork_point,
            generations=args.generations or scenario.max_generations,
            client=anthropic.Anthropic(),
            skip_summary=args.no_summary,
            verbose=True,
        )

        class _ForkApp(SimulationApp):
            def on_mount(self) -> None:
                self.push_screen(ComparisonScreen(results, scenario))

        _ForkApp().run()
        return

    # ── Normal simulation mode ───────────────────────────────────────
    scenario = None
    if args.scenario:
        path = Path(args.scenario)
        if not path.exists():
            sys.exit(f"Scenario file not found: {path}")
        scenario = load_scenario(path)
        if args.personality_mode:
            scenario = scenario.model_copy(
                update={"personality_mode": PersonalityMode(args.personality_mode)}
            )

    app = SimulationApp(
        scenario=scenario,
        intervene=args.intervene,
        skip_summary=args.no_summary,
        generations=args.generations,
    )
    app.run()


if __name__ == "__main__":
    main()
