#!/usr/bin/env python3
"""
run_fork.py  —  Fork the same scenario multiple times and compare outcomes.

Each --fork flag defines one branch. The branches share the same starting
point, then evolve independently. At the end a side-by-side comparison
and a divergence analysis are printed.

Usage
-----
    # Fork from generation 0 (default)
    python run_fork.py --scenario scenarios/sandbox.json \\
      --fork "baseline" \\
      --fork "peaceful|iron_kingdom.aggression=0.30"

    # Three-way comparison
    python run_fork.py --scenario scenarios/sandbox.json \\
      --fork "baseline" \\
      --fork "iron_kingdom.aggression=0.30" \\
      --fork "merchant_republic.charisma=0.95" \\
      --generations 4

    # Fork from a saved run at generation 2
    python run_fork.py --from-run results/run.json --from-generation 2 \\
      --fork "baseline" \\
      --fork "inject:A plague hits the valley"

    # Save full comparison to JSON and skip analysis
    python run_fork.py --scenario scenarios/sandbox.json \\
      --fork "baseline" \\
      --fork "iron_kingdom.aggression=0.30" \\
      --output results/comparison.json \\
      --no-analysis

Fork spec syntax
----------------
    baseline                           no changes, label = baseline
    iron_kingdom.aggression=0.30       one trait change (auto-label)
    peaceful|iron_kingdom.aggression=0.30    explicit label | mutation
    iron_kingdom.aggression=0.30,charisma=0.50   two trait changes
    inject:A plague hits               inject event, affects all actors
    inject:A plague hits:ak1+ak2       inject event, specific actors (+ separated)
    plague|inject:A plague hits        label + inject

Requires
--------
    pip install anthropic pydantic
    ANTHROPIC_API_KEY env var
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

try:
    import anthropic
except ImportError:
    sys.exit("anthropic not installed — run:  pip install anthropic")

from scenario.runner import load_scenario
from scenario.models import PersonalityMode, WorldSnapshot
from scenario.fork import (
    ForkResult, ForkSpec, parse_fork_spec,
    run_all_branches, generate_divergence_analysis, save_results, load_results,
)
from display.comparison import format_comparison_plain


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fork a scenario and compare outcomes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python run_fork.py --scenario scenarios/sandbox.json \\
    --fork "baseline" \\
    --fork "peaceful|iron_kingdom.aggression=0.30"

  python run_fork.py --from-run results/run.json --from-generation 2 \\
    --fork "baseline" \\
    --fork "inject:A drought hits"
        """,
    )
    p.add_argument("--scenario", default="scenarios/sandbox.json",
                   help="Scenario JSON path (ignored if --from-run is set)")
    p.add_argument("--from-run", default=None,
                   help="Path to a saved run JSON — fork from a past run")
    p.add_argument("--from-generation", type=int, default=0,
                   help="Which generation to fork from (default: 0)")
    p.add_argument("--fork", action="append", dest="forks", default=[],
                   metavar="SPEC",
                   help="Fork spec string (repeatable, min 2, max 5)")
    p.add_argument("--generations", type=int, default=None,
                   help="Generations to run per branch (default: from scenario)")
    p.add_argument("--personality-mode",
                   choices=["fixed", "evolve", "reassign"], default=None)
    p.add_argument("--no-summary", action="store_true",
                   help="Skip LLM narrative summaries (faster)")
    p.add_argument("--no-analysis", action="store_true",
                   help="Skip divergence analysis LLM call")
    p.add_argument("--output", default=None,
                   help="Save comparison JSON to this path")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-branch generation output")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Load fork-point snapshot
# ---------------------------------------------------------------------------

def _get_fork_point(args: argparse.Namespace, scenario) -> WorldSnapshot:
    """Return the WorldSnapshot to fork from."""
    if args.from_run:
        path = Path(args.from_run)
        if not path.exists():
            sys.exit(f"Run file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        snapshots = [WorldSnapshot.model_validate(s) for s in data["snapshots"]]
        gen = args.from_generation
        snap = next((s for s in snapshots if s.generation == gen), None)
        if snap is None:
            available = [s.generation for s in snapshots]
            sys.exit(f"Generation {gen} not found in run. Available: {available}")
        return snap
    else:
        # Generation 0 = initial state from scenario
        return WorldSnapshot(
            generation=0,
            actors={a.id: a for a in scenario.actors},
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    if len(args.forks) < 2:
        sys.exit("At least 2 --fork specs required.")
    if len(args.forks) > 5:
        sys.exit("Maximum 5 --fork specs (output becomes unreadable beyond that).")

    # Load scenario
    scenario_path = Path(args.scenario)
    if not scenario_path.exists() and not args.from_run:
        sys.exit(f"Scenario file not found: {scenario_path}")

    if args.from_run:
        run_data = json.loads(Path(args.from_run).read_text(encoding="utf-8"))
        from scenario.models import Scenario
        scenario = Scenario.model_validate(run_data["scenario"])
    else:
        scenario = load_scenario(scenario_path)

    if args.personality_mode:
        scenario = scenario.model_copy(
            update={"personality_mode": PersonalityMode(args.personality_mode)}
        )

    # Get fork point
    fork_point = _get_fork_point(args, scenario)

    # Parse fork specs
    specs: list[ForkSpec] = []
    for raw in args.forks:
        try:
            specs.append(parse_fork_spec(raw, fork_point))
        except ValueError as e:
            sys.exit(f"Invalid fork spec {raw!r}: {e}")

    generations = args.generations or scenario.max_generations
    client = anthropic.Anthropic()

    # Run all branches
    results = run_all_branches(
        scenario=scenario,
        specs=specs,
        from_snapshot=fork_point,
        generations=generations,
        client=client,
        skip_summary=args.no_summary,
        verbose=not args.quiet,
    )

    # Divergence analysis
    analysis = ""
    if not args.no_analysis:
        print("\n  Generating divergence analysis…")
        try:
            analysis = generate_divergence_analysis(results, scenario, client)
        except Exception as e:
            print(f"  (analysis failed: {e})")

    # Print comparison
    comparison = format_comparison_plain(results, scenario, analysis)
    print(comparison)

    # Save
    if args.output:
        save_results(results, scenario, args.output)
        print(f"\nComparison saved to {args.output}")


if __name__ == "__main__":
    main()
