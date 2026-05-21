#!/usr/bin/env python3
"""
run_scenario.py  —  CLI for the causal world simulator.

Loads a scenario JSON file, runs the cause-effect cascade for N generations,
and prints the evolving world state with a final historian summary.

Usage
-----
    python run_scenario.py                                   # sandbox, 3 generations
    python run_scenario.py --scenario scenarios/sandbox.json
    python run_scenario.py --generations 5
    python run_scenario.py --personality-mode evolve
    python run_scenario.py --output results/run1.json        # save full history
    python run_scenario.py --no-summary                      # skip LLM summaries (faster)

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

from scenario.intervene import make_terminal_intervene
from scenario.models import PersonalityMode
from scenario.runner import load_scenario, run
from scenario.population_bridge import seed_actor_population


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Causal world simulator — watch personalities drive history.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python run_scenario.py
  python run_scenario.py --scenario scenarios/sandbox.json --generations 5
  python run_scenario.py --personality-mode evolve --generations 3
  python run_scenario.py --no-summary   # run without LLM narrative summaries
        """,
    )
    p.add_argument(
        "--scenario",
        default="scenarios/sandbox.json",
        help="Path to scenario JSON file (default: scenarios/sandbox.json)",
    )
    p.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Number of generations to simulate (default: from scenario file)",
    )
    p.add_argument(
        "--personality-mode",
        choices=["fixed", "evolve", "reassign"],
        default=None,
        help="Override the scenario's personality mode",
    )
    p.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip LLM-generated narrative summaries (faster, just prints events)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Save the full simulation history to a JSON file",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Only print summaries, suppress per-event verbose output",
    )
    p.add_argument(
        "--intervene",
        action="store_true",
        help="Pause after each generation to inject events or stop early",
    )
    p.add_argument(
        "--evolve-populations",
        action="store_true",
        help=(
            "Seed each actor with a biological population. "
            "Scenario events drive selection pressures; evolved trait means "
            "update actor capabilities each generation."
        ),
    )
    p.add_argument(
        "--population-size",
        type=int,
        default=200,
        metavar="N",
        help="Individuals per actor population (default: 200, only with --evolve-populations)",
    )
    p.add_argument(
        "--population-ticks",
        type=int,
        default=5,
        metavar="T",
        help="core.generational_step() ticks per scenario generation (default: 5)",
    )
    return p.parse_args()


def _print_causal_tree(snapshots: list) -> None:
    """Print a compact causal tree for each generation when summaries are skipped."""
    for snap in snapshots[1:]:
        print(f"\n{'─' * 70}")
        print(f"  GENERATION {snap.generation} — {len(snap.events)} events")
        print(f"{'─' * 70}")
        for event in snap.events:
            indent = "  " * (event.cascade_depth + 1)
            actors = ", ".join(event.actors) if event.actors else "—"
            cause = f" ← {event.cause_id}" if event.cause_id else " [TRIGGER]"
            print(f"{indent}[{actors}]{cause}")
            print(f"{indent}  {event.action}")
            for eff in event.immediate_effects:
                print(f"{indent}    → {eff}")


def main() -> None:
    args = _parse_args()

    scenario_path = Path(args.scenario)
    if not scenario_path.exists():
        sys.exit(f"Scenario file not found: {scenario_path}")

    scenario = load_scenario(scenario_path)

    # CLI overrides
    if args.personality_mode:
        scenario = scenario.model_copy(
            update={"personality_mode": PersonalityMode(args.personality_mode)}
        )

    # Seed biological populations if requested
    if args.evolve_populations:
        seeded_actors = [
            actor.model_copy(update={
                "population": seed_actor_population(
                    actor,
                    size=args.population_size,
                    ticks_per_generation=args.population_ticks,
                )
            })
            for actor in scenario.actors
        ]
        scenario = scenario.model_copy(update={"actors": seeded_actors})
        print(
            f"\n  Population bridge enabled — {args.population_size} individuals "
            f"× {len(scenario.actors)} actors × {args.population_ticks} ticks/gen"
        )

    verbose = not args.quiet
    client = anthropic.Anthropic()
    intervene = (
        make_terminal_intervene(client, scenario.generation_unit)
        if args.intervene else None
    )

    snapshots = run(
        scenario=scenario,
        generations=args.generations,
        verbose=verbose,
        skip_summary=args.no_summary,
        client=client,
        intervene=intervene,
    )

    if args.no_summary:
        _print_causal_tree(snapshots)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        history = {
            "scenario": scenario.model_dump(),
            "snapshots": [
                {
                    "generation": s.generation,
                    "narrative": s.narrative,
                    "events": [e.model_dump() for e in s.events],
                    "actors": {k: v.model_dump() for k, v in s.actors.items()},
                    "population_stats": {
                        k: {
                            "generation": v.population.generation,
                            "size": v.population.size,
                            "trait_means": v.population.trait_means,
                        }
                        for k, v in s.actors.items()
                        if v.population is not None
                    },
                }
                for s in snapshots
            ],
        }
        out_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"\nHistory saved to {out_path}")


if __name__ == "__main__":
    main()
