#!/usr/bin/env python3
"""
generate_scenario.py  —  Design a scenario interactively with LLM assistance.

Accepts a natural-language premise, designs actors + personalities + trigger
events using Claude, shows you a readable plan, and lets you approve or give
feedback before writing the final scenarios/<name>.json.

Usage
-----
    python generate_scenario.py
    python generate_scenario.py "What if Rome never fell?"
    python generate_scenario.py --output scenarios/rome.json
    python generate_scenario.py --yes   # skip approval, write immediately

Requires
--------
    pip install anthropic pydantic
    ANTHROPIC_API_KEY env var
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

try:
    import anthropic
except ImportError:
    sys.exit("anthropic not installed — run:  pip install anthropic")

from scenario.models import MODEL, Scenario

# ---------------------------------------------------------------------------
# System prompt  (stable → cached)
# ---------------------------------------------------------------------------

_SYSTEM = textwrap.dedent("""\
You are a world-building engine. Given a historical, speculative, or fictional
premise, you design a complete simulation scenario: named actors, personalities,
relationships, capabilities, initial states, and the trigger event that sets
the simulation in motion.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE TEN PERSONALITY TRAITS  (all 0.0–1.0)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  strength          0.0 = passive presence,   1.0 = raw force / coercion
  aggression        0.0 = avoids conflict,     1.0 = initiates / escalates
  speed             0.0 = slow / deliberate,   1.0 = rapid / opportunistic
  openness          0.0 = rigid tradition,     1.0 = innovative / curious
  conscientiousness 0.0 = impulsive,           1.0 = disciplined long-planner
  humour            0.0 = grave,               1.0 = wit as social tool
  charisma          0.0 = insular,             1.0 = persuasion-first
  extraversion      0.0 = isolated,            1.0 = coalition-builder
  agreeableness     0.0 = exploitative,        1.0 = cooperative / empathic
  neuroticism       0.0 = cold rationalist,    1.0 = pride/fear-driven

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DESIGN RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ACTORS (2–5 total)
  • Each actor must have a DISTINCT personality — no two actors should feel
    similar. Contrast is what produces interesting cascades.
  • Trait values must reflect how that entity ACTUALLY behaves historically or
    logically. Do not assign random values.
  • decision_style: one precise sentence — HOW they choose, not what they want.
  • known_biases: 2–3 specific failure modes baked into their personality.
    These should create tension and mistakes in the simulation.
  • capabilities: use only the keys relevant to the domain. Political scenarios
    use military/economic/diplomatic. Species scenarios use mobility/adaptability/
    reproduction. Invent appropriate keys.
  • state: 4–6 concrete numeric or categorical values relevant to the domain.

TRIGGER EVENT
  • Must be specific and narrow — a single concrete moment, not a vague era.
  • Must affect 2+ actors simultaneously so multiple chains start at once.
  • The divergence from reality should be the minimum change needed to create
    the scenario — not a sweeping rewrite.

GENERATION UNIT
  • Match the domain's natural time scale:
    - Political/military: decade or year
    - Civilisational: century
    - Evolutionary/species: millennium or generation
    - Economic: year or decade

CASCADE DEPTH  (2–4)
  • 2: tight scenarios with few actors
  • 3: default — good balance
  • 4: complex multi-actor scenarios with many second-order effects

RELATIONSHIPS
  • Use only: ally, rival, neutral, hostile, vassal, trading_partner, cold
  • Every actor must have a defined relationship to every other actor.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Call design_scenario with a complete, valid scenario. Every actor must have
all 10 trait values. Think carefully — this scenario will be run as a live
simulation where personalities drive every decision.
""")

# ---------------------------------------------------------------------------
# Tool schema — mirrors scenario/models.py Scenario exactly
# ---------------------------------------------------------------------------

_ACTOR_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "name", "type", "personality", "capabilities", "relationships", "state"],
    "properties": {
        "id":   {"type": "string"},
        "name": {"type": "string"},
        "type": {"type": "string", "enum": ["person", "nation", "species", "faction"]},
        "personality": {
            "type": "object",
            "additionalProperties": False,
            "required": ["traits", "values", "decision_style", "known_biases"],
            "properties": {
                "traits": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "strength", "aggression", "speed", "openness",
                        "conscientiousness", "humour", "charisma",
                        "extraversion", "agreeableness", "neuroticism",
                    ],
                    "properties": {t: {"type": "number"} for t in [
                        "strength", "aggression", "speed", "openness",
                        "conscientiousness", "humour", "charisma",
                        "extraversion", "agreeableness", "neuroticism",
                    ]},
                },
                "values":         {"type": "array", "items": {"type": "string"}},
                "decision_style": {"type": "string"},
                "known_biases":   {"type": "array", "items": {"type": "string"}},
            },
        },
        "capabilities":  {"type": "object", "additionalProperties": {"type": "number"}},
        "relationships": {"type": "object", "additionalProperties": {"type": "string"}},
        "state":         {"type": "object", "additionalProperties": True},
    },
}

_SCENARIO_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "name", "description", "generation_unit", "personality_mode",
        "max_cascade_depth", "max_generations", "actors", "trigger_events",
    ],
    "properties": {
        "name":              {"type": "string"},
        "description":       {"type": "string"},
        "generation_unit":   {"type": "string"},
        "personality_mode":  {"type": "string", "enum": ["fixed", "evolve", "reassign"]},
        "max_cascade_depth": {"type": "integer", "minimum": 2, "maximum": 4},
        "max_generations":   {"type": "integer", "minimum": 2, "maximum": 10},
        "actors": {
            "type": "array",
            "minItems": 2,
            "maxItems": 5,
            "items": _ACTOR_SCHEMA,
        },
        "trigger_events": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "affected_actors"],
                "properties": {
                    "description":     {"type": "string"},
                    "affected_actors": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}

# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _design(
    description: str,
    client: anthropic.Anthropic,
    feedback: str | None = None,
    previous: dict | None = None,
) -> dict:
    parts: list[str] = [f"PREMISE:\n{description}"]

    if previous:
        pretty = json.dumps(previous, indent=2)
        parts.append(f"\nPREVIOUS PLAN (revise this based on feedback below):\n{pretty}")

    if feedback:
        parts.append(f"\nFEEDBACK FROM USER:\n{feedback}")
        parts.append(
            "\nRevise the plan to address the feedback. Keep everything that wasn't criticised."
        )

    parts.append("\nDesign the scenario now. Call design_scenario.")

    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=[
            {
                "type": "text",
                "text": _SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": "\n".join(parts)}],
        tools=[
            {
                "name": "design_scenario",
                "description": "Output the complete scenario design.",
                "input_schema": _SCENARIO_SCHEMA,
            }
        ],
        tool_choice={"type": "tool", "name": "design_scenario"},
    )

    tool_block = next(b for b in response.content if b.type == "tool_use")
    return tool_block.input


def _design_with_retry(
    description: str,
    client: anthropic.Anthropic,
    feedback: str | None = None,
    previous: dict | None = None,
) -> dict:
    """One automatic retry if Pydantic validation fails."""
    plan = _design(description, client, feedback, previous)
    try:
        Scenario.model_validate(plan)
        return plan
    except Exception as err:
        error_hint = str(err)[:400]
        retry_feedback = (
            f"{feedback or ''}\n\n"
            f"VALIDATION ERROR — fix before returning:\n{error_hint}"
        ).strip()
        plan = _design(description, client, feedback=retry_feedback, previous=plan)
        Scenario.model_validate(plan)   # let it raise if still broken
        return plan


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

W = 70
SEP  = "─" * W
DSEP = "═" * W

def _bar(value: float, width: int = 10) -> str:
    filled = round(value * width)
    return "█" * filled + "░" * (width - filled)


_TRAIT_ORDER = [
    "aggression", "strength", "speed",
    "openness", "conscientiousness", "charisma",
    "extraversion", "agreeableness", "neuroticism", "humour",
]


def _display_traits(traits: dict[str, float]) -> None:
    for left_trait, right_trait in zip(_TRAIT_ORDER[:5], _TRAIT_ORDER[5:]):
        lv = traits.get(left_trait, 0.0)
        rv = traits.get(right_trait, 0.0)
        print(
            f"     {left_trait:<18} {lv:.2f}  {_bar(lv, 8)}"
            f"    {right_trait:<18} {rv:.2f}  {_bar(rv, 8)}"
        )


def _display_plan(plan: dict) -> None:
    print()
    print(DSEP)
    print(f"  SCENARIO PLAN: {plan['name']}")
    print(f"  {plan['description']}")
    print(
        f"  {plan['max_generations']} generation(s)  ·  {plan['generation_unit']}  ·  "
        f"cascade depth {plan['max_cascade_depth']}  ·  personality: {plan['personality_mode']}"
    )
    print(DSEP)

    actors: list[dict] = plan.get("actors", [])
    print(f"\n  ACTORS  ({len(actors)})")
    print(f"  {SEP}")

    for i, actor in enumerate(actors, 1):
        p = actor["personality"]
        caps_str = "  ".join(f"{k} {v:.2f}" for k, v in list(actor["capabilities"].items())[:4])
        print(f"\n  {i}. {actor['name']}  [{actor['type']}]")
        print(f"     {p['decision_style']}")
        print(f"     Values:  {', '.join(p['values'][:3])}")
        print(f"     Biases:  {'; '.join(p['known_biases'][:2])}")
        print(f"     Caps:    {caps_str}")
        print()
        _display_traits(p["traits"])

    # Relationships grid
    print(f"\n  {SEP}")
    print("  RELATIONSHIPS")
    print(f"  {SEP}")
    id_to_name = {a["id"]: a["name"] for a in actors}
    for actor in actors:
        for other_id, rel in actor.get("relationships", {}).items():
            other_name = id_to_name.get(other_id, other_id)
            arrow = {
                "ally": "←ally→", "hostile": "←hostile→", "rival": "←rival→",
                "neutral": "─neutral─", "vassal": "→vassal←",
                "trading_partner": "←trade→", "cold": "─cold─",
            }.get(rel, f"─{rel}─")
            print(f"  {actor['name']:<25} {arrow:<14} {other_name}")

    # Trigger events
    print(f"\n  {SEP}")
    print("  TRIGGER EVENT(S)")
    print(f"  {SEP}")
    for trigger in plan.get("trigger_events", []):
        desc = textwrap.fill(trigger["description"], width=W - 4, initial_indent="  ", subsequent_indent="  ")
        print(desc)
        affected_names = [id_to_name.get(a, a) for a in trigger["affected_actors"]]
        print(f"  Affects: {', '.join(affected_names)}")

    print(f"\n  {DSEP}\n")


# ---------------------------------------------------------------------------
# Output path
# ---------------------------------------------------------------------------

def _slugify(name: str) -> str:
    slug = name.lower()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_-]+", "_", slug)
    return slug.strip("_")[:40]


def _default_output(plan: dict) -> Path:
    slug = _slugify(plan.get("name", "scenario"))
    return Path("scenarios") / f"{slug}.json"


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _write(plan: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Design a scenario with LLM assistance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python generate_scenario.py
  python generate_scenario.py "What if Rome never fell?"
  python generate_scenario.py "Dinosaurs survive the asteroid" --yes
  python generate_scenario.py --output scenarios/my_scenario.json
        """,
    )
    p.add_argument(
        "premise",
        nargs="?",
        default=None,
        help="Natural-language scenario premise (prompted if omitted)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output path for the JSON file (default: scenarios/<name>.json)",
    )
    p.add_argument(
        "--yes", "-y",
        action="store_true",
        help="Skip approval loop and write immediately",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    client = anthropic.Anthropic()

    # Get premise
    premise = args.premise
    if not premise:
        print("\n  What scenario do you want to simulate?")
        print("  Examples: 'What if WW2 never happened?'")
        print("            'Dinosaurs survive the asteroid'")
        print("            'Three AI companies race for AGI'")
        print()
        premise = input("  Premise: ").strip()
        if not premise:
            sys.exit("No premise provided.")

    plan: dict | None = None
    feedback: str | None = None

    while True:
        spinner = "  Designing scenario…" if plan is None else "  Revising plan…"
        print(f"\n{spinner}")

        plan = _design_with_retry(premise, client, feedback=feedback, previous=plan)

        _display_plan(plan)

        if args.yes:
            break

        print("  [A] Approve — write JSON")
        print("  [F] Feedback — revise the plan")
        print("  [Q] Quit\n")

        while True:
            raw = input("  > ").strip()
            if not raw:
                continue
            choice = raw[0].upper()
            if choice in ("A", "F", "Q"):
                break
            print("  Please enter A, F, or Q.")

        if choice == "Q":
            print("\n  Cancelled.")
            return

        if choice == "A":
            break

        # Feedback — get the notes
        print("\n  Your feedback (press Enter twice when done):")
        lines: list[str] = []
        while True:
            line = input("  ")
            if line == "" and lines and lines[-1] == "":
                break
            lines.append(line)
        feedback = "\n".join(lines).strip()
        if not feedback:
            feedback = "Please refine the scenario."

    # Write
    output = Path(args.output) if args.output else _default_output(plan)
    _write(plan, output)

    print(f"\n  Saved to {output}")
    print(f"\n  Run it:")
    print(f"    python run_scenario.py --scenario {output}")
    print(f"    python run_scenario.py --scenario {output} --generations {plan['max_generations']}")
    print()


if __name__ == "__main__":
    main()
