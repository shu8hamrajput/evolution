"""
scenario/fork.py  —  Fork, evolve independently, and compare.

Data models
-----------
  TraitMutation   — change one actor trait value at the fork point
  InjectedEvent   — add a trigger event at the start of the first branch generation
  ForkSpec        — a full branch definition (label + mutations)
  ForkResult      — ForkSpec + the WorldSnapshots produced by that branch

Fork spec string syntax (used on the CLI)
-----------------------------------------
  "baseline"                                     no mutations, label = baseline
  "iron_kingdom.aggression=0.30"                 one trait, label auto-derived
  "peaceful|iron_kingdom.aggression=0.30"        explicit label | trait change
  "iron_kingdom.aggression=0.30,charisma=0.50"   two trait changes
  "inject:A plague hits"                         inject event, all actors
  "inject:A plague hits:iron_kingdom+nomads"     inject event, specific actors
  "plague|inject:A plague hits:iron_kingdom"     label + inject

  Separator rules:
    |   separates label from the mutation list
    ,   separates multiple mutations
    :   separates the inject keyword, description, and (optional) actor list
    +   separates actor ids within an inject mutation
"""
from __future__ import annotations
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import anthropic
from pydantic import BaseModel, field_validator

from scenario.models import (
    Actor, CausalEvent, MODEL, Scenario, TriggerEvent, WorldSnapshot,
)
from scenario.observer import NullObserver, SimulationObserver
from scenario.runner import run as _run

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class TraitMutation(BaseModel):
    actor_id: str
    trait:    str
    value:    float

    @field_validator("value")
    @classmethod
    def _clamp(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"trait value must be 0.0–1.0, got {v}")
        return round(v, 3)


class InjectedEvent(BaseModel):
    description:     str
    affected_actors: list[str]   # empty = all actors in fork-point snapshot


class ForkSpec(BaseModel):
    label:            str
    trait_mutations:  list[TraitMutation]  = []
    injected_events:  list[InjectedEvent]  = []

    @property
    def is_baseline(self) -> bool:
        return not self.trait_mutations and not self.injected_events

    def mutation_summary(self) -> str:
        """Short human-readable description of what this branch changes."""
        if self.is_baseline:
            return "no changes"
        parts: list[str] = []
        for tm in self.trait_mutations:
            parts.append(f"{tm.actor_id}.{tm.trait} → {tm.value:.2f}")
        for ie in self.injected_events:
            short = textwrap.shorten(ie.description, 40, placeholder="…")
            parts.append(f"inject: {short}")
        return "  |  ".join(parts)


class ForkResult(BaseModel):
    spec:      ForkSpec
    snapshots: list[WorldSnapshot]   # [0] = fork point, [1..N] = simulated gens

    @property
    def fork_point(self) -> WorldSnapshot:
        return self.snapshots[0]

    @property
    def simulated(self) -> list[WorldSnapshot]:
        return self.snapshots[1:]

    def generation_headline(self, gen: int) -> str:
        """First sentence of the narrative for generation gen, or first event action."""
        snap = next((s for s in self.snapshots if s.generation == gen), None)
        if snap is None:
            return "—"
        if snap.narrative:
            first = snap.narrative.split("\n")[0].strip("─═ ")
            return textwrap.shorten(first, 70, placeholder="…")
        if snap.events:
            root = next((e for e in snap.events if e.cause_id is None), snap.events[0])
            return textwrap.shorten(root.action, 70, placeholder="…")
        return "—"


# ---------------------------------------------------------------------------
# Fork spec string parser
# ---------------------------------------------------------------------------

def parse_fork_spec(raw: str, snapshot: WorldSnapshot) -> ForkSpec:
    """
    Parse a CLI fork-spec string into a ForkSpec validated against snapshot.
    Raises ValueError with a clear message on bad actor IDs or trait names.
    """
    raw = raw.strip()

    # Split label from mutation list
    if "|" in raw:
        label, mutation_str = raw.split("|", 1)
        label = label.strip()
    else:
        label         = None
        mutation_str  = raw

    mutation_str = mutation_str.strip()

    # "baseline" or empty = no mutations
    if not mutation_str or mutation_str.lower() == "baseline":
        return ForkSpec(label=label or "baseline")

    trait_mutations: list[TraitMutation] = []
    injected_events: list[InjectedEvent] = []
    auto_label_parts: list[str] = []

    for token in mutation_str.split(","):
        token = token.strip()
        if not token:
            continue

        if token.startswith("inject:"):
            # inject:description  or  inject:description:actor1+actor2
            rest = token[len("inject:"):]
            if ":" in rest:
                desc, actor_str = rest.rsplit(":", 1)
                actor_ids = _resolve_actors(actor_str.split("+"), snapshot)
            else:
                desc      = rest
                actor_ids = []
            injected_events.append(InjectedEvent(description=desc.strip(), affected_actors=actor_ids))
            short = textwrap.shorten(desc.strip(), 20, placeholder="…")
            auto_label_parts.append(f"inj_{short.replace(' ', '_')}")

        elif "." in token and "=" in token:
            # actor_id.trait=value
            dot_pos  = token.index(".")
            eq_pos   = token.index("=")
            actor_id = token[:dot_pos].strip()
            trait    = token[dot_pos + 1:eq_pos].strip()
            value    = float(token[eq_pos + 1:].strip())

            _validate_actor(actor_id, snapshot)
            _validate_trait(trait, actor_id, snapshot)

            trait_mutations.append(TraitMutation(actor_id=actor_id, trait=trait, value=value))
            auto_label_parts.append(f"{actor_id[:2]}_{trait[:4]}_{value:.2f}")

        else:
            # Treat as a bare label with no mutations (e.g. "baseline" without the pipe)
            if label is None:
                label = token

    if label is None:
        label = "_".join(auto_label_parts) or "fork"

    return ForkSpec(label=label, trait_mutations=trait_mutations, injected_events=injected_events)


def _resolve_actors(raw_ids: list[str], snapshot: WorldSnapshot) -> list[str]:
    """Resolve actor ids or names against the snapshot. Returns validated ids."""
    valid_ids   = set(snapshot.actors)
    name_to_id  = {a.name.lower(): aid for aid, a in snapshot.actors.items()}
    result: list[str] = []
    for r in raw_ids:
        r = r.strip()
        if r in valid_ids:
            result.append(r)
        elif r.lower() in name_to_id:
            result.append(name_to_id[r.lower()])
    return result or list(valid_ids)


def _validate_actor(actor_id: str, snapshot: WorldSnapshot) -> None:
    if actor_id not in snapshot.actors:
        valid = ", ".join(snapshot.actors)
        raise ValueError(f"Unknown actor {actor_id!r}. Valid: {valid}")


def _validate_trait(trait: str, actor_id: str, snapshot: WorldSnapshot) -> None:
    actor = snapshot.actors[actor_id]
    if trait not in actor.personality.traits:
        valid = ", ".join(actor.personality.traits)
        raise ValueError(f"Unknown trait {trait!r} for {actor_id}. Valid: {valid}")


# ---------------------------------------------------------------------------
# Apply mutations
# ---------------------------------------------------------------------------

def apply_mutations(snapshot: WorldSnapshot, spec: ForkSpec) -> WorldSnapshot:
    """
    Return a deep-copy of snapshot with trait mutations applied.
    Injected events are not stored here — they go into initial_injections for the runner.
    """
    if spec.is_baseline:
        return snapshot.model_copy(deep=True)

    actors = {k: v.model_copy(deep=True) for k, v in snapshot.actors.items()}

    for tm in spec.trait_mutations:
        actor = actors.get(tm.actor_id)
        if actor is None:
            continue
        new_traits = dict(actor.personality.traits)
        new_traits[tm.trait] = tm.value
        actors[tm.actor_id] = actor.model_copy(
            update={"personality": actor.personality.model_copy(update={"traits": new_traits})}
        )

    return snapshot.model_copy(update={"actors": actors})


# ---------------------------------------------------------------------------
# Branch runner
# ---------------------------------------------------------------------------

def run_branch(
    scenario:       Scenario,
    spec:           ForkSpec,
    from_snapshot:  WorldSnapshot,
    generations:    int,
    client:         anthropic.Anthropic,
    skip_summary:   bool = False,
    observer:       SimulationObserver | None = None,
) -> ForkResult:
    """Apply spec mutations to from_snapshot and run `generations` more steps."""
    patched = apply_mutations(from_snapshot, spec)

    initial_injections: list[TriggerEvent] = [
        TriggerEvent(
            description=ie.description,
            affected_actors=ie.affected_actors or list(from_snapshot.actors),
        )
        for ie in spec.injected_events
    ]

    snapshots = _run(
        scenario=scenario,
        generations=generations,
        skip_summary=skip_summary,
        client=client,
        observer=observer or NullObserver(),
        initial_snapshot=patched,
        initial_injections=initial_injections or None,
    )

    return ForkResult(spec=spec, snapshots=snapshots)


def run_all_branches(
    scenario:       Scenario,
    specs:          list[ForkSpec],
    from_snapshot:  WorldSnapshot,
    generations:    int,
    client:         anthropic.Anthropic,
    skip_summary:   bool = False,
    verbose:        bool = True,
) -> list[ForkResult]:
    """Run all branches sequentially, printing a header before each."""
    results: list[ForkResult] = []
    _p = print if verbose else lambda *_: None
    total = len(specs)

    for i, spec in enumerate(specs, 1):
        _p(f"\n{'═' * 70}")
        _p(f"  BRANCH {i}/{total}: [{spec.label}]")
        if not spec.is_baseline:
            _p(f"  {spec.mutation_summary()}")
        _p(f"{'═' * 70}")

        from scenario.observer import ConsoleObserver
        obs = ConsoleObserver(verbose=verbose)
        result = run_branch(
            scenario=scenario,
            spec=spec,
            from_snapshot=from_snapshot,
            generations=generations,
            client=client,
            skip_summary=skip_summary,
            observer=obs,
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Divergence analysis  (one LLM call after all branches complete)
# ---------------------------------------------------------------------------

_ANALYSIS_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["divergence_point", "root_cause", "most_surprising", "key_insight"],
    "properties": {
        "divergence_point": {
            "type": "string",
            "description": "Which generation and event first produced meaningfully different outcomes across branches.",
        },
        "root_cause": {
            "type": "string",
            "description": "Why the mutation (trait change or injected event) caused this divergence — grounded in personality mechanics.",
        },
        "most_surprising": {
            "type": "string",
            "description": "The least-obvious long-run consequence that emerged from the comparison.",
        },
        "key_insight": {
            "type": "string",
            "description": "One sentence: what this comparison teaches about the scenario or the actors.",
        },
    },
}


def generate_divergence_analysis(
    results:  list[ForkResult],
    scenario: Scenario,
    client:   anthropic.Anthropic,
) -> str:
    """Return a formatted divergence analysis narrative."""
    # Build a compact summary of all branches for the LLM
    branch_summaries: list[str] = []
    all_gens = sorted({s.generation for r in results for s in r.simulated})

    for result in results:
        lines = [f"BRANCH [{result.spec.label}]  —  {result.spec.mutation_summary()}"]
        for gen in all_gens:
            headline = result.generation_headline(gen)
            lines.append(f"  Gen {gen}: {headline}")
        # Final relationships
        if result.simulated:
            final = result.simulated[-1]
            rels = "  |  ".join(
                f"{a.name}↔{list(final.actors.get(oid, type('', (), {'name': oid})()).name if hasattr(final.actors.get(oid, None), 'name') else oid for _ in [None])[0]}={rel}"
                for a in final.actors.values()
                for oid, rel in list(a.relationships.items())[:2]
            )
            lines.append(f"  Final rels: {rels[:120]}")
        branch_summaries.append("\n".join(lines))

    prompt = (
        f"Scenario: {scenario.name}\n"
        f"Premise: {scenario.description}\n"
        f"Generations: {len(all_gens)}  Unit: {scenario.generation_unit}\n\n"
        + "\n\n".join(branch_summaries)
        + "\n\nAnalyse how the branches diverged and what this reveals. Call write_analysis."
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
        tools=[{
            "name": "write_analysis",
            "description": "Write the divergence analysis.",
            "input_schema": _ANALYSIS_SCHEMA,
        }],
        tool_choice={"type": "tool", "name": "write_analysis"},
    )

    data = next(b for b in response.content if b.type == "tool_use").input
    sep = "─" * 70
    return "\n".join([
        sep,
        "  DIVERGENCE ANALYSIS",
        sep,
        f"  Where paths split:  {data['divergence_point']}",
        "",
        f"  Root cause:  {data['root_cause']}",
        "",
        f"  Most surprising:  {data['most_surprising']}",
        "",
        f"  Key insight:  {data['key_insight']}",
        sep,
    ])


# ---------------------------------------------------------------------------
# Save / load comparison results
# ---------------------------------------------------------------------------

def save_results(results: list[ForkResult], scenario: Scenario, path: str | Path) -> None:
    import json
    out = {
        "scenario": scenario.model_dump(),
        "branches": [r.model_dump() for r in results],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


def load_results(path: str | Path) -> tuple[list[ForkResult], Scenario]:
    import json
    from scenario.models import Scenario
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scenario = Scenario.model_validate(data["scenario"])
    results  = [ForkResult.model_validate(b) for b in data["branches"]]
    return results, scenario
