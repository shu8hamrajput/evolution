"""
runner.py  —  N-generation simulation loop.

Ties together: scenario loading, cascade engine, personality evolution,
and summary generation into one top-level run() call.

Output is routed through a SimulationObserver so the same loop drives
both terminal (ConsoleObserver) and TUI (TuiObserver) without branching.
"""
from __future__ import annotations
import json
import random
import textwrap
from pathlib import Path

import anthropic

from scenario.models import (
    Actor, CausalEvent, InterveneFn, PersonalityMode,
    Scenario, StopSimulation, TriggerEvent, WorldSnapshot,
)
from scenario.memory import decay_memories, extract_memories, merge_memories
from scenario.population_bridge import update_actor_population
from scenario.observer import ConsoleObserver, NullObserver, SimulationObserver
from scenario.actor_agent import ActorAgent
from scenario.cascade import run_cascade
from scenario.summary import generate_generation_summary, generate_final_summary


# ---------------------------------------------------------------------------
# Scenario loader
# ---------------------------------------------------------------------------

def load_scenario(path: str | Path) -> Scenario:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Scenario.model_validate(data)


# ---------------------------------------------------------------------------
# Personality reassignment (REASSIGN mode)
# ---------------------------------------------------------------------------

_TRAIT_NAMES = [
    "strength", "aggression", "speed", "openness",
    "conscientiousness", "humour", "charisma",
    "extraversion", "agreeableness", "neuroticism",
]


def _reassign_personality(actor: Actor) -> Actor:
    new_traits = {t: round(random.uniform(0.1, 0.9), 2) for t in _TRAIT_NAMES}
    new_personality = actor.personality.model_copy(update={"traits": new_traits})
    return actor.model_copy(update={"personality": new_personality})


# ---------------------------------------------------------------------------
# State update helpers
# ---------------------------------------------------------------------------

def _next_generation_actors(
    prev_actors: dict[str, Actor],
    events: list[CausalEvent],
    mode: PersonalityMode,
    agent: ActorAgent,
    generation_unit: str,
) -> dict[str, Actor]:
    actors = {k: v.model_copy(deep=True) for k, v in prev_actors.items()}

    # Apply relationship changes
    for event in events:
        for actor_id in event.actors:
            actor = actors.get(actor_id)
            if actor is None:
                continue
            for other_id, new_rel in event.relationship_changes.items():
                if other_id in actors:
                    actor.relationships[other_id] = new_rel

    # Update memories: decay existing, extract new, merge
    generation = max((e.generation for e in events), default=0)
    for actor_id, actor in actors.items():
        decayed  = decay_memories(actor.memories)
        new_mems = extract_memories(events, actor_id, generation)
        actors[actor_id] = actor.model_copy(
            update={"memories": merge_memories(decayed, new_mems)}
        )

    # Population evolution: derive selection pressures from events, run core sim
    for actor_id, actor in actors.items():
        if actor.population is not None:
            actors[actor_id] = update_actor_population(actor, events)

    # Personality changes
    if mode == PersonalityMode.REASSIGN:
        actors = {k: _reassign_personality(v) for k, v in actors.items()}
    elif mode == PersonalityMode.EVOLVE:
        for actor_id, actor in actors.items():
            involved = [e for e in events if actor_id in e.actors]
            if involved:
                actors[actor_id] = agent.evolve_personality(
                    actor, involved, generation_unit
                )

    return actors


# ---------------------------------------------------------------------------
# Main run loop
# ---------------------------------------------------------------------------

def run(
    scenario: Scenario,
    generations: int | None = None,
    verbose: bool = True,
    skip_summary: bool = False,
    client: anthropic.Anthropic | None = None,
    intervene: InterveneFn | None = None,
    observer: SimulationObserver | None = None,
    initial_snapshot: WorldSnapshot | None = None,
    initial_injections: list[TriggerEvent] | None = None,
) -> list[WorldSnapshot]:
    """
    Run the scenario for `generations` steps (defaults to scenario.max_generations).

    Returns a list of WorldSnapshots: [0] = initial/fork state, [1..N] = simulated.

    observer   — receives all progress events; defaults to ConsoleObserver(verbose).
    verbose    — passed to ConsoleObserver when no observer is supplied.
    initial_snapshot  — fork entry point; if set, skips generation-0 construction.
    initial_injections — trigger events prepended to the first generation.
    """
    client = client or anthropic.Anthropic()
    agent  = ActorAgent(client)

    if observer is None:
        observer = ConsoleObserver(verbose=verbose) if verbose else NullObserver()

    n_gens = generations or scenario.max_generations

    if initial_snapshot:
        snapshots: list[WorldSnapshot] = [initial_snapshot]
        start_gen = initial_snapshot.generation + 1
    else:
        snapshots = [WorldSnapshot(generation=0, actors={a.id: a for a in scenario.actors})]
        start_gen = 1

    end_gen = snapshots[0].generation + n_gens

    observer.on_scenario_start(scenario, n_gens)

    pending_injections: list[TriggerEvent] = list(initial_injections or [])

    for gen in range(start_gen, end_gen + 1):
        prev = snapshots[-1]

        if gen == 1 and not initial_snapshot:
            triggers = list(scenario.trigger_events)
        else:
            triggers = _derive_continuing_triggers(prev)

        if pending_injections:
            triggers = pending_injections + triggers
            pending_injections = []

        observer.on_generation_start(gen, scenario.generation_unit, triggers)

        all_events: list[CausalEvent] = []
        for trigger in triggers:
            cascade_events = run_cascade(
                trigger=trigger,
                snapshot=prev,
                agent=agent,
                max_depth=scenario.max_cascade_depth,
                generation_unit=scenario.generation_unit,
                observer=observer,
            )
            all_events.extend(cascade_events)

        this_snapshot = WorldSnapshot(
            generation=gen,
            actors=_next_generation_actors(
                prev.actors, all_events,
                scenario.personality_mode, agent, scenario.generation_unit,
            ),
            events=all_events,
        )

        if not skip_summary:
            narrative = generate_generation_summary(this_snapshot, scenario, client)
            this_snapshot = this_snapshot.model_copy(update={"narrative": narrative})
            observer.on_summary(gen, narrative)

        observer.on_generation_complete(this_snapshot)
        snapshots.append(this_snapshot)

        if intervene:
            try:
                pending_injections = intervene(this_snapshot)
            except StopSimulation:
                observer.on_stop("Simulation stopped by user.")
                break

    if not skip_summary and len(snapshots) > 1:
        final = generate_final_summary(snapshots[1:], scenario, client)
        observer.on_final_summary(final)

    return snapshots


# ---------------------------------------------------------------------------
# Continuing triggers between generations
# ---------------------------------------------------------------------------

def _derive_continuing_triggers(prev: WorldSnapshot) -> list[TriggerEvent]:
    if not prev.events:
        return []

    max_depth = max(e.cascade_depth for e in prev.events)
    unresolved = [e for e in prev.events if e.cascade_depth == max_depth]

    triggers: list[TriggerEvent] = []
    seen_actors: set[str] = set()

    for event in unresolved:
        if not event.immediate_effects:
            continue
        affected = [a for a in event.affected_actors if a not in seen_actors]
        if not affected:
            affected = [a for a in event.actors if a not in seen_actors]
        if not affected:
            continue
        seen_actors.update(affected)
        triggers.append(TriggerEvent(
            description=(
                f"Continuing from previous generation: {event.action} "
                f"The effects persist: {'; '.join(event.immediate_effects[:2])}."
            ),
            affected_actors=affected,
        ))

    if not triggers:
        last = prev.events[-1] if prev.events else None
        desc = (
            f"The tensions of the previous generation continue to unfold. "
            f"{last.action if last else 'Actors reassess their positions.'}"
        )
        triggers = [TriggerEvent(description=desc, affected_actors=list(prev.actors))]

    return triggers
