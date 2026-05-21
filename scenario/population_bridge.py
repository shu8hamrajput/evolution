"""
scenario/population_bridge.py  —  Bridge between the named-actor scenario
engine and the biological population engine (core/).

Each Actor optionally carries a PopulationState. When present:
  1. Scenario events are translated to selection pressures.
  2. A population is reconstructed from stored trait statistics.
  3. core.generational_step() is run ticks_per_generation times.
  4. Updated trait means are mapped back to actor capabilities.

Opt-in: only active when Actor.population is not None.
Zero changes required to core/.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import replace as dc_replace

from core.generate import generate_entities, NormalModel, AttrType
from core.rules import FitnessProfile, WorldRules, HUMAN_WORLD
from core.selection import SelectionPressure, generational_step
from scenario.models import Actor, CausalEvent, PopulationState

# ---------------------------------------------------------------------------
# Trait names shared by both engines
# ---------------------------------------------------------------------------

_TRAITS = [
    "strength", "aggression", "speed", "openness",
    "conscientiousness", "humour", "charisma",
    "extraversion", "agreeableness", "neuroticism",
]

# ---------------------------------------------------------------------------
# Capability ← trait mean formulas
# Only capabilities that already exist on the actor are updated.
# ---------------------------------------------------------------------------

_CAP_FORMULAS: dict[str, list[tuple[str, float]]] = {
    "military":      [("strength", 0.55), ("aggression", 0.45)],
    "economic":      [("conscientiousness", 0.45), ("openness", 0.30), ("charisma", 0.25)],
    "diplomatic":    [("charisma", 0.40), ("agreeableness", 0.35), ("extraversion", 0.25)],
    "technological": [("openness", 0.55), ("conscientiousness", 0.45)],
    "agricultural":  [("conscientiousness", 0.60), ("strength", 0.40)],
    "mobility":      [("speed", 0.55), ("extraversion", 0.45)],
    "scientific":    [("openness", 0.60), ("conscientiousness", 0.40)],
    "cultural":      [("humour", 0.35), ("charisma", 0.35), ("openness", 0.30)],
    "social":        [("agreeableness", 0.40), ("extraversion", 0.35), ("charisma", 0.25)],
}

# ---------------------------------------------------------------------------
# Event-type keyword sets
# ---------------------------------------------------------------------------

_CONFLICT_WORDS = frozenset({
    "war", "attack", "seize", "invade", "invasion", "siege", "battle",
    "raid", "assault", "clash", "fight", "military", "troops", "army",
    "garrison", "mobilise", "mobilize", "offensive", "campaign",
})
_DEFEAT_WORDS = frozenset({
    "defeated", "defeat", "conquered", "conquest", "fell", "fallen",
    "surrendered", "surrender", "collapsed", "collapse", "annihilated",
    "destroyed", "occupied", "subjugated", "capitulated",
})
_ALLIANCE_WORDS = frozenset({
    "ally", "alliance", "treaty", "accord", "partner", "diplomacy",
    "negotiate", "peace", "cooperate", "cooperation", "agreement", "pact",
})
_TRADE_WORDS = frozenset({
    "trade", "market", "economic", "commerce", "merchant", "sanction",
    "tariff", "embargo", "investment", "finance", "wealth", "prosperity",
})
_DISASTER_WORDS = frozenset({
    "plague", "famine", "drought", "disaster", "earthquake", "flood",
    "epidemic", "pestilence", "disease", "collapse", "crisis",
})
_SCIENCE_WORDS = frozenset({
    "discover", "invent", "research", "technology", "innovation",
    "advance", "cultural", "knowledge", "science", "scholar",
})


def _text_score(text: str, words: frozenset[str]) -> float:
    """Count keyword hits in lowercased text, normalized to [0, 1]."""
    tokens = set(text.lower().split())
    hits = len(tokens & words)
    return min(1.0, hits / 3.0)   # 3+ hits → score 1.0


# ---------------------------------------------------------------------------
# Pressure profiles per event type
# (weights delta added to HUMAN_WORLD baseline; negative = penalised more)
# ---------------------------------------------------------------------------

# Each entry: (weight_deltas, cost_deltas, intensity, base_survival)
_PRESSURE_PROFILES: dict[str, tuple[dict, dict, float, float]] = {
    "conflict": (
        {"strength": +0.12, "aggression": +0.10, "speed": +0.06,
         "agreeableness": -0.08, "openness": -0.04},
        {},
        3.5, 0.55,
    ),
    "defeat": (
        {"conscientiousness": +0.10, "speed": +0.08, "neuroticism": +0.06,
         "aggression": -0.06, "strength": -0.04},
        {},
        4.5, 0.42,
    ),
    "alliance": (
        {"charisma": +0.10, "agreeableness": +0.08, "extraversion": +0.06,
         "aggression": -0.06},
        {},
        1.8, 0.80,
    ),
    "trade": (
        {"conscientiousness": +0.08, "openness": +0.06, "charisma": +0.06},
        {},
        2.0, 0.75,
    ),
    "disaster": (
        {"conscientiousness": +0.10, "neuroticism": +0.06,
         "extraversion": -0.08, "strength": +0.04},
        {},
        4.0, 0.48,
    ),
    "science": (
        {"openness": +0.10, "conscientiousness": +0.06, "aggression": -0.04},
        {},
        1.6, 0.82,
    ),
    "neutral": (
        {},
        {},
        1.5, 0.85,
    ),
}


# ---------------------------------------------------------------------------
# Event → selection pressure
# ---------------------------------------------------------------------------

def events_to_pressure(
    events: list[CausalEvent],
    actor_id: str,
) -> tuple[FitnessProfile, SelectionPressure]:
    """
    Analyse the events an actor was involved in this generation and return
    a blended FitnessProfile + SelectionPressure reflecting the dominant
    selection environment.
    """
    actor_events = [
        e for e in events
        if actor_id in e.actors or actor_id in e.affected_actors
        if e.cause_id is not None   # skip root triggers
    ]

    if not actor_events:
        w_deltas, _, intensity, base_survival = _PRESSURE_PROFILES["neutral"]
        return _build_profile(w_deltas), SelectionPressure(
            intensity=intensity,
            base_survival=base_survival,
        )

    # Score each event against all type keywords
    scores: dict[str, float] = {k: 0.0 for k in _PRESSURE_PROFILES}

    for event in actor_events:
        corpus = " ".join([
            event.action, event.reasoning,
            " ".join(event.immediate_effects),
        ])
        # Check relationship changes for alliances
        rel_vals = list(event.relationship_changes.values())
        has_ally    = any(r in ("ally", "trading_partner") for r in rel_vals)
        has_hostile = any(r in ("hostile", "vassal") for r in rel_vals)

        scores["conflict"]  += _text_score(corpus, _CONFLICT_WORDS)
        scores["defeat"]    += _text_score(corpus, _DEFEAT_WORDS) + (0.5 if has_hostile else 0)
        scores["alliance"]  += _text_score(corpus, _ALLIANCE_WORDS) + (0.8 if has_ally else 0)
        scores["trade"]     += _text_score(corpus, _TRADE_WORDS)
        scores["disaster"]  += _text_score(corpus, _DISASTER_WORDS)
        scores["science"]   += _text_score(corpus, _SCIENCE_WORDS)

    total = sum(scores.values()) or 1.0
    weights = {k: v / total for k, v in scores.items()}

    # Blend fitness weight deltas and pressure parameters
    blended_w_deltas: dict[str, float] = {}
    blended_intensity    = 0.0
    blended_base_survival = 0.0

    for ptype, w in weights.items():
        if w < 0.01:
            continue
        w_deltas, _, intensity, base_survival = _PRESSURE_PROFILES[ptype]
        for trait, delta in w_deltas.items():
            blended_w_deltas[trait] = blended_w_deltas.get(trait, 0.0) + delta * w
        blended_intensity     += intensity * w
        blended_base_survival += base_survival * w

    return (
        _build_profile(blended_w_deltas),
        SelectionPressure(
            intensity=max(1.0, blended_intensity),
            base_survival=max(0.30, min(0.95, blended_base_survival)),
            reproductive_rate=2.0,
            capacity=200,
        ),
    )


def _build_profile(weight_deltas: dict[str, float]) -> FitnessProfile:
    """Apply deltas on top of HUMAN_WORLD baseline weights."""
    base_weights = dict(HUMAN_WORLD.fitness_profile.weights)
    for trait, delta in weight_deltas.items():
        base_weights[trait] = base_weights.get(trait, 0.0) + delta
    return FitnessProfile(
        weights=base_weights,
        costs=dict(HUMAN_WORLD.fitness_profile.costs),
        default_cost=HUMAN_WORLD.fitness_profile.default_cost,
    )


# ---------------------------------------------------------------------------
# Seed a population from actor personality
# ---------------------------------------------------------------------------

def seed_actor_population(
    actor: Actor,
    size: int = 200,
    ticks_per_generation: int = 5,
) -> PopulationState:
    """
    Create a fresh PopulationState seeded from the actor's personality traits.
    Trait means ≈ actor's personality values; std = 0.15 (natural variance).
    """
    trait_means = {
        t: actor.personality.traits.get(t, 0.5)
        for t in _TRAITS
    }
    trait_stds = {t: 0.15 for t in _TRAITS}
    return PopulationState(
        size=size,
        trait_means=trait_means,
        trait_stds=trait_stds,
        ticks_per_generation=ticks_per_generation,
        generation=0,
    )


# ---------------------------------------------------------------------------
# Evolve the population
# ---------------------------------------------------------------------------

def evolve(
    state: PopulationState,
    fitness_profile: FitnessProfile,
    selection: SelectionPressure,
) -> PopulationState:
    """
    Reconstruct a population from state statistics, run ticks_per_generation
    steps of generational_step(), and return an updated PopulationState.
    """
    # Reconstruct population from stored means + stds
    attr_models: dict = {
        t: (AttrType.Psychological, NormalModel(
            mean=state.trait_means.get(t, 0.5),
            std=max(0.05, state.trait_stds.get(t, 0.15)),
        ))
        for t in _TRAITS
    }
    # Mark physical traits correctly
    for pt in ("strength", "speed"):
        if pt in attr_models:
            attr_models[pt] = (AttrType.Physical, attr_models[pt][1])

    world = WorldRules(
        archetypes=HUMAN_WORLD.archetypes,
        correlations=HUMAN_WORLD.correlations,
        env_zones=[],
        mutation=HUMAN_WORLD.mutation,
        fitness_profile=fitness_profile,
    )

    pop = generate_entities(
        count=state.size,
        etype="population",
        attr_models=attr_models,
        world=world,
    )

    # Run generational steps
    sel = SelectionPressure(
        intensity=selection.intensity,
        base_survival=selection.base_survival,
        reproductive_rate=selection.reproductive_rate,
        capacity=state.size,
    )
    for tick in range(state.ticks_per_generation):
        pop, _ = generational_step(pop, tick, world, sel)
        if len(pop) < 2:
            break   # extinction — keep last state

    # Compute new means and stds
    new_means: dict[str, float] = {}
    new_stds:  dict[str, float] = {}
    for trait in _TRAITS:
        vals = [a.strength for e in pop for a in e.attrs if a.name == trait]
        if vals:
            new_means[trait] = statistics.mean(vals)
            new_stds[trait]  = statistics.stdev(vals) if len(vals) > 1 else 0.10
        else:
            new_means[trait] = state.trait_means.get(trait, 0.5)
            new_stds[trait]  = state.trait_stds.get(trait, 0.15)

    return PopulationState(
        size=max(2, len(pop)),
        trait_means=new_means,
        trait_stds=new_stds,
        ticks_per_generation=state.ticks_per_generation,
        generation=state.generation + 1,
    )


# ---------------------------------------------------------------------------
# Population → capabilities
# ---------------------------------------------------------------------------

def population_to_capabilities(
    state: PopulationState,
    current_caps: dict[str, float],
) -> dict[str, float]:
    """
    Map evolved trait means to capability values.
    Only updates capabilities that already exist on the actor.
    Unknown capability keys are passed through unchanged.
    """
    updated = dict(current_caps)
    means = state.trait_means

    for cap, formula in _CAP_FORMULAS.items():
        if cap not in current_caps:
            continue
        raw = sum(means.get(trait, 0.5) * weight for trait, weight in formula)
        # Smooth update: 60% evolved + 40% existing (prevents wild swings)
        updated[cap] = round(0.60 * raw + 0.40 * current_caps[cap], 3)

    return updated


# ---------------------------------------------------------------------------
# Full per-actor update (called from runner._next_generation_actors)
# ---------------------------------------------------------------------------

def update_actor_population(
    actor: Actor,
    events: list[CausalEvent],
) -> Actor:
    """
    Given the events this generation, evolve the actor's population and
    update their capabilities. Returns an updated Actor copy.
    """
    if actor.population is None:
        return actor

    fitness_profile, selection = events_to_pressure(events, actor.id)
    new_pop   = evolve(actor.population, fitness_profile, selection)
    new_caps  = population_to_capabilities(new_pop, actor.capabilities)

    return actor.model_copy(update={
        "population":   new_pop,
        "capabilities": new_caps,
    })
