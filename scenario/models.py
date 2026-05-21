from __future__ import annotations
from enum import Enum
from typing import Any, Callable
from pydantic import BaseModel, Field

MODEL = "claude-sonnet-4-6"


class StopSimulation(Exception):
    """Raised by an InterveneFn to end the simulation early."""


# Callable[[WorldSnapshot], list[TriggerEvent]]
# Returns triggers to inject into the next generation (empty list = skip).
# Raise StopSimulation to end the run after the current generation.
InterveneFn = Callable[["WorldSnapshot"], "list[TriggerEvent]"]


class PersonalityMode(str, Enum):
    FIXED    = "fixed"     # unchanged across all generations
    EVOLVE   = "evolve"    # drifts based on experienced events
    REASSIGN = "reassign"  # randomly redistributed each generation


class ActorType(str, Enum):
    PERSON  = "person"
    NATION  = "nation"
    SPECIES = "species"
    FACTION = "faction"


class ActorPersonality(BaseModel):
    traits: dict[str, float]   # 0.0–1.0; uses same names as core/models trait system
    values: list[str]          # e.g. ["territorial expansion", "honor"]
    decision_style: str        # e.g. "calculated aggressor, prefers decisive action"
    known_biases: list[str]    # e.g. ["zero-sum thinking", "historical grievance"]


class PopulationState(BaseModel):
    """
    Lightweight snapshot of an actor's biological population.

    Stores trait means + spreads rather than full entity lists to keep
    JSON serialization compact.  Each generation the population is
    reconstructed from these statistics, evolved under scenario-derived
    selection pressures, and the new statistics stored back.
    """
    size:                 int   = 200
    trait_means:          dict[str, float] = Field(default_factory=dict)
    trait_stds:           dict[str, float] = Field(default_factory=dict)
    ticks_per_generation: int   = 5
    generation:           int   = 0


class MemoryEntry(BaseModel):
    event_id:       str
    generation:     int
    action:         str            # what happened
    actor_role:     str            # "actor" | "affected"
    effects:        list[str]      # top-3 immediate effects
    is_existential: bool           # True = permanent; False = decays over time
    weight:         float = 1.0   # 1.0 → 0.75 → 0.56 … pruned at <0.10 (unless existential)


class Actor(BaseModel):
    id: str
    name: str
    type: ActorType
    personality: ActorPersonality
    capabilities: dict[str, float]     # domain power: military, economic, diplomatic, etc.
    relationships: dict[str, str]      # actor_id -> "ally/rival/neutral/hostile/vassal"
    state:      dict[str, Any]    = Field(default_factory=dict)
    memories:   list[MemoryEntry] = Field(default_factory=list)
    population: PopulationState | None = None


# ---------------------------------------------------------------------------
# Event — one node in the causal chain
# ---------------------------------------------------------------------------

class CausalEvent(BaseModel):
    id: str
    generation: int
    cause_id: str | None = None        # parent event id; None = scenario root trigger
    actors: list[str]                  # actor ids involved
    action: str                        # what happened (1–2 sentences)
    reasoning: str                     # WHY the actor did this (personality-driven)
    immediate_effects: list[str]       # concrete changes to world state
    affected_actors: list[str]         # who responds next in the cascade
    relationship_changes: dict[str, str] = Field(default_factory=dict)
    cascade_depth: int = 0


# ---------------------------------------------------------------------------
# World snapshot — full state at one generation boundary
# ---------------------------------------------------------------------------

class WorldSnapshot(BaseModel):
    generation: int
    actors: dict[str, Actor]
    events: list[CausalEvent] = Field(default_factory=list)
    narrative: str = ""                # LLM-written generation summary


# ---------------------------------------------------------------------------
# Scenario — the full definition loaded from JSON
# ---------------------------------------------------------------------------

class TriggerEvent(BaseModel):
    description: str
    affected_actors: list[str]


class Scenario(BaseModel):
    name: str
    description: str
    generation_unit: str               # "decade" | "year" | "century" | custom
    actors: list[Actor]
    trigger_events: list[TriggerEvent]
    personality_mode: PersonalityMode = PersonalityMode.FIXED
    max_cascade_depth: int = 3
    max_generations: int = 5


