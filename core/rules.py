from __future__ import annotations
import random
from dataclasses import dataclass, field
from core.models import Entities


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def _get(entity: Entities, name: str) -> float | None:
    return next((a.strength for a in entity.attrs if a.name == name), None)


def _set(entity: Entities, name: str, value: float) -> None:
    for a in entity.attrs:
        if a.name == name:
            a.strength = _clamp(value)


# ---------------------------------------------------------------------------
# Archetypes  (inspired by personality typologies — Jung, Big Five, MBTI)
# Each archetype biases the raw sampled values before any social influence.
# ---------------------------------------------------------------------------

@dataclass
class LifeArchetype:
    """
    A heritable personality template drawn at birth.
    Biases reflect documented trait clusters (e.g. warriors → high aggression
    & strength; scholars → high openness & low aggression).
    """
    name: str
    weight: float                        # selection probability
    trait_biases: dict[str, float]       # attr_name → additive delta


# ---------------------------------------------------------------------------
# Trait Correlations  (Pleiotropy / Epistasis / Big Five intercorrelations)
# Applied after neighbourhood averaging to reflect that social environment
# still cannot override deep biological linkages.
# ---------------------------------------------------------------------------

@dataclass
class TraitCorrelation:
    """
    When `source` exceeds `threshold`, scale `target` by `factor`.

    Science basis:
    - Agreeableness ↑  → Aggression ↓          (Costa & McCrae 1992)
    - Conscientiousness ↑ → Strength ↑         (discipline → fitness)
    - Neuroticism ↑    → Agreeableness ↓        (anxiety impairs cooperation)
    - Strength ↑       → Speed ↓               (muscle-mass / agility tradeoff)
    - Extraversion ↑   → Charisma ↑            (social fluency)
    - Openness ↑       → Aggression ↓           (curiosity reduces hostility)
    """
    source: str
    target: str
    threshold: float
    factor: float          # multiplicative: <1 suppresses, >1 amplifies


# ---------------------------------------------------------------------------
# Environmental Zones  (Niche ecology, selective pressure)
# EID acts as a spatial proxy — contiguous EIDs inhabit the same region.
# ---------------------------------------------------------------------------

@dataclass
class EnvZone:
    """
    Additive pressure on traits for entities in [eid_start, eid_end].

    Science basis: Darwinian selection — traits conferring survival advantage
    in a given environment get pushed upward; costly traits get pushed down.
    """
    name: str
    eid_start: int
    eid_end: int
    pressures: dict[str, float]          # attr_name → additive delta


# ---------------------------------------------------------------------------
# Mutation  (Genetic drift & point mutation)
# ---------------------------------------------------------------------------

@dataclass
class MutationRule:
    """
    Each attribute has a `rate` chance of a random ±`magnitude` perturbation.

    Science basis: neutral mutation / genetic drift — random walk around the
    population mean independent of selection pressure.
    """
    rate: float = 0.05
    magnitude: float = 0.08


# ---------------------------------------------------------------------------
# FitnessProfile  —  directional selection gradient (Lande & Arnold 1983)
#
# Each trait has a weight and an optional quadratic cost coefficient:
#
#   positive weight, cost c > 0:
#       score(v) = w · v · (1 − c · v)
#       Concave parabola; maximised at v* = 1/(2c).
#       c = 0.60 → optimum at v*=0.83  (mild ceiling pressure)
#       c = 0.70 → optimum at v*=0.71  (strong ceiling pressure)
#       c = 0.80 → optimum at v*=0.625 (only for very costly traits)
#       c = 0.00 → linear (no ceiling pressure)
#
#   negative weight (trait penalised):
#       score(v) = w · v  (linear; cost not applied — no double-penalty)
#
# Science: stabilising selection on costly traits (Lande & Arnold 1983).
# Biological analogy: muscle bulk has energy/agility cost; high aggression
# draws injury; excessive neuroticism drives cortisol-mediated illness.
# ---------------------------------------------------------------------------

@dataclass
class FitnessProfile:
    weights: dict[str, float] = field(default_factory=dict)
    costs:   dict[str, float] = field(default_factory=dict)
    default_weight: float = 0.10
    default_cost:   float = 0.0

    def score(self, trait: str, value: float) -> float:
        """Fitness contribution of a single trait at the given value."""
        w = self.weights.get(trait, self.default_weight)
        if w <= 0:
            return w * value                           # linear for penalised traits
        c = self.costs.get(trait, self.default_cost)
        return w * value * (1.0 - c * value)          # quadratic for favoured traits


# ---------------------------------------------------------------------------
# WorldRules  —  full pipeline orchestrator
# ---------------------------------------------------------------------------

@dataclass
class WorldRules:
    archetypes: list[LifeArchetype] = field(default_factory=list)
    correlations: list[TraitCorrelation] = field(default_factory=list)
    env_zones: list[EnvZone] = field(default_factory=list)
    mutation: MutationRule = field(default_factory=MutationRule)
    fitness_profile: FitnessProfile = field(default_factory=FitnessProfile)

    def assign_archetype(self, entity: Entities) -> None:
        """Step 1 — applied immediately after raw sampling."""
        if not self.archetypes:
            return
        weights = [a.weight for a in self.archetypes]
        archetype = random.choices(self.archetypes, weights=weights, k=1)[0]
        for attr in entity.attrs:
            bias = archetype.trait_biases.get(attr.name, 0.0)
            attr.strength = _clamp(attr.strength + bias)

    def apply_post_social(self, entities: list[Entities]) -> None:
        """Steps 2–4 — applied after neighbourhood averaging."""
        for entity in entities:
            self._apply_env_zones(entity)
            self._apply_correlations(entity)
            self._apply_mutation(entity)

    def _apply_env_zones(self, entity: Entities) -> None:
        for zone in self.env_zones:
            if zone.eid_start <= entity.eid <= zone.eid_end:
                for attr_name, delta in zone.pressures.items():
                    v = _get(entity, attr_name)
                    if v is not None:
                        _set(entity, attr_name, v + delta)

    def _apply_correlations(self, entity: Entities) -> None:
        for corr in self.correlations:
            src = _get(entity, corr.source)
            tgt = _get(entity, corr.target)
            if src is not None and tgt is not None and src > corr.threshold:
                _set(entity, corr.target, tgt * corr.factor)

    def _apply_mutation(self, entity: Entities) -> None:
        for attr in entity.attrs:
            if random.random() < self.mutation.rate:
                delta = random.uniform(-self.mutation.magnitude, self.mutation.magnitude)
                attr.strength = _clamp(attr.strength + delta)


# ---------------------------------------------------------------------------
# Default human world  —  ready-to-use preset
# ---------------------------------------------------------------------------

HUMAN_WORLD = WorldRules(
    fitness_profile=FitnessProfile(
        weights={
            "strength":          0.10,
            "speed":             0.08,
            "aggression":       -0.06,
            "openness":          0.10,
            "conscientiousness": 0.12,
            "humour":            0.08,
            "charisma":          0.10,
            "extraversion":      0.08,
            "agreeableness":     0.10,
            "neuroticism":      -0.10,
        },
        costs={
            "strength":          0.65,  # energy cost, agility tradeoff; v*≈0.77
            "speed":             0.60,  # endurance tradeoff; v*≈0.83
            "openness":          0.50,  # impracticality at extremes; v*≈1.0
            "conscientiousness": 0.58,  # rigidity cost; v*≈0.86
            "humour":            0.55,  # impracticality; v*≈0.91
            "charisma":          0.50,  # manipulation backlash; v*≈1.0
            "extraversion":      0.58,  # social fatigue; v*≈0.86
            "agreeableness":     0.62,  # naivety, exploitation; v*≈0.81
        },
        default_cost=0.55,
    ),
    archetypes=[
        # Warrior — fight/flight dominant, physical
        LifeArchetype("warrior",  0.12, {"strength": 0.20, "aggression": 0.18, "speed": 0.10, "agreeableness": -0.10}),
        # Scholar — curious, disciplined, non-violent
        LifeArchetype("scholar",  0.14, {"openness": 0.22, "conscientiousness": 0.15, "aggression": -0.12, "strength": -0.08}),
        # Empath — prosocial, emotionally reactive
        LifeArchetype("empath",   0.18, {"agreeableness": 0.20, "charisma": 0.12, "neuroticism": 0.12, "aggression": -0.10}),
        # Survivor — resilient generalist
        LifeArchetype("survivor", 0.22, {"conscientiousness": 0.14, "speed": 0.10, "humour": 0.05}),
        # Leader — charismatic, extraverted, driven
        LifeArchetype("leader",   0.10, {"charisma": 0.24, "extraversion": 0.20, "conscientiousness": 0.10, "neuroticism": -0.10}),
        # Drifter — no strong bias; models neutral genetic baseline
        LifeArchetype("neutral",  0.24, {}),
    ],
    correlations=[
        # Big Five: agreeableness suppresses aggression
        TraitCorrelation("agreeableness",     "aggression",     threshold=0.60, factor=0.55),
        # Conscientiousness → physical discipline
        TraitCorrelation("conscientiousness", "strength",       threshold=0.70, factor=1.30),
        # Neuroticism undermines cooperation
        TraitCorrelation("neuroticism",       "agreeableness",  threshold=0.65, factor=0.70),
        # Muscle-mass / agility tradeoff (Lombardi principle)
        TraitCorrelation("strength",          "speed",          threshold=0.75, factor=0.80),
        # Social fluency drives charisma
        TraitCorrelation("extraversion",      "charisma",       threshold=0.60, factor=1.25),
        # Curious minds are less hostile
        TraitCorrelation("openness",          "aggression",     threshold=0.65, factor=0.70),
        # Humour is a social lubricant — correlated with extraversion
        TraitCorrelation("extraversion",      "humour",         threshold=0.55, factor=1.15),
    ],
    env_zones=[
        # Frontier — scarcity, predation; aggression & speed selected up
        EnvZone("frontier",  1,   200, {"aggression": 0.08, "speed": 0.07, "agreeableness": -0.06}),
        # Heartland — stable, social; cooperation and charisma selected up
        EnvZone("heartland", 300, 600, {"agreeableness": 0.07, "charisma": 0.06, "neuroticism": -0.05}),
        # Academy — knowledge hub; openness and conscientiousness selected up
        EnvZone("academy",   650, 850, {"openness": 0.10, "conscientiousness": 0.07, "aggression": -0.08}),
        # Wilderness — isolation; survival traits, lower social traits
        EnvZone("wilderness",900, 1000,{"speed": 0.06, "strength": 0.05, "charisma": -0.07, "extraversion": -0.06}),
    ],
    mutation=MutationRule(rate=0.05, magnitude=0.08),
)
