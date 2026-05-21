from __future__ import annotations
import random
from dataclasses import dataclass, field
from core.models import Entities, EntityAttr, AttrType
from core.rules import WorldRules


# ---------------------------------------------------------------------------
# Heritability  (h²)
# Fraction of trait variance that is genetic rather than environmental.
# Science: twin studies (Bouchard 1990) give h² per Big Five trait.
# h²=1.0 → offspring is pure mid-parent; h²=0.0 → regression to pop mean.
# ---------------------------------------------------------------------------

@dataclass
class HeritabilityMap:
    default: float = 0.5
    overrides: dict[str, float] = field(default_factory=dict)

    def get(self, attr_name: str) -> float:
        return self.overrides.get(attr_name, self.default)


# Empirically grounded defaults (meta-analyses, Polderman et al. 2015)
HUMAN_HERITABILITY = HeritabilityMap(
    default=0.50,
    overrides={
        "openness":          0.57,
        "conscientiousness": 0.49,
        "extraversion":      0.54,
        "agreeableness":     0.42,
        "neuroticism":       0.48,
        "strength":          0.65,   # physical traits more heritable
        "speed":             0.60,
        "aggression":        0.50,
        "charisma":          0.40,
        "humour":            0.32,   # most environmentally shaped
    },
)


# ---------------------------------------------------------------------------
# Fitness
# Zone-aware weighted sum of trait strengths.
# Entities in a zone are scored by how well their traits match that zone's
# selection pressure direction (positive delta = favoured trait).
# ---------------------------------------------------------------------------

def fitness_score(entity: Entities, world: WorldRules) -> float:
    attr_map = {a.name: a.strength for a in entity.attrs}

    # Quadratic fitness landscape: w·v·(1−c·v) for favoured traits,
    # w·v (linear) for penalised traits. Lande & Arnold (1983).
    profile = world.fitness_profile
    score = sum(profile.score(name, strength) for name, strength in attr_map.items())

    # Zone bonuses layer on top — spatial / contextual modifiers
    for zone in world.env_zones:
        if zone.eid_start <= entity.eid <= zone.eid_end:
            for attr_name, pressure in zone.pressures.items():
                v = attr_map.get(attr_name, 0.0)
                score += pressure * v if pressure > 0 else abs(pressure) * (1.0 - v)

    return max(0.0, score)


# ---------------------------------------------------------------------------
# Parent selection  —  fitness-proportionate (roulette wheel)
# ---------------------------------------------------------------------------

def _select_parent(population: list[Entities], weights: list[float]) -> Entities:
    return random.choices(population, weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# Crossover  (quantitative genetics / breeder's equation)
#
# offspring_trait = h² × mid_parent + (1 − h²) × pop_mean + ε
#
# where ε ~ N(0, σ_env) models non-genetic developmental noise.
# This is the standard infinitesimal model (Fisher 1918).
# ---------------------------------------------------------------------------

def _pop_mean(population: list[Entities], attr_name: str) -> float:
    vals = [a.strength for e in population for a in e.attrs if a.name == attr_name]
    return sum(vals) / len(vals) if vals else 0.5


def crossover(
    p1: Entities,
    p2: Entities,
    population: list[Entities],
    heritability: HeritabilityMap,
    next_eid: int,
    env_noise_sd: float = 0.04,
) -> Entities:
    child = Entities(eid=next_eid, etype=p1.etype, parent_eids=(p1.eid, p2.eid))

    p1_map = {a.name: a for a in p1.attrs}
    p2_map = {a.name: a for a in p2.attrs}
    all_attrs = set(p1_map) | set(p2_map)

    for attr_name in all_attrs:
        a1 = p1_map.get(attr_name)
        a2 = p2_map.get(attr_name)

        if a1 is None or a2 is None:
            # inherit from whichever parent has the trait
            src = a1 or a2
            child.add_attr(EntityAttr(src.name, src.strength, src.attr_type))
            continue

        h2 = heritability.get(attr_name)
        mid_parent = (a1.strength + a2.strength) / 2.0
        pop_mean = _pop_mean(population, attr_name)
        noise = random.gauss(0, env_noise_sd)

        strength = h2 * mid_parent + (1.0 - h2) * pop_mean + noise
        child.add_attr(EntityAttr(
            name=attr_name,
            strength=max(0.0, min(1.0, strength)),
            attr_type=a1.attr_type,
        ))

    return child


# ---------------------------------------------------------------------------
# Reproduce  —  produce `offspring_count` children from the current population
# ---------------------------------------------------------------------------

def reproduce(
    population: list[Entities],
    world: WorldRules,
    heritability: HeritabilityMap = HUMAN_HERITABILITY,
    offspring_count: int | None = None,
    env_noise_sd: float = 0.04,
) -> list[Entities]:
    """
    Returns a new generation of entities.

    Selection: fitness-proportionate (fitter entities more likely to reproduce).
    Inheritance: breeder's equation with per-trait heritability.
    Post-birth: archetype assignment + mutation from WorldRules.
    """
    if offspring_count is None:
        offspring_count = len(population)

    fitnesses = [fitness_score(e, world) for e in population]
    next_eid = max(e.eid for e in population) + 1

    offspring: list[Entities] = []
    for i in range(offspring_count):
        p1 = _select_parent(population, fitnesses)
        # second parent must differ from first
        p2 = _select_parent(population, fitnesses)
        while p2.eid == p1.eid and len(population) > 1:
            p2 = _select_parent(population, fitnesses)

        child = crossover(p1, p2, population, heritability, next_eid + i, env_noise_sd)

        # archetype assigned at birth (like epigenetic imprinting)
        world.assign_archetype(child)
        offspring.append(child)

    # mutation pass over all offspring
    world.mutation  # confirm rule exists
    for child in offspring:
        world._apply_mutation(child)

    return offspring


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import statistics
    from core.generate import generate_humans
    from core.rules import HUMAN_WORLD

    gen0 = generate_humans(200, seed=42)
    print(f"Generation 0: {len(gen0)} entities")

    for gen_num in range(1, 6):
        gen0 = reproduce(gen0, HUMAN_WORLD, offspring_count=len(gen0))
        scores = [fitness_score(e, HUMAN_WORLD) for e in gen0]
        attrs = {
            a.name: statistics.mean(a.strength for e in gen0 for a in e.attrs if a.name == a.name)
            for a in gen0[0].attrs
        }
        print(
            f"Generation {gen_num}: "
            f"mean_fitness={statistics.mean(scores):.3f}  "
            f"stdev={statistics.stdev(scores):.3f}"
        )
