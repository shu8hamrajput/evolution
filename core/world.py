from __future__ import annotations
import logging
import math
import random
import statistics
from dataclasses import dataclass, field
from core.models import Entities

log = logging.getLogger("evolution.world")
from core.rules import WorldRules, HUMAN_WORLD
from core.reproduction import HeritabilityMap, HUMAN_HERITABILITY, fitness_score, crossover
from core.selection import SelectionPressure, survival_selection, GenerationStats
from core.social import SocialStructure, KinSelectionConfig, HUMAN_SOCIAL
from core.interactions import InteractionEngine
from core.lineage import LineageTracker


# ---------------------------------------------------------------------------
# Lifespan model
#
# Science: Gompertz (1825) showed mortality risk increases exponentially with
# age. We model max_age as Weibull-distributed (generalises exponential),
# then modify it by fitness — high-fitness entities live longer.
# This matches empirical data: physical fitness predicts longevity
# (Blair et al. 1989 Cooper Center study).
# ---------------------------------------------------------------------------

@dataclass
class LifespanModel:
    mean: float = 8.0        # mean lifespan in generations
    spread: float = 2.5      # Weibull scale spread
    shape: float = 4.0       # Weibull shape (>1 = aging hazard; 3-4 = human-like)
    fitness_bonus: float = 4.0  # extra generations at peak fitness (score=1.0 vs 0.0)

    def draw(self, fitness: float = 0.5) -> int:
        # Weibull: k=shape, λ=mean — aging hazard increases with age
        scale = self.mean * (self.spread / self.mean) ** (1.0 / self.shape)
        base = random.weibullvariate(scale, self.shape)
        bonus = self.fitness_bonus * fitness
        return max(1, round(base + bonus))


HUMAN_LIFESPAN = LifespanModel(mean=8.0, spread=2.5, shape=3.5, fitness_bonus=4.0)


# ---------------------------------------------------------------------------
# Age-dependent mortality  (Gompertz hazard)
#
# h(t) = a · exp(b · t)  where t = age / max_age (normalised)
# Baseline mortality (a) is low in youth; exponential term (b) models senescence.
# Entities also face fitness-based culling separately via survival_selection.
# ---------------------------------------------------------------------------

def _gompertz_survive(entity: Entities, a: float = 0.02, b: float = 4.0) -> bool:
    if entity.max_age <= 0:
        return True
    t = entity.age / entity.max_age          # normalised age in [0, 1]
    hazard = a * math.exp(b * t)             # Gompertz hazard rate
    return random.random() > min(hazard, 1.0)


# ---------------------------------------------------------------------------
# Population stats helper
# ---------------------------------------------------------------------------

def _pop_stats(population: list[Entities], world: WorldRules) -> dict:
    if not population:
        return {}
    scores = [fitness_score(e, world) for e in population]
    attr_names = {a.name for e in population for a in e.attrs}
    return {
        "mean_fitness": statistics.mean(scores),
        "stdev_fitness": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "min_fitness": min(scores),
        "max_fitness": max(scores),
        "mean_age": statistics.mean(e.age for e in population),
        "mean_traits": {
            name: statistics.mean(
                a.strength for e in population for a in e.attrs if a.name == name
            )
            for name in attr_names
        },
    }


# ---------------------------------------------------------------------------
# World  —  stateful simulation container
#
# tick() pipeline:
#   1. Rebuild social groups (kin clusters)
#   2. Apply kin selection deltas (Hamilton's rule)
#   3. Age all entities (+1 generation)
#   4. Natural lifespan deaths  (age >= max_age)
#   5. Gompertz age-hazard culling  (stochastic senescence)
#   6. Fitness-based survival selection  (selection.py)
#   7. Multilevel fitness weighting  (Price equation)
#   8. Fitness-proportionate reproduction
#   9. Assign lifespan + register ancestry for newborns
#  10. Enforce carrying capacity  (trim weakest if over K)
#  11. Apply world rules to newborns  (env zones, correlations, mutation)
#  12. Merge survivors + newborns → next generation
#  13. Record GenerationStats
# ---------------------------------------------------------------------------

@dataclass
class World:
    population: list[Entities]
    rules: WorldRules = field(default_factory=lambda: HUMAN_WORLD)
    pressure: SelectionPressure = field(default_factory=SelectionPressure)
    heritability: HeritabilityMap = field(default_factory=lambda: HUMAN_HERITABILITY)
    lifespan: LifespanModel = field(default_factory=lambda: HUMAN_LIFESPAN)
    social_config: KinSelectionConfig = field(default_factory=lambda: HUMAN_SOCIAL)
    generation: int = 0
    _next_eid: int = field(init=False)
    _social: SocialStructure = field(init=False)
    _interactions: InteractionEngine = field(init=False)
    _lineage: LineageTracker = field(init=False)
    history: list[GenerationStats] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._next_eid = max((e.eid for e in self.population), default=0) + 1
        self._social = SocialStructure()
        self._interactions = InteractionEngine()
        for entity in self.population:
            self._social.register_birth(entity)
            self._interactions.register(entity)
            if entity.max_age == 0:
                fit = fitness_score(entity, self.rules)
                entity.max_age = self.lifespan.draw(fit)
        self._lineage = LineageTracker(
            founders=frozenset(e.eid for e in self.population),
            ancestry=self._social.ancestry,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def tick(self) -> GenerationStats:
        self.generation += 1

        # 1. Rebuild kin groups from current population
        self._social.rebuild_groups(self.population, max_group_size=15)

        # 2. Update dominance hierarchy within groups
        self._interactions.update_hierarchy(self._social, self.population)

        # 3. Run entity-to-entity interactions (conflict/cooperation/persuasion/competition)
        #    Metabolism fires first so starving entities are already weakened
        self._interactions.metabolise(self.population)
        tick_events = self._interactions.run_group_interactions(self.population, self._social)

        # Apply trait nudges from interactions (social learning, trauma)
        for event in tick_events:
            pop_map = {e.eid: e for e in self.population}
            for eid, nudges in event.trait_nudges.items():
                entity = pop_map.get(eid)
                if entity is None:
                    continue
                for attr in entity.attrs:
                    if attr.name in nudges:
                        attr.strength = max(0.0, min(1.0, attr.strength + nudges[attr.name]))

        # 4. Kin selection — compute fitness deltas from altruistic acts (Hamilton's rule)
        kin_deltas = self._social.apply_kin_selection(
            self.population, self.rules, self.social_config
        )

        # 5. Age everyone
        for e in self.population:
            e.age += 1

        # 6. Natural lifespan deaths
        alive = [e for e in self.population if e.age < e.max_age]

        # 5. Gompertz senescent hazard (age-related stochastic death)
        alive = [e for e in alive if _gompertz_survive(e)]

        # 6. Fitness-based survival selection (differential culling)
        if len(alive) >= 2:
            alive = survival_selection(alive, self.rules, self.pressure)

        survivors = len(alive)

        # 7. Multilevel fitness: blend individual + group fitness (Price equation)
        pop_map = {e.eid: e for e in alive}
        fit_scores = [
            max(0.0,
                self._social.multilevel_fitness(
                    e, fitness_score(e, self.rules), self.rules, pop_map, self.social_config
                ) + kin_deltas.get(e.eid, 0.0)
            )
            for e in alive
        ]

        # 8. Reproduce — fill deficit to carrying capacity
        deficit = self.pressure.capacity - len(alive)
        offspring: list[Entities] = []

        if deficit > 0 and len(alive) >= 2:
            for _ in range(deficit):
                p1 = random.choices(alive, weights=fit_scores, k=1)[0]
                p2 = random.choices(alive, weights=fit_scores, k=1)[0]
                while p2.eid == p1.eid and len(alive) > 1:
                    p2 = random.choices(alive, weights=fit_scores, k=1)[0]

                child = crossover(p1, p2, alive, self.heritability, self._next_eid)
                self._next_eid += 1

                # Register ancestry + assign lifespan + register with interaction engine
                self._social.register_birth(child)
                self._interactions.register(child)
                child_fit = fitness_score(child, self.rules)
                child.max_age = self.lifespan.draw(child_fit)

                self.rules.assign_archetype(child)
                offspring.append(child)

            # Apply world rules to newborns only
            self.rules.apply_post_social(offspring)

        # Deregister the dead from the interaction engine
        alive_eids = {e.eid for e in alive}
        for e in self.population:
            if e.eid not in alive_eids and e.eid not in {c.eid for c in offspring}:
                self._interactions.deregister(e.eid)

        # Merge and enforce carrying capacity
        self.population = alive + offspring
        if len(self.population) > self.pressure.capacity:
            scored = sorted(
                zip(self.population, [fitness_score(e, self.rules) for e in self.population]),
                key=lambda x: x[1],
                reverse=True,
            )
            self.population = [e for e, _ in scored[: self.pressure.capacity]]

        # 11. Stats (include social layer)
        stats = self._make_stats(survivors)
        self.history.append(stats)
        self._lineage.snapshot(self.population)
        log.info(
            "gen=%d  pop=%d  survivors=%d  fitness=%.4f+/-%.4f  "
            "groups=%d  offspring=%d  extinct_lineages=%d",
            stats.generation, stats.population_size, stats.survivors,
            stats.mean_fitness, stats.stdev_fitness,
            len(self._social.groups), len(offspring),
            self._lineage.extinct_count(),
        )
        return stats

    def run(self, generations: int) -> list[GenerationStats]:
        return [self.tick() for _ in range(generations)]

    def is_extinct(self) -> bool:
        return len(self.population) == 0

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _make_stats(self, survivors: int) -> GenerationStats:
        p = self.population
        if not p:
            return GenerationStats(
                generation=self.generation,
                population_size=0,
                survivors=0,
                mean_fitness=0.0,
                stdev_fitness=0.0,
                min_fitness=0.0,
                max_fitness=0.0,
                mean_traits={},
            )
        scores = [fitness_score(e, self.rules) for e in p]
        attr_names = {a.name for e in p for a in e.attrs}
        return GenerationStats(
            generation=self.generation,
            population_size=len(p),
            survivors=survivors,
            mean_fitness=statistics.mean(scores),
            stdev_fitness=statistics.stdev(scores) if len(scores) > 1 else 0.0,
            min_fitness=min(scores),
            max_fitness=max(scores),
            mean_traits={
                name: statistics.mean(
                    a.strength for e in p for a in e.attrs if a.name == name
                )
                for name in attr_names
            },
        )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from core.generate import generate_humans

    pop = generate_humans(300, seed=42)
    world = World(
        population=pop,
        rules=HUMAN_WORLD,
        pressure=SelectionPressure(intensity=2.5, base_survival=0.75, reproductive_rate=2.0, capacity=300),
        lifespan=HUMAN_LIFESPAN,
    )

    header = f"{'Gen':>4}  {'N':>5}  {'surv':>5}  {'fitness':>8}  {'age_mean':>8}  {'strength':>9}  {'openness':>9}"
    print(header)
    print("-" * len(header))

    for stats in world.run(15):
        print(
            f"{stats.generation:>4}  "
            f"{stats.population_size:>5}  "
            f"{stats.survivors:>5}  "
            f"{stats.mean_fitness:>8.4f}  "
            f"{statistics.mean(e.age for e in world.population):>8.2f}  "
            f"{stats.mean_traits.get('strength', 0):>9.4f}  "
            f"{stats.mean_traits.get('openness', 0):>9.4f}"
        )

    if world.is_extinct():
        print("\n[EXTINCT]")
    else:
        print(f"\nSurvived {world.generation} generations — {len(world.population)} entities remain.")
