from __future__ import annotations
import math
import random
import statistics
from dataclasses import dataclass
from core.models import Entities
from core.rules import WorldRules
from core.reproduction import (
    fitness_score, reproduce, HeritabilityMap, HUMAN_HERITABILITY
)


# ---------------------------------------------------------------------------
# SelectionPressure  —  controls the strength of natural selection
#
# Science basis:
#   - intensity (s): selection coefficient. s=0 → neutral drift; s=1 → strong
#     selection. Corresponds to Wrightian fitness w = 1 + s·z (z = trait value).
#   - base_survival: fraction of population surviving each generation at mean
#     fitness. Models age-independent background mortality.
#   - reproductive_rate (R0): net reproductive rate. R0=2 → replacement level
#     (2 offspring per surviving pair). Drawn from ecology (Lotka 1925).
#   - capacity: carrying capacity — population cannot exceed this. Models
#     resource limitation (logistic growth, Verhulst 1838).
# ---------------------------------------------------------------------------

@dataclass
class SelectionPressure:
    intensity: float = 2.5          # sigmoid steepness; higher = harsher culling
    base_survival: float = 0.75     # P(survive) at exactly mean fitness
    reproductive_rate: float = 2.0  # R0: mean offspring per surviving entity
    capacity: int = 1000            # carrying capacity (K)


# ---------------------------------------------------------------------------
# Fitness normalisation
# ---------------------------------------------------------------------------

def _normalised_fitnesses(
    population: list[Entities], world: WorldRules
) -> tuple[list[float], float, float]:
    """Return (raw_scores, mean, std)."""
    raw = [fitness_score(e, world) for e in population]
    mu = statistics.mean(raw)
    sigma = statistics.stdev(raw) if len(raw) > 1 else 1e-6
    return raw, mu, sigma


# ---------------------------------------------------------------------------
# Survival selection
#
# P(survive | fitness) = sigmoid(intensity × (fitness − μ) / σ) × base_survival_scale
#
# Entities whose fitness is below the population mean face increasing mortality.
# This is stabilising selection — extreme values on either tail face pressure.
# Below-average individuals are culled stochastically, preserving some diversity
# (avoiding deterministic elitism which collapses genetic variance).
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def survival_selection(
    population: list[Entities],
    world: WorldRules,
    pressure: SelectionPressure,
) -> list[Entities]:
    """
    Stochastically removes entities with below-average fitness.
    Returns the surviving subset (always at least 2 to allow reproduction).
    """
    raw, mu, sigma = _normalised_fitnesses(population, world)

    # scale so that P(survive | fitness=μ) == base_survival
    base_scale = pressure.base_survival / _sigmoid(0.0)

    survivors = []
    for entity, score in zip(population, raw):
        z = pressure.intensity * (score - mu) / sigma
        p_survive = min(1.0, _sigmoid(z) * base_scale)
        if random.random() < p_survive:
            survivors.append(entity)

    # safety floor — need at least 2 parents
    if len(survivors) < 2:
        survivors = sorted(zip(population, raw), key=lambda x: x[1], reverse=True)
        survivors = [e for e, _ in survivors[:2]]

    return survivors


# ---------------------------------------------------------------------------
# Reproductive success
#
# Expected offspring per entity drawn from Poisson(λ_i) where:
#   λ_i = R0 × fitness_i / mean_fitness
#
# Poisson models discrete offspring counts with realistic variance (V = λ).
# Fitter entities produce more offspring; all have some chance (no hard cutoff).
# Total offspring is then soft-capped at carrying capacity via logistic scaling:
#   effective_R0 = R0 × (1 − N/K)   (Verhulst logistic correction)
# ---------------------------------------------------------------------------

def _offspring_counts(
    survivors: list[Entities],
    world: WorldRules,
    pressure: SelectionPressure,
) -> list[int]:
    raw, mu, _ = _normalised_fitnesses(survivors, world)
    mu = mu or 1e-6

    N = len(survivors)
    logistic_scale = max(0.1, 1.0 - N / pressure.capacity)
    effective_R0 = pressure.reproductive_rate * logistic_scale

    counts = []
    for score in raw:
        lam = effective_R0 * (score / mu)
        counts.append(max(0, round(random.gauss(lam, math.sqrt(lam + 1e-6)))))

    return counts


# ---------------------------------------------------------------------------
# Generational step  —  full one-generation pipeline
#
#   survive → assign offspring counts → reproduce → apply world rules
#   → enforce carrying capacity → return new population + generation stats
# ---------------------------------------------------------------------------

@dataclass
class GenerationStats:
    generation: int
    population_size: int
    survivors: int
    mean_fitness: float
    stdev_fitness: float
    min_fitness: float
    max_fitness: float
    mean_traits: dict[str, float]


def generational_step(
    population: list[Entities],
    generation: int,
    world: WorldRules,
    pressure: SelectionPressure = SelectionPressure(),
    heritability: HeritabilityMap = HUMAN_HERITABILITY,
) -> tuple[list[Entities], GenerationStats]:
    """
    Advance the population by one generation.

    Returns (new_population, stats).
    """
    # 1. Survival — differential mortality based on fitness
    survivors = survival_selection(population, world, pressure)

    # 2. Reproductive success — fitter survivors have more offspring
    counts = _offspring_counts(survivors, world, pressure)
    total_offspring = sum(counts)

    # 3. Build weighted parent pool from offspring counts
    parent_pool: list[Entities] = []
    for entity, count in zip(survivors, counts):
        parent_pool.extend([entity] * count)

    if len(parent_pool) < 2:
        parent_pool = survivors * 2  # fallback: any two survivors

    # 4. Reproduce using the weighted pool
    offspring = reproduce(
        population=parent_pool,
        world=world,
        heritability=heritability,
        offspring_count=min(total_offspring, pressure.capacity),
    )

    # 5. Enforce carrying capacity (K) — trim to weakest if over limit
    if len(offspring) > pressure.capacity:
        scores = [fitness_score(e, world) for e in offspring]
        offspring = [e for e, _ in sorted(zip(offspring, scores), key=lambda x: x[1], reverse=True)]
        offspring = offspring[:pressure.capacity]

    # 6. Apply env/correlation/mutation rules to new generation
    world.apply_post_social(offspring)

    # 7. Collect stats
    fit_scores = [fitness_score(e, world) for e in offspring]
    attr_names = {a.name for e in offspring for a in e.attrs}
    mean_traits = {
        name: statistics.mean(
            a.strength for e in offspring for a in e.attrs if a.name == name
        )
        for name in attr_names
    }

    stats = GenerationStats(
        generation=generation,
        population_size=len(offspring),
        survivors=len(survivors),
        mean_fitness=statistics.mean(fit_scores),
        stdev_fitness=statistics.stdev(fit_scores) if len(fit_scores) > 1 else 0.0,
        min_fitness=min(fit_scores),
        max_fitness=max(fit_scores),
        mean_traits=mean_traits,
    )

    return offspring, stats


# ---------------------------------------------------------------------------
# Smoke test — watch selection drive trait means over generations
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from core.generate import generate_humans
    from core.rules import HUMAN_WORLD

    pressure = SelectionPressure(intensity=2.5, base_survival=0.75, reproductive_rate=2.0, capacity=500)
    pop = generate_humans(500, seed=42)

    print(f"{'Gen':>4}  {'N':>5}  {'surv':>5}  {'fit_mean':>9}  {'fit_std':>8}  {'strength':>9}  {'aggression':>10}")
    print("-" * 70)

    for gen in range(10):
        pop, stats = generational_step(pop, gen, HUMAN_WORLD, pressure)
        print(
            f"{stats.generation:>4}  "
            f"{stats.population_size:>5}  "
            f"{stats.survivors:>5}  "
            f"{stats.mean_fitness:>9.4f}  "
            f"{stats.stdev_fitness:>8.4f}  "
            f"{stats.mean_traits.get('strength', 0):>9.4f}  "
            f"{stats.mean_traits.get('aggression', 0):>10.4f}"
        )
