from __future__ import annotations
import random
import math
from dataclasses import dataclass
from typing import Protocol
from core.models import AttrType, EntityAttr, Entities
from core.rules import WorldRules


# ---------------------------------------------------------------------------
# StatModel protocol — any object with a .sample() -> float in [0, 1]
# ---------------------------------------------------------------------------

class StatModel(Protocol):
    def sample(self) -> float: ...


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


# ---------------------------------------------------------------------------
# Concrete stat models
# ---------------------------------------------------------------------------

@dataclass
class NormalModel:
    """Bell curve centred on `mean` with spread `std`."""
    mean: float = 0.5
    std: float = 0.15

    def sample(self) -> float:
        return _clamp(random.gauss(self.mean, self.std))


@dataclass
class UniformModel:
    """Flat distribution between `low` and `high`."""
    low: float = 0.0
    high: float = 1.0

    def sample(self) -> float:
        return random.uniform(self.low, self.high)


@dataclass
class BetaModel:
    """Beta distribution — naturally bounded to [0, 1].
    alpha=beta=2 → soft bell; alpha=0.5, beta=0.5 → U-shaped extremes.
    """
    alpha: float = 2.0
    beta: float = 2.0

    def sample(self) -> float:
        return random.betavariate(self.alpha, self.beta)


@dataclass
class BimodalModel:
    """Mixture of two Gaussians — models polarised populations."""
    mean1: float = 0.25
    std1: float = 0.1
    mean2: float = 0.75
    std2: float = 0.1
    weight: float = 0.5  # probability of drawing from the first peak

    def sample(self) -> float:
        if random.random() < self.weight:
            return _clamp(random.gauss(self.mean1, self.std1))
        return _clamp(random.gauss(self.mean2, self.std2))


@dataclass
class SkewedModel:
    """Approximates a skewed distribution via log-normal mapping."""
    mean: float = 0.5
    skew: float = 1.5  # >1 right-skewed, <1 left-skewed

    def sample(self) -> float:
        raw = random.lognormvariate(math.log(self.mean), self.skew * 0.4)
        return _clamp(raw / (raw + 1))


# ---------------------------------------------------------------------------
# EID edit-distance helpers
# ---------------------------------------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def _nearest_neighbors(entity: Entities, pool: list[Entities], k: int) -> list[Entities]:
    eid_str = str(entity.eid)
    ranked = sorted(
        (other for other in pool if other.eid != entity.eid),
        key=lambda o: _levenshtein(eid_str, str(o.eid)),
    )
    return ranked[:k]


def _apply_neighborhood_avg(entities: list[Entities]) -> None:
    """Replace each entity's attr strengths with the average of its 4–10 nearest neighbors."""
    for entity in entities:
        k = random.randint(4, 10)
        neighbors = _nearest_neighbors(entity, entities, k)
        if not neighbors:
            continue
        for attr in entity.attrs:
            peer_vals = [
                a.strength
                for neighbor in neighbors
                for a in neighbor.attrs
                if a.name == attr.name
            ]
            if peer_vals:
                attr.strength = sum(peer_vals) / len(peer_vals)


# ---------------------------------------------------------------------------
# Generic entity generator
# ---------------------------------------------------------------------------

# attr_models maps attr_name -> (AttrType, StatModel)
AttrSpec = dict[str, tuple[AttrType, StatModel]]


def generate_entities(
    count: int,
    etype: str,
    attr_models: AttrSpec,
    seed: int | None = None,
    world: WorldRules | None = None,
) -> list[Entities]:
    if seed is not None:
        random.seed(seed)

    entities: list[Entities] = []
    for eid in range(1, count + 1):
        entity = Entities(eid=eid, etype=etype)
        for attr_name, (attr_type, model) in attr_models.items():
            entity.add_attr(EntityAttr(
                name=attr_name,
                strength=model.sample(),
                attr_type=attr_type,
            ))
        # Step 1: archetype bias applied at birth, before social influence
        if world:
            world.assign_archetype(entity)
        entities.append(entity)

    # Step 2: neighbourhood averaging (social / epigenetic influence)
    _apply_neighborhood_avg(entities)

    # Steps 3-5: env pressure → trait correlations → mutation
    if world:
        world.apply_post_social(entities)

    return entities


# ---------------------------------------------------------------------------
# Convenience wrapper kept for backwards compat
# ---------------------------------------------------------------------------

def generate_humans(count: int = 1000, seed: int | None = None) -> list[Entities]:
    from core.rules import HUMAN_WORLD
    return generate_entities(
        count=count,
        etype="human",
        attr_models={
            "humour":            (AttrType.Psychological, NormalModel()),
            "strength":          (AttrType.Physical,      BetaModel(alpha=2, beta=5)),
            "aggression":        (AttrType.Psychological, BimodalModel()),
            "speed":             (AttrType.Physical,      UniformModel()),
            "charisma":          (AttrType.Psychological, SkewedModel(mean=0.4, skew=1.2)),
            "openness":          (AttrType.Psychological, NormalModel(mean=0.5, std=0.18)),
            "conscientiousness": (AttrType.Psychological, NormalModel(mean=0.5, std=0.15)),
            "extraversion":      (AttrType.Psychological, NormalModel(mean=0.5, std=0.20)),
            "agreeableness":     (AttrType.Psychological, BetaModel(alpha=3, beta=2)),
            "neuroticism":       (AttrType.Psychological, BetaModel(alpha=2, beta=3)),
        },
        seed=seed,
        world=HUMAN_WORLD,
    )


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import statistics

    humans = generate_humans(1000, seed=42)
    attr_names = [a.name for a in humans[0].attrs]

    print(f"{'Attribute':<20} {'mean':>6} {'stdev':>6} {'min':>6} {'max':>6}")
    print("-" * 48)
    for attr_name in attr_names:
        scores = [
            a.strength
            for h in humans
            for a in h.attrs
            if a.name == attr_name
        ]
        print(
            f"{attr_name:<20} "
            f"{statistics.mean(scores):>6.3f} "
            f"{statistics.stdev(scores):>6.3f} "
            f"{min(scores):>6.3f} "
            f"{max(scores):>6.3f}"
        )
