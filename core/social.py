from __future__ import annotations
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from core.models import Entities
from core.rules import WorldRules
from core.reproduction import fitness_score


# ---------------------------------------------------------------------------
# Relatedness  (Hamilton 1964)
#
# r = coefficient of relatedness = P(sharing an allele identical by descent)
#   r = 1.0  self
#   r = 0.5  parent / full sibling
#   r = 0.25 grandparent / half-sibling / aunt/uncle
#   r = 0.125 first cousin
#
# We compute r by tracing shared ancestry up to `depth` generations.
# Each generation halves the probability of sharing an allele.
# ---------------------------------------------------------------------------

Ancestry = dict[int, tuple[int, int]]   # eid -> (parent1_eid, parent2_eid)


def _ancestor_weights(eid: int, ancestry: Ancestry, depth: int) -> dict[int, float]:
    """Return {ancestor_eid: allele-sharing probability} up to `depth` generations."""
    if depth == 0 or eid == 0 or eid not in ancestry:
        return {eid: 1.0}
    p1, p2 = ancestry[eid]
    result: dict[int, float] = {}
    for parent, prob in ((p1, 0.5), (p2, 0.5)):
        if parent == 0:
            continue
        for anc, w in _ancestor_weights(parent, ancestry, depth - 1).items():
            result[anc] = result.get(anc, 0.0) + prob * w
    return result


def relatedness(eid_a: int, eid_b: int, ancestry: Ancestry, depth: int = 5) -> float:
    if eid_a == eid_b:
        return 1.0
    anc_a = _ancestor_weights(eid_a, ancestry, depth)
    anc_b = _ancestor_weights(eid_b, ancestry, depth)
    shared = set(anc_a) & set(anc_b)
    return min(1.0, sum(anc_a[k] * anc_b[k] for k in shared))


# ---------------------------------------------------------------------------
# KinGroup  —  a family / tribe cluster
#
# Dunbar's number (Dunbar 1992) — cognitive limit on stable relationships:
#   Layer 1 (support clique):    ~5   → nuclear family
#   Layer 2 (sympathy group):    ~15  → extended family / band
#   Layer 3 (active network):    ~50  → clan
#   Layer 4 (tribe):             ~150 → Dunbar's number
# ---------------------------------------------------------------------------

@dataclass
class KinGroup:
    group_id: int
    member_eids: list[int] = field(default_factory=list)

    def mean_relatedness(self, ancestry: Ancestry) -> float:
        if len(self.member_eids) < 2:
            return 1.0
        pairs = [
            relatedness(a, b, ancestry)
            for i, a in enumerate(self.member_eids)
            for b in self.member_eids[i + 1:]
        ]
        return statistics.mean(pairs) if pairs else 0.0

    def group_fitness(self, pop_map: dict[int, Entities], world: WorldRules) -> float:
        members = [pop_map[eid] for eid in self.member_eids if eid in pop_map]
        if not members:
            return 0.0
        return statistics.mean(fitness_score(e, world) for e in members)

    def size(self) -> int:
        return len(self.member_eids)


# ---------------------------------------------------------------------------
# KinSelectionConfig  —  parameters for Hamilton's rule
#
# Hamilton's Rule: altruism is favoured when r·B > C
#   r = genetic relatedness between actor and recipient
#   B = fitness benefit to recipient
#   C = fitness cost to actor
#
# Here, agreeableness proxies altruistic tendency.
# High-agreeableness entities pay a personal fitness cost (C) but
# confer a benefit (B) to group members scaled by relatedness (r).
# ---------------------------------------------------------------------------

@dataclass
class KinSelectionConfig:
    altruism_cost: float = 0.08      # C: personal fitness deduction per act
    altruism_benefit: float = 0.15   # B: fitness boost shared to group members
    altruism_threshold: float = 0.60 # agreeableness above which entity acts altruistically
    group_selection_weight: float = 0.30  # weight of group fitness in multilevel selection
                                          # 0.0 = pure individual; 1.0 = pure group


# ---------------------------------------------------------------------------
# SocialStructure  —  owns all groups, ancestry map, and kin-selection logic
# ---------------------------------------------------------------------------

@dataclass
class SocialStructure:
    groups: dict[int, KinGroup] = field(default_factory=dict)
    ancestry: Ancestry = field(default_factory=dict)
    _next_group_id: int = 0

    # ------------------------------------------------------------------
    # Build / update groups from population
    # ------------------------------------------------------------------

    def register_birth(self, entity: Entities) -> None:
        """Record ancestry when an entity is born."""
        if entity.parent_eids != (0, 0):
            self.ancestry[entity.eid] = entity.parent_eids

    def rebuild_groups(
        self,
        population: list[Entities],
        max_group_size: int = 15,
    ) -> None:
        """
        Cluster entities into kin groups using a greedy relatedness pass.

        Algorithm:
        1. Sort entities by EID (birth order proxy for family proximity).
        2. Greedily assign each entity to the group where its mean relatedness
           to existing members is highest, subject to max_group_size.
        3. Start a new group when no existing group is compatible.

        This approximates how bands form in hunter-gatherer societies:
        families cluster first, then families merge into bands (Bowles 2006).
        """
        self.groups.clear()
        pop_sorted = sorted(population, key=lambda e: e.eid)
        eid_to_group: dict[int, int] = {}

        for entity in pop_sorted:
            best_gid: int | None = None
            best_r: float = -1.0

            for gid, group in self.groups.items():
                if group.size() >= max_group_size:
                    continue
                r = statistics.mean(
                    relatedness(entity.eid, m, self.ancestry)
                    for m in group.member_eids
                ) if group.member_eids else 0.0
                if r > best_r:
                    best_r, best_gid = r, gid

            if best_gid is None or best_r < 0.05:
                # start a new group
                best_gid = self._next_group_id
                self._next_group_id += 1
                self.groups[best_gid] = KinGroup(group_id=best_gid)

            self.groups[best_gid].member_eids.append(entity.eid)
            eid_to_group[entity.eid] = best_gid
            entity.group_id = best_gid

    # ------------------------------------------------------------------
    # Kin selection  (Hamilton's rule applied per group)
    # ------------------------------------------------------------------

    def apply_kin_selection(
        self,
        population: list[Entities],
        world: WorldRules,
        config: KinSelectionConfig,
    ) -> dict[int, float]:
        """
        Apply Hamilton's rule within each group.

        Returns a fitness_delta dict {eid: delta} to be used as additive
        modifiers on top of raw fitness during reproduction weighting.

        Mechanism:
        - Altruists (agreeableness > threshold) pay cost C and distribute
          benefit B to each group member, weighted by r (relatedness).
        - Defectors (low agreeableness) receive shared benefits but pay no cost.
        - This creates the classic within-group / between-group tension:
            · Within group: defectors have higher individual delta (no cost).
            · Between groups: groups with more altruists have higher collective delta.
        """
        pop_map = {e.eid: e for e in population}
        delta: dict[int, float] = {e.eid: 0.0 for e in population}

        for group in self.groups.values():
            members = [pop_map[eid] for eid in group.member_eids if eid in pop_map]
            if len(members) < 2:
                continue

            for actor in members:
                agreeableness = next(
                    (a.strength for a in actor.attrs if a.name == "agreeableness"), 0.0
                )
                if agreeableness <= config.altruism_threshold:
                    continue

                # Actor pays cost
                delta[actor.eid] -= config.altruism_cost

                # Distribute benefit to recipients weighted by relatedness
                for recipient in members:
                    if recipient.eid == actor.eid:
                        continue
                    r = relatedness(actor.eid, recipient.eid, self.ancestry)
                    # Hamilton's rule: altruism is delivered only if r·B > C
                    if r * config.altruism_benefit > config.altruism_cost:
                        delta[recipient.eid] += r * config.altruism_benefit

        return delta

    # ------------------------------------------------------------------
    # Multilevel selection  (Price equation, 1970)
    #
    # Total change in trait = within-group selection + between-group selection
    #
    # We implement this by blending individual fitness with group fitness:
    #   effective_fitness = (1 - w) × individual_fitness + w × group_fitness
    # where w = group_selection_weight.
    #
    # Low w → defectors win (individual selection dominates).
    # High w → altruistic groups win (group selection dominates).
    # ------------------------------------------------------------------

    def multilevel_fitness(
        self,
        entity: Entities,
        individual_fitness: float,
        world: WorldRules,
        pop_map: dict[int, Entities],
        config: KinSelectionConfig,
    ) -> float:
        group = self.groups.get(entity.group_id)
        if group is None or group.size() < 2:
            return individual_fitness

        gf = group.group_fitness(pop_map, world)
        w = config.group_selection_weight
        return (1.0 - w) * individual_fitness + w * gf

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self, population: list[Entities], world: WorldRules) -> dict:
        pop_map = {e.eid: e for e in population}
        group_sizes = [g.size() for g in self.groups.values()]
        group_fitnesses = [g.group_fitness(pop_map, world) for g in self.groups.values()]
        return {
            "num_groups": len(self.groups),
            "mean_group_size": statistics.mean(group_sizes) if group_sizes else 0,
            "max_group_size": max(group_sizes) if group_sizes else 0,
            "mean_group_fitness": statistics.mean(group_fitnesses) if group_fitnesses else 0,
            "stdev_group_fitness": statistics.stdev(group_fitnesses) if len(group_fitnesses) > 1 else 0,
        }


# ---------------------------------------------------------------------------
# Default human social config
# ---------------------------------------------------------------------------

HUMAN_SOCIAL = KinSelectionConfig(
    altruism_cost=0.08,
    altruism_benefit=0.16,
    altruism_threshold=0.60,
    group_selection_weight=0.30,   # moderate group selection — matches empirical data
)                                  # (Bowles 2006: intergroup conflict drove altruism)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from core.generate import generate_humans
    from core.rules import HUMAN_WORLD

    pop = generate_humans(100, seed=7)
    social = SocialStructure()

    for e in pop:
        social.register_birth(e)

    social.rebuild_groups(pop, max_group_size=15)
    ss = social.stats(pop, HUMAN_WORLD)

    print(f"Population  : {len(pop)}")
    print(f"Groups      : {ss['num_groups']}")
    print(f"Mean size   : {ss['mean_group_size']:.1f}")
    print(f"Max size    : {ss['max_group_size']}")
    print(f"Mean grp fit: {ss['mean_group_fitness']:.4f}")

    delta = social.apply_kin_selection(pop, HUMAN_WORLD, HUMAN_SOCIAL)
    helpers = sum(1 for v in delta.values() if v < 0)
    receivers = sum(1 for v in delta.values() if v > 0)
    print(f"\nKin selection — altruists: {helpers}  beneficiaries: {receivers}")
    print(f"Mean delta  : {statistics.mean(delta.values()):.4f}")
    print(f"Max benefit : {max(delta.values()):.4f}  Max cost: {min(delta.values()):.4f}")
