from __future__ import annotations
import math
import random
import statistics
from dataclasses import dataclass, field
from core.models import Entities
from core.rules import WorldRules
from core.reproduction import fitness_score
from core.social import SocialStructure
from core.events import (
    EventType, EventOutcome, resolve_with_branches,
    _resolve_branch_event,
)


# ---------------------------------------------------------------------------
# Resource pool  (per entity)
#
# Science:
#   food      → metabolic sustenance; Lotka-Volterra predator-prey logic
#   territory → spatial resource access; contest competition (Parker 1974)
#   status    → social rank; affects mate-choice (Trivers 1972 sexual selection)
# ---------------------------------------------------------------------------

@dataclass
class ResourcePool:
    food: float = 1.0
    territory: float = 0.5
    status: float = 0.5

    def clamp(self) -> None:
        self.food      = max(0.0, min(2.0, self.food))
        self.territory = max(0.0, min(1.0, self.territory))
        self.status    = max(0.0, min(1.0, self.status))

    def fitness_modifier(self) -> float:
        """Resources translate to a fitness bonus/penalty in [-0.3, +0.3]."""
        food_effect      = 0.15 * (self.food - 1.0)        # baseline food = 1.0
        territory_effect = 0.10 * (self.territory - 0.5)
        status_effect    = 0.05 * (self.status - 0.5)
        return food_effect + territory_effect + status_effect


# ---------------------------------------------------------------------------
# Dominance hierarchy
#
# Science: Sapolsky (2005) — dominance rank is a composite of physical
# strength, coalition support (charisma), and track record (won conflicts).
# High-rank entities get priority resource access and reproductive preference.
# ---------------------------------------------------------------------------

@dataclass
class DominanceHierarchy:
    # {group_id -> [(eid, score), ...]} sorted high-to-low
    ranks: dict[int, list[tuple[int, float]]] = field(default_factory=dict)

    def update(
        self,
        social: SocialStructure,
        population: list[Entities],
        conflict_record: dict[int, int],  # eid -> net wins
    ) -> None:
        pop_map = {e.eid: e for e in population}
        self.ranks.clear()
        for gid, group in social.groups.items():
            scored: list[tuple[int, float]] = []
            for eid in group.member_eids:
                e = pop_map.get(eid)
                if e is None:
                    continue
                strength  = next((a.strength for a in e.attrs if a.name == "strength"), 0.5)
                charisma  = next((a.strength for a in e.attrs if a.name == "charisma"), 0.5)
                wins      = conflict_record.get(eid, 0)
                score     = 0.4 * strength + 0.35 * charisma + 0.25 * math.tanh(wins / 5)
                scored.append((eid, score))
            self.ranks[gid] = sorted(scored, key=lambda x: x[1], reverse=True)

    def rank_of(self, eid: int, group_id: int) -> int:
        """0 = dominant (alpha). -1 = not found."""
        for i, (e, _) in enumerate(self.ranks.get(group_id, [])):
            if e == eid:
                return i
        return -1

    def dominant(self, group_id: int) -> int | None:
        ranks = self.ranks.get(group_id, [])
        return ranks[0][0] if ranks else None


# ---------------------------------------------------------------------------
# Trait helpers
# ---------------------------------------------------------------------------

def _trait(entity: Entities, name: str, default: float = 0.5) -> float:
    return next((a.strength for a in entity.attrs if a.name == name), default)


def _nudge_trait(entity: Entities, name: str, delta: float) -> None:
    for a in entity.attrs:
        if a.name == name:
            a.strength = max(0.0, min(1.0, a.strength + delta))
            return


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# Event resolution functions
# ---------------------------------------------------------------------------

def _combat_power(e: Entities) -> float:
    return (
        0.45 * _trait(e, "strength") +
        0.30 * _trait(e, "aggression") +
        0.25 * _trait(e, "speed")
    )


def _resolve_conflict(
    actor: Entities,
    target: Entities,
    resources: dict[int, ResourcePool],
    conflict_record: dict[int, int],
) -> EventOutcome:
    """
    Fight for territory/status.
    Winner determined by combat power + noise (Elo-style).
    Loser loses territory; winner gains. Both lose some food (energy cost).
    Trauma nudges: loser's aggression up slightly (learned threat response).
    """
    pa = _combat_power(actor) + random.gauss(0, 0.08)
    pt = _combat_power(target) + random.gauss(0, 0.08)
    winner, loser = (actor, target) if pa >= pt else (target, actor)

    stake = random.uniform(0.05, 0.20)   # territory at stake
    food_cost = random.uniform(0.10, 0.20)

    r_deltas = {
        winner.eid: {"territory": +stake, "status": +0.05, "food": -food_cost},
        loser.eid:  {"territory": -stake, "status": -0.05, "food": -food_cost},
    }
    # Trauma / learning: loser becomes slightly more aggressive; winner slightly less
    t_nudges = {
        loser.eid:  {"aggression": +0.02, "neuroticism": +0.01},
        winner.eid: {"aggression": -0.01},
    }
    conflict_record[winner.eid] = conflict_record.get(winner.eid, 0) + 1
    conflict_record[loser.eid]  = conflict_record.get(loser.eid,  0) - 1

    return EventOutcome(
        EventType.CONFLICT, actor.eid, target.eid,
        "actor_wins" if winner.eid == actor.eid else "target_wins",
        0, r_deltas, t_nudges,
    )


def _resolve_competition(
    actor: Entities,
    target: Entities,
    resources: dict[int, ResourcePool],
) -> EventOutcome:
    """
    Non-violent resource contest (scramble competition).
    Winner = higher conscientiousness + speed. No physical cost; just food.
    Science: Parker (1974) — animals often resolve contests by assessment
    (display of strength) rather than direct combat to avoid injury cost.
    """
    pa = 0.6 * _trait(actor, "conscientiousness") + 0.4 * _trait(actor, "speed") + random.gauss(0, 0.06)
    pt = 0.6 * _trait(target, "conscientiousness") + 0.4 * _trait(target, "speed") + random.gauss(0, 0.06)
    winner, loser = (actor, target) if pa >= pt else (target, actor)
    stake = random.uniform(0.04, 0.12)

    return EventOutcome(
        EventType.COMPETITION, actor.eid, target.eid,
        "actor_wins" if winner.eid == actor.eid else "target_wins",
        0, {winner.eid: {"food": +stake}, loser.eid: {"food": -stake * 0.5}},
        {},
    )


def _resolve_cooperation(
    actor: Entities,
    target: Entities,
) -> EventOutcome:
    """
    Mutual aid / public goods game (Axelrod 1984).
    Both gain food proportional to mean agreeableness.
    Small agreeableness reinforcement — cooperation is a learned strategy.
    """
    mean_agree = (_trait(actor, "agreeableness") + _trait(target, "agreeableness")) / 2
    gain = mean_agree * random.uniform(0.08, 0.18)

    return EventOutcome(
        EventType.COOPERATION, actor.eid, target.eid, "mutual",
        0, {actor.eid: {"food": +gain}, target.eid: {"food": +gain}},
        {actor.eid: {"agreeableness": +0.005}, target.eid: {"agreeableness": +0.005}},
    )


def _resolve_persuasion(
    actor: Entities,
    target: Entities,
    resources: dict[int, ResourcePool],
) -> EventOutcome:
    """
    Charisma-driven social influence (Cialdini 1984).
    Success prob = sigmoid(actor_charisma - target_openness_resistance).
    If successful: actor gains status; target's trait subtly shifts toward actor's
    (social contagion — Christakis & Fowler 2007).
    """
    actor_charisma = _trait(actor, "charisma")
    # resistance = high openness (independent thinkers) + high conscientiousness (stubborn)
    resistance = 0.6 * _trait(target, "openness") + 0.4 * _trait(target, "conscientiousness")
    p_success = _sigmoid(5.0 * (actor_charisma - resistance))

    if random.random() < p_success:
        status_gain = actor_charisma * 0.06
        # target's agreeableness nudges toward actor's (social mirroring)
        agree_delta = 0.01 * (_trait(actor, "agreeableness") - _trait(target, "agreeableness"))
        return EventOutcome(
            EventType.PERSUASION, actor.eid, target.eid, "actor_wins",
            0, {actor.eid: {"status": +status_gain}},
            {target.eid: {"agreeableness": agree_delta, "extraversion": +0.003}},
        )
    return EventOutcome(
        EventType.PERSUASION, actor.eid, target.eid, "neutral", 0, {}, {},
    )


def _resolve_submission(
    actor: Entities,
    target: Entities,
    hierarchy: DominanceHierarchy,
) -> EventOutcome:
    """
    Low-rank entity defers to high-rank without contest.
    Actor transfers small status; target's dominance reinforced.
    Science: Sapolsky — subordinates show stress physiology (high cortisol)
    → modelled as slight neuroticism increase.
    """
    return EventOutcome(
        EventType.SUBMISSION, actor.eid, target.eid, "target_wins",
        0, {actor.eid: {"status": -0.03}, target.eid: {"status": +0.02}},
        {actor.eid: {"neuroticism": +0.008}},
    )


# ---------------------------------------------------------------------------
# Event type selector  —  trait profile → event type
# ---------------------------------------------------------------------------

def _select_event_type(
    actor: Entities,
    target: Entities,
    hierarchy: DominanceHierarchy,
) -> EventType:
    """
    Determines what kind of interaction fires based on actor/target trait profiles.

    Priority order (highest first):
      1. Submission  — if actor is clearly lower rank and target is dominant
      2. Conflict    — high aggression + low agreeableness
      3. Persuasion  — high charisma + high extraversion
      4. Cooperation — both high agreeableness
      5. Competition — default resource contest
    """
    actor_rank  = hierarchy.rank_of(actor.eid, actor.group_id)
    target_rank = hierarchy.rank_of(target.eid, target.group_id)

    # Submission: actor is subordinate and target is 2+ ranks higher
    if actor_rank >= 0 and target_rank >= 0 and (actor_rank - target_rank) >= 2:
        if _trait(actor, "aggression") < 0.45:
            return EventType.SUBMISSION

    # Conflict: aggressive and disagreeable
    if _trait(actor, "aggression") > 0.65 and _trait(actor, "agreeableness") < 0.40:
        return EventType.CONFLICT

    # Persuasion: charismatic extravert
    if _trait(actor, "charisma") > 0.65 and _trait(actor, "extraversion") > 0.55:
        return EventType.PERSUASION

    # Cooperation: both agreeable
    if _trait(actor, "agreeableness") > 0.55 and _trait(target, "agreeableness") > 0.50:
        return EventType.COOPERATION

    return EventType.COMPETITION


# ---------------------------------------------------------------------------
# InteractionEngine  —  orchestrator
# ---------------------------------------------------------------------------

@dataclass
class InteractionEngine:
    resources: dict[int, ResourcePool] = field(default_factory=dict)
    hierarchy: DominanceHierarchy = field(default_factory=DominanceHierarchy)
    conflict_record: dict[int, int] = field(default_factory=dict)  # eid -> net wins
    event_log: list[EventOutcome] = field(default_factory=list)

    METABOLISM_RATE: float = 0.08   # food consumed per tick per entity

    def register(self, entity: Entities) -> None:
        if entity.eid not in self.resources:
            self.resources[entity.eid] = ResourcePool()

    def deregister(self, eid: int) -> None:
        self.resources.pop(eid, None)
        self.conflict_record.pop(eid, None)

    def metabolise(self, population: list[Entities]) -> None:
        """Deplete food each tick (baseline metabolic cost)."""
        for e in population:
            pool = self.resources.get(e.eid)
            if pool:
                pool.food -= self.METABOLISM_RATE
                pool.clamp()

    def run_group_interactions(
        self,
        population: list[Entities],
        social: SocialStructure,
    ) -> list[EventOutcome]:
        """
        For each group, randomly pair members and resolve one interaction per pair.
        Returns all events fired this tick.
        """
        pop_map = {e.eid: e for e in population}
        tick_events: list[EventOutcome] = []

        for group in social.groups.values():
            members = [pop_map[eid] for eid in group.member_eids if eid in pop_map]
            if len(members) < 2:
                continue

            random.shuffle(members)
            for i in range(0, len(members) - 1, 2):
                actor, target = members[i], members[i + 1]
                event = self._resolve(actor, target, pop_map, members)
                self._apply(event)
                tick_events.append(event)

        # Inter-group encounters (raids, trade)
        group_list = list(social.groups.values())
        for _ in range(max(1, len(group_list) // 5)):
            if len(group_list) < 2:
                break
            g1, g2 = random.sample(group_list, 2)
            a_eid = random.choice(g1.member_eids) if g1.member_eids else None
            t_eid = random.choice(g2.member_eids) if g2.member_eids else None
            if a_eid and t_eid and a_eid in pop_map and t_eid in pop_map:
                bystanders = [pop_map[e] for e in g1.member_eids + g2.member_eids if e in pop_map]
                event = self._resolve(pop_map[a_eid], pop_map[t_eid], pop_map, bystanders)
                self._apply(event)
                tick_events.append(event)

        self.event_log.extend(tick_events)
        return tick_events

    def update_hierarchy(self, social: SocialStructure, population: list[Entities]) -> None:
        self.hierarchy.update(social, population, self.conflict_record)

    def resource_fitness_modifier(self, eid: int) -> float:
        pool = self.resources.get(eid)
        return pool.fitness_modifier() if pool else 0.0

    def event_summary(self, events: list[EventOutcome]) -> dict[str, int]:
        """Count every node in every event tree (root + all branches)."""
        counts: dict[str, int] = {}
        for root in events:
            for node in root.flatten():
                key = node.event_type.name
                counts[key] = counts.get(key, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve(
        self,
        actor: Entities,
        target: Entities,
        pop_map: dict[int, Entities],
        group_members: list[Entities],
    ) -> EventOutcome:
        etype = _select_event_type(actor, target, self.hierarchy)

        # Resolve the primary event
        if etype == EventType.CONFLICT:
            root = _resolve_conflict(actor, target, self.resources, self.conflict_record)
        elif etype == EventType.COMPETITION:
            root = _resolve_competition(actor, target, self.resources)
        elif etype == EventType.COOPERATION:
            root = _resolve_cooperation(actor, target)
        elif etype == EventType.PERSUASION:
            root = _resolve_persuasion(actor, target, self.resources)
        elif etype == EventType.SUBMISSION:
            root = _resolve_submission(actor, target, self.hierarchy)
        else:
            root = _resolve_competition(actor, target, self.resources)

        # Sprout branches recursively
        return resolve_with_branches(root, actor, target, pop_map, group_members)

    def _apply(self, root: EventOutcome) -> None:
        """Apply resource deltas for every node in the event tree."""
        for event in root.flatten():
            for eid, deltas in event.resource_deltas.items():
                pool = self.resources.get(eid)
                if pool is None:
                    continue
                for resource, delta in deltas.items():
                    setattr(pool, resource, getattr(pool, resource) + delta)
                pool.clamp()

        # Apply trait nudges (small environmental trait shifts, not genetic)
        # These are stored in a separate nudge accumulator and applied externally
        # by World so they don't interfere with the genetic trait system.


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from collections import Counter
    from core.generate import generate_humans
    from core.rules import HUMAN_WORLD
    from core.social import SocialStructure, HUMAN_SOCIAL

    pop = generate_humans(80, seed=99)
    social = SocialStructure()
    for e in pop:
        social.register_birth(e)
    social.rebuild_groups(pop, max_group_size=15)

    engine = InteractionEngine()
    for e in pop:
        engine.register(e)

    engine.update_hierarchy(social, pop)

    print(f"Population: {len(pop)}  Groups: {len(social.groups)}")
    print()

    for tick in range(5):
        engine.metabolise(pop)
        events = engine.run_group_interactions(pop, social)
        engine.update_hierarchy(social, pop)
        summary = engine.event_summary(events)
        mean_food = statistics.mean(
            engine.resources[e.eid].food for e in pop if e.eid in engine.resources
        )
        print(
            f"Tick {tick+1}  events={len(events):>3}  "
            + "  ".join(f"{k}={v}" for k, v in sorted(summary.items()))
            + f"  mean_food={mean_food:.3f}"
        )
