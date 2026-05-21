from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable
from core.models import Entities


# ---------------------------------------------------------------------------
# Event taxonomy
# Primary events fire from direct encounters.
# Branch events cascade from outcomes — each carries a depth counter
# so the tree can't recurse past MAX_DEPTH.
# ---------------------------------------------------------------------------

class EventType(Enum):
    # ── Primary ──────────────────────────────────────────────────────────
    CONFLICT      = auto()   # fight over resources / status
    COMPETITION   = auto()   # non-violent resource contest
    COOPERATION   = auto()   # mutual aid
    PERSUASION    = auto()   # charisma-driven influence
    SUBMISSION    = auto()   # low-rank defers without contest

    # ── Branch: combat consequences ───────────────────────────────────────
    DOMINANCE_DISPLAY = auto()  # winner signals strength to whole group
    REVENGE_PLOT      = auto()  # loser marks aggressor; aggression ↑
    FLEE              = auto()  # loser leaves group; neuroticism ↑
    COALITION         = auto()  # loser rallies allies → group conflict

    # ── Branch: social consequences ───────────────────────────────────────
    BOND_FORMATION    = auto()  # deep mutual trust after cooperation
    RECRUIT           = auto()  # charismatic actor draws in third party
    CONVERT           = auto()  # persuasion cascades into belief shift
    ADAPT             = auto()  # competition loser reinforces weak trait

    # ── Branch: dominance cascade ─────────────────────────────────────────
    INTIMIDATE        = auto()  # display scares a bystander into submission
    ALLIANCE_OFFER    = auto()  # winner recruits ally preemptively


MAX_DEPTH = 3   # maximum branch depth; prevents infinite cascades


# ---------------------------------------------------------------------------
# Outcome record for one resolved event node
# ---------------------------------------------------------------------------

@dataclass
class EventOutcome:
    event_type: EventType
    actor_eid: int
    target_eid: int          # -1 = whole-group effect (no single target)
    outcome: str             # "actor_wins" | "target_wins" | "mutual" | "neutral"
    depth: int
    resource_deltas: dict[int, dict[str, float]] = field(default_factory=dict)
    trait_nudges:   dict[int, dict[str, float]]  = field(default_factory=dict)
    branches: list[EventOutcome] = field(default_factory=list)

    def flatten(self) -> list[EventOutcome]:
        """Depth-first list of all nodes in the tree."""
        nodes = [self]
        for b in self.branches:
            nodes.extend(b.flatten())
        return nodes

    def to_dict(self) -> dict:
        return {
            "type":    self.event_type.name,
            "actor":   self.actor_eid,
            "target":  self.target_eid,
            "outcome": self.outcome,
            "depth":   self.depth,
            "branches": [b.to_dict() for b in self.branches],
        }


# ---------------------------------------------------------------------------
# Branch rule
#
# Defines when and how a branch fires off a parent EventOutcome.
#
# trigger       — which parent outcomes can spawn this branch
# actor_role    — who becomes the new actor  ("winner"|"loser"|"actor"|"target")
# target_role   — who becomes the new target (same options + "random_group")
# trait_gate    — (role, trait_name, min_value): branch only fires if true
# prob_fn       — callable(new_actor, new_target) → float probability ∈ [0,1]
# spawn_type    — the EventType to resolve for the branch
# ---------------------------------------------------------------------------

@dataclass
class BranchRule:
    name: str
    trigger: str              # "actor_wins" | "target_wins" | "mutual" | "neutral" | "any"
    actor_role: str
    target_role: str
    spawn_type: EventType
    prob_fn: Callable[[Entities, Entities], float]
    trait_gate: tuple[str, str, float] | None = None   # (role, trait, min)


# ---------------------------------------------------------------------------
# Branch rule table  —  keyed by parent EventType
# ---------------------------------------------------------------------------

def _t(entity: Entities, name: str, default: float = 0.5) -> float:
    return next((a.strength for a in entity.attrs if a.name == name), default)


BRANCH_RULES: dict[EventType, list[BranchRule]] = {

    EventType.CONFLICT: [
        # Winner displays dominance to the group (status broadcast)
        BranchRule("winner_display",  "actor_wins", "winner", "target",
                   EventType.DOMINANCE_DISPLAY,
                   lambda a, t: _t(a, "charisma") * 0.75),

        # Winner offers alliance preemptively while strong
        BranchRule("winner_alliance", "actor_wins", "winner", "random_group",
                   EventType.ALLIANCE_OFFER,
                   lambda a, t: _t(a, "extraversion") * 0.45,
                   trait_gate=("winner", "charisma", 0.60)),

        # Loser plots revenge if aggressive
        BranchRule("loser_revenge",   "actor_wins", "loser", "winner",
                   EventType.REVENGE_PLOT,
                   lambda a, t: _t(a, "aggression") * 0.55,
                   trait_gate=("loser", "aggression", 0.55)),

        # Loser submits if highly agreeable
        BranchRule("loser_submit",    "actor_wins", "loser", "winner",
                   EventType.SUBMISSION,
                   lambda a, t: _t(a, "agreeableness") * 0.60,
                   trait_gate=("loser", "agreeableness", 0.60)),

        # Loser flees if neurotic
        BranchRule("loser_flee",      "actor_wins", "loser", "target",
                   EventType.FLEE,
                   lambda a, t: _t(a, "neuroticism") * 0.40,
                   trait_gate=("loser", "neuroticism", 0.60)),

        # Loser rallies allies if extravert
        BranchRule("loser_coalition", "actor_wins", "loser", "random_group",
                   EventType.COALITION,
                   lambda a, t: _t(a, "extraversion") * 0.35,
                   trait_gate=("loser", "extraversion", 0.55)),

        # Mirror rules for target_wins
        BranchRule("winner_display_t",  "target_wins", "winner", "actor",
                   EventType.DOMINANCE_DISPLAY,
                   lambda a, t: _t(a, "charisma") * 0.75),
        BranchRule("loser_revenge_t",   "target_wins", "loser", "winner",
                   EventType.REVENGE_PLOT,
                   lambda a, t: _t(a, "aggression") * 0.55,
                   trait_gate=("loser", "aggression", 0.55)),
        BranchRule("loser_flee_t",      "target_wins", "loser", "actor",
                   EventType.FLEE,
                   lambda a, t: _t(a, "neuroticism") * 0.40,
                   trait_gate=("loser", "neuroticism", 0.60)),
    ],

    EventType.COOPERATION: [
        # Deep bond if both highly agreeable
        BranchRule("bond",    "mutual", "actor", "target",
                   EventType.BOND_FORMATION,
                   lambda a, t: min(_t(a, "agreeableness"), _t(t, "agreeableness")) * 0.80,
                   trait_gate=("actor", "agreeableness", 0.65)),

        # Charismatic actor recruits a third party into the group
        BranchRule("recruit", "mutual", "actor", "random_group",
                   EventType.RECRUIT,
                   lambda a, t: _t(a, "charisma") * 0.40,
                   trait_gate=("actor", "charisma", 0.60)),
    ],

    EventType.PERSUASION: [
        # Successful persuasion cascades into a deeper belief conversion
        BranchRule("convert", "actor_wins", "actor", "target",
                   EventType.CONVERT,
                   lambda a, t: _t(t, "openness") * 0.55,
                   trait_gate=("target", "openness", 0.55)),

        # Persuader expands reputation in the group
        BranchRule("network", "actor_wins", "actor", "random_group",
                   EventType.RECRUIT,
                   lambda a, t: _t(a, "charisma") * 0.35,
                   trait_gate=("actor", "charisma", 0.65)),
    ],

    EventType.COMPETITION: [
        # Loser adapts — reinforces a weak trait (behavioral plasticity)
        BranchRule("adapt",    "any", "loser", "actor",
                   EventType.ADAPT,
                   lambda a, t: (1.0 - _t(a, "conscientiousness")) * 0.50),

        # Winner specialises — doubles down on dominant trait
        BranchRule("specialize","actor_wins", "winner", "actor",
                   EventType.ADAPT,
                   lambda a, t: _t(a, "conscientiousness") * 0.40,
                   trait_gate=("winner", "conscientiousness", 0.65)),
    ],

    EventType.DOMINANCE_DISPLAY: [
        # Bystanders may be intimidated into submission
        BranchRule("intimidate", "actor_wins", "actor", "random_group",
                   EventType.INTIMIDATE,
                   lambda a, t: _t(a, "strength") * 0.40,
                   trait_gate=("actor", "strength", 0.65)),
    ],
}


# ---------------------------------------------------------------------------
# Branch-event resolvers  —  lightweight outcome builders (no further branching
# is needed here; the recursive caller handles depth)
# ---------------------------------------------------------------------------

def _clamp(v: float) -> float:
    return max(0.0, min(1.0, v))


def _resolve_branch_event(
    etype: EventType,
    actor: Entities,
    target: Entities,
    depth: int,
) -> EventOutcome:
    """Resolve a branch-only event into an EventOutcome (no primary resolver needed)."""

    rd: dict[int, dict[str, float]] = {}
    tn: dict[int, dict[str, float]] = {}
    outcome = "actor_wins"

    if etype == EventType.DOMINANCE_DISPLAY:
        rd[actor.eid]  = {"status": +_t(actor, "strength") * 0.08}
        tn[target.eid] = {"neuroticism": +0.015}
        outcome = "actor_wins"

    elif etype == EventType.REVENGE_PLOT:
        tn[actor.eid] = {"aggression": +0.025, "neuroticism": +0.01}
        outcome = "neutral"

    elif etype == EventType.FLEE:
        tn[actor.eid] = {"neuroticism": +0.02, "agreeableness": -0.015}
        actor.group_id = -1   # ungrouped; SocialStructure will re-assign
        outcome = "neutral"

    elif etype == EventType.COALITION:
        tn[actor.eid]  = {"agreeableness": +0.01, "extraversion": +0.01}
        tn[target.eid] = {"agreeableness": +0.01}
        outcome = "mutual"

    elif etype == EventType.BOND_FORMATION:
        tn[actor.eid]  = {"agreeableness": +0.03, "neuroticism": -0.01}
        tn[target.eid] = {"agreeableness": +0.03, "neuroticism": -0.01}
        outcome = "mutual"

    elif etype == EventType.RECRUIT:
        tn[actor.eid]  = {"charisma": +0.01, "extraversion": +0.005}
        tn[target.eid] = {"agreeableness": +0.01}
        outcome = "mutual"

    elif etype == EventType.CONVERT:
        # target's agreeableness shifts toward actor's values
        delta = 0.02 * (_t(actor, "agreeableness") - _t(target, "agreeableness"))
        tn[target.eid] = {"agreeableness": delta, "openness": +0.01}
        rd[actor.eid]  = {"status": +0.04}
        outcome = "actor_wins"

    elif etype == EventType.ADAPT:
        # actor reinforces their lowest trait
        weakest = min(actor.attrs, key=lambda a: a.strength, default=None)
        if weakest:
            tn[actor.eid] = {weakest.name: +0.02}
        outcome = "neutral"

    elif etype == EventType.INTIMIDATE:
        tn[target.eid] = {"neuroticism": +0.02, "aggression": -0.01}
        rd[actor.eid]  = {"status": +0.02}
        outcome = "actor_wins"

    elif etype == EventType.ALLIANCE_OFFER:
        tn[actor.eid]  = {"charisma": +0.005}
        tn[target.eid] = {"agreeableness": +0.01}
        outcome = "mutual"

    elif etype == EventType.SUBMISSION:
        tn[actor.eid]  = {"neuroticism": +0.01}
        rd[actor.eid]  = {"status": -0.03}
        rd[target.eid] = {"status": +0.02}
        outcome = "target_wins"

    return EventOutcome(etype, actor.eid, target.eid, outcome, depth, rd, tn)


# ---------------------------------------------------------------------------
# Core resolver  —  resolves one event then recursively sprouts branches
# ---------------------------------------------------------------------------

def resolve_with_branches(
    root_outcome: EventOutcome,
    actor: Entities,
    target: Entities,
    pop_map: dict[int, Entities],
    group_members: list[Entities],
    depth: int = 0,
) -> EventOutcome:
    """
    Given an already-resolved primary EventOutcome, walk the BRANCH_RULES
    for that event type and recursively sprout child EventOutcomes.

    depth is the current recursion level; stops at MAX_DEPTH.
    """
    if depth >= MAX_DEPTH:
        return root_outcome

    rules = BRANCH_RULES.get(root_outcome.event_type, [])
    winner = actor if root_outcome.outcome == "actor_wins" else target
    loser  = target if root_outcome.outcome == "actor_wins" else actor

    role_map: dict[str, Entities] = {
        "actor": actor, "target": target,
        "winner": winner, "loser": loser,
    }

    for rule in rules:
        # Trigger check
        if rule.trigger != "any" and rule.trigger != root_outcome.outcome:
            continue

        # Resolve roles
        new_actor = role_map.get(rule.actor_role)
        if new_actor is None:
            continue

        # Trait gate
        if rule.trait_gate:
            gate_role, trait_name, min_val = rule.trait_gate
            gate_ent = role_map.get(gate_role)
            if gate_ent is None or _t(gate_ent, trait_name) < min_val:
                continue

        # New target
        if rule.target_role == "random_group":
            candidates = [e for e in group_members if e.eid != new_actor.eid]
            new_target = random.choice(candidates) if candidates else target
        else:
            new_target = role_map.get(rule.target_role, target)

        if new_target is None or new_target.eid == new_actor.eid:
            continue

        # Probability gate
        p = rule.prob_fn(new_actor, new_target)
        if random.random() > p:
            continue

        # Resolve the branch event
        branch_outcome = _resolve_branch_event(rule.spawn_type, new_actor, new_target, depth + 1)

        # Recurse
        branch_outcome = resolve_with_branches(
            branch_outcome, new_actor, new_target, pop_map, group_members, depth + 1
        )
        root_outcome.branches.append(branch_outcome)

    return root_outcome
