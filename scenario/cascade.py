"""
cascade.py  —  cause-effect waterfall engine.

Given a root trigger event, this engine iteratively asks affected actors
what they do, collects their responses as new CausalEvents, and repeats
until no new affected actors remain or max_depth is reached.

The result is a list of CausalEvents forming a directed acyclic graph
(each event has a cause_id pointing to its parent).

Example cascade tree:
  [ROOT] Discovery of fertile valley
    → [L1] Iron Kingdom mobilises army     (affects: Republic, Nomads)
      → [L2] Republic imposes trade embargo (affects: Iron Kingdom)
        → [L3] Iron Kingdom sieges border fort
      → [L2] Nomads raid Iron Kingdom supply lines (affects: Iron Kingdom)
    → [L1] Nomads claim eastern sector      (affects: Republic, Iron Kingdom)
"""
from __future__ import annotations
import uuid
from collections import deque

from scenario.models import CausalEvent, WorldSnapshot, TriggerEvent
from scenario.observer import NullObserver, SimulationObserver
from scenario.actor_agent import ActorAgent


def _make_root(trigger: TriggerEvent, generation: int) -> CausalEvent:
    return CausalEvent(
        id=str(uuid.uuid4())[:8],
        generation=generation,
        cause_id=None,
        actors=[],
        action=trigger.description,
        reasoning="Scenario trigger event.",
        immediate_effects=[],
        affected_actors=trigger.affected_actors,
        cascade_depth=0,
    )


def run_cascade(
    trigger: TriggerEvent,
    snapshot: WorldSnapshot,
    agent: ActorAgent,
    max_depth: int,
    generation_unit: str = "generation",
    observer: SimulationObserver | None = None,
) -> list[CausalEvent]:
    """
    Run a full cause-effect cascade starting from one trigger event.
    Returns all events breadth-first (root + all responses).
    """
    _obs = observer or NullObserver()

    root = _make_root(trigger, snapshot.generation)
    all_events: list[CausalEvent] = [root]
    queue: deque[CausalEvent] = deque([root])
    seen: set[tuple[str, str]] = set()

    while queue:
        event = queue.popleft()

        if event.cascade_depth >= max_depth:
            continue

        for actor_id in event.affected_actors:
            key = (event.id, actor_id)
            if key in seen:
                continue
            seen.add(key)

            actor = snapshot.actors.get(actor_id)
            if actor is None:
                continue

            try:
                response = agent.decide(actor, event, snapshot, generation_unit)
            except Exception as exc:
                _obs.on_event(
                    CausalEvent(
                        id="err", generation=snapshot.generation,
                        cause_id=event.id, actors=[actor_id],
                        action=f"[error: {exc}]", reasoning="",
                        immediate_effects=[], affected_actors=[],
                        cascade_depth=event.cascade_depth + 1,
                    ),
                    actor,
                )
                continue

            _obs.on_event(response, actor)
            all_events.append(response)
            queue.append(response)

    return all_events
