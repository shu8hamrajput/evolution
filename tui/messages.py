"""
tui/messages.py  —  Typed Textual messages posted from the simulation worker thread.

The simulation runs in a background thread (@work). These Message subclasses
are the only way for the thread to communicate with the UI thread safely.
"""
from __future__ import annotations
from textual.message import Message
from scenario.models import Actor, CausalEvent, TriggerEvent, WorldSnapshot


class ScenarioStarted(Message):
    def __init__(self, name: str, n_gens: int, unit: str) -> None:
        super().__init__()
        self.name   = name
        self.n_gens = n_gens
        self.unit   = unit


class GenerationStarted(Message):
    def __init__(self, gen: int, unit: str, triggers: list[TriggerEvent]) -> None:
        super().__init__()
        self.gen      = gen
        self.unit     = unit
        self.triggers = triggers


class EventGenerated(Message):
    def __init__(self, event: CausalEvent, actor: Actor | None) -> None:
        super().__init__()
        self.event = event
        self.actor = actor


class GenerationComplete(Message):
    def __init__(self, snapshot: WorldSnapshot) -> None:
        super().__init__()
        self.snapshot = snapshot


class SummaryReady(Message):
    def __init__(self, gen: int, narrative: str) -> None:
        super().__init__()
        self.gen       = gen
        self.narrative = narrative


class SimulationFinished(Message):
    def __init__(self, snapshots: list[WorldSnapshot]) -> None:
        super().__init__()
        self.snapshots = snapshots


class InterventionRequested(Message):
    """
    Posted when the simulation pauses for user input.
    The bridge blocks the simulation thread until resolved.
    """
    def __init__(self, snapshot: WorldSnapshot, bridge: "_InterventionBridge") -> None:
        super().__init__()
        self.snapshot = snapshot
        self.bridge   = bridge


class SimulationError(Message):
    def __init__(self, error: str) -> None:
        super().__init__()
        self.error = error


# ---------------------------------------------------------------------------
# Thread synchronisation bridge
# ---------------------------------------------------------------------------

import threading

class _InterventionBridge:
    """
    Blocks the simulation thread until the UI resolves the intervention.

    Simulation thread:  bridge.wait()          — blocks here
    UI thread:          bridge.resolve(...)    — unblocks the above
    """

    def __init__(self) -> None:
        self._event   = threading.Event()
        self.triggers: list[TriggerEvent] = []
        self.stopped  = False

    def resolve(self, triggers: list[TriggerEvent], stop: bool = False) -> None:
        self.triggers = triggers
        self.stopped  = stop
        self._event.set()

    def wait(self) -> None:
        self._event.wait()
