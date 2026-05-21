"""
observer.py  —  SimulationObserver protocol and built-in implementations.

The observer decouples simulation progress events from output rendering.
Any consumer (terminal, TUI, web socket) implements the same protocol.

ConsoleObserver  — prints to stdout (replaces the old _print pattern)
NullObserver     — discards all events (tests, suppressed output)
"""
from __future__ import annotations
import textwrap
from typing import Protocol, runtime_checkable

from scenario.models import Actor, CausalEvent, Scenario, TriggerEvent, WorldSnapshot

_SEP  = "─" * 70
_DSEP = "═" * 70


@runtime_checkable
class SimulationObserver(Protocol):
    def on_scenario_start(self, scenario: Scenario, n_gens: int) -> None: ...
    def on_generation_start(self, gen: int, unit: str, triggers: list[TriggerEvent]) -> None: ...
    def on_event(self, event: CausalEvent, actor: Actor | None) -> None: ...
    def on_generation_complete(self, snapshot: WorldSnapshot) -> None: ...
    def on_summary(self, gen: int, narrative: str) -> None: ...
    def on_final_summary(self, text: str) -> None: ...
    def on_stop(self, reason: str) -> None: ...


class NullObserver:
    """Discards all events. Use in tests or when output must be suppressed."""
    def on_scenario_start(self, *_: object) -> None: pass
    def on_generation_start(self, *_: object) -> None: pass
    def on_event(self, *_: object) -> None: pass
    def on_generation_complete(self, *_: object) -> None: pass
    def on_summary(self, *_: object) -> None: pass
    def on_final_summary(self, *_: object) -> None: pass
    def on_stop(self, *_: object) -> None: pass


class ConsoleObserver:
    """
    Prints simulation progress to stdout.

    Replaces the _print = print if verbose else lambda *_: None pattern
    that was scattered across runner.py and cascade.py.

    verbose=True  — full output including per-event actor responses
    verbose=False — silent (use NullObserver instead for clarity, but
                    False is kept for backwards-compat callers)
    """

    def __init__(self, verbose: bool = True) -> None:
        self._p = print if verbose else lambda *_: None
        self._verbose = verbose

    def on_scenario_start(self, scenario: Scenario, n_gens: int) -> None:
        self._p(f"\n{_DSEP}")
        self._p(f"  SCENARIO: {scenario.name}")
        self._p(f"  {scenario.description}")
        self._p(f"  {n_gens} generation(s) × {scenario.max_cascade_depth} cascade depth")
        self._p(f"  personality mode: {scenario.personality_mode.value}")
        self._p(f"{_DSEP}\n")

    def on_generation_start(
        self, gen: int, unit: str, triggers: list[TriggerEvent]
    ) -> None:
        self._p(_SEP)
        self._p(f"  GENERATION {gen}  ({unit} {gen})")
        self._p(_SEP)
        for t in triggers:
            short = textwrap.shorten(t.description, width=80, placeholder="…")
            self._p(f"\n  TRIGGER: {short}")

    def on_event(self, event: CausalEvent, actor: Actor | None) -> None:
        if not self._verbose or actor is None:
            return
        indent = "  " * (event.cascade_depth + 1)
        short = textwrap.shorten(event.action, width=60, placeholder="…")
        self._p(f"{indent}→ [{actor.name}] {short}")

    def on_generation_complete(self, snapshot: WorldSnapshot) -> None:
        pass  # narrative printed by on_summary

    def on_summary(self, gen: int, narrative: str) -> None:
        self._p(f"\n{narrative}\n")

    def on_final_summary(self, text: str) -> None:
        self._p(text)

    def on_stop(self, reason: str) -> None:
        self._p(f"\n  {reason}")
