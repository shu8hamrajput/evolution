"""
tui/observer.py  —  SimulationObserver that posts Textual messages from
                    the background worker thread to the UI thread.

TuiObserver also supplies an InterveneFn that blocks the worker thread
via a threading.Event until the user resolves the InterventionScreen modal.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

import anthropic

from scenario.models import Actor, CausalEvent, InterveneFn, Scenario, StopSimulation, TriggerEvent, WorldSnapshot
from scenario.observer import SimulationObserver
from scenario.intervene import _fetch_suggestions
from tui.messages import (
    EventGenerated, GenerationComplete, GenerationStarted,
    InterventionRequested, ScenarioStarted, SimulationError,
    SimulationFinished, SummaryReady, _InterventionBridge,
)

if TYPE_CHECKING:
    from tui.app import SimulationApp


class TuiObserver:
    """
    Implements SimulationObserver for the Textual TUI.

    All methods are called from the background worker thread, so they use
    app.call_from_thread() to safely post messages to the UI event loop.
    """

    def __init__(self, app: SimulationApp) -> None:
        self._app = app

    def _post(self, message: object) -> None:
        self._app.call_from_thread(self._app.post_message, message)

    # -- SimulationObserver --------------------------------------------------

    def on_scenario_start(self, scenario: Scenario, n_gens: int) -> None:
        self._post(ScenarioStarted(scenario.name, n_gens, scenario.generation_unit))

    def on_generation_start(
        self, gen: int, unit: str, triggers: list[TriggerEvent]
    ) -> None:
        self._post(GenerationStarted(gen, unit, triggers))

    def on_event(self, event: CausalEvent, actor: Actor | None) -> None:
        self._post(EventGenerated(event, actor))

    def on_generation_complete(self, snapshot: WorldSnapshot) -> None:
        self._post(GenerationComplete(snapshot))

    def on_summary(self, gen: int, narrative: str) -> None:
        self._post(SummaryReady(gen, narrative))

    def on_final_summary(self, text: str) -> None:
        self._post(SimulationFinished([]))  # snapshots delivered via GenerationComplete

    def on_stop(self, reason: str) -> None:
        pass  # UI handles this via StopSimulation exception path

    # -- Intervention --------------------------------------------------------

    def make_intervene_fn(
        self,
        client: anthropic.Anthropic,
        generation_unit: str,
    ) -> InterveneFn:
        """
        Returns an InterveneFn that:
        1. Fetches LLM suggestions (in the worker thread — OK, it's background)
        2. Posts InterventionRequested with a bridge to the UI thread
        3. Blocks on the bridge until the user resolves it
        4. Returns the chosen triggers (or raises StopSimulation)
        """

        def _intervene(snapshot: WorldSnapshot) -> list[TriggerEvent]:
            suggestions: list[dict] = []
            try:
                suggestions = _fetch_suggestions(snapshot, generation_unit, client)
            except Exception:
                pass  # intervention still works — suggestions just won't show

            bridge = _InterventionBridge()
            self._post(InterventionRequested(snapshot, bridge))
            bridge.wait()

            if bridge.stopped:
                raise StopSimulation
            return bridge.triggers

        return _intervene
