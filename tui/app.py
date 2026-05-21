"""
tui/app.py  —  Root Textual application.

Entry point: run_tui.py
  python run_tui.py                         # opens scenario picker
  python run_tui.py scenarios/sandbox.json  # jumps straight to simulation
"""
from __future__ import annotations

from textual.app import App, ComposeResult
from textual.widgets import Header, Footer

from scenario.models import Scenario


class SimulationApp(App):
    """Root application. Manages the screen stack."""

    TITLE = "EVOLUTION"
    CSS = """
    Screen { background: $background; }

    .actor-tab {
        display: inline;
        padding: 0 2;
        background: $panel;
        margin-right: 1;
        color: $text-muted;
    }
    .actor-tab.selected {
        background: $accent;
        color: $text;
    }
    """

    def __init__(
        self,
        scenario: Scenario | None = None,
        intervene: bool = False,
        skip_summary: bool = False,
        generations: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._initial_scenario = scenario
        self._intervene        = intervene
        self._skip_summary     = skip_summary
        self._generations      = generations

    def on_mount(self) -> None:
        if self._initial_scenario:
            self.push_screen_with_scenario(self._initial_scenario)
        else:
            from tui.screens.scenario_picker import ScenarioPickerScreen
            self.push_screen(ScenarioPickerScreen())

    def push_screen_with_scenario(self, scenario: Scenario) -> None:
        from tui.screens.simulation import SimulationScreen
        self.push_screen(
            SimulationScreen(
                scenario=scenario,
                intervene=self._intervene,
                skip_summary=self._skip_summary,
                generations=self._generations,
            )
        )
