"""
tui/screens/scenario_picker.py  —  Browse and select scenario JSON files.
"""
from __future__ import annotations
import json
from pathlib import Path

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Header, Footer, ListView, ListItem, Label, Static
from textual.binding import Binding
from textual.containers import Horizontal, Vertical

from scenario.models import Scenario
from scenario.runner import load_scenario


class ScenarioPickerScreen(Screen):
    """
    Left panel: list of scenario files.
    Right panel: description of the highlighted scenario.
    """

    BINDINGS = [
        Binding("enter", "select", "Run"),
        Binding("g",     "generate", "Generate new"),
        Binding("q",     "quit_app", "Quit"),
    ]

    DEFAULT_CSS = """
    ScenarioPickerScreen {
        layout: vertical;
    }
    #picker-body {
        layout: horizontal;
        height: 1fr;
    }
    #scenario-list {
        width: 35%;
        border: solid $accent;
        padding: 1;
    }
    #scenario-detail {
        width: 65%;
        border: solid $accent;
        padding: 1 2;
        overflow-y: auto;
    }
    .scenario-item {
        padding: 0 1;
    }
    .scenario-item:hover {
        background: $accent 20%;
    }
    .scenario-item.-highlighted {
        background: $accent 40%;
        color: $text;
    }
    """

    def __init__(self, scenarios_dir: str = "scenarios", **kwargs) -> None:
        super().__init__(**kwargs)
        self._dir = Path(scenarios_dir)
        self._files: list[Path] = sorted(self._dir.glob("*.json"))
        self._scenarios: dict[str, Scenario] = {}
        self._load_scenarios()

    def _load_scenarios(self) -> None:
        for path in self._files:
            try:
                self._scenarios[str(path)] = load_scenario(path)
            except Exception:
                pass

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="picker-body"):
            with Vertical(id="scenario-list"):
                yield Label("[bold]SCENARIOS[/bold]")
                lv = ListView(id="scenario-listview")
                for path in self._files:
                    name = path.stem.replace("_", " ").title()
                    lv.append(ListItem(Label(name, classes="scenario-item"), id=f"s-{path.stem}"))
                yield lv
                yield Label("\n[dim][G] Generate new[/dim]")
            yield Static(
                "[dim]Select a scenario to see details.[/dim]",
                id="scenario-detail",
            )
        yield Footer()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.item is None:
            return
        idx = self._files.index(
            next((p for p in self._files if f"s-{p.stem}" == event.item.id), self._files[0])
        ) if self._files else 0
        path = self._files[idx]
        scenario = self._scenarios.get(str(path))
        if scenario:
            self._show_detail(scenario)

    def _show_detail(self, scenario: Scenario) -> None:
        actors_text = "\n".join(
            f"  • [bold]{a.name}[/bold] [{a.type.value}]  —  {a.personality.decision_style}"
            for a in scenario.actors
        )
        text = (
            f"[bold]{scenario.name}[/bold]\n\n"
            f"{scenario.description}\n\n"
            f"[underline]Settings[/underline]\n"
            f"  Generations:    {scenario.max_generations}\n"
            f"  Unit:           {scenario.generation_unit}\n"
            f"  Cascade depth:  {scenario.max_cascade_depth}\n"
            f"  Personality:    {scenario.personality_mode.value}\n\n"
            f"[underline]Actors[/underline]\n{actors_text}\n\n"
            f"[underline]Trigger[/underline]\n"
            f"  {scenario.trigger_events[0].description if scenario.trigger_events else '—'}"
        )
        self.query_one("#scenario-detail", Static).update(text)

    def action_select(self) -> None:
        lv = self.query_one("#scenario-listview", ListView)
        if lv.highlighted_child is None or not self._files:
            return
        idx = lv.index or 0
        if idx < len(self._files):
            path = self._files[idx]
            scenario = self._scenarios.get(str(path))
            if scenario:
                self.app.push_screen_with_scenario(scenario)

    def action_generate(self) -> None:
        self.notify("Run: python generate_scenario.py", title="Generate scenario")

    def action_quit_app(self) -> None:
        self.app.exit()
