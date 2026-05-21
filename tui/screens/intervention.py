"""
tui/screens/intervention.py  —  Modal intervention screen.

Shown when the simulation pauses between generations. The user can:
  - Pick one of 3 LLM-suggested events (arrow keys + Enter)
  - Type a custom event (M)
  - Skip (Escape)
  - Stop the simulation (Q)

Resolves the _InterventionBridge to unblock the simulation worker thread.
"""
from __future__ import annotations
import textwrap

from textual.app import ComposeResult
from textual.screen import ModalScreen
from textual.widgets import Static, Label, ListView, ListItem, Input, Button
from textual.binding import Binding
from textual.containers import Vertical, Horizontal

from scenario.models import TriggerEvent, WorldSnapshot
from tui.messages import _InterventionBridge
from display.formatters import relationship_map


_REL_COLORS = {
    "hostile": "red", "rival": "yellow", "ally": "green",
    "trading_partner": "green", "neutral": "white", "cold": "dim",
}


class InterventionScreen(ModalScreen):
    """
    Modal overlay — pauses simulation and waits for user choice.
    Calls bridge.resolve() to unblock the simulation thread.
    """

    BINDINGS = [
        Binding("escape", "skip",    "Skip"),
        Binding("m",      "manual",  "Manual input"),
        Binding("q",      "stop",    "Stop simulation"),
        Binding("1",      "pick_1",  "Pick 1", show=False),
        Binding("2",      "pick_2",  "Pick 2", show=False),
        Binding("3",      "pick_3",  "Pick 3", show=False),
    ]

    DEFAULT_CSS = """
    InterventionScreen {
        align: center middle;
    }
    #intervention-box {
        width: 80;
        max-height: 40;
        border: double $accent;
        background: $surface;
        padding: 1 2;
    }
    #suggestion-list {
        height: auto;
        max-height: 18;
        border: solid $panel;
        margin: 1 0;
    }
    .suggestion-item {
        padding: 0 1;
        height: auto;
    }
    .suggestion-item.-highlighted {
        background: $accent 30%;
    }
    #manual-input {
        margin: 1 0;
        display: none;
    }
    #manual-input.visible {
        display: block;
    }
    #status-bar {
        color: $text-muted;
        margin-top: 1;
    }
    """

    def __init__(
        self,
        snapshot: WorldSnapshot,
        bridge: _InterventionBridge,
        suggestions: list[dict] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._snapshot    = snapshot
        self._bridge      = bridge
        self._suggestions = suggestions or []

    def compose(self) -> ComposeResult:
        id_to_name = {aid: a.name for aid, a in self._snapshot.actors.items()}
        unit = "generation"  # updated by app if available

        with Vertical(id="intervention-box"):
            yield Label(
                f"[bold]INJECT EVENT[/bold]  [dim]Generation {self._snapshot.generation} complete[/dim]"
            )

            # Relationship summary
            rel = relationship_map(self._snapshot)
            yield Static(f"[dim]{rel}[/dim]")

            if self._suggestions:
                yield Label("\n[underline]SUGGESTED EVENTS[/underline]")
                lv = ListView(id="suggestion-list")
                for i, s in enumerate(self._suggestions, 1):
                    names = [id_to_name.get(a, a) for a in s.get("affected_actors", [])]
                    desc  = textwrap.shorten(s["description"], width=58, placeholder="…")
                    rat   = textwrap.shorten(s.get("rationale", ""), width=58, placeholder="…")
                    item  = ListItem(
                        Static(
                            f"[bold][{i}][/bold] {desc}\n"
                            f"    [dim]Affects: {', '.join(names)}[/dim]\n"
                            f"    [dim]Why now: {rat}[/dim]"
                        ),
                        classes="suggestion-item",
                        id=f"sug-{i}",
                    )
                    lv.append(item)
                yield lv
            else:
                yield Label("\n[dim](No suggestions available)[/dim]")

            yield Input(
                placeholder="Describe the event to inject…",
                id="manual-input",
            )

            hint = "[bold][1/2/3][/bold] Pick  " if self._suggestions else ""
            yield Static(
                f"{hint}[bold][M][/bold] Manual  [bold][Esc][/bold] Skip  [bold][Q][/bold] Stop",
                id="status-bar",
            )

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item_id = event.item.id or ""
        if item_id.startswith("sug-"):
            idx = int(item_id[4:]) - 1
            self._pick_suggestion(idx)

    def _pick_suggestion(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._suggestions):
            return
        s = self._suggestions[idx]
        actors = self._resolve_actors(s.get("affected_actors", []))
        self._bridge.resolve([TriggerEvent(description=s["description"], affected_actors=actors)])
        self.app.pop_screen()

    def _resolve_actors(self, raw: list[str]) -> list[str]:
        valid = set(self._snapshot.actors)
        result = [a for a in raw if a in valid]
        return result or list(valid)

    def action_pick_1(self) -> None: self._pick_suggestion(0)
    def action_pick_2(self) -> None: self._pick_suggestion(1)
    def action_pick_3(self) -> None: self._pick_suggestion(2)

    def action_manual(self) -> None:
        inp = self.query_one("#manual-input", Input)
        inp.add_class("visible")
        inp.focus()
        self.query_one("#status-bar", Static).update(
            "[dim]Type event description, press Enter to confirm[/dim]"
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        desc = event.value.strip()
        if not desc:
            return
        actors = list(self._snapshot.actors.keys())
        self._bridge.resolve([TriggerEvent(description=desc, affected_actors=actors)])
        self.app.pop_screen()

    def action_skip(self) -> None:
        self._bridge.resolve([])
        self.app.pop_screen()

    def action_stop(self) -> None:
        self._bridge.resolve([], stop=True)
        self.app.pop_screen()
