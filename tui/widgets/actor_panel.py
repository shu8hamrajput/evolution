"""
tui/widgets/actor_panel.py  —  Actor inspector panel with trait bars and state.

Shows either:
  - A full actor card (when an actor is selected)
  - An event detail card (when a tree node is clicked)

Uses Rich markup rendered via Textual's Static widget.
"""
from __future__ import annotations

from textual.app import ComposeResult
from textual.message import Message
from textual.widgets import Static, Label
from textual.reactive import reactive

from scenario.models import Actor, CausalEvent, WorldSnapshot
from display.formatters import actor_card_markup, event_detail_markup


class ActorPanel(Static):
    """
    Scrollable inspector panel.

    Call update_actor(actor) or update_event(event, actor_map) to change content.
    """

    DEFAULT_CSS = """
    ActorPanel {
        border: solid $accent;
        padding: 1 2;
        overflow-y: auto;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("Select an actor or click a tree node.", **kwargs)

    def update_actor(self, actor: Actor) -> None:
        self.update(actor_card_markup(actor))

    def update_event(
        self, event: CausalEvent, actor_map: dict[str, str] | None = None
    ) -> None:
        self.update(event_detail_markup(event, actor_map))

    def show_placeholder(self, text: str = "Select an actor or click a tree node.") -> None:
        self.update(f"[dim]{text}[/dim]")


class ActorSwitcher(Static):
    """
    Horizontal actor name tabs above the ActorPanel.
    Clicking a name calls the parent's on_actor_selected handler.
    """

    DEFAULT_CSS = """
    ActorSwitcher {
        height: 3;
        padding: 0 1;
        background: $surface;
        border-bottom: solid $accent;
    }
    """

    def __init__(self, snapshot: WorldSnapshot, **kwargs) -> None:
        super().__init__(**kwargs)
        self._snapshot = snapshot
        self._selected: str | None = None

    def compose(self) -> ComposeResult:
        actors = list(self._snapshot.actors.values())
        for actor in actors:
            yield Label(
                f"  {actor.name}  ",
                id=f"actor-tab-{actor.id}",
                classes="actor-tab",
            )

    def on_mount(self) -> None:
        actors = list(self._snapshot.actors.values())
        if actors:
            self._select(actors[0].id)

    def on_label_click(self, event) -> None:
        label_id: str = event.widget.id or ""
        if label_id.startswith("actor-tab-"):
            actor_id = label_id[len("actor-tab-"):]
            self._select(actor_id)

    def _select(self, actor_id: str) -> None:
        self._selected = actor_id
        for label in self.query(".actor-tab"):
            label.remove_class("selected")
        tab = self.query_one(f"#actor-tab-{actor_id}", Label)
        tab.add_class("selected")
        actor = self._snapshot.actors.get(actor_id)
        if actor:
            self.post_message(self.ActorSelected(actor))

    class ActorSelected(Message):
        def __init__(self, actor: Actor) -> None:
            super().__init__()
            self.actor = actor
