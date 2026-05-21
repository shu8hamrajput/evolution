"""
tui/screens/simulation.py  —  Main simulation screen.

Layout:
  Header  (scenario name + progress)
  ┌─ Causal Tree ──┬─ Actor Inspector ─┐
  │                │                   │
  └────────────────┴───────────────────┘
  Footer  (keybindings)

The simulation runs in a background worker thread. All updates arrive
as Textual messages and are handled here on the UI thread.
"""
from __future__ import annotations

import anthropic
from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Header, Footer, Static, Label, Tree
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual import work

from scenario.models import Scenario, WorldSnapshot
from scenario.runner import run as run_simulation
from tui.messages import (
    EventGenerated, GenerationComplete, GenerationStarted,
    InterventionRequested, ScenarioStarted, SimulationFinished, SummaryReady,
)
from tui.observer import TuiObserver
from tui.widgets.causal_tree import CausalTreeWidget
from tui.widgets.actor_panel import ActorPanel
from tui.screens.intervention import InterventionScreen
from display.formatters import actor_card_markup, event_detail_markup


class SimulationScreen(Screen):
    """Main simulation view — causal tree on the left, inspector on the right."""

    BINDINGS = [
        Binding("i",     "intervene_manual", "Inject event", show=True),
        Binding("space", "toggle_pause",     "Pause",        show=False),
        Binding("q",     "quit_to_picker",   "Back",         show=True),
    ]

    DEFAULT_CSS = """
    SimulationScreen { layout: vertical; }

    #sim-header {
        height: 3;
        background: $panel;
        border-bottom: solid $accent;
        padding: 0 2;
        content-align: left middle;
    }
    #sim-body {
        height: 1fr;
        layout: horizontal;
    }
    #tree-pane {
        width: 45%;
        border-right: solid $accent;
    }
    #tree-label {
        background: $panel;
        padding: 0 1;
        height: 3;
        content-align: left middle;
    }
    #inspector-pane {
        width: 55%;
        layout: vertical;
    }
    #inspector-label {
        background: $panel;
        padding: 0 1;
        height: 3;
        content-align: left middle;
    }
    ActorPanel {
        height: 1fr;
    }
    #status-strip {
        height: 3;
        background: $panel-darken-1;
        border-top: solid $accent;
        padding: 0 2;
        content-align: left middle;
    }
    """

    def __init__(
        self,
        scenario: Scenario,
        intervene: bool = False,
        skip_summary: bool = False,
        generations: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._scenario      = scenario
        self._intervene     = intervene
        self._skip_summary  = skip_summary
        self._generations   = generations
        self._snapshots: list[WorldSnapshot] = []
        self._current_gen   = 0
        self._n_gens        = generations or scenario.max_generations
        self._actor_map: dict[str, str] = {
            a.id: a.name for a in scenario.actors
        }

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(
            f"[bold]{self._scenario.name}[/bold]  [dim]loading…[/dim]",
            id="sim-header",
        )
        with Horizontal(id="sim-body"):
            with Vertical(id="tree-pane"):
                yield Static(
                    "[bold] CAUSAL TREE[/bold]  [dim](click to inspect)[/dim]",
                    id="tree-label",
                )
                yield CausalTreeWidget(id="causal-tree")
            with Vertical(id="inspector-pane"):
                yield Static(
                    "[bold] INSPECTOR[/bold]",
                    id="inspector-label",
                )
                yield ActorPanel(id="actor-panel")
        yield Static("Initialising…", id="status-strip")
        yield Footer()

    # ------------------------------------------------------------------
    # Simulation worker
    # ------------------------------------------------------------------

    @work(thread=True, exclusive=True)
    def _start_simulation(self) -> None:
        client   = anthropic.Anthropic()
        observer = TuiObserver(self.app)

        intervene_fn = None
        if self._intervene:
            intervene_fn = observer.make_intervene_fn(
                client, self._scenario.generation_unit
            )

        snapshots = run_simulation(
            scenario=self._scenario,
            generations=self._generations,
            skip_summary=self._skip_summary,
            client=client,
            observer=observer,
            intervene=intervene_fn,
        )
        self.app.call_from_thread(
            self.app.post_message, SimulationFinished(snapshots)
        )

    def on_mount(self) -> None:
        # Show first actor immediately
        actors = list(self._scenario.actors)
        if actors:
            first = self._scenario.actors[0] if hasattr(self._scenario.actors, '__getitem__') \
                else list({a.id: a for a in self._scenario.actors}.values())[0]
            self.query_one(ActorPanel).update_actor(first)
        self._start_simulation()

    # ------------------------------------------------------------------
    # Message handlers (all run on UI thread)
    # ------------------------------------------------------------------

    def on_scenario_started(self, msg: ScenarioStarted) -> None:
        self.query_one("#sim-header", Static).update(
            f"[bold]{msg.name}[/bold]  "
            f"[dim]{msg.n_gens} {msg.unit}(s)  ·  cascade {self._scenario.max_cascade_depth}[/dim]"
        )

    def on_generation_started(self, msg: GenerationStarted) -> None:
        self._current_gen = msg.gen
        self.query_one(CausalTreeWidget).clear_tree()
        self.query_one("#status-strip", Static).update(
            f"[bold]{msg.unit} {msg.gen} / {self._n_gens}[/bold]  "
            f"[dim]cascade running…[/dim]"
        )

    def on_event_generated(self, msg: EventGenerated) -> None:
        actor_name = msg.actor.name if msg.actor else None
        self.query_one(CausalTreeWidget).add_event(msg.event, actor_name)
        if msg.actor:
            self._actor_map[msg.actor.id] = msg.actor.name

    def on_generation_complete(self, msg: GenerationComplete) -> None:
        self._snapshots.append(msg.snapshot)
        actors = list(msg.snapshot.actors.values())
        if actors:
            self.query_one(ActorPanel).update_actor(actors[0])
        self.query_one("#status-strip", Static).update(
            f"[bold]{self._scenario.generation_unit} {msg.snapshot.generation}[/bold]  "
            f"[green]complete[/green]"
        )

    def on_summary_ready(self, msg: SummaryReady) -> None:
        self.query_one("#status-strip", Static).update(
            f"[bold]{self._scenario.generation_unit} {msg.gen}[/bold]  "
            f"[dim]summary ready[/dim]"
        )

    def on_simulation_finished(self, msg: SimulationFinished) -> None:
        self.query_one("#status-strip", Static).update(
            f"[bold green]Simulation complete[/bold green]  "
            f"[dim]{self._n_gens} generation(s) finished[/dim]"
        )

    def on_intervention_requested(self, msg: InterventionRequested) -> None:
        self.app.push_screen(
            InterventionScreen(
                snapshot=msg.snapshot,
                bridge=msg.bridge,
                suggestions=getattr(msg, "suggestions", []),
            )
        )

    # ------------------------------------------------------------------
    # Tree node clicks → inspector update
    # ------------------------------------------------------------------

    def on_tree_node_selected(self, event: Tree.NodeSelected) -> None:
        node_data = event.node.data
        if node_data is None:
            return
        from scenario.models import CausalEvent
        if isinstance(node_data, CausalEvent):
            self.query_one(ActorPanel).update_event(node_data, self._actor_map)

    # ------------------------------------------------------------------
    # Key actions
    # ------------------------------------------------------------------

    def action_quit_to_picker(self) -> None:
        self.app.pop_screen()

    def action_intervene_manual(self) -> None:
        if self._snapshots:
            from tui.messages import _InterventionBridge
            bridge = _InterventionBridge()
            self.app.push_screen(
                InterventionScreen(
                    snapshot=self._snapshots[-1],
                    bridge=bridge,
                    suggestions=[],
                )
            )
