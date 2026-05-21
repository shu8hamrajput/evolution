"""
tui/screens/comparison.py  —  Fork comparison viewer.

Shows a tabbed view of the comparison: Timeline / Relationships / Capabilities / Analysis.
Can be launched from run_tui.py --fork or loaded from a saved comparison JSON.
"""
from __future__ import annotations

from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import Header, Footer, Static, TabbedContent, TabPane
from textual.binding import Binding
from textual.containers import ScrollableContainer

from scenario.fork import ForkResult, generate_divergence_analysis
from scenario.models import Scenario
from display.comparison import (
    format_comparison_markup,
    _all_generations,
    _rel_table,
    _cap_table,
    _rel_color,
    _LABELS,
)


class ComparisonScreen(Screen):
    """Tabbed comparison of fork branches."""

    BINDINGS = [
        Binding("q", "quit_screen", "Back"),
        Binding("d", "run_analysis", "Run analysis"),
    ]

    DEFAULT_CSS = """
    ComparisonScreen { layout: vertical; }

    #comparison-header {
        height: auto;
        padding: 1 2;
        background: $panel;
        border-bottom: solid $accent;
    }
    TabbedContent { height: 1fr; }
    ScrollableContainer {
        padding: 1 2;
        height: 1fr;
    }
    .branch-col {
        width: 1fr;
        border-right: solid $panel;
        padding: 0 1;
    }
    #timeline-body {
        layout: horizontal;
        height: 1fr;
    }
    """

    def __init__(
        self,
        results: list[ForkResult],
        scenario: Scenario,
        analysis: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._results  = results
        self._scenario = scenario
        self._analysis = analysis
        self._labels   = _LABELS[: len(results)]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(self._header_markup(), id="comparison-header")

        with TabbedContent("Timeline", "Relationships", "Capabilities", "Analysis"):
            with TabPane("Timeline"):
                yield ScrollableContainer(
                    Static(self._timeline_markup(), id="timeline-content")
                )
            with TabPane("Relationships"):
                yield ScrollableContainer(
                    Static(self._relationships_markup(), id="rel-content")
                )
            with TabPane("Capabilities"):
                yield ScrollableContainer(
                    Static(self._capabilities_markup(), id="cap-content")
                )
            with TabPane("Analysis"):
                yield ScrollableContainer(
                    Static(
                        self._analysis_markup() if self._analysis
                        else "[dim]Press [bold]D[/bold] to generate divergence analysis.[/dim]",
                        id="analysis-content",
                    )
                )
        yield Footer()

    # ------------------------------------------------------------------
    # Markup builders
    # ------------------------------------------------------------------

    def _header_markup(self) -> str:
        lines = [
            f"[bold]FORK COMPARISON[/bold]  ·  [cyan]{self._scenario.name}[/cyan]  "
            f"·  {len(self._results)} branches",
            "",
        ]
        for label, result in zip(self._labels, self._results):
            mut = result.spec.mutation_summary()
            lines.append(
                f"  [bold][{label}][/bold] [cyan]{result.spec.label}[/cyan]  [dim]{mut}[/dim]"
            )
        return "\n".join(lines)

    def _timeline_markup(self) -> str:
        lines: list[str] = []
        all_gens = _all_generations(self._results)
        baseline_headlines = {gen: self._results[0].generation_headline(gen) for gen in all_gens}

        for gen in all_gens:
            lines.append(
                f"[bold]{self._scenario.generation_unit.capitalize()} {gen}[/bold]"
            )
            for label, result in zip(self._labels, self._results):
                headline = result.generation_headline(gen)
                diverges = "  [yellow]◀[/yellow]" if headline != baseline_headlines[gen] else ""
                lines.append(f"  [bold][{label}][/bold]  {headline}{diverges}")
            lines.append("")

        return "\n".join(lines) or "[dim]No generations simulated.[/dim]"

    def _relationships_markup(self) -> str:
        rows = _rel_table(self._results)
        if not rows:
            return "[dim]No relationship changes detected across branches.[/dim]"

        lines = [
            "[bold]Pairs where branches differ[/bold]",
            "",
        ]
        for a_name, b_name, rels in rows:
            rel_parts = "  ".join(
                f"[bold][{l}][/bold] {_rel_color(r)}"
                for l, r in zip(self._labels, rels)
            )
            lines.append(f"  [bold]{a_name} ↔ {b_name}[/bold]")
            lines.append(f"    {rel_parts}")
            lines.append("")

        return "\n".join(lines)

    def _capabilities_markup(self) -> str:
        rows = _cap_table(self._results)
        if not rows:
            return "[dim]No capability differences > 0.03 detected.[/dim]"

        lines = [
            "[bold]Capabilities that diverged across branches[/bold]  "
            "[dim](diff > 0.03 vs baseline [A])[/dim]",
            "",
        ]
        prev_actor = ""
        for actor_name, cap, vals in rows:
            if actor_name != prev_actor:
                if prev_actor:
                    lines.append("")
                lines.append(f"[bold]{actor_name}[/bold]")
                prev_actor = actor_name

            val_parts = "  ".join(
                f"[bold][{l}][/bold] {v:.2f}" for l, v in zip(self._labels, vals)
            )
            delta_str = ""
            if len(vals) >= 2:
                delta = vals[1] - vals[0]
                color = "green" if delta > 0 else "red"
                arrow = "▲" if delta > 0 else "▼"
                delta_str = f"  [{color}]{delta:+.2f} {arrow}[/{color}]"
            lines.append(f"  {cap:<20}  {val_parts}{delta_str}")

        return "\n".join(lines)

    def _analysis_markup(self) -> str:
        if not self._analysis:
            return "[dim]No analysis available.[/dim]"
        # Strip plain-text separators, return as-is (analysis is already readable)
        return self._analysis.replace("─" * 70, "─" * 50)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_quit_screen(self) -> None:
        self.app.pop_screen()

    def action_run_analysis(self) -> None:
        if self._analysis:
            self.notify("Analysis already generated.", title="Info")
            return
        self.notify("Generating divergence analysis…", title="Working")
        self._fetch_analysis()

    def _fetch_analysis(self) -> None:
        import anthropic
        client = anthropic.Anthropic()
        try:
            self._analysis = generate_divergence_analysis(
                self._results, self._scenario, client
            )
            self.query_one("#analysis-content", Static).update(self._analysis_markup())
            self.notify("Analysis ready — switch to Analysis tab.", title="Done")
        except Exception as e:
            self.notify(f"Analysis failed: {e}", title="Error", severity="error")
