"""
display/comparison.py  —  Comparison renderers for fork results.

Two flavours:
  format_comparison_plain(results, scenario, analysis)  — console / file output
  format_comparison_markup(results, scenario, analysis)  — Rich markup for TUI
"""
from __future__ import annotations
import textwrap
from scenario.models import WorldSnapshot
from scenario.fork import ForkResult
from scenario.models import Scenario

W    = 72
SEP  = "─" * W
DSEP = "═" * W

# Branch labels A–E
_LABELS = ["A", "B", "C", "D", "E"]


# ---------------------------------------------------------------------------
# Shared data helpers
# ---------------------------------------------------------------------------

def _all_generations(results: list[ForkResult]) -> list[int]:
    return sorted({s.generation for r in results for s in r.simulated})


def _final_snapshot(result: ForkResult) -> WorldSnapshot | None:
    return result.simulated[-1] if result.simulated else None


def _rel_table(results: list[ForkResult]) -> list[tuple[str, str, list[str]]]:
    """
    Returns rows of (actor_a_name, actor_b_name, [rel_per_branch]).
    Only includes pairs where any branch differs.
    """
    baseline = _final_snapshot(results[0])
    if baseline is None:
        return []

    # Collect all unique pairs from baseline
    pairs: list[tuple[str, str]] = []
    seen: set[frozenset] = set()
    for actor in baseline.actors.values():
        for other_id in actor.relationships:
            pair: frozenset = frozenset([actor.id, other_id])
            if pair not in seen and other_id in baseline.actors:
                seen.add(pair)
                pairs.append((actor.id, other_id))

    rows: list[tuple[str, str, list[str]]] = []
    for aid, bid in pairs:
        rels: list[str] = []
        for result in results:
            final = _final_snapshot(result)
            rel = "—"
            if final:
                a = final.actors.get(aid)
                if a:
                    rel = a.relationships.get(bid, "—")
            rels.append(rel)
        # Only include if any branch differs from baseline
        if len(set(rels)) > 1:
            a_name = baseline.actors[aid].name if aid in baseline.actors else aid
            b_name = baseline.actors[bid].name if bid in baseline.actors else bid
            rows.append((a_name, b_name, rels))

    return rows


def _cap_table(results: list[ForkResult]) -> list[tuple[str, str, list[float]]]:
    """
    Returns rows of (actor_name, capability, [value_per_branch]).
    Only includes rows where any branch differs from baseline by > 0.03.
    """
    baseline = _final_snapshot(results[0])
    if baseline is None:
        return []

    rows: list[tuple[str, str, list[float]]] = []
    for actor in baseline.actors.values():
        for cap in sorted(actor.capabilities):
            vals: list[float] = []
            for result in results:
                final = _final_snapshot(result)
                v = 0.0
                if final:
                    a = final.actors.get(actor.id)
                    if a:
                        v = a.capabilities.get(cap, 0.0)
                vals.append(v)
            if any(abs(v - vals[0]) > 0.03 for v in vals[1:]):
                rows.append((actor.name, cap, vals))

    return rows


# ---------------------------------------------------------------------------
# Plain text renderer
# ---------------------------------------------------------------------------

def format_comparison_plain(
    results:  list[ForkResult],
    scenario: Scenario,
    analysis: str = "",
) -> str:
    labels = _LABELS[: len(results)]
    lines: list[str] = []

    # ── Header ──────────────────────────────────────────────────────
    lines += [DSEP, f"  FORK COMPARISON  ·  {scenario.name}", DSEP, ""]
    lines.append("  BRANCHES")
    for label, result in zip(labels, results):
        mut = result.spec.mutation_summary()
        lines.append(f"  [{label}] {result.spec.label:<20}  {mut}")
    lines.append("")

    # ── Timeline ────────────────────────────────────────────────────
    all_gens = _all_generations(results)
    for gen in all_gens:
        lines.append(f"  ── {scenario.generation_unit.upper()} {gen} {'─' * (W - 12 - len(str(gen)))}")
        max_headline = max(len(r.generation_headline(gen)) for r in results)
        baseline_headline = results[0].generation_headline(gen)
        for label, result in zip(labels, results):
            headline = result.generation_headline(gen)
            diverges = " ◀" if headline != baseline_headline else ""
            wrapped = textwrap.fill(headline, width=W - 8, subsequent_indent="       ")
            lines.append(f"  [{label}]  {wrapped}{diverges}")
        lines.append("")

    # ── Relationships ───────────────────────────────────────────────
    rel_rows = _rel_table(results)
    if rel_rows:
        lines += [DSEP, "  FINAL RELATIONSHIPS  (changed pairs only)", DSEP]
        col_w = max(12, (W - 26) // len(results))
        header = f"  {'Pair':<26}" + "".join(f"  [{l}]{'':<{col_w - 4}}" for l in labels)
        lines.append(header)
        lines.append("  " + "─" * (W - 2))
        for a_name, b_name, rels in rel_rows:
            pair = f"{a_name} ↔ {b_name}"[:24]
            row = f"  {pair:<26}" + "".join(f"  {r:<{col_w - 2}}" for r in rels)
            lines.append(row)
        lines.append("")

    # ── Capabilities ────────────────────────────────────────────────
    cap_rows = _cap_table(results)
    if cap_rows:
        lines += [DSEP, "  CAPABILITY DELTA  (vs baseline [A], diff > 0.03)", DSEP]
        # header
        col_w = 8
        header = f"  {'Actor':<18} {'Capability':<16}" + "".join(
            f"  [{l}]  " for l in labels
        )
        if len(results) > 1:
            header += "  Δ(B−A)"
        lines.append(header)
        lines.append("  " + "─" * (W - 2))
        prev_actor = ""
        for actor_name, cap, vals in cap_rows:
            if actor_name != prev_actor:
                lines.append(f"\n  {actor_name}")
                prev_actor = actor_name
            delta_str = ""
            if len(vals) >= 2:
                delta = vals[1] - vals[0]
                arrow = "▲" if delta > 0 else "▼"
                delta_str = f"  {delta:+.2f} {arrow}"
            row = f"    {cap:<30}" + "".join(f"  {v:.2f}  " for v in vals) + delta_str
            lines.append(row)
        lines.append("")

    # ── Divergence analysis ─────────────────────────────────────────
    if analysis:
        lines.append(analysis)

    lines.append(DSEP)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rich markup renderer (TUI)
# ---------------------------------------------------------------------------

def format_comparison_markup(
    results:  list[ForkResult],
    scenario: Scenario,
    analysis: str = "",
) -> str:
    labels = _LABELS[: len(results)]
    lines: list[str] = []

    lines += [
        f"[bold]{scenario.name}[/bold]",
        f"[dim]{scenario.description}[/dim]",
        "",
        "[underline]BRANCHES[/underline]",
    ]
    for label, result in zip(labels, results):
        mut = result.spec.mutation_summary()
        lines.append(f"  [bold][{label}][/bold] [cyan]{result.spec.label}[/cyan]  [dim]{mut}[/dim]")
    lines.append("")

    all_gens = _all_generations(results)
    for gen in all_gens:
        lines.append(f"[bold]{scenario.generation_unit.capitalize()} {gen}[/bold]")
        baseline_headline = results[0].generation_headline(gen)
        for label, result in zip(labels, results):
            headline = result.generation_headline(gen)
            diverges = "  [yellow]◀ diverges[/yellow]" if headline != baseline_headline else ""
            short = textwrap.shorten(headline, 60, placeholder="…")
            lines.append(f"  [bold][{label}][/bold]  {short}{diverges}")
        lines.append("")

    # Relationships
    rel_rows = _rel_table(results)
    if rel_rows:
        lines += ["[underline]FINAL RELATIONSHIPS[/underline]  [dim](changed only)[/dim]"]
        for a_name, b_name, rels in rel_rows:
            rel_parts = "  ".join(
                f"[bold][{l}][/bold] {_rel_color(r)}" for l, r in zip(labels, rels)
            )
            lines.append(f"  {a_name} ↔ {b_name}:  {rel_parts}")
        lines.append("")

    # Capabilities
    cap_rows = _cap_table(results)
    if cap_rows:
        lines += ["[underline]CAPABILITY DELTA[/underline]  [dim](diff > 0.03 vs baseline)[/dim]"]
        prev_actor = ""
        for actor_name, cap, vals in cap_rows:
            if actor_name != prev_actor:
                lines.append(f"\n  [bold]{actor_name}[/bold]")
                prev_actor = actor_name
            val_parts = "  ".join(f"[bold][{l}][/bold] {v:.2f}" for l, v in zip(labels, vals))
            delta_str = ""
            if len(vals) >= 2:
                delta = vals[1] - vals[0]
                color = "green" if delta > 0 else "red"
                arrow = "▲" if delta > 0 else "▼"
                delta_str = f"  [{color}]{delta:+.2f} {arrow}[/{color}]"
            lines.append(f"    {cap:<20}  {val_parts}{delta_str}")
        lines.append("")

    if analysis:
        lines += ["[underline]DIVERGENCE ANALYSIS[/underline]", "", analysis]

    return "\n".join(lines)


def _rel_color(rel: str) -> str:
    colors = {
        "hostile": "[red]hostile[/red]",
        "rival":   "[yellow]rival[/yellow]",
        "ally":    "[green]ally[/green]",
        "trading_partner": "[green]trade[/green]",
        "neutral": "[dim]neutral[/dim]",
        "cold":    "[dim]cold[/dim]",
        "vassal":  "[cyan]vassal[/cyan]",
    }
    return colors.get(rel, rel)
