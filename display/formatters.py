"""
display/formatters.py  —  Pure string-building functions shared by all renderers.

No print calls. No side effects. Used by:
  ConsoleObserver  — terminal output
  TUI widgets      — Textual panels (via Rich markup)
  Web viewer       — future Flask/FastAPI templates
"""
from __future__ import annotations
import textwrap
from scenario.models import Actor, CausalEvent, WorldSnapshot

# Trait display order for all UIs
TRAIT_ORDER = [
    "aggression", "strength", "speed",
    "openness", "conscientiousness", "charisma",
    "extraversion", "agreeableness", "neuroticism", "humour",
]

_TRAIT_COLORS = {
    "aggression":        "red",
    "strength":          "red",
    "speed":             "yellow",
    "openness":          "cyan",
    "conscientiousness": "cyan",
    "charisma":          "magenta",
    "extraversion":      "magenta",
    "agreeableness":     "green",
    "neuroticism":       "yellow",
    "humour":            "green",
}

_REL_SYMBOLS = {
    "ally":           "←ally→",
    "hostile":        "←hostile→",
    "rival":          "←rival→",
    "neutral":        "─neutral─",
    "vassal":         "→vassal←",
    "trading_partner": "←trade→",
    "cold":           "─cold─",
}


# ---------------------------------------------------------------------------
# Trait bar
# ---------------------------------------------------------------------------

def trait_bar(value: float, width: int = 10, filled: str = "█", empty: str = "░") -> str:
    n = round(value * width)
    return filled * n + empty * (width - n)


def trait_bar_markup(name: str, value: float, width: int = 10) -> str:
    """Rich markup version for TUI — coloured filled portion."""
    color = _TRAIT_COLORS.get(name, "white")
    n = round(value * width)
    bar = f"[{color}]{'█' * n}[/{color}][dim]{'░' * (width - n)}[/dim]"
    return f"{name:<18} {bar}  {value:.2f}"


# ---------------------------------------------------------------------------
# Actor card
# ---------------------------------------------------------------------------

def actor_card_plain(actor: Actor) -> str:
    """Plain-text actor card for console output and LLM prompts."""
    lines = [
        f"{actor.name}  [{actor.type.value}]",
        "",
        "TRAITS:",
    ]
    for name in TRAIT_ORDER:
        v = actor.personality.traits.get(name, 0.0)
        bar = trait_bar(v, width=10)
        level = (
            "very high" if v >= 0.80 else "high     " if v >= 0.60 else
            "moderate " if v >= 0.40 else "low      " if v >= 0.20 else "very low "
        )
        lines.append(f"  {name:<18} {v:.2f}  [{level}]  {bar}")
    lines += [
        "",
        f"VALUES:  {', '.join(actor.personality.values)}",
        f"STYLE:   {actor.personality.decision_style}",
        f"BIASES:  {'; '.join(actor.personality.known_biases)}",
        "",
        "CAPABILITIES:",
    ]
    for cap, val in sorted(actor.capabilities.items()):
        lines.append(f"  {cap:<16} {val:.2f}  {trait_bar(val, 8)}")
    lines.append("")
    lines.append("RELATIONSHIPS:")
    for other_id, rel in actor.relationships.items():
        lines.append(f"  → {other_id}: {rel}")
    if actor.state:
        lines.append("")
        lines.append("STATE:")
        for k, v in actor.state.items():
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def actor_card_markup(actor: Actor) -> str:
    """Rich markup actor card for TUI panels."""
    lines = [
        f"[bold]{actor.name}[/bold]  [dim]({actor.type.value})[/dim]",
        "",
        "[underline]TRAITS[/underline]",
    ]
    for name in TRAIT_ORDER:
        v = actor.personality.traits.get(name, 0.0)
        lines.append("  " + trait_bar_markup(name, v))
    lines += [
        "",
        f"[underline]VALUES[/underline]",
        "  " + ", ".join(actor.personality.values),
        "",
        f"[underline]DECISION STYLE[/underline]",
        f"  {actor.personality.decision_style}",
        "",
        f"[underline]BIASES[/underline]",
    ]
    for b in actor.personality.known_biases:
        lines.append(f"  • {b}")
    lines += ["", "[underline]CAPABILITIES[/underline]"]
    for cap, val in sorted(actor.capabilities.items()):
        color = "green" if val >= 0.7 else "yellow" if val >= 0.4 else "red"
        lines.append(f"  {cap:<16} [{color}]{val:.2f}[/{color}]  {trait_bar(val, 8)}")
    lines += ["", "[underline]RELATIONSHIPS[/underline]"]
    for other_id, rel in actor.relationships.items():
        sym = _REL_SYMBOLS.get(rel, rel)
        color = {
            "ally": "green", "hostile": "red", "rival": "yellow",
            "vassal": "cyan", "trading_partner": "green",
        }.get(rel, "white")
        lines.append(f"  {other_id}  [{color}]{sym}[/{color}]")
    if actor.state:
        lines += ["", "[underline]STATE[/underline]"]
        for k, v in actor.state.items():
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Relationship map
# ---------------------------------------------------------------------------

def relationship_map(snapshot: WorldSnapshot) -> str:
    """Deduplicated two-column relationship map."""
    lines: list[str] = []
    id_to_name = {aid: a.name for aid, a in snapshot.actors.items()}
    seen: set[frozenset] = set()
    for actor in snapshot.actors.values():
        for other_id, rel in actor.relationships.items():
            pair: frozenset = frozenset([actor.id, other_id])
            if pair in seen:
                continue
            seen.add(pair)
            other_name = id_to_name.get(other_id, other_id)
            sym = _REL_SYMBOLS.get(rel, f"─{rel}─")
            lines.append(f"  {actor.name:<22} {sym:<14} {other_name}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Causal tree
# ---------------------------------------------------------------------------

def causal_tree_plain(events: list[CausalEvent], actor_map: dict[str, str] | None = None) -> str:
    """
    Render events as an indented tree.
    actor_map: actor_id → actor_name (for display)
    """
    lines: list[str] = []
    actor_map = actor_map or {}

    def _render(event: CausalEvent) -> None:
        indent = "  " * event.cascade_depth
        actors = ", ".join(actor_map.get(a, a) for a in event.actors) if event.actors else "—"
        prefix = "[TRIGGER]" if event.cause_id is None else f"[{actors}]"
        lines.append(f"{indent}{prefix}")
        short = textwrap.shorten(event.action, width=70 - len(indent) - 4, placeholder="…")
        lines.append(f"{indent}  {short}")
        for eff in event.immediate_effects:
            lines.append(f"{indent}    → {eff}")
        for child in [e for e in events if e.cause_id == event.id]:
            _render(child)

    for root in [e for e in events if e.cause_id is None]:
        _render(root)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Event detail (for node inspection in TUI)
# ---------------------------------------------------------------------------

def event_detail_markup(event: CausalEvent, actor_map: dict[str, str] | None = None) -> str:
    actor_map = actor_map or {}
    actors = ", ".join(actor_map.get(a, a) for a in event.actors) if event.actors else "—"
    depth_label = "TRIGGER" if event.cause_id is None else f"depth {event.cascade_depth}"
    lines = [
        f"[bold]{depth_label}[/bold]  [dim]id: {event.id}[/dim]",
        "",
        f"[underline]ACTORS[/underline]  {actors}",
        "",
        "[underline]ACTION[/underline]",
        f"  {event.action}",
    ]
    if event.reasoning and event.cascade_depth > 0:
        lines += ["", "[underline]REASONING[/underline]", f"  {event.reasoning}"]
    if event.immediate_effects:
        lines += ["", "[underline]EFFECTS[/underline]"]
        for eff in event.immediate_effects:
            lines.append(f"  • {eff}")
    if event.relationship_changes:
        lines += ["", "[underline]RELATIONSHIP CHANGES[/underline]"]
        for other, new_rel in event.relationship_changes.items():
            lines.append(f"  {other} → {new_rel}")
    return "\n".join(lines)
