"""
intervene.py  —  Terminal intervention handler for mid-run event injection.

Called by runner.run() after each generation when --intervene is active.
Shows the current world state, fetches 3 LLM-suggested events, then lets
the user pick a suggestion, write a custom event, skip, or quit.
"""
from __future__ import annotations
import textwrap

import anthropic

from scenario.models import MODEL, InterveneFn, StopSimulation, TriggerEvent, WorldSnapshot

W = 70
SEP  = "─" * W
DSEP = "═" * W

# ---------------------------------------------------------------------------
# LLM suggestion schema
# ---------------------------------------------------------------------------

_SUGGESTIONS_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["suggestions"],
    "properties": {
        "suggestions": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["description", "affected_actors", "rationale"],
                "properties": {
                    "description":     {"type": "string"},
                    "affected_actors": {"type": "array", "items": {"type": "string"}},
                    "rationale":       {"type": "string"},
                },
            },
        }
    },
}

# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

_REL_ARROW: dict[str, str] = {
    "ally":           "←ally→",
    "hostile":        "←hostile→",
    "rival":          "←rival→",
    "neutral":        "─neutral─",
    "vassal":         "→vassal←",
    "trading_partner": "←trade→",
    "cold":           "─cold─",
}


def _show_status(snapshot: WorldSnapshot, generation_unit: str) -> None:
    print(f"\n{DSEP}")
    print(f"  Generation {snapshot.generation} complete  ·  {generation_unit} {snapshot.generation}")
    print(DSEP)

    recent = snapshot.events[-5:]
    if recent:
        print("\n  Recent events:")
        for e in recent:
            actors = ", ".join(e.actors) if e.actors else "—"
            short = textwrap.shorten(e.action, width=62, placeholder="…")
            print(f"    [{e.cascade_depth}] ({actors})  {short}")

    print("\n  Relationships now:")
    id_to_name = {aid: a.name for aid, a in snapshot.actors.items()}
    seen: set[frozenset] = set()
    for actor in snapshot.actors.values():
        for other_id, rel in actor.relationships.items():
            pair: frozenset = frozenset([actor.id, other_id])
            if pair in seen:
                continue
            seen.add(pair)
            other_name = id_to_name.get(other_id, other_id)
            arrow = _REL_ARROW.get(rel, f"─{rel}─")
            print(f"    {actor.name:<22} {arrow:<14} {other_name}")
    print()


def _show_suggestions(suggestions: list[dict], snapshot: WorldSnapshot) -> None:
    id_to_name = {aid: a.name for aid, a in snapshot.actors.items()}
    print(f"  {SEP}")
    print("  SUGGESTED INJECTIONS")
    print(f"  {SEP}")
    for i, s in enumerate(suggestions, 1):
        desc = textwrap.fill(
            s["description"], width=W - 6,
            initial_indent="", subsequent_indent="      ",
        )
        names = [id_to_name.get(a, a) for a in s.get("affected_actors", [])]
        rationale = textwrap.shorten(s.get("rationale", ""), width=W - 12, placeholder="…")
        print(f"\n  [{i}] {desc}")
        print(f"      Affects: {', '.join(names)}")
        print(f"      Why now: {rationale}")
    print()

# ---------------------------------------------------------------------------
# LLM fetch
# ---------------------------------------------------------------------------

def _fetch_suggestions(
    snapshot: WorldSnapshot,
    generation_unit: str,
    client: anthropic.Anthropic,
) -> list[dict]:
    """One LLM call — returns 3 suggested injection events for the next generation."""
    actor_lines = "\n".join(
        f"  {a.name} [{a.type.value}]"
        f"  caps: {', '.join(f'{k}={v:.2f}' for k, v in list(a.capabilities.items())[:3])}"
        f"  rels: {', '.join(f'{k}={v}' for k, v in a.relationships.items())}"
        for a in snapshot.actors.values()
    )
    event_lines = "\n".join(
        f"  [{e.cascade_depth}] ({', '.join(e.actors) or '—'})  {e.action}"
        for e in snapshot.events[-8:]
    )
    world_ctx = (
        f"World state after {generation_unit} {snapshot.generation}:\n\n"
        f"ACTORS:\n{actor_lines}\n\n"
        f"RECENT EVENTS:\n{event_lines}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": world_ctx,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Suggest 3 events to inject into the next generation.\n\n"
                            "Rules:\n"
                            "  • Each must be a specific concrete moment, not a vague trend\n"
                            "  • Each must follow naturally from the current tensions shown above\n"
                            "  • All three must be meaningfully different from each other\n"
                            "  • rationale is one sentence: why this event makes sense RIGHT NOW\n\n"
                            f"Valid actor IDs: {', '.join(snapshot.actors.keys())}\n\n"
                            "Call suggest_events."
                        ),
                    },
                ],
            }
        ],
        tools=[
            {
                "name": "suggest_events",
                "description": "Return 3 suggested injection events.",
                "input_schema": _SUGGESTIONS_SCHEMA,
            }
        ],
        tool_choice={"type": "tool", "name": "suggest_events"},
    )

    tool_use = next(b for b in response.content if b.type == "tool_use")
    return tool_use.input["suggestions"]


# ---------------------------------------------------------------------------
# Actor resolution
# ---------------------------------------------------------------------------

def _resolve_actors(raw: str, snapshot: WorldSnapshot) -> list[str]:
    """
    Parse an actor spec from user input.
    Accepts: "all", actor IDs, actor names (case-insensitive), comma-separated mix.
    Falls back to all actors if nothing resolves.
    """
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "all":
        return list(snapshot.actors.keys())

    name_to_id = {a.name.lower(): aid for aid, a in snapshot.actors.items()}
    result: list[str] = []
    for token in cleaned.replace(",", " ").split():
        token = token.strip()
        if token in snapshot.actors:
            result.append(token)
        elif token.lower() in name_to_id:
            result.append(name_to_id[token.lower()])

    return result or list(snapshot.actors.keys())


# ---------------------------------------------------------------------------
# Manual input
# ---------------------------------------------------------------------------

def _prompt_manual(snapshot: WorldSnapshot) -> TriggerEvent:
    print()
    while True:
        desc = input("  Describe the event:\n  > ").strip()
        if desc:
            break
        print("  (cannot be empty)")

    id_list = ", ".join(snapshot.actors.keys())
    print(f"\n  Affected actors  [all · or IDs/names: {id_list}]")
    actors = _resolve_actors(input("  > "), snapshot)

    id_to_name = {aid: a.name for aid, a in snapshot.actors.items()}
    names = [id_to_name.get(a, a) for a in actors]
    print(f'\n  Injecting: "{desc}"')
    print(f"  Affects:   {', '.join(names)}\n")
    return TriggerEvent(description=desc, affected_actors=actors)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_terminal_intervene(
    client: anthropic.Anthropic,
    generation_unit: str = "generation",
) -> InterveneFn:
    """
    Returns an InterveneFn that pauses after each generation, shows LLM-
    suggested events, and lets the user pick one, write their own, skip, or quit.

    Bind generation_unit here so the closure matches the scenario's time scale.
    """

    def _intervene(snapshot: WorldSnapshot) -> list[TriggerEvent]:
        _show_status(snapshot, generation_unit)

        print("  Fetching suggested events…")
        suggestions: list[dict] = []
        try:
            suggestions = _fetch_suggestions(snapshot, generation_unit, client)
            _show_suggestions(suggestions, snapshot)
        except Exception as exc:
            print(f"  (suggestions unavailable: {exc})\n")

        menu = (
            "  [1]/[2]/[3] Pick suggestion  ·  [M] Manual  ·  [Enter] Skip  ·  [Q] Quit"
            if suggestions else
            "  [M] Manual input  ·  [Enter] Skip  ·  [Q] Quit"
        )
        print(f"  {SEP}")
        print(menu)
        print(f"  {SEP}")

        while True:
            choice = input("  > ").strip().upper()

            if choice == "":
                return []

            if choice == "Q":
                raise StopSimulation

            if choice == "M":
                return [_prompt_manual(snapshot)]

            if choice in ("1", "2", "3") and suggestions:
                s = suggestions[int(choice) - 1]
                actors = _resolve_actors(" ".join(s.get("affected_actors", [])), snapshot)
                id_to_name = {aid: a.name for aid, a in snapshot.actors.items()}
                names = [id_to_name.get(a, a) for a in actors]
                print(f'\n  Injecting: "{s["description"]}"')
                print(f"  Affects:   {', '.join(names)}\n")
                return [TriggerEvent(description=s["description"], affected_actors=actors)]

            valid = "1/2/3, M, Enter, or Q" if suggestions else "M, Enter, or Q"
            print(f"  Please enter {valid}.")

    return _intervene
