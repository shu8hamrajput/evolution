"""
summary.py  —  LLM-powered generation and final-run summaries.
"""
from __future__ import annotations
import textwrap
import anthropic

from scenario.models import CausalEvent, WorldSnapshot, Scenario, MODEL

_SUMMARY_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["headline", "narrative", "key_shifts", "world_state"],
    "properties": {
        "headline": {
            "type": "string",
            "description": "One punchy headline summarising this generation.",
        },
        "narrative": {
            "type": "string",
            "description": (
                "3–5 paragraph historian-style narrative of what happened this generation, "
                "tracing the cause-effect chain from trigger through cascade."
            ),
        },
        "key_shifts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "3–5 bullet points: the most important changes this generation.",
        },
        "world_state": {
            "type": "string",
            "description": "One paragraph: what the world looks like at end of this generation.",
        },
    },
}


def _format_event_tree(events: list[CausalEvent]) -> str:
    """Render the causal chain as an indented tree string."""
    lines: list[str] = []

    def _render(event: CausalEvent) -> None:
        indent = "  " * event.cascade_depth
        actor_names = ", ".join(event.actors) if event.actors else "—"
        lines.append(f"{indent}[depth {event.cascade_depth}] ({actor_names})")
        lines.append(f"{indent}  ACTION:    {event.action}")
        if event.reasoning and event.cascade_depth > 0:
            lines.append(f"{indent}  REASONING: {event.reasoning}")
        for eff in event.immediate_effects:
            lines.append(f"{indent}  EFFECT:    {eff}")
        children = [e for e in events if e.cause_id == event.id]
        for child in sorted(children, key=lambda e: e.cascade_depth):
            _render(child)

    roots = [e for e in events if e.cause_id is None]
    for root in roots:
        _render(root)

    return "\n".join(lines)


def _format_actor_states(snapshot: WorldSnapshot) -> str:
    lines: list[str] = []
    for actor in snapshot.actors.values():
        lines.append(f"{actor.name} ({actor.type.value})")
        rels = ", ".join(f"{k}={v}" for k, v in actor.relationships.items())
        lines.append(f"  relationships: {rels}")
        caps = ", ".join(f"{k}={v:.2f}" for k, v in sorted(actor.capabilities.items()))
        lines.append(f"  capabilities:  {caps}")
        if actor.state:
            for k, v in actor.state.items():
                lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def generate_generation_summary(
    snapshot: WorldSnapshot,
    scenario: Scenario,
    client: anthropic.Anthropic,
) -> str:
    """Return a narrative summary string for one completed generation."""
    event_tree = _format_event_tree(snapshot.events)
    actor_states = _format_actor_states(snapshot)

    prompt = textwrap.dedent(f"""\
        Scenario: {scenario.name}
        Generation {snapshot.generation} ({scenario.generation_unit} {snapshot.generation})

        CAUSAL EVENT CHAIN:
        {event_tree}

        ACTOR STATES AT END OF GENERATION:
        {actor_states}

        Write a generation summary as a historian would — tracing the precise
        cause-effect chain that unfolded. Be specific: name actors, cite their
        reasoning, show how each event caused the next.
        Call write_summary with your summary.
    """)

    response = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
        tools=[
            {
                "name": "write_summary",
                "description": "Write the generation summary.",
                "input_schema": _SUMMARY_SCHEMA,
            }
        ],
        tool_choice={"type": "tool", "name": "write_summary"},
    )

    tool_use = next(b for b in response.content if b.type == "tool_use")
    data = tool_use.input

    parts = [
        f"── Generation {snapshot.generation}: {data['headline']} ──",
        "",
        data["narrative"],
        "",
        "KEY SHIFTS:",
    ]
    for shift in data["key_shifts"]:
        parts.append(f"  • {shift}")
    parts += ["", "WORLD AT END OF GENERATION:", data["world_state"]]

    return "\n".join(parts)


def generate_final_summary(
    snapshots: list[WorldSnapshot],
    scenario: Scenario,
    client: anthropic.Anthropic,
) -> str:
    """Return a cross-generation summary after the full run."""
    gen_summaries = "\n\n---\n\n".join(
        f"GENERATION {s.generation}:\n{s.narrative}" for s in snapshots if s.narrative
    )

    final_actors = _format_actor_states(snapshots[-1])

    prompt = textwrap.dedent(f"""\
        Scenario: {scenario.name}
        Premise: {scenario.description}
        Total generations simulated: {len(snapshots) - 1}
        Generation unit: {scenario.generation_unit}

        GENERATION-BY-GENERATION SUMMARIES:
        {gen_summaries}

        FINAL ACTOR STATES:
        {final_actors}

        Write a comprehensive final report answering: How does this world look
        after {len(snapshots) - 1} {scenario.generation_unit}s? What are the
        most surprising long-term consequences? Which actor's personality drove
        the most pivotal decisions? What would have changed if one key decision
        had been different?

        Call write_summary with your report.
    """)

    response = client.messages.create(
        model=MODEL,
        max_tokens=2500,
        messages=[{"role": "user", "content": prompt}],
        tools=[
            {
                "name": "write_summary",
                "description": "Write the final multi-generation report.",
                "input_schema": _SUMMARY_SCHEMA,
            }
        ],
        tool_choice={"type": "tool", "name": "write_summary"},
    )

    tool_use = next(b for b in response.content if b.type == "tool_use")
    data = tool_use.input

    sep = "═" * 70
    parts = [
        sep,
        f"  FINAL REPORT: {data['headline']}",
        sep,
        "",
        data["narrative"],
        "",
        "KEY LONG-TERM SHIFTS:",
    ]
    for shift in data["key_shifts"]:
        parts.append(f"  • {shift}")
    parts += ["", "THE WORLD AT THE END:", data["world_state"], sep]

    return "\n".join(parts)
