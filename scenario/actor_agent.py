"""
actor_agent.py  —  LLM-powered decision engine for named actors.

Each call gives the actor their personality + current world state (cached),
then asks what they do in response to a specific event (variable).

Prompt caching strategy:
  - System prompt: actor trait system docs (stable, ~1500 tokens → cached)
  - User block 0: world context string (stable within a generation → cached)
  - User block 1: event-specific prompt (variable → not cached)

This means once a generation's world context warms the cache, all subsequent
actor decisions in that generation reuse it (~80% token savings).
"""
from __future__ import annotations
import textwrap
import uuid
import anthropic

from scenario.models import Actor, CausalEvent, WorldSnapshot, MODEL
from scenario.memory import format_memories_for_prompt

# ---------------------------------------------------------------------------
# Tool schemas (kept here — only used by this module)
# ---------------------------------------------------------------------------

_DECISION_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "reasoning", "immediate_effects", "affected_actors"],
    "properties": {
        "action": {
            "type": "string",
            "description": "The concrete action this actor takes (1–2 sentences).",
        },
        "reasoning": {
            "type": "string",
            "description": (
                "Internal logic — why this actor made this choice, "
                "grounded in their personality traits, values, and biases."
            ),
        },
        "immediate_effects": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Concrete, specific changes to world state caused by this action.",
        },
        "affected_actors": {
            "type": "array",
            "items": {"type": "string"},
            "description": "IDs of actors who must respond to this action next.",
        },
        "relationship_changes": {
            "type": "object",
            "description": "actor_id -> new relationship type ('ally','rival','neutral','hostile','vassal')",
            "additionalProperties": {"type": "string"},
        },
    },
}

_DRIFT_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["trait_deltas", "reason"],
    "properties": {
        "trait_deltas": {
            "type": "object",
            "description": "trait_name -> delta (-0.08 to +0.08)",
            "additionalProperties": {"type": "number"},
        },
        "reason": {
            "type": "string",
            "description": "Brief explanation of the personality shift.",
        },
    },
}

# ---------------------------------------------------------------------------
# System prompt  (large + stable → eligible for prompt caching)
# ---------------------------------------------------------------------------

_SYSTEM = textwrap.dedent("""\
You are a scenario simulation engine. You embody named actors — people,
nations, factions, species — and produce their authentic decisions in response
to events. Every decision must be grounded in the actor's personality.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE TEN PERSONALITY TRAITS (all scored 0.0–1.0)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Physical disposition
  strength        0.0 = passive, 1.0 = forceful physical presence
  speed           0.0 = slow/deliberate, 1.0 = rapid response, agile
  aggression      0.0 = avoids confrontation, 1.0 = initiates conflict

Psychological (Big Five analogs)
  openness        0.0 = tradition-bound, 1.0 = curious / innovative
  conscientiousness 0.0 = impulsive, 1.0 = disciplined / long-term planner
  humour          0.0 = grave, 1.0 = uses levity as social tool
  charisma        0.0 = insular, 1.0 = persuasion-first, rally others
  extraversion    0.0 = introspective / isolated, 1.0 = outward / coalition-builder
  agreeableness   0.0 = zero-sum / exploitative, 1.0 = cooperative / empathic
  neuroticism     0.0 = stable / rational, 1.0 = reactive / driven by fear/pride

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TRAITS DRIVE DECISIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

High aggression (>0.7) + low agreeableness (<0.3):
  → Seizes opportunities by force; interprets ambiguity as threat; escalates.

High charisma (>0.7) + high extraversion (>0.65):
  → Seeks alliances before acting alone; frames actions in terms of mutual gain.

High conscientiousness (>0.7) + low neuroticism (<0.3):
  → Plans several moves ahead; avoids emotional escalation; honors agreements.

High neuroticism (>0.7) + high aggression (>0.6):
  → Overreacts to perceived slights; pride drives escalation beyond rational interest.

High openness (>0.7) + low conscientiousness (<0.4):
  → Pursues novel solutions but may over-extend; breaks conventions when convenient.

Low agreeableness (<0.3) + low openness (<0.35):
  → Rigid, exploitative; sees cooperation as weakness; resists compromise.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DECISION RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. The actor does NOT know they are in a simulation. They respond as a real
   entity with history, pride, fear, ambition.

2. Actions must be SPECIFIC and CONSEQUENTIAL — no vague hedging.
   Wrong: "The kingdom considers its options."
   Right: "The kingdom immediately mobilises its northern garrison and
           sends an ultimatum to the Republic."

3. Reasoning must cite trait values explicitly:
   "Given our high aggression (0.75) and zero-sum worldview, we interpret
   the Republic's expansion as a direct threat requiring immediate force."

4. Effects must be concrete — name capabilities, relationships, territories,
   resources that change, and by how much if possible.

5. affected_actors must be the actors most directly impacted by this decision
   — those who MUST respond, not all actors who observe it.

6. Conflicting traits create internal tension; show it:
   High agreeableness + high aggression → wants peace but easily provoked.
   High neuroticism + high charisma → publicly bold, privately fearful.
""")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trait_line(name: str, value: float) -> str:
    label = (
        "very low" if value < 0.20 else
        "low"      if value < 0.40 else
        "moderate" if value < 0.60 else
        "high"     if value < 0.80 else
        "very high"
    )
    bar = "█" * round(value * 10)
    return f"  {name:<18} {value:.2f}  [{label:<9}] {bar}"


def _format_actor(actor: Actor) -> str:
    lines = [
        f"NAME: {actor.name}  ({actor.type.value})",
        "",
        "TRAITS:",
    ]
    for name, val in sorted(actor.personality.traits.items()):
        lines.append(_trait_line(name, val))
    lines += [
        "",
        f"VALUES:         {', '.join(actor.personality.values)}",
        f"DECISION STYLE: {actor.personality.decision_style}",
        f"KNOWN BIASES:   {', '.join(actor.personality.known_biases)}",
        "",
        "CAPABILITIES:",
    ]
    for cap, val in sorted(actor.capabilities.items()):
        lines.append(f"  {cap:<16} {val:.2f}")
    lines += ["", "CURRENT RELATIONSHIPS:"]
    for other_id, rel in actor.relationships.items():
        lines.append(f"  → {other_id}: {rel}")
    return "\n".join(lines)


def _format_world_context(snapshot: WorldSnapshot, generation_unit: str) -> str:
    lines = [
        f"=== WORLD STATE  |  Generation {snapshot.generation}  ({generation_unit} {snapshot.generation}) ===",
        "",
        "ALL ACTORS:",
    ]
    for actor in snapshot.actors.values():
        lines.append("")
        lines.append(_format_actor(actor))
        if actor.state:
            lines.append("  STATE:")
            for k, v in actor.state.items():
                lines.append(f"    {k}: {v}")
    return "\n".join(lines)


def _format_event(event: CausalEvent) -> str:
    lines = [f"EVENT: {event.action}"]
    if event.reasoning:
        lines.append(f"CAUSE: {event.reasoning}")
    if event.immediate_effects:
        lines.append("EFFECTS SO FAR:")
        for e in event.immediate_effects:
            lines.append(f"  • {e}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ActorAgent
# ---------------------------------------------------------------------------

class ActorAgent:
    """
    Wraps the Anthropic client to produce structured actor decisions.

    Usage:
        agent = ActorAgent(client)
        event = agent.decide(actor, trigger_event, snapshot, generation_unit)
    """

    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client
        self._system = [
            {
                "type": "text",
                "text": _SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def decide(
        self,
        actor: Actor,
        trigger: CausalEvent,
        snapshot: WorldSnapshot,
        generation_unit: str = "generation",
    ) -> CausalEvent:
        world_ctx = _format_world_context(snapshot, generation_unit)
        event_ctx = _format_event(trigger)
        actor_ctx = _format_actor(actor)

        memory_ctx = format_memories_for_prompt(actor.memories, snapshot.generation)

        actor_block = (
            f"You are {actor.name}.\n\n"
            f"{actor_ctx}\n\n"
        )
        if memory_ctx:
            actor_block += f"{memory_ctx}\n\n"
        actor_block += (
            f"The following event has occurred and requires your response:\n\n"
            f"{event_ctx}\n\n"
            "Decide what you do. Your action must be consistent with your "
            "personality traits, values, current capabilities, and — critically — "
            "your memory of past events. Permanent memories shape your identity; "
            "fading memories influence but don't define you. "
            "Call the decide_action tool with your decision."
        )

        user_content = [
            {
                "type": "text",
                "text": world_ctx,
                "cache_control": {"type": "ephemeral"},  # cached across actor calls this generation
            },
            {
                "type": "text",
                "text": actor_block,
            },
        ]

        response = self._client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=self._system,
            messages=[{"role": "user", "content": user_content}],
            tools=[
                {
                    "name": "decide_action",
                    "description": "Record this actor's decision and its consequences.",
                    "input_schema": _DECISION_SCHEMA,
                }
            ],
            tool_choice={"type": "tool", "name": "decide_action"},
        )

        tool_use = next(b for b in response.content if b.type == "tool_use")
        data = tool_use.input

        # Filter affected_actors to only those that exist in the snapshot
        valid_ids = set(snapshot.actors)
        affected = [a for a in data.get("affected_actors", []) if a in valid_ids and a != actor.id]

        return CausalEvent(
            id=str(uuid.uuid4())[:8],
            generation=snapshot.generation,
            cause_id=trigger.id,
            actors=[actor.id],
            action=data["action"],
            reasoning=data["reasoning"],
            immediate_effects=data.get("immediate_effects", []),
            affected_actors=affected,
            relationship_changes=data.get("relationship_changes", {}),
            cascade_depth=trigger.cascade_depth + 1,
        )

    def evolve_personality(
        self,
        actor: Actor,
        events: list[CausalEvent],
        generation_unit: str = "generation",
    ) -> Actor:
        """
        Ask the LLM how this actor's personality has shifted based on
        the events they experienced this generation.
        """
        event_summary = "\n".join(
            f"  • [{e.cascade_depth}] {e.action}" for e in events
        )

        response = self._client.messages.create(
            model=MODEL,
            max_tokens=512,
            system=self._system,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Actor: {actor.name}\n\n"
                        f"{_format_actor(actor)}\n\n"
                        f"Events experienced this {generation_unit}:\n{event_summary}\n\n"
                        "How have these events slightly shifted this actor's personality? "
                        "Call apply_drift with small trait adjustments (max ±0.08 per trait). "
                        "Only adjust traits where the events would genuinely cause change."
                    ),
                }
            ],
            tools=[
                {
                    "name": "apply_drift",
                    "description": "Apply personality drift from lived experiences.",
                    "input_schema": _DRIFT_SCHEMA,
                }
            ],
            tool_choice={"type": "tool", "name": "apply_drift"},
        )

        tool_use = next(b for b in response.content if b.type == "tool_use")
        deltas: dict[str, float] = tool_use.input.get("trait_deltas", {})

        new_traits = {
            name: max(0.0, min(1.0, val + deltas.get(name, 0.0)))
            for name, val in actor.personality.traits.items()
        }
        new_personality = actor.personality.model_copy(update={"traits": new_traits})
        return actor.model_copy(update={"personality": new_personality})
