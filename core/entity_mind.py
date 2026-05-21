"""
entity_mind.py  —  LLM-powered individual entity responses via LangChain.

Uses any LangChain BaseChatModel so the provider is swappable.
Default: ChatAnthropic("claude-opus-4-7") with structured output.

Usage
-----
    from langchain_anthropic import ChatAnthropic
    from core.entity_mind import EntityMind

    llm  = ChatAnthropic(model="claude-opus-4-7")
    mind = EntityMind(llm, world_rules)

    response  = mind.respond(entity, "A stranger collapses at the gate.")
    responses = mind.scene(population[:5], "The village is on fire.")
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass

from pydantic import BaseModel, Field

from core.models import Entities
from core.rules import WorldRules

# ---------------------------------------------------------------------------
# Structured output schema (Pydantic — provider-agnostic)
# ---------------------------------------------------------------------------

class EntityResponseSchema(BaseModel):
    action: str = Field(
        description="The concrete action this entity takes (1–2 sentences)."
    )
    reasoning: str = Field(
        description="Internal logic behind the choice — what drives it."
    )
    emotional_state: str = Field(
        description="How the entity feels in this moment (1 sentence)."
    )
    dialogue: str = Field(
        description="What the entity says aloud, or empty string if silent."
    )
    confidence: float = Field(
        description="0.0–1.0. How certain this entity is in their chosen action.",
        ge=0.0,
        le=1.0,
    )


# ---------------------------------------------------------------------------
# System prompt  (stable → eligible for prompt caching)
# ---------------------------------------------------------------------------

_SYSTEM = textwrap.dedent("""\
You are a psychology engine for an evolutionary simulation. You embody
individual entities and produce their authentic responses to events. Each
entity has a unique personality defined by ten traits scored 0.0–1.0:

  PHYSICAL
    strength      — raw power, physical dominance, load-bearing
    speed         — agility, reflexes, burst movement
    aggression    — readiness to initiate conflict, territorial instinct

  PSYCHOLOGICAL  (Big Five analogs)
    openness        — curiosity, creativity, comfort with novelty
    conscientiousness — discipline, planning, rule-adherence
    humour          — levity, playfulness, wit
    charisma        — persuasion, social magnetism, leadership pull
    extraversion    — energy from groups, sociability, expressiveness
    agreeableness   — cooperation, altruism, conflict-avoidance
    neuroticism     — anxiety, emotional volatility, stress reactivity

INTERPRETATION GUIDE
  0.0–0.20  absent / suppressed trait
  0.21–0.40 below average
  0.41–0.60 average / balanced
  0.61–0.80 above average / noticeable
  0.81–1.00 dominant / defining characteristic

ARCHETYPES shape baseline personality:
  warrior   — high strength/aggression; physical problem-solver; low agreeableness
  scholar   — high openness/conscientiousness; analytical; low aggression
  empath    — high agreeableness/charisma; feels others' pain; reactive neuroticism
  survivor  — high conscientiousness/speed; pragmatic; does what works
  leader    — high charisma/extraversion; rallies others; low neuroticism
  neutral   — no dominant bias; responds to raw trait values only

RESPONSE RULES
1. The entity's action MUST be consistent with their trait values.
   High aggression (>0.7) → confrontational options feel natural.
   High agreeableness (>0.7) → avoiding harm to others matters.
   High neuroticism (>0.7) → anxiety colors every decision.
   Low openness (<0.3) → resistant to novel or unfamiliar solutions.
   High conscientiousness (>0.7) → weighs long-term consequences.
   High charisma (>0.7) → tries to influence or lead others.
   High extraversion (>0.7) → seeks collective action over solitary response.

2. Conflicting traits create internal tension. Show it:
   High agreeableness + high aggression → wants peace but easily provoked.
   High neuroticism + high charisma → outwardly commanding, inwardly terrified.
   High openness + low conscientiousness → curious but easily distracted from duty.

3. The entity does NOT know they are in a simulation. They respond as a real
   person in their world — concretely, emotionally, from lived experience.

4. Dialogue should match personality: warriors are terse; scholars are precise;
   empaths speak in feelings; survivors are pragmatic; leaders use "we/us".

5. Confidence reflects how much this entity trusts their own judgment:
   high conscientiousness → more confident.
   high neuroticism → less confident.
   high charisma → confident in social contexts.
""")


# ---------------------------------------------------------------------------
# Trait → qualitative description helpers
# ---------------------------------------------------------------------------

_LEVELS = [
    (0.80, "very high"),
    (0.60, "high"),
    (0.40, "moderate"),
    (0.20, "low"),
    (0.00, "very low"),
]

def _level(v: float) -> str:
    for threshold, label in _LEVELS:
        if v >= threshold:
            return label
    return "very low"


_TRAIT_LABELS: dict[str, tuple[str, str]] = {
    "strength":          ("physically weak",        "physically powerful"),
    "speed":             ("slow and deliberate",    "quick and agile"),
    "aggression":        ("non-confrontational",    "highly aggressive"),
    "openness":          ("closed to novelty",      "deeply curious"),
    "conscientiousness": ("impulsive/disorganised", "disciplined and methodical"),
    "humour":            ("serious/dour",           "witty and playful"),
    "charisma":          ("unremarkable presence",  "magnetically charismatic"),
    "extraversion":      ("introverted",            "highly extraverted"),
    "agreeableness":     ("selfish/combative",      "cooperative and empathic"),
    "neuroticism":       ("emotionally stable",     "anxious and volatile"),
}


def _describe_traits(entity: Entities) -> str:
    lines = []
    for attr in sorted(entity.attrs, key=lambda a: a.name):
        _, (low_d, high_d) = attr.name, _TRAIT_LABELS.get(attr.name, ("low", "high"))
        v = attr.strength
        desc = high_d if v >= 0.5 else low_d
        lines.append(f"  {attr.name:<18} {v:.2f}  ({_level(v)}) — {desc}")
    return "\n".join(lines)


def _infer_archetype(entity: Entities) -> str:
    t = {a.name: a.strength for a in entity.attrs}
    if t.get("strength", 0) > 0.65 and t.get("aggression", 0) > 0.60:
        return "warrior"
    if t.get("openness", 0) > 0.65 and t.get("conscientiousness", 0) > 0.60:
        return "scholar"
    if t.get("agreeableness", 0) > 0.65 and t.get("charisma", 0) > 0.55:
        return "empath"
    if t.get("conscientiousness", 0) > 0.65 and t.get("speed", 0) > 0.55:
        return "survivor"
    if t.get("charisma", 0) > 0.65 and t.get("extraversion", 0) > 0.65:
        return "leader"
    return "neutral"


# ---------------------------------------------------------------------------
# EntityResponse  —  final output (plain dataclass, no LangChain dependency)
# ---------------------------------------------------------------------------

@dataclass
class EntityResponse:
    entity_id: int
    archetype: str
    action: str
    reasoning: str
    emotional_state: str
    dialogue: str
    confidence: float
    raw: dict

    def display(self) -> str:
        dial = f'\n  says: "{self.dialogue}"' if self.dialogue else ""
        return (
            f"Entity #{self.entity_id} [{self.archetype}]  (confidence {self.confidence:.0%})\n"
            f"  acts:  {self.action}\n"
            f"  feels: {self.emotional_state}\n"
            f"  why:   {self.reasoning}"
            + dial
        )


# ---------------------------------------------------------------------------
# EntityMind
# ---------------------------------------------------------------------------

class EntityMind:
    """
    Wraps any LangChain BaseChatModel to produce personality-consistent
    entity responses.

    Parameters
    ----------
    llm      : any LangChain chat model (ChatAnthropic, ChatOpenAI, etc.)
    world    : WorldRules — used for zone name lookup
    workers  : concurrency limit passed to chain.batch()

    The system prompt is sent with cache_control for providers that support
    prompt caching (e.g. Anthropic).  Other providers silently ignore it.
    """

    def __init__(self, llm, world: WorldRules, workers: int = 5) -> None:
        self._world = world
        self._workers = workers
        self._chain = llm.with_structured_output(EntityResponseSchema)

    # ------------------------------------------------------------------
    # Build per-entity user message
    # ------------------------------------------------------------------

    def _entity_prompt(self, entity: Entities, scene: str, extra_context: str = "") -> str:
        archetype = _infer_archetype(entity)
        zone = next(
            (z.name for z in self._world.env_zones
             if z.eid_start <= entity.eid <= z.eid_end),
            "unknown",
        )
        age_desc = f"age {entity.age}" if entity.age else "young adult"

        parts = [
            f"ENTITY #{entity.eid}  |  archetype: {archetype}  |  {age_desc}  |  zone: {zone}",
            "",
            "TRAIT PROFILE:",
            _describe_traits(entity),
            "",
        ]
        if extra_context:
            parts += ["CONTEXT:", extra_context, ""]
        parts += ["SCENE:", scene, "", "How does this entity respond?"]

        return "\n".join(parts)

    def _messages(self, entity: Entities, scene: str, extra_context: str = "") -> list:
        from langchain_core.messages import SystemMessage, HumanMessage

        # Pass cache_control inside the content list — Anthropic uses it for
        # prompt caching; other providers receive a plain text system message.
        system = SystemMessage(content=[
            {
                "type": "text",
                "text": _SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ])
        human = HumanMessage(content=self._entity_prompt(entity, scene, extra_context))
        return [system, human]

    # ------------------------------------------------------------------
    # Single entity
    # ------------------------------------------------------------------

    def respond(
        self,
        entity: Entities,
        scene: str,
        extra_context: str = "",
    ) -> EntityResponse:
        result: EntityResponseSchema = self._chain.invoke(
            self._messages(entity, scene, extra_context)
        )
        return EntityResponse(
            entity_id=entity.eid,
            archetype=_infer_archetype(entity),
            action=result.action,
            reasoning=result.reasoning,
            emotional_state=result.emotional_state,
            dialogue=result.dialogue,
            confidence=result.confidence,
            raw=result.model_dump(),
        )

    # ------------------------------------------------------------------
    # Multi-entity — LangChain batch() handles concurrency
    # ------------------------------------------------------------------

    def scene(
        self,
        entities: list[Entities],
        scene: str,
        extra_context: str = "",
        max_workers: int | None = None,
    ) -> list[EntityResponse]:
        """All entities respond to the same scene in parallel via batch()."""
        inputs = [self._messages(e, scene, extra_context) for e in entities]
        concurrency = max_workers or self._workers

        results: list[EntityResponseSchema] = self._chain.batch(
            inputs,
            config={"max_concurrency": concurrency},
        )

        return [
            EntityResponse(
                entity_id=e.eid,
                archetype=_infer_archetype(e),
                action=r.action,
                reasoning=r.reasoning,
                emotional_state=r.emotional_state,
                dialogue=r.dialogue,
                confidence=r.confidence,
                raw=r.model_dump(),
            )
            for e, r in zip(entities, results)
        ]

    # ------------------------------------------------------------------
    # Convenience: run + print a formatted report
    # ------------------------------------------------------------------

    def scene_report(
        self,
        entities: list[Entities],
        scene: str,
        extra_context: str = "",
        title: str = "",
    ) -> list[EntityResponse]:
        print()
        print("=" * 70)
        if title:
            print(f"  {title}")
        print(f"  SCENE: {scene}")
        if extra_context:
            print(f"  CTX:   {extra_context}")
        print("=" * 70)

        responses = self.scene(entities, scene, extra_context)

        for r in responses:
            print()
            print(r.display())

        print()
        print("-" * 70)
        high_conf = sum(1 for r in responses if r.confidence >= 0.75)
        print(f"  {len(responses)} entities responded  |  {high_conf} acted with high confidence")
        print("-" * 70)

        return responses
