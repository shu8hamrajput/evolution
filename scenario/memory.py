"""
scenario/memory.py  —  Actor memory system.

Two memory types:
  Normal      — weight starts at 1.0, decays ×DECAY_RATE each generation,
                pruned when weight falls below PRUNE_THRESHOLD.
  Existential — weight stays at 1.0 forever; never pruned.
                Triggered by relationship ruptures (→ hostile/vassal) or
                alliance formation (→ ally), or action keywords that signal
                a civilisation-level event (defeat, conquest, betrayal, etc.).

Public API
----------
  classify_existential(event)            → bool
  extract_memories(events, actor_id, generation) → list[MemoryEntry]
  decay_memories(memories)               → list[MemoryEntry]
  merge_memories(existing, new_memories) → list[MemoryEntry]
  format_memories_for_prompt(memories, current_gen) → str
"""
from __future__ import annotations

from scenario.models import CausalEvent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DECAY_RATE       = 0.75   # weight multiplier applied each generation to normal memories
PRUNE_THRESHOLD  = 0.10   # normal memories below this weight are discarded
MAX_STORED       = 12     # max memories kept per actor (oldest/weakest pruned first)
MAX_PROMPT       = 8      # max memories shown in the decision prompt

# Relationship values that constitute an existential shift
_EXISTENTIAL_RELATIONSHIPS: frozenset[str] = frozenset({
    "hostile", "ally", "vassal",
})

# Action / reasoning keywords that classify an event as existential
_EXISTENTIAL_KEYWORDS: frozenset[str] = frozenset({
    "defeated",  "defeat",   "conquered",  "conquest",
    "fell",      "fallen",   "collapsed",  "collapse",
    "surrendered","surrender","annihilated","annihilation",
    "destroyed", "destruction","occupied",  "occupation",
    "invaded",   "invasion", "seized",     "betrayed",
    "betrayal",  "subjugated","subjugation","obliterated",
    "genocide",  "massacre", "extinction", "eradicated",
    "lost territory", "capitulated",
})


# ---------------------------------------------------------------------------
# Existential classifier
# ---------------------------------------------------------------------------

def classify_existential(event: CausalEvent) -> bool:
    """
    Return True if this event constitutes an existential memory.

    Criteria (any one is sufficient):
      1. A relationship changes to a high-stakes value (hostile/ally/vassal)
      2. The action or effects contain civilisation-level keywords
    """
    # Relationship rupture or major alliance
    if any(rel in _EXISTENTIAL_RELATIONSHIPS for rel in event.relationship_changes.values()):
        return True

    # Keyword scan across action + reasoning + effects
    corpus = " ".join([
        event.action.lower(),
        event.reasoning.lower(),
        " ".join(e.lower() for e in event.immediate_effects),
    ])
    return any(kw in corpus for kw in _EXISTENTIAL_KEYWORDS)


# ---------------------------------------------------------------------------
# Extract memories from a generation's events
# ---------------------------------------------------------------------------

def extract_memories(
    events:     list[CausalEvent],
    actor_id:   str,
    generation: int,
) -> list["MemoryEntry"]:
    """
    Scan a generation's events and return new MemoryEntry objects for actor_id.

    An actor earns a memory if they:
      - Acted in the event (role = "actor")
      - Were listed as affected (role = "affected")

    Root trigger events (cause_id is None) are skipped — they are world
    conditions, not actions the actor took or experienced personally.
    """
    from scenario.models import MemoryEntry

    memories: list[MemoryEntry] = []
    seen_event_ids: set[str] = set()

    for event in events:
        if event.cause_id is None:   # skip scenario triggers
            continue
        if event.id in seen_event_ids:
            continue

        role: str | None = None
        if actor_id in event.actors:
            role = "actor"
        elif actor_id in event.affected_actors:
            role = "affected"

        if role is None:
            continue

        seen_event_ids.add(event.id)
        memories.append(MemoryEntry(
            event_id       = event.id,
            generation     = generation,
            action         = event.action,
            actor_role     = role,
            effects        = event.immediate_effects[:3],
            is_existential = classify_existential(event),
            weight         = 1.0,
        ))

    return memories


# ---------------------------------------------------------------------------
# Decay
# ---------------------------------------------------------------------------

def decay_memories(memories: list["MemoryEntry"]) -> list["MemoryEntry"]:
    """
    Apply one generation of decay to all non-existential memories.
    Prunes normal memories whose weight has fallen below PRUNE_THRESHOLD.
    Existential memories pass through unchanged.
    """
    result: list[MemoryEntry] = []
    for m in memories:
        if m.is_existential:
            result.append(m)
        else:
            new_weight = round(m.weight * DECAY_RATE, 4)
            if new_weight >= PRUNE_THRESHOLD:
                result.append(m.model_copy(update={"weight": new_weight}))
    return result


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def merge_memories(
    existing:     list["MemoryEntry"],
    new_memories: list["MemoryEntry"],
) -> list["MemoryEntry"]:
    """
    Combine decayed existing memories with newly extracted ones.
    Deduplicates by event_id.
    Trims to MAX_STORED, keeping existential memories first, then by weight.
    """
    existing_ids = {m.event_id for m in existing}
    combined = existing + [m for m in new_memories if m.event_id not in existing_ids]

    # Sort: existential first, then by weight descending, then generation descending
    combined.sort(key=lambda m: (not m.is_existential, -m.weight, -m.generation))
    return combined[:MAX_STORED]


# ---------------------------------------------------------------------------
# Format for LLM prompt
# ---------------------------------------------------------------------------

def format_memories_for_prompt(
    memories:    list["MemoryEntry"],
    current_gen: int,
) -> str:
    """
    Return a compact memory block to inject into the decision prompt.
    Shows at most MAX_PROMPT entries, existential memories always included.
    Returns empty string if there are no memories.
    """
    if not memories:
        return ""

    # Existential memories always shown; fill remaining slots by weight
    existential = [m for m in memories if m.is_existential]
    normal      = sorted(
        [m for m in memories if not m.is_existential],
        key=lambda m: (-m.weight, -m.generation),
    )

    shown = existential + normal
    shown = shown[:MAX_PROMPT]

    lines = ["MEMORY  (your history — ★ = permanent, strength = how vivid):"]
    for m in shown:
        age_desc = (
            "this generation" if m.generation == current_gen
            else f"{current_gen - m.generation} generation(s) ago"
        )
        if m.is_existential:
            tag = "★ PERMANENT"
        else:
            tag = f"strength {m.weight:.2f}"

        role_tag = "you acted" if m.actor_role == "actor" else "you were affected"
        lines.append(f"\n  [{age_desc}  {tag}  {role_tag}]")
        lines.append(f"  {m.action}")
        for eff in m.effects:
            lines.append(f"    → {eff}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Re-export MemoryEntry here so callers can import from one place
# ---------------------------------------------------------------------------

from scenario.models import MemoryEntry  # noqa: E402  (circular-safe: models imports nothing from memory)
