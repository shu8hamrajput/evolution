from __future__ import annotations
import statistics
from dataclasses import dataclass, field
from core.models import Entities
from core.social import Ancestry


@dataclass
class LineageTracker:
    """
    Tracks which founding ancestors each living entity descends from.

    Founders are the initial population (parent_eids == (0,0)).
    Their EIDs never appear as keys in `ancestry`, only as values.

    founders_of(eid) walks ancestry recursively and returns the frozenset of
    founding EIDs reachable from `eid`. Results are cached since ancestry
    entries are append-only and never modified.
    """

    founders: frozenset[int]          # EIDs of the initial population
    ancestry: Ancestry                # shared reference to SocialStructure.ancestry

    # per-tick snapshot: [{founder_eid: descendant_count_in_that_generation}, ...]
    history: list[dict[int, int]] = field(default_factory=list)

    _cache: dict[int, frozenset[int]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Core ancestry traversal
    # ------------------------------------------------------------------

    def founders_of(self, eid: int) -> frozenset[int]:
        """Frozenset of founding ancestor EIDs reachable from `eid`."""
        cached = self._cache.get(eid)
        if cached is not None:
            return cached

        if eid in self.founders:
            result: frozenset[int] = frozenset({eid})
        elif eid not in self.ancestry:
            result = frozenset()          # no traceable ancestry
        else:
            p1, p2 = self.ancestry[eid]
            result = self.founders_of(p1) | self.founders_of(p2)

        self._cache[eid] = result
        return result

    # ------------------------------------------------------------------
    # Per-tick recording
    # ------------------------------------------------------------------

    def snapshot(self, population: list[Entities]) -> dict[int, int]:
        """Record {founder_eid: descendant_count} for this generation."""
        counts: dict[int, int] = {}
        for entity in population:
            for f in self.founders_of(entity.eid):
                counts[f] = counts.get(f, 0) + 1
        self.history.append(counts)
        return counts

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def genetic_diversity(self, population: list[Entities]) -> float:
        """Mean number of distinct founding ancestors per living entity."""
        if not population:
            return 0.0
        per_entity = [len(self.founders_of(e.eid)) for e in population]
        return statistics.mean(per_entity)

    def top_lineages(self, n: int = 5) -> list[tuple[int, int]]:
        """Top N (founder_eid, descendant_count) in the latest snapshot."""
        if not self.history:
            return []
        return sorted(self.history[-1].items(), key=lambda x: x[1], reverse=True)[:n]

    def extinct_count(self) -> int:
        """Number of founders with 0 living descendants right now."""
        if not self.history:
            return 0
        current = self.history[-1]
        return sum(1 for f in self.founders if current.get(f, 0) == 0)

    def lineage_trajectory(self, founder_eid: int) -> list[int]:
        """Descendant counts per generation for `founder_eid`."""
        return [h.get(founder_eid, 0) for h in self.history]

    def lineage_bottleneck(self, founder_eid: int) -> tuple[int, int]:
        """(generation_index, count) when this lineage hit its all-time minimum."""
        traj = self.lineage_trajectory(founder_eid)
        if not traj:
            return 0, 0
        min_count = min(traj)
        min_gen   = traj.index(min_count)
        return min_gen, min_count

    def lineage_peak(self, founder_eid: int) -> tuple[int, int]:
        """(generation_index, count) when this lineage peaked."""
        traj = self.lineage_trajectory(founder_eid)
        if not traj:
            return 0, 0
        max_count = max(traj)
        max_gen   = traj.index(max_count)
        return max_gen, max_count

    def dominant_founder(self) -> int | None:
        """EID of the founder with the most descendants right now."""
        top = self.top_lineages(1)
        return top[0][0] if top else None

    def summary(
        self,
        generation_labels: list[str] | None = None,
        top_n: int = 5,
    ) -> str:
        """
        Human-readable multi-line summary of the lineage landscape.
        `generation_labels` optionally names each generation in history.
        """
        if not self.history:
            return "  No lineage data recorded yet."

        current      = self.history[-1]
        alive        = sum(current.values())
        extinct      = self.extinct_count()
        active       = len(self.founders) - extinct
        top          = self.top_lineages(top_n)
        diversity    = (
            statistics.mean(len(h) for h in [current] if h)
            if current else 0.0
        )

        lines = [
            f"  Founders         : {len(self.founders)}  |  "
            f"Active: {active}  |  Extinct: {extinct}",
            f"  Living entities  : {alive}",
        ]

        lines.append(f"\n  Top {top_n} lineages by descendant count:")
        lines.append(f"  {'Founder EID':>12}  {'Descendants':>12}  {'Coverage':>9}  "
                     f"{'Peak gen':>9}  {'Low gen':>9}")
        lines.append("  " + "-" * 58)
        for feid, count in top:
            pct        = 100.0 * count / alive if alive else 0.0
            peak_g, pk = self.lineage_peak(feid)
            low_g,  lo = self.lineage_bottleneck(feid)
            pg_label   = generation_labels[peak_g] if generation_labels else str(peak_g)
            lg_label   = generation_labels[low_g]  if generation_labels else str(low_g)
            lines.append(
                f"  {feid:>12}  {count:>12}  {pct:>8.1f}%  "
                f"{pg_label:>9}  {lg_label:>9}"
            )

        return "\n".join(lines)
