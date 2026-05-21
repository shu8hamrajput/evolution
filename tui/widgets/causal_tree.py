"""
tui/widgets/causal_tree.py  —  Live causal event tree widget.

Uses Textual's built-in Tree widget. Events are added as they arrive
from the simulation worker. Clicking a node fires CausalTreeWidget.NodeSelected
which the parent screen uses to update the inspector panel.
"""
from __future__ import annotations
import textwrap

from textual.app import ComposeResult
from textual.widgets import Tree
from textual.widgets.tree import TreeNode

from scenario.models import CausalEvent


class CausalTreeWidget(Tree):
    """
    Collapsible causal event tree.

    Each node stores a CausalEvent in node.data.
    The parent screen listens for Tree.NodeSelected to drive the inspector.
    """

    DEFAULT_CSS = """
    CausalTreeWidget {
        border: solid $accent;
        padding: 0 1;
        scrollbar-size: 1 1;
    }
    """

    # depth → colour for node labels
    _DEPTH_COLORS = ["bold white", "cyan", "yellow", "green", "magenta"]

    def __init__(self, **kwargs) -> None:
        super().__init__("Causal Chain", **kwargs)
        self._event_nodes: dict[str, TreeNode] = {}   # event_id → tree node
        self.root.expand()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_event(self, event: CausalEvent, actor_name: str | None = None) -> None:
        """Add a new event node to the tree (called from the message handler)."""
        color = self._DEPTH_COLORS[min(event.cascade_depth, len(self._DEPTH_COLORS) - 1)]
        short = textwrap.shorten(event.action, width=52, placeholder="…")

        if event.cause_id is None:
            label = f"[{color}][TRIGGER][/{color}] {short}"
            node = self.root.add(label, data=event, expand=True)
        else:
            parent = self._event_nodes.get(event.cause_id)
            if parent is None:
                parent = self.root
            depth_tag = f"[{color}][{event.cascade_depth}][/{color}]"
            actor_tag = f" [dim]({actor_name})[/dim]" if actor_name else ""
            label = f"{depth_tag}{actor_tag} {short}"
            node = parent.add(label, data=event, expand=True)

        self._event_nodes[event.id] = node

    def clear_tree(self) -> None:
        """Remove all nodes (called between generations)."""
        self.root.remove_children()
        self._event_nodes.clear()
