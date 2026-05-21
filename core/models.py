from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum


class AttrType(Enum):
    Psychological = "psychological"
    Physical = "physical"


@dataclass
class EntityAttr:
    name: str
    strength: float
    attr_type: AttrType

    def is_valid(self) -> bool:
        return 0.0 <= self.strength <= 1.0


@dataclass
class Entities:
    eid: int
    etype: str
    attrs: list[EntityAttr] = field(default_factory=list)
    age: int = 0
    max_age: int = 0          # set at birth by lifespan model; 0 = not yet assigned
    parent_eids: tuple[int, int] = (0, 0)   # (p1_eid, p2_eid); (0,0) = founding gen
    group_id: int = -1        # assigned by SocialStructure; -1 = ungrouped

    def add_attr(self, attr: EntityAttr) -> None:
        self.attrs.append(attr)

    def get_attrs_by_type(self, attr_type: AttrType) -> list[EntityAttr]:
        return [a for a in self.attrs if a.attr_type == attr_type]

    def total_strength(self) -> float:
        return sum(a.strength for a in self.attrs)


