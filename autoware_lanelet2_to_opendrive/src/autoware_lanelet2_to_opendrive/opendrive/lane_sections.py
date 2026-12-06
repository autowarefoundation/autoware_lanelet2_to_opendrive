"""OpenDRIVE lane section definitions."""

from dataclasses import dataclass, field
from typing import List, TYPE_CHECKING
import lxml.etree as ET

from .xml_utils import replace_subnormal

if TYPE_CHECKING:
    from ..lane import Lane
    from .lane_section import LaneSection


@dataclass
class Left:
    """Left lane section."""

    lanes: List["Lane"]

    def to_xml(self) -> ET.Element:
        """Convert to XML element."""
        elem = ET.Element("left")
        for lane in self.lanes:
            # Check if lane has to_xml method (supports both Lane types)
            if hasattr(lane, "to_xml"):
                elem.append(lane.to_xml())
        return elem


@dataclass
class Center:
    """Center lane section."""

    lanes: List["Lane"]

    def to_xml(self) -> ET.Element:
        """Convert to XML element."""
        elem = ET.Element("center")
        for lane in self.lanes:
            # Check if lane has to_xml method (supports both Lane types)
            if hasattr(lane, "to_xml"):
                elem.append(lane.to_xml())
        return elem


@dataclass
class Right:
    """Right lane section."""

    lanes: List["Lane"]

    def to_xml(self) -> ET.Element:
        """Convert to XML element."""
        elem = ET.Element("right")
        for lane in self.lanes:
            # Check if lane has to_xml method (supports both Lane types)
            if hasattr(lane, "to_xml"):
                elem.append(lane.to_xml())
        return elem


@dataclass
class LaneOffset:
    """One cubic piece of a road's ``<laneOffset>``: from ``s`` on, the
    lanes' centre (lane 0) lies ``a + b*ds + c*ds**2 + d*ds**3`` metres left
    of the reference line."""

    s: float
    a: float
    b: float
    c: float
    d: float

    def to_xml(self) -> ET.Element:
        """Convert to XML element."""
        elem = ET.Element("laneOffset")
        for attr in ("s", "a", "b", "c", "d"):
            elem.set(attr, str(replace_subnormal(getattr(self, attr))))
        return elem


@dataclass
class Lanes:
    """Lanes container."""

    lane_sections: List["LaneSection"]
    lane_offsets: List[LaneOffset] = field(default_factory=list)

    def lane_offset_at(self, s: float) -> float:
        """The lanes' offset left of the reference line at *s* (0 without
        a ``<laneOffset>``)."""
        value = 0.0
        for piece in self.lane_offsets:
            if piece.s > s:
                break
            ds = s - piece.s
            value = piece.a + piece.b * ds + piece.c * ds * ds + piece.d * ds**3
        return value

    def to_xml(self) -> ET.Element:
        """Convert to XML element."""
        elem = ET.Element("lanes")
        for lane_offset in self.lane_offsets:
            elem.append(lane_offset.to_xml())
        for lane_section in self.lane_sections:
            elem.append(lane_section.to_xml())
        return elem
