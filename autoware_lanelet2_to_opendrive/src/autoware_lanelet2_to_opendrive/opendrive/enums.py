"""OpenDRIVE enum definitions."""

from enum import Enum
from typing import Optional


class LaneType(Enum):
    """Lane types according to OpenDRIVE standard."""

    NONE = "none"
    DRIVING = "driving"
    STOP = "stop"
    SHOULDER = "shoulder"
    BIKING = "biking"
    SIDEWALK = "sidewalk"
    BORDER = "border"
    RESTRICTED = "restricted"
    PARKING = "parking"
    BIDIRECTIONAL = "bidirectional"
    MEDIAN = "median"
    SPECIAL1 = "special1"
    SPECIAL2 = "special2"
    SPECIAL3 = "special3"
    ROADWORKS = "roadWorks"
    TRAM = "tram"
    RAIL = "rail"
    ENTRY = "entry"
    EXIT = "exit"
    OFF_RAMP = "offRamp"
    ON_RAMP = "onRamp"
    CONNECTING_RAMP = "connectingRamp"

    @classmethod
    def of_subtype(cls, subtype: Optional[str]) -> "LaneType":
        """The lane type of a lanelet with Lanelet2 ``subtype`` (``None``
        when it has none): driving unless it is a walkway, shoulder or
        bicycle lane."""
        if subtype in ("walkway", "pedestrian_lane"):
            return cls.SIDEWALK
        if subtype == "road_shoulder":
            return cls.SHOULDER
        if subtype == "bicycle_lane":
            return cls.BIKING
        return cls.DRIVING


class RoadMarkType(Enum):
    """Road mark types according to OpenDRIVE standard."""

    NONE = "none"
    SOLID = "solid"
    BROKEN = "broken"
    SOLID_SOLID = "solid_solid"
    SOLID_BROKEN = "solid_broken"
    BROKEN_SOLID = "broken_solid"
    BROKEN_BROKEN = "broken_broken"
    BOTTS_DOTS = "botts dots"  # space per OpenDRIVE spec
    GRASS = "grass"
    CURB = "curb"
    CUSTOM = "custom"
    EDGE = "edge"


class RoadMarkWeight(Enum):
    """Road mark weights according to OpenDRIVE standard."""

    STANDARD = "standard"
    BOLD = "bold"


class RoadMarkColor(Enum):
    """Road mark colors according to OpenDRIVE standard."""

    STANDARD = "standard"
    WHITE = "white"
    YELLOW = "yellow"
    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    ORANGE = "orange"


class RoadMarkLaneChange(Enum):
    """Lane change permission for road markings according to OpenDRIVE standard."""

    INCREASE = "increase"  # Lane change only in direction of increasing lane IDs
    DECREASE = "decrease"  # Lane change only in direction of decreasing lane IDs
    BOTH = "both"  # Lane change allowed in both directions
    NONE = "none"  # No lane change allowed


class GeometryType(Enum):
    """Geometry types supported in OpenDRIVE planView."""

    LINE = "line"
    ARC = "arc"
    SPIRAL = "spiral"
    POLY3 = "poly3"
    PARAMPOLY3 = "paramPoly3"


class ContactPoint(Enum):
    """Contact point for road link connections."""

    START = "start"
    END = "end"


class ElementType(Enum):
    """Element type for road link connections."""

    ROAD = "road"
    JUNCTION = "junction"


class RoadType(Enum):
    """Road type classification according to OpenDRIVE standard."""

    UNKNOWN = "unknown"
    RURAL = "rural"
    MOTORWAY = "motorway"
    TOWN = "town"
    LOW_SPEED = "lowSpeed"
    PEDESTRIAN = "pedestrian"
    BICYCLE = "bicycle"


class SpeedUnit(Enum):
    """Speed unit for speed limits."""

    MS = "m/s"  # meters per second
    MPH = "mph"  # miles per hour
    KMH = "km/h"  # kilometers per hour


class TrafficRule(Enum):
    """Traffic rule according to OpenDRIVE standard (e_trafficRule)."""

    RHT = "RHT"  # Right-hand traffic
    LHT = "LHT"  # Left-hand traffic
