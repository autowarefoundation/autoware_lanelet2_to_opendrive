"""Regression tests for a reference line whose lanelet ends on a skewed edge.

A reference line's end tangent is taken perpendicular to the lanelet's end
edge (the segment joining the last points of its left and right bounds).
That is what keeps two consecutive roads G1-continuous: both see the same
shared edge.  But a Lanelet2 map may cut a lanelet off on a slant -- the
left bound stopping metres before the right one where lanes of one road
end at staggered positions -- and then the perpendicular is not the road's
direction at all.  The fit curls the reference line through the last few
metres to meet it (road 299 of the nishishinjuku map: lanelet 301024's end
edge is skewed 40.6 deg, and the line ends 40 deg off the straight lanelet
it follows), and every connecting road leaving along the lanelet meets the
road at that angle -- their lane borders fan apart by metres.

Past ``SplineConstants.max_end_edge_skew_rad`` the fit takes its end tangent
from the boundary itself instead -- but only where both bounds run that way.
A lanelet that turns within its own length also ends on an edge skewed off
its reference bound (lanelet 124253, road 203: a short straight right bound
and a left bound that bends 90 deg round the corner), and there the edge is
right: the lane leaves along it.
"""

import math
from typing import List, Tuple

import lanelet2
import numpy as np
import pytest

from autoware_lanelet2_to_opendrive.config import DEFAULT_CONFIG
from autoware_lanelet2_to_opendrive.opendrive.reference_line import ReferenceLine

LANE_WIDTH_M = 3.5
LANELET_LENGTH_M = 12.0

# How far the fitted tangent may sit from the intended one.
HEADING_TOLERANCE_RAD = math.radians(1.0)


def _lanelet_with_skewed_end(
    skew_rad: float,
) -> Tuple[lanelet2.core.LaneletMap, lanelet2.core.Lanelet]:
    """A straight lanelet along +x whose end edge is skewed by ``skew_rad``.

    The left bound (the RHT reference line) ends at ``LANELET_LENGTH_M``;
    the right bound ends ``LANE_WIDTH_M * tan(skew_rad)`` before it.
    """
    stagger = LANE_WIDTH_M * math.tan(skew_rad)
    left_x = np.linspace(0.0, LANELET_LENGTH_M, 13)
    right_x = np.linspace(0.0, LANELET_LENGTH_M - stagger, 13)
    left = [
        lanelet2.core.Point3d(i + 1, float(x), 0.0, 0.0) for i, x in enumerate(left_x)
    ]
    right = [
        lanelet2.core.Point3d(100 + i, float(x), -LANE_WIDTH_M, 0.0)
        for i, x in enumerate(right_x)
    ]
    lanelet = lanelet2.core.Lanelet(
        1, lanelet2.core.LineString3d(1, left), lanelet2.core.LineString3d(2, right)
    )
    lanelet_map = lanelet2.core.LaneletMap()
    lanelet_map.add(lanelet)
    return lanelet_map, lanelet


def _end_heading(skew_rad: float) -> float:
    lanelet_map, lanelet = _lanelet_with_skewed_end(skew_rad)
    reference_line = ReferenceLine.construct_from_lanelet_groups(
        lanelet_map, [lanelet], traffic_rule="RHT"
    )
    spline = reference_line.centerline_2d
    tangent: List[float] = list(spline.evaluate(spline.total_length, derivative=1))
    return math.atan2(tangent[1], tangent[0])


def test_a_skewed_end_edge_does_not_bend_the_reference_line():
    """Past the limit the line ends along its boundary, not across the edge."""
    skew = math.radians(40.0)
    assert skew > DEFAULT_CONFIG.spline.max_end_edge_skew_rad

    assert _end_heading(skew) == pytest.approx(0.0, abs=HEADING_TOLERANCE_RAD)


def test_a_slightly_skewed_end_edge_still_sets_the_tangent():
    """Within the limit the end edge keeps setting the tangent.

    Two consecutive roads share that edge, so it is what keeps them
    G1-continuous.
    """
    skew = math.radians(5.0)
    assert skew < DEFAULT_CONFIG.spline.max_end_edge_skew_rad

    assert _end_heading(skew) == pytest.approx(-skew, abs=HEADING_TOLERANCE_RAD)


def _lanelet_turning_left(
    turned_rad: float,
) -> Tuple[lanelet2.core.LaneletMap, lanelet2.core.Lanelet]:
    """A lanelet whose short left bound runs along +x while it turns left.

    The left bound (the RHT reference line) is straight; the right bound
    follows it, then swings ``turned_rad`` left round the left bound's end
    point, so the lanelet ends on an edge square to the turned direction.
    """
    straight = 6.0
    left_xy = [(x, 0.0) for x in np.linspace(0.0, straight, 7)]
    right_xy = [(x, -LANE_WIDTH_M) for x in np.linspace(0.0, straight, 7)]
    for angle in np.linspace(0.0, turned_rad, 10)[1:]:
        right_xy.append(
            (straight + LANE_WIDTH_M * math.sin(angle), -LANE_WIDTH_M * math.cos(angle))
        )
    left = [lanelet2.core.Point3d(i + 1, x, y, 0.0) for i, (x, y) in enumerate(left_xy)]
    right = [
        lanelet2.core.Point3d(100 + i, float(x), float(y), 0.0)
        for i, (x, y) in enumerate(right_xy)
    ]
    lanelet = lanelet2.core.Lanelet(
        1, lanelet2.core.LineString3d(1, left), lanelet2.core.LineString3d(2, right)
    )
    lanelet_map = lanelet2.core.LaneletMap()
    lanelet_map.add(lanelet)
    return lanelet_map, lanelet


def test_a_lanelet_turning_within_its_length_ends_square_to_its_edge():
    """Where the bounds disagree the end edge, not the reference bound, wins."""
    turned = math.radians(90.0)
    lanelet_map, lanelet = _lanelet_turning_left(turned)
    reference_line = ReferenceLine.construct_from_lanelet_groups(
        lanelet_map, [lanelet], traffic_rule="RHT"
    )
    spline = reference_line.centerline_2d
    tangent: List[float] = list(spline.evaluate(spline.total_length, derivative=1))

    assert math.atan2(tangent[1], tangent[0]) == pytest.approx(
        turned, abs=HEADING_TOLERANCE_RAD
    )
