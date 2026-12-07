"""A road whose bound leaves its end edge at an angle does not fold there.

A road's reference line leaves each end square to the lanelet's end edge,
so consecutive roads meet edge to edge.  Where the bound it follows leaves
that edge at an angle -- towards the lanes -- the line must turn to follow
it, and turning towards lanes as wide as the road within a metre or two
folds the far border back on itself (road 668 of nishishinjuku: 39 degrees
at its start edge, lanes 5 m wide, the bound's vertices 0.75 m apart).

The road carries a ``<laneOffset>``, so the line need not follow the bound
closely: it has the whole road to make the turn in, and does.
"""

import lanelet2
import numpy as np
import pytest

from autoware_lanelet2_to_opendrive.opendrive.road import Road, _evaluate_lane_width
from autoware_lanelet2_to_opendrive.road_lanelet_geo_mapping import (
    _sample_reference_line_from_road,
)

SAMPLE_SPACING_M = 0.05
ROAD_WIDTH_M = 5.0

#: Lanelet 301033 of nishishinjuku (road 668, a left turn in junction 1023,
#: LHT): its right bound, the reference, leaves the square start edge 39
#: degrees off it, towards the lanes, which are 5 m wide there.
LEFT_BOUND = [
    (36.273, -16.175), (35.895, -15.687), (35.453, -15.249), (34.961, -14.873),
    (34.422, -14.564), (33.849, -14.325), (33.25, -14.163), (32.776, -14.092),
    (31.916, -13.923), (31.113, -13.669), (30.473, -13.31), (29.772, -12.896),
    (29.225, -12.5), (28.525, -11.97), (27.877, -11.379), (27.285, -10.73),
    (26.754, -10.033), (26.411, -9.501),
]  # fmt: skip
RIGHT_BOUND = [
    (41.042, -17.863), (40.742, -17.013), (40.524, -16.448), (40.211, -15.673),
    (39.931, -14.936), (39.699, -14.415), (39.266, -13.692), (38.532, -13.127),
    (38.108, -12.826), (37.289, -12.396), (36.434, -12.036), (35.708, -11.767),
    (35.079, -11.377), (34.489, -11.024), (33.713, -10.539), (32.984, -9.99),
    (32.303, -9.377), (31.681, -8.706), (31.03, -7.803),
]  # fmt: skip


def _road(traffic_rule: str):
    """Road 668's lanelet; in RHT, its mirror image (y negated, the bounds
    swapped), so the reference bound still leaves towards the lanes."""
    if traffic_rule == "LHT":
        left, right = LEFT_BOUND, RIGHT_BOUND
    else:
        left = [(x, -y) for x, y in RIGHT_BOUND]
        right = [(x, -y) for x, y in LEFT_BOUND]
    left_ls = lanelet2.core.LineString3d(
        1, [lanelet2.core.Point3d(i + 1, x, y, 0.0) for i, (x, y) in enumerate(left)]
    )
    right_ls = lanelet2.core.LineString3d(
        2,
        [lanelet2.core.Point3d(1000 + i, x, y, 0.0) for i, (x, y) in enumerate(right)],
    )
    lanelet = lanelet2.core.Lanelet(1, left_ls, right_ls)
    lanelet_map = lanelet2.core.LaneletMap()
    lanelet_map.add(lanelet)
    return Road.construct_from_lanelet_groups(
        lanelet_map, [lanelet], road_id=1, traffic_rule=traffic_rule
    )


def _lane_offset_at(road, s: float) -> float:
    value = 0.0
    for record in road.lanes.lane_offsets:
        if record.s <= s:
            ds = s - record.s
            value = record.a + record.b * ds + record.c * ds**2 + record.d * ds**3
    return value


def worst_fold(road, traffic_rule: str) -> float:
    """The largest curvature times signed offset over the lane's borders,
    sampled along the reference line: above 1, a border runs backwards."""
    reference = _sample_reference_line_from_road(
        road, SAMPLE_SPACING_M, with_lane_offset=False
    )
    steps = np.diff(reference, axis=0)
    s_mid = np.concatenate(([0.0], np.cumsum(np.linalg.norm(steps, axis=1))))
    s_values = s_mid * road.length / s_mid[-1]
    heading = np.unwrap(
        np.arctan2(np.gradient(reference[:, 1]), np.gradient(reference[:, 0]))
    )
    curvature = np.gradient(heading, s_values)
    section = road.lanes.lane_sections[0]
    lane = section.right_lanes[-1] if traffic_rule == "RHT" else section.left_lanes[1]
    lane_side = -1.0 if traffic_rule == "RHT" else 1.0
    inner = np.array([_lane_offset_at(road, s) for s in s_values])
    outer = inner + lane_side * np.array(
        [_evaluate_lane_width(lane, s) for s in s_values]
    )
    return float(max(np.max(curvature * inner), np.max(curvature * outer)))


@pytest.mark.parametrize("traffic_rule", ["RHT", "LHT"])
def test_a_bound_leaving_its_end_edge_at_an_angle_does_not_fold_the_road(
    traffic_rule,
):
    road = _road(traffic_rule)

    assert worst_fold(road, traffic_rule) < 1.0


def _slanted_straight_road(slant_deg: float):
    """A straight 20 m lane, 5 m wide, whose end edges are cut *slant_deg*
    off square: its reference is held a few degrees off its bound at each
    end, which a spline follows without bending tightly anywhere."""
    shift = ROAD_WIDTH_M * np.tan(np.radians(slant_deg))
    xs = np.linspace(0.0, 20.0, 21)
    left_ls = lanelet2.core.LineString3d(
        1, [lanelet2.core.Point3d(i + 1, float(x), 0.0, 0.0) for i, x in enumerate(xs)]
    )
    right_ls = lanelet2.core.LineString3d(
        2,
        [
            lanelet2.core.Point3d(1000 + i, float(x) + shift, -ROAD_WIDTH_M, 0.0)
            for i, x in enumerate(xs)
        ],
    )
    lanelet = lanelet2.core.Lanelet(1, left_ls, right_ls)
    lanelet_map = lanelet2.core.LaneletMap()
    lanelet_map.add(lanelet)
    return Road.construct_from_lanelet_groups(
        lanelet_map, [lanelet], road_id=1, traffic_rule="RHT"
    )


@pytest.mark.xfail(
    strict=True,
    reason="the end-turn measure smooths a road whose spline never folds: 13 laneOffset records",
)
def test_a_road_whose_spline_does_not_fold_is_left_on_its_bound():
    """Only a line that would fold is smoothed: one held a few degrees off its
    bound keeps running along it, with no ``<laneOffset>`` and its few
    geometries (nishishinjuku: 85 roads had one, 434 did with the end-turn
    measure applied to every road, and the map doubled in size)."""
    road = _slanted_straight_road(3.0)

    assert worst_fold(road, "RHT") < 1.0
    assert not road.lanes.lane_offsets
