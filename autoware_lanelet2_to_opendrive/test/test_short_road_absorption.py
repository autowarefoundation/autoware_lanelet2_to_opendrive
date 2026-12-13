"""A road shorter than it is wide is absorbed into the road it continues.

Lanelets 13-15 of nishishinjuku are three lanes 8.9 m wide but only 1.6 m
long, between junction 1009 and lanelets 16-18.  Their right bound, the
reference, runs 9 degrees off the bounds before and after it, so the
reference line, which must meet both neighbours tangent to them, bends
through an S in 1.6 m and folds the far border (curvature times offset 6.99,
road 6 of converter v2.63.9).  Merged into lanelets 16-18 they make one
road, which has 31.6 m to take that bend in.
"""

from typing import Dict, List, Tuple

import lanelet2
import numpy as np
import pytest
from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

from autoware_lanelet2_to_opendrive.config import CoordinateOffset
from autoware_lanelet2_to_opendrive.conversion_config import (
    ConversionConfig,
    OriginSpec,
)
from autoware_lanelet2_to_opendrive.main import convert_lanelet2_to_opendrive
from autoware_lanelet2_to_opendrive.opendrive.road import Road, _evaluate_lane_width
from autoware_lanelet2_to_opendrive.road_lanelet_geo_mapping import (
    _sample_reference_line_from_road,
    build_mapping,
    validate_mapping_consistency,
)
from autoware_lanelet2_to_opendrive.short_road_absorption import (
    absorb_short_lanelet_groups,
)

X0, Y0 = 81850.0, 50030.0

#: Points of lanelets 13-18 of nishishinjuku: id -> (x, y), less (X0, Y0).
POINTS: Dict[int, Tuple[float, float]] = {
    23570: (16.716, 30.42), 23569: (17.913, 28.376),
    23572: (14.524, 28.751), 8909: (15.611, 26.903),
    23578: (12.124, 26.924), 8902: (13.07, 25.272),
    23584: (9.814, 25.024), 23585: (10.431, 23.579),
    23592: (20.603, 24.017), 23591: (23.249, 19.729), 23590: (25.897, 15.441),
    23589: (28.545, 11.15), 23588: (31.191, 6.865), 15223: (33.839, 2.575),
    8910: (18.259, 22.612), 8911: (20.905, 18.324), 8912: (23.553, 14.036),
    8913: (26.201, 9.748), 8914: (28.847, 5.461), 8915: (31.495, 1.173),
    8903: (15.714, 21.0), 8904: (18.357, 16.728), 8905: (21.0, 12.455),
    8906: (23.643, 8.183), 8907: (26.284, 3.911), 8908: (28.928, -0.362),
    23628: (13.125, 19.398), 23629: (15.769, 15.126), 23630: (18.412, 10.854),
    23631: (21.055, 6.581), 23632: (23.699, 2.309), 23633: (26.317, -1.926),
}  # fmt: skip

#: Way id -> point ids.
WAYS: Dict[int, List[int]] = {
    195: [23570, 23569],
    196: [23572, 8909],
    197: [23578, 8902],
    198: [23584, 23585],
    199: [23569, 23592, 23591, 23590, 23589, 23588, 15223],
    200: [8909, 8910, 8911, 8912, 8913, 8914, 8915],
    201: [8902, 8903, 8904, 8905, 8906, 8907, 8908],
    202: [23585, 23628, 23629, 23630, 23631, 23632, 23633],
}

#: Lanelet id -> (left way, right way).
LANELETS: Dict[int, Tuple[int, int]] = {
    13: (195, 196),
    14: (196, 197),
    15: (197, 198),
    16: (199, 200),
    17: (200, 201),
    18: (201, 202),
}

ROAD_ATTRIBUTES = {
    "type": "lanelet",
    "subtype": "road",
    "location": "urban",
    "one_way": "yes",
    "participant:vehicle": "yes",
    "speed_limit": "50",
}


def _map(lanelets: Dict[int, Tuple[int, int]] = LANELETS) -> LaneletMap:
    points = {pid: Point3d(pid, X0 + x, Y0 + y, 0.0) for pid, (x, y) in POINTS.items()}
    ways = {
        wid: LineString3d(wid, [points[pid] for pid in pids])
        for wid, pids in WAYS.items()
    }
    for way in ways.values():
        way.attributes["type"] = "line_thin"
        way.attributes["subtype"] = "solid"
    lanelet_map = LaneletMap()
    for lid, (left, right) in lanelets.items():
        lanelet_map.add(
            Lanelet(lid, ways[left], ways[right], AttributeMap(ROAD_ATTRIBUTES))
        )
    return lanelet_map


def _routing_graph(lanelet_map: LaneletMap) -> lanelet2.routing.RoutingGraph:
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    return lanelet2.routing.RoutingGraph(lanelet_map, rules)


def test_a_road_shorter_than_it_is_wide_is_absorbed_into_its_successor():
    absorbed_map, aliases = absorb_short_lanelet_groups(_map())

    assert aliases == {13: 16, 14: 17, 15: 18}
    assert sorted(ll.id for ll in absorbed_map.laneletLayer) == [16, 17, 18]
    merged = {ll.id: ll for ll in absorbed_map.laneletLayer}
    assert [p.id for p in merged[16].leftBound] == [23570] + WAYS[199]
    assert [p.id for p in merged[18].rightBound] == [23584] + WAYS[202]
    # The lanes still share their bounds, so they stay one road.
    assert merged[16].rightBound.id == merged[17].leftBound.id
    assert merged[17].rightBound.id == merged[18].leftBound.id
    graph = _routing_graph(absorbed_map)
    assert graph.adjacentRight(merged[16]) or graph.right(merged[16])


def test_the_absorbed_lanelets_map_to_the_road_of_the_one_they_joined():
    config = ConversionConfig(
        origin=OriginSpec(mgrs_code="54SUE"),
        traffic_rule="LHT",
    )
    opendrive, _, lanelet_to_road_and_lane, *_ = convert_lanelet2_to_opendrive(
        _map(), config
    )

    assert len(opendrive.roads) == 1
    for absorbed, kept in ((13, 16), (14, 17), (15, 18)):
        assert lanelet_to_road_and_lane[absorbed] == lanelet_to_road_and_lane[kept]
    assert opendrive.roads[0].length == pytest.approx(31.6, abs=0.2)


def test_a_road_as_long_as_it_is_wide_is_left_alone():
    # Lanelets 16-18 alone: 30 m long, 8.9 m wide.
    lanelet_map = _map({lid: LANELETS[lid] for lid in (16, 17, 18)})

    absorbed_map, aliases = absorb_short_lanelet_groups(lanelet_map)

    assert aliases == {}
    assert absorbed_map is lanelet_map


def test_a_short_road_is_not_absorbed_into_a_road_it_does_not_continue_lane_for_lane():
    # Lanelet 18 removed: lanelet 15 has nothing after it.
    lanelet_map = _map({lid: LANELETS[lid] for lid in (13, 14, 15, 16, 17)})

    _, aliases = absorb_short_lanelet_groups(lanelet_map)

    assert aliases == {}


def test_absorption_keeps_regulatory_elements_and_the_longer_lanelets_tags():
    lanelet_map = _map()
    sign_way = LineString3d(
        900,
        [
            Point3d(901, X0 + 12.0, Y0 + 24.0, 0.0),
            Point3d(902, X0 + 12.5, Y0 + 24.0, 0.0),
        ],
    )
    sign_way.attributes["type"] = "traffic_sign"
    sign_way.attributes["subtype"] = "jp302"
    sign = lanelet2.core.TrafficSign(
        903,
        AttributeMap({"type": "regulatory_element", "subtype": "traffic_sign"}),
        lanelet2.core.TrafficSignsWithType([sign_way]),
    )
    lanelet_map.laneletLayer[14].addRegulatoryElement(sign)
    lanelet_map.laneletLayer[17].attributes["speed_limit"] = "40"

    absorbed_map, _ = absorb_short_lanelet_groups(lanelet_map)

    merged = absorbed_map.laneletLayer[17]
    assert [re.id for re in merged.regulatoryElements] == [903]
    assert merged.attributes["speed_limit"] == "40"
    assert absorbed_map.regulatoryElementLayer.exists(903)


def _lane_offset_at(road: Road, s: float) -> float:
    assert road.lanes is not None
    value = 0.0
    for record in road.lanes.lane_offsets:
        if record.s <= s:
            ds = s - record.s
            value = record.a + record.b * ds + record.c * ds**2 + record.d * ds**3
    return value


def worst_fold(road: Road) -> float:
    """The largest curvature times offset over the borders of an LHT road's
    lanes (all left of its reference line): above 1, a border runs
    backwards."""
    reference = _sample_reference_line_from_road(road, 0.05, with_lane_offset=False)
    steps = np.diff(reference, axis=0)
    s_mid = np.concatenate(([0.0], np.cumsum(np.linalg.norm(steps, axis=1))))
    s_values = s_mid * road.length / s_mid[-1]
    heading = np.unwrap(
        np.arctan2(np.gradient(reference[:, 1]), np.gradient(reference[:, 0]))
    )
    curvature = np.gradient(heading, s_values)
    assert road.lanes is not None
    lanes = road.lanes.lane_sections[0].left_lanes
    worst = -np.inf
    border = np.array([_lane_offset_at(road, s) for s in s_values])
    worst = max(worst, float(np.max(curvature * border)))
    for lane_id in sorted(lanes):
        border = border + np.array(
            [_evaluate_lane_width(lanes[lane_id], s) for s in s_values]
        )
        worst = max(worst, float(np.max(curvature * border)))
    return worst


def test_the_unabsorbed_road_folds():
    """The case the absorption is for: lanelets 13-15 on their own fold."""
    lanelet_map = _map({lid: LANELETS[lid] for lid in (13, 14, 15)})
    result = Road.construct_from_lanelet_map(
        lanelet_map, traffic_rule="LHT", offset=CoordinateOffset(x=X0, y=Y0)
    )

    assert worst_fold(result.roads[0]) > 1.0


def test_the_absorbed_road_does_not_fold():
    absorbed_map, _ = absorb_short_lanelet_groups(_map())
    result = Road.construct_from_lanelet_map(
        absorbed_map, traffic_rule="LHT", offset=CoordinateOffset(x=X0, y=Y0)
    )

    assert len(result.roads) == 1
    assert worst_fold(result.roads[0]) < 1.0
    assert np.isfinite(result.roads[0].length)


@pytest.mark.xfail(strict=True, reason="the geometric mapping does not absorb")
def test_the_geometric_mapping_agrees_on_the_absorbed_lanelets():
    """``analyze`` re-derives the mapping from the map's geometry; it must
    place the absorbed lanelets where the conversion did."""
    config = ConversionConfig(
        origin=OriginSpec(mgrs_code="54SUE"),
        traffic_rule="LHT",
    )
    opendrive, _, lanelet_to_road_and_lane, *_ = convert_lanelet2_to_opendrive(
        _map(), config
    )

    geo = build_mapping(_map(), opendrive.roads, (0.0, 0.0), "", "")

    assert geo.lanelet_to_road_and_lane == lanelet_to_road_and_lane
    assert validate_mapping_consistency(lanelet_to_road_and_lane, geo, strict=False)
