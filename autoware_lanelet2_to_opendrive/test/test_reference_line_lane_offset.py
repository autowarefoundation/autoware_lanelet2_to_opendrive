"""A smoothed reference line keeps the lane borders where Lanelet2 draws them.

Where the bound a road's reference line follows has a kerb corner, the line
is smoothed so that no lane border folds (``SplineConstants.
max_lane_side_curvature_width``).  Smoothing alone moved that bound with the
line: the kerb was cut by decimetres, and where a corner sits within a few
metres of a road's end -- whose position and heading are held -- it could not
be cut far enough and the far border still folded (road 1 of nishishinjuku).

The road now carries a ``<laneOffset>``: the lanes' inner edge is drawn at
``reference(s) + offset(s) * normal(s)``, on the bound itself, and each
lane's width is measured along the same normal to its far bound.  The
reference line is free to run smooth; the borders stay on the bounds.
"""

import math
from typing import List, Tuple

import lanelet2
import numpy as np
import pytest

from autoware_lanelet2_to_opendrive.opendrive.road import Road, _evaluate_lane_width
from autoware_lanelet2_to_opendrive.road_lanelet_geo_mapping import (
    _sample_reference_line_from_road,
)

ROAD_WIDTH_M = 5.0
SAMPLE_SPACING_M = 0.05
TOLERANCE_M = 0.05


def _kerb_corner() -> List[Tuple[float, float]]:
    """A straight bound with a kerb corner: it steps 1.5 m out (away from
    the lane) over half a metre at x=10 and runs on there."""
    return (
        [(float(x), 0.0) for x in range(0, 10)]
        + [(10.0, 0.0), (10.5, 1.5)]
        + [(float(x), 1.5) for x in range(11, 21)]
    )


def _straight(y: float) -> List[Tuple[float, float]]:
    return [(float(x), y) for x in np.linspace(0.0, 20.0, 21)]


def _road(traffic_rule: str, subtype: str = "road"):
    """A one-lane road whose reference bound has a kerb corner.

    RHT: the reference is the lanelet's left bound and the lane lies right of
    it.  LHT: the mirror image -- the reference is its right bound, the lane
    lies left of it.  *subtype* is the lanelet's."""
    sign = 1.0 if traffic_rule == "RHT" else -1.0
    kerb = [(x, sign * y) for x, y in _kerb_corner()]
    other = _straight(-sign * ROAD_WIDTH_M)
    left, right = (kerb, other) if traffic_rule == "RHT" else (other, kerb)
    left_ls = lanelet2.core.LineString3d(
        1, [lanelet2.core.Point3d(i + 1, x, y, 0.0) for i, (x, y) in enumerate(left)]
    )
    right_ls = lanelet2.core.LineString3d(
        2,
        [lanelet2.core.Point3d(1000 + i, x, y, 0.0) for i, (x, y) in enumerate(right)],
    )
    lanelet = lanelet2.core.Lanelet(1, left_ls, right_ls)
    lanelet.attributes["subtype"] = subtype
    lanelet_map = lanelet2.core.LaneletMap()
    lanelet_map.add(lanelet)
    road = Road.construct_from_lanelet_groups(
        lanelet_map, [lanelet], road_id=1, traffic_rule=traffic_rule
    )
    return road, kerb, other


def _lane_offset_at(road, s: float) -> float:
    value = 0.0
    for record in getattr(road.lanes, "lane_offsets", []):
        if record.s <= s:
            ds = s - record.s
            value = record.a + record.b * ds + record.c * ds**2 + record.d * ds**3
    return value


def _borders(road, traffic_rule: str):
    """The lane's inner and outer border, sampled along the reference."""
    reference = _sample_reference_line_from_road(
        road, SAMPLE_SPACING_M, with_lane_offset=False
    )
    tangents = np.gradient(reference, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    left_normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    s_values = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(reference, axis=0), axis=1)))
    )
    s_values *= road.length / s_values[-1]
    section = road.lanes.lane_sections[0]
    lane = section.right_lanes[-1] if traffic_rule == "RHT" else section.left_lanes[1]
    lane_side = -1.0 if traffic_rule == "RHT" else 1.0
    inner_t = np.array([_lane_offset_at(road, s) for s in s_values])
    outer_t = inner_t + lane_side * np.array(
        [_evaluate_lane_width(lane, s) for s in s_values]
    )
    return (
        reference + inner_t[:, None] * left_normals,
        reference + outer_t[:, None] * left_normals,
    )


def _distance_to_polyline(
    point: np.ndarray, polyline: List[Tuple[float, float]]
) -> float:
    best = math.inf
    for a, b in zip(polyline[:-1], polyline[1:]):
        a_, b_ = np.asarray(a), np.asarray(b)
        ab = b_ - a_
        u = float(np.clip(np.dot(point - a_, ab) / float(np.dot(ab, ab)), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(point - (a_ + u * ab))))
    return best


@pytest.mark.parametrize(
    "subtype",
    [
        "road",
        pytest.param(
            "walkway",
            marks=pytest.mark.xfail(
                strict=True,
                reason="a road with no driving lane gets no <laneOffset>: the spline cuts its kerb by 0.23 m",
            ),
        ),
    ],
)
@pytest.mark.parametrize("traffic_rule", ["RHT", "LHT"])
def test_the_lane_borders_stay_on_the_bounds(traffic_rule, subtype):
    """A sidewalk too: its borders are drawn the same way, and a folded one
    is as broken for CommonRoad's frames and the simulators as a road's."""
    road, kerb, other = _road(traffic_rule, subtype)
    inner, outer = _borders(road, traffic_rule)

    # The inner border runs along the kerb, corner included ...
    assert max(_distance_to_polyline(p, kerb) for p in inner) < TOLERANCE_M
    assert (
        max(min(np.linalg.norm(inner - np.asarray(v), axis=1)) for v in kerb)
        < TOLERANCE_M
    )
    # ... the outer one along the far bound ...
    assert max(_distance_to_polyline(p, other) for p in outer) < TOLERANCE_M
    # ... and it runs forward everywhere: it does not fold.
    assert np.all(np.diff(outer[:, 0]) > 0.0)


@pytest.mark.parametrize("traffic_rule", ["RHT", "LHT"])
def test_the_geometric_mapping_reads_the_lane_offset(traffic_rule):
    """The lanelet -> road matcher compares lanelet bounds with the lanes'
    inner edge, which a road with a ``<laneOffset>`` draws off its reference
    line: read back from the ``.xodr``, that edge runs along the kerb."""
    import lxml.etree as ET

    from autoware_lanelet2_to_opendrive.road_lanelet_geo_mapping import (
        parse_roads_from_xodr,
    )

    road, kerb, _ = _road(traffic_rule)
    root = ET.Element("OpenDRIVE")
    root.append(road.to_xml())
    (parsed,) = parse_roads_from_xodr(None, root)  # type: ignore[arg-type]

    assert parsed.lanes.lane_offsets
    edge = _sample_reference_line_from_road(parsed)
    assert max(_distance_to_polyline(p, kerb) for p in edge) < TOLERANCE_M
