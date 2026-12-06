"""Regression tests for a reference line that bends towards its lanes more
tightly than they are wide.

OpenDRIVE draws every lane border as ``reference(s) + t * normal(s)``.  Where
the reference line curves towards the lanes with a radius smaller than the
distance ``t`` to a border, that border runs backwards: it folds into a hook.
A Lanelet2 bound the reference line follows can bend that tightly while the
lane itself does not -- a kerb corner in it, its other bound smooth (road 1 of
nishishinjuku: lanelet 2's right bound juts 1.6 m out over half a metre, the
lane is 5 m wide, and its far border hooks back on itself; CommonRoad's
curvilinear frames built along it lost their projection domain).

Where its curvature towards the lanes times the road's width passes
``SplineConstants.max_lane_side_curvature_width``, the reference line is
smoothed there instead and no border folds.  The road's ``<laneOffset>``
keeps its lanes' borders on the bounds (test_reference_line_lane_offset.py).
"""

import math
from typing import List, Tuple

import lanelet2
import numpy as np
import pytest

from autoware_lanelet2_to_opendrive.config import DEFAULT_CONFIG
from autoware_lanelet2_to_opendrive.opendrive.reference_line import ReferenceLine

ROAD_WIDTH_M = 5.0
LANELET_LENGTH_M = 20.0


def _straight_right_bound() -> List[Tuple[float, float]]:
    return [(float(x), -ROAD_WIDTH_M) for x in np.linspace(0.0, LANELET_LENGTH_M, 21)]


def _lanelet(
    left_xy: List[Tuple[float, float]],
    right_xy: List[Tuple[float, float]],
) -> Tuple[lanelet2.core.LaneletMap, lanelet2.core.Lanelet]:
    """A lanelet whose left bound (the RHT reference line) is *left_xy* and
    whose right bound is *right_xy*."""
    left = [lanelet2.core.Point3d(i + 1, x, y, 0.0) for i, (x, y) in enumerate(left_xy)]
    right = [
        lanelet2.core.Point3d(1000 + i, float(x), float(y), 0.0)
        for i, (x, y) in enumerate(right_xy)
    ]
    lanelet = lanelet2.core.Lanelet(
        1, lanelet2.core.LineString3d(1, left), lanelet2.core.LineString3d(2, right)
    )
    lanelet_map = lanelet2.core.LaneletMap()
    lanelet_map.add(lanelet)
    return lanelet_map, lanelet


def _kerb_corner() -> List[Tuple[float, float]]:
    """A straight left bound with a kerb corner in it: it steps 1.5 m out
    (away from the lane) over half a metre at x=10 and runs on there."""
    return (
        [(float(x), 0.0) for x in range(0, 10)]
        + [(10.0, 0.0), (10.5, 1.5)]
        + [(float(x), 1.5) for x in range(11, 21)]
    )


def _bend(radius: float, centre_y: float, sweep: float) -> List[Tuple[float, float]]:
    """An arc of *radius* metres round ``(0, centre_y)``, from straight above
    it, turning right (clockwise) through *sweep* radians."""
    angles = np.linspace(0.0, sweep, 41)
    return [(radius * math.sin(a), centre_y + radius * math.cos(a)) for a in angles]


def _reference(left_xy: List[Tuple[float, float]], right_xy: List[Tuple[float, float]]):
    lanelet_map, lanelet = _lanelet(left_xy, right_xy)
    return ReferenceLine.construct_from_lanelet_groups(
        lanelet_map, [lanelet], traffic_rule="RHT"
    ).centerline_2d


def _lane_side_curvature_times_width(spline) -> float:
    """The largest curvature towards the lane (to the right, negative) times
    the distance to the straight right bound (y = -ROAD_WIDTH_M), along the
    fitted line."""
    worst = 0.0
    for s in np.linspace(0.0, spline.total_length, 801):
        x, y = spline.evaluate(s)[:2]
        dx, dy = spline.evaluate(s, derivative=1)[:2]
        ddx, ddy = spline.evaluate(s, derivative=2)[:2]
        kappa = (dx * ddy - dy * ddx) / max((dx * dx + dy * dy) ** 1.5, 1e-12)
        worst = max(worst, -kappa * (y + ROAD_WIDTH_M))
    return worst


def test_a_kerb_corner_does_not_fold_the_far_border():
    """The reference line cuts the corner rather than bend towards the lane
    more tightly than the lane is wide."""
    spline = _reference(_kerb_corner(), _straight_right_bound())

    assert (
        _lane_side_curvature_times_width(spline)
        <= DEFAULT_CONFIG.spline.max_lane_side_curvature_width + 0.05
    )


def test_a_bend_wider_than_the_road_is_followed():
    """A bend towards the lane wider than the road keeps the bound's shape."""
    radius = 20.0
    assert ROAD_WIDTH_M / radius < DEFAULT_CONFIG.spline.max_lane_side_curvature_width
    centre_y = -radius
    sweep = LANELET_LENGTH_M / radius
    spline = _reference(
        _bend(radius, centre_y, sweep), _bend(radius - ROAD_WIDTH_M, centre_y, sweep)
    )

    for s in np.linspace(0.0, spline.total_length, 101):
        x, y = spline.evaluate(s)[:2]
        assert math.hypot(x, y - centre_y) == pytest.approx(radius, abs=0.02)


def test_a_short_road_much_wider_than_long_is_capped():
    """The smoothing window -- the road's width either side of a violation --
    may span more points than the line has (nishishinjuku groups 5, 6, 53,
    ...: their roads failed to build)."""
    width = 12.0
    left = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.2, 1.0), (3.0, 1.0), (4.0, 1.0)]
    right = [(float(x), -width) for x in np.linspace(0.0, 4.0, 5)]

    spline = _reference(left, right)

    assert spline.total_length > 0.0


def test_a_sidewalk_keeps_its_kerb():
    """A road with no driving lane is not smoothed: the cap keeps lane
    borders from folding for the vehicles' sake (and CommonRoad's frames),
    and moving a sidewalk's bound moves its kerb off the road's edge."""
    lanelet_map, lanelet = _lanelet(_kerb_corner(), _straight_right_bound())
    lanelet.attributes["subtype"] = "walkway"
    spline = ReferenceLine.construct_from_lanelet_groups(
        lanelet_map, [lanelet], traffic_rule="RHT"
    ).centerline_2d

    # The corner is not cut: the fitted B-spline alone rounds the 1.5 m step
    # by about 0.27 m (it did so before the cap existed), the cap by 0.6 m.
    nearest = min(
        math.hypot(*(np.asarray(spline.evaluate(s)[:2]) - (10.5, 1.5)))
        for s in np.linspace(0.0, spline.total_length, 2001)
    )
    assert nearest < 0.3
