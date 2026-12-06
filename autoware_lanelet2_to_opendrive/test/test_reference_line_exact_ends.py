"""A regular road's reference line must start and end on its boundary's ends.

Two consecutive roads meet where one's boundary ends and the next one's
starts -- the same Lanelet2 point -- so their reference lines meet only if
each lands on it.  The spline fit treats those ends as weighted
constraints, though, and only connecting roads (whose ends the junction
phase overrides) used ``SplineConstants.endpoint_pin_weight``.  A regular
road whose fit had to bend hard near an end gave up centimetres there:
road 203 of nishishinjuku (lanelet 124253, turning 90 deg within its
length) ended 7 cm off its lanelet's corner, and the connecting roads of
junction 1005 pinned to that corner missed it; the road-to-road gaps of
162/174 (1 cm), 276/278 and 277/279 (a few mm) had the same cause.
"""

import math

import numpy as np
import pytest

from autoware_lanelet2_to_opendrive.opendrive.reference_line import ReferenceLine
from test_reference_line_skewed_end import _lanelet_turning_left

# Lane borders of connected roads must meet within ASAM's 1 cm; the
# endpoint pin achieves sub-millimetre accuracy.
ENDPOINT_TOLERANCE_M = 0.001


@pytest.mark.parametrize("at_start", [True, False])
def test_a_hard_bending_reference_line_still_lands_on_its_boundary_ends(at_start):
    lanelet_map, lanelet = _lanelet_turning_left(math.radians(90.0))
    reference_line = ReferenceLine.construct_from_lanelet_groups(
        lanelet_map, [lanelet], traffic_rule="RHT"
    )
    spline = reference_line.centerline_2d
    point = lanelet.leftBound[0] if at_start else lanelet.leftBound[-1]
    s = 0.0 if at_start else spline.total_length

    error = float(np.linalg.norm(spline.evaluate(s)[:2] - [point.x, point.y]))

    assert error < ENDPOINT_TOLERANCE_M
