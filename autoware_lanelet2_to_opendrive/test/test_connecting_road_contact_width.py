"""A pinned connecting road's lane must be as wide as the lane it joins.

The junction phase pins a connecting road's reference line to the linked
regular road's lane edge (``evaluate_lane_anchor_pose``).  Its outermost
lane's width there was still measured against its own lanelet's far bound,
though, and where the two roads' cross-sections are not the lanelet's own
start edge the widths differ.  At a slanted lanelet cut a regular road ends
square to its lanes, so its shorter lane runs on past the lanelet's end
(road 299 of nishishinjuku: lane 2 is 5.78 m wide where connector 671
starts, which measured 5.58 m) and the two lanes' centres miss by half the
difference.  The junction phase now hands over the linked lane's far edge
too, and the width at the contact is measured to it.
"""

import pytest

from autoware_lanelet2_to_opendrive.opendrive.road import Road, _evaluate_lane_width
from test_reference_line_skewed_end import LANE_WIDTH_M, _lanelet_with_skewed_end

LINKED_LANE_WIDTH_M = 4.0


@pytest.mark.parametrize("at_start", [True, False])
def test_a_pinned_lane_is_as_wide_as_the_linked_lane_at_the_contact(at_start):
    lanelet_map, lanelet = _lanelet_with_skewed_end(0.0)
    left = lanelet.leftBound[0] if at_start else lanelet.leftBound[-1]
    anchor = (left.x, left.y, 0.0)
    far_edge = (left.x, left.y - LINKED_LANE_WIDTH_M, 0.0)
    overrides = (
        {"start_xyz_override": anchor, "start_far_xyz_override": far_edge}
        if at_start
        else {"end_xyz_override": anchor, "end_far_xyz_override": far_edge}
    )

    road = Road.construct_from_lanelet_groups(
        lanelet_map, [lanelet], road_id=1, traffic_rule="RHT", **overrides
    )

    lane = road.lanes.lane_sections[0].right_lanes[-1]
    s = 0.0 if at_start else road.length
    assert _evaluate_lane_width(lane, s) == pytest.approx(
        LINKED_LANE_WIDTH_M, abs=0.005
    )
    # Away from the contact the lane keeps its lanelet's width.
    assert _evaluate_lane_width(lane, road.length / 2) == pytest.approx(
        LANE_WIDTH_M, abs=0.3
    )
