"""No driving lane of the converted nishishinjuku map balloons.

A lane's width comes from rays cast along its reference line's normals to
the lanelet's other bound.  Where the reference line doubles back, those
rays meet the bound far away, and the lane's outer border sweeps a loop
tens of metres across: CARLA builds the road surface along it.
"""

from pathlib import Path
from typing import List, Tuple

import lxml.etree as ET
import pytest

# The widest genuine driving lane is the U-turn of road 192 (16.4 m at its
# apex); a lane wider than this has run off its lanelet.
MAX_DRIVING_LANE_WIDTH_M = 20.0

SAMPLES_PER_RECORD = 20


def _driving_lane_widths(xodr_path: Path) -> List[Tuple[float, str, str]]:
    """``(width, road id, lane id)`` sampled along every driving lane."""
    root = ET.parse(str(xodr_path)).getroot()
    widths: List[Tuple[float, str, str]] = []
    for road in root.iter("road"):
        length = float(road.get("length"))
        sections = road.find("lanes").findall("laneSection")
        for i, section in enumerate(sections):
            section_end = (
                float(sections[i + 1].get("s")) if i + 1 < len(sections) else length
            ) - float(section.get("s"))
            for lane in section.iter("lane"):
                if lane.get("type") != "driving":
                    continue
                records = lane.findall("width")
                for j, record in enumerate(records):
                    a, b, c, d = (float(record.get(k)) for k in "abcd")
                    start = float(record.get("sOffset"))
                    end = (
                        float(records[j + 1].get("sOffset"))
                        if j + 1 < len(records)
                        else section_end
                    )
                    for k in range(SAMPLES_PER_RECORD + 1):
                        ds = (end - start) * k / SAMPLES_PER_RECORD
                        widths.append(
                            (
                                a + b * ds + c * ds**2 + d * ds**3,
                                road.get("id"),
                                lane.get("id"),
                            )
                        )
    return widths


@pytest.mark.xfail(
    strict=True,
    reason="road 671's reference line doubles back at a slanted lanelet cut",
)
def test_no_driving_lane_balloons(nishishinjuku_xodr):
    """Every driving lane stays under ``MAX_DRIVING_LANE_WIDTH_M``.

    Lanelet 301030 is a 2.5 m long, 6 m wide stub after lanelet 301029,
    which ends with its neighbour 301024 on a 50 deg slant.  A road ends
    square, so road 299's inner lane runs 2 m past that slant, and the
    connecting road 671 for 301030 had to start there -- 2 m into its own
    lanelet and 1 m to one side.  Its reference line doubled back, and its
    lane reached 52 m.  The map config merges the stub into 301029.
    """
    widest = max(_driving_lane_widths(nishishinjuku_xodr))
    assert (
        widest[0] < MAX_DRIVING_LANE_WIDTH_M
    ), f"road {widest[1]} lane {widest[2]} is {widest[0]:.1f} m wide"
