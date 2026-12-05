"""Road-level links agree seen from either end.

OpenDRIVE links each road end to one road or one junction. A road that
links its end to another road needs that road to link back to it, and a
road a junction's connecting road leads into or out of needs to link to that
junction: a link that only one side states is a dead end to a router that
starts from the other side, and roadgen refuses the map over it ("road 63
links its end to the start of road 183, which does not link back",
"junction 1022: connection 1022/707_0/182_1 uses road 182, which the
junction does not list").

On Nishishinjuku both broke where a road end meets a junction and, at the
same place, another road directly: road 63 runs straight into road 183,
whose other lanes are reached through junction 1022, so road 183 named the
junction and road 63 named road 183.
"""

from typing import Dict, Optional, Tuple

import lxml.etree as ET
import pytest

#: ``(road_id, "start" | "end")``.
RoadEnd = Tuple[int, str]
#: ``(elementType, elementId, contactPoint)`` of a road link.
LinkTarget = Tuple[str, int, Optional[str]]

#: Road ends whose one-way road link is a known, separate defect: road 68's
#: merge fails the divergence/merge sanity gate (the fitted tangents of roads
#: 66 and 68 differ by 9 degrees, so their outer lanes end up to 1.1 m apart),
#: so road 68 links to road 67 only and road 66 keeps its road link to it.
KNOWN_ONE_WAY = {((66, "end"), (68, "start"))}


def _links(root: ET._Element) -> Dict[RoadEnd, LinkTarget]:
    links: Dict[RoadEnd, LinkTarget] = {}
    for road in root.iterfind("road"):
        road_id = int(road.get("id"))
        for kind, end in (("predecessor", "start"), ("successor", "end")):
            link = road.find(f"link/{kind}")
            if link is not None:
                links[(road_id, end)] = (
                    link.get("elementType"),
                    int(link.get("elementId")),
                    link.get("contactPoint"),
                )
    return links


def _junction_of(root: ET._Element) -> Dict[int, int]:
    return {int(r.get("id")): int(r.get("junction", "-1")) for r in root.iter("road")}


@pytest.mark.xfail(strict=True, reason="direct transitions at a junction road end")
def test_regular_road_links_are_reciprocal(nishishinjuku_xodr):
    """A regular road linked to another regular road is linked back by it."""
    root = ET.parse(str(nishishinjuku_xodr)).getroot()
    links = _links(root)
    junction_of = _junction_of(root)

    one_way = set()
    for (road_id, end), (kind, other_id, contact) in links.items():
        if kind != "road" or junction_of[road_id] != -1:
            continue
        if junction_of.get(other_id, -1) != -1 or contact is None:
            continue
        if links.get((other_id, contact)) != ("road", road_id, end):
            one_way.add(((road_id, end), (other_id, contact)))

    assert one_way == KNOWN_ONE_WAY, sorted(one_way - KNOWN_ONE_WAY)


@pytest.mark.xfail(strict=True, reason="direct transitions at a junction road end")
def test_roads_a_junction_connects_link_to_it(nishishinjuku_xodr):
    """A regular road a connecting road joins links that end to its junction."""
    root = ET.parse(str(nishishinjuku_xodr)).getroot()
    links = _links(root)
    junction_of = _junction_of(root)

    offenders = []
    for (road_id, end), (kind, other_id, contact) in links.items():
        junction_id = junction_of[road_id]
        if junction_id == -1 or kind != "road" or contact is None:
            continue
        if junction_of.get(other_id, -1) != -1:
            continue  # connecting road to connecting road: not a junction edge
        if links.get((other_id, contact), ("", -1, None))[:2] != (
            "junction",
            junction_id,
        ):
            offenders.append((road_id, end, other_id, contact, junction_id))

    assert offenders == []
