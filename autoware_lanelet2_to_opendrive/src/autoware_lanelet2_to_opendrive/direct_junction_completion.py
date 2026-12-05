"""Synthesise zero-length connecting roads for direct junction transitions.

``Junction.build_connections_from_roads`` enumerates only the
junction-internal lanelets tagged ``turn_direction``. When the source
OSM connects an *external* lanelet directly to another external lanelet
without a connector lanelet in between, no junction-internal lanelet
exists to attach a ``<laneLink>`` to, and that lane is silently dropped
from the ``<connection>`` table. esmini/odrviewer routes the vehicle
into the junction via the road's *other* lanes' connections, but a car
on the gap lane finds no path forward and stalls
(``--stop_at_end_of_road``).

This pass walks each junction after its turn-direction connections are
built, finds every ``(incoming road lane, outgoing road lane)`` pair the
vehicle routing graph implies but the junction does not already cover,
and materialises a zero-length connecting road plus ``<connection>``
record for it — reusing the primitives the divergence/merge synthesis
pass (#291) uses for its own zero-length connectors.

A road end links to one element. Where a road end leads into a junction
(an incoming road, or a road a connecting lanelet leads to) and its
lanelets also continue directly into another road, every such direct
transition at that end becomes a connector in the junction -- including
those of lanes that also have a turn connector -- and the other road's
end is linked to the junction too, its own direct transitions there
following in turn. Left as a road-to-road link, it was stated by one side
only: the other side named the junction.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple

import lanelet2

from autoware_lanelet2_to_opendrive.divergence import (
    _lane_anchor_xyz,
    _lane_end,
    _make_zero_length_connecting_road,
)
from autoware_lanelet2_to_opendrive.opendrive.enums import (
    ContactPoint,
    ElementType,
    TrafficRule,
)
from autoware_lanelet2_to_opendrive.opendrive.lane import Lane
from autoware_lanelet2_to_opendrive.opendrive.lane_elements import (
    LaneLink as LaneLevelLaneLink,
)
from autoware_lanelet2_to_opendrive.opendrive.junction import (
    Connection,
    Junction,
)
from autoware_lanelet2_to_opendrive.opendrive.junction import (
    LaneLink as JunctionLaneLink,
)
from autoware_lanelet2_to_opendrive.opendrive.road import (
    Road,
    _evaluate_planview_endpoint_with_heading,
)

log = logging.getLogger(__name__)

#: ``(road_id, "start" | "end")``.
RoadEnd = Tuple[int, str]


def complete_direct_junction_lanelinks(
    *,
    lanelet_map: lanelet2.core.LaneletMap,
    routing_graph,
    all_roads: List[Road],
    junctions: List[Junction],
    lanelet_to_road_id: Dict[int, int],
    junction_lanelet_ids: Set[int],
    starting_road_id: int,
    traffic_rule: TrafficRule,
    min_segment_length: float,
) -> Tuple[List[Road], int]:
    """Materialise synthetic connecting roads for missed direct transitions.

    Every regular road end that leads into a junction J -- an incoming road
    of one of J's connections (its end), or a road one of J's connecting
    lanelets leads to (its start) -- is examined. For each lanelet of the
    road there, every direct neighbour (a follower at the end, a
    predecessor at the start) that lies outside any junction footprint, on
    another regular road, is a lane transition J has to carry: unless a
    connecting road of J already runs between those two lanes, a
    zero-length connecting road and a ``<connection>`` row are added to J.
    The other road's end then leads into J as well and is examined in turn;
    where it is an outgoing road's start, its road-level predecessor is
    set to J here, since no connecting lanelet leads to it.

    A divergence/merge junction (#291) that shares a road end with another
    junction is first merged into it (see
    :func:`_merge_junctions_sharing_road_ends`) and removed from
    ``junctions``.

    Args:
        lanelet_map: source map for lanelet lookup.
        routing_graph: prebuilt vehicle ``RoutingGraph``.
        all_roads: regular + connecting + previously-synthesised roads.
        junctions: junctions whose connections have already been built.
        lanelet_to_road_id: lanelet id -> road id for every mapped lanelet.
        junction_lanelet_ids: ids of lanelets that live inside any
            junction (any ``turn_direction`` lanelet). Followers in this
            set are skipped — the normal pipeline already covers them.
        starting_road_id: first id to assign to a synthetic connector.
        traffic_rule: RHT / LHT — sets the synthetic lane's id.
        min_segment_length: minimum planView length to floor zero-length
            geometry at; downstream consumers reject zero-length roads.

    Returns:
        ``(new_roads, next_id)``. ``new_roads`` is the list of
        synthesised connecting roads; ``next_id`` is the id of the first
        slot left un-allocated.
    """
    road_by_id: Dict[int, Road] = {r.id: r for r in all_roads}
    road_lanelet_to_lane: Dict[int, Dict[int, int]] = {
        r.id: r.get_lanelet_to_lane_mapping() for r in all_roads
    }
    lanelet_to_junction: Dict[int, int] = {
        ll_id: r.junction
        for r in all_roads
        if r.junction != -1
        for ll_id in road_lanelet_to_lane[r.id]
    }

    def lanelet_of(ll_id: int):
        if not lanelet_map.laneletLayer.exists(ll_id):
            return None
        return lanelet_map.laneletLayer.get(ll_id)

    # Which junctions each regular road end leads into: the incoming roads
    # of a junction's connections (their end), the roads a junction's
    # connecting lanelets lead to (their start), and the road links the
    # divergence/merge synthesis already set.
    ends_junctions: Dict[RoadEnd, Set[int]] = {}
    for junction in junctions:
        for connection in junction.connections:
            ends_junctions.setdefault((connection.incoming_road, "end"), set()).add(
                junction.id
            )
    for road in all_roads:
        if road.junction != -1:
            continue
        for ll_id in sorted(road_lanelet_to_lane[road.id]):
            ll = lanelet_of(ll_id)
            if ll is None:
                continue
            for previous in routing_graph.previous(ll):
                jid = lanelet_to_junction.get(previous.id)
                if jid is not None:
                    ends_junctions.setdefault((road.id, "start"), set()).add(jid)
        if road.link is not None:
            for element, end in (
                (road.link.predecessor, "start"),
                (road.link.successor, "end"),
            ):
                if element is not None and element.element_type == ElementType.JUNCTION:
                    ends_junctions.setdefault((road.id, end), set()).add(
                        element.element_id
                    )
    # A road end links to one junction: a divergence/merge junction that
    # shares a road end with another junction is merged into it.
    merged_into = _merge_junctions_sharing_road_ends(
        ends_junctions, junctions, all_roads
    )
    junction_by_id = {j.id: j for j in junctions}
    touching: Dict[RoadEnd, int] = {}
    for road_end, jids in sorted(ends_junctions.items()):
        targets = sorted({merged_into.get(jid, jid) for jid in jids})
        if len(targets) > 1:
            log.warning(
                "direct-junction completion: road %d %s leads into junctions "
                "%s; its direct transitions there are completed in junction %d",
                road_end[0],
                road_end[1],
                targets,
                targets[0],
            )
        touching[road_end] = targets[0]

    # Lane transitions each junction already carries as a connecting road
    # that runs from one regular road straight to another (the divergence
    # synthesis' and this pass' own connectors).
    covered: Set[Tuple[int, int, int, int]] = set()
    for road in all_roads:
        if road.junction == -1 or road.link is None:
            continue
        pred, succ = road.link.predecessor, road.link.successor
        if pred is None or succ is None or road.lanes is None:
            continue
        for lane in _connector_lanes(road):
            if lane.predecessor is not None and lane.successor is not None:
                covered.add(
                    (
                        pred.element_id,
                        lane.predecessor.id,
                        succ.element_id,
                        lane.successor.id,
                    )
                )

    new_roads: List[Road] = []
    next_id = starting_road_id
    connector_lane_id = 1 if traffic_rule == TrafficRule.LHT else -1
    # Road ends this pass links to a junction; the road-level link of an
    # outgoing road's start is patched here, since no later pass sees a
    # connecting lanelet leading to it.
    added_ends: Dict[RoadEnd, int] = {}

    queue: List[Tuple[RoadEnd, int]] = sorted(touching.items())
    while queue:
        (rid, end), jid = queue.pop(0)
        road = road_by_id.get(rid)
        junction = junction_by_id.get(jid)
        if road is None or junction is None or road.junction != -1:
            continue
        at_end = end == "end"
        for lane_id_here, ll_id in sorted(
            (lane, ll) for ll, lane in road_lanelet_to_lane[rid].items()
        ):
            ll = lanelet_of(ll_id)
            if ll is None:
                continue
            neighbours = (
                routing_graph.following(ll) if at_end else routing_graph.previous(ll)
            )
            # ``routing_graph`` ordering is not specified by lanelet2; sort
            # so the emitted XML is stable across runs and platforms.
            for neighbour_id in sorted(n.id for n in neighbours):
                if neighbour_id in junction_lanelet_ids:
                    # A real connector exists for this path.
                    continue
                other_id = lanelet_to_road_id.get(neighbour_id)
                if other_id is None or other_id == rid:
                    continue
                other = road_by_id.get(other_id)
                if other is None or other.junction != -1:
                    continue
                other_lane = road_lanelet_to_lane[other_id].get(neighbour_id)
                if other_lane is None:
                    continue
                if at_end:
                    transition = (rid, lane_id_here, other_id, other_lane)
                    other_end: RoadEnd = (other_id, "start")
                else:
                    transition = (other_id, other_lane, rid, lane_id_here)
                    other_end = (other_id, "end")
                if transition in covered:
                    continue
                other_junction = touching.get(other_end, jid)
                if other_junction != jid:
                    log.warning(
                        "direct-junction completion: road %d %s leads into "
                        "junction %d but road %d %s into junction %d; lane %d "
                        "-> %d not linked",
                        rid,
                        end,
                        jid,
                        other_id,
                        other_end[1],
                        other_junction,
                        transition[1],
                        transition[3],
                    )
                    continue
                new_road = _make_connector(
                    road_id=next_id,
                    junction_id=jid,
                    in_road=road_by_id[transition[0]],
                    in_lane=transition[1],
                    out_road=road_by_id[transition[2]],
                    out_lane=transition[3],
                    traffic_rule=traffic_rule,
                    min_segment_length=min_segment_length,
                )
                if new_road is None:
                    log.warning(
                        "direct-junction completion: junction %d road %d "
                        "lane %d lacks endpoint geometry; skipped",
                        jid,
                        transition[0],
                        transition[1],
                    )
                    continue
                new_roads.append(new_road)
                junction.connections.append(
                    Connection(
                        id=max((c.id for c in junction.connections), default=-1) + 1,
                        incoming_road=transition[0],
                        connecting_road=next_id,
                        contact_point=ContactPoint.START,
                        lane_links=[
                            JunctionLaneLink(
                                from_lane=transition[1],
                                to_lane=connector_lane_id,
                            )
                        ],
                    )
                )
                covered.add(transition)
                next_id += 1
                log.debug(
                    "direct-junction completion: junction %d road %d lane %d "
                    "-> road %d lane %d via synthetic connector %d",
                    jid,
                    *transition,
                    new_road.id,
                )
                if other_end not in touching:
                    # The other road now meets the junction at that end too,
                    # so its own direct transitions there go through it.
                    touching[other_end] = jid
                    added_ends[other_end] = jid
                    queue.append((other_end, jid))

    for (rid, end), jid in sorted(added_ends.items()):
        if end == "start":
            road_by_id[rid].add_predecessor(
                element_id=jid, element_type=ElementType.JUNCTION, contact_point=None
            )
        else:
            road_by_id[rid].add_successor(
                element_id=jid, element_type=ElementType.JUNCTION, contact_point=None
            )

    if new_roads:
        log.info(
            "direct-junction completion: synthesised %d connecting road(s) "
            "for direct external-to-external transitions",
            len(new_roads),
        )
    return new_roads, next_id


def _connector_lanes(road: Road) -> List[Lane]:
    """The driving-side lanes of a connecting road's (only) lane section."""
    if road.lanes is None or not road.lanes.lane_sections:
        return []
    section = road.lanes.lane_sections[0]
    return [*section.left_lanes.values(), *section.right_lanes.values()]


def _make_connector(
    *,
    road_id: int,
    junction_id: int,
    in_road: Road,
    in_lane: int,
    out_road: Road,
    out_lane: int,
    traffic_rule: TrafficRule,
    min_segment_length: float,
) -> Optional[Road]:
    """A zero-length connecting road from ``in_road``'s end to ``out_road``'s start.

    It meets both lanes edge to edge where their :func:`_lane_end` is known,
    else their anchors (or the reference lines) with the incoming road's
    tangent; ``None`` when neither road end has geometry.
    """
    start = _lane_end(in_road, in_lane, at_start=False, traffic_rule=traffic_rule)
    end = _lane_end(out_road, out_lane, at_start=True, traffic_rule=traffic_rule)
    lane_geometry: Dict[str, float] = {}
    if start is not None and end is not None:
        start_xyz, end_xyz = start.xyz, end.xyz
        lane_geometry = {
            "start_heading": start.heading,
            "end_heading": end.heading,
            "lane_width": start.width,
            "end_lane_width": end.width,
        }
    else:
        start_xyz = _lane_anchor_xyz(
            in_road, in_lane, at_start=False, traffic_rule=traffic_rule
        )
        if start_xyz is None:
            start_xyz = in_road.reference_end_xyz
        end_xyz = _lane_anchor_xyz(
            out_road, out_lane, at_start=True, traffic_rule=traffic_rule
        )
        if end_xyz is None:
            end_xyz = out_road.reference_start_xyz
        if start_xyz is None or end_xyz is None:
            return None
    fallback_heading = 0.0
    if in_road.plan_view is not None:
        endpoint_with_h = _evaluate_planview_endpoint_with_heading(
            in_road.plan_view, at_start=False
        )
        if endpoint_with_h is not None:
            fallback_heading = endpoint_with_h[2]
    return _make_zero_length_connecting_road(
        road_id=road_id,
        junction_id=junction_id,
        incoming_road_id=in_road.id,
        outgoing_road_id=out_road.id,
        incoming_contact=ContactPoint.END,
        outgoing_contact=ContactPoint.START,
        start_xyz=start_xyz,
        end_xyz=end_xyz,
        min_segment_length=min_segment_length,
        traffic_rule=traffic_rule,
        from_lane=in_lane,
        to_lane=out_lane,
        fallback_heading=fallback_heading,
        **lane_geometry,
    )


def _merge_junctions_sharing_road_ends(
    ends_junctions: Dict[RoadEnd, Set[int]],
    junctions: List[Junction],
    all_roads: List[Road],
) -> Dict[int, int]:
    """Merge each divergence/merge junction that shares a road end into the other.

    A road whose lane forks or merges where another of its lanes turns into
    a junction ends in both the synthetic divergence/merge junction and the
    real one, but can link that end to one junction only. The synthetic
    junction's connections, connecting roads and road links move to the
    other junction (the real one, else the lowest id), and it is removed
    from ``junctions``. Two real junctions are left as they are.

    Returns ``merged junction id -> junction id it was merged into``.
    """
    junction_by_id = {j.id: j for j in junctions}

    def is_synthetic(jid: int) -> bool:
        return (junction_by_id[jid].name or "").startswith("divergence_")

    merged_into: Dict[int, int] = {}

    def resolve(jid: int) -> int:
        while jid in merged_into:
            jid = merged_into[jid]
        return jid

    for _road_end, jids in sorted(ends_junctions.items()):
        targets = sorted({resolve(j) for j in jids if j in junction_by_id})
        if len(targets) < 2:
            continue
        real = [j for j in targets if not is_synthetic(j)]
        target = real[0] if real else targets[0]
        for jid in targets:
            if jid != target and is_synthetic(jid):
                merged_into[jid] = target
    merged_into = {jid: resolve(jid) for jid in merged_into}
    if not merged_into:
        return merged_into

    for jid, target_id in sorted(merged_into.items()):
        target = junction_by_id[target_id]
        next_connection_id = max((c.id for c in target.connections), default=-1) + 1
        for connection in junction_by_id[jid].connections:
            connection.id = next_connection_id
            next_connection_id += 1
            target.connections.append(connection)
        log.info(
            "direct-junction completion: merged divergence/merge junction %d "
            "into junction %d, which shares a road end with it",
            jid,
            target_id,
        )
    for road in all_roads:
        if road.junction in merged_into:
            road.junction = merged_into[road.junction]
        if road.link is None:
            continue
        for element in (road.link.predecessor, road.link.successor):
            if (
                element is not None
                and element.element_type == ElementType.JUNCTION
                and element.element_id in merged_into
            ):
                element.element_id = merged_into[element.element_id]
    junctions[:] = [j for j in junctions if j.id not in merged_into]
    return merged_into


def link_lanes_to_synthetic_connectors(
    connectors: List[Road], all_roads: List[Road]
) -> None:
    """Give the lanes a synthetic connector joins lane links to it.

    A regular road that links an end to a junction carries, on each lane, a
    lane link to the connecting-road lane it continues in, which
    ``Road.set_all_lane_links`` reads from the lanelets. A synthetic
    connector (divergence/merge synthesis, direct-junction completion) has
    no lanelet, so a lane that only such connectors join got none. This
    sets them, where the lane has none and its road links that end to the
    connector's junction; run it after ``Road.set_all_lane_links``.
    """
    road_by_id = {r.id: r for r in all_roads}
    for connector in connectors:
        if connector.link is None:
            continue
        lanes = _connector_lanes(connector)
        if len(lanes) != 1:
            continue
        (connector_lane,) = lanes
        for element, lane_link, at_start in (
            (connector.link.predecessor, connector_lane.predecessor, False),
            (connector.link.successor, connector_lane.successor, True),
        ):
            if element is None or lane_link is None:
                continue
            road = road_by_id.get(element.element_id)
            if road is None or road.link is None or road.lanes is None:
                continue
            road_end = road.link.predecessor if at_start else road.link.successor
            if (
                road_end is None
                or road_end.element_type != ElementType.JUNCTION
                or road_end.element_id != connector.junction
                or not road.lanes.lane_sections
            ):
                continue
            section = road.lanes.lane_sections[0 if at_start else -1]
            lane = (
                section.left_lanes if lane_link.id > 0 else section.right_lanes
            ).get(lane_link.id)
            if lane is None:
                continue
            link = LaneLevelLaneLink(id=connector_lane.lane_id)
            if at_start and lane.predecessor is None:
                lane.predecessor = link
            elif not at_start and lane.successor is None:
                lane.successor = link
