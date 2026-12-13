"""Absorb roads shorter than they are wide into the road they continue.

A road's reference line meets the roads before and after it tangent to
them.  Over a road a metre or two long whose bound runs a few degrees off
theirs, that makes it bend through an S, and an S that tight folds a border
as far from the line as the road is wide (road 6 of nishishinjuku: three
lanes 8.9 m wide, 1.6 m long, its bound 9 degrees off).  So before any road
is built, such a group of lanelets is merged lane for lane into the group it
continues, and the one road built from them has the other road's length to
take the bend in.

Only a group that is shorter than :attr:`GeometryConstants.short_road_length_to_width`
times its width and meets the group before or after it lane for lane is
absorbed: each of its lanelets has exactly one lanelet across that end, that
one has no other across it, and together they make the whole other group.
Its bounds must be its own (no lanelet outside the two groups uses them), so
merging them leaves every other lanelet's bounds as they were.

Each merged lanelet keeps the id, the tags and the bound tags of the longer
of its two lanelets, and the regulatory elements of both.  The ids of the
absorbed lanelets are returned with the lanelet they went into, so the
lanelet-to-road mapping can still answer for them.
"""

import itertools
import logging
from typing import Dict, Iterable, List, Optional, Set, Tuple

import lanelet2
import numpy as np
from lanelet2.core import Lanelet, LaneletMap, LineString3d
from lanelet2.routing import RoutingCostDistance, RoutingGraph

from .config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

#: An absorption: (earlier lanelet, later lanelet) for each lane, in the
#: direction of travel.
_LanePairs = List[Tuple[Lanelet, Lanelet]]


def _routing_graph(lanelet_map: LaneletMap) -> RoutingGraph:
    traffic_rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    return RoutingGraph(lanelet_map, traffic_rules, [RoutingCostDistance(0.0)])


def _road_groups(
    lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> List[Set[Lanelet]]:
    """The lanelet groups regular roads are built from (as in
    :meth:`Road.construct_from_lanelet_map`)."""
    from .junction import _filter_lanelets_outside_junction
    from .util import (
        CONVERTIBLE_LANELET_SUBTYPES,
        filter_lanelets_by_subtype,
        find_adjacent_groups,
        split_groups_by_divergent_connections,
    )

    road_lanelets = _filter_lanelets_outside_junction(
        filter_lanelets_by_subtype(
            list(lanelet_map.laneletLayer), CONVERTIBLE_LANELET_SUBTYPES
        )
    )
    if not road_lanelets:
        return []
    groups = find_adjacent_groups(lanelet_map, set(road_lanelets), routing_graph)
    return [
        set(group)
        for group in split_groups_by_divergent_connections(
            lanelet_map, groups, routing_graph
        )
    ]


def _xy(points: Iterable[lanelet2.core.Point3d]) -> np.ndarray:
    return np.array([[p.x, p.y] for p in points], dtype=float)


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def _group_length(group: Iterable[Lanelet]) -> float:
    """The length of the group's shortest bound."""
    return min(
        min(_polyline_length(_xy(ll.leftBound)), _polyline_length(_xy(ll.rightBound)))
        for ll in group
    )


def _group_width(group: Iterable[Lanelet], at_start: bool) -> float:
    """The width of the group across one end: the widest span of its bounds'
    end points there."""
    idx = 0 if at_start else -1
    ends = np.array(
        [
            [bound[idx].x, bound[idx].y]
            for ll in group
            for bound in (ll.leftBound, ll.rightBound)
        ]
    )
    return max(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(ends, 2))


def _lane_for_lane(
    group: Set[Lanelet],
    routing_graph: RoutingGraph,
    group_of: Dict[int, int],
    groups: List[Set[Lanelet]],
    forward: bool,
) -> Optional[_LanePairs]:
    """The lane pairs joining ``group`` to the group across its end (its
    successor if ``forward``), if that group continues it lane for lane."""
    pairs: _LanePairs = []
    partner: Optional[int] = None
    for lanelet in group:
        across = list(
            routing_graph.following(lanelet)
            if forward
            else routing_graph.previous(lanelet)
        )
        if len(across) != 1 or across[0].id not in group_of:
            return None
        other = across[0]
        back = list(
            routing_graph.previous(other) if forward else routing_graph.following(other)
        )
        if len(back) != 1 or back[0].id != lanelet.id:
            return None
        if partner is None:
            partner = group_of[other.id]
        elif group_of[other.id] != partner:
            return None
        pairs.append((lanelet, other) if forward else (other, lanelet))
    if partner is None or len(groups[partner]) != len(group):
        return None
    if any(ll in group for ll in groups[partner]):
        return None
    return pairs


def _bounds_are_their_own(lanelet_map: LaneletMap, pairs: _LanePairs) -> bool:
    """True if no lanelet outside the pairs uses their bounds."""
    members = {ll.id for pair in pairs for ll in pair}
    for pair in pairs:
        for lanelet in pair:
            for bound in (lanelet.leftBound, lanelet.rightBound):
                users = lanelet_map.laneletLayer.findUsages(bound)
                if any(user.id not in members for user in users):
                    return False
    return True


def _bounds_continue(pairs: _LanePairs) -> bool:
    """True if each later lanelet's bounds start where the earlier one's end."""
    tolerance = DEFAULT_CONFIG.preprocessing.merge_tolerance_default
    for first, second in pairs:
        for a, b in (
            (first.leftBound, second.leftBound),
            (first.rightBound, second.rightBound),
        ):
            end, start = a[-1], b[0]
            if np.hypot(end.x - start.x, end.y - start.y) > tolerance:
                return False
    return True


def _find_absorption(
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    groups: List[Set[Lanelet]],
    taken: Set[int],
) -> List[_LanePairs]:
    """The absorptions to make, no two of them sharing a group."""
    group_of = {ll.id: i for i, group in enumerate(groups) for ll in group}
    ratio = DEFAULT_CONFIG.geometry.short_road_length_to_width
    found: List[_LanePairs] = []
    used: Set[int] = set(taken)
    for index, group in enumerate(groups):
        if index in used:
            continue
        length = _group_length(group)
        for forward in (True, False):
            if length > ratio * _group_width(group, at_start=not forward):
                continue
            pairs = _lane_for_lane(group, routing_graph, group_of, groups, forward)
            if pairs is None:
                continue
            partner = group_of[(pairs[0][1] if forward else pairs[0][0]).id]
            if partner in used:
                continue
            if not _bounds_continue(pairs) or not _bounds_are_their_own(
                lanelet_map, pairs
            ):
                continue
            found.append(pairs)
            used.update((index, partner))
            break
    return found


class _IdSource:
    """Fresh ids above every id in the map."""

    def __init__(self, lanelet_map: LaneletMap) -> None:
        layers = (
            lanelet_map.pointLayer,
            lanelet_map.lineStringLayer,
            lanelet_map.polygonLayer,
            lanelet_map.laneletLayer,
            lanelet_map.areaLayer,
            lanelet_map.regulatoryElementLayer,
        )
        self._next = 1 + max((e.id for layer in layers for e in layer), default=0)

    def __call__(self) -> int:
        value = self._next
        self._next += 1
        return value


def _merge_pairs(
    pairs: _LanePairs,
    new_id: _IdSource,
    merged_bounds: Dict[Tuple[int, int], LineString3d],
) -> Tuple[List[Lanelet], Dict[int, int]]:
    """Merge each pair into one lanelet; bounds the lanes share stay shared."""
    first_longer = _group_length([p[0] for p in pairs]) > _group_length(
        [p[1] for p in pairs]
    )
    merged: List[Lanelet] = []
    aliases: Dict[int, int] = {}

    def bound(first: LineString3d, second: LineString3d) -> LineString3d:
        key = (first.id, second.id)
        if key not in merged_bounds:
            points = list(first) + list(second)[1:]
            line = LineString3d(new_id(), points)
            for k, v in (first if first_longer else second).attributes.items():
                line.attributes[k] = v
            merged_bounds[key] = line
        return merged_bounds[key]

    for first, second in pairs:
        kept, absorbed = (first, second) if first_longer else (second, first)
        lanelet = Lanelet(
            kept.id,
            bound(first.leftBound, second.leftBound),
            bound(first.rightBound, second.rightBound),
        )
        for k, v in kept.attributes.items():
            lanelet.attributes[k] = v
        seen: Set[int] = set()
        for source in (first, second):
            for element in source.regulatoryElements:
                if element.id not in seen:
                    seen.add(element.id)
                    lanelet.addRegulatoryElement(element)
        merged.append(lanelet)
        aliases[absorbed.id] = kept.id
    return merged, aliases


def _rebuild_map(
    lanelet_map: LaneletMap,
    replaced: Set[int],
    merged: List[Lanelet],
) -> LaneletMap:
    """A map with the ``replaced`` lanelets swapped for the ``merged`` ones,
    and everything else -- areas, regulatory elements, line strings and
    points not only used by the replaced lanelets -- carried over."""
    dropped_bounds: Set[int] = set()
    for lanelet in lanelet_map.laneletLayer:
        if lanelet.id in replaced:
            dropped_bounds.update((lanelet.leftBound.id, lanelet.rightBound.id))
    kept_bounds: Set[int] = set()
    for lanelet in lanelet_map.laneletLayer:
        if lanelet.id not in replaced:
            kept_bounds.update((lanelet.leftBound.id, lanelet.rightBound.id))
    dropped_bounds -= kept_bounds

    new_map = LaneletMap()
    for lanelet in lanelet_map.laneletLayer:
        if lanelet.id not in replaced:
            new_map.add(lanelet)
    for lanelet in merged:
        new_map.add(lanelet)
    for area in lanelet_map.areaLayer:
        new_map.add(area)
    for element in lanelet_map.regulatoryElementLayer:
        new_map.add(element)
    for line in lanelet_map.lineStringLayer:
        if line.id not in dropped_bounds:
            new_map.add(line)
    for polygon in lanelet_map.polygonLayer:
        new_map.add(polygon)
    for point in lanelet_map.pointLayer:
        new_map.add(point)
    return new_map


def absorb_short_lanelet_groups(
    lanelet_map: LaneletMap,
) -> Tuple[LaneletMap, Dict[int, int]]:
    """Merge every road too short for its width into the road it continues.

    Returns the map to build roads from -- ``lanelet_map`` itself when
    nothing is absorbed -- and, for every absorbed lanelet id, the id of
    the lanelet it now belongs to.  Repeats until no group qualifies, so a
    run of short groups ends up in one road.
    """
    aliases: Dict[int, int] = {}
    while True:
        routing_graph = _routing_graph(lanelet_map)
        groups = _road_groups(lanelet_map, routing_graph)
        absorptions = _find_absorption(lanelet_map, routing_graph, groups, set())
        if not absorptions:
            return lanelet_map, aliases
        new_id = _IdSource(lanelet_map)
        merged_bounds: Dict[Tuple[int, int], LineString3d] = {}
        replaced: Set[int] = set()
        merged: List[Lanelet] = []
        for pairs in absorptions:
            lanelets, new_aliases = _merge_pairs(pairs, new_id, merged_bounds)
            merged.extend(lanelets)
            replaced.update(ll.id for pair in pairs for ll in pair)
            logger.info(
                "Absorbing short lanelets %s into %s",
                sorted(new_aliases),
                sorted(new_aliases.values()),
            )
            for absorbed, kept in new_aliases.items():
                for earlier, target in list(aliases.items()):
                    if target == absorbed:
                        aliases[earlier] = kept
                aliases[absorbed] = kept
        lanelet_map = _rebuild_map(lanelet_map, replaced, merged)
