"""Tests for divergence/merge synthesis (issue #291)."""

import inspect
import math
from unittest.mock import MagicMock

import pytest


from autoware_lanelet2_to_opendrive.config import DEFAULT_CONFIG
from autoware_lanelet2_to_opendrive.divergence import (
    DivergenceSide,
    DivergenceSite,
    DivergenceSynthesisResult,
    SanityGateInputs,
    SynthesisOutput,
    apply_divergence_synthesis,
    collect_divergence_sites,
    sanity_gate_passes,
    synthesise_junction_for_site,
)
from autoware_lanelet2_to_opendrive.opendrive.enums import (
    ContactPoint,
    ElementType,
    LaneType,
    TrafficRule,
)
from autoware_lanelet2_to_opendrive.opendrive.lane import Lane
from autoware_lanelet2_to_opendrive.opendrive.lane_elements import LaneWidth
from autoware_lanelet2_to_opendrive.opendrive.lane_section import LaneSection
from autoware_lanelet2_to_opendrive.opendrive.lane_sections import Lanes
from autoware_lanelet2_to_opendrive.opendrive.road import (
    Road,
    _evaluate_planview_endpoint_with_heading,
    _resolve_candidate_road_ids,
)


def test_geometry_constants_expose_divergence_thresholds():
    """Sanity gate and epsilon-floor live on GeometryConstants."""
    geom = DEFAULT_CONFIG.geometry
    assert geom.divergence_endpoint_tolerance == 0.5
    assert geom.divergence_min_segment_length == 0.01


class _StubLanelet:
    def __init__(self, lanelet_id: int, has_turn_direction: bool = False):
        self.id = lanelet_id
        self.attributes = {"turn_direction": "left"} if has_turn_direction else {}


def test_resolve_candidate_road_ids_returns_all_distinct_regular_road_ids():
    groups = [{_StubLanelet(10), _StubLanelet(11)}, {_StubLanelet(20)}]
    mapping = {10: 1, 11: 1, 20: 2}

    result = _resolve_candidate_road_ids(groups, mapping)

    assert result == [1, 2]


def test_resolve_candidate_road_ids_returns_empty_when_any_group_has_turn_direction():
    groups = [
        {_StubLanelet(10)},
        {_StubLanelet(99, has_turn_direction=True)},
    ]
    mapping = {10: 1, 99: 5}

    # When any group is a real-junction lanelet group, defer to the existing
    # turn_direction junction pipeline by returning an empty list.
    assert _resolve_candidate_road_ids(groups, mapping) == []


def test_resolve_candidate_road_ids_preserves_order_of_first_appearance():
    groups = [{_StubLanelet(20)}, {_StubLanelet(10), _StubLanelet(11)}]
    mapping = {10: 1, 11: 1, 20: 2}

    assert _resolve_candidate_road_ids(groups, mapping) == [2, 1]


def test_construct_from_lanelet_map_returns_deferred_candidate_dicts():
    """The signature must include deferred predecessor/successor candidate maps."""
    sig = inspect.signature(Road.construct_from_lanelet_map)
    return_annotation = str(sig.return_annotation).replace(" ", "")
    assert (
        "ConstructedRoadsResult" in return_annotation
        or "Tuple[List[" in return_annotation
    )
    docstring = Road.construct_from_lanelet_map.__doc__ or ""
    assert "deferred" in docstring.lower()


def test_divergence_site_records_side_and_candidates():
    site = DivergenceSite(
        road_id=185,
        side=DivergenceSide.SUCCESSOR,
        candidate_road_ids=[186, 187, 188],
    )
    assert site.road_id == 185
    assert site.side is DivergenceSide.SUCCESSOR
    assert site.candidate_road_ids == [186, 187, 188]
    assert site.is_divergence is True  # successor side with N>=2 candidates


def test_collect_divergence_sites_emits_one_site_per_deferred_entry():
    sites = collect_divergence_sites(
        deferred_predecessor_candidates={11: [1, 2]},
        deferred_successor_candidates={185: [186, 187, 188]},
    )

    sides = {(s.road_id, s.side, tuple(s.candidate_road_ids)) for s in sites}
    assert sides == {
        (11, DivergenceSide.PREDECESSOR, (1, 2)),
        (185, DivergenceSide.SUCCESSOR, (186, 187, 188)),
    }


def test_collect_divergence_sites_skips_singleton_or_empty_lists():
    sites = collect_divergence_sites(
        deferred_predecessor_candidates={5: [9], 6: []},
        deferred_successor_candidates={},
    )
    assert sites == []


def test_collect_divergence_sites_handles_road_with_both_sides_deferred():
    sites = collect_divergence_sites(
        deferred_predecessor_candidates={42: [1, 2]},
        deferred_successor_candidates={42: [3, 4, 5]},
    )

    sides = {s.side for s in sites}
    assert sides == {DivergenceSide.PREDECESSOR, DivergenceSide.SUCCESSOR}
    assert all(s.road_id == 42 for s in sites)


def _site():
    return DivergenceSite(
        road_id=185,
        side=DivergenceSide.SUCCESSOR,
        candidate_road_ids=[186, 187, 188],
    )


def test_sanity_gate_passes_when_all_three_checks_clear():
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={
            186: (0.0, 0.0, 0.0),
            187: (0.1, 0.0, 0.0),
            188: (0.2, 0.0, 0.0),
        },
        lane_pairs=[(-1, 186, -1), (-2, 187, -1), (-3, 188, -1)],
        all_successor_lanelet_road_ids={186, 187, 188},
    )

    ok, reason = sanity_gate_passes(_site(), inputs, endpoint_tolerance=0.5)
    assert ok is True
    assert reason == ""


def test_sanity_gate_fails_on_endpoint_distance():
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={
            186: (5.0, 0.0, 0.0),
            187: (0.0, 0.0, 0.0),
            188: (0.0, 0.0, 0.0),
        },
        lane_pairs=[(-1, 186, -1), (-2, 187, -1), (-3, 188, -1)],
        all_successor_lanelet_road_ids={186, 187, 188},
    )

    ok, reason = sanity_gate_passes(_site(), inputs, endpoint_tolerance=0.5)
    assert ok is False
    assert "endpoint" in reason


def test_sanity_gate_fails_on_lane_collision():
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={
            186: (0.0, 0.0, 0.0),
            187: (0.0, 0.0, 0.0),
            188: (0.0, 0.0, 0.0),
        },
        lane_pairs=[(-1, 186, -1), (-2, 186, -1)],  # two source lanes -> same target
        all_successor_lanelet_road_ids={186, 187, 188},
    )

    ok, reason = sanity_gate_passes(_site(), inputs, endpoint_tolerance=0.5)
    assert ok is False
    assert "lane" in reason


def test_sanity_gate_fails_on_orphan_successor_lanelet_road():
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={
            186: (0.0, 0.0, 0.0),
            187: (0.0, 0.0, 0.0),
            188: (0.0, 0.0, 0.0),
        },
        lane_pairs=[(-1, 186, -1), (-2, 187, -1), (-3, 188, -1)],
        all_successor_lanelet_road_ids={186, 187, 188, 999},  # 999 is orphan
    )

    ok, reason = sanity_gate_passes(_site(), inputs, endpoint_tolerance=0.5)
    assert ok is False
    assert "orphan" in reason or "exhaustive" in reason


def test_sanity_gate_fails_when_candidate_has_no_lane_pairs():
    """Every candidate road must contribute at least one lane pair (#291 review)."""
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={
            186: (0.0, 0.0, 0.0),
            187: (0.0, 0.0, 0.0),
            188: (0.0, 0.0, 0.0),
        },
        # Road 188 has no lane pair.
        lane_pairs=[(-1, 186, -1), (-2, 187, -1)],
        all_successor_lanelet_road_ids={186, 187, 188},
    )
    ok, reason = sanity_gate_passes(_site(), inputs, endpoint_tolerance=0.5)
    assert ok is False
    assert "188" in reason or "lane pair" in reason


def test_synthesise_divergence_emits_one_connecting_road_per_lane_pair():
    site = DivergenceSite(
        road_id=185,
        side=DivergenceSide.SUCCESSOR,
        candidate_road_ids=[186, 187, 188],
    )
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={
            186: (0.0, 0.0, 0.0),
            187: (0.0, 0.0, 0.0),
            188: (0.0, 0.0, 0.0),
        },
        lane_pairs=[(-1, 186, -1), (-2, 187, -1), (-3, 188, -1)],
        all_successor_lanelet_road_ids={186, 187, 188},
    )

    out: SynthesisOutput = synthesise_junction_for_site(
        site=site,
        inputs=inputs,
        starting_connecting_road_id=200,
        junction_id=2000,
        traffic_rule=TrafficRule.RHT,
        min_segment_length=0.01,
    )

    # 1 junction
    assert out.junction.id == 2000
    assert len(out.junction.connections) == 3

    # 3 connecting roads, contiguous IDs from 200
    assert [r.id for r in out.connecting_roads] == [200, 201, 202]
    for r in out.connecting_roads:
        assert r.junction == 2000
        assert r.length >= 0.01
        assert r.link.predecessor.element_id == 185
        assert r.link.predecessor.element_type == ElementType.ROAD
        assert r.link.predecessor.contact_point == ContactPoint.END
        assert r.link.successor.element_type == ElementType.ROAD

    # Lane links inside connections preserve the source-lane ordering.
    incoming_to_connecting = [
        (
            c.incoming_road,
            c.connecting_road,
            c.lane_links[0].from_lane,
            c.lane_links[0].to_lane,
        )
        for c in out.junction.connections
    ]
    assert (185, 200, -1, -1) in incoming_to_connecting
    assert (185, 201, -2, -1) in incoming_to_connecting
    assert (185, 202, -3, -1) in incoming_to_connecting

    # Source road link patch returned for the caller to apply.
    assert out.deferred_link_patch == ("successor", 185, 2000)


def test_synthesise_merge_sets_predecessor_link_on_each_candidate():
    site = DivergenceSite(
        road_id=42,
        side=DivergenceSide.PREDECESSOR,
        candidate_road_ids=[10, 11],
    )
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={10: (0.0, 0.0, 0.0), 11: (0.0, 0.0, 0.0)},
        lane_pairs=[(-1, 10, -1), (-2, 11, -1)],
        all_successor_lanelet_road_ids={10, 11},
    )

    out = synthesise_junction_for_site(
        site=site,
        inputs=inputs,
        starting_connecting_road_id=300,
        junction_id=3000,
        traffic_rule=TrafficRule.RHT,
        min_segment_length=0.01,
    )

    # For merge, incoming roads of the connecting road = candidates,
    # successor = the merged road (42).
    for r in out.connecting_roads:
        assert r.link.successor.element_id == 42
        assert r.link.successor.contact_point == ContactPoint.START
        assert r.link.predecessor.element_id in {10, 11}
        assert r.link.predecessor.contact_point == ContactPoint.END

    assert out.deferred_link_patch == ("predecessor", 42, 3000)


def _build_road_stub(
    road_id: int,
    end_xyz=(0.0, 0.0, 0.0),
    start_xyz=(0.0, 0.0, 0.0),
):
    r = MagicMock(
        spec=[
            "id",
            "reference_start_xyz",
            "reference_end_xyz",
            "link",
            "add_successor",
            "add_predecessor",
            "plan_view",
            "sorted_lanelet_ids",
            "evaluate_lane_anchor_xyz",
        ]
    )
    r.id = road_id
    r.reference_start_xyz = start_xyz
    r.reference_end_xyz = end_xyz
    # Lane-aware anchor metadata is intentionally absent so the driver
    # falls back to the road reference endpoint (the synthesiser tests
    # the per-lane override path through the integration suite, not here).
    r.plan_view = None
    r.sorted_lanelet_ids = None
    r.link = MagicMock()
    r.link.predecessor = None
    r.link.successor = None
    return r


def test_apply_divergence_synthesis_happy_path_emits_objects_and_patches_link(
    monkeypatch,
):
    sites = [
        DivergenceSite(
            road_id=185,
            side=DivergenceSide.SUCCESSOR,
            candidate_road_ids=[186, 187, 188],
        )
    ]
    roads_by_id = {
        185: _build_road_stub(185, end_xyz=(10.0, 0.0, 0.0)),
        186: _build_road_stub(186, start_xyz=(10.0, 0.0, 0.0)),
        187: _build_road_stub(187, start_xyz=(10.0, 0.0, 0.0)),
        188: _build_road_stub(188, start_xyz=(10.0, 0.0, 0.0)),
    }

    def fake_lane_pairs(
        site, _roads_by_id, _lanelet_map, _routing_graph, _lanelet_to_road
    ):
        # Bypass the real routing-graph walk: hand back the lane mapping the
        # spec assumes for Road 185.
        return [(-1, 186, -1), (-2, 187, -1), (-3, 188, -1)], {186, 187, 188}

    monkeypatch.setattr(
        "autoware_lanelet2_to_opendrive.divergence._lane_pairs_for_site",
        fake_lane_pairs,
    )

    result = apply_divergence_synthesis(
        sites=sites,
        roads_by_id=roads_by_id,
        lanelet_map=MagicMock(),
        routing_graph=MagicMock(),
        lanelet_to_road=MagicMock(),
        traffic_rule=TrafficRule.RHT,
        starting_connecting_road_id=200,
        starting_junction_id=2000,
        endpoint_tolerance=0.5,
        min_segment_length=0.01,
    )

    assert isinstance(result, DivergenceSynthesisResult)
    assert len(result.junctions) == 1
    assert len(result.connecting_roads) == 3
    # The source road's deferred successor link was patched.
    assert roads_by_id[185].add_successor.called


def test_apply_divergence_synthesis_falls_back_on_gate_failure(monkeypatch):
    sites = [
        DivergenceSite(
            road_id=185,
            side=DivergenceSide.SUCCESSOR,
            candidate_road_ids=[186, 187, 188],
        )
    ]
    roads_by_id = {
        185: _build_road_stub(185, end_xyz=(0.0, 0.0, 0.0)),
        186: _build_road_stub(186, start_xyz=(99.0, 0.0, 0.0)),  # endpoint mismatch
        187: _build_road_stub(187, start_xyz=(0.0, 0.0, 0.0)),
        188: _build_road_stub(188, start_xyz=(0.0, 0.0, 0.0)),
    }
    monkeypatch.setattr(
        "autoware_lanelet2_to_opendrive.divergence._lane_pairs_for_site",
        lambda *_a, **_kw: (
            [(-1, 186, -1), (-2, 187, -1), (-3, 188, -1)],
            {186, 187, 188},
        ),
    )

    result = apply_divergence_synthesis(
        sites=sites,
        roads_by_id=roads_by_id,
        lanelet_map=MagicMock(),
        routing_graph=MagicMock(),
        lanelet_to_road=MagicMock(),
        traffic_rule=TrafficRule.RHT,
        starting_connecting_road_id=200,
        starting_junction_id=2000,
        endpoint_tolerance=0.5,
        min_segment_length=0.01,
    )

    # No synthetic junction emitted; source road took the first candidate as its
    # road-level successor (single-road fallback).
    assert result.junctions == []
    assert result.connecting_roads == []
    roads_by_id[185].add_successor.assert_called_once()
    args, kwargs = roads_by_id[185].add_successor.call_args
    assert kwargs["element_type"] == ElementType.ROAD
    assert kwargs["element_id"] == 186


def _anchored_road_stub(road_id, anchors, start_xyz, end_xyz):
    """A road stub whose lanes have anchors: ``anchors[(lane_id, at_start)]``.

    RHT: lane ``-k`` is at ``sorted_index`` ``k - 1``.
    """
    r = _build_road_stub(road_id, end_xyz=end_xyz, start_xyz=start_xyz)
    lane_count = max(-lane_id for lane_id, _ in anchors)
    r.sorted_lanelet_ids = list(range(lane_count))
    r.evaluate_lane_anchor_xyz = lambda sorted_index, at_start: anchors.get(
        (-(sorted_index + 1), at_start)
    )
    return r


def test_apply_divergence_synthesis_gates_on_lane_anchors_not_reference_lines(
    monkeypatch,
):
    """A merge whose roads meet lane to lane, but not reference line to reference line.

    Road 10's lane -1 continues as lane -1 of road 42 and road 11's lane -1
    as lane -2, so road 11's reference line ends a lane width (3 m) from
    road 42's while its lane meets road 42's exactly (Nishishinjuku roads
    26 and 152 into road 27). Gating on the reference lines fell back to
    linking road 42 to road 10 only, leaving road 11 linked one way, to a
    road that does not link back.
    """
    sites = [
        DivergenceSite(
            road_id=42,
            side=DivergenceSide.PREDECESSOR,
            candidate_road_ids=[10, 11],
        )
    ]
    roads_by_id = {
        42: _anchored_road_stub(
            42,
            {(-1, True): (0.0, 0.0, 0.0), (-2, True): (0.0, -3.0, 0.0)},
            start_xyz=(0.0, 0.0, 0.0),
            end_xyz=(50.0, 0.0, 0.0),
        ),
        10: _anchored_road_stub(
            10,
            {(-1, False): (0.0, 0.0, 0.0)},
            start_xyz=(-50.0, 0.0, 0.0),
            end_xyz=(0.0, 0.0, 0.0),
        ),
        11: _anchored_road_stub(
            11,
            {(-1, False): (0.0, -3.0, 0.0)},
            start_xyz=(-50.0, -3.0, 0.0),
            end_xyz=(0.0, -3.0, 0.0),
        ),
    }
    monkeypatch.setattr(
        "autoware_lanelet2_to_opendrive.divergence._lane_pairs_for_site",
        lambda *_a, **_kw: ([(-1, 10, -1), (-2, 11, -1)], {10, 11}),
    )

    result = apply_divergence_synthesis(
        sites=sites,
        roads_by_id=roads_by_id,
        lanelet_map=MagicMock(),
        routing_graph=MagicMock(),
        lanelet_to_road=MagicMock(),
        traffic_rule=TrafficRule.RHT,
        starting_connecting_road_id=200,
        starting_junction_id=2000,
        endpoint_tolerance=0.5,
        min_segment_length=0.01,
    )

    assert len(result.junctions) == 1
    assert len(result.connecting_roads) == 2
    for road_id in (10, 11):
        kwargs = roads_by_id[road_id].add_successor.call_args.kwargs
        assert kwargs["element_type"] == ElementType.JUNCTION
    kwargs = roads_by_id[42].add_predecessor.call_args.kwargs
    assert kwargs["element_type"] == ElementType.JUNCTION


def _lane_section_stub(widths):
    """A lane section whose right lanes ``-1, -2, ...`` have constant ``widths``."""
    section = LaneSection(s_offset=0.0)
    for index, width in enumerate(widths):
        lane = Lane(lane_id=-(index + 1), lane_type=LaneType.DRIVING)
        lane.widths.append(LaneWidth(s_offset=0.0, a=width))
        section.right_lanes[lane.lane_id] = lane
    return section


def _posed_road_stub(road_id, pose, widths, *, at_start, length=20.0):
    """A one-ended road stub: its lanes' anchor ``pose`` = ``(x, y, z, heading)``.

    Every lane gets the same anchor; the tests use lane -1 only.
    """
    xyz = pose[:3]
    r = _build_road_stub(road_id, end_xyz=xyz, start_xyz=xyz)
    r.sorted_lanelet_ids = list(range(len(widths)))
    r.evaluate_lane_anchor_xyz = lambda sorted_index, at_start: xyz
    r.evaluate_lane_anchor_pose = lambda sorted_index, at_start: pose
    r.lanes = Lanes(lane_sections=[_lane_section_stub(widths)])
    r.length = length
    return r


def test_divergence_connectors_meet_their_lanes_edge_to_edge(monkeypatch):
    """A synthetic connector leaves along its lanes' tangent, at their widths.

    Road 1's lane forks into roads 2 and 3, whose lanes start where road 1's
    ends, but for 12 mm of fitting noise across the road (Nishishinjuku road
    154 into roads 26 and 152). Heading the connector along the vector
    between the anchors turned its lane across the road, and its 3.5 m
    default width matched neither lane, so neither lane border met.
    """
    heading = 0.19
    normal = (-math.sin(heading), math.cos(heading))
    fork = (100.0, 50.0, 2.0)
    noisy = (fork[0] + 0.012 * normal[0], fork[1] + 0.012 * normal[1], fork[2])
    roads_by_id = {
        1: _posed_road_stub(1, (*fork, heading), [3.3], at_start=False),
        2: _posed_road_stub(2, (*noisy, heading), [3.25], at_start=True),
        3: _posed_road_stub(3, (*noisy, heading + 0.02), [3.2], at_start=True),
    }
    sites = [
        DivergenceSite(
            road_id=1, side=DivergenceSide.SUCCESSOR, candidate_road_ids=[2, 3]
        )
    ]
    monkeypatch.setattr(
        "autoware_lanelet2_to_opendrive.divergence._lane_pairs_for_site",
        lambda *_a, **_kw: ([(-1, 2, -1), (-1, 3, -1)], {2, 3}),
    )

    result = apply_divergence_synthesis(
        sites=sites,
        roads_by_id=roads_by_id,
        lanelet_map=MagicMock(),
        routing_graph=MagicMock(),
        lanelet_to_road=MagicMock(),
        traffic_rule=TrafficRule.RHT,
        starting_connecting_road_id=200,
        starting_junction_id=2000,
        endpoint_tolerance=0.5,
        min_segment_length=0.01,
    )

    assert len(result.connecting_roads) == 2
    for connector in result.connecting_roads:
        out_road = roads_by_id[connector.link.successor.element_id]
        out_heading = out_road.evaluate_lane_anchor_pose(0, True)[3]
        out_width = out_road.lanes.lane_sections[0].right_lanes[-1].widths[0].a
        (geometry,) = connector.plan_view.geometries
        (lane,) = connector.lanes.lane_sections[0].right_lanes.values()
        (width,) = lane.widths

        # Leaves road 1 along its tangent, at its lane's width ...
        assert geometry.hdg == pytest.approx(heading, abs=1e-9)
        assert (geometry.x, geometry.y) == pytest.approx(fork[:2], abs=1e-9)
        assert width.a == pytest.approx(3.3, abs=1e-9)
        # ... and arrives on the outgoing lane along its tangent, at its width.
        end = _evaluate_planview_endpoint_with_heading(
            connector.plan_view, at_start=False
        )
        assert end[:2] == pytest.approx(noisy[:2], abs=1e-6)
        assert end[2] == pytest.approx(out_heading, abs=1e-6)
        assert width.a + width.b * connector.length == pytest.approx(
            out_width, abs=1e-9
        )


def test_sanity_gate_fails_on_lane_anchor_distance():
    """Lane anchors further apart than the tolerance fail the gate."""
    inputs = SanityGateInputs(
        endpoint_road=(0.0, 0.0, 0.0),
        endpoints_candidates={186: (0.0, 0.0, 0.0), 187: (0.0, 0.0, 0.0)},
        lane_pairs=[(-1, 186, -1), (-2, 187, -1)],
        all_successor_lanelet_road_ids={186, 187},
        lane_pair_endpoints={
            (-1, 186, -1): ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            (-2, 187, -1): ((0.0, -3.0, 0.0), (0.0, -2.0, 0.0)),
        },
    )
    site = DivergenceSite(
        road_id=185, side=DivergenceSide.SUCCESSOR, candidate_road_ids=[186, 187]
    )

    ok, reason = sanity_gate_passes(site, inputs, endpoint_tolerance=0.5)
    assert ok is False
    assert "187" in reason


def test_apply_divergence_synthesis_gives_sites_sharing_a_road_end_one_junction(
    monkeypatch,
):
    """A fork and a merge at the same place make one junction.

    Road 33's lane forks into roads 34 and 35 (a divergence at road 33's
    end), and road 34 also takes road 32's two lanes (a merge at road 34's
    start): Nishishinjuku roads 32-35. A junction per site linked road 33's
    end and road 34's start to two junctions each, of which a road can name
    only one, so each junction held connecting roads to or from a road that
    did not link back to it.
    """
    merge = DivergenceSite(
        road_id=34, side=DivergenceSide.PREDECESSOR, candidate_road_ids=[33, 32]
    )
    divergence = DivergenceSite(
        road_id=33, side=DivergenceSide.SUCCESSOR, candidate_road_ids=[34, 35]
    )
    roads_by_id = {road_id: _build_road_stub(road_id) for road_id in (32, 33, 34, 35)}
    lane_pairs = {
        34: ([(-1, 33, -1), (-2, 32, -1), (-3, 32, -2)], {32, 33}),
        33: ([(-1, 34, -1), (-1, 35, -1)], {34, 35}),
    }
    monkeypatch.setattr(
        "autoware_lanelet2_to_opendrive.divergence._lane_pairs_for_site",
        lambda site, *_a, **_kw: lane_pairs[site.road_id],
    )

    result = apply_divergence_synthesis(
        sites=[merge, divergence],
        roads_by_id=roads_by_id,
        lanelet_map=MagicMock(),
        routing_graph=MagicMock(),
        lanelet_to_road=MagicMock(),
        traffic_rule=TrafficRule.RHT,
        starting_connecting_road_id=200,
        starting_junction_id=2000,
        endpoint_tolerance=0.5,
        min_segment_length=0.01,
    )

    assert len(result.junctions) == 1
    junction = result.junctions[0]
    # Road 33's lane into road 34 is one lane transition, described by both
    # sites: it gets one connecting road.
    transitions = {
        (
            road.link.predecessor.element_id,
            road.lanes.lane_sections[0].right_lanes[-1].predecessor.id,
            road.link.successor.element_id,
            road.lanes.lane_sections[0].right_lanes[-1].successor.id,
        )
        for road in result.connecting_roads
    }
    assert len(transitions) == len(result.connecting_roads)
    assert transitions == {
        (32, -1, 34, -2),
        (32, -2, 34, -3),
        (33, -1, 34, -1),
        (33, -1, 35, -1),
    }
    assert [road.id for road in result.connecting_roads] == [200, 201, 202, 203]
    assert sorted(c.connecting_road for c in junction.connections) == [
        200,
        201,
        202,
        203,
    ]
    assert sorted(c.id for c in junction.connections) == [0, 1, 2, 3]
    # Every road at the node links to that junction, and only to it.
    for road_id, method in (
        (32, "add_successor"),
        (33, "add_successor"),
        (34, "add_predecessor"),
        (35, "add_predecessor"),
    ):
        calls = getattr(roads_by_id[road_id], method).call_args_list
        assert calls, (road_id, method)
        assert {(c.kwargs["element_type"], c.kwargs["element_id"]) for c in calls} == {
            (ElementType.JUNCTION, junction.id)
        }, (road_id, method)


def _poly3_end_heading(geometry) -> float:
    """Tangent angle of a ``paramPoly3`` at its far end."""
    from autoware_lanelet2_to_opendrive.opendrive.geometry import (
        PARAM_RANGE_NORMALIZED,
    )

    p = 1.0 if geometry.pRange == PARAM_RANGE_NORMALIZED else geometry.length
    du = geometry.bU + 2.0 * geometry.cU * p + 3.0 * geometry.dU * p * p
    dv = geometry.bV + 2.0 * geometry.cV * p + 3.0 * geometry.dV * p * p
    return geometry.hdg + math.atan2(dv, du)


@pytest.mark.parametrize("chord", [0.004, 0.017])
def test_a_connector_arrives_along_the_outgoing_lane_however_short(chord):
    """Coincident anchors still turn the connector onto the outgoing tangent.

    A connector between anchors closer than ``min_segment_length`` used to
    be a straight segment along the incoming tangent.  Where the two lanes
    meet at an angle (road 300 into road 299 on nishishinjuku: 13.4 deg) the
    straight connector meets the outgoing lane at that angle, and a lane
    4.9 m wide then misses it by 1.1 m at its far border.  Only a connector
    whose anchors happened to be 1 cm apart or more turned.
    """
    from autoware_lanelet2_to_opendrive.divergence import (
        _hermite_connector_geometry,
    )

    turn = math.radians(13.4)
    geometry = _hermite_connector_geometry(
        (0.0, 0.0, 0.0), (chord, 0.0, 0.0), 0.0, turn, 0.01
    )

    assert geometry.hdg == pytest.approx(0.0)
    assert _poly3_end_heading(geometry) == pytest.approx(turn, abs=1e-6)
    assert geometry.length >= 0.01


def _poly3_max_curvature(geometry, samples: int = 201) -> float:
    """Largest |curvature| (1/m) of a ``paramPoly3`` segment."""
    end = 1.0 if geometry.pRange == "normalized" else geometry.length
    worst = 0.0
    for i in range(samples):
        p = end * i / (samples - 1)
        du = geometry.bU + 2.0 * geometry.cU * p + 3.0 * geometry.dU * p**2
        dv = geometry.bV + 2.0 * geometry.cV * p + 3.0 * geometry.dV * p**2
        ddu = 2.0 * geometry.cU + 6.0 * geometry.dU * p
        ddv = 2.0 * geometry.cV + 6.0 * geometry.dV * p
        worst = max(worst, abs(du * ddv - dv * ddu) / math.hypot(du, dv) ** 3)
    return worst


def test_lateral_anchor_noise_does_not_fold_a_short_connector():
    """Anchors 1 cm apart and 1.1 mm aside do not fold the connector's lane.

    Road 147 into road 78 on nishishinjuku: the lanelets continue without a
    bend (0.05 deg), but the two roads' lane anchors sit 1 cm apart and
    1.1 mm aside.  The Hermite curve through both then is an S whose
    curvature (about 66 1/m) times the 2.9 m lane width is far above 1, so
    the lane's far border runs backwards (the connecting road 337).  A
    millimetre is fitting noise, well inside the 5 cm endpoint tolerance:
    the connector drops it rather than fold.
    """
    from autoware_lanelet2_to_opendrive.divergence import (
        _make_zero_length_connecting_road,
    )

    lane_width = 2.9
    end_xyz = (0.00994, 0.00112, 0.0)
    road = _make_zero_length_connecting_road(
        road_id=1,
        junction_id=2,
        incoming_road_id=3,
        outgoing_road_id=4,
        incoming_contact=ContactPoint.END,
        outgoing_contact=ContactPoint.START,
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=end_xyz,
        min_segment_length=0.01,
        traffic_rule=TrafficRule.RHT,
        from_lane=-1,
        to_lane=-1,
        lane_width=lane_width,
        start_heading=0.0,
        end_heading=0.0,
        end_lane_width=lane_width,
    )
    geometry = road.plan_view.geometries[0]

    assert _poly3_max_curvature(geometry) * lane_width < 1.0
    p = 1.0 if geometry.pRange == "normalized" else geometry.length
    u = geometry.aU + geometry.bU * p + geometry.cU * p**2 + geometry.dU * p**3
    v = geometry.aV + geometry.bV * p + geometry.cV * p**2 + geometry.dV * p**3
    end = (
        geometry.x + u * math.cos(geometry.hdg) - v * math.sin(geometry.hdg),
        geometry.y + u * math.sin(geometry.hdg) + v * math.cos(geometry.hdg),
    )
    assert math.dist(end, end_xyz[:2]) < 0.005
