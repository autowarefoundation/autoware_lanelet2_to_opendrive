"""ReferenceLine implementation for OpenDRIVE conversion."""

import logging
import math
from typing import TYPE_CHECKING, List, Optional, Set, Tuple, Union

import lanelet2
import lxml.etree as ET
import numpy as np
from lanelet2.routing import RoutingGraph

from ..config import DEFAULT_CONFIG, CoordinateOffset
from ..cubic_spline_1d import CubicSpline1D
from ..spline import Splines

# Import enums directly to avoid circular import
from .elevation import Elevation, ElevationProfile
from .enums import LaneType
from .lane_elements import LaneWidth, road_mark_from_linestring_attrs

logger = logging.getLogger(__name__)


def _guard_heading_override(
    hdg_override: Optional[float], own_vel: np.ndarray, end_name: str
) -> Optional[float]:
    """Drop a heading override that strays too far from the boundary's tangent.

    Returns ``hdg_override`` unchanged when it lies within
    ``SplineConstants.max_heading_override_rad`` of ``own_vel``'s direction,
    and ``None`` otherwise so the fit falls back to its own tangent.
    """
    if hdg_override is None:
        return None
    own_hdg = float(np.arctan2(own_vel[1], own_vel[0]))
    dpsi = abs((hdg_override - own_hdg + np.pi) % (2.0 * np.pi) - np.pi)
    limit = DEFAULT_CONFIG.spline.max_heading_override_rad
    if dpsi > limit:
        logger.debug(
            "Ignoring %s heading override: %.2f deg from the boundary tangent "
            "(limit %.2f deg); keeping the position pin only",
            end_name,
            np.degrees(dpsi),
            np.degrees(limit),
        )
        return None
    return hdg_override


if TYPE_CHECKING:
    from ..centerline import Width1DSplineAdapter


def _boundary_end_direction(points_xy: np.ndarray, at_start: bool) -> np.ndarray:
    """Return the unit direction of a boundary polyline at one of its ends.

    Taken along the chord to the first vertex at least
    ``SplineConstants.resample_spacing`` from the end (or the far end of a
    shorter polyline), so a stub segment a few centimetres long does not
    decide it.  Points along the polyline at both ends.  Returns a zero
    vector for a degenerate polyline.
    """
    ordered = points_xy if at_start else points_xy[::-1]
    lookback = DEFAULT_CONFIG.spline.resample_spacing
    chord = np.zeros(2)
    for point in ordered[1:]:
        chord = point - ordered[0]
        if np.linalg.norm(chord) >= lookback:
            break
    length = float(np.linalg.norm(chord))
    if length < DEFAULT_CONFIG.geometry.epsilon:
        return np.zeros(2)
    direction = chord / length
    return direction if at_start else -direction


def _cut_slanted(lanelet: lanelet2.core.Lanelet, at_start: bool) -> bool:
    """True if ``lanelet`` is cut off on a slant at one end.

    Its two bounds run the same way there (within
    ``SplineConstants.max_end_edge_skew_rad`` of each other) while the end
    edge joining their end points is skewed more than that off square to
    them.  A lanelet whose bounds part ways at its end is turning within its
    own length: its edge is turned with the lane, not slanted.
    """
    if len(lanelet.leftBound) < 2 or len(lanelet.rightBound) < 2:
        return False
    left = np.array([[p.x, p.y] for p in lanelet.leftBound])
    right = np.array([[p.x, p.y] for p in lanelet.rightBound])
    left_dir = _boundary_end_direction(left, at_start)
    right_dir = _boundary_end_direction(right, at_start)
    if not np.any(left_dir) or not np.any(right_dir):
        return False
    limit = DEFAULT_CONFIG.spline.max_end_edge_skew_rad
    if _angle_between(left_dir, right_dir) > limit:
        return False
    idx = 0 if at_start else -1
    edge = right[idx] - left[idx]
    square = np.array([-edge[1], edge[0]])
    if not np.any(square):
        return False
    return _angle_between(square, left_dir + right_dir) > limit


def _slanted_edge_direction(
    lanelet: lanelet2.core.Lanelet,
    at_start: bool,
    routing_graph: Optional[RoutingGraph],
    border: str,
) -> Optional[np.ndarray]:
    """Direction to leave ``lanelet``'s end edge along, if it is a slanted cut.

    Two consecutive roads take their tangents at a shared edge from the
    same rule, so the decision belongs to the edge, not to one lanelet: the
    lanelets across it (``routing_graph``'s neighbours at that end) and
    their siblings on this side must all be cut on a slant
    (:func:`_cut_slanted`), and their ``border`` bounds -- the reference
    side, where the roads' reference lines meet -- must all run the same
    way, within ``SplineConstants.max_end_edge_skew_rad`` of each other.
    Returns the mean of those bounds' directions, in ``lanelet``'s own
    direction of travel, so every road at the edge leaves it along the
    same tangent.  Returns ``None`` otherwise: the edge is a real bend,
    which its perpendicular smooths, and the roads keep taking their
    tangents square to it.
    """
    if not _cut_slanted(lanelet, at_start):
        return None
    this_side = {lanelet.id: lanelet}
    across: List[lanelet2.core.Lanelet] = []
    if routing_graph is not None:
        across = list(
            routing_graph.previous(lanelet)
            if at_start
            else routing_graph.following(lanelet)
        )
        for other in across:
            for sibling in (
                routing_graph.following(other)
                if at_start
                else routing_graph.previous(other)
            ):
                this_side[sibling.id] = sibling
    members = [(m, at_start) for m in this_side.values()]
    members += [(m, not at_start) for m in across]
    if not all(_cut_slanted(m, end) for m, end in members):
        return None
    directions = [
        _boundary_end_direction(
            np.array([[p.x, p.y] for p in getattr(m, f"{border}Bound")]), end
        )
        for m, end in members
    ]
    if not all(np.any(d) for d in directions):
        return None
    limit = DEFAULT_CONFIG.spline.max_end_edge_skew_rad
    if any(_angle_between(directions[0], d) > limit for d in directions[1:]):
        return None
    mean = np.sum(directions, axis=0)
    return mean / float(np.linalg.norm(mean))


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle (radians) between two non-zero 2D vectors."""
    cosine = float(np.dot(a, b)) / (
        float(np.linalg.norm(a) * np.linalg.norm(b)) + DEFAULT_CONFIG.geometry.epsilon
    )
    return math.acos(max(-1.0, min(1.0, cosine)))


def resample_points_3d(points_3d: np.ndarray, spacing: float) -> np.ndarray:
    """Subdivide a boundary polyline so no segment is longer than ``spacing``.

    Every segment whose 2D (XY) length exceeds ``spacing`` is split into the
    smallest number of equal parts that brings it below the limit, and the
    inserted points are interpolated linearly in x, y **and** z against the
    2D cumulative arc length.  Because the interpolation is exactly the one
    the height spline performs on its own input
    (``np.interp`` over the XY arc length), adding these points leaves the
    elevation profile unchanged.

    Original vertices -- including the first and the last, which may carry a
    junction endpoint override -- are preserved verbatim, and points are only
    ever added, never dropped, so a densely digitised boundary is returned
    unchanged.

    Args:
        points_3d: (N, 3) array of [x, y, z] boundary points.
        spacing: Maximum allowed 2D distance between consecutive points (m).

    Returns:
        (M, 3) array with ``M >= N``, starting and ending on the input's
        first and last point.
    """
    if len(points_3d) < 2 or spacing <= 0:
        return points_3d

    segment_lengths = np.linalg.norm(np.diff(points_3d[:, :2], axis=0), axis=1)
    subdivisions = np.maximum(np.ceil(segment_lengths / spacing).astype(int), 1)
    if not np.any(subdivisions > 1):
        return points_3d

    pieces: List[np.ndarray] = []
    for start, end, count in zip(points_3d[:-1], points_3d[1:], subdivisions):
        fractions = (np.arange(count, dtype=float) / count)[:, np.newaxis]
        pieces.append(start + fractions * (end - start))
    pieces.append(points_3d[-1:])

    return np.concatenate(pieces, axis=0)


def _nearest_on_polyline(points_xy: np.ndarray, polyline_xy: np.ndarray) -> np.ndarray:
    """The point of the polyline *polyline_xy* nearest each of *points_xy*."""
    starts = polyline_xy[:-1][np.newaxis]
    segments = (polyline_xy[1:] - polyline_xy[:-1])[np.newaxis]
    lengths_sq = np.maximum(
        np.sum(segments**2, axis=2), DEFAULT_CONFIG.geometry.epsilon
    )
    rel = points_xy[:, np.newaxis] - starts
    t = np.clip(np.sum(rel * segments, axis=2) / lengths_sq, 0.0, 1.0)
    nearest = starts + t[..., np.newaxis] * segments
    closest = np.argmin(
        np.linalg.norm(points_xy[:, np.newaxis] - nearest, axis=2), axis=1
    )
    return nearest[np.arange(len(points_xy)), closest]


def _distances_to_polyline(
    points_xy: np.ndarray, polyline_xy: np.ndarray
) -> np.ndarray:
    """Distance (m) from each of *points_xy* to the polyline *polyline_xy*."""
    return np.linalg.norm(
        points_xy - _nearest_on_polyline(points_xy, polyline_xy), axis=1
    )


def _fold_products(
    points_xy: np.ndarray,
    tangents: np.ndarray,
    curvature: np.ndarray,
    far_xy: np.ndarray,
    lane_side: float,
    near_xy: Optional[np.ndarray],
) -> np.ndarray:
    """Curvature times offset for the border that folds first at each point.

    The far border lies towards the lanes, so turning towards them folds it.
    Where the line has moved into the lanes, the near border -- the bound
    *near_xy* the lanes start from, kept by the road's ``<laneOffset>`` --
    lies the other way, and turning away from the lanes folds it.
    """
    towards = lane_side * curvature
    products = towards * _distances_to_polyline(points_xy, far_xy)
    if near_xy is None or len(near_xy) < 2:
        return products
    nearest = _nearest_on_polyline(points_xy, near_xy)
    rel = nearest - points_xy
    # Positive where the near bound lies away from the lanes.
    away = -lane_side * (tangents[:, 0] * rel[:, 1] - tangents[:, 1] * rel[:, 0])
    away = away / np.maximum(
        np.linalg.norm(tangents, axis=1), DEFAULT_CONFIG.geometry.epsilon
    )
    return np.maximum(products, -towards * np.maximum(away, 0.0))


def _lane_side_curvature_width(
    points_xy: np.ndarray,
    far_xy: np.ndarray,
    lane_side: float,
    near_xy: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Curvature towards the lanes times the road's width at each interior
    vertex of the polyline *points_xy* (0 at its ends).

    The curvature is the vertex's turning angle over the mean length of its
    two segments, positive turning towards *lane_side* (+1: the lanes lie to
    the left, -1: to the right); the width is the distance to the far border
    *far_xy*.  Over 1 a border drawn as ``reference + t * normal`` folds.
    With *near_xy*, the bound the lanes start from, a vertex turning away
    from the lanes where that bound lies away from them counts too
    (``_fold_products``).
    """
    products = np.zeros(len(points_xy))
    if len(points_xy) < 3 or len(far_xy) < 2:
        return products
    before = points_xy[1:-1] - points_xy[:-2]
    after = points_xy[2:] - points_xy[1:-1]
    turn = np.arctan2(
        before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
        np.sum(before * after, axis=1),
    )
    spacing = 0.5 * (np.linalg.norm(before, axis=1) + np.linalg.norm(after, axis=1))
    curvature = turn / np.maximum(spacing, DEFAULT_CONFIG.geometry.epsilon)
    products[1:-1] = _fold_products(
        points_xy[1:-1], before + after, curvature, far_xy, lane_side, near_xy
    )
    return products


def _cap_lane_side_curvature(
    points_xy: np.ndarray,
    far_xy: np.ndarray,
    lane_side: float,
    start_dir: np.ndarray,
    end_dir: np.ndarray,
    limit: float,
) -> Optional[np.ndarray]:
    """*points_xy* smoothed where they bend towards the lanes more tightly
    than the road is wide, or ``None`` where they do not.

    OpenDRIVE draws a border ``t`` from the reference line as
    ``reference + t * normal``: where the line bends towards the lanes with
    a radius under ``t`` that border runs backwards, a hook.  The bound the
    reference line follows can bend that tightly while the lane does not (a
    kerb corner in it, the far bound smooth), and so can the line's last
    metre, turning to the direction its end is held to (*start_dir*,
    *end_dir*: the end edge's or the neighbouring road's) from a bound that
    leaves at another.

    Wherever curvature towards the lanes times the distance to the far
    border *far_xy* passes *limit*, the vertices around it (as far either
    side as the road is wide) are replaced by the smoothest line through the
    rest -- the one with the least squared second differences, so the turn
    spreads along it -- and while any vertex still passes *limit* the window
    grows, round its new violations and then twice as far, up to the whole
    line.  A road with a ``<laneOffset>`` keeps its borders on its bounds
    however far the line moves.  Two ghost points beyond each end, along its
    held direction, and the end points themselves do not move, so the road
    still meets its neighbours where and how it did.
    """
    if len(points_xy) < 3:
        return None
    eps = DEFAULT_CONFIG.geometry.epsilon
    spacing = float(np.mean(np.linalg.norm(np.diff(points_xy, axis=0), axis=1)))
    start_unit = np.asarray(start_dir, dtype=float)
    start_unit = start_unit / max(float(np.linalg.norm(start_unit)), eps)
    end_unit = np.asarray(end_dir, dtype=float)
    end_unit = end_unit / max(float(np.linalg.norm(end_unit)), eps)
    # Two ghosts a side, so the second differences at the end points see
    # the held directions.
    original = np.vstack(
        [
            points_xy[0] - 2.0 * spacing * start_unit,
            points_xy[0] - spacing * start_unit,
            points_xy,
            points_xy[-1] + spacing * end_unit,
            points_xy[-1] + 2.0 * spacing * end_unit,
        ]
    ).astype(float)
    # The lanes start from the bound the points are drawn along.
    near_xy = np.asarray(points_xy, dtype=float)

    def measure(points: np.ndarray) -> np.ndarray:
        # The first and last real points are 2 and -3; the end vertices
        # count.  A curve leaving an end along its held direction makes the
        # turn there within half the first segment, not the whole of it: the
        # spline fitted through the points bends about twice as tightly at
        # the end vertex as its turn over the spacing says.  And it cannot
        # turn there at all, away from the lanes or towards them: it
        # overshoots, and the S it draws to come back bends towards the
        # lanes.  (Not where the bound leaves its end far off the held
        # direction -- the end edge cut along the lane: spreading that turn
        # would sweep the line across the lanes.)
        interior = points[1:-1]
        values = _lane_side_curvature_width(interior, far_xy, lane_side, near_xy)
        towards = _lane_side_curvature_width(interior, far_xy, lane_side)
        for index, either_way in ((1, start_either_way), (-2, end_either_way)):
            values[index] = 2.0 * (abs(towards[index]) if either_way else values[index])
        return values

    def turn_angle(held: np.ndarray, leaving: np.ndarray) -> float:
        return abs(
            math.atan2(
                held[0] * leaving[1] - held[1] * leaving[0], float(held @ leaving)
            )
        )

    heading_limit = DEFAULT_CONFIG.spline.lane_side_curvature_max_end_turn_rad
    start_either_way = (
        turn_angle(start_unit, points_xy[1] - points_xy[0]) <= heading_limit
    )
    end_either_way = (
        turn_angle(end_unit, points_xy[-1] - points_xy[-2]) <= heading_limit
    )

    products = measure(original)
    if not np.any(products > limit):
        return None
    fixed = np.zeros(len(original), dtype=bool)
    fixed[:3] = fixed[-3:] = True
    count = len(original)
    rows = np.arange(count - 2)
    second_difference = np.zeros((count - 2, count))
    second_difference[rows, rows] = 1.0
    second_difference[rows, rows + 1] = -2.0
    second_difference[rows, rows + 2] = 1.0

    def dilate(mask: np.ndarray, reach: int) -> np.ndarray:
        grown = np.zeros_like(mask)
        for index in np.flatnonzero(mask):
            grown[max(0, index - reach) : index + reach + 1] = True
        return grown

    window = np.zeros(count, dtype=bool)
    # One weight per second difference (row k bends vertex k + 1, whose
    # product is ``products[k]``).
    weights = np.ones(count - 2)
    max_weight_step = DEFAULT_CONFIG.spline.lane_side_curvature_max_weight_step
    smoothed = original
    scale = 1
    for _ in range(DEFAULT_CONFIG.spline.lane_side_curvature_max_iterations):
        over = np.zeros(count, dtype=bool)
        over[1:-1] = products > limit
        if not np.any(over):
            break
        reach = int(
            math.ceil(
                float(np.max(_distances_to_polyline(smoothed[over], far_xy)))
                / max(spacing, eps)
            )
        )
        grown = (window | dilate(over, reach * scale)) & ~fixed
        if np.array_equal(grown, window):
            if not np.all(window | fixed):
                scale *= 2
                continue
            # The whole line is free and still passes the limit: the least
            # squares put the turn where it is cheapest to bend, often in
            # the metre next to a held end.  Weigh the second differences
            # that pass it more, so the turn moves to where the road has
            # room for it.
            passing = products > limit
            weights[passing] *= np.minimum(
                (products[passing] / limit) ** 2, max_weight_step
            )
        window = grown
        smoothed = original.copy()
        root_weights = np.sqrt(weights)[:, None]
        solution, *_ = np.linalg.lstsq(
            root_weights * second_difference[:, window],
            -(root_weights * second_difference[:, ~window]) @ original[~window],
            rcond=None,
        )
        smoothed[window] = solution
        products = measure(smoothed)
    if np.any(products > limit):
        logger.debug(
            "Reference line still bends towards its lanes more tightly than "
            "they are wide after smoothing (curvature x width %.2f)",
            float(np.max(products)),
        )
    return smoothed[2:-2]


def _spline_lane_side_curvature_width(
    spline: Splines,
    far_xy: np.ndarray,
    lane_side: float,
    near_xy: Optional[np.ndarray] = None,
) -> float:
    """The largest curvature towards the lanes times the distance to the far
    border *far_xy* along the fitted *spline*, sampled every 10 cm (and,
    with *near_xy*, turning away from them times the distance to that bound;
    ``_fold_products``)."""
    count = max(3, int(math.ceil(spline.total_length / 0.1)) + 1)
    samples = np.linspace(0.0, spline.total_length, count)
    points = np.array([spline.evaluate(s)[:2] for s in samples])
    first = np.array([spline.evaluate(s, derivative=1)[:2] for s in samples])
    second = np.array([spline.evaluate(s, derivative=2)[:2] for s in samples])
    speed = np.maximum(np.linalg.norm(first, axis=1), DEFAULT_CONFIG.geometry.epsilon)
    curvature = (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / speed**3
    return float(
        np.max(_fold_products(points, first, curvature, far_xy, lane_side, near_xy))
    )


class ReferenceLine:
    """
    OpenDRIVE reference line representation.

    The reference line is the center line of a road and serves as the basis
    for defining lane geometry in OpenDRIVE format. It contains a Lane
    instance for compatibility but is specifically designed for reference line purposes.
    """

    def __init__(
        self,
        centerline_2d: Splines,
        height_spline: CubicSpline1D,
        elevation_offset: float = 0.0,
    ):
        """
        Initialize a ReferenceLine with a 2D centerline spline and height spline.

        Args:
            centerline_2d: 2D spline (XY coordinates only) representing the reference line
            height_spline: 1D spline mapping XY arc length (s) to relative elevation (z)
            elevation_offset: Absolute elevation (z coordinate) at the road start point (s=0)
        """
        self.centerline_2d: Splines = centerline_2d
        self.height_spline: CubicSpline1D = height_spline

        # Store the absolute elevation at the road start point (s=0)
        # This is needed for calculating signal z_offsets correctly
        self.elevation_offset = elevation_offset

        # Set when the line was smoothed away from the bound its lanes start
        # from: the road's <laneOffset> back to that bound (s -> signed
        # offset along the left normal).  Its lanes' widths are then
        # measured along the line's normal too.
        self.lane_offset: Optional["Width1DSplineAdapter"] = None
        # The bound the lanes start from, kept when the line has a
        # ``lane_offset``: the road measures both again over its plan
        # view's length (``plan_view_length``) once it has one.
        self.lane_offset_anchor_xy: Optional[np.ndarray] = None
        self.plan_view_length: Optional[float] = None

        # Create a Lane instance for the reference line
        # Import here to avoid circular import
        from .lane import Lane

        # Reference line always has lane_id = 0 and type = none for center lane
        self._lane = Lane(
            lane_id=0,
            lane_type=LaneType.NONE,
            level=False,
        )

    @staticmethod
    def construct_from_lanelet_groups(
        lanelet_map: lanelet2.core.LaneletMap,
        lanelet_group: Union[
            Set[lanelet2.core.Lanelet],
            List[lanelet2.core.Lanelet],
            lanelet2.core.LaneletLayer,
        ],
        traffic_rule: Optional[str] = None,
        routing_graph: Optional[RoutingGraph] = None,
        start_xyz_override: Optional[Tuple[float, float, float]] = None,
        end_xyz_override: Optional[Tuple[float, float, float]] = None,
        offset: CoordinateOffset = CoordinateOffset(),
        start_hdg_override: Optional[float] = None,
        end_hdg_override: Optional[float] = None,
    ) -> "ReferenceLine":
        """
        Construct a ReferenceLine from a group of Lanelet2 lanelets.

        Args:
            lanelet_map: The Lanelet2 map containing the lanelets
            lanelet_group: List of lanelets representing lanes in a road
            traffic_rule: Traffic handedness - "RHT" (Right-Hand Traffic) or "LHT" (Left-Hand Traffic).
                         Defaults to "RHT" if not specified.
                         Both RHT and LHT use leftmost lanelet's left boundary as reference line.
                         The road@rule attribute indicates the traffic direction.
            routing_graph: Optional pre-built routing graph for the same
                ``lanelet_map``. Reused when supplied; a fresh graph is built
                only when ``None``.
            start_xyz_override: Optional (x, y, z) world-frame coordinate that
                replaces the first sampled point of the reference line before
                spline fitting.  Used by the junction phase to pin a
                connecting road's s=0 endpoint to the incoming road's
                endpoint (junction endpoint fidelity).
            end_xyz_override: Optional (x, y, z) world-frame coordinate that
                replaces the last sampled point of the reference line before
                spline fitting.  Used by the junction phase to pin a
                connecting road's s=length endpoint to the outgoing road's
                endpoint.
            offset: Coordinate offset to subtract from extracted boundary
                points. Defaults to a zero offset.
            start_hdg_override: Optional world-frame tangent angle (radians)
                that replaces the *direction* of the fitted spline's s=0
                boundary constraint.  The position override above makes the
                connecting road start at the right point; without this it
                then leaves along its own lanelet's tangent, and OpenDRIVE
                lane borders (``reference(s) + t * normal(s)``) fan out from
                the shared point by ``2 * w * sin(dpsi / 2)`` — the whole of
                the residual ``lane_smoothness`` gap at junction boundaries.
            end_hdg_override: The s=length counterpart of
                ``start_hdg_override``.

        Returns:
            ReferenceLine instance constructed from the center of the lanelet group
        """
        if not lanelet_group:
            raise ValueError("Lanelet group cannot be empty")

        # Sort the lanelets from left to right
        from ..util import sort_adjacent_groups

        sorted_lanelets = sort_adjacent_groups(
            lanelet_map, lanelet_group, routing_graph
        )

        # Normalize traffic_rule to uppercase, default to RHT
        traffic_rule_normalized = (traffic_rule or "RHT").upper()

        # Validate traffic_rule
        if traffic_rule_normalized not in ("RHT", "LHT"):
            raise ValueError(
                f"Invalid traffic_rule: '{traffic_rule}'. Must be 'RHT' or 'LHT'."
            )

        # Select reference lanelet and boundary based on traffic rule
        if traffic_rule_normalized == "RHT":
            # RHT: Use leftmost lanelet's left boundary.
            # All lanes extend to the right (negative IDs) from this line.
            reference_lanelet = sorted_lanelets[0]
            border = "left"
            boundary = reference_lanelet.leftBound
        else:  # LHT
            # LHT: Use rightmost (innermost) lanelet's right boundary.
            # In LHT, traffic is on the left side of the road.  The innermost lane is
            # adjacent to the road centre divider, whose edge is the rightBound of the
            # rightmost lanelet.  All lanes extend to the left (positive IDs) from
            # this line, matching the OpenDRIVE convention for LHT roads.
            reference_lanelet = sorted_lanelets[-1]
            border = "right"
            boundary = reference_lanelet.rightBound

        # Log reference line selection
        logger.debug(f"Traffic rule: {traffic_rule_normalized}")
        logger.debug(f"Reference lanelet ID: {reference_lanelet.id}")
        logger.debug(f"Using boundary: {border}")
        logger.debug(f"Number of sorted lanelets: {len(sorted_lanelets)}")

        # Extract 3D points directly from the selected boundary (no 3D spline needed)
        # This avoids the 3D-to-2D arc length mapping issues on steep slopes
        from ..util import extract_points_3d

        points_3d = extract_points_3d(boundary, offset=offset)
        logger.debug(f"Boundary points count: {len(points_3d)}")
        logger.debug(
            f"First point (original): [{points_3d[0, 0]:.3f}, {points_3d[0, 1]:.3f}, {points_3d[0, 2]:.3f}]"
        )
        logger.debug(
            f"Last point (original): [{points_3d[-1, 0]:.3f}, {points_3d[-1, 1]:.3f}, {points_3d[-1, 2]:.3f}]"
        )

        # Track if we reversed the boundary points (needed later for velocity vectors)
        boundary_reversed = False

        # Verify and correct boundary direction for LHT (legacy check, no longer needed)
        # Both RHT and LHT now use leftBound, which is in correct direction
        if traffic_rule_normalized == "LHT" and border == "right":
            # Get lanelet centerline direction vector (road direction)
            # Use first and last points of centerline
            centerline_points_list = []
            for point in reference_lanelet.centerline:
                centerline_points_list.append([point.x, point.y])
            centerline_points: np.ndarray = np.array(centerline_points_list)

            if len(centerline_points) >= 2:
                # Centerline direction: from first to last point
                centerline_dir = centerline_points[-1] - centerline_points[0]
                centerline_dir_norm = centerline_dir / (
                    np.linalg.norm(centerline_dir) + 1e-10
                )

                # Boundary direction: from first to last point
                boundary_dir = points_3d[-1, :2] - points_3d[0, :2]
                boundary_dir_norm = boundary_dir / (
                    np.linalg.norm(boundary_dir) + 1e-10
                )

                # Check if directions align (dot product should be positive)
                dot_product = np.dot(centerline_dir_norm, boundary_dir_norm)

                logger.debug(f"Centerline direction: {centerline_dir_norm}")
                logger.debug(f"Boundary direction: {boundary_dir_norm}")
                logger.debug(f"Direction alignment (dot product): {dot_product:.4f}")

                # If dot product is negative, boundary is reversed
                if dot_product < 0:
                    logger.warning(
                        f"LHT rightBound direction is reversed (dot product={dot_product:.4f}). "
                        "Reversing point order to align with road direction."
                    )
                    points_3d = points_3d[::-1]  # Reverse point order
                    boundary_reversed = True
                    logger.debug(
                        f"First point (corrected): [{points_3d[0, 0]:.3f}, {points_3d[0, 1]:.3f}, {points_3d[0, 2]:.3f}]"
                    )
                    logger.debug(
                        f"Last point (corrected): [{points_3d[-1, 0]:.3f}, {points_3d[-1, 1]:.3f}, {points_3d[-1, 2]:.3f}]"
                    )
                else:
                    logger.debug(
                        f"LHT rightBound direction is correct (dot product={dot_product:.4f})"
                    )

        # Apply world-frame endpoint overrides (junction endpoint fidelity).
        # These are set by the junction phase so that a connecting road's first
        # and last points become exactly the world-frame endpoint of the
        # linked incoming / outgoing road reference line.  The spline fitter
        # enforces hard position constraints at s=0 and s=length, so the
        # resulting paramPoly3 will land exactly on these world coordinates.
        if start_xyz_override is not None:
            override = np.asarray(start_xyz_override, dtype=float)
            if override.shape != (3,):
                raise ValueError(
                    f"start_xyz_override must have shape (3,), got {override.shape}"
                )
            points_3d = points_3d.copy()
            points_3d[0] = override
        if end_xyz_override is not None:
            override = np.asarray(end_xyz_override, dtype=float)
            if override.shape != (3,):
                raise ValueError(
                    f"end_xyz_override must have shape (3,), got {override.shape}"
                )
            if start_xyz_override is None:
                points_3d = points_3d.copy()
            points_3d[-1] = override

        # Densify the polyline before fitting.  The spline below is fitted to
        # these points and its control-point count is derived from their
        # number, so a coarsely digitised boundary (Lanelet2 gaps of tens of
        # metres are common) produces an under-parameterised fit that is
        # unconstrained between vertices and bows metres off the polyline.
        # Resampling only inserts points, so the endpoint overrides applied
        # above survive verbatim and dense boundaries are untouched.
        points_3d = resample_points_3d(
            points_3d, DEFAULT_CONFIG.spline.resample_spacing
        )
        logger.debug(f"Boundary points after resampling: {len(points_3d)}")

        # Calculate XY cumulative distances (2D arc length) directly from points
        xy_distances = np.linalg.norm(np.diff(points_3d[:, :2], axis=0), axis=1)
        xy_arc_lengths = np.concatenate(([0], np.cumsum(xy_distances)))

        # Get elevation offset (absolute Z at s=0)
        elevation_offset = points_3d[0, 2]

        # Extract the selected boundary as 2D spline (XY only) for reference line geometry
        # Use corrected points_3d for spline fitting
        from ..centerline import _calculate_centerline_velocity_vector

        # Get velocity vectors for boundary endpoints
        start_vel = np.array(
            _calculate_centerline_velocity_vector(reference_lanelet, at_start=True)[:2]
        )
        end_vel = np.array(
            _calculate_centerline_velocity_vector(reference_lanelet, at_start=False)[:2]
        )

        # If we reversed the boundary points, also reverse the velocity vectors
        if boundary_reversed:
            start_vel, end_vel = -end_vel, -start_vel
            logger.debug("Reversed velocity vectors to match reversed boundary points")

        # A lanelet cut off on a slant does not say which way the road runs
        # at that end: leave its end edge along the bounds instead of square
        # to it.  The directions are in the lanelet's own direction of
        # travel; ``boundary_reversed`` swaps its ends with the reference
        # line's and turns them round.
        slanted_start = _slanted_edge_direction(
            reference_lanelet, True, routing_graph, border
        )
        slanted_end = _slanted_edge_direction(
            reference_lanelet, False, routing_graph, border
        )
        if boundary_reversed:
            slanted_start, slanted_end = (
                None if slanted_end is None else -slanted_end,
                None if slanted_start is None else -slanted_start,
            )
        if slanted_start is not None:
            start_vel = slanted_start
        if slanted_end is not None:
            end_vel = slanted_end

        # Apply the heading overrides (direction half of the junction contact
        # contract).  These must come *after* the reversal above: they are
        # stated in the frame of the emitted reference line, which is what
        # ``boundary_reversed`` has just settled.  ``Splines`` scales its
        # velocity targets by ``t_max`` internally and its own estimates are
        # unit vectors, so a unit vector is the right magnitude to hand it.
        # An override too far from the boundary's own tangent is dropped
        # (the position pin stays): forcing it would bend the line into an
        # S-curve, which is worse than the border gap it would close.
        start_hdg_override = _guard_heading_override(
            start_hdg_override, start_vel, "start"
        )
        end_hdg_override = _guard_heading_override(end_hdg_override, end_vel, "end")
        if start_hdg_override is not None:
            start_vel = np.array(
                [np.cos(start_hdg_override), np.sin(start_hdg_override)],
                dtype=float,
            )
        if end_hdg_override is not None:
            end_vel = np.array(
                [np.cos(end_hdg_override), np.sin(end_hdg_override)], dtype=float
            )

        # Keep every border from folding: where the line would bend towards
        # the lanes more tightly than the road is wide (a kerb corner in the
        # bound, or its end turning to the direction it is held to), it runs
        # smoother than the bound, and a <laneOffset> keeps the lanes on it.
        # The far border is the outermost lanelet's far bound; the lanes lie
        # right of the line in RHT, left in LHT.  The fitted
        # spline rounds the smoothed points a little tighter than they bend,
        # so it is checked itself and, while over the limit, the points are
        # smoothed against a tighter one (a few rounds at most).  Sidewalks
        # and shoulders too: their borders are drawn the same way.
        far_bound = (
            sorted_lanelets[-1].rightBound
            if traffic_rule_normalized == "RHT"
            else sorted_lanelets[0].leftBound
        )
        far_xy = extract_points_3d(far_bound, offset=offset)[:, :2]
        lane_side = -1.0 if traffic_rule_normalized == "RHT" else 1.0
        limit = DEFAULT_CONFIG.spline.max_lane_side_curvature_width
        target = limit
        fit_points = points_3d
        # The bound's vertices can lie a metre apart: too coarse to spread a
        # turn over, and a spline fitted through so few rounds it tighter.
        # A smoothed line is drawn through vertices closer together.
        dense_points = resample_points_3d(
            points_3d, DEFAULT_CONFIG.spline.lane_side_curvature_spacing
        )
        # Only a line that would fold is smoothed: the cap measures a
        # polyline, whose turn at a held end it counts as if the spline made
        # it within a vertex, so a line held a degree or two off its bound
        # would be smoothed (and given a <laneOffset>) for nothing.
        centerline_2d = Splines(
            points_3d[:, :2],
            start_vel=start_vel,
            end_vel=end_vel,
            num_control_points=None,
            hard_constraint_weight=DEFAULT_CONFIG.spline.endpoint_pin_weight,
        )
        plain_product = _spline_lane_side_curvature_width(
            centerline_2d, far_xy, lane_side, points_3d[:, :2]
        )
        rounds = (
            DEFAULT_CONFIG.spline.lane_side_curvature_fit_rounds
            if plain_product > limit
            else 0
        )
        # The line as drawn is the first candidate: smoothing that bends no
        # less is not kept.
        best_fit: Optional[Tuple[float, Splines, np.ndarray]] = (
            plain_product,
            centerline_2d,
            points_3d,
        )
        for _ in range(rounds):
            capped_xy = _cap_lane_side_curvature(
                dense_points[:, :2], far_xy, lane_side, start_vel, end_vel, target
            )
            if capped_xy is not None:
                fit_points = dense_points.copy()
                fit_points[:, :2] = capped_xy

            # Create B-spline directly from corrected points, with its ends
            # pinned.  A road meets its neighbours only where its reference
            # line lands on its boundary's ends (or on the junction phase's
            # endpoint overrides, which can sit a few decimetres from the
            # next input point).  With the default weight mix (hard=80,
            # soft=20) the LSQ solver trades centimetres of endpoint error
            # for a better data fit -- up to 10-20 cm at an override, and
            # 7 cm at the end of a lanelet that turns within its own length
            # (road 203 of nishishinjuku) -- and that error is a gap at the
            # contact.  ``endpoint_pin_weight`` (1e4) gives sub-millimetre
            # endpoint accuracy while keeping the interior within ~1 cm of
            # the default-weight fit; a much larger weight (e.g. 1e6)
            # distorts the interior enough that the geometric lanelet→road
            # matcher (road_lanelet_geo_mapping) assigns neighbouring
            # lanelets to a different road, breaking conversion-vs-geo
            # cross-validation.
            centerline_2d = Splines(
                fit_points[:, :2],  # Use corrected XY points
                start_vel=start_vel,
                end_vel=end_vel,
                num_control_points=None,
                hard_constraint_weight=DEFAULT_CONFIG.spline.endpoint_pin_weight,
            )
            if capped_xy is None:
                break
            product = _spline_lane_side_curvature_width(
                centerline_2d, far_xy, lane_side, dense_points[:, :2]
            )
            if best_fit is None or product < best_fit[0]:
                best_fit = (product, centerline_2d, fit_points)
            if product <= limit:
                break
            target *= 0.75
        # A tighter target the line cannot reach (its ends held) can leave
        # it worse than a looser one did: keep the round that bent least.
        if best_fit is not None:
            _, centerline_2d, fit_points = best_fit
        # A smoothed line no longer runs along the bound its lanes start
        # from: the road carries a <laneOffset> back to that bound, and its
        # lanes' widths are measured along the line's normal, so the borders
        # stay where Lanelet2 draws them.
        lane_offset = None
        lane_offset_anchor_xy = None
        if fit_points is not points_3d:
            lane_offset_anchor_xy = points_3d[:, :2].copy()
            from ..centerline import estimate_lane_offset_along_normals

            lane_offset = estimate_lane_offset_along_normals(
                centerline_2d, points_3d[:, :2]
            )
        points_3d = fit_points

        # Generate height_spline: mapping from XY arc length (s) to relative elevation (z)
        # Use the original point Z-coordinates directly (no 3D spline sampling needed)
        z_values = points_3d[:, 2]
        relative_elevations_raw = z_values - elevation_offset

        # Resample to desired density (0.1m intervals) for height spline
        total_length_2d = centerline_2d.total_length
        if lane_offset is not None:
            # A smoothed line is shorter than the bound it was smoothed from:
            # its points' heights are spread along its own length, so the
            # road's ends keep the bound's end heights.
            smoothed_steps = np.linalg.norm(np.diff(points_3d[:, :2], axis=0), axis=1)
            xy_arc_lengths = np.concatenate(([0.0], np.cumsum(smoothed_steps)))
            xy_arc_lengths *= total_length_2d / max(
                float(xy_arc_lengths[-1]), DEFAULT_CONFIG.geometry.epsilon
            )
        num_samples = max(10, int(np.ceil(total_length_2d / 0.1)) + 1)
        xy_arc_lengths_resampled = np.linspace(0, total_length_2d, num_samples)

        # Interpolate z-coordinates at resampled positions
        relative_elevations = np.interp(
            xy_arc_lengths_resampled, xy_arc_lengths, relative_elevations_raw
        )

        # Create height_spline mapping XY arc length -> relative elevation
        height_spline = CubicSpline1D(
            xy_arc_lengths_resampled, relative_elevations, bc_type="not-a-knot"
        )

        # Create the ReferenceLine instance with 2D centerline, height spline, and elevation offset
        reference_line = ReferenceLine(
            centerline_2d=centerline_2d,
            height_spline=height_spline,
            elevation_offset=elevation_offset,
        )
        reference_line.lane_offset = lane_offset
        reference_line.lane_offset_anchor_xy = lane_offset_anchor_xy

        # Derive the center-lane road mark from the boundary LineString used
        # for this reference line. For RHT the reference is the leftmost
        # lanelet's leftBound; for LHT it is the rightmost lanelet's
        # rightBound. Fall back to solid/white when no attributes are
        # available.
        try:
            boundary_attrs = dict(boundary.attributes)
        except (AttributeError, TypeError):  # pragma: no cover - defensive
            boundary_attrs = {}
        rm = road_mark_from_linestring_attrs(
            s_offset=0.0,
            attrs=boundary_attrs,
            is_lht=(traffic_rule_normalized == "LHT"),
        )
        reference_line._lane._add_road_mark(rm)

        return reference_line

    @property
    def widths(self) -> List[LaneWidth]:
        """Access to lane widths."""
        return self._lane.widths

    @property
    def road_marks(self) -> List:
        """Access to road marks."""
        return self._lane.road_marks

    @property
    def lane_id(self) -> int:
        """Access to lane ID."""
        return self._lane.lane_id

    @property
    def lane_type(self) -> LaneType:
        """Access to lane type."""
        return self._lane.lane_type

    @property
    def level(self) -> bool:
        """Access to lane level."""
        return self._lane.level

    def get_elevation_profile(
        self, geometry_s_values: list[float] | None = None
    ) -> ElevationProfile:
        """
        Get elevation profile from the reference line.

        The elevation profile uses XY-plane arc length (2D projection) to match ParamPoly3
        geometry coordinates, ensuring that s-coordinates are consistent between the
        reference line geometry and elevation profile.

        Args:
            geometry_s_values: Optional list of s-coordinates for segment boundaries.
                If provided, elevation segments will be aligned with these boundaries
                (typically from ParamPoly3 geometries) to ensure consistency.
                If None, uses the internal height_spline segment boundaries.

        Returns:
            ElevationProfile object containing elevation segments with polynomial coefficients
        """
        if geometry_s_values is None:
            # Fallback: use height_spline segments directly
            elevation_segments = self.height_spline.get_segments()
            elevations = [
                Elevation(s=s_offset, a=a + self.elevation_offset, b=b, c=c, d=d)
                for s_offset, a, b, c, d in elevation_segments
            ]
        else:
            # Create elevation segments aligned with geometry boundaries
            # Use cubic Hermite interpolation to compute polynomial coefficients
            elevations = []
            for i in range(len(geometry_s_values)):
                s_start = geometry_s_values[i]
                s_end = (
                    geometry_s_values[i + 1]
                    if i + 1 < len(geometry_s_values)
                    else self.height_spline.total_length
                )
                segment_length = s_end - s_start

                if segment_length <= 0:
                    continue

                # Evaluate height_spline at segment boundaries
                # Get relative elevation and derivatives
                z_start = self.height_spline.evaluate(s_start, derivative=0)
                dz_start = self.height_spline.evaluate(s_start, derivative=1)
                z_end = self.height_spline.evaluate(s_end, derivative=0)
                dz_end = self.height_spline.evaluate(s_end, derivative=1)

                # Compute cubic polynomial coefficients using Hermite interpolation
                # z(ds) = a + b*ds + c*ds^2 + d*ds^3, where ds = s - s_start
                # Boundary conditions:
                #   z(0) = z_start, z(L) = z_end
                #   z'(0) = dz_start, z'(L) = dz_end
                L = segment_length

                a = z_start
                b = dz_start
                c = (3 * (z_end - z_start) / L - 2 * dz_start - dz_end) / L
                d = (2 * (z_start - z_end) / L + dz_start + dz_end) / (L * L)

                # Add elevation_offset to 'a' to convert to absolute z-coordinate
                elevations.append(
                    Elevation(
                        s=s_start,
                        a=a + self.elevation_offset,
                        b=b,
                        c=c,
                        d=d,
                    )
                )

        return ElevationProfile(elevations=elevations)

    def to_xml(self) -> ET.Element:
        """Convert to XML element via the internal lane."""
        return self._lane.to_xml()

    def __repr__(self) -> str:
        """String representation of the reference line."""
        return f"ReferenceLine(widths={len(self.widths)}, marks={len(self.road_marks)})"
