"""Absorb roads shorter than they are wide into the road they continue."""

from typing import Dict, Tuple

import lanelet2


def absorb_short_lanelet_groups(
    lanelet_map: lanelet2.core.LaneletMap,
) -> Tuple[lanelet2.core.LaneletMap, Dict[int, int]]:
    """Not implemented yet: returns the map unchanged."""
    return lanelet_map, {}
