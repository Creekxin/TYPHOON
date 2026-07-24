"""Hybrid planner: switches between APF (far) and DWA (near typhoon).

The hybrid strategy leverages APF's computational efficiency for
long-range navigation and DWA's kinematic-awareness for tight
manoeuvring near the typhoon danger zone.
"""

from typing import Optional
import numpy as np
from loguru import logger

from typhoon_sim.core.ship import ShipState
from typhoon_sim.core.typhoon import TyphoonModel
from typhoon_sim.planners.base_planner import BasePlanner
from typhoon_sim.planners.apf_planner import APFPlanner
from typhoon_sim.planners.dwa_planner import DWAPlanner


class HybridPlanner(BasePlanner):
    """Adaptive strategy: APF for exploration, DWA for exploitation.

    When the ship is far from the typhoon (> transition_dist), APF
    provides fast gradient-descent guidance. Once within the transition
    zone, DWA takes over for kinematically-feasible fine control.
    """

    def __init__(
        self,
        transition_dist: float = 5.0,
        apf_kwargs: Optional[dict] = None,
        dwa_kwargs: Optional[dict] = None,
    ):
        super().__init__(name="Hybrid(APF→DWA)")
        self.transition_dist = transition_dist
        self.apf = APFPlanner(**(apf_kwargs or {}))
        self.dwa = DWAPlanner(**(dwa_kwargs or {}))

    def plan(
        self,
        ship_state: ShipState,
        typhoon: TyphoonModel,
        target: np.ndarray,
    ) -> Optional[tuple]:
        dist = np.hypot(ship_state.x - typhoon.x, ship_state.y - typhoon.y)

        if dist > self.transition_dist:
            logger.debug(f"Hybrid: APF mode (dist={dist:.1f} > {self.transition_dist})")
            return self.apf.plan(ship_state, typhoon, target)
        else:
            logger.debug(f"Hybrid: DWA mode (dist={dist:.1f} <= {self.transition_dist})")
            return self.dwa.plan(ship_state, typhoon, target)
