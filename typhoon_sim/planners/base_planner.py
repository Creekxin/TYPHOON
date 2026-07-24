"""Planner abstract base — Strategy Pattern."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from typhoon_sim.core.ship import ShipState
from typhoon_sim.core.typhoon import TyphoonModel


@dataclass
class PlannerResult:
    trajectory: np.ndarray   # (N, 2) world-frame waypoints
    cmd_speed: float         # chosen forward speed [m/s]
    cmd_angular_vel: float   # chosen yaw rate [rad/s]
    cost: float              # aggregate evaluation cost
    planner_name: str


class BasePlanner(ABC):
    """Abstract strategy for path planning under typhoon risk."""

    def __init__(self, name: str = "BasePlanner"):
        self.name = name

    @abstractmethod
    def plan(
        self,
        ship_state: ShipState,
        typhoon: TyphoonModel,
        target: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, float, float]]:
        """Return (trajectory_xy, cmd_speed, cmd_angular_vel) or None."""
        ...

