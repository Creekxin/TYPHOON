"""Simulation environment orchestrating ship, typhoon, and target."""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import numpy as np
from loguru import logger

from typhoon_sim.core.ship import ShipState, ShipModel
from typhoon_sim.core.typhoon import TyphoonModel
from typhoon_sim.planners.base_planner import BasePlanner
from typhoon_sim.utils.metrics import SimulationMetrics


@dataclass
class EpisodeSnapshot:
    """Immutable record of one simulation frame."""
    frame: int
    ship_state: ShipState
    typhoon_x: float
    typhoon_y: float
    typhoon_radius: float
    planned_trajectory: np.ndarray
    risk: float


@dataclass
class SimulationEnvironment:
    """Manages a single simulation episode — ship, typhoon, target, planner."""

    ship_model: ShipModel
    typhoon: TyphoonModel
    planner: BasePlanner
    target: np.ndarray
    ship_state: ShipState
    dt: float = 0.1
    max_frames: int = 200
    world_bounds: Tuple[float, float, float, float] = (-2, 22, -2, 22)

    _snapshots: List[EpisodeSnapshot] = field(default_factory=list, init=False, repr=False)
    _frame: int = field(default=0, init=False, repr=False)
    _done: bool = field(default=False, init=False, repr=False)
    _arrival_frame: Optional[int] = field(default=None, init=False, repr=False)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def current_frame(self) -> int:
        return self._frame

    @property
    def arrival_frame(self) -> Optional[int]:
        return self._arrival_frame

    @property
    def snapshots(self) -> List[EpisodeSnapshot]:
        return self._snapshots

    @property
    def path(self) -> np.ndarray:
        if not self._snapshots:
            return np.empty((0, 2))
        return np.array([[s.ship_state.x, s.ship_state.y] for s in self._snapshots])

    def reset(self, ship_state: Optional[ShipState] = None) -> None:
        self.ship_state = ship_state.copy() if ship_state else ShipState()
        self._snapshots.clear()
        self._frame = 0
        self._done = False
        self._arrival_frame = None
        logger.debug(f"Env reset — target={self.target}, typhoon=({self.typhoon.x:.1f},{self.typhoon.y:.1f})")

    def step(self) -> Optional[EpisodeSnapshot]:
        """Advance one frame. Returns snapshot or None if done."""
        if self._done:
            return None

        best_traj, cmd_speed, cmd_angular_vel = self.planner.plan(
            ship_state=self.ship_state,
            typhoon=self.typhoon,
            target=self.target,
        )

        self.ship_state = self.ship_model.forward(
            self.ship_state, cmd_speed, cmd_angular_vel, self.dt
        )
        self.typhoon.update(self.dt)

        risk = self.typhoon.risk_cost(self.ship_state.x, self.ship_state.y)
        snap = EpisodeSnapshot(
            frame=self._frame,
            ship_state=self.ship_state.copy(),
            typhoon_x=self.typhoon.x,
            typhoon_y=self.typhoon.y,
            typhoon_radius=self.typhoon.risk_radius,
            planned_trajectory=best_traj.copy(),
            risk=risk,
        )
        self._snapshots.append(snap)
        self._frame += 1

        # Terminal checks
        dist_target = np.hypot(self.ship_state.x - self.target[0], self.ship_state.y - self.target[1])
        if dist_target < 0.5:
            self._done = True
            self._arrival_frame = self._frame
            logger.info(f"Arrived at target — frame {self._frame}")
        if self._frame >= self.max_frames:
            self._done = True
            logger.info(f"Max frames ({self.max_frames}) reached")
        return snap

    def run(self) -> "SimulationMetrics":
        self.reset()
        while not self._done:
            self.step()
        return self.metrics

    # ---- metrics -----------------------------------------------------------
    @property
    def metrics(self) -> "SimulationMetrics":
        """Compute quantitative performance indicators."""
        if not self._snapshots:
            return SimulationMetrics()

        path = self.path
        if len(path) > 1:
            segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
            total_path = float(np.sum(segment_lengths))
        else:
            total_path = 0.0

        straight_dist = float(np.linalg.norm(self.target - path[0])) if len(path) > 0 else 0.0

        risks = np.array([s.risk for s in self._snapshots])
        max_risk = float(np.max(risks)) if len(risks) > 0 else 0.0
        mean_risk = float(np.mean(risks)) if len(risks) > 0 else 0.0

        return SimulationMetrics(
            planner_name=self.planner.name,
            path_length=total_path,
            straight_line_distance=straight_dist,
            path_efficiency=total_path / max(straight_dist, 1e-6),
            max_risk=max_risk,
            mean_risk=mean_risk,
            arrival_frame=self._arrival_frame,
            total_frames=self._frame,
            duration_seconds=self._frame * self.dt,
            did_arrive=self._arrival_frame is not None,
        )

