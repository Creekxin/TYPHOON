"""Artificial Potential Field (APF) planner.

Reference: Khatib, O. (1986). "Real-Time Obstacle Avoidance for
Manipulators and Mobile Robots."
"""

from typing import Optional
import numpy as np
from loguru import logger

from typhoon_sim.core.ship import ShipState, ShipModel
from typhoon_sim.core.typhoon import TyphoonModel
from typhoon_sim.planners.base_planner import BasePlanner


class APFPlanner(BasePlanner):
    """Gradient-descent planner based on attractive + repulsive potential fields.

    The attractive field pulls the ship toward the target; the typhoon
    generates a repulsive field proportional to the Holland-model wind
    intensity. The agent follows the negative gradient at each step.
    """

    def __init__(
        self,
        k_att: float = 1.0,
        k_rep: float = 50.0,
        d0: float = 3.0,
        step_size: float = 0.15,
        max_steps: int = 30,
        dt: float = 0.1,
    ):
        super().__init__(name="APF")
        self.k_att = k_att       # attractive gain
        self.k_rep = k_rep       # repulsive gain
        self.d0 = d0             # influence distance
        self.step_size = step_size
        self.max_steps = max_steps
        self.dt = dt

    # ------------------------------------------------------------------
    def plan(
        self,
        ship_state: ShipState,
        typhoon: TyphoonModel,
        target: np.ndarray,
    ) -> Optional[tuple]:
        """Return (trajectory, v_cmd, w_cmd)."""
        pos = np.array([ship_state.x, ship_state.y], dtype=float)
        traj = [pos.copy()]

        for _ in range(self.max_steps):
            att = self.k_att * (target - pos)
            dist = np.linalg.norm(pos - np.array([typhoon.x, typhoon.y]))
            rep = np.zeros(2)
            if dist < self.d0:
                direction = pos - np.array([typhoon.x, typhoon.y])
                direction = direction / max(dist, 1e-6)
                rep = self.k_rep * (1.0 / max(dist, 1e-3) - 1.0 / self.d0) / (dist**2) * direction

            force = att + rep
            f_norm = np.linalg.norm(force)
            if f_norm < 1e-6:
                break
            step = force / f_norm * self.step_size
            pos = pos + step
            traj.append(pos.copy())
            if np.linalg.norm(pos - target) < 0.5:
                break

        traj_arr = np.array(traj)
        # Derive speed/angular commands from last step
        cmd_speed = self.step_size / self.dt
        if len(traj) >= 2:
            d = traj_arr[-1] - traj_arr[-2]
            heading = np.arctan2(d[1], d[0])
            cmd_angular_vel = (heading - ship_state.yaw) / self.dt
        else:
            cmd_angular_vel = 0.0
        return traj_arr, cmd_speed, cmd_angular_vel
