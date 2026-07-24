"""Improved DWA (Dynamic Window Approach) planner with adaptive weights.

Reference: Fox, D., Burgard, W., & Thrun, S. (1997).
"The Dynamic Window Approach to Collision Avoidance."
"""

from typing import Optional
import numpy as np
from loguru import logger

from typhoon_sim.core.ship import ShipState, ShipModel
from typhoon_sim.core.typhoon import TyphoonModel
from typhoon_sim.planners.base_planner import BasePlanner


class DWAPlanner(BasePlanner):
    """Dynamic Window Approach with adaptive-weights safety modulation.

    Samples a velocity-window of (v, ω) pairs, forward-simulates
    each candidate, and selects the trajectory that minimises a
    four-term cost function combining typhoon risk, heading error,
    velocity penalty, and smoothness.
    """

    def __init__(
        self,
        v_samples: int = 10,
        w_samples: int = 20,
        predict_steps: int = 20,
        dt: float = 0.1,
        max_speed: float = 2.0,
        min_speed: float = 0.1,
        max_angular_vel: float = np.pi / 6,
        safe_weights: tuple = (8.0, 2.0, 1.0, 1.5),
        normal_weights: tuple = (2.0, 3.0, 4.0, 1.0),
        danger_threshold: float = 1.5,
    ):
        super().__init__(name="DWA")
        self.v_samples = v_samples
        self.w_samples = w_samples
        self.predict_steps = predict_steps
        self.dt = dt
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_angular_vel = max_angular_vel
        self.safe_weights = safe_weights      # (alpha, beta, gamma, delta) near typhoon
        self.normal_weights = normal_weights  # (alpha, beta, gamma, delta) far
        self.danger_threshold = danger_threshold

    # ------------------------------------------------------------------
    def plan(
        self,
        ship_state: ShipState,
        typhoon: TyphoonModel,
        target: np.ndarray,
    ) -> Optional[tuple]:
        """Return (trajectory, v_cmd, w_cmd) or None."""
        v_list = np.linspace(self.min_speed, self.max_speed, self.v_samples)
        w_list = np.linspace(-self.max_angular_vel, self.max_angular_vel, self.w_samples)

        dist2typhoon = np.hypot(ship_state.x - typhoon.x, ship_state.y - typhoon.y)
        if dist2typhoon < typhoon.risk_radius * self.danger_threshold:
            alpha, beta, gamma, delta = self.safe_weights
        else:
            alpha, beta, gamma, delta = self.normal_weights

        # Predict typhoon trajectory for the rollout horizon
        typhoon_traj = self._predict_typhoon(typhoon)

        best_score = -np.inf
        best_traj = None
        best_v, best_w = 0.0, 0.0

        for v in v_list:
            for w in w_list:
                traj = self._rollout(ship_state, v, w)
                if traj is None:
                    continue

                # Risk against the PREDICTED typhoon positions
                cost_risk = float(np.sum(self._risk_along(traj, typhoon_traj, typhoon)))
                end = traj[-1]
                dir_err = np.hypot(end[0] - target[0], end[1] - target[1])
                vel_cost = self.max_speed - v
                smooth_cost = abs(w)

                total_score = -(alpha * cost_risk + beta * smooth_cost + gamma * vel_cost + delta * dir_err)
                if total_score > best_score:
                    best_score = total_score
                    best_traj = traj
                    best_v, best_w = v, w

        if best_traj is None:
            logger.warning("DWA: all candidate trajectories pruned")
            return None
        return best_traj, best_v, best_w

    # ------------------------------------------------------------------
    def _predict_typhoon(self, typhoon: TyphoonModel) -> np.ndarray:
        """Return (predict_steps, 2) array of future typhoon positions."""
        traj = np.empty((self.predict_steps, 2))
        tx, ty = typhoon.x, typhoon.y
        for i in range(self.predict_steps):
            tx += typhoon.vx
            ty += typhoon.vy
            traj[i, 0] = tx
            traj[i, 1] = ty
        return traj

    @staticmethod
    def _risk_along(ship_traj: np.ndarray, typhoon_traj: np.ndarray, typhoon: TyphoonModel) -> np.ndarray:
        """Risk for each trajectory point against the moving typhoon."""
        dx = ship_traj[:, 0] - typhoon_traj[:, 0]
        dy = ship_traj[:, 1] - typhoon_traj[:, 1]
        d2 = dx ** 2 + dy ** 2
        risk = 1000.0 * np.exp(-d2 / (2.0 * typhoon.radius ** 2))
        risk[d2 < 1e-6] = 1000.0
        return risk

    # ------------------------------------------------------------------
    def _rollout(self, state: ShipState, v: float, w: float) -> Optional[np.ndarray]:
        """Forward-simulate for predict_steps, returning (N, 2) array."""
        x, y, yaw = state.x, state.y, state.yaw
        traj = np.empty((self.predict_steps, 2))
        for i in range(self.predict_steps):
            yaw += w * self.dt
            x += v * np.cos(yaw) * self.dt
            y += v * np.sin(yaw) * self.dt
            traj[i, 0] = x
            traj[i, 1] = y
        return traj
