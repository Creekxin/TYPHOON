"""Ship kinematics model with non-linear constraints."""

from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


@dataclass
class ShipState:
    """Immutable-adjacent state vector for a marine vessel.

    Attributes
    ----------
    x, y : float
        Position in world frame [m].
    yaw : float
        Heading angle [rad], 0 = east, pi/2 = north.
    speed : float
        Forward speed [m/s].
    angular_vel : float
        Yaw rate [rad/s].
    """

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    angular_vel: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw, self.speed, self.angular_vel])

    def copy(self) -> "ShipState":
        return ShipState(self.x, self.y, self.yaw, self.speed, self.angular_vel)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass
class ShipModel:
    """Second-order Norrbin-type marine vessel kinematics.

    Applies realistic acceleration / angular-acceleration clamping
    before integrating the state forward by dt.
    """

    max_speed: float = 2.0
    min_speed: float = 0.1
    max_angular_vel: float = np.pi / 6
    max_accel: float = 0.2
    max_angular_accel: float = np.pi / 12

    # ---- helpers -----------------------------------------------------------
    @staticmethod
    def _clamp(value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    # ---- constrained step --------------------------------------------------
    def step(
        self,
        state: ShipState,
        cmd_speed: float,
        cmd_angular_vel: float,
        dt: float,
    ) -> ShipState:
        """Return a **new** ShipState after one dt forward integration.

        Parameters
        ----------
        state : ShipState
            Current ship state.
        cmd_speed : float
            Desired forward speed (will be clamped to kinematic limits).
        cmd_angular_vel : float
            Desired yaw rate (will be clamped).
        dt : float
            Integration time-step [s].
        """
        # Clamp command to feasible range
        cmd_speed = self._clamp(cmd_speed, self.min_speed, self.max_speed)
        cmd_angular_vel = self._clamp(cmd_angular_vel, -self.max_angular_vel, self.max_angular_vel)

        # Acceleration / angular-acceleration clamping
        dv = cmd_speed - state.speed
        dw = cmd_angular_vel - state.angular_vel
        dv = self._clamp(dv, -self.max_accel * dt, self.max_accel * dt)
        dw = self._clamp(dw, -self.max_angular_accel * dt, self.max_angular_accel * dt)

        new_speed = state.speed + dv
        new_angular_vel = state.angular_vel + dw

        new_yaw = state.yaw + new_angular_vel * dt
        new_x = state.x + new_speed * np.cos(new_yaw) * dt
        new_y = state.y + new_speed * np.sin(new_yaw) * dt

        return ShipState(new_x, new_y, new_yaw, new_speed, new_angular_vel)

    # ---- unconstrained kinematics (fast, for trajectory rollout) -----------
    @staticmethod
    def forward(state: ShipState, speed: float, angular_vel: float, dt: float) -> "ShipState":
        """Kinematic forward without acceleration clamping (used in planner rollouts)."""
        yaw = state.yaw + angular_vel * dt
        x = state.x + speed * np.cos(yaw) * dt
        y = state.y + speed * np.sin(yaw) * dt
        return ShipState(x, y, yaw, speed, angular_vel)
