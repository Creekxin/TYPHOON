"""Gaussian risk-field typhoon model — simple, explainable, effective."""

from dataclasses import dataclass
import numpy as np


@dataclass
class TyphoonModel:
    """Time-evolving tropical cyclone with Gaussian risk field.

    Risk at a point is proportional to exp(-dist² / (2·σ²)),
    where σ = radius.  At the eye centre risk saturates at 1000.
    """

    x: float = 8.0
    y: float = 8.0
    vx: float = 0.01
    vy: float = 0.01
    radius: float = 3.0                # σ of the Gaussian (controls spread)
    risk_radius_factor: float = 1.0    # multiplier on radius for "danger zone"

    # ---- derived -----------------------------------------------------------
    @property
    def risk_radius(self) -> float:
        """Effective danger-zone radius = radius * risk_radius_factor."""
        return self.radius * self.risk_radius_factor

    # ---- dynamics ----------------------------------------------------------
    def update(self, dt: float = 0.1) -> None:
        """Advance typhoon one frame (velocities are per-frame units)."""
        self.x += self.vx
        self.y += self.vy
        self.radius += 0.005            # gradual expansion

    # ---- risk field --------------------------------------------------------
    def risk_cost(self, px: float, py: float) -> float:
        """Scalar risk at a single world point [0, 1000]."""
        d2 = (px - self.x) ** 2 + (py - self.y) ** 2
        if d2 < 1e-6:
            return 1000.0
        return float(1000.0 * np.exp(-d2 / (2.0 * self.radius ** 2)))

    def risk_at(self, positions: np.ndarray) -> np.ndarray:
        """Batch risk for (N, 2) array of positions."""
        dx = positions[:, 0] - self.x
        dy = positions[:, 1] - self.y
        d2 = dx ** 2 + dy ** 2
        risk = 1000.0 * np.exp(-d2 / (2.0 * self.radius ** 2))
        risk[d2 < 1e-6] = 1000.0
        return risk

