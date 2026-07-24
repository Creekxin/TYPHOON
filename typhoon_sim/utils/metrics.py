"""Performance metrics for simulation episodes."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SimulationMetrics:
    """Quantitative benchmarks for a single simulation run.

    Includes path efficiency, risk exposure, timing, and arrival status.
    """

    planner_name: str = "Unknown"
    path_length: float = 0.0           # total distance travelled [m]
    straight_line_distance: float = 0.0  # Euclidean start → target [m]
    path_efficiency: float = 0.0       # straight / actual (1.0 = perfect)
    max_risk: float = 0.0              # peak typhoon risk encountered
    mean_risk: float = 0.0             # average risk over episode
    arrival_frame: Optional[int] = None  # frame at which target was reached
    total_frames: int = 0
    duration_seconds: float = 0.0
    did_arrive: bool = False

    def summary(self) -> str:
        """One-line human-readable summary."""
        arrival = f"frame {self.arrival_frame}" if self.did_arrive else "FAILED"
        return (
            f"[{self.planner_name}] "
            f"Arrived: {self.did_arrive} ({arrival}) | "
            f"Path: {self.path_length:.2f}m (eff={self.path_efficiency:.3f}) | "
            f"MaxRisk: {self.max_risk:.1f} | "
            f"Time: {self.duration_seconds:.1f}s"
        )

    def to_dict(self) -> dict:
        return {
            "planner": self.planner_name,
            "path_length_m": round(self.path_length, 2),
            "straight_line_m": round(self.straight_line_distance, 2),
            "path_efficiency": round(self.path_efficiency, 3),
            "max_risk": round(self.max_risk, 1),
            "mean_risk": round(self.mean_risk, 1),
            "arrival_frame": self.arrival_frame,
            "total_frames": self.total_frames,
            "duration_s": round(self.duration_seconds, 1),
            "did_arrive": self.did_arrive,
        }
