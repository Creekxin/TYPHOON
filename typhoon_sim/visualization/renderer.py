"""Comparative multi-planner visualization with subplots."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import logging

# Suppress matplotlib font spam on headless / non-CJK systems
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

from typhoon_sim.core import SimulationEnvironment, EpisodeSnapshot
from typhoon_sim.utils.metrics import SimulationMetrics


class ComparativeRenderer:
    """Renders 1–4 planner results side-by-side or overlaid."""

    COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    def __init__(
        self,
        envs: List[SimulationEnvironment],
        world_bounds: Tuple[float, float, float, float] = (-2, 22, -2, 22),
        title: str = "Typhoon Evasion — Multi-Planner Comparison",
    ):
        self.envs = envs
        self.xmin, self.xmax, self.ymin, self.ymax = world_bounds
        self.title = title

    # ---- static comparison -------------------------------------------------
    def render_static(self, save_path: Optional[str] = None) -> plt.Figure:
        """Single-frame overlay of all planner paths."""
        n = len(self.envs)
        cols = min(n, 2)
        rows = (n + 1) // 2
        fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 7 * rows), squeeze=False)
        axes = axes.flatten()

        for idx, (env, ax) in enumerate(zip(self.envs, axes)):
            self._draw_single(ax, env, color=self.COLORS[idx % len(self.COLORS)])
        for idx in range(n, len(axes)):
            axes[idx].set_visible(False)

        fig.suptitle(self.title, fontsize=16, fontweight="bold")
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def _draw_single(self, ax: plt.Axes, env: SimulationEnvironment, color: str) -> None:
        """Draw one planner's episode on a single Axes."""
        snaps = env.snapshots
        if not snaps:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            return

        first, last = snaps[0], snaps[-1]
        for snap, alpha in [(first, 0.15), (last, 0.35)]:
            circle = Circle((snap.typhoon_x, snap.typhoon_y), snap.typhoon_radius,
                            color="red", alpha=alpha, ec="darkred", lw=0.5)
            ax.add_patch(circle)

        # Typhoon path
        tx = np.array([s.typhoon_x for s in snaps])
        ty = np.array([s.typhoon_y for s in snaps])
        ax.plot(tx, ty, "r--", alpha=0.4, lw=1, label="Typhoon track")

        # Ship path
        px = np.array([s.ship_state.x for s in snaps])
        py = np.array([s.ship_state.y for s in snaps])
        ax.plot(px, py, color=color, lw=2, label=f"{env.planner.name} path")
        ax.scatter(px[0], py[0], c="black", s=80, marker="s", zorder=5, label="Start")
        ax.scatter(px[-1], py[-1], c=color, s=120, marker="*", zorder=5, label="End")

        # Target
        ax.scatter(*env.target, c="green", s=200, marker="X", zorder=6, label="Target",
                   edgecolors="darkgreen", linewidths=1.5)

        # Risk heat overlay
        self._risk_overlay(ax, snaps)

        m = env.metrics
        ax.set_title(f"{env.planner.name}\n{m.summary()}", fontsize=10)
        ax.set_xlim(self.xmin, self.xmax)
        ax.set_ylim(self.ymin, self.ymax)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    def _risk_overlay(self, ax: plt.Axes, snaps: List[EpisodeSnapshot]) -> None:
        """Overlay risk gradient based on last snapshot."""
        last = snaps[-1]
        xx, yy = np.meshgrid(
            np.linspace(self.xmin, self.xmax, 50),
            np.linspace(self.ymin, self.ymax, 50),
        )
        risk = np.exp(-((xx - last.typhoon_x) ** 2 + (yy - last.typhoon_y) ** 2) / (2 * last.typhoon_radius ** 2))
        ax.contourf(xx, yy, risk, levels=10, cmap="YlOrRd", alpha=0.15)

    # ---- animated comparison ------------------------------------------------
    def render_animated(self, save_path: Optional[str] = None, interval: int = 50) -> animation.FuncAnimation:
        """Animated side-by-side comparison of all planners."""
        n = len(self.envs)
        max_frames = max(len(e.snapshots) for e in self.envs)
        cols = min(n, 2)
        rows = (n + 1) // 2
        fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 7 * rows), squeeze=False)
        axes = axes.flatten()
        for idx in range(n, len(axes)):
            axes[idx].set_visible(False)

        def _animate(frame: int):
            for idx, (env, ax) in enumerate(zip(self.envs, axes)):
                ax.clear()
                snaps = env.snapshots
                if not snaps or frame >= len(snaps):
                    continue
                snap = snaps[frame]
                ax.add_patch(Circle((snap.typhoon_x, snap.typhoon_y), snap.typhoon_radius,
                                    color="red", alpha=0.3, ec="darkred", lw=0.5))
                tx = np.array([s.typhoon_x for s in snaps[:frame + 1]])
                ty = np.array([s.typhoon_y for s in snaps[:frame + 1]])
                ax.plot(tx, ty, "r--", alpha=0.4, lw=1)
                px = np.array([s.ship_state.x for s in snaps[:frame + 1]])
                py = np.array([s.ship_state.y for s in snaps[:frame + 1]])
                color = self.COLORS[idx % len(self.COLORS)]
                ax.plot(px, py, color=color, lw=2)
                ax.scatter(px[0], py[0], c="black", s=60, marker="s", zorder=5)
                ax.scatter(px[-1], py[-1], c=color, s=100, marker="o", zorder=5)
                if len(snap.planned_trajectory) > 0:
                    ax.plot(snap.planned_trajectory[:, 0], snap.planned_trajectory[:, 1],
                            c="orange", lw=1.5, alpha=0.7)
                ax.scatter(*env.target, c="green", s=150, marker="X", zorder=6,
                           edgecolors="darkgreen", linewidths=1.5)
                ax.set_title(f"{env.planner.name} — Frame {frame}", fontsize=10)
                ax.set_xlim(self.xmin, self.xmax)
                ax.set_ylim(self.ymin, self.ymax)
                ax.set_aspect("equal")
                ax.grid(True, alpha=0.3)

        fig.suptitle(self.title, fontsize=16, fontweight="bold")
        ani = animation.FuncAnimation(fig, _animate, frames=max_frames, interval=interval, repeat=False)
        plt.tight_layout()
        if save_path:
            ani.save(save_path, writer="pillow", fps=10)
        return ani

