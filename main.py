#!/usr/bin/env python3
"""Typhoon Sim — Multi-Planner Maritime Typhoon Evasion Decision System.

Usage
-----
    python main.py                          # default: DWA only, animated
    python main.py --planners all           # compare DWA, APF, Hybrid
    python main.py --mode static            # static overlay plot
    python main.py --config config/default.yaml
    python main.py --output results.png     # save figure
"""

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from typhoon_sim.utils.config import load_config, build_components
from typhoon_sim.utils.logger import setup_logger
from typhoon_sim.core import ShipModel, ShipState, TyphoonModel, SimulationEnvironment
from typhoon_sim.planners import DWAPlanner, APFPlanner, HybridPlanner
from typhoon_sim.visualization import ComparativeRenderer


# ---------------------------------------------------------------------------
def _build_planner(name: str, config: dict):
    """Factory for planner instantiation."""
    pcfg = config.get("planners", {})
    if name == "dwa":
        return DWAPlanner(**pcfg.get("dwa", {}))
    elif name == "apf":
        return APFPlanner(**pcfg.get("apf", {}))
    elif name == "hybrid":
        return HybridPlanner(**pcfg.get("hybrid", {}))
    raise ValueError(f"Unknown planner: {name}")


# ---------------------------------------------------------------------------
def run_simulation(config: dict, planner_name: str) -> SimulationEnvironment:
    """Run one episode and return the environment."""
    comps = build_components(config)
    ship_model: ShipModel = comps["ship_model"]
    ship_state: ShipState = comps["ship_state"]
    typhoon: TyphoonModel = comps["typhoon"]
    target = np.array(comps["target"], dtype=float)
    sim_cfg = config["simulation"]
    planner = _build_planner(planner_name, config)

    env = SimulationEnvironment(
        ship_model=ship_model, typhoon=typhoon, planner=planner,
        target=target, ship_state=ship_state,
        dt=sim_cfg["dt"], max_frames=sim_cfg["max_frames"],
        world_bounds=tuple(sim_cfg["world_bounds"]),
    )
    env.run()
    return env


# ---------------------------------------------------------------------------
def print_report(envs: List[SimulationEnvironment]) -> None:
    """Print a formatted metrics comparison table."""
    print("\n" + "=" * 80)
    print("  SIMULATION REPORT — Multi-Planner Benchmark")
    print("=" * 80)
    hdr = f"{'Planner':<25} {'Arrived':>8} {'Path(m)':>10} {'Efficiency':>10} {'MaxRisk':>8} {'Time(s)':>8}"
    print(hdr)
    print("-" * 80)
    for env in envs:
        m = env.metrics
        arr = "YES" if m.did_arrive else "NO"
        print(f"{m.planner_name:<25} {arr:>8} {m.path_length:>10.2f} {m.path_efficiency:>10.3f} {m.max_risk:>8.1f} {m.duration_seconds:>8.1f}")
    print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Typhoon Sim")
    parser.add_argument("--planners", nargs="+", default=["dwa"],
                        choices=["dwa", "apf", "hybrid", "all"])
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--mode", choices=["static", "animated"], default="animated")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    setup_logger(args.log_level)
    config = load_config(args.config)

    ALL_PLANNERS = ["dwa", "apf", "hybrid"]
    planner_list = ALL_PLANNERS if "all" in args.planners else args.planners

    print(f"\nRunning planners: {planner_list}")
    envs: List[SimulationEnvironment] = []
    for pname in planner_list:
        print(f"  -> {pname} ...", end=" ", flush=True)
        envs.append(run_simulation(config, pname))
        print("done")

    print_report(envs)

    sim_cfg = config["simulation"]
    renderer = ComparativeRenderer(envs, world_bounds=tuple(sim_cfg["world_bounds"]))
    if args.mode == "static":
        renderer.render_static(save_path=args.output)
    else:
        renderer.render_animated()

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())

