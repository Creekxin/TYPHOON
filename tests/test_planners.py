"""Unit tests for planning algorithms."""

import numpy as np
import pytest
from typhoon_sim.core.ship import ShipState
from typhoon_sim.core.typhoon import TyphoonModel
from typhoon_sim.planners import DWAPlanner, APFPlanner, HybridPlanner


class TestDWAPlanner:
    @pytest.fixture
    def planner(self):
        return DWAPlanner(v_samples=5, w_samples=5, predict_steps=10)

    @pytest.fixture
    def ship(self):
        return ShipState(0, 0, np.pi / 2, 0.5, 0)

    @pytest.fixture
    def typhoon(self):
        return TyphoonModel(x=8, y=8, radius=3.0)

    def test_returns_trajectory(self, planner, ship, typhoon):
        result = planner.plan(ship, typhoon, np.array([18.0, 18.0]))
        assert result is not None
        traj, v, w = result
        assert traj.shape == (10, 2)

    def test_trajectory_moves_toward_target(self, planner, ship, typhoon):
        traj, v, w = planner.plan(ship, typhoon, np.array([18.0, 18.0]))
        start_dist = np.linalg.norm(np.array([0, 0]) - np.array([18, 18]))
        end_dist = np.linalg.norm(traj[-1] - np.array([18, 18]))
        assert end_dist < start_dist


class TestAPFPlanner:
    @pytest.fixture
    def planner(self):
        return APFPlanner(step_size=0.15, max_steps=30)

    @pytest.fixture
    def ship(self):
        return ShipState(0, 0, 0, 0.5, 0)

    @pytest.fixture
    def typhoon(self):
        return TyphoonModel(x=8, y=8, radius=3.0)

    def test_returns_trajectory(self, planner, ship, typhoon):
        traj, v, w = planner.plan(ship, typhoon, np.array([18.0, 18.0]))
        assert traj is not None
        assert traj.ndim == 2

    def test_trajectory_moves_toward_target(self, planner, ship, typhoon):
        traj, v, w = planner.plan(ship, typhoon, np.array([18.0, 18.0]))
        start_dist = np.linalg.norm(np.array([0, 0]) - np.array([18, 18]))
        end_dist = np.linalg.norm(traj[-1] - np.array([18, 18]))
        assert end_dist < start_dist


class TestHybridPlanner:
    def test_delegates_to_apf_when_far(self):
        ship = ShipState(0, 0, 0, 0.5, 0)
        typhoon = TyphoonModel(x=50, y=50, radius=3.0)
        planner = HybridPlanner(transition_dist=5.0)
        traj, v, w = planner.plan(ship, typhoon, np.array([18.0, 18.0]))
        assert traj is not None

    def test_delegates_to_dwa_when_near(self):
        ship = ShipState(8, 8, 0, 0.5, 0)
        typhoon = TyphoonModel(x=8, y=8, radius=3.0)
        planner = HybridPlanner(transition_dist=200.0)
        traj, v, w = planner.plan(ship, typhoon, np.array([18.0, 18.0]))
        assert traj is not None
