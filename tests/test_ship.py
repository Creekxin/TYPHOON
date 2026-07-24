"""Unit tests for ShipModel."""

import numpy as np
import pytest
from typhoon_sim.core.ship import ShipState, ShipModel


class TestShipState:
    def test_default_init(self):
        s = ShipState()
        assert s.x == 0.0
        assert s.y == 0.0
        assert s.yaw == 0.0

    def test_as_array(self):
        s = ShipState(1, 2, 3, 4, 5)
        arr = s.as_array()
        assert np.allclose(arr, [1, 2, 3, 4, 5])

    def test_copy_independence(self):
        s = ShipState(1, 2, 3, 4, 5)
        c = s.copy()
        c.x = 99
        assert s.x == 1


class TestShipModel:
    @pytest.fixture
    def model(self):
        return ShipModel(max_speed=2.0, min_speed=0.1, max_angular_vel=np.pi / 6)

    def test_step_clamps_speed(self, model):
        """Command above max_speed is clamped."""
        state = ShipState(0, 0, 0, 0, 0)
        new = model.step(state, cmd_speed=99.0, cmd_angular_vel=0.0, dt=0.1)
        assert new.speed <= model.max_speed

    def test_step_clamps_angular(self, model):
        state = ShipState(0, 0, 0, 1.0, 0)
        new = model.step(state, cmd_speed=1.0, cmd_angular_vel=99.0, dt=0.1)
        assert abs(new.angular_vel) <= model.max_angular_vel

    def test_step_moves_ship(self, model):
        state = ShipState(0, 0, 0, 2.0, 0)
        new = model.step(state, cmd_speed=2.0, cmd_angular_vel=0.0, dt=0.1)
        assert new.x > 0
        assert new.y == 0
        assert new.x == pytest.approx(0.2, abs=0.01)

    def test_forward_kinematics(self):
        state = ShipState(0, 0, np.pi / 2, 1.0, 0)
        new = ShipModel.forward(state, speed=1.0, angular_vel=0.0, dt=1.0)
        assert new.x == pytest.approx(0.0, abs=0.01)
        assert new.y == pytest.approx(1.0, abs=0.01)
