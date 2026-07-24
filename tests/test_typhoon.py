"""Unit tests for TyphoonModel."""

import numpy as np
import pytest
from typhoon_sim.core.typhoon import TyphoonModel


class TestTyphoonModel:
    @pytest.fixture
    def typhoon(self):
        return TyphoonModel(x=8, y=8, radius=3.0, risk_radius_factor=1.0)

    def test_risk_at_eye_is_high(self, typhoon):
        cost = typhoon.risk_cost(8, 8)
        assert cost == 1000.0

    def test_risk_far_away_is_low(self, typhoon):
        cost = typhoon.risk_cost(100, 100)
        assert cost < 1.0

    def test_risk_decreases_with_distance(self, typhoon):
        """Risk should decrease monotonically with distance."""
        near = typhoon.risk_cost(8, 12)   # distance 4
        far = typhoon.risk_cost(8, 18)    # distance 10
        assert near > far

    def test_update_moves_typhoon(self, typhoon):
        x0, y0 = typhoon.x, typhoon.y
        typhoon.update()
        assert typhoon.x != x0
        assert typhoon.y != y0

    def test_batch_risk_at(self, typhoon):
        positions = np.array([[8, 8], [100, 100]])
        risks = typhoon.risk_at(positions)
        assert risks[0] > risks[1]
        assert len(risks) == 2
