"""Tests for the hand-written learning code and the fitted models."""
import numpy as np

from twintrack.agent.adversarial import SState, WinModel
from twintrack.agent.models import ModelBundle
from twintrack.agent.opponent_model import OpponentModel
from twintrack.learn import BayesNet, wilson


def test_bayesnet_enumeration_matches_cpt():
    bn = BayesNet({"A": 2, "B": 2}, {"B": ["A"]})
    rows = [{"A": 1, "B": 1}] * 30 + [{"A": 1, "B": 0}] * 10 + [{"A": 0, "B": 0}] * 60
    bn.fit(rows, alpha=0)
    assert abs(bn.query("B", {"A": 1})[1] - 0.75) < 1e-9
    assert abs(bn.query("A", {"B": 1})[1] - 1.0) < 1e-9


def test_wilson_interval():
    p, lo, hi = wilson(8, 10)
    assert lo < p < hi and 0.4 < lo < 0.5


def test_fitted_models_give_valid_probabilities():
    m = ModelBundle()
    opp = OpponentModel(m.human)
    p = opp.speed_probs(speed=2, lives=3, gap=-20, time_left=50)
    assert np.all(p >= 0) and abs(p.sum() - 1) < 1e-9
    assert 0 <= opp.crash_hazard(3, 2) <= 1
    v = WinModel(m.win_lr).value(SState(300, 250, 3, 2, 2, 2, 40), 0.001, 0.002)
    assert 0 <= v <= 1
