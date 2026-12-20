"""Tests for the belief filter, CSP, search and adversarial search."""
import numpy as np

from twintrack.agent import AgentConfig, Governor, HybridAgent
from twintrack.agent.adversarial import SState, StrategicSearch, WinModel
from twintrack.agent.belief import LFSRBelief
from twintrack.agent.csp import solve_lane_csp
from twintrack.agent.models import ModelBundle
from twintrack.agent.opponent_model import OpponentModel
from twintrack.agent.search import ALGORITHMS, LaneProblem, Weights
from twintrack.engine import ARENA, CLASSIC, Action, Game, observe
from twintrack.train.bots import make_bot
from twintrack.train.runner import run_match


def test_belief_always_contains_true_state():
    for rules in (CLASSIC, ARENA):
        g = Game(rules, 4)
        g.new_match()
        b = LFSRBelief(rules, 0)
        while not g.over and g.mclk < 900:
            b.update(observe(g, 0))
            assert g.teams[0].lfsr.state in b.states[b.alive]
            g.tick((Action(speed=1), Action()))
        assert b.n_alive < 50


def _problem(H=6):
    risk = np.zeros((H, 8))
    risk[2, :6] = 1          # a wall leaving lanes 6-7 open at t=3
    coin = np.zeros((H, 8))
    coin[4, 1] = 1
    return LaneProblem(risk, coin, [1] * H, 3, H, Weights())


def test_csp_detects_trap_and_feasibility():
    risk = np.zeros((4, 8))
    risk[0, :] = 1
    risk[0, 0] = 0                        # only lane 0 open, but the car (lane 5) can move one lane
    res = solve_lane_csp(risk, [1, 1, 1, 1], 5, 0.5, 4)
    assert not res.feasible and res.safe_horizon == 0
    risk[0, 4] = 0
    res = solve_lane_csp(risk, [1, 1, 1, 1], 5, 0.5, 4)
    assert res.feasible and res.route[0] == 4


def test_astar_matches_ucs_and_beats_bfs_cost():
    p = _problem()
    a, u, b = ALGORITHMS["astar"](p), ALGORITHMS["ucs"](p), ALGORITHMS["bfs"](p)
    assert a.found and abs(a.cost - u.cost) < 1e-9
    assert a.expanded <= u.expanded
    assert b.cost >= a.cost - 1e-9


def test_alphabeta_same_value_fewer_nodes():
    opp = OpponentModel(None)
    s = SState(100, 120, 3, 2, 2, 2, 60, 1, True)
    plain = StrategicSearch(WinModel(), opp)
    pruned = StrategicSearch(WinModel(), opp)
    v1, _ = plain.minimax(s, 3, prune=False)
    v2, _ = pruned.minimax(s, 3, prune=True)
    assert abs(v1 - v2) < 1e-9 and pruned.nodes < plain.nodes


def test_governed_agent_beats_reflex_bot():
    wins = 0
    for seed in range(3):
        r = run_match(Governor(HybridAgent(AgentConfig()), "fair", seed=seed), make_bot("reflex"), ARENA, seed)
        wins += r.outcome_for(0)
    assert wins >= 2


def test_style_detection_works_even_if_the_opponent_model_is_off():
    """Regression: with use_opp_model=False and use_styles=True the style step used to crash."""
    cfg = AgentConfig(use_opp_model=False, use_styles=True)
    r = run_match(Governor(HybridAgent(cfg, ModelBundle()), "fair", seed=1), make_bot("greedy"), ARENA, 100000)
    assert r.result in ("WIN_A", "WIN_B", "DRAW")
