"""Driver: risk map -> CSP trap check -> route search -> reflex shield."""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..engine.constants import LANES, ROWS, SPEED_DIVS
from .csp import solve_lane_csp
from .search import ALGORITHMS, LaneProblem, Weights


@dataclass
class Blackboard:
    """Shared state between the two cooperating agents."""
    target_speed: Optional[int] = None
    trap_ahead: bool = False
    safe_horizon: int = 0
    plan: List[int] = field(default_factory=list)
    risk: Optional[np.ndarray] = None
    p_win: float = 0.5
    last_codriver: dict = field(default_factory=dict)
    shield_overrides: int = 0
    plans_made: int = 0
    nodes_expanded: int = 0
    opp_style: str = "unknown"


def moves_available(obs, cooldown: int, speed: int, horizon: int):
    """M_t: lane changes possible before judgment t (t = 1..H)."""
    div = SPEED_DIVS[speed]
    n = obs.next_step_mclk(speed) - obs.mclk          # action opportunities before the next step
    s = obs.me.steer_cd
    # wait out the current cooldown, then one move every `cooldown` ticks
    m1 = 0 if n <= s else 1 + (n - 1 - s) // cooldown
    rest = max(0, div // cooldown)
    return [min(7, m1)] + [min(7, rest)] * (horizon - 1)


def reflex_dodge(obs) -> int:
    """Condition-action rule: if row 6 blocks my lane, steer to the nearest free lane."""
    r6 = obs.me.rows[6]
    lane = obs.me.lane
    if r6 is None or not (r6[0] >> lane) & 1:
        return 0
    r5 = obs.me.rows[5]
    best = None
    for d in (1, -1, 2, -2, 3, -3):
        l2 = lane + d
        if 0 <= l2 < LANES and not (r6[0] >> l2) & 1:
            score = abs(d) + (0.5 if r5 is not None and (r5[0] >> l2) & 1 else 0)
            if best is None or score < best[0]:
                best = (score, l2)
    if best is None:
        return 0
    return 1 if best[1] > lane else -1


class Shield:
    """Reflex safety layer. Overrides the planner when the next judged row
    (always visible) would hit the car, or vetoes a move into a blocked lane."""

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def filter(self, obs, steer: int, cooldown: int) -> int:
        """Override the planned steer if it would crash on the next judged row."""
        r6 = obs.me.rows[6]
        if r6 is None or obs.me.steer_cd:
            return steer
        lane = obs.me.lane
        n_left = obs.next_step_mclk() - obs.mclk
        last_chance = n_left <= cooldown        # at most one move before the judgment
        blocked_here = (r6[0] >> lane) & 1
        if blocked_here:
            l2 = lane + steer
            escaping = steer != 0 and 0 <= l2 < LANES and not (r6[0] >> l2) & 1
            if not escaping:
                alt = reflex_dodge(obs)
                if alt != steer:
                    self.bb.shield_overrides += 1
                    return alt
        if steer and last_chance and not blocked_here:
            l2 = lane + steer
            if 0 <= l2 < LANES and (r6[0] >> l2) & 1:
                self.bb.shield_overrides += 1
                return 0
        return steer


class Driver:
    """Plans a route once per road step and steers towards it."""
    def __init__(self, cfg, belief, bb: Blackboard):
        self.cfg, self.belief, self.bb = cfg, belief, bb
        self.shield = Shield(bb)
        self._key = None

    def _risk_map(self, obs, horizon, speed):
        """Risk map from the belief filter, or visible rows only."""
        if self.belief is not None and self.cfg.use_belief:
            return self.belief.predict(obs, horizon, speed)
        # no world model: dark and future rows are assumed empty
        risk = np.zeros((horizon, LANES))
        coin = np.zeros((horizon, LANES))
        known = np.zeros(horizon, bool)
        for t in range(1, min(horizon, ROWS - 1) + 1):
            row = obs.me.rows[ROWS - 1 - t]
            if row is not None:
                risk[t - 1] = [(row[0] >> l) & 1 for l in range(LANES)]
                if row[1] >= 0:
                    coin[t - 1, row[1]] = 1
                known[t - 1] = True
        return risk, coin, known

    def plan(self, obs):
        """CSP trap check, then route search."""
        cfg = self.cfg
        H = cfg.horizon
        speed = obs.me.speed
        risk, coin, known = self._risk_map(obs, H, speed)
        moves = moves_available(obs, obs.rules.steer_cooldown, speed, H)
        allowed = None
        self.bb.trap_ahead = False
        self.bb.safe_horizon = H
        if cfg.use_csp:
            res = solve_lane_csp(risk, moves, obs.me.lane, cfg.tau, H)
            self.bb.safe_horizon = res.safe_horizon
            if res.feasible:
                allowed = res.domains
            else:
                # a trap within the horizon: tell the co-driver, plan for minimum risk
                self.bb.trap_ahead = res.safe_horizon < min(H, 6)
        w = Weights(cfg.w_risk, cfg.w_move, cfg.w_coin, cfg.w_edge)
        prob = LaneProblem(risk, coin, moves, obs.me.lane, H, w, allowed, cfg.tau)
        result = ALGORITHMS[cfg.planner](prob)
        if not result.found and cfg.planner != "astar":
            result = ALGORITHMS["astar"](prob)        # uninformed search found no safe route
        if not result.found:
            prob = LaneProblem(risk, coin, moves, obs.me.lane, H, w, None, cfg.tau)
            result = ALGORITHMS["astar"](prob)
        self.bb.plan = result.path or []
        self.bb.risk = risk
        self.bb.plans_made += 1
        self.bb.nodes_expanded += result.expanded

    def act(self, obs) -> int:
        """Steer towards the first lane of the plan (through the shield)."""
        key = (obs.me.road_steps, obs.me.speed)      # replan once per road step / speed change
        if key != self._key:
            self._key = key
            self.plan(obs)
        steer = 0
        if self.bb.plan:
            target = self.bb.plan[0]
            if target != obs.me.lane:
                steer = 1 if target > obs.me.lane else -1
        if self.cfg.use_shield:
            steer = self.shield.filter(obs, steer, obs.rules.steer_cooldown)
        return steer
