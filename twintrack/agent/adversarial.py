"""Co-driver search: expectiminimax over speed and attack, plus minimax/alpha-beta (AIMA ch. 6)."""
import math
from dataclasses import dataclass, replace

import numpy as np

from ..engine.constants import TIMER_TICKS
from ..engine.generator import phase_of
from .opponent_model import PHASE_FACTOR

MY_HAZARD_DEFAULT = np.array([0.0005, 0.001, 0.002, 0.004])


@dataclass(frozen=True)
class SState:
    """Strategic state the co-driver searches over."""
    ms: float            # my score
    os: float            # opponent score
    ml: float            # my lives
    ol: float            # opponent lives
    mspd: int
    ospd: int
    tl: int              # timer ticks left
    mch: int = 0         # my charges
    can_fire: bool = False


def sigmoid(z):
    """Logistic function, clipped so exp() cannot overflow."""
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def rows_per_tick(speed):
    # rows per timer tick = 16 / speed divider = 1, 2, 4, 8
    return 1 << speed


def p_at_least(lam, k):
    """P(Poisson(lam) >= k): the chance of at least k crashes when lam are expected.
    Computed as 1 minus the chance of 0, 1, ..., k-1 crashes (each term is the last times lam / i)."""
    k = max(0, int(math.ceil(k - 1e-9)))
    if k == 0:
        return 1.0
    s, term = 0.0, math.exp(-lam)
    for i in range(k):
        s += term
        term *= lam / (i + 1)
    return max(0.0, 1.0 - s)


class WinModel:
    """P(AI wins | strategic state): learned logistic regression, or a hand-written fallback.

    The learned model is stored as plain numbers (scaler mean/scale, coefficients, intercept),
    so P = sigmoid(w . (x - mean) / scale + b), exactly what scikit-learn computes.
    """

    def __init__(self, logreg=None, aggression=0.0):
        self.lr, self.aggression = logreg, aggression

    @staticmethod
    def features(s: SState, h_me, h_opp):
        """Feature vector for the win model."""
        rm, ro = rows_per_tick(s.mspd), rows_per_tick(s.ospd)
        # projected final gap: current gap + expected surviving rows for each tick left
        proj = (s.ms - s.os) + s.tl * (rm * (1 - h_me) - ro * (1 - h_opp))
        pmd = p_at_least(s.tl * rm * h_me, s.ml)
        pod = p_at_least(s.tl * ro * h_opp, s.ol)
        return np.array([(s.ms - s.os) / 100, s.ml - s.ol, s.ml, s.ol, s.tl / TIMER_TICKS,
                         proj / 100, pmd, pod])

    def value(self, s: SState, h_me, h_opp):
        """P(AI wins) for a state: learned model, or the hand-written fallback."""
        f = self.features(s, h_me, h_opp)
        if self.lr is not None:
            z = float(((f - self.lr["mean"]) / self.lr["scale"]) @ self.lr["coef"] + self.lr["intercept"])
            p = sigmoid(z)
        else:
            pmd, pod = f[6], f[7]
            alive_both = (1 - pmd) * (1 - pod)
            z = 6 * (pod - pmd) + alive_both * 4 * f[5]
            p = float(sigmoid(z))
        if self.aggression:
            p = float(sigmoid(math.log(max(p, 1e-6) / max(1 - p, 1e-6)) + self.aggression * f[5]))
        return p


class StrategicSearch:
    """Expectiminimax and minimax over SState."""
    def __init__(self, win_model: WinModel, opp_model, my_hazard=None, risk_scale=1.0,
                 attack_effect=0.12, trap=False):
        self.wm, self.opp = win_model, opp_model
        self.my_h = (np.array(my_hazard) if my_hazard is not None else MY_HAZARD_DEFAULT) * risk_scale
        self.attack_effect = attack_effect
        self.trap = trap
        self.nodes = 0

    def hazards(self, s: SState, first_ply=False):
        """Crash hazard per road step for me and the opponent."""
        ph = phase_of(TIMER_TICKS - s.tl)
        hm = float(min(0.9, self.my_h[s.mspd] * PHASE_FACTOR[ph]))
        if first_ply and self.trap:
            hm = min(0.9, hm + 0.08 * (s.mspd + 1))
        ho = self.opp.crash_hazard(s.ospd, ph)
        return hm, ho

    def terminal(self, s: SState):
        """Utility if the state is final, else None."""
        if s.ml <= 0.5 and s.ol <= 0.5:
            return 0.5
        if s.ml <= 0.5:
            return 0.0
        if s.ol <= 0.5:
            return 1.0
        if s.tl <= 0:
            return float(sigmoid(2.0 * (s.ms - s.os)))
        return None

    def my_actions(self, s: SState, fire_ok: bool):
        """(speed change, fire) pairs the AI may take."""
        acts = [d for d in (-1, 0, 1) if 0 <= s.mspd + d <= 3]
        out = [(d, False) for d in acts]
        if fire_ok and s.can_fire and s.mch > 0:
            out += [(d, True) for d in acts]
        return out

    def opp_moves(self, s: SState):
        p = self.opp.speed_probs(s.ospd, int(round(s.ol)), int(s.os - s.ms), s.tl)
        return [(d, p[d + 1]) for d in (-1, 0, 1) if p[d + 1] > 0 and 0 <= s.ospd + d <= 3]

    def expectimax(self, s: SState, depth: int, fire_ok=True, first=True):
        """MAX node of expectiminimax. Returns (best_score, best_move)."""
        self.nodes += 1

        utility = self.terminal(s)
        if utility is not None:
            return utility, None
        if depth == 0:
            return self.wm.value(s, *self.hazards(s)), None

        best_score, best_move = -1.0, (0, False)
        for move in self.my_actions(s, fire_ok and first):
            # Not a MIN node: each human reply is weighted by how likely the opponent model says it is
            score = 0.0
            for opp_change, p_opp in self.opp_moves(s):
                score += p_opp * self.chance_value(s, move, opp_change, depth, first)

            if score > best_score:
                best_score, best_move = score, move
        return best_score, best_move

    def chance_value(self, s, move, opp_change, depth, first):
        """CHANCE node: average over who crashes during this tick."""
        self.nodes += 1
        speed_change, fire = move
        s1 = replace(s, mspd=s.mspd + speed_change, ospd=s.ospd + opp_change)
        hm, ho = self.hazards(s1, first)
        rm, ro = rows_per_tick(s1.mspd), rows_per_tick(s1.ospd)
        p_me_crash = 1 - (1 - hm) ** rm
        p_opp_crash = 1 - (1 - ho) ** ro
        if fire:
            p_opp_crash = min(1.0, p_opp_crash + self.attack_effect)

        expected = 0.0
        for me_crash in (0, 1):
            for opp_crash in (0, 1):
                p = ((p_me_crash if me_crash else 1 - p_me_crash)
                     * (p_opp_crash if opp_crash else 1 - p_opp_crash))
                if p < 1e-6:
                    continue
                s2 = replace(s1, ms=s.ms + rm - me_crash, os=s.os + ro - opp_crash, ml=s.ml - me_crash,
                             ol=s.ol - opp_crash, tl=s.tl - 1, mch=s.mch - (1 if fire else 0), can_fire=False)
                expected += p * self.expectimax(s2, depth - 1, False, False)[0]
        return expected

    def expected_next_state(self, s, move, opp_change):
        """Next state with crashes replaced by their expected value (no chance node)."""
        speed_change, fire = move
        s1 = replace(s, mspd=s.mspd + speed_change, ospd=s.ospd + opp_change)
        hm, ho = self.hazards(s1)
        rm, ro = rows_per_tick(s1.mspd), rows_per_tick(s1.ospd)
        p_me_crash = 1 - (1 - hm) ** rm
        p_opp_crash = min(1.0, 1 - (1 - ho) ** ro + (self.attack_effect if fire else 0))
        return replace(s1, ms=s.ms + rm - p_me_crash, os=s.os + ro - p_opp_crash, ml=s.ml - p_me_crash,
                       ol=s.ol - p_opp_crash, tl=s.tl - 1, mch=s.mch - (1 if fire else 0), can_fire=False)

    def minimax(self, s: SState, depth: int, alpha=-math.inf, beta=math.inf, prune=True, fire_ok=True,
                first=True):
        """MAX node (the AI). Returns (best_score, best_move).

        With prune=True this is alpha-beta; with prune=False it is plain minimax.
        """
        self.nodes += 1

        utility = self.terminal(s)
        if utility is not None:
            return utility, None
        if depth == 0:
            return self.wm.value(s, *self.hazards(s)), None

        best_score, best_move = -math.inf, (0, False)
        for move in self.my_actions(s, fire_ok and first):
            score = self.min_value(s, move, depth, alpha, beta, prune)

            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)

            # MIN already has a better option elsewhere, so it will never let us reach this node
            if prune and alpha >= beta:
                break
        return best_score, best_move

    def min_value(self, s, move, depth, alpha, beta, prune):
        """MIN node (the human team picks the speed change that is worst for us)."""
        self.nodes += 1
        best_score = math.inf
        for opp_change in (-1, 0, 1):
            if not 0 <= s.ospd + opp_change <= 3:
                continue
            s2 = self.expected_next_state(s, move, opp_change)

            score = self.minimax(s2, depth - 1, alpha, beta, prune, False, False)[0]
            best_score = min(best_score, score)
            beta = min(beta, best_score)

            # MAX already has a better option elsewhere, so the remaining replies cannot matter
            if prune and alpha >= beta:
                break
        return best_score
