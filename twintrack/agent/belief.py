"""Belief filter over the hidden LFSR state (Bayes filter with a 0/1 likelihood).

Keeps every generator state that still explains the visible rows and uses them to
predict the dark rows.
"""
import math
from typing import Optional

import numpy as np

from ..engine import generator as gen
from ..engine.constants import FSM_OVER, FSM_RACE, LANES, ROWS, SPEED_DIVS
from ..engine.lfsr import ARENA_TAPS, CLASSIC_TAPS, all_states, shift_vec

BIT = np.array([1 << k for k in range(LANES)])
MAX_SAMPLE = 384


def _bits_matrix(masks: np.ndarray) -> np.ndarray:
    """(n,) masks -> (n, 8) 0/1 matrix."""
    return ((masks[:, None] & BIT[None, :]) > 0).astype(float)


def _popcount(a: np.ndarray) -> np.ndarray:
    """How many bits are set in each number (here: how many lanes of a row are blocked)."""
    a = a.copy()
    c = np.zeros_like(a)
    while np.any(a):
        c += a & 1
        a >>= 1
    return c


class LFSRBelief:
    """Set of LFSR states consistent with the rows seen so far."""
    def __init__(self, rules, team: int, seed: int = 0):
        self.rules = rules
        self.bits = 16 if rules.arena_gen else 8
        self.taps = (ARENA_TAPS if rules.arena_gen else CLASSIC_TAPS)[team]
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Back to the prior: every non-lock-up state."""
        self.states = all_states(self.bits)
        self.alive = np.ones(len(self.states), bool)
        self.mclk = None
        self.steps = 0
        self.snaps = {}            # step -> (states at generation, gen timer)
        self.attack_steps = {}     # step -> my lane when an attack row replaced it
        self.pending_attacks = 0
        self.last_opp_charges = 0
        self.row0_empty = True

    @property
    def n_alive(self) -> int:
        return int(self.alive.sum())

    @property
    def entropy_bits(self) -> float:
        return math.log2(max(1, self.n_alive))

    def _compact(self):
        """Drop ruled-out states once fewer than half are left."""
        if self.n_alive < len(self.alive) // 2:
            keep = np.nonzero(self.alive)[0]
            self.states = self.states[keep]
            self.snaps = {k: (s[keep], t) for k, (s, t) in self.snaps.items()}
            self.alive = np.ones(len(keep), bool)

    def update(self, obs):
        """Shift candidates to the current tick and apply new evidence."""
        if obs.fsm != FSM_RACE:
            if obs.fsm != FSM_OVER:
                self.reset()
            return
        if self.mclk is None or obs.mclk < self.mclk:
            self.reset()
            self.mclk = obs.mclk
            self.steps = obs.me.road_steps
            self.last_opp_charges = obs.opp.charges

        # The opponent fired if their charge count fell; their attack will land on my road.
        if obs.opp.charges < self.last_opp_charges:
            self.pending_attacks += self.last_opp_charges - obs.opp.charges
        self.last_opp_charges = obs.opp.charges

        # snapshot candidates at each road step: that state generated the new row
        n_new = obs.me.road_steps - self.steps
        div = SPEED_DIVS[obs.me.speed]
        for j in range(n_new):
            # several steps can arrive at once (delayed screen); they are one divider apart
            step_mclk = obs.me.last_step_mclk - div * (n_new - 1 - j)
            if step_mclk > self.mclk:
                self.states = shift_vec(self.states, self.taps, self.bits, step_mclk - self.mclk)
                self.mclk = step_mclk
            self.steps += 1
            self.snaps[self.steps] = (self.states.copy(), (step_mclk - 1) // 16)
            if self.pending_attacks:
                self.pending_attacks -= 1
                self.attack_steps[self.steps] = obs.me.lane
            if j == n_new - 1:
                self._observe_new_row(obs)
        if obs.mclk > self.mclk:
            self.states = shift_vec(self.states, self.taps, self.bits, obs.mclk - self.mclk)
            self.mclk = obs.mclk

        for k in [k for k in self.snaps if k <= self.steps - ROWS]:
            del self.snaps[k]
        self.attack_steps = {k: v for k, v in self.attack_steps.items() if k > self.steps - ROWS}
        self._compact()
        if self.n_alive == 0:            # inconsistent evidence: start again
            mclk, steps = self.mclk, self.steps
            self.reset()
            self.mclk, self.steps = mclk, steps
        r0 = obs.me.rows[0]
        self.row0_empty = r0 is None or r0[0] == 0

    def _observe_new_row(self, obs):
        """Rule out candidates whose row disagrees with the newly visible one."""
        L = self.rules.lit_from
        k = self.steps - L                   # step that generated the row now at row L
        if k < 1 or k not in self.snaps:
            return
        mask, coin, kind = obs.me.rows[L]
        if kind == 2:                        # attack rows carry no generator evidence
            return
        states, t = self.snaps[k]
        idx = np.nonzero(self.alive)[0]
        s = states[idx]
        if self.rules.arena_gen:
            pm, pc = gen.arena_row_vec(s, gen.phase_of(t))
        else:
            prev = obs.me.rows[L + 1] if L + 1 < ROWS else gen.EMPTY
            pm, pc = gen.classic_row_vec(s, np.full(len(s), prev[0] == 0))
        if self.rules.noise_p > 0:
            # allow one extra noise lane, only on rows where noise could have added one
            extra_n = _popcount(mask & ~pm)
            eligible = ((pm == 0) & (pc == -1)) | ((pm != 0) & (_popcount(pm) < 3))
            ok = ((pm & ~mask) == 0) & (pc == coin) & ((extra_n == 0) | (eligible & (extra_n == 1)))
        else:
            ok = (pm == mask) & (pc == coin)
        self.alive[idx[~ok]] = False

    def _sample(self, states):
        """Up to MAX_SAMPLE surviving candidates."""
        idx = np.nonzero(self.alive)[0]
        if len(idx) > MAX_SAMPLE:
            idx = self.rng.choice(idx, MAX_SAMPLE, replace=False)
        return states[idx]

    def _row_probs(self, masks, coins, my_lane=None, attack=False):
        """Per-lane barrier and coin probabilities for one row."""
        if attack and my_lane is not None:
            p = np.zeros(LANES)
            for ln in (my_lane - 1, my_lane, my_lane + 1):
                if 0 <= ln < LANES:
                    p[ln] = 0.67
            return p, np.zeros(LANES)
        B = _bits_matrix(masks)
        if self.rules.noise_p > 0:
            pc = _popcount(masks)
            elig = ((masks == 0) & (coins == -1)) | ((masks != 0) & (pc < 3))
            B = B + (1 - B) * (self.rules.noise_p / LANES) * elig[:, None]
        C = np.zeros((len(coins), LANES))
        has = coins >= 0
        C[np.nonzero(has)[0], coins[has]] = 1
        return B.mean(0), C.mean(0)

    def _future_rows(self, speed, maxk):
        """Rows not generated yet: shift sampled candidates to each future road step and generate
        the row each would produce. None marks a row that an expected attack will replace."""
        fut = {}
        if self.mclk is None or maxk <= self.steps:
            return fut
        div = SPEED_DIVS[speed]
        s = self._sample(self.states)
        now = self.mclk
        prev_empty = np.full(len(s), self.row0_empty)
        pend = self.pending_attacks
        for k in range(self.steps + 1, maxk + 1):
            m_k = (self.mclk // div + (k - self.steps)) * div
            s = shift_vec(s, self.taps, self.bits, max(0, m_k - now))
            now = m_k
            if pend:
                pend -= 1
                fut[k] = None
                prev_empty = np.zeros(len(s), bool)
                continue
            if self.rules.arena_gen:
                pm, pc = gen.arena_row_vec(s, gen.phase_of((m_k - 1) // 16))
            else:
                pm, pc = gen.classic_row_vec(s, prev_empty)
                prev_empty = pm == 0
            fut[k] = (pm, pc)
        return fut

    def predict(self, obs, horizon: int, speed: Optional[int] = None):
        """Risk and coin probabilities for the next `horizon` rows.

        Returns (risk[H,8], coin[H,8], known[H]); known is True for visible rows.
        """
        speed = obs.me.speed if speed is None else speed
        risk = np.zeros((horizon, LANES))
        coin = np.zeros((horizon, LANES))
        known = np.zeros(horizon, bool)
        rows, S = obs.me.rows, obs.me.road_steps
        # 1) visible rows are copied exactly; the others are noted in `need` (road step -> t)
        need = {}
        for t in range(1, horizon + 1):
            j = ROWS - 1 - t
            if j >= 0 and rows[j] is not None:
                m, c, _ = rows[j]
                risk[t - 1] = [(m >> l) & 1 for l in range(LANES)]
                if c >= 0:
                    coin[t - 1, c] = 1
                known[t - 1] = True
            else:
                need[S - j] = t
        if not need:
            return risk, coin, known

        # 2) rows not generated yet are simulated from the candidates
        fut = self._future_rows(speed, max(need))

        # 3) every row in `need` gets probabilities: attack rows, simulated rows, or dark rows
        #    regenerated from the candidate snapshot taken when they were created
        for k, t in need.items():
            if k in self.attack_steps:
                risk[t - 1], coin[t - 1] = self._row_probs(None, None, self.attack_steps[k], True)
            elif k in fut:
                row = fut[k]
                if row is None:
                    risk[t - 1], coin[t - 1] = self._row_probs(None, None, obs.me.lane, True)
                else:
                    risk[t - 1], coin[t - 1] = self._row_probs(*row)
            elif k in self.snaps:
                st, tm = self.snaps[k]
                s = self._sample(st)
                if self.rules.arena_gen:
                    pm, pc = gen.arena_row_vec(s, gen.phase_of(tm))
                else:
                    pm, pc = gen.classic_row_vec(s, np.ones(len(s), bool))
                risk[t - 1], coin[t - 1] = self._row_probs(pm, pc)
        return risk, coin, known
