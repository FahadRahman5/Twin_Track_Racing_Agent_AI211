"""Opponent model: speed tree, Bayes-net crash hazard and play-style detection."""

import numpy as np

from ..engine.constants import TIMER_TICKS
from ..engine.generator import phase_of

SPEED_FEATURES = ["speed", "lives", "gap", "time_left", "phase"]
STYLE_FEATURES = ["mean_speed", "speed_changes_per_tick", "lane_changes_per_row",
                  "hits_per_100_rows", "fire_rate", "speed_behind_minus_ahead"]
DEFAULT_HAZARD = np.array([0.004, 0.008, 0.016, 0.035])   # per road step, by speed
PHASE_FACTOR = np.array([1.0, 1.4, 1.9])
STYLE_WINDOW_MCLK = 300                                     # 20 s at 15 Hz


class StyleTracker:
    """Accumulates the behaviour vector of one team from what is visible."""

    def __init__(self):
        self.ticks = 0
        self.speed_sum = 0
        self.speed_changes = 0
        self.lane_changes = 0
        self.rows = 0
        self.hits = 0
        self.fires = 0
        self.charges_seen = 0
        self.behind = [0, 0]
        self.ahead = [0, 0]
        self.prev = None

    def update(self, v, other_score, timer_tick: bool):
        """v = the tracked team's TeamView; other_score = the other team's score."""
        if self.prev is not None:
            p = self.prev
            self.lane_changes += v.lane != p.lane
            self.speed_changes += v.speed != p.speed
            self.rows += max(0, v.road_steps - p.road_steps)
            self.hits += max(0, p.lives - v.lives)
            if v.charges < p.charges:
                self.fires += p.charges - v.charges
            if v.charges > p.charges:
                self.charges_seen += v.charges - p.charges
        if timer_tick:
            self.ticks += 1
            self.speed_sum += v.speed
            gap = v.score - other_score
            if gap < -10:
                self.behind[0] += v.speed
                self.behind[1] += 1
            elif gap > 10:
                self.ahead[0] += v.speed
                self.ahead[1] += 1
        self.prev = v

    def vector(self):
        """The six-number style vector seen so far."""
        t = max(1, self.ticks)
        sb = self.behind[0] / self.behind[1] if self.behind[1] else self.speed_sum / t
        sa = self.ahead[0] / self.ahead[1] if self.ahead[1] else self.speed_sum / t
        return np.array([self.speed_sum / t, self.speed_changes / t,
                         self.lane_changes / max(1, self.rows), 100 * self.hits / max(1, self.rows),
                         self.fires / max(1, self.charges_seen), sb - sa])


class OpponentModel:
    """Predicts the opponent's speed changes and crash hazard."""
    def __init__(self, models=None, use_learned=True, use_styles=True):
        m = models if use_learned else None
        self.tree = m.get("speed_tree") if m else None           # sklearn DecisionTreeClassifier
        self.bn = m.get("bayesnet") if m else None               # learn.bayesnet.BayesNet
        self.styles = m.get("styles") if m else None             # scaler, kmeans, labels, per-style trees
        self.style_trees = self.styles["speed_trees"] if self.styles else {}
        self.use_styles = use_styles and self.styles is not None
        self.reset()

    def reset(self):
        self.tracker = StyleTracker()
        self.style = "unknown"
        self._last_timer = -1
        self._hazard_cache = {}

    def observe(self, obs):
        """Track the opponent; classify its style after 20 s."""
        tick = obs.timer != self._last_timer
        self._last_timer = obs.timer
        self.tracker.update(obs.opp, obs.me.score, tick)
        if self.use_styles and self.style == "unknown" and obs.mclk >= STYLE_WINDOW_MCLK:
            z = self.styles["scaler"].transform(self.tracker.vector()[None])
            self.style = self.styles["labels"][int(self.styles["kmeans"].predict(z)[0])]

    def speed_probs(self, speed, lives, gap, time_left):
        """P(dspeed = -1, 0, +1) for the opponent on the next timer tick."""
        x = np.array([[speed, lives, gap, time_left, phase_of(TIMER_TICKS - time_left)]], float)
        tree = self.style_trees.get(self.style) if self.use_styles else None
        if tree is None:
            tree = self.tree
        if tree is not None:
            p = np.zeros(3)
            for c, pc in zip(tree.classes_, tree.predict_proba(x)[0]):
                p[int(c) + 1] = pc
        else:
            # uniform-ish human prior: mostly hold, push when behind late
            push = 0.15 + (0.25 if gap < -10 and time_left < 40 else 0)
            p = np.array([0.1, 1 - 0.1 - push, push])
        if speed == 0:
            p[1] += p[0]
            p[0] = 0
        if speed == 3:
            p[1] += p[2]
            p[2] = 0
        return p / p.sum()

    def crash_hazard(self, speed, phase):
        """Crash chance per road step (Bayes net, else defaults), cached."""
        key = (speed, phase)
        if key not in self._hazard_cache:
            if self.bn is not None:
                h = float(self.bn.query("Crash", {"Speed": int(speed), "Phase": int(phase)})[1])
            else:
                h = float(DEFAULT_HAZARD[speed] * PHASE_FACTOR[phase])
            self._hazard_cache[key] = h
        return self._hazard_cache[key]
