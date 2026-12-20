"""Simulated human team, used as a training opponent."""
import random

import numpy as np

from ..agent.base import Policy
from ..agent.key_memory import KeyPressMemory
from ..engine.constants import LANES, MCLK_HZ, ROWS, TIMER_TICKS
from ..engine.game import Action
from ..engine.generator import phase_of

STYLE_PRESETS = {
    "aggressive":   dict(pref_speed=3, adapt=0.8, look=3, miss=0.035, react=(3, 5), press_gap=2,
                         fire_p=0.55, coin_greed=0.6, jitter=0.08, tilt=0.5),
    "balanced":     dict(pref_speed=2, adapt=1.0, look=4, miss=0.02, react=(3, 6), press_gap=2,
                         fire_p=0.35, coin_greed=0.4, jitter=0.06, tilt=1.0),
    "conservative": dict(pref_speed=1, adapt=1.0, look=4, miss=0.012, react=(4, 7), press_gap=2,
                         fire_p=0.15, coin_greed=0.2, jitter=0.05, tilt=1.0),
}


class HumanSim(Policy):
    """Plays like a person: delayed, imperfect and rate-limited."""
    def __init__(self, style="balanced", models=None, seed=0, label=None):
        self.style = style
        self.p = dict(STYLE_PRESETS.get(style, STYLE_PRESETS["balanced"]))
        self.tree = None
        if models:
            style_trees = (models.get("styles") or {}).get("speed_trees", {})
            self.tree = style_trees.get(style, models.get("speed_tree"))
            rt = models.get("reaction_ms")
            if rt:
                lo = max(1, round(rt["p25"] * MCLK_HZ / 1000))
                self.p["react"] = (lo, max(lo, round(rt["p75"] * MCLK_HZ / 1000)))
        self.name = label or f"humansim_{style}"
        self.base_seed = seed

    def personalise(self, seed):
        """Give a pseudo-player its own quirks (+-25% on skill parameters)."""
        r = random.Random(seed)
        self.p["miss"] = self.p["miss"] * r.uniform(0.75, 1.25)
        self.p["fire_p"] = min(1.0, self.p["fire_p"] * r.uniform(0.75, 1.25))
        self.p["coin_greed"] = self.p["coin_greed"] * r.uniform(0.75, 1.25)
        self.p["look"] = max(1, self.p["look"] + r.choice((-1, 0, 0, 1)))
        lo, hi = self.p["react"]
        shift = r.choice((-1, 0, 0, 1))
        self.p["react"] = (max(2, lo + shift), max(2, hi + shift))
        return self

    def reset(self, team, rules, seed=0):
        """Fresh state for a new match."""
        super().reset(team, rules, seed)
        self.rng = random.Random(seed * 7919 + self.base_seed)
        self.queue = []
        self.delay = self.rng.randint(*self.p["react"])
        self.key_memory = KeyPressMemory()
        self.target_lane = None
        self.ignored = set()
        self.last_press = -99
        self.target_speed = self.p["pref_speed"]
        self.last_timer = -1
        self.prev_lives = 3
        self.tilt_until = -1

    def _driver(self, o):
        """Dodge the nearest visible barrier, sometimes chase a coin."""
        lane = o.me.lane
        rows = o.me.rows
        look = self.p["look"]
        # scan visible rows nearest-first (the for/else runs when no barrier was found)
        for j in range(ROWS - 2, max(-1, ROWS - 2 - look), -1):
            row = rows[j]
            if row is None:
                continue
            key = (o.me.road_steps - j)
            if (row[0] >> lane) & 1 and key not in self.ignored:
                if self.rng.random() < self.p["miss"]:
                    self.ignored.add(key)          # did not notice this one
                    continue
                free = [l for l in range(LANES) if not (row[0] >> l) & 1]
                nxt = rows[j - 1] if j - 1 >= 0 else None
                free.sort(key=lambda l: (abs(l - lane) + (0.5 if nxt and (nxt[0] >> l) & 1 else 0),
                                         self.rng.random()))
                self.target_lane = free[0] if free else lane
                break
        else:
            if self.target_lane is None or self.target_lane == lane:
                coins = [(j, r[1]) for j, r in enumerate(rows) if r is not None and r[1] >= 0 and j < ROWS - 1]
                if coins and self.rng.random() < self.p["coin_greed"] * 0.1:
                    self.target_lane = coins[-1][1]
        if self.target_lane is None or self.target_lane == lane:
            return 0
        return 1 if self.target_lane > lane else -1

    def _codriver(self, o):
        """Pick a target speed once per timer tick."""
        if o.timer == self.last_timer:
            return
        self.last_timer = o.timer
        gap = o.me.score - o.opp.score
        tl = TIMER_TICKS - o.timer
        if self.tree is not None:
            x = np.array([[o.me.speed, o.me.lives, gap, tl, phase_of(o.timer)]], float)
            probs = self.tree.predict_proba(x)[0]
            d = int(self.rng.choices(list(self.tree.classes_), weights=list(probs))[0])
            self.target_speed = min(3, max(0, o.me.speed + d))
            return
        t = self.p["pref_speed"]
        if gap < -15 and tl < 60:
            t += self.p["adapt"]
        if gap < -60:
            t += self.p["adapt"]
        if gap > 25 and tl < 50:
            t -= self.p["adapt"]
        if o.me.lives == 1:
            t -= self.p["adapt"]
        if o.me.lives < self.prev_lives:          # tilt: ease off for a few seconds after a crash
            self.tilt_until = o.timer + 4
        self.prev_lives = o.me.lives
        if o.timer < self.tilt_until:
            t -= self.p["tilt"]
        if self.rng.random() < self.p["jitter"]:
            t += self.rng.choice((-1, 1))
        self.target_speed = int(min(3, max(0, round(t))))

    def act(self, obs):
        """One tick of play on a delayed screen."""
        self.queue.append(obs)
        if len(self.queue) > 16:
            self.queue.pop(0)
        if obs.timer != self.last_timer and self.rng.random() < 0.3:
            self.delay = self.rng.randint(*self.p["react"])
        o = self.queue[max(0, len(self.queue) - 1 - self.delay)]
        if obs.fsm != "RACE":
            return Action()
        po = self.key_memory.project(o, obs.mclk)
        steer, ds, fire = 0, 0, False
        if obs.mclk - self.last_press >= self.p["press_gap"]:
            steer = self._driver(po)
            self._codriver(po)
            if not steer and self.target_speed != po.me.speed:
                ds = 1 if self.target_speed > po.me.speed else -1
            if steer or ds:
                self.last_press = obs.mclk
        if po.me.attack_ready and obs.mclk % 16 == 0 and self.rng.random() < self.p["fire_p"]:
            fire = True
        self.key_memory.record(obs.mclk, steer, ds)
        return Action(steer, ds, fire)


def humansim_pool(models=None, seed=0):
    """One HumanSim per style: learned styles when available, presets otherwise."""
    styles = list(STYLE_PRESETS)
    if models and models.get("styles"):
        styles = list(models["styles"]["labels"])
    return [HumanSim(s, models, seed + i) for i, s in enumerate(styles)]
