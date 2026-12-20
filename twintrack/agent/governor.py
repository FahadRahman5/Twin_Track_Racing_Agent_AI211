"""Fairness governor: delays what the AI sees (200-333 ms, or the measured human range) and limits key presses (~8/s)."""
import random
from collections import deque

from ..engine.constants import MCLK_HZ
from ..engine.game import Action
from .base import Policy

MODES = ("fair", "rookie", "unleashed")


class Governor(Policy):
    """Wraps a policy with human reaction time and key-press rate."""
    def __init__(self, inner: Policy, mode="fair", solo=False, delay_ticks=(3, 5),
                 events_per_s=8.0, noise=0.12, seed=0):
        assert mode in MODES
        self.inner, self.mode, self.solo = inner, mode, solo
        self.delay_range = delay_ticks
        self.rate = events_per_s * (0.75 if solo else 1.0)
        self.noise = noise
        self.rng = random.Random(seed)
        self.name = getattr(inner, "name", "ai")

    @classmethod
    def from_human_reaction(cls, inner, reaction_ms, **kw):
        """Use the 25th to 75th percentile of measured human reaction times as the delay range."""
        floor = 3                                   # never faster than 200 ms, whatever the data says
        lo = max(floor, round(reaction_ms["p25"] * MCLK_HZ / 1000))
        hi = max(lo + 1, round(reaction_ms["p75"] * MCLK_HZ / 1000))
        return cls(inner, delay_ticks=(lo, hi), **kw)

    def reset(self, team, rules, seed=0):
        super().reset(team, rules, seed)
        self.inner.reset(team, rules, seed)
        self.queue = deque(maxlen=16)
        self.delay = self.target_delay = self.rng.randint(*self.delay_range)
        self.tokens = self.rate
        self.last_timer = -1

    def act(self, obs):
        """Act on a delayed observation and drop presses over the budget."""
        if self.mode == "unleashed":
            return self.inner.act(obs)
        self.queue.append(obs)
        if obs.timer != self.last_timer:
            self.last_timer = obs.timer
            self.target_delay = self.rng.randint(*self.delay_range)
        # drift one tick at a time so the agent never sees time run backwards or skip
        if self.delay < self.target_delay:
            self.delay += 1
        elif self.delay > self.target_delay:
            self.delay -= 1
        # The screen the AI sees is the one from `delay` ticks ago (the oldest one we have, early on).
        seen = self.queue[0] if len(self.queue) <= self.delay else self.queue[-1 - self.delay]
        if hasattr(self.inner, "now_mclk"):
            self.inner.now_mclk = obs.mclk      # a player always knows what time it is
        a = self.inner.act(seen)
        if self.mode == "rookie" and self.rng.random() < self.noise:
            a = Action(self.rng.choice((-1, 0, 1)), a.speed, a.fire)
        # key-press budget: it refills a little every tick and each key press costs one token
        self.tokens = min(self.rate, self.tokens + self.rate / MCLK_HZ)
        steer = a.steer if (a.steer == 0 or self._spend_token()) else 0
        speed = a.speed if (a.speed == 0 or self._spend_token()) else 0
        fire = a.fire and self._spend_token()
        out = Action(steer, speed, fire)
        if hasattr(self.inner, "on_emitted"):
            self.inner.on_emitted(obs.mclk, out)
        return out

    def _spend_token(self):
        """Pay one token for a key press. Without a token the press is dropped."""
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False

    def xray(self):
        d = self.inner.xray()
        d["delay_ms"] = round(self.delay * 1000 / MCLK_HZ)
        return d
