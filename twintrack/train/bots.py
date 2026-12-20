"""Scripted baseline opponents."""
import random

from ..agent.base import Policy
from ..agent.config import AgentConfig
from ..agent.driver import reflex_dodge
from ..agent.hybrid import HybridAgent
from ..engine.constants import LANES, ROWS
from ..engine.game import Action


def _speed_toward(obs, target):
    return 1 if obs.me.speed < target else (-1 if obs.me.speed > target else 0)


class RandomBot(Policy):
    """Presses random keys."""
    name = "random"

    def reset(self, team, rules, seed=0):
        super().reset(team, rules, seed)
        self.rng = random.Random(seed)

    def act(self, obs):
        r = self.rng.random
        return Action(self.rng.choice((-1, 0, 0, 0, 1)), self.rng.choice((-1, 0, 0, 0, 0, 0, 1)), r() < 0.02)


class FixedSpeedReflex(Policy):
    """Reflex dodge on row 6 at a fixed speed: Turtle (0), Reflex (1), Berserker (3)."""

    def __init__(self, speed, name, fire=False):
        self.speed, self.name, self.fire = speed, name, fire

    def act(self, obs):
        return Action(reflex_dodge(obs), _speed_toward(obs, self.speed), self.fire and obs.me.attack_ready)


class GreedyBot(Policy):
    """Looks at every visible row, picks the lane with the longest clear run
    (coins break ties), runs at speed 2, fires as soon as it can."""
    name = "greedy"

    def act(self, obs):
        """Head for the longest clear lane at speed 2."""
        rows, lane = obs.me.rows, obs.me.lane
        best = None
        for l2 in range(LANES):
            clear = 0
            for j in range(ROWS - 2, -1, -1):
                row = rows[j]
                if row is None or (row[0] >> l2) & 1:
                    break
                clear += 1
            coin = sum(1 for j in range(ROWS - 1) if rows[j] is not None and rows[j][1] == l2)
            score = clear * 2 + coin - 0.6 * abs(l2 - lane)
            if best is None or score > best[0]:
                best = (score, l2)
        steer = 0 if best[1] == lane else (1 if best[1] > lane else -1)
        dodge = reflex_dodge(obs)
        if dodge:
            steer = dodge
        return Action(steer, _speed_toward(obs, 2), obs.me.attack_ready)


def search_only_agent():
    """CSP + A* without belief, opponent model, learned evaluation or tuning."""
    cfg = AgentConfig(use_belief=False, codriver="fixed", fixed_speed=2, use_opp_model=False,
                      use_styles=False, use_kb=False, use_win_model=False, name="search_only")
    return HybridAgent(cfg)


def make_bot(name):
    """Bot by name."""
    return {
        "random": RandomBot,
        "turtle": lambda: FixedSpeedReflex(0, "turtle"),
        "reflex": lambda: FixedSpeedReflex(1, "reflex"),
        "berserker": lambda: FixedSpeedReflex(3, "berserker", fire=True),
        "greedy": GreedyBot,
        "search_only": search_only_agent,
    }[name]()
