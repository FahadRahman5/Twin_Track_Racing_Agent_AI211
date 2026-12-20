"""Policy interface shared by the AI, the bots and the simulated humans."""
from ..engine.game import NOOP, Action


class Policy:
    """Base class: reset() once, act(obs) every tick."""
    name = "policy"

    def reset(self, team: int, rules, seed: int = 0):
        self.team, self.rules, self.seed = team, rules, seed

    def act(self, obs) -> Action:
        return NOOP

    def xray(self) -> dict:
        return {}
