"""HybridAgent: belief filter, driver, co-driver and opponent model put together."""

from ..engine.game import Action
from .base import Policy
from .belief import LFSRBelief
from .codriver import CoDriver
from .config import AgentConfig
from .key_memory import KeyPressMemory
from ..engine.constants import FSM_RACE
from .driver import Blackboard, Driver
from .models import ModelBundle
from .opponent_model import OpponentModel


class HybridAgent(Policy):
    """The full AI team."""
    def __init__(self, cfg: AgentConfig = None, models: ModelBundle = None):
        self.cfg = cfg or AgentConfig()
        self.models = models if models is not None else ModelBundle.empty()
        self.name = f"{self.cfg.name}"
        self.codriver_factory = None      # lets Q-learning training swap in its own co-driver

    def reset(self, team, rules, seed=0):
        """Build fresh components for a new match."""
        super().reset(team, rules, seed)
        self.bb = Blackboard()
        self.belief = LFSRBelief(rules, team, seed) if self.cfg.use_belief else None
        self.opp = OpponentModel(self.models.human, self.cfg.use_opp_model, self.cfg.use_styles)
        self.driver = Driver(self.cfg, self.belief, self.bb)
        self.codriver = CoDriver(self.cfg, self.opp, self.bb, self.models.win_lr,
                                 self.models.my_hazard, self.models.qtable)
        if self.codriver_factory:
            self.codriver = self.codriver_factory(self.bb)
        self.key_memory = KeyPressMemory()
        self.now_mclk = None          # set by the governor: the real current tick

    def on_emitted(self, mclk, action):
        """The governor reports which presses actually left the keyboard."""
        self.key_memory.record(mclk, action.steer, action.speed)

    def act(self, obs) -> Action:
        """Update beliefs, project to now, then ask co-driver and driver."""
        if self.belief is not None:
            self.belief.update(obs)
        if obs.fsm != FSM_RACE:
            return Action()
        self.opp.observe(obs)
        now = obs.mclk if self.now_mclk is None else self.now_mclk
        pobs = self.key_memory.project(obs, now)
        ds, fire = self.codriver.act(pobs)
        steer = self.driver.act(pobs)
        self.bb.opp_style = self.opp.style
        self.key_memory.record(now, steer, ds)
        return Action(steer, ds, fire)

    def xray(self):
        """Data for the X-ray overlay."""
        b = self.belief
        return {
            "plan": list(self.bb.plan),
            "risk": self.bb.risk,
            "safe_horizon": self.bb.safe_horizon,
            "trap": self.bb.trap_ahead,
            "p_win": self.bb.p_win,
            "codriver": dict(self.bb.last_codriver),
            "target_speed": self.bb.target_speed,
            "style": self.bb.opp_style,
            "candidates": b.n_alive if b else None,
            "entropy": b.entropy_bits if b else None,
            "shield": self.bb.shield_overrides,
        }
