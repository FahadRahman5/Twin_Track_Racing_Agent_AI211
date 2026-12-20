"""Training loop for the Q-learning co-driver."""
import random

from ..agent.codriver import Q_ACTIONS, q_state
from ..agent.config import AgentConfig
from ..agent.governor import Governor
from ..agent.hybrid import HybridAgent
from ..engine.rules import ARENA
from ..learn.qlearning import QTable
from .humansim import humansim_pool
from .runner import run_match


class QLearningCoDriver:
    """Co-driver that learns while playing."""
    def __init__(self, table: QTable, bb):
        self.q, self.bb = table, bb
        self.last_timer = -1
        self.prev = None
        self.target = 0
        self.fire_now = False
        self.prev_diff = 0

    def act(self, obs):
        """Update Q once per timer tick, then act epsilon-greedily."""
        if obs.timer != self.last_timer:
            self.last_timer = obs.timer
            s = q_state(obs, self.bb)
            diff = obs.me.score - obs.opp.score
            if self.prev is not None:
                ps, pa = self.prev
                r = (diff - self.prev_diff) / 100.0
                self.q.update(ps, pa, r, s, False)
            a = self.q.act(s, explore=True)
            self.prev, self.prev_diff = (s, a), diff
            d, fire = Q_ACTIONS[a]
            self.target = min(3, max(0, obs.me.speed + d))
            self.fire_now = fire and obs.me.attack_ready
            self.bb.target_speed = self.target
        ds = 1 if self.target > obs.me.speed else (-1 if self.target < obs.me.speed else 0)
        f, self.fire_now = self.fire_now, False
        return ds, f

    def finish(self, outcome):
        if self.prev is not None:
            ps, pa = self.prev
            self.q.update(ps, pa, {1.0: 1.0, 0.5: 0.0, 0.0: -1.0}[outcome], ps, True)


def train_q(episodes=300, models=None, seed=0, log=print, base_cfg=None):
    """Play episodes against simulated humans and return the table and learning curve."""
    table = QTable(len(Q_ACTIONS), alpha=0.15, gamma=0.97, epsilon=0.25, seed=seed)
    pool = humansim_pool(models.human if models else None, seed)
    cfg = (base_cfg or AgentConfig()).with_(use_belief=False, horizon=8)
    rng = random.Random(seed)
    curve = []
    for ep in range(episodes):
        table.epsilon = max(0.03, 0.25 * (1 - ep / episodes))
        agent = HybridAgent(cfg, models)
        gov = Governor(agent, "fair", seed=ep)
        opp = rng.choice(pool)
        side = ep % 2
        agent.codriver_factory = lambda bb: QLearningCoDriver(table, bb)
        r = run_match(gov, opp, ARENA, 50000 + ep) if side == 0 else run_match(opp, gov, ARENA, 50000 + ep)
        outcome = r.outcome_for(side)
        agent.codriver.finish(outcome)
        curve.append(dict(episode=ep, outcome=outcome, margin=r.margin_for(side), epsilon=table.epsilon,
                          opponent=opp.name, states=len(table.q)))
        if ep % 25 == 0:
            recent = curve[-25:]
            log(f"  q ep {ep}: win {sum(c['outcome'] for c in recent) / len(recent):.2f} states {len(table.q)}")
    return table, curve
