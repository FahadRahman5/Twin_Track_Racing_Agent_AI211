"""Plays one headless match between two policies."""
import time
from dataclasses import dataclass, field

from ..engine import Game, observe
from ..engine.constants import RESULT_DRAW, RESULT_WIN_A


@dataclass
class MatchResult:
    """Summary of one finished match."""
    seed: int
    result: str
    score: tuple
    lives: tuple
    rows: tuple
    coins: tuple
    hits: tuple
    attacks: tuple
    mclk: int
    ms: float
    extra: dict = field(default_factory=dict)

    def outcome_for(self, team: int) -> float:
        """1 win, 0.5 draw, 0 loss from `team`'s point of view."""
        if self.result == RESULT_DRAW:
            return 0.5
        return 1.0 if (self.result == RESULT_WIN_A) == (team == 0) else 0.0

    def margin_for(self, team: int) -> int:
        return self.score[team] - self.score[1 - team]


def run_match(policy_a, policy_b, rules, seed, logger=None, labels=("A", "B"), wait_ticks=None):
    """Play one match to the end."""
    t0 = time.perf_counter()
    g = Game(rules, seed)
    policy_a.reset(0, rules, seed * 2 + 1)
    policy_b.reset(1, rules, seed * 2 + 2)
    g.new_match(wait_ticks)
    if logger:
        logger.begin(g, labels, seed)
    while not g.over:
        oa, ob = observe(g, 0), observe(g, 1)
        acts = (policy_a.act(oa), policy_b.act(ob))
        g.tick(acts)
        if logger:
            logger.tick(g, acts, (policy_a, policy_b))
    a, b = g.teams
    res = MatchResult(seed, g.result, (a.score, b.score), (a.lives, b.lives),
                      (a.rows_survived, b.rows_survived), (a.coins, b.coins), (a.hits, b.hits),
                      (a.attacks_fired, b.attacks_fired), g.mclk, (time.perf_counter() - t0) * 1000)
    if logger:
        logger.end(g, res)
    return res
