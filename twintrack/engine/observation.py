"""What a player may see: builds the Observation (dark rows are None)."""
from dataclasses import dataclass
from typing import Optional, Tuple

from .constants import SPEED_DIVS
from .game import Game
from .rules import RuleSet


@dataclass(frozen=True)
class TeamView:
    """One team as seen on screen."""
    rows: Tuple[Optional[tuple], ...]   # row 0..7; None = dark
    lane: int
    speed: int
    lives: int
    score: int
    charges: int
    attack_ready: bool
    steer_cd: int
    road_steps: int
    last_step_mclk: int
    hit_flash: int

    @property
    def dead(self) -> bool:
        return self.lives <= 0


@dataclass(frozen=True)
class Observation:
    """Everything one player can see."""
    team: int                 # 0 = left road, 1 = right road
    me: TeamView
    opp: TeamView
    mclk: int
    timer: int
    fsm: str
    result: Optional[str]
    rules: RuleSet

    @property
    def time_left(self) -> int:
        from .constants import TIMER_TICKS
        return TIMER_TICKS - self.timer

    def next_step_mclk(self, speed: Optional[int] = None) -> int:
        d = SPEED_DIVS[self.me.speed if speed is None else speed]
        return (self.mclk // d + 1) * d


def _view(g: Game, i: int) -> TeamView:
    """TeamView with dark rows replaced by None."""
    t, lit = g.teams[i], g.rules.lit_from
    rows = tuple(row if k >= lit else None for k, row in enumerate(t.road))
    return TeamView(rows, t.lane, t.speed, t.lives, t.score, t.charges,
                    t.attack_cd == 0 and t.charges > 0, t.steer_cd, t.road_steps,
                    t.last_step_mclk, t.hit_flash)


def observe(g: Game, i: int) -> Observation:
    return Observation(i, _view(g, i), _view(g, 1 - i), g.mclk, g.timer, g.fsm, g.result, g.rules)
