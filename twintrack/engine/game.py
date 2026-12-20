"""Game state and the per-tick update, in the same order as the hardware."""
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..logic.referee import decide
from . import generator as gen
from .constants import (FSM_IDLE, FSM_OVER, FSM_RACE, JUDGE_ROW, LANES, ROWS,
                        SPEED_DIVS, START_LANE, START_LIVES, TIMER_DIV, TIMER_TICKS)
from .lfsr import ARENA_TAPS, CLASSIC_TAPS, LFSR
from .rules import CLASSIC, RuleSet


@dataclass(frozen=True)
class Action:
    steer: int = 0      # -1 left, 0 none, +1 right
    speed: int = 0      # -1 slower, 0 none, +1 faster
    fire: bool = False  # co-driver attack (Arena only)


NOOP = Action()


@dataclass
class Team:
    """State of one team."""
    lfsr: LFSR
    road: List[tuple] = field(default_factory=lambda: [gen.EMPTY] * ROWS)
    lane: int = START_LANE
    speed: int = 0
    lives: int = START_LIVES
    score: int = 0
    rows_survived: int = 0
    coins: int = 0
    hits: int = 0
    charges: int = 0
    next_charge_at: int = 0
    attack_cd: int = 0
    steer_cd: int = 0
    pending_attacks: int = 0
    road_steps: int = 0
    last_step_mclk: int = 0
    hit_flash: int = 0
    attacks_fired: int = 0

    @property
    def dead(self) -> bool:
        return self.lives <= 0


class Game:
    """One match: both teams, the LFSRs and the clocks."""
    def __init__(self, rules: RuleSet = CLASSIC, seed: Optional[int] = None):
        self.rules = rules
        self.rng = random.Random(seed)
        bits = 16 if rules.arena_gen else 8
        taps = ARENA_TAPS if rules.arena_gen else CLASSIC_TAPS
        # Power-on reset clears both LFSRs to zero, which is never the lock-up state.
        self.teams = [Team(LFSR(taps[0], bits, 0)), Team(LFSR(taps[1], bits, 0))]
        self.noise_rng = [random.Random(self.rng.random()), random.Random(self.rng.random())]
        self.fsm = FSM_IDLE
        self.mclk = 0
        self.timer = 0
        self.result: Optional[str] = None
        self.events: List[tuple] = []     # (mclk, team, kind, value) of the last tick
        self._reset_teams()

    def _reset_teams(self):
        """Start-of-match values for both teams."""
        for t in self.teams:
            t.road = [gen.EMPTY] * ROWS
            t.lane, t.speed, t.lives = START_LANE, 0, START_LIVES
            t.score = t.rows_survived = t.coins = t.hits = 0
            t.charges, t.next_charge_at = 0, self.rules.charge_every
            t.attack_cd = t.steer_cd = t.pending_attacks = 0
            t.road_steps = t.hit_flash = t.attacks_fired = 0
            t.last_step_mclk = 0
        self.timer = 0
        self.result = None

    def idle(self, ticks: int):
        """LFSRs keep running while players wait: this is what randomises each game."""
        for t in self.teams:
            t.lfsr.step(ticks)

    def new_match(self, wait_ticks: Optional[int] = None):
        """IDLE -> RACE as if START were pressed after a random wait."""
        self.idle(wait_ticks if wait_ticks is not None else self.rng.randrange(1, 6000))
        self._reset_teams()
        self.mclk = 0
        self.fsm = FSM_RACE

    def press_start(self):
        """Hardware FSM: IDLE -START-> RACE; OVER -START-> IDLE."""
        if self.fsm == FSM_IDLE:
            self._reset_teams()
            self.mclk = 0
            self.fsm = FSM_RACE
        elif self.fsm == FSM_OVER:
            self._reset_teams()
            self.fsm = FSM_IDLE

    def tick(self, actions: Tuple[Action, Action] = (NOOP, NOOP)):
        """Advance one master tick (1/15 s)."""
        self.events = []
        if self.fsm != FSM_RACE:
            self.idle(1)
            return
        for i, (t, a) in enumerate(zip(self.teams, actions)):
            self._apply(i, t, a)

        self.mclk += 1
        for t in self.teams:
            t.lfsr.step()

        for i, t in enumerate(self.teams):
            if self.mclk % SPEED_DIVS[t.speed] == 0:
                self._road_step(i, t)
            if t.steer_cd:
                t.steer_cd -= 1
            if t.hit_flash:
                t.hit_flash -= 1

        if self.mclk % TIMER_DIV == 0:
            self.timer += 1
            for t in self.teams:
                if t.attack_cd:
                    t.attack_cd -= 1
        time_up = self.timer >= TIMER_TICKS
        a, b = self.teams
        if a.dead or b.dead or time_up:
            self.result = decide(a.dead, b.dead, time_up, a.score, b.score)
            self.fsm = FSM_OVER
            self.events.append((self.mclk, -1, "game_over", self.result))

    def _apply(self, i: int, t: Team, a: Action):
        """Apply one team's key presses."""
        r = self.rules
        if a.steer and t.steer_cd == 0:
            nl = t.lane + (1 if a.steer > 0 else -1)
            if 0 <= nl < LANES:
                t.lane = nl
                t.steer_cd = r.steer_cooldown
                self.events.append((self.mclk, i, "steer", a.steer))
        if a.speed:
            ns = min(3, max(0, t.speed + (1 if a.speed > 0 else -1)))
            if ns != t.speed:
                t.speed = ns
                self.events.append((self.mclk, i, "speed", ns))
        if a.fire and r.attacks and t.charges > 0 and t.attack_cd == 0:
            t.charges -= 1
            t.attack_cd = r.attack_cooldown
            t.attacks_fired += 1
            self.teams[1 - i].pending_attacks += 1
            self.events.append((self.mclk, i, "fire", 1))

    def _road_step(self, i: int, t: Team):
        """Judge row 6, then scroll the road and generate a new top row."""
        r = self.rules
        mask6, coin6, _ = t.road[JUDGE_ROW]
        hit = (mask6 >> t.lane) & 1
        got_coin = r.coins and coin6 == t.lane and not hit

        # generate the row even if an attack replaces it, so the noise RNG stays in sync
        s = t.lfsr.state
        if r.arena_gen:
            new = gen.arena_row(s, gen.phase_of(self.timer))
        else:
            new = gen.classic_row(s, t.road[0][0] == 0)
        new = gen.apply_noise(new, self.noise_rng[i], r.noise_p)
        if t.pending_attacks:
            t.pending_attacks -= 1
            new = gen.attack_row(t.lane)
        t.road = [new] + t.road[:-1]
        t.road_steps += 1
        t.last_step_mclk = self.mclk

        if hit:
            t.lives -= 1
            t.hits += 1
            t.hit_flash = 8
            self.events.append((self.mclk, i, "hit", t.lives))
        else:
            t.score += 1
            t.rows_survived += 1
            if got_coin:
                t.score += r.coin_value
                t.coins += 1
                self.events.append((self.mclk, i, "coin", r.coin_value))
            if r.attacks:
                while t.score >= t.next_charge_at:
                    t.next_charge_at += r.charge_every
                    if t.charges < r.max_charges:
                        t.charges += 1
                        self.events.append((self.mclk, i, "charge", t.charges))
        self.events.append((self.mclk, i, "road_step", t.road_steps))

    @property
    def over(self) -> bool:
        return self.fsm == FSM_OVER

    def time_left(self) -> int:
        return TIMER_TICKS - self.timer
