"""Engine tests: the DLD rules must hold exactly."""
import numpy as np
import pytest

from twintrack.engine import ARENA, CLASSIC, Action, Game, observe
from twintrack.engine import generator as gen
from twintrack.engine.constants import FSM_IDLE, FSM_OVER, FSM_RACE, MCLK_PER_MATCH
from twintrack.engine.lfsr import ARENA_TAPS, CLASSIC_TAPS, all_states, shift, shift_vec
from twintrack.train.bots import FixedSpeedReflex


@pytest.mark.parametrize("taps,bits,period", [(CLASSIC_TAPS[0], 8, 255), (CLASSIC_TAPS[1], 8, 255),
                                              (ARENA_TAPS[0], 16, 65535), (ARENA_TAPS[1], 16, 65535)])
def test_lfsr_maximal_period(taps, bits, period):
    s, n = 0, 0
    while True:
        s = shift(s, taps, bits)
        n += 1
        if s == 0:
            break
    assert n == period


def test_lfsr_vector_matches_scalar():
    states = all_states(8)[:50]
    v = shift_vec(states, CLASSIC_TAPS[0], 8, 7)
    for s, out in zip(states, v):
        x = int(s)
        for _ in range(7):
            x = shift(x, CLASSIC_TAPS[0], 8)
        assert x == out


def test_generators_vector_match_scalar():
    rng = np.random.default_rng(0)
    s16 = rng.integers(0, 65535, 300)
    for phase in range(3):
        m, c = gen.arena_row_vec(s16, phase)
        for i, s in enumerate(s16):
            row = gen.arena_row(int(s), phase)
            assert row[0] == m[i] and row[1] == c[i]
    s8 = rng.integers(0, 255, 200)
    for prev in (True, False):
        m, _ = gen.classic_row_vec(s8, np.full(len(s8), prev))
        for i, s in enumerate(s8):
            assert gen.classic_row(int(s), prev)[0] == m[i]


def test_classic_gap_after_obstacle_and_density():
    g = Game(CLASSIC, 1)
    g.new_match(10)
    rows = []
    while not g.over:
        g.tick((Action(speed=1), Action(speed=1)))
        for e in g.events:
            if e[2] == "road_step" and e[1] == 0:
                rows.append(g.teams[0].road[0][0])
    for a, b in zip(rows, rows[1:]):
        assert not (a and b), "two obstacle rows in a row"


def test_reflex_never_crashes_in_classic():
    for seed in range(5):
        g = Game(CLASSIC, seed)
        p = FixedSpeedReflex(3, "r")
        g.new_match()
        while not g.over:
            g.tick((p.act(observe(g, 0)), p.act(observe(g, 1))))
        assert g.teams[0].lives == 3 and g.teams[1].lives == 3
        assert 890 <= g.teams[0].score <= 896          # cap 112 x 8; the speed ramp from 0 costs a row
        assert g.mclk == MCLK_PER_MATCH


def test_collision_costs_a_life_and_no_score():
    g = Game(CLASSIC, 3)
    g.new_match(5)
    t = g.teams[0]
    t.road[6] = (1 << t.lane, -1, 1)
    g.mclk = 15                                          # next tick is a road step at every speed
    g.tick()
    assert t.lives == 2 and t.score == 0 and t.hits == 1


def test_steering_limits_and_cooldown():
    g = Game(ARENA, 0)
    g.new_match(5)
    t = g.teams[0]
    t.lane = 7
    g.tick((Action(steer=1), Action()))
    assert t.lane == 7
    g.tick((Action(steer=-1), Action()))
    assert t.lane == 6
    g.tick((Action(steer=-1), Action()))               # cooldown of 2 ticks in Arena
    assert t.lane == 6


@pytest.mark.parametrize("da,db,tu,sa,sb,res", [
    (False, True, False, 0, 99, "WIN_A"), (True, False, False, 99, 0, "WIN_B"), (True, True, False, 5, 5, "DRAW"),
    (False, False, True, 10, 5, "WIN_A"), (False, False, True, 5, 10, "WIN_B"), (False, False, True, 7, 7, "DRAW")])
def test_winner_table(da, db, tu, sa, sb, res):
    from twintrack.logic.referee import decide
    assert decide(da, db, tu, sa, sb) == res


def test_fsm_two_presses_after_game_over():
    g = Game(CLASSIC, 0)
    assert g.fsm == FSM_IDLE
    g.press_start()
    assert g.fsm == FSM_RACE
    g.teams[1].lives = 0
    g.tick()
    assert g.fsm == FSM_OVER and g.result == "WIN_A"
    g.press_start()
    assert g.fsm == FSM_IDLE
    g.press_start()
    assert g.fsm == FSM_RACE


def test_attack_arrives_on_opponent_road():
    g = Game(ARENA, 0)
    g.new_match(5)
    g.teams[0].charges = 1
    g.tick((Action(fire=True), Action()))
    assert g.teams[1].pending_attacks == 1
    for _ in range(40):
        g.tick()
    assert any(r[2] == 2 for r in g.teams[1].road)


def test_dark_rows_hidden_in_observation():
    g = Game(ARENA, 0)
    g.new_match(5)
    o = observe(g, 0)
    assert o.me.rows[0] is None and o.me.rows[2] is None and o.me.rows[3] is not None
