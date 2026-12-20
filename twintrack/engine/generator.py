"""Turns an LFSR state into the next road row (Classic and Arena), with vectorised versions."""
import numpy as np

EMPTY = (0, -1, 0)


def phase_of(timer: int) -> int:
    """Arena density phase: 0 for ticks 0-39, 1 for 40-79, 2 for 80+."""
    return 0 if timer < 40 else (1 if timer < 80 else 2)


def classic_lane(s: int) -> int:
    # The board wires R0, R6, R7 to the lane decoder inputs P2, P1, P0.
    return ((s & 1) << 2) | (((s >> 6) & 1) << 1) | ((s >> 7) & 1)


def classic_row(s: int, prev_empty: bool):
    """DLD row: one barrier lane, only after an empty row."""
    vin = ((s >> 1) & 1) and prev_empty          # VIN = R1 . V0'
    if vin:
        return (1 << classic_lane(s), -1, 1)
    return EMPTY


def classic_row_vec(states: np.ndarray, prev_empty: np.ndarray):
    """classic_row for an array of states."""
    lane = ((states & 1) << 2) | (((states >> 6) & 1) << 1) | ((states >> 7) & 1)
    vin = (((states >> 1) & 1) == 1) & prev_empty
    mask = np.where(vin, 1 << lane, 0)
    coin = np.full(states.shape, -1)
    return mask, coin


MAXN = (1, 2, 3)


def arena_row(s: int, phase: int):
    # bits 0-2: barrier? (3 of 8), 6-7: width, 3-5 / 8-10 / 11-13: lanes,
    # 12-15: coin? (coin lane = bits 3-5)
    """Arena row: wider barriers as the match goes on, or a coin."""
    if (s & 7) < 3:                               # 3 rows in 8 hold a barrier
        n = 1 + ((s >> 6) & 3) % MAXN[phase]      # width 1 in phase 0, up to 2 in phase 1, up to 3 in phase 2
        lanes = ((s >> 3) & 7, (s >> 8) & 7, (s >> 11) & 7)[:n]
        mask = 0
        for ln in lanes:
            mask |= 1 << ln
        return (mask, -1, 1)
    if ((s >> 12) & 15) < 3:                      # about 1 empty row in 5-6 has a coin
        return (0, (s >> 3) & 7, 0)
    return EMPTY


def arena_row_vec(states: np.ndarray, phase: int):
    # vectorised arena_row(): np.where replaces the if statements
    """arena_row for an array of states."""
    valid = (states & 7) < 3
    n = 1 + ((states >> 6) & 3) % MAXN[phase]
    m = (1 << ((states >> 3) & 7))
    m = m | np.where(n >= 2, 1 << ((states >> 8) & 7), 0)
    m = m | np.where(n >= 3, 1 << ((states >> 11) & 7), 0)
    mask = np.where(valid, m, 0)
    coin = np.where(~valid & (((states >> 12) & 15) < 3), (states >> 3) & 7, -1)
    return mask, coin


def apply_noise(row, rng, p: float):
    """Hidden noise: with probability p an empty coin-less row gains one obstacle,
    or a barrier with fewer than 3 lanes gains one more lane."""
    mask, coin, kind = row
    if p <= 0 or rng.random() >= p:
        return row
    if mask == 0 and coin == -1:
        return (1 << rng.randrange(8), -1, 1)
    if mask and bin(mask).count("1") < 3:
        return (mask | (1 << rng.randrange(8)), coin, kind)
    return row


def attack_row(target_lane: int):
    """Two-lane barrier centred on the target's lane at the moment it is dropped."""
    other = target_lane + 1 if target_lane < 7 else target_lane - 1
    return ((1 << target_lane) | (1 << other), -1, 2)
