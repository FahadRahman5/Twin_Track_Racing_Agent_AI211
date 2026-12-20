"""XNOR linear feedback shift registers as on the board (8-bit Classic, 16-bit Arena)."""
import numpy as np

CLASSIC_TAPS = ((7, 5, 4, 3), (7, 6, 5, 0))           # team A, team B
ARENA_TAPS = ((15, 13, 12, 10), (15, 14, 12, 3))


def shift(state: int, taps, bits: int) -> int:
    # XNOR of the tap bits is "XOR them, then invert". Starting the XOR chain at 1 does the invert.
    """One XNOR LFSR step."""
    fb = 1
    for t in taps:
        fb ^= (state >> t) & 1
    return ((state << 1) | fb) & ((1 << bits) - 1)


def shift_n(state: int, taps, bits: int, n: int) -> int:
    for _ in range(n):
        state = shift(state, taps, bits)
    return state


def shift_vec(states: np.ndarray, taps, bits: int, n: int = 1) -> np.ndarray:
    """n LFSR steps for an array of states."""
    mask = (1 << bits) - 1
    s: np.ndarray = states
    for _ in range(n):
        fb = np.ones_like(s)
        for t in taps:
            fb ^= (s >> t) & 1
        s = ((s << 1) | fb) & mask
    return s


def lockup(bits: int) -> int:
    return (1 << bits) - 1


def all_states(bits: int) -> np.ndarray:
    s = np.arange(1 << bits, dtype=np.int64)
    return s[s != lockup(bits)]


class LFSR:
    """A single shift register."""
    def __init__(self, taps, bits: int, state: int = 0):
        self.taps, self.bits, self.state = taps, bits, state

    def step(self, n: int = 1) -> int:
        self.state = shift_n(self.state, self.taps, self.bits, n)
        return self.state

    def bit(self, k: int) -> int:
        return (self.state >> k) & 1
