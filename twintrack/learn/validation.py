"""Wilson score interval for a win rate (every reported win rate uses it)."""
import numpy as np


def wilson(wins: float, n: int, z: float = 1.96):
    """95% Wilson score interval: returns (rate, low, high)."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    # Better than "p plus or minus a margin" for small n or p near 0 or 1: it centres on a value
    # pulled slightly towards 0.5 and never leaves [0, 1].
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))
