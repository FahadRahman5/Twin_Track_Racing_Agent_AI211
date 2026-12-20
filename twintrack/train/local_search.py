"""Hill climbing and simulated annealing to refine the GA result (AIMA ch. 4)."""
import math
import random
from typing import Callable, Dict, List

from ..agent.config import PARAM_SPACE

DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
MAIN = ("w_risk", "risk_scale")


def _clip(name, v):
    lo, hi, is_int = PARAM_SPACE[name]
    v = min(hi, max(lo, v))
    return int(round(v)) if is_int else round(v, 4)


def _step(name, frac=0.08):
    lo, hi, is_int = PARAM_SPACE[name]
    return max(1, round((hi - lo) * frac)) if is_int else (hi - lo) * frac


def find_neighbors(current: Dict, rng) -> List[Dict]:
    """8 grid moves on the two main parameters, plus +/- one step on one other parameter."""
    neighbors = []
    for dx, dy in DIRS8:
        n = dict(current)
        n[MAIN[0]] = _clip(MAIN[0], current[MAIN[0]] + dx * _step(MAIN[0]))
        n[MAIN[1]] = _clip(MAIN[1], current[MAIN[1]] + dy * _step(MAIN[1]))
        neighbors.append(n)
    other = rng.choice([k for k in PARAM_SPACE if k not in MAIN])
    for sign in (-1, 1):
        n = dict(current)
        n[other] = _clip(other, current[other] + sign * _step(other))
        neighbors.append(n)
    return neighbors


def hill_climb(f: Callable[[Dict], float], start: Dict, max_iters=12, max_sideways=3, restarts=1, seed=0,
               log=print):
    """Hill climbing with sideways moves and random restarts.

    Returns (best_params, best_fitness, trace).
    """
    rng = random.Random(seed)
    trace: List[Dict] = []
    best_fitness, best_params = f(start), dict(start)
    trace.append(dict(phase="start", restart=0, it=0, fitness=best_fitness, **best_params))

    for restart in range(restarts + 1):
        if restart == 0:
            current = dict(start)
        else:                                       # restart: keep the other weights, jump on the main grid
            current = dict(best_params)
            for k in MAIN:
                lo, hi, _ = PARAM_SPACE[k]
                current[k] = _clip(k, rng.uniform(lo, hi))
        current_fitness = f(current)
        sideways = 0

        for it in range(max_iters):
            neighbors = find_neighbors(current, rng)
            neighbor_fitness = [f(n) for n in neighbors]

            # Find the best neighbor (the first one if several tie)
            best_index = 0
            for i in range(1, len(neighbors)):
                if neighbor_fitness[i] > neighbor_fitness[best_index]:
                    best_index = i
            best_neighbor, best_neighbor_fitness = neighbors[best_index], neighbor_fitness[best_index]

            if best_neighbor_fitness > current_fitness:
                current, current_fitness, sideways = best_neighbor, best_neighbor_fitness, 0
            elif best_neighbor_fitness == current_fitness and sideways < max_sideways:
                # Plateau: allow a limited number of sideways moves
                current, current_fitness = best_neighbor, best_neighbor_fitness
                sideways += 1
            else:
                trace.append(dict(phase="hill", restart=restart, it=it, fitness=current_fitness, **current))
                break
            trace.append(dict(phase="hill", restart=restart, it=it, fitness=current_fitness, **current))
            log(f"  hill r{restart} it{it}: {current_fitness:.3f}")

        if current_fitness > best_fitness:
            best_fitness, best_params = current_fitness, dict(current)
    return best_params, best_fitness, trace


def simulated_annealing(f, start: Dict, iters=30, t0=0.05, cooling=0.9, seed=0, log=print):
    """Simulated annealing: accept a worse move with probability exp(delta / T)."""
    rng = random.Random(seed)
    current, current_fitness = dict(start), f(start)
    best_fitness, best_params = current_fitness, dict(current)
    temperature = t0
    trace = [dict(phase="sa", it=0, fitness=current_fitness, temperature=temperature, **current)]

    for it in range(1, iters + 1):
        # Random neighbour: one parameter moves one step up or down
        neighbor = dict(current)
        k = rng.choice(list(PARAM_SPACE))
        neighbor[k] = _clip(k, current[k] + rng.choice((-1, 1)) * _step(k))
        neighbor_fitness = f(neighbor)

        # Always accept a better move; accept a worse one with probability exp(delta / T)
        delta = neighbor_fitness - current_fitness
        if neighbor_fitness > current_fitness or rng.random() < math.exp(delta / max(temperature, 1e-9)):
            current, current_fitness = neighbor, neighbor_fitness
        if current_fitness > best_fitness:
            best_fitness, best_params = current_fitness, dict(current)

        temperature *= cooling
        trace.append(dict(phase="sa", it=it, fitness=current_fitness, temperature=temperature, **current))
    log(f"  SA best {best_fitness:.3f}")
    return best_params, best_fitness, trace
