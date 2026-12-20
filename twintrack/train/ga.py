"""Genetic algorithm over the nine agent weights (AIMA 4.1.4), split into the lab's functions."""
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np

from ..agent.config import PARAM_SPACE

BITS = 6


def gray_to_int(bits):
    # Gray code to a plain number: each plain bit is the XOR of the Gray bits up to that point.
    """Decode a Gray-coded bit list."""
    b = bits[0]
    out = b
    for g in bits[1:]:
        b ^= g
        out = (out << 1) | b
    return out


def int_to_gray(n, width):
    g = n ^ (n >> 1)          # the standard trick: a number XOR itself shifted right one place
    return [(g >> (width - 1 - i)) & 1 for i in range(width)]


def decode(chrom, space=PARAM_SPACE, bits=BITS):
    """Chromosome -> parameter dict."""
    out = {}
    for i, (name, (lo, hi, is_int)) in enumerate(space.items()):
        v = gray_to_int(chrom[i * bits:(i + 1) * bits]) / (2 ** bits - 1)
        val = lo + v * (hi - lo)
        out[name] = int(round(val)) if is_int else round(val, 4)
    return out


def encode(params, space=PARAM_SPACE, bits=BITS):
    """Parameter dict -> chromosome."""
    chrom = []
    for name, (lo, hi, _) in space.items():
        v = (params[name] - lo) / (hi - lo)
        chrom += int_to_gray(int(round(min(1, max(0, v)) * (2 ** bits - 1))), bits)
    return chrom


@dataclass
class GAResult:
    best_params: Dict
    best_fitness: float
    history: List[Dict] = field(default_factory=list)


def hamming_diversity(pop):
    """Mean pairwise Hamming distance of the population."""
    a = np.array(pop)
    n = len(a)
    if n < 2:
        return 0.0
    d = sum(np.mean(a[i] != a[j]) for i in range(n) for j in range(i + 1, n))
    return float(d / (n * (n - 1) / 2))


def initialize_population(size, length, rng):
    """Create `size` random chromosomes of `length` bits."""
    return [[rng.randint(0, 1) for _ in range(length)] for _ in range(size)]


def tournament_selection(population, fitness_values, tournament_size, rng):
    """Pick `tournament_size` random individuals and return the fittest one."""
    contestants = rng.sample(range(len(population)), tournament_size)
    winner = max(contestants, key=lambda i: fitness_values[i])
    return population[winner]


def single_point_crossover(parent_1, parent_2, rng):
    """Cut both parents at the same random point and swap the tails."""
    # A valid point must leave at least one bit on each side.
    point = rng.randrange(1, len(parent_1))
    child_1 = parent_1[:point] + parent_2[point:]
    child_2 = parent_2[:point] + parent_1[point:]
    return child_1, child_2


def mutate(chromosome, mutation_rate, rng):
    """Flip each bit independently with the given mutation probability."""
    mutated_bits = []
    for bit in chromosome:
        if rng.random() < mutation_rate:
            mutated_bits.append(bit ^ 1)
        else:
            mutated_bits.append(bit)
    return mutated_bits


def create_next_generation(population, fitness_values, order, p_cross, p_mut, tournament_size, elite, rng):
    """Create a new population using elitism, selection, crossover and mutation.

    `order` lists the indices of `population` from best to worst.
    """
    next_population = [list(population[i]) for i in order[:elite]]

    while len(next_population) < len(population):
        parent_1 = tournament_selection(population, fitness_values, tournament_size, rng)
        parent_2 = tournament_selection(population, fitness_values, tournament_size, rng)

        if rng.random() < p_cross:
            offspring_1, offspring_2 = single_point_crossover(parent_1, parent_2, rng)
        else:
            offspring_1, offspring_2 = list(parent_1), list(parent_2)

        # always mutate both children so the RNG sequence doesn't depend on population size
        next_population.append(mutate(offspring_1, p_mut, rng))
        next_population.append(mutate(offspring_2, p_mut, rng))

    return next_population[:len(population)]


def run_ga(evaluate_population: Callable[[List[Dict], int], List[float]], pop_size=24, generations=20,
           p_cross=0.9, p_mut=None, tournament=3, elite=2, seed=0, init_params=None, log=print):
    """Run the GA and return the best parameters seen and the per-generation history."""
    rng = random.Random(seed)
    length = len(PARAM_SPACE) * BITS
    p_mut = p_mut or 1.0 / length
    population = initialize_population(pop_size, length, rng)
    if init_params:
        population[0] = encode(init_params)          # seed with the hand-set defaults
    history = []
    best_fitness = -1e9
    best_params: Any = None

    for generation in range(generations):
        # Every chromosome in a generation plays the same seeds, so luck cannot pick the winner.
        params = list(map(decode, population))
        fitness_values = evaluate_population(params, generation)
        order = sorted(range(pop_size), key=lambda i: fitness_values[i], reverse=True)

        if fitness_values[order[0]] > best_fitness:
            best_fitness, best_params = fitness_values[order[0]], params[order[0]]

        scores = np.array(fitness_values)
        history.append(dict(generation=generation, best=float(scores.max()), mean=float(scores.mean()),
                            std=float(scores.std()), diversity=hamming_diversity(population),
                            best_so_far=float(best_fitness),
                            **{f"best_{k}": v for k, v in params[order[0]].items()}))
        log(f"gen {generation:2d}  best {scores.max():.3f}  mean {scores.mean():.3f}  "
            f"div {history[-1]['diversity']:.3f}")

        population = create_next_generation(population, fitness_values, order, p_cross, p_mut, tournament,
                                            elite, rng)
    return GAResult(best_params, best_fitness, history)
