"""Discrete Bayesian network with exact inference by enumeration (AIMA ch. 13)."""
from itertools import product
from typing import Dict, List

import numpy as np


class BayesNet:
    """Discrete Bayes net with CPTs learned by counting."""
    def __init__(self, nodes: Dict[str, int], parents: Dict[str, List[str]]):
        self.card = nodes                    # node -> number of values
        self.parents = parents               # node -> parent list
        self.order = self._topo()
        self.cpt = {}                        # node -> array [parent values..., value]

    def _topo(self):
        """Nodes in topological order (parents first)."""
        out, seen = [], set()

        def visit(n):
            if n in seen:
                return
            for p in self.parents.get(n, []):
                visit(p)
            seen.add(n)
            out.append(n)
        for n in self.card:
            visit(n)
        return out

    def fit(self, rows: List[Dict[str, int]], alpha: float = 1.0):
        """Fill every CPT from data with Laplace smoothing."""
        for n in self.order:
            ps = self.parents.get(n, [])
            shape = [self.card[p] for p in ps] + [self.card[n]]
            counts = np.full(shape, alpha)
            for r in rows:
                counts[tuple(r[p] for p in ps) + (r[n],)] += 1
            self.cpt[n] = counts / counts.sum(-1, keepdims=True)
        return self

    def prob(self, node, value, assignment):
        ps = self.parents.get(node, [])
        return self.cpt[node][tuple(assignment[p] for p in ps) + (value,)]

    def joint(self, assignment):
        """Full joint probability of a complete assignment."""
        p = 1.0
        for n in self.order:
            p *= self.prob(n, assignment[n], assignment)
        return p

    def query(self, X: str, evidence: Dict[str, int]):
        """P(X | evidence) by enumeration over hidden variables."""
        hidden = [n for n in self.order if n != X and n not in evidence]
        dist = np.zeros(self.card[X])
        for x in range(self.card[X]):
            for vals in product(*[range(self.card[h]) for h in hidden]):
                a = dict(evidence)
                a[X] = x
                a.update(zip(hidden, vals))
                dist[x] += self.joint(a)
        return dist / dist.sum()

    def to_dict(self):
        return {"card": self.card, "parents": self.parents,
                "cpt": {k: v.tolist() for k, v in self.cpt.items()}}

    @classmethod
    def from_dict(cls, d):
        bn = cls(d["card"], d["parents"])
        bn.cpt = {k: np.array(v) for k, v in d["cpt"].items()}
        return bn


def human_risk_net() -> BayesNet:
    return BayesNet({"Gap": 3, "Lives": 3, "Phase": 3, "Speed": 4, "Crash": 2},
                    {"Speed": ["Gap", "Lives"], "Crash": ["Speed", "Phase"]})


def gap_bucket(diff: int) -> int:
    return 0 if diff < -15 else (2 if diff > 15 else 1)
