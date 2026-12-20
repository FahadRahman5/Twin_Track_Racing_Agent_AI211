"""Tabular Q-learning (AIMA ch. 22)."""
import json
import random
from collections import defaultdict


class QTable:
    """A dictionary from state to a list of Q-values, one per action."""

    def __init__(self, n_actions, alpha=0.1, gamma=0.98, epsilon=0.2, seed=0):
        self.n = n_actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon    # learning rate, discount, exploration
        self.q = defaultdict(lambda: [0.0] * n_actions)                 # unseen states start at 0
        self.visits = defaultdict(int)
        self.rng = random.Random(seed)

    def act(self, s, explore=True):
        """Epsilon-greedy: a random action with probability epsilon, else the best one."""
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n)
        row = self.q[s]
        best_value = max(row)
        # break ties between equally good actions at random
        best_actions = [a for a, v in enumerate(row) if v == best_value]
        return self.rng.choice(best_actions)

    def update(self, s, a, r, s2, done):
        """One Q-learning step towards the target r + gamma * max_a' Q(s', a')."""
        target = r if done else r + self.gamma * max(self.q[s2])
        self.q[s][a] += self.alpha * (target - self.q[s][a])
        self.visits[s] += 1

    def save(self, path):
        """Write the table as JSON (state tuples are stored as JSON strings)."""
        with open(path, "w") as f:
            json.dump({"n": self.n, "q": {json.dumps(k): v for k, v in self.q.items()}}, f)

    @classmethod
    def load(cls, path):
        """Load a saved table with epsilon = 0."""
        with open(path) as f:
            d = json.load(f)
        t = cls(d["n"], epsilon=0.0)
        for k, v in d["q"].items():
            t.q[tuple(json.loads(k))] = v
        return t
