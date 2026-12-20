"""Tunable weights (the GA chromosome) and the module switches used in the ablation."""
import json
from dataclasses import asdict, dataclass, fields, replace

# name: (low, high, is_int) -- the search space of the GA and local search
PARAM_SPACE = {
    "horizon":       (6, 14, True),     # rows planned ahead
    "tau":           (0.10, 0.60, False),  # risk at which a lane counts as blocked for the CSP
    "w_risk":        (1.0, 30.0, False),
    "w_move":        (0.0, 2.0, False),
    "w_coin":        (0.0, 4.0, False),
    "w_edge":        (0.0, 1.0, False),
    "risk_scale":    (0.3, 3.0, False),  # how dangerous the co-driver believes speed is
    "aggression":    (-2.0, 2.0, False), # bias added to the win-probability logit for score lead
    "attack_effect": (0.0, 0.3, False),  # believed P(opponent crash) added by an attack
}


@dataclass(frozen=True)
class AgentConfig:
    # tunable
    """All tunable weights and module switches of the agent."""
    horizon: int = 10
    tau: float = 0.35
    w_risk: float = 10.0
    w_move: float = 0.3
    w_coin: float = 1.0
    w_edge: float = 0.1
    risk_scale: float = 1.0
    aggression: float = 0.0
    attack_effect: float = 0.12
    # structure / ablation switches
    use_belief: bool = True        # Bayes filter over the hidden LFSR (else dark rows = empty)
    use_csp: bool = True           # CSP trap detection + domain pruning
    planner: str = "astar"         # astar | ucs | bfs | dfs | ids | greedy
    use_shield: bool = True        # reflex safety layer
    codriver: str = "expectimax"   # expectimax | minimax | qlearn | fixed
    fixed_speed: int = 2
    search_depth: int = 1
    use_opp_model: bool = True     # learned human model (else uniform opponent)
    use_styles: bool = True        # k-means style detection swaps the opponent model
    use_kb: bool = True            # propositional attack/safety rules
    use_win_model: bool = True     # learned logistic evaluation (else hand-written)
    name: str = "hybrid"

    def with_(self, **kw):
        return replace(self, **kw)

    def params(self):
        return {k: getattr(self, k) for k in PARAM_SPACE}

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path):
        """Load a config, ignoring unknown keys."""
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_params(cls, base: "AgentConfig", params: dict):
        """Copy of base with params clipped into PARAM_SPACE."""
        clean = {}
        for k, v in params.items():
            lo, hi, is_int = PARAM_SPACE[k]
            v = min(hi, max(lo, v))
            clean[k] = int(round(v)) if is_int else float(v)
        return replace(base, **clean)


# Ablations used in experiment 7: each switches off exactly one module.
ABLATIONS = {
    "full":            {},
    "no_belief":       {"use_belief": False},
    "no_csp":          {"use_csp": False},
    "bfs_not_astar":   {"planner": "bfs"},
    "no_shield":       {"use_shield": False},
    "fixed_speed":     {"codriver": "fixed"},
    "no_opp_model":    {"use_opp_model": False, "use_styles": False},
    "no_styles":       {"use_styles": False},
    "no_kb":           {"use_kb": False},
    "no_win_model":    {"use_win_model": False},
    "qlearn_codriver": {"codriver": "qlearn"},
    "minimax_codriver": {"codriver": "minimax"},
}
