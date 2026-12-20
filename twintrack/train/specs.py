"""Picklable player specs, so matches can run in worker processes."""
import multiprocessing as mp
import os
from dataclasses import asdict

from ..agent.config import AgentConfig
from ..agent.governor import Governor
from ..agent.hybrid import HybridAgent
from ..agent.models import ModelBundle
from ..engine.rules import RULESETS
from .bots import make_bot
from .humansim import HumanSim
from .runner import run_match

_MODELS = None


def models():
    """Shared ModelBundle (loaded once per process)."""
    global _MODELS
    if _MODELS is None:
        _MODELS = ModelBundle()
    return _MODELS


def reload_models():
    global _MODELS
    _MODELS = None


def build(spec, seed=0, governor="fair"):
    """Turn a spec into a player."""
    kind, arg = spec
    if kind == "agent":
        cfg = AgentConfig(**arg) if isinstance(arg, dict) else arg
        ag = HybridAgent(cfg, models())
        return Governor(ag, governor, seed=seed) if governor else ag
    if kind == "bot":
        return make_bot(arg)
    if kind == "humansim":
        return HumanSim(arg, models().human, seed)
    raise ValueError(spec)


def label(spec):
    """Readable name of a spec."""
    kind, arg = spec
    if kind == "agent":
        return (arg.get("name") if isinstance(arg, dict) else arg.name) or "agent"
    return f"{kind}:{arg}"


def play(task):
    """task = (ai_spec, opp_spec, rules_name, seed, governor). Returns a dict from the AI's view."""
    ai_spec, opp_spec, rules_name, seed, gov = task
    rules = RULESETS[rules_name]
    ai = build(ai_spec, seed, gov)
    opp = build(opp_spec, seed + 1000, gov if opp_spec[0] == "agent" else None)
    side = seed % 2
    if side == 0:
        r = run_match(ai, opp, rules, seed)
    else:
        r = run_match(opp, ai, rules, seed)
    inner = getattr(ai, "inner", ai)
    bb = getattr(inner, "bb", None)
    return dict(seed=seed, side=side, opponent=label(opp_spec), outcome=r.outcome_for(side),
                margin=r.margin_for(side), score=r.score[side], opp_score=r.score[1 - side],
                hits=r.hits[side], opp_hits=r.hits[1 - side], coins=r.coins[side], attacks=r.attacks[side],
                lives=r.lives[side], ms=r.ms, shield=bb.shield_overrides if bb else 0,
                plans=bb.plans_made if bb else 0, expanded=bb.nodes_expanded if bb else 0)


def cfg_spec(cfg: AgentConfig):
    return ("agent", asdict(cfg))


def workers():
    return max(1, int(os.environ.get("TT_WORKERS", os.cpu_count() or 1)))


def evaluate(tasks, parallel=True):
    """Play a list of tasks, in parallel if TT_WORKERS > 1."""
    if not parallel or workers() == 1 or len(tasks) < 4:
        return [play(t) for t in tasks]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers()) as pool:
        return pool.map(play, tasks, chunksize=max(1, len(tasks) // (workers() * 4)))


def fitness(results):
    """Win rate first (draw = half), mean margin as a small tiebreaker."""
    n = max(1, len(results))
    wr = sum(r["outcome"] for r in results) / n
    margin = sum(r["margin"] for r in results) / n
    # 896 = the largest possible score margin (112 timer ticks x 8 rows per tick at top speed)
    return wr + 0.01 * margin / 896, wr, margin
