"""Report experiments 0-7. Results are written to data/processed/."""
import os
import random

import numpy as np

from ..agent.adversarial import SState, StrategicSearch, WinModel
from ..agent.belief import LFSRBelief
from ..agent.config import ABLATIONS, AgentConfig
from ..agent.models import PROCESSED, RAW, ModelBundle, current_config_path
from ..agent.opponent_model import OpponentModel
from ..agent.search import ALGORITHMS, LaneProblem, Weights
from ..agent.driver import moves_available
from ..data import dataset as ds
from ..data.table import calibration_table, mean, write_csv
from ..engine import ARENA, CLASSIC, Action, Game, observe
from ..learn.validation import wilson
from . import specs
from .bots import FixedSpeedReflex, make_bot
from .humansim import STYLE_PRESETS
from .runner import run_match
from .seeds import VALIDATION


def _cfg():
    p = current_config_path()
    return AgentConfig.from_json(p) if os.path.exists(p) else AgentConfig()


def _pool(models):
    styles = ((models.human or {}).get("styles") or {}).get("labels") or list(STYLE_PRESETS)
    return [("humansim", s) for s in styles] + [("bot", b) for b in ("greedy", "berserker", "search_only")]


def _save(rows, name):
    write_csv(os.path.join(PROCESSED, name), rows)
    return rows


def _col(rows, key):
    return [r[key] for r in rows]


def _group(rows, keys):
    """Split rows into groups that share the values of `keys`, in sorted key order."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return sorted(groups.items())


def summarise(results, keys):
    """Win rate (with its Wilson interval) and average stats for each combination of `keys`."""
    out = []
    for k, g in _group(results, keys):
        p, lo, hi = wilson(sum(_col(g, "outcome")), len(g))
        out.append(dict(zip(keys, k), n=len(g), win_rate=p, ci_low=lo, ci_high=hi,
                        score=mean(_col(g, "score")), opp_score=mean(_col(g, "opp_score")),
                        hits=mean(_col(g, "hits")), margin=mean(_col(g, "margin")),
                        coins=mean(_col(g, "coins")), ms=mean(_col(g, "ms"))))
    return out


def exp0(n=40, log=print):
    """Experiment 0: reflex agents at every speed in Classic, counting lives lost."""
    rows = []
    for speed in range(4):
        for s in VALIDATION[:n]:
            r = run_match(FixedSpeedReflex(speed, "reflex"), FixedSpeedReflex(speed, "reflex"), CLASSIC, s)
            rows.append(dict(speed=speed, seed=s, score=r.score[0], lives_lost=3 - r.lives[0], cap=112 << speed))
    by_speed = [dict(speed=k[0], mean_score=mean(_col(g, "score")), lives_lost=sum(_col(g, "lives_lost")),
                     cap=g[0]["cap"], matches=len(g)) for k, g in _group(rows, ["speed"])]
    _save(by_speed, "exp0_classic.csv")
    log(f"exp0: lives lost by reflex at each speed = {_col(by_speed, 'lives_lost')}")


def belief_calibration(n=12, log=print):
    """Experiment 1, part 1: check the belief's dark-row predictions against what was really there."""
    rows = []
    for s in VALIDATION[:n]:
        g = Game(ARENA, s)
        g.new_match()
        b = LFSRBelief(ARENA, 0, s)
        pending = {}
        reflex = FixedSpeedReflex(2, "r")
        while not g.over:
            o = observe(g, 0)
            b.update(o)
            if g.mclk % 8 == 0 and g.mclk > 0:
                risk, coin, known = b.predict(o, 7)
                for t in range(1, 8):
                    j = 7 - t
                    if o.me.rows[j] is None:
                        pending[(o.me.road_steps - j)] = (risk[t - 1], b.n_alive)
            # A row that was predicted while dark has just come into the light: score the prediction.
            L = ARENA.lit_from
            k = g.teams[0].road_steps - L
            if k in pending:
                pr, n_alive = pending.pop(k)
                truth = g.teams[0].road[L][0]
                for lane in range(8):
                    rows.append(dict(p=float(pr[lane]), y=(truth >> lane) & 1, candidates=n_alive))
            g.tick((reflex.act(o), Action()))
    p, y = np.array(_col(rows, "p")), np.array(_col(rows, "y"))
    _save(calibration_table(p, y, [-.001, .02, .1, .2, .35, .5, .7, .9, 1.0]), "belief_calibration.csv")
    base = y.mean()
    brier = ((p - y) ** 2).mean()
    brier0 = ((base - y) ** 2).mean()
    _save([dict(brier_belief=brier, brier_base_rate=brier0, skill=1 - brier / brier0, n=len(rows))],
          "belief_skill.csv")
    log(f"exp1: belief Brier {brier:.4f} vs base-rate {brier0:.4f} (skill {1 - brier / brier0:.2f})")


def exp_compare(variants, n_seeds, models, name, log=print, opponents=None):
    """Play every AI variant against the same opponents and seeds, and summarise win rates."""
    base = _cfg()
    opps = opponents or _pool(models)
    tasks, meta = [], []
    for vname, over in variants.items():
        cfg = base.with_(**over, name=vname)
        for o in opps:
            for s in VALIDATION[:n_seeds]:
                tasks.append((specs.cfg_spec(cfg), o, "arena", s, "fair"))
                meta.append(vname)
    res = specs.evaluate(tasks)
    for r, v in zip(res, meta):
        r["variant"] = v
    _save(res, name.replace(".csv", "_raw.csv"))
    summary = _save(summarise(res, ["variant"]), name)
    log(f"{name}:")
    for r in summary:
        log(f"  {r['variant']:18s} win {r['win_rate']:.3f}  hits {r['hits']:.3f}  "
            f"score {r['score']:.1f}  margin {r['margin']:.1f}")
    return summary, res


def exp2(n_states=150, log=print):
    """Experiment 2: run all six search algorithms on the same route problems taken from real matches."""
    from ..agent.hybrid import HybridAgent
    cfg = _cfg()
    rows = []
    rng = random.Random(0)
    taken = 0
    seed_i = 0
    while taken < n_states:
        s = VALIDATION[seed_i % len(VALIDATION)]
        seed_i += 1
        ag = HybridAgent(cfg, ModelBundle())
        g = Game(ARENA, s)
        ag.reset(0, ARENA, s)
        g.new_match()
        opp = make_bot("greedy")
        opp.reset(1, ARENA, s)
        while not g.over and taken < n_states:
            o = observe(g, 0)
            a = ag.act(o)
            if g.mclk > 200 and g.mclk % 37 == 0 and rng.random() < 0.6:
                H = 12
                risk, coin, _ = ag.belief.predict(o, H)
                moves = moves_available(o, ARENA.steer_cooldown, o.me.speed, H)
                prob = LaneProblem(risk, coin, moves, o.me.lane, H,
                                   Weights(cfg.w_risk, cfg.w_move, cfg.w_coin, cfg.w_edge), None, cfg.tau)
                results = {k: f(prob) for k, f in ALGORITHMS.items()}
                best = results["ucs"].cost
                for k, r in results.items():
                    rows.append(dict(state=taken, algorithm=r.algorithm, found=r.found, cost=r.cost,
                                     regret=(r.cost - best) if r.found else np.nan, expanded=r.expanded, ms=r.ms,
                                     optimal=bool(r.found and abs(r.cost - best) < 1e-6)))
                taken += 1
            g.tick((a, opp.act(observe(g, 1))))
    _save(rows, "exp2_search_raw.csv")
    summary = [dict(algorithm=k[0], found=mean(_col(g, "found")), optimal=mean(_col(g, "optimal")),
                    mean_regret=mean(_col(g, "regret")), expanded=mean(_col(g, "expanded")),
                    ms=mean(_col(g, "ms"))) for k, g in _group(rows, ["algorithm"])]
    _save(summary, "exp2_search.csv")
    log("exp2:")
    for r in summary:
        log(f"  {r['algorithm']:8s} found {r['found']:.2f}  optimal {r['optimal']:.2f}  "
            f"regret {r['mean_regret']:.3f}  expanded {r['expanded']:.1f}  {r['ms']:.2f} ms")


def exp6(log=print):
    """Experiment 6: the AI's win rate against real human teams, per released version."""
    matches, _, _ = ds.load(RAW)
    if len(matches) == 0:
        _save([], "exp6_humans.csv")
        return
    rows = []
    for cohort in ("human", "synthetic"):
        m = [r for r in matches if r["cohort"] == cohort and "ai" in (r["kind_a"], r["kind_b"])]
        for (ver, solo), g in _group(m, ["ai_version", "solo"]):
            out = [(1.0 if (r["result"] == "WIN_A") == (r["kind_a"] == "ai") else 0.0) if r["result"] != "DRAW"
                   else 0.5 for r in g]
            p, lo, hi = wilson(sum(out), len(out))
            rows.append(dict(cohort=cohort, ai_version=ver, solo=solo, n=len(out), win_rate=p, ci_low=lo, ci_high=hi))
    _save(rows, "exp6_humans.csv")
    for r in rows:
        log(f"exp6: {r['cohort']:9s} {r['ai_version']:8s} solo={r['solo']}  n={r['n']:3d}  "
            f"win {r['win_rate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")


def alphabeta(n=40, log=print):
    """Experiment 7, extra: minimax node counts with and without alpha-beta on random states."""
    models = ModelBundle()
    opp = OpponentModel(models.human)
    wm = WinModel(models.win_lr)
    rng = random.Random(1)
    rows = []
    for i in range(n):
        s = SState(rng.randint(0, 400), rng.randint(0, 400), rng.randint(1, 3), rng.randint(1, 3),
                   rng.randint(0, 3), rng.randint(0, 3), rng.randint(5, 112), rng.randint(0, 3), rng.random() < .5)
        for depth in (1, 2, 3):
            out = {}
            for prune in (False, True):
                ss = StrategicSearch(wm, opp, models.my_hazard)
                v, a = ss.minimax(s, depth, prune=prune)
                out[prune] = (ss.nodes, v, a)
            ex = StrategicSearch(wm, opp, models.my_hazard)
            ev, ea = ex.expectimax(s, min(depth, 2))
            rows.append(dict(state=i, depth=depth, nodes_minimax=out[False][0], nodes_alphabeta=out[True][0],
                             same_value=abs(out[False][1] - out[True][1]) < 1e-9,
                             same_action_as_expectimax=out[True][2] == ea))
    _save(rows, "alphabeta.csv")
    for k, g in _group(rows, ["depth"]):
        log(f"alpha-beta depth {k[0]}: {mean(_col(g, 'nodes_minimax')):.1f} nodes plain, "
            f"{mean(_col(g, 'nodes_alphabeta')):.1f} with pruning")


def run_all(quick=False, log=print):
    """Run every experiment (--quick uses small budgets)."""
    models = ModelBundle()
    specs.reload_models()
    n = 4 if quick else 20
    exp0(10 if quick else 40, log)
    belief_calibration(4 if quick else 12, log)
    exp_compare({"belief": {}, "no_belief": {"use_belief": False}}, n, models, "exp1_belief.csv", log)
    exp2(40 if quick else 150, log)
    exp_compare({f"speed_{s}": {"codriver": "fixed", "fixed_speed": s} for s in range(4)} | {"adaptive": {}},
                n, models, "exp3_speed.csv", log)
    default = AgentConfig()
    exp_compare({"hand_set": {k: getattr(default, k) for k in default.params()}, "tuned": {}},
                n, models, "exp4_tuning.csv", log)
    styles = ((models.human or {}).get("styles") or {}).get("labels") or list(STYLE_PRESETS)
    _, raw = exp_compare({"opp_model": {}, "uniform_opponent": {"use_opp_model": False, "use_styles": False}},
                          n, models, "exp5_opponent.csv", log, [("humansim", s) for s in styles])
    _save(summarise(raw, ["variant", "opponent"]), "exp5_by_style.csv")
    exp6(log)
    exp_compare(ABLATIONS, max(2, n // 2), models, "exp7_ablation.csv", log)
    alphabeta(15 if quick else 40, log)
    log("experiments done -> data/processed/")
