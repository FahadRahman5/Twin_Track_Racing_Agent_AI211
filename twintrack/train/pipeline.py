"""Training pipeline. Usage: python -m twintrack.train.pipeline <step> [--quick]"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from dataclasses import asdict

if __name__ == "__main__" and not __package__:
    # allow running the file directly: re-run as a module so relative imports work
    import runpy
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    runpy.run_module("twintrack.train.pipeline", run_name="__main__", alter_sys=True)
    sys.exit()

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..agent.adversarial import SState, WinModel
from ..agent.config import AgentConfig
from ..agent.models import MODELS, PROCESSED, RAW, ModelBundle, current_config_path, version_paths
from ..agent.opponent_model import PHASE_FACTOR, OpponentModel
from ..data.logger import MatchLogger
from ..data.table import calibration_table, write_csv
from ..engine.constants import TIMER_TICKS
from ..engine.generator import phase_of
from ..engine.rules import ARENA
from . import specs
from .bots import make_bot
from .humansim import STYLE_PRESETS, HumanSim
from .runner import run_match
from .seeds import TRAIN

os.makedirs(PROCESSED, exist_ok=True)

USAGE = """  python -m twintrack.train.pipeline bootstrap      synthetic human cohort (HumanSim presets)
  python -m twintrack.train.pipeline fit-humans     human models from logs (tree, forest, BN, k-means, PCA)
  python -m twintrack.train.pipeline fit-eval       learned win-probability evaluation + AI hazard table
  python -m twintrack.train.pipeline train-q        Q-learning co-driver
  python -m twintrack.train.pipeline ga             genetic algorithm over the agent's weights
  python -m twintrack.train.pipeline refine         hill climbing + simulated annealing
  python -m twintrack.train.pipeline release v1     freeze the current agent as a version
  python -m twintrack.train.pipeline experiments    all report experiments -> data/processed
  python -m twintrack.train.pipeline all --quick    everything, small budgets (about 10-20 min)

Add --quick to any step for a small budget. Set TT_WORKERS to limit CPU use.
"""


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def current_cfg():
    p = current_config_path()
    return AgentConfig.from_json(p) if os.path.exists(p) else AgentConfig()


def current_version():
    p = os.path.join(MODELS, "current_version.txt")
    return open(p).read().strip() if os.path.exists(p) else "v0"


def pseudo_players(n=24, seed=0):
    rng = random.Random(seed)
    styles = list(STYLE_PRESETS)
    return [(f"syn{idx:02d}", styles[idx % len(styles)], rng.randrange(10 ** 6)) for idx in range(n)]


def bootstrap(n_matches=240, seed=0):
    """Generate the synthetic cohort: 24 pseudo-players, each with a fixed style and its own
    quirks, play against the AI, the bots and each other."""
    rng = random.Random(seed)
    players = pseudo_players()
    cfg = current_cfg()
    models = ModelBundle()
    t0 = time.time()
    for i in range(n_matches):
        pid, style, pseed = rng.choice(players)
        human = HumanSim(style, None, pseed, label=pid)
        human.personalise(pseed)
        opp_kind = rng.random()
        if opp_kind < 0.6:
            from ..agent.governor import Governor
            from ..agent.hybrid import HybridAgent
            opp, okind, oname = Governor(HybridAgent(cfg, models), "fair", seed=i), "ai", "ai"
        elif opp_kind < 0.85:
            name = rng.choice(["greedy", "reflex", "turtle", "berserker"])
            opp, okind, oname = make_bot(name), "bot", name
        else:
            pid2, style2, ps2 = rng.choice(players)
            opp, okind, oname = HumanSim(style2, None, ps2, label=pid2), "humansim", pid2
            opp.personalise(ps2)
        side = i % 2
        pols = (human, opp) if side == 0 else (opp, human)
        kinds = ("humansim", okind) if side == 0 else (okind, "humansim")
        names = (pid, oname) if side == 0 else (oname, pid)
        st = (style, getattr(opp, "style", "")) if side == 0 else (getattr(opp, "style", ""), style)
        lg = MatchLogger(RAW, cohort="synthetic", ai_version=current_version(), kinds=kinds, players=names,
                         styles=st)
        run_match(pols[0], pols[1], ARENA, 300000 + i, logger=lg, labels=names)
        if i % 40 == 0:
            log(f"bootstrap {i}/{n_matches}  ({time.time() - t0:.0f}s)")
    log(f"bootstrap done: {n_matches} synthetic matches in data/raw")


def simulate_win_states(models, cfg, n_matches, seed):
    """Play AI-vs-HumanSim matches; return one row per state (from both sides) and crash counts."""
    from ..agent.governor import Governor
    from ..agent.hybrid import HybridAgent
    rng = random.Random(seed)
    styles = (models.human or {}).get("styles", {}) or {}
    style_list = styles.get("labels") or list(STYLE_PRESETS)
    rows = []
    hz = np.zeros((4, 2))                    # per AI speed: rows driven, crashes
    for i in range(n_matches):
        ai = Governor(HybridAgent(cfg.with_(aggression=rng.uniform(-1, 1), risk_scale=rng.uniform(0.5, 2)), models),
                      "fair", seed=i)
        opp = HumanSim(rng.choice(style_list), models.human, i)
        side = i % 2
        lg = MatchLogger(RAW, cohort="sim", ai_version="fit-eval", kinds=("ai", "humansim")[::1 - 2 * side],
                         players=("ai", opp.name)[::1 - 2 * side])
        pols = (ai, opp) if side == 0 else (opp, ai)
        r = run_match(pols[0], pols[1], ARENA, 400000 + i, logger=lg)
        y = r.outcome_for(side)
        # the last row logged at each timer value, for the AI's side (me) and the human's (op)
        me = {r["timer"]: r for r in lg.ticks if r["team"] == side}
        op = {r["timer"]: r for r in lg.ticks if r["team"] == 1 - side}
        prev = None
        for t, a in me.items():
            b = op[t]
            rows.append(dict(ms=a["score"], os=b["score"], ml=a["lives"], ol=b["lives"], mspd=a["speed"],
                             ospd=b["speed"], tl=TIMER_TICKS - t, y=y, ai=True, match=i))
            # the same moment from the human side: gives the model the losses it needs
            rows.append(dict(ms=b["score"], os=a["score"], ml=b["lives"], ol=a["lives"], mspd=b["speed"],
                             ospd=a["speed"], tl=TIMER_TICKS - t, y=1 - y, ai=False, match=i))
            if prev is not None:
                hz[int(prev["speed"]), 0] += max(0, a["road_steps"] - prev["road_steps"])
                hz[int(prev["speed"]), 1] += max(0, a["hits"] - prev["hits"])
            prev = a
        if i % 20 == 0:
            log(f"fit-eval sim {i}/{n_matches}")
    return rows, hz


def win_features(rows, my_h, models):
    """The win model's eight features for every recorded state."""
    opp = OpponentModel(models.human)
    X = []
    for r in rows:
        s = SState(r["ms"], r["os"], r["ml"], r["ol"], int(r["mspd"]), int(r["ospd"]), int(r["tl"]))
        ph = phase_of(TIMER_TICKS - s.tl)
        h_ai = lambda spd: my_h[spd] * PHASE_FACTOR[ph]
        if r["ai"]:
            X.append(WinModel.features(s, h_ai(s.mspd), opp.crash_hazard(s.ospd, ph)))
        else:
            X.append(WinModel.features(s, opp.crash_hazard(s.mspd, ph), h_ai(s.ospd)))
    return np.array(X)


def fit_eval(n_matches=120, seed=0):
    """Fit the win model P(AI wins | state) with logistic regression, and the AI's crash hazard."""
    models = ModelBundle()
    rows, hz = simulate_win_states(models, current_cfg(), n_matches, seed)
    my_h = ((hz[:, 1] + 0.5) / (hz[:, 0] + 50)).tolist()   # crashes per row, smoothed
    X = win_features(rows, my_h, models)
    y = np.array([r["y"] for r in rows])
    match = np.array([r["match"] for r in rows])
    decided = y != 0.5                       # drawn matches carry no win/loss label
    X, y, match = X[decided], y[decided].astype(int), match[decided]

    # validation: hold out 20% of the matches, so no match has states on both sides of the split
    train_m, _ = train_test_split(np.unique(match), test_size=0.2, random_state=seed)
    tr = np.isin(match, train_m)
    scaler = StandardScaler().fit(X[tr])
    lr = LogisticRegression(max_iter=1000).fit(scaler.transform(X[tr]), y[tr])
    val_acc = lr.score(scaler.transform(X[~tr]), y[~tr])

    # final model on all states; saved as plain numbers for WinModel.value()
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=1000).fit(scaler.transform(X), y)
    p = lr.predict_proba(scaler.transform(X))[:, 1]
    with open(os.path.join(MODELS, "win_model.json"), "w") as f:
        json.dump({"logreg": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                              "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
                   "my_hazard": my_h, "n": int(len(y)), "val_accuracy": float(val_acc)}, f)
    write_csv(os.path.join(PROCESSED, "win_model_calibration.csv"),
              calibration_table(p, y, np.linspace(0, 1, 11).tolist(), include_lowest=True))
    write_csv(os.path.join(PROCESSED, "ai_hazard.csv"),
              [dict(speed=i, rows=hz[i, 0], hits=hz[i, 1], hazard=my_h[i]) for i in range(4)])
    log(f"win model: {len(y)} states, validation accuracy {val_acc:.3f}; AI hazard {np.round(my_h, 4)}")


def opponent_pool(models):
    """Opponents used for GA fitness."""
    styles = ((models.human or {}).get("styles") or {}).get("labels") or list(STYLE_PRESETS)
    pool = {"humansim": [("humansim", s) for s in styles],
            "bot": [("bot", b) for b in ("greedy", "berserker", "search_only")],
            "previous": [("agent", asdict(AgentConfig.from_json(p).with_(name=v)))
                         for v, p in list(version_paths().items())[-2:]]}
    return pool


WEIGHTS = {"humansim": 0.5, "bot": 0.3, "previous": 0.2}


def make_evaluator(seeds, models, base_cfg, cache=None):
    """Fitness function over parameter sets, with a cache."""
    pool = opponent_pool(models)
    cache = cache if cache is not None else {}

    def evaluate_many(param_list):
        """Fitness of each parameter set (cached ones are not replayed)."""
        todo = []
        keys = []
        for params in param_list:
            cfg = AgentConfig.from_params(base_cfg, params)
            key = json.dumps(cfg.params(), sort_keys=True)
            keys.append(key)
            if key in cache:
                continue
            for cat, opps in pool.items():
                for o in opps:
                    for s in seeds:
                        todo.append((key, cat, (specs.cfg_spec(cfg), o, "arena", s, "fair")))
        uniq = {}
        for key, cat, task in todo:
            uniq.setdefault(key, []).append((cat, task))
        flat = [t for v in uniq.values() for _, t in v]
        res = specs.evaluate(flat) if flat else []
        i = 0
        for key, items in uniq.items():
            by_cat = {}
            for cat, _ in items:
                by_cat.setdefault(cat, []).append(res[i])
                i += 1
            total_w = sum(WEIGHTS[c] for c in by_cat)
            fit = sum(WEIGHTS[c] * specs.fitness(r)[0] for c, r in by_cat.items()) / total_w
            allr = [r for rs in by_cat.values() for r in rs]
            cache[key] = (fit, specs.fitness(allr)[1])
        return [cache[k][0] for k in keys]
    return evaluate_many, cache


def run_ga_step(pop=24, gens=20, n_seeds=3, seed=0):
    """Run the GA and save the best config."""
    from .ga import run_ga
    models = ModelBundle()
    base = current_cfg()
    rng = random.Random(seed)
    seeds = rng.sample(TRAIN, n_seeds)
    ev, cache = make_evaluator(seeds, models, base)
    res = run_ga(lambda ps, g: ev(ps), pop, gens, seed=seed, init_params=base.params(), log=log)
    write_csv(os.path.join(PROCESSED, "ga_history.csv"), res.history)
    best = AgentConfig.from_params(base, res.best_params)
    best.to_json(current_config_path())
    json.dump({"default": AgentConfig().params(), "ga_best": res.best_params, "fitness": res.best_fitness},
              open(os.path.join(PROCESSED, "ga_best.json"), "w"), indent=2)
    log(f"GA best fitness {res.best_fitness:.3f}: {res.best_params}")
    return best


def run_refine(n_seeds=3, iters=8, sa_iters=16, seed=0, grid=5):
    """Hill climbing + annealing from the current config; fitness heatmap."""
    from .local_search import hill_climb, simulated_annealing
    models = ModelBundle()
    base = current_cfg()
    seeds = random.Random(seed + 1).sample(TRAIN, n_seeds)
    ev, cache = make_evaluator(seeds, models, base)
    f = lambda p: ev([p])[0]
    start = base.params()
    hc_best, hc_fit, trace = hill_climb(f, start, max_iters=iters, restarts=1, seed=seed, log=log)
    sa_best, sa_fit, sa_trace = simulated_annealing(f, hc_best, iters=sa_iters, seed=seed, log=log)
    best = sa_best if sa_fit > hc_fit else hc_best
    write_csv(os.path.join(PROCESSED, "local_search_trace.csv"), trace + sa_trace)
    # fitness surface over the 2-D hill-climbing plane, for the Lab heatmap
    from ..agent.config import PARAM_SPACE
    (lo1, hi1, _), (lo2, hi2, _) = PARAM_SPACE["w_risk"], PARAM_SPACE["risk_scale"]
    grid_rows = []
    pts = []
    for a in np.linspace(lo1, hi1, grid):
        for b in np.linspace(lo2, hi2, grid):
            p = dict(best)
            p["w_risk"], p["risk_scale"] = round(float(a), 4), round(float(b), 4)
            pts.append(p)
    vals = ev(pts)
    for p, v in zip(pts, vals):
        grid_rows.append(dict(w_risk=p["w_risk"], risk_scale=p["risk_scale"], fitness=v))
    write_csv(os.path.join(PROCESSED, "fitness_surface.csv"), grid_rows)
    AgentConfig.from_params(base, best).to_json(current_config_path())
    log(f"refine: hill {hc_fit:.3f}, SA {sa_fit:.3f}")


def release(version):
    """Freeze the current config as a named version."""
    os.makedirs(os.path.join(MODELS, "versions"), exist_ok=True)
    cfg = current_cfg().with_(name=version)
    cfg.to_json(current_config_path())
    shutil.copy(current_config_path(), os.path.join(MODELS, "versions", f"{version}.json"))
    with open(os.path.join(MODELS, "current_version.txt"), "w") as f:
        f.write(version)
    log(f"released {version}")


def train_q_step(episodes=300, seed=0):
    """Train and save the Q-table."""
    from .qtrain import train_q
    table, curve = train_q(episodes, ModelBundle(), seed, log, current_cfg())
    table.save(os.path.join(MODELS, "qtable.json"))
    write_csv(os.path.join(PROCESSED, "qlearning_curve.csv"), curve)
    log(f"Q-table saved ({len(table.q)} states)")


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--matches", type=int)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--pop", type=int)
    ap.add_argument("--gens", type=int)
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    q = a.quick
    c = a.command
    if c == "bootstrap":
        bootstrap(a.matches or (90 if q else 240), a.seed)
    elif c == "fit-humans":
        from .fit_humans import fit
        fit(log=log)
    elif c == "fit-eval":
        fit_eval(a.matches or (40 if q else 120), a.seed)
    elif c == "train-q":
        train_q_step(a.episodes or (80 if q else 300), a.seed)
    elif c == "ga":
        run_ga_step(a.pop or (8 if q else 24), a.gens or (4 if q else 20), a.seeds or (1 if q else 3), a.seed)
    elif c == "refine":
        run_refine(a.seeds or (1 if q else 3), 3 if q else 8, 6 if q else 16, a.seed, 3 if q else 5)
    elif c == "release":
        release(a.arg or "v1")
    elif c == "experiments":
        from .experiments import run_all
        run_all(quick=q, log=log)
    elif c == "all":
        steps = [["bootstrap"], ["fit-humans"], ["fit-eval"], ["train-q"], ["release", "v1"], ["ga"],
                 ["refine"], ["release", "v2"], ["experiments"]]
        for s in steps:
            log(f"===== {' '.join(s)} =====")
            main(s + (["--quick"] if q else []))
    else:
        ap.error(f"unknown command {c}")


if __name__ == "__main__":
    main()
