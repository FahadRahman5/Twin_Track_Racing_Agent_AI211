"""Builds the training sets (speed samples, Bayes-net rows, style vectors) from the logs."""
import os
from itertools import groupby

import numpy as np

from ..engine.constants import TIMER_TICKS
from ..engine.generator import phase_of
from ..learn.bayesnet import gap_bucket
from .table import mean, read_csv

HUMAN_KINDS = ("human", "humansim")


def load(raw_dir):
    """Read matches.csv, ticks.csv and events.csv (each a list of row dicts, empty if missing)."""
    return tuple(read_csv(os.path.join(raw_dir, name)) for name in ("matches.csv", "ticks.csv", "events.csv"))


def choose_cohort(matches, min_human_matches=20):
    """Real human data wins once there is enough of it; otherwise the synthetic bootstrap."""
    if sum(m["cohort"] == "human" for m in matches) >= min_human_matches:
        return "human"
    return "synthetic"


def human_team_ticks(matches, ticks, cohort):
    """The human-controlled team rows of one cohort, each with the other team's score beside it."""
    ids = {m["match_id"] for m in matches if m["cohort"] == cohort}
    scores = {}                                  # (match, timer) -> [(team, score), ...]
    for r in ticks:
        scores.setdefault((r["match_id"], r["timer"]), []).append((r["team"], r["score"]))
    out = []
    for r in ticks:
        if r["match_id"] in ids and r["kind"] in HUMAN_KINDS:
            for other_team, other_score in scores[(r["match_id"], r["timer"])]:
                if other_team != r["team"]:
                    out.append(dict(r, other_score=other_score, gap=r["score"] - other_score,
                                    time_left=TIMER_TICKS - r["timer"], phase=phase_of(r["timer"])))
    return sorted(out, key=lambda r: (r["match_id"], r["team"], r["timer"]))


def _teams(ht):
    """Yield ((match_id, team), rows) for each team of each match. ht must be sorted that way."""
    for key, rows in groupby(ht, key=lambda r: (r["match_id"], r["team"])):
        yield key, list(rows)


def _one_row_per_timer(rows):
    """Keep the first row of each timer value (a tick can be logged twice)."""
    seen, out = set(), []
    for r in rows:
        if r["timer"] not in seen:
            seen.add(r["timer"])
            out.append(r)
    return out


def speed_samples(ht, window=3, group_by="player"):
    """X = [speed, lives, gap, time_left, phase] at tick t,
    y = sign(speed[t+window] - speed[t]): is the team about to speed up, hold or slow down?
    groups = the player (or the match, with group_by="match") of each row, for grouped CV."""
    rows, ys, groups = [], [], []
    for (mid, team), g in _teams(ht):
        g = _one_row_per_timer(g)
        for i in range(len(g) - window):
            r = g[i]
            rows.append([r["speed"], r["lives"], r["gap"], r["time_left"], r["phase"]])
            ys.append(int(np.sign(g[i + window]["speed"] - r["speed"])))
            pid = r["player_id"]
            by_player = group_by == "player" and isinstance(pid, str) and pid
            groups.append(pid if by_player else mid)
    return np.array(rows, float), np.array(ys), np.array(groups)


def bn_rows(ht):
    """One record per road step: Speed, Phase, Gap, Lives, Crash."""
    out = []
    for (mid, team), g in _teams(ht):
        prev = None
        for r in _one_row_per_timer(g):
            if prev is not None:
                steps = int(r["road_steps"] - prev["road_steps"])
                hits = int(r["hits"] - prev["hits"])
                base = {"Speed": int(prev["speed"]), "Phase": int(prev["phase"]),
                        "Gap": gap_bucket(int(prev["gap"])),
                        "Lives": int(min(3, max(1, prev["lives"]))) - 1}
                for k in range(max(0, steps)):
                    out.append(dict(base, Crash=1 if k < hits else 0))
            prev = r
    return out


def style_vectors(matches, ht, cohort):
    """One row of six style numbers (plus ids) per human team per match, as a list of dicts."""
    teams = dict(_teams(ht))
    feats = []
    for r in matches:
        if r["cohort"] != cohort:
            continue
        for side, team in (("a", 0), ("b", 1)):
            if r[f"kind_{side}"] not in HUMAN_KINDS:
                continue
            g = teams.get((r["match_id"], team), [])
            if len(g) < 5:
                continue
            behind = mean([x["speed"] for x in g if x["gap"] < -10])
            ahead = mean([x["speed"] for x in g if x["gap"] > 10])
            ms = mean([x["speed"] for x in g])
            rows = max(1, r[f"rows_{side}"] + r[f"hits_{side}"])
            feats.append(dict(
                match_id=r["match_id"], team=team, player_id=r[f"player_{side}"],
                true_style=r[f"style_{side}"],
                mean_speed=ms,
                speed_changes_per_tick=r[f"speed_changes_{side}"] / max(1, len(g)),
                lane_changes_per_row=r[f"lane_changes_{side}"] / rows,
                hits_per_100_rows=100 * r[f"hits_{side}"] / rows,
                fire_rate=r[f"attacks_{side}"] / max(1, r[f"charges_{side}"]),
                speed_behind_minus_ahead=(behind if behind == behind else ms) - (ahead if ahead == ahead else ms),
            ))
    return feats


def reaction_stats(events, matches, cohort):
    """The reaction events of human teams in one cohort, and their summary (None if there are none)."""
    kinds = {}
    for r in matches:
        if r["cohort"] == cohort:
            kinds[(r["match_id"], 0)] = r["kind_a"]
            kinds[(r["match_id"], 1)] = r["kind_b"]
    e = [dict(r, kind=kinds[(r["match_id"], int(r["team"]))]) for r in events
         if r["event"] == "reaction" and (r["match_id"], int(r["team"])) in kinds]
    e = [r for r in e if r["kind"] in HUMAN_KINDS]
    rt = np.array([r["reaction_ms"] for r in e if isinstance(r["reaction_ms"], float) and r["reaction_ms"] == r["reaction_ms"]])
    rt = rt[(rt > 80) & (rt < 2000)]
    if len(rt) == 0:
        return e, None
    return e, {"p25": float(np.quantile(rt, .25)), "median": float(np.median(rt)),
               "p75": float(np.quantile(rt, .75)), "mean": float(rt.mean()), "n": int(len(rt))}
