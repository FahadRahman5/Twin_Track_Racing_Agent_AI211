"""Writes every match to data/raw/ (matches.csv, ticks.csv, events.csv)."""
import csv
import os
import time
import uuid

from ..engine.constants import MCLK_HZ, ROWS, TIMER_DIV

TICK_COLS = ["match_id", "mclk", "timer", "team", "kind", "player_id", "lane", "speed", "lives", "score",
             "charges", "road_steps", "hits", "coins", "lane_changes", "candidates", "p_win", "plan_target"]
EVENT_COLS = ["match_id", "mclk", "team", "player_id", "event", "value", "reaction_ms"]
MATCH_COLS = ["match_id", "timestamp", "cohort", "mode", "ai_version", "difficulty", "solo", "seed",
              "name_a", "name_b", "kind_a", "kind_b", "player_a", "player_b", "style_a", "style_b",
              "result", "score_a", "score_b", "lives_a", "lives_b", "hits_a", "hits_b", "coins_a", "coins_b",
              "attacks_a", "attacks_b", "rows_a", "rows_b", "lane_changes_a", "lane_changes_b",
              "speed_changes_a", "speed_changes_b", "charges_a", "charges_b", "mclk",
              "mean_speed_a", "mean_speed_b"]


def _append(path, cols, rows):
    """Append rows to a CSV, writing the header for a new file."""
    if not rows:
        return
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


class MatchLogger:
    """Collects one match and writes it at the end."""
    def __init__(self, out_dir, cohort="sim", ai_version="v0", difficulty="fair", solo=False,
                 kinds=("ai", "bot"), players=("ai", "bot"), styles=("", ""), mode=None):
        self.dir, self.cohort, self.ai_version = out_dir, cohort, ai_version
        self.difficulty, self.solo, self.kinds = difficulty, solo, kinds
        self.players, self.styles, self.mode = players, styles, mode

    def begin(self, g, labels, seed):
        """Start a new match record."""
        self.mid = uuid.uuid4().hex[:12]
        self.labels, self.seed = labels, seed
        self.ticks, self.events = [], []
        self.lane_changes = [0, 0]
        self.speed_changes = [0, 0]
        self.charges = [0, 0]
        self.speed_sum = [0, 0]
        self.n_ticks = 0
        self.prev_lane = [g.teams[0].lane, g.teams[1].lane]
        self.onsets = [{}, {}]           # hazard key -> onset mclk

    def _hazards(self, g, i):
        """Note when barriers in the car's lane come into view."""
        t = g.teams[i]
        lit = g.rules.lit_from
        for j in range(lit, ROWS - 1):
            m = t.road[j][0]
            if (m >> t.lane) & 1:
                key = t.road_steps - j
                self.onsets[i].setdefault(key, g.mclk)

    def tick(self, g, acts, policies=(None, None)):
        """Record reactions, events and (once per timer tick) a state row."""
        for i in (0, 1):
            t = g.teams[i]
            if t.lane != self.prev_lane[i]:
                self.lane_changes[i] += 1
                # a steer press answers the oldest outstanding hazard in the old lane
                if self.onsets[i]:
                    k = min(self.onsets[i])
                    rt = (g.mclk - self.onsets[i].pop(k)) * 1000 / MCLK_HZ
                    self.events.append(dict(match_id=self.mid, mclk=g.mclk, team=i, player_id=self.players[i],
                                            event="reaction", value=k, reaction_ms=round(rt)))
                self.onsets[i] = {}
                self.prev_lane[i] = t.lane
            self._hazards(g, i)
            # forget hazards that already passed the car
            self.onsets[i] = {k: v for k, v in self.onsets[i].items() if k > t.road_steps - ROWS + 1}
        for (m, team, kind, val) in g.events:
            if kind == "road_step" or kind == "steer":
                continue
            if kind == "speed" and team >= 0:
                self.speed_changes[team] += 1
            if kind == "charge":
                self.charges[team] += 1
            self.events.append(dict(match_id=self.mid, mclk=m, team=team,
                                    player_id=self.players[team] if team >= 0 else "",
                                    event=kind, value=val, reaction_ms=""))
        if g.mclk % TIMER_DIV == 0 or g.over:
            self.n_ticks += 1
            for i in (0, 1):
                t = g.teams[i]
                self.speed_sum[i] += t.speed
                x = policies[i].xray() if policies[i] is not None and hasattr(policies[i], "xray") else {}
                plan = x.get("plan") or []
                self.ticks.append(dict(match_id=self.mid, mclk=g.mclk, timer=g.timer, team=i, kind=self.kinds[i],
                                       player_id=self.players[i], lane=t.lane, speed=t.speed, lives=t.lives,
                                       score=t.score, charges=t.charges, road_steps=t.road_steps, hits=t.hits,
                                       coins=t.coins, lane_changes=self.lane_changes[i],
                                       candidates=x.get("candidates", ""), p_win=x.get("p_win", ""),
                                       plan_target=plan[0] if plan else ""))

    def end(self, g, res):
        """Write all rows of the match."""
        a, b = g.teams
        n = max(1, self.n_ticks)
        row = dict(match_id=self.mid, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), cohort=self.cohort,
                   mode=self.mode or g.rules.name, ai_version=self.ai_version, difficulty=self.difficulty,
                   solo=int(self.solo), seed=self.seed, name_a=self.labels[0], name_b=self.labels[1],
                   kind_a=self.kinds[0], kind_b=self.kinds[1], player_a=self.players[0], player_b=self.players[1],
                   style_a=self.styles[0], style_b=self.styles[1], result=g.result,
                   score_a=a.score, score_b=b.score, lives_a=a.lives, lives_b=b.lives, hits_a=a.hits, hits_b=b.hits,
                   coins_a=a.coins, coins_b=b.coins, attacks_a=a.attacks_fired, attacks_b=b.attacks_fired,
                   rows_a=a.rows_survived, rows_b=b.rows_survived,
                   lane_changes_a=self.lane_changes[0], lane_changes_b=self.lane_changes[1],
                   speed_changes_a=self.speed_changes[0], speed_changes_b=self.speed_changes[1],
                   charges_a=self.charges[0], charges_b=self.charges[1], mclk=g.mclk,
                   mean_speed_a=round(self.speed_sum[0] / n, 3), mean_speed_b=round(self.speed_sum[1] / n, 3))
        _append(os.path.join(self.dir, "ticks.csv"), TICK_COLS, self.ticks)
        _append(os.path.join(self.dir, "events.csv"), EVENT_COLS, self.events)
        _append(os.path.join(self.dir, "matches.csv"), MATCH_COLS, [row])
        return row
