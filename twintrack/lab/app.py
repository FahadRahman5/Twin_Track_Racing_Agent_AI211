"""Streamlit dashboard for the logged data and experiment results.

Run with: streamlit run twintrack/lab/app.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import streamlit as st  # noqa: E402

from twintrack.agent.models import MODELS, PROCESSED, RAW  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
st.set_page_config(page_title="Twin Track Lab", layout="wide")


def csv(name, raw=False):
    p = os.path.join(RAW if raw else PROCESSED, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def missing(what, how):
    st.info(f"No {what} yet. Run `{how}`.")


def fig(w=7, h=3.6):
    return plt.subplots(figsize=(w, h))


def show(f):
    """Render a figure, then free it: Streamlit reruns the whole script on every click,
    and unclosed matplotlib figures accumulate in memory."""
    st.pyplot(f)
    plt.close(f)


st.title("Twin Track Lab")
st.caption("The data the AI learned humans from, how it was optimised, and whether it worked.")

matches = csv("matches.csv", raw=True)
if matches is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Logged matches", len(matches))
    c2.metric("Real human matches", int((matches.cohort == "human").sum()))
    c3.metric("Synthetic (HumanSim) matches", int((matches.cohort == "synthetic").sum()))
    hm = matches[matches.cohort == "human"]
    players = pd.unique(pd.concat([hm.player_a, hm.player_b])) if len(hm) else []
    c4.metric("Distinct human players", len([p for p in players if p not in ("ai",)]))
    hum = json.load(open(os.path.join(MODELS, "human_models.json"))) if os.path.exists(
        os.path.join(MODELS, "human_models.json")) else None
    if hum:
        st.caption(f"Human models are currently fitted on the **{hum['cohort']}** cohort "
                   f"({hum['n_matches']} matches). They switch to real humans automatically after 20 human matches.")

tabs = st.tabs(["Human dataset", "Play styles", "Human model", "Training", "AI vs humans",
                "Ablation", "Search benchmark", "Belief & other experiments", "Match replay"])

# Tab: Human dataset
with tabs[0]:
    ticks = csv("ticks.csv", raw=True)
    if matches is None:
        missing("matches", "python -m twintrack.train.pipeline bootstrap")
    else:
        cohort = st.radio("Cohort", sorted(matches.cohort.unique()), horizontal=True)
        m = matches[matches.cohort == cohort]
        left, right = st.columns(2)
        with left:
            st.subheader("Matches per player")
            pl = pd.concat([m.loc[m.kind_a.isin(["human", "humansim"]), "player_a"],
                            m.loc[m.kind_b.isin(["human", "humansim"]), "player_b"]])
            f, ax = fig()
            pl.value_counts().head(30).plot.bar(ax=ax, color="#4c9be8")
            ax.set_ylabel("matches")
            show(f)
        with right:
            st.subheader("Reaction time to a hazard in your lane")
            rt = csv("reaction_times.csv")
            if rt is not None and len(rt):
                f, ax = fig()
                sns.histplot(pd.to_numeric(rt.reaction_ms, errors="coerce").dropna().clip(0, 1500), bins=30, ax=ax)
                ax.set_xlabel("ms (tick resolution: 67 ms)")
                show(f)
            else:
                missing("reaction times", "python -m twintrack.train.pipeline fit-humans")
        if ticks is not None:
            st.subheader("When do human teams speed up?  Mean speed by time left × score gap")
            t = ticks[ticks.match_id.isin(m.match_id) & ticks.kind.isin(["human", "humansim"])].copy()
            other = ticks[["match_id", "timer", "team", "score"]].rename(columns={"score": "o", "team": "ot"})
            t = t.merge(other, on=["match_id", "timer"])
            t = t[t.team != t.ot]
            t["gap"] = pd.cut(t.score - t.o, [-1e9, -40, -10, 10, 40, 1e9],
                              labels=["far behind", "behind", "level", "ahead", "far ahead"])
            t["time left"] = pd.cut(112 - t.timer, [-1, 28, 56, 84, 112], labels=["0-28", "28-56", "56-84", "84-112"])
            pv = t.pivot_table(index="gap", columns="time left", values="speed", aggfunc="mean", observed=False)
            f, ax = fig(7, 3.4)
            sns.heatmap(pv, annot=True, fmt=".2f", cmap="mako", ax=ax, cbar_kws={"label": "mean speed (0-3)"})
            show(f)
        st.subheader("Raw matches")
        st.dataframe(m.tail(200), width="stretch")

# Tab: Play styles
with tabs[1]:
    sv = csv("style_vectors.csv")
    el = csv("style_elbow.csv")
    if sv is None or "cluster" not in sv:
        missing("play-style clusters", "python -m twintrack.train.pipeline fit-humans")
    else:
        a, b = st.columns([3, 2])
        with a:
            st.subheader("PCA map of human matches, coloured by k-means cluster")
            f, ax = fig(7, 4.6)
            sns.scatterplot(data=sv, x="pc1", y="pc2", hue="cluster", style="true_style" if sv.true_style.notna().any()
                            else None, ax=ax, s=55)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            show(f)
            st.caption("Marker shape = the preset that generated a synthetic player (absent for real humans).")
        with b:
            if el is not None:
                st.subheader("Choosing k")
                f, ax = fig(5, 3)
                ax.plot(el.k, el.inertia, "o-")
                ax.set_xlabel("k")
                ax.set_ylabel("inertia")
                ax2 = ax.twinx()
                ax2.plot(el.k, el.silhouette, "s--", color="#e8724c")
                ax2.set_ylabel("silhouette", color="#e8724c")
                show(f)
            st.subheader("Cluster profiles")
            feats = ["mean_speed", "speed_changes_per_tick", "lane_changes_per_row", "hits_per_100_rows", "fire_rate",
                     "speed_behind_minus_ahead"]
            st.dataframe(sv.groupby("cluster")[feats].mean().round(3), width="stretch")
        if sv.true_style.notna().any():
            st.subheader("Do clusters recover the generating style?")
            st.dataframe(pd.crosstab(sv.true_style, sv.cluster), width="stretch")

# Tab: Human model
with tabs[2]:
    cv = csv("human_model_cv.csv")
    if cv is None:
        missing("human model results", "python -m twintrack.train.pipeline fit-humans")
    else:
        a, b = st.columns(2)
        with a:
            st.subheader("Predicting the human co-driver: group 5-fold CV (split by player)")
            f, ax = fig()
            sns.barplot(data=cv, x="model", y="accuracy", ax=ax, errorbar="sd", color="#4c9be8")
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", rotation=20)
            show(f)
            st.caption("Label: does the team speed up, hold or slow down over the next 3 timer ticks?")
        with b:
            conf = csv("confusion.csv")
            if conf is not None:
                model = st.selectbox("Confusion matrix (fold 0)", conf.model.unique(), index=1)
                cm = conf[conf.model == model].pivot(index="actual", columns="predicted", values="count")
                f, ax = fig(5, 3.6)
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
                show(f)
        a, b = st.columns(2)
        with a:
            fi = csv("feature_importance.csv")
            if fi is not None:
                st.subheader("Decision tree feature importance")
                f, ax = fig(6, 3)
                sns.barplot(data=fi, y="feature", x="importance", ax=ax, color="#4c9be8")
                show(f)
        with b:
            bn = csv("bn_calibration.csv")
            if bn is not None:
                st.subheader("Bayes net: P(crash per row | speed, phase)")
                f, ax = fig(6, 3)
                ax.scatter(bn.predicted, bn.observed, s=np.clip(bn.n / 10, 10, 300), alpha=.7)
                mx = max(bn.predicted.max(), bn.observed.max()) * 1.1 + 1e-3
                ax.plot([0, mx], [0, mx], "k--", lw=1)
                ax.set_xlabel("predicted")
                ax.set_ylabel("observed")
                show(f)

# Tab: Training
with tabs[3]:
    ga = csv("ga_history.csv")
    if ga is None:
        missing("GA history", "python -m twintrack.train.pipeline ga")
    else:
        a, b = st.columns(2)
        with a:
            st.subheader("Genetic algorithm")
            f, ax = fig()
            ax.plot(ga.generation, ga.best, "o-", label="best")
            ax.plot(ga.generation, ga["mean"], "s-", label="mean")
            ax.fill_between(ga.generation, ga["mean"] - ga["std"], ga["mean"] + ga["std"], alpha=.2)
            ax.set_xlabel("generation")
            ax.set_ylabel("fitness (win rate + margin)")
            ax.legend()
            show(f)
        with b:
            st.subheader("Population diversity (Hamming)")
            f, ax = fig()
            ax.plot(ga.generation, ga.diversity, "o-", color="#e8724c")
            ax.set_xlabel("generation")
            show(f)
    surf = csv("fitness_surface.csv")
    trace = csv("local_search_trace.csv")
    a, b = st.columns(2)
    with a:
        if surf is not None:
            st.subheader("Hill climbing on the w_risk × risk_scale plane")
            pv = surf.pivot_table(index="risk_scale", columns="w_risk", values="fitness")
            f, ax = fig(6, 4)
            sns.heatmap(pv.sort_index(ascending=False), cmap="viridis", ax=ax, annot=True, fmt=".2f")
            show(f)
            if trace is not None:
                st.dataframe(trace[trace.phase == "hill"][["restart", "it", "fitness", "w_risk", "risk_scale"]],
                             width="stretch")
    with b:
        if trace is not None and (trace.phase == "sa").any():
            st.subheader("Simulated annealing")
            sa = trace[trace.phase == "sa"]
            f, ax = fig(6, 3.4)
            ax.plot(sa.it, sa.fitness, "o-", label="fitness")
            ax2 = ax.twinx()
            ax2.plot(sa.it, sa.temperature, "--", color="#999", label="temperature")
            ax.set_xlabel("iteration")
            show(f)
        q = csv("qlearning_curve.csv")
        if q is not None:
            st.subheader("Q-learning co-driver (rolling win rate)")
            f, ax = fig(6, 3)
            ax.plot(q.episode, q.outcome.rolling(20, min_periods=1).mean())
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("episode")
            show(f)
    wl = csv("win_model_calibration.csv")
    if wl is not None:
        st.subheader("Learned evaluation: P(win) calibration")
        f, ax = fig(5, 3)
        ax.plot(wl.predicted, wl.observed, "o-")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("predicted")
        ax.set_ylabel("observed")
        show(f)

# Tab: AI vs humans
with tabs[4]:
    e6 = csv("exp6_humans.csv")
    st.subheader("AI win rate against human teams, by AI version (95% Wilson intervals)")
    if e6 is None or len(e6) == 0:
        missing("results against humans", "python -m twintrack.train.pipeline experiments  (after playing)")
    else:
        for cohort, g in e6.groupby("cohort"):
            st.markdown(f"**{cohort}** cohort")
            f, ax = fig(7, 3)
            labels = [f"{v} ({'solo' if s else 'duo'})" for v, s in zip(g.ai_version, g.solo)]
            ax.errorbar(labels, g.win_rate, yerr=[g.win_rate - g.ci_low, g.ci_high - g.win_rate], fmt="o", capsize=5)
            ax.set_ylim(0, 1)
            ax.set_ylabel("AI win rate")
            show(f)
            st.dataframe(g, width="stretch")
    e5 = csv("exp5_by_style.csv")
    if e5 is not None:
        st.subheader("Opponent modelling, per human style (experiment 5)")
        f, ax = fig(8, 3.4)
        sns.barplot(data=e5, x="opponent", y="win_rate", hue="variant", ax=ax)
        ax.set_ylim(0, 1.05)
        show(f)

# Tab: Ablation
with tabs[5]:
    ab = csv("exp7_ablation.csv")
    if ab is None:
        missing("ablation results", "python -m twintrack.train.pipeline experiments")
    else:
        full = ab.loc[ab.variant == "full", "win_rate"].iloc[0]
        ab["drop"] = full - ab.win_rate
        ab = ab.sort_values("drop", ascending=False)
        st.subheader("Win-rate drop when one module is switched off (same seeds, same opponents)")
        f, ax = fig(8, 4)
        sns.barplot(data=ab[ab.variant != "full"], y="variant", x="drop", ax=ax, color="#e8724c")
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("win rate lost vs full agent")
        show(f)
        st.dataframe(ab.round(3), width="stretch")
    abp = csv("alphabeta.csv")
    if abp is not None:
        st.subheader("Minimax nodes with and without alpha-beta pruning")
        s = abp.groupby("depth")[["nodes_minimax", "nodes_alphabeta"]].mean().reset_index().melt("depth")
        f, ax = fig(6, 3)
        sns.barplot(data=s, x="depth", y="value", hue="variable", ax=ax)
        ax.set_yscale("log")
        ax.set_ylabel("nodes (log)")
        show(f)
        st.caption(f"Same value with pruning in {abp.same_value.mean():.0%} of states (must be 100%).")

# Tab: Search benchmark
with tabs[6]:
    sr = csv("exp2_search.csv")
    raw = csv("exp2_search_raw.csv")
    if sr is None:
        missing("search benchmark", "python -m twintrack.train.pipeline experiments")
    else:
        st.subheader("Same route problems, six algorithms (sampled from real Arena states)")
        a, b, c = st.columns(3)
        for col, metric, lab in ((a, "expanded", "nodes expanded"), (b, "ms", "milliseconds"),
                                 (c, "mean_regret", "extra cost vs optimal")):
            with col:
                f, ax = fig(4.2, 3)
                sns.barplot(data=sr, x="algorithm", y=metric, ax=ax, color="#4c9be8")
                ax.set_ylabel(lab)
                ax.tick_params(axis="x", rotation=30)
                show(f)
        st.dataframe(sr.round(3), width="stretch")

# Tab: Belief and other experiments
with tabs[7]:
    a, b = st.columns(2)
    with a:
        e0 = csv("exp0_classic.csv")
        if e0 is not None:
            st.subheader("Experiment 0: Classic rules are solved by reflex")
            st.dataframe(e0, width="stretch")
        bc = csv("belief_calibration.csv")
        bs = csv("belief_skill.csv")
        if bc is not None:
            st.subheader("Belief filter: predicted vs actual barriers in the dark rows")
            f, ax = fig(5, 3.4)
            ax.plot(bc.predicted, bc.observed, "o-")
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlabel("predicted P(barrier)")
            ax.set_ylabel("observed frequency")
            show(f)
            if bs is not None:
                st.caption(f"Brier score {bs.brier_belief[0]:.4f} vs {bs.brier_base_rate[0]:.4f} for the base rate "
                           f"(skill {bs.skill[0]:.2f}).")
    with b:
        for name, title in (("exp1_belief.csv", "Experiment 1: belief vs none"),
                            ("exp3_speed.csv", "Experiment 3: speed vs survival"),
                            ("exp4_tuning.csv", "Experiment 4: tuned vs hand-set")):
            d = csv(name)
            if d is not None:
                st.subheader(title)
                f, ax = fig(5.5, 2.8)
                ax.errorbar(d.variant, d.win_rate, yerr=[d.win_rate - d.ci_low, d.ci_high - d.win_rate], fmt="o",
                            capsize=5)
                ax.set_ylim(0, 1.05)
                ax.set_ylabel("win rate")
                show(f)
                st.dataframe(d[["variant", "n", "win_rate", "score", "hits", "margin"]].round(3),
                             width="stretch")

# Tab: Match replay
with tabs[8]:
    ticks = csv("ticks.csv", raw=True)
    if matches is None or ticks is None:
        missing("matches", "play a game or run bootstrap")
    else:
        m = matches.copy()
        m["label"] = m.timestamp.astype(str) + " · " + m.cohort + " · " + m.name_a.astype(str) + " vs " + \
            m.name_b.astype(str) + " · " + m.result.astype(str)
        pick = st.selectbox("Match", m.label.iloc[::-1].tolist())
        mid = m.loc[m.label == pick, "match_id"].iloc[0]
        t = ticks[ticks.match_id == mid]
        f, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
        for team, g in t.groupby("team"):
            lab = m.loc[m.match_id == mid, "name_a" if team == 0 else "name_b"].iloc[0]
            axes[0].plot(g.timer, g.score, label=lab)
            axes[1].step(g.timer, g.speed, where="post", label=lab)
            axes[2].step(g.timer, g.lives, where="post", label=lab)
        ai = t[t.kind == "ai"]
        if len(ai) and pd.to_numeric(ai.p_win, errors="coerce").notna().any():
            ax2 = axes[0].twinx()
            ax2.plot(ai.timer, pd.to_numeric(ai.p_win, errors="coerce"), "k:", label="AI's P(win)")
            ax2.set_ylim(0, 1)
            ax2.set_ylabel("P(AI wins)")
        axes[0].set_ylabel("score")
        axes[1].set_ylabel("speed")
        axes[2].set_ylabel("lives")
        axes[2].set_xlabel("timer tick")
        axes[0].legend()
        show(f)
        ev = csv("events.csv", raw=True)
        if ev is not None:
            st.dataframe(ev[(ev.match_id == mid) & (ev.event != "reaction")], width="stretch")
