"""Draws the report figures from data/processed/.

Run with: python report/make_figures.py
"""
import csv
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
INK, MID, LIGHT, ACCENT = "#1a1a1a", "#7a7a7a", "#d9d9d9", "#b22222"


def rows(name):
    with open(os.path.join(PROC, name)) as f:
        return list(csv.DictReader(f))


def box(ax, x, y, w, h, text, fc="white", ec=INK, size=6.2, bold=False, ls="-"):
    """Rounded box with centred text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.012", fc=fc, ec=ec,
                                lw=0.7, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK,
                                                                 shrinkA=0, shrinkB=0, mutation_scale=6))


def fig_architecture():
    """Fig. 1: architecture diagram."""
    fig, ax = plt.subplots(figsize=(3.5, 3.7))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.03, 1.02)
    ax.axis("off")
    box(ax, 0.1, 0.94, 0.8, 0.058, "Screen: what a human sees (Observation)", fc=LIGHT, bold=True)
    arrow(ax, 0.5, 0.94, 0.5, 0.92)
    box(ax, 0.1, 0.835, 0.8, 0.085, "Fairness governor: human reaction delay,\n~8 key presses/s, key-press memory", fc=LIGHT)
    arrow(ax, 0.25, 0.835, 0.25, 0.81)
    arrow(ax, 0.75, 0.835, 0.75, 0.81)
    ax.text(0.25, 0.77, "DRIVER (steering)", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.text(0.75, 0.77, "CO-DRIVER (speed, attack)", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    left = ["Belief filter\n(Bayes, hidden LFSR)", "Risk map\nP(barrier) per lane and row",
            "CSP: AC-3 safe-route check,\nMRV, forward checking",
            "A* route search\n(BFS/DFS/IDS/UCS/Greedy compared)", "Reflex shield\n(dodge the next row)"]
    right = ["Rule base\n(forward chaining)", "Expectiminimax over speed\nand attack (alpha-beta benchmark)",
             "Win model: logistic\nregression, P(AI wins)"]
    h, gap, top = 0.082, 0.028, 0.755
    for col, items in ((0.01, left), (0.515, right)):
        for i, t in enumerate(items):
            y0 = top - (i + 1) * h - i * gap
            box(ax, col, y0, 0.475, h, t, size=5.6)
            if i < len(items) - 1:
                arrow(ax, col + 0.2375, y0, col + 0.2375, y0 - gap)
    last_left = top - 5 * h - 4 * gap
    last_right = top - 3 * h - 2 * gap
    box(ax, 0.0, 0.085, 1.0, 0.065, "Game engine: one 1/15 s tick  (steer, speed, fire)", fc=LIGHT, bold=True, size=6.2)
    arrow(ax, 0.2475, last_left, 0.2475, 0.15)
    arrow(ax, 0.7525, last_right, 0.7525, 0.15)
    box(ax, 0.0, -0.005, 1.0, 0.07, "Tuned offline: GA, hill climbing, annealing; human models (tree,\nBayes net, k-means); Q-learning alternative co-driver",
        ec=MID, ls="--", size=5.4)
    fig.savefig(os.path.join(OUT, "fig1_architecture.png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_search():
    """Fig. 2: nodes expanded per search algorithm, and minimax vs alpha-beta."""
    s = {r["algorithm"]: r for r in rows("exp2_search.csv")}
    order = ["A*", "UCS", "BFS", "IDS", "DFS", "Greedy"]
    ab = rows("alphabeta.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={"width_ratios": [1.25, 1]})
    vals = [float(s[k]["expanded"]) for k in order]
    cols = [INK if float(s[k]["optimal"]) == 1 else MID for k in order]
    a1.bar(range(6), vals, color=cols, width=0.7)
    a1.set_xticks(range(6))
    a1.set_xticklabels(order, rotation=45, ha="right")
    a1.set_ylabel("nodes expanded (mean)")
    a1.set_title("(a) route search", fontsize=7)
    for i, v in enumerate(vals):
        a1.text(i, v + 6, f"{v:.0f}", ha="center", fontsize=5.8)
    depths = ["1", "2", "3"]
    mm = [sum(int(r["nodes_minimax"]) for r in ab if r["depth"] == d) / sum(1 for r in ab if r["depth"] == d) for d in depths]
    abn = [sum(int(r["nodes_alphabeta"]) for r in ab if r["depth"] == d) / sum(1 for r in ab if r["depth"] == d) for d in depths]
    x = range(3)
    a2.bar([i - 0.2 for i in x], mm, 0.4, color=MID, label="minimax")
    a2.bar([i + 0.2 for i in x], abn, 0.4, color=INK, label="alpha-beta")
    a2.set_xticks(list(x))
    a2.set_xticklabels(["1", "2", "3"])
    a2.set_xlabel("search depth")
    a2.set_ylabel("nodes visited (mean)")
    a2.set_title("(b) game-tree search", fontsize=7)
    a2.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig2_search.png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_belief():
    """Fig. 3: belief candidates over three Arena matches."""
    from twintrack.agent.belief import LFSRBelief
    from twintrack.engine import ARENA, Action, Game, observe
    fig, ax = plt.subplots(figsize=(3.5, 1.65))
    for seed, ls in ((1, "-"), (2, "--"), (3, ":")):
        g = Game(ARENA, seed)
        g.new_match()
        b = LFSRBelief(ARENA, 0, seed)
        steps, cands = [0], [65535]
        while not g.over and g.mclk < 800:
            b.update(observe(g, 0))
            st = g.teams[0].road_steps
            if st != steps[-1]:
                steps.append(st)
                cands.append(b.n_alive)
            g.tick((Action(speed=1), Action()))
        ax.plot(steps, cands, ls, color=INK, lw=0.9, label=f"match {seed}")
    ax.set_yscale("log")
    ax.set_xlabel("road steps seen")
    ax.set_ylabel("generator states still possible")
    ax.set_xlim(0, 30)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig3_belief.png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_ablation():
    """Fig. 4: ablation margins."""
    data = rows("exp7_ablation.csv")
    data.sort(key=lambda r: float(r["margin"]))
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    names = [r["variant"].replace("_", " ") for r in data]
    margins = [float(r["margin"]) for r in data]
    cols = [ACCENT if r["variant"] == "full" else INK for r in data]
    ax.barh(range(len(data)), margins, color=cols, height=0.65)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel(f"mean score margin over opponents ({data[0]['n']} matches each)")
    ax.axvline(0, color=MID, lw=0.6)
    for i, r in enumerate(data):
        wr = float(r["win_rate"])
        if wr < 1:
            ax.text(max(float(r["margin"]), 0) + 8, i, f"win rate {wr:.2f}", va="center", fontsize=5.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig4_ablation.png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_search()
    fig_belief()
    fig_ablation()
    print("figures written to", OUT)
