<div align="center">

# 🏁 Twin Track — Racing Agent

**A two-team racing game where a human team races a team of two cooperating AI agents.**
Built from classic AI techniques — search, constraint satisfaction, belief filtering and game-tree search — written from scratch in Python and NumPy.

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/AI%20code-NumPy%20only-013243?logo=numpy&logoColor=white)
![pygame-ce](https://img.shields.io/badge/game-pygame--ce-2ea44f)
![Tests](https://img.shields.io/badge/tests-45%20passing-brightgreen)
![Course](https://img.shields.io/badge/AI--211-AI%20track-b22222)

*AI-211 Artificial Intelligence and Machine Learning · Fall 2026 · Faculty of Computer Science and Engineering, GIK Institute*

</div>

---

## Contents
- [About](#about)
- [Key results](#key-results)
- [How the AI works](#how-the-ai-works)
- [Course concepts used](#course-concepts-used)
- [Getting started](#getting-started)
- [Playing the game](#playing-the-game)
- [The Lab dashboard](#the-lab-dashboard)
- [Training and reproducing the results](#training-and-reproducing-the-results)
- [Project structure](#project-structure)
- [Data](#data)
- [Limitations](#limitations)
- [Report, team and AI use](#report-team-and-ai-use)
- [References](#references)

---

## About

**Twin Track** started as a digital-logic (DLD) circuit: two teams each drive down their own 8×8 road of barriers. On every team, a **driver** steers left and right and a **co-driver** controls the speed and fires attacks at the other road. We rebuilt the game in Python and gave one side to an AI team.

The original rules (**Classic**) turned out to be too easy: a reflex agent that only dodges the next row never loses a life. So we added an **Arena** mode with five extra rules, each one chosen to make a specific course topic necessary:

| Arena rule | Why it needs AI |
| --- | --- |
| 🌑 **Darkness** — only the bottom 5 rows are visible | the agent must keep a *belief* about the hidden rows |
| 🎲 **16-bit generator + 15 % hidden noise** | the road cannot be predicted perfectly — reasoning under uncertainty |
| ⏱️ **Steering cooldown** | you cannot dodge everything at the last moment — routes need *planning* |
| 🪙 **Coins** (+5 points) | trade-off between safety and points — *utility* |
| 💥 **Attacks** drop barriers on the opponent's road | the opponent matters — *adversarial search* |

The AI never reads the game's internal state: it only sees what a human sees on screen. A **fairness governor** delays its view by 200–333 ms and limits it to about 8 key presses per second, so it plays with human reaction time.

## Key results

| Experiment | Result |
| --- | --- |
| Route search (40 real route problems) | **A\*** finds the optimal route like UCS while expanding **55 % fewer nodes** (32 vs 71) |
| Alpha-beta vs. minimax (15 game states) | identical decisions in all 45 cases, **31 % fewer nodes** at depth 3 |
| Belief filter | narrows **65,535** possible generator states down to **1–2 within 20 road steps**; Brier skill score **0.76** |
| Ablation | removing the belief filter cuts the score margin by **24 %**; BFS instead of A\* halves it |
| Classic mode (Experiment 0) | a pure reflex agent loses **0 lives** at every speed — why Arena exists |
| Against a human player | the AI won **25 of 27** logged games |

> Results were produced with the pipeline's reduced (`--quick`) budget. See [Limitations](#limitations).

## How the AI works

```mermaid
flowchart TD
    S["🖥️ Screen: what a human sees"] --> G["⚖️ Fairness governor<br/>200–333 ms delay · ~8 key presses/s"]
    G --> D1
    G --> C1
    subgraph DRIVER ["🚗 Driver (steering)"]
        D1["Belief filter<br/>Bayes, hidden LFSR state"] --> D2["Risk map<br/>P(barrier) per lane and row"]
        D2 --> D3["CSP trap check<br/>AC-3 · MRV · forward checking"]
        D3 --> D4["A* route search<br/>vs BFS / DFS / IDS / UCS / Greedy"]
        D4 --> D5["Reflex shield"]
    end
    subgraph CODRIVER ["🎛️ Co-driver (speed & attacks)"]
        C1["Rule base<br/>forward chaining"] --> C2["Expectiminimax<br/>alpha-beta benchmark"]
        C2 --> C3["Win model<br/>logistic regression · P(AI wins)"]
    end
    D5 --> E["🏎️ Game engine tick (1/15 s)"]
    C3 --> E
    T["🧬 Tuned offline: GA → hill climbing → simulated annealing"] -.-> DRIVER
    T -.-> CODRIVER
```

- **Driver.** Each row ahead is a step in a graph; a state is *(row, lane)*. The step cost combines barrier risk, lane changes, missed coins and edge lanes. A CSP first checks whether *any* safe route exists (if not, a trap is coming and the co-driver slows down); then **A\*** finds the cheapest route, using an admissible heuristic. A reflex shield gets the last word on the very next row.
- **Belief filter.** Rows are produced by a pseudo-random shift register (LFSR). The agent keeps every generator state that still explains what it has seen, and uses the survivors to predict what is hidden in the dark.
- **Co-driver.** Once per second it searches a small game tree over both teams' scores, lives and speeds: the AI maximises, the human reply is weighted by a learned model of human speed changes, and a chance node covers who crashes. Leaves are scored by a logistic-regression estimate of P(win).
- **Tuning.** The agent's nine weights are tuned by a genetic algorithm, then refined with hill climbing and simulated annealing, on seeds that are never used for evaluation.

## Course concepts used

| AI-211 topic | Textbook | Where in the code |
| --- | --- | --- |
| Agent types (reflex, model-based, goal, utility, learning) | AIMA ch. 2 | `agent/hybrid.py`, `agent/driver.py`, `agent/governor.py` |
| Uninformed & informed search (BFS, DFS, IDS, UCS, Greedy, A\*) | AIMA ch. 3 | `agent/search.py` |
| Local search & genetic algorithm | AIMA ch. 4 | `train/local_search.py`, `train/ga.py` |
| Constraint satisfaction (AC-3, MRV, forward checking, backtracking) | AIMA ch. 5 | `agent/csp.py` |
| Adversarial search (minimax, alpha-beta, expectiminimax) | AIMA ch. 6 | `agent/adversarial.py`, `agent/codriver.py` |
| Propositional logic (forward chaining, truth-table entailment) | AIMA ch. 7 | `logic/` |
| Probabilistic reasoning (Bayes filter, Bayesian network) | AIMA ch. 12–14 | `agent/belief.py`, `learn/bayesnet.py` |
| Supervised learning (regression, trees, random forest, CV) | ISLP ch. 3–5, 8 | `learn/regression.py`, `learn/tree.py`, `learn/validation.py` |
| Unsupervised learning (k-means, PCA) | ISLP ch. 12 | `learn/unsupervised.py` |
| Reinforcement learning (Q-learning) | AIMA ch. 22 | `learn/qlearning.py`, `train/qtrain.py` |

Every algorithm is implemented from scratch — **no scikit-learn, SciPy or ML frameworks**. The AI and learning code uses only NumPy and the Python standard library.

## Getting started

Requires **Python 3.9+**.

```bash
git clone https://github.com/FahadRahman5/Twin_Track_Racing_Agent_AI211.git
cd Twin_Track_Racing_Agent_AI211

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> [!IMPORTANT]
> Always run the project from the activated virtual environment (your prompt shows `(.venv)`). If `python` points to another install — for example Anaconda — you will see `No module named 'pygame'`. You can also call the venv directly: `.venv/bin/python -m twintrack.play`.

> [!NOTE]
> The game uses **pygame-ce**. Do not also install `pygame`; the two packages share files and break each other.

## Playing the game

```bash
python -m twintrack.play
```

The AI drives the left road, you drive the right. Choose **Arena** for the real AI match or **Classic** for the original DLD rules. **Fair** difficulty applies the fairness governor; every reported result uses it.

| Key | Action |
| --- | --- |
| `←` `→` | Driver: change lane |
| `W` / `S` | Co-driver: faster / slower |
| `E` | Co-driver: fire an attack (Arena) |
| `Enter` | Start the race · after a match: once to clear, once to race again |
| `X` | Toggle the **AI X-ray**: planned route, belief about the dark rows, P(win) |
| `Esc` | Back to the menu |

Every finished match is saved to `data/raw/` and becomes training data.

## The Lab dashboard

```bash
streamlit run twintrack/lab/app.py
```

Nine tabs, each answering one question: what data the AI learned from, which play styles exist, how well it predicts humans, how the GA and local search improved it, how it does against humans, what each module contributes (ablation), how the six search algorithms compare, how well calibrated the belief filter is, and a replay of any logged match.

## Training and reproducing the results

Trained models and all experiment results are already included (`models/`, `data/processed/`), so the game and the dashboard work immediately. To redo everything:

```bash
python -m twintrack.train.pipeline all --quick     # short run, a few minutes
python -m twintrack.train.pipeline all             # full budget
python report/make_figures.py                      # redraw the report figures
```

Individual steps: `bootstrap`, `fit-humans`, `fit-eval`, `train-q`, `ga`, `refine`, `release vN`, `experiments`. Set `TT_WORKERS=4` to limit the CPU cores used.

```bash
python -m pytest -q                                 # 45 tests
```

The tests check, among other things, that the LFSRs have maximal period, that A\* returns the same cost as UCS, that alpha-beta returns the same value as minimax with fewer nodes, that the belief filter never loses the true hidden state, and — by truth-table model checking — that the winner logic always produces exactly one result.

## Project structure

```text
twintrack/
├── engine/    game rules (Classic & Arena), LFSR road generator, what a player may see
├── logic/     propositional logic, truth-table entailment, Horn-clause KB (the referee)
├── learn/     regression, trees, random forest, k-means, PCA, Bayes net, Q-learning, CV
├── agent/     belief filter, CSP, search, driver, co-driver, opponent model, governor
├── train/     bots, simulated humans, GA, local search, Q-learning, experiments, pipeline
├── data/      match logger, dataset extraction, CSV helpers
├── play/      the pygame-ce game
└── lab/       the Streamlit dashboard
models/        trained models and released AI versions (v1, v2)
data/          raw match logs and processed experiment results
labs_demo/     the AI211L lab examples (BST, tic-tac-toe, map colouring, map/filter/reduce)
docs/          how the code relates to the lab notebooks
report/        project proposal and report (IEEE format) + figure script
tests/         pytest suite
```

Design rule: the engine never imports the agent, and the agent only ever sees what the screen shows.

## Data

There is no external dataset — the game generates its own. Every match is logged to CSV (`matches.csv`, `ticks.csv`, `events.csv`) and tagged with a cohort:

| Cohort | What it is |
| --- | --- |
| `human` | people playing the game |
| `synthetic` | simulated human players, used before real games existed |
| `sim` | AI evaluation games |

Human games store only the nickname typed in the menu.

## Limitations

- Against simulated opponents the AI wins almost every match, so win rate saturates; score margins and node counts carry most of the evidence.
- The human results come from a small number of games by a single player; the shipped human models were fitted on simulated players.
- The AI knows how the road generator is built, which a human does not; the governor limits reaction time and key rate, not that knowledge.
- Released results use reduced experiment budgets, so confidence intervals are wide.

## Report, team and AI use

- 📄 **Report:** [`report/report.pdf`](report/report.pdf) (IEEE format) · **Proposal:** [`report/proposal.pdf`](report/proposal.pdf)
- 👥 **Team:** group members, registration numbers and task distribution are listed in the report.
- 🤖 **AI use:** generative AI (Claude, by Anthropic) assisted with parts of the code, code review and the report. The full disclosure is at the end of the report.

## References

1. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson, 2021.
2. G. James, D. Witten, T. Hastie, R. Tibshirani and J. Taylor, *An Introduction to Statistical Learning with Applications in Python*, Springer, 2023.
3. C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
4. [pygame-ce](https://pyga.me) · [Streamlit](https://streamlit.io)
