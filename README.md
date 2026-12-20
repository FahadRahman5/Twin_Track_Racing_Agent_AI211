<div align="center">

<img src="docs/media/banner.png" alt="Twin Track" width="100%">

<br>

**You race the machine. The machine plays fair.**

<sub>
<a href="#01--the-idea">THE IDEA</a> &nbsp;&middot;&nbsp;
<a href="#02--gameplay">GAMEPLAY</a> &nbsp;&middot;&nbsp;
<a href="#03--how-it-thinks">HOW IT THINKS</a> &nbsp;&middot;&nbsp;
<a href="#04--results">RESULTS</a> &nbsp;&middot;&nbsp;
<a href="#05--run-it">RUN IT</a> &nbsp;&middot;&nbsp;
<a href="#06--inside">INSIDE</a> &nbsp;&middot;&nbsp;
<a href="#07--features">FEATURES</a> &nbsp;&middot;&nbsp;
<a href="#08--team">TEAM</a>
</sub>

<br><br>

<img src="docs/media/menu.png" alt="Home screen" width="100%">

<sub>HOME SCREEN &nbsp;/&nbsp; SET UP YOUR RACE</sub>

</div>

<br>

## 01 / THE IDEA

Two roads, side by side. Blocks fall down each one. Dodge them, stay alive, score points.

You drive one road. An AI drives the other. Two minutes, three lives each.

**The twist:** the top of the road is dark. Nobody can see what is coming, so the AI has to *guess*, just like you. It also plays at human speed: it sees the screen a fraction of a second late and cannot press keys faster than a person.

So when it wins, it wins by thinking, not by reflexes.

<br>

## 02 / GAMEPLAY

<div align="center">

<img src="docs/media/gameplay.gif" alt="Gameplay" width="100%">

<sub>THE AI (LEFT) AGAINST A HUMAN TEAM (RIGHT). HALFWAY THROUGH, THE AI X-RAY SWITCHES ON:<br>THE LINE IS THE ROUTE IT HAS PLANNED THROUGH THE DARK.</sub>

<br><br>

<img src="docs/media/race-xray.png" alt="Race and AI X-ray" width="100%">

<sub>RACE &nbsp;/&nbsp; AI X-RAY: WHAT IT BELIEVES, HOW SURE IT IS, ITS CHANCE OF WINNING</sub>

<br><br>

<img src="docs/media/ready-result.png" alt="Ready and result screens" width="100%">

<sub>READY &nbsp;/&nbsp; RESULT</sub>

</div>

<details>
<summary><b>CONTROLS</b></summary>
<br>

| Key | Action |
| --- | --- |
| `←` `→` | steer (driver) |
| `W` `S` | faster / slower (co-driver) |
| `E` | drop a block on the other road |
| `X` | show or hide the AI X-ray |
| `Enter` | start / race again |
| `Esc` | menu |

Each team has two roles, a driver and a co-driver. Play them both (Solo) or share the keyboard (Duo).

</details>

<br>

## 03 / HOW IT THINKS

Each time it looks at the screen, the AI team goes through steps 01 to 04. Step 05 happens before any race, while it trains. Open any step for the technical version.

**01 &nbsp; Guess what is in the dark.**
The blocks are not truly random. They come from a simple number generator. The AI keeps a list of every generator setting that could have produced what it has seen so far, and crosses out the ones that do not fit. After about 20 rows, only one or two are left, and the dark is no longer a mystery.

<details>
<summary>For AI / ML readers</summary>
<br>

A Bayes filter with a 0/1 likelihood over the 65,535 possible states of a 16-bit linear feedback shift register. All candidates are updated in parallel with NumPy. Predictions for hidden rows come from sampling up to 384 surviving states, which gives a probability of a block in every lane. Brier skill score 0.74 against the base rate. *AIMA ch. 12–14.*

</details>

**02 &nbsp; Check for traps.**
Before planning, it asks a yes-or-no question: is there *any* safe way through the next rows? If not, it slows down early instead of crashing.

<details>
<summary>For AI / ML readers</summary>
<br>

A constraint satisfaction problem: one variable per row (the lane), domains are the safe lanes, and the steering cooldown limits how far the lane can change between rows. The constraint graph is a chain, so AC-3 alone decides feasibility; backtracking with MRV and forward checking extracts a route. *AIMA ch. 5.*

</details>

**03 &nbsp; Plan a route.**
It plans the cheapest path through the next ten rows, weighing danger, coins and unnecessary swerving.

<details>
<summary>For AI / ML readers</summary>
<br>

A\* over *(row, lane)* states with an admissible, consistent heuristic (the cheapest lane in every remaining row). BFS, DFS, IDS, UCS and greedy best-first are implemented on the same problem for comparison. A reflex "shield" has the last word on the very next row. *AIMA ch. 2–3.*

</details>

**04 &nbsp; Out-think the opponent.**
Its teammate decides when to speed up and when to attack, by imagining what you will do next and who is likely to crash.

<details>
<summary>For AI / ML readers</summary>
<br>

Expectiminimax over a small strategic state (scores, lives, speeds, time). The human reply is weighted by a decision tree trained on human play; a chance layer covers crashes; leaves are scored by a logistic regression estimate of P(AI wins). Minimax with alpha-beta pruning is the benchmark. A forward-chaining rule base decides when an attack is worth it. *AIMA ch. 6–7.*

</details>

**05 &nbsp; Tune itself.**
Nine numbers decide how careful or greedy it is. A genetic algorithm breeds better settings over thousands of simulated races, then fine-tunes them.

<details>
<summary>For AI / ML readers</summary>
<br>

54-bit Gray-coded chromosomes, tournament selection, single-point crossover, bit-flip mutation and elitism, followed by hill climbing (sideways moves, random restart) and simulated annealing. Tuning and evaluation use separate seeds. *AIMA ch. 4.*

</details>

<details>
<summary><b>FULL ARCHITECTURE</b></summary>
<br>

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#0a0a0a", "primaryTextColor": "#f5f5f5", "primaryBorderColor": "#545454", "lineColor": "#999999", "clusterBkg": "#171717", "clusterBorder": "#303030", "fontFamily": "monospace"}}}%%
flowchart TD
    S["SCREEN<br/>what a human sees"] --> G["FAIRNESS GOVERNOR<br/>human reaction delay, ~8 key presses/s"]
    G --> D1
    G --> C1
    subgraph DRIVER ["DRIVER / steering"]
        D1["belief filter"] --> D2["risk map"] --> D3["trap check (CSP)"] --> D4["route search (A*)"] --> D5["reflex shield"]
    end
    subgraph CODRIVER ["CO-DRIVER / speed and attacks"]
        C1["rule base"] --> C2["expectiminimax"] --> C3["win model"]
    end
    D5 --> E["GAME ENGINE<br/>one tick = 1/15 s"]
    C3 --> E
```

</details>

<br>

## 04 / RESULTS

<img src="docs/media/results.png" alt="Results" width="100%">

<sub>From the project's experiments. The AI was also tested with modules switched off: without the "guess the dark" step its winning margin shrinks by about 30%, and with a simpler route search (BFS instead of A*) it keeps less than a third of it.</sub>

<details>
<summary><b>HONEST LIMITS</b></summary>
<br>

- Against simulated players the AI wins almost every match, so the score margin tells more than the win rate.
- The human results come from a small number of games by one player.
- The AI knows how the block generator is built; a person does not. The fairness rules limit its speed, not that knowledge.
- With the full budget each variant still plays only 60 to 120 matches, so the confidence intervals stay fairly wide.

</details>

<br>

## 05 / RUN IT

Needs Python 3.9 or newer.

```bash
git clone https://github.com/FahadRahman5/Twin_Track_Racing_Agent_AI211.git
cd Twin_Track_Racing_Agent_AI211

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m twintrack.play
```

> [!NOTE]
> Run everything inside the virtual environment (the prompt shows `(.venv)`). If `python` points to another install, such as Anaconda, you will see `No module named 'pygame'`.

<details>
<summary><b>MORE COMMANDS</b></summary>
<br>

| Command | What it does |
| --- | --- |
| `streamlit run twintrack/lab/app.py` | dashboard: training data, play styles, experiments, match replays |
| `python -m twintrack.train.pipeline all --quick` | retrain everything and rerun the experiments (a few minutes) |
| `python -m twintrack.train.pipeline all` | the same with the full budget |
| `python -m pytest -q` | 41 tests |
| `python report/make_figures.py` | redraw the report figures |

Trained models and results are included, so the game and the dashboard work straight away.

</details>

<br>

## 06 / INSIDE

The AI algorithms (search, constraint satisfaction, game trees, the belief filter, the genetic algorithm, logic and Q-learning) are written from scratch. Standard ML models (decision tree, random forest, logistic regression, k-means, PCA) use scikit-learn, as in the course labs.

<details>
<summary><b>COURSE CONCEPTS &rarr; CODE</b></summary>
<br>

| Concept | Textbook | Code |
| --- | --- | --- |
| Agent types | AIMA ch. 2 | `agent/hybrid.py` |
| BFS, DFS, IDS, UCS, greedy, A\* | AIMA ch. 3 | `agent/search.py` |
| Hill climbing, simulated annealing, genetic algorithm | AIMA ch. 4 | `train/local_search.py`, `train/ga.py` |
| Constraint satisfaction | AIMA ch. 5 | `agent/csp.py` |
| Minimax, alpha-beta, expectiminimax | AIMA ch. 6 | `agent/adversarial.py` |
| Propositional logic, forward chaining | AIMA ch. 7 | `logic/` |
| Bayes filter, Bayesian network | AIMA ch. 12–14 | `agent/belief.py`, `learn/bayesnet.py` |
| Logistic regression, decision trees, random forest | ISLP ch. 4, 5, 8 | `train/fit_humans.py`, `train/pipeline.py` (scikit-learn) |
| k-means, PCA | ISLP ch. 12 | `train/fit_humans.py` (scikit-learn) |
| Q-learning | AIMA ch. 22 | `learn/qlearning.py` |

</details>

<details>
<summary><b>PROJECT STRUCTURE</b></summary>
<br>

```text
twintrack/
  engine/    game rules, block generator, what a player can see
  agent/     belief filter, trap check, route search, co-driver, fairness governor
  learn/     Bayesian network, Q-learning, Wilson interval
  logic/     propositional logic and the referee
  train/     simulated players, genetic algorithm, local search, experiments
  data/      match logging
  play/      the game
  lab/       the dashboard
models/      trained models
data/        match logs and experiment results
report/      proposal and report
tests/       test suite
```

</details>

<details>
<summary><b>WHERE THE GAME COMES FROM</b></summary>
<br>

Twin Track began as a digital logic circuit built from counters, gates and a shift register. The original rules, kept here as *Classic* mode, turned out to be easy for a computer: an agent that only dodges the next row never loses a life. So the *Arena* mode adds darkness, hidden noise, a steering cooldown, coins and attacks, each chosen so that one of the techniques above becomes necessary.

</details>

<details>
<summary><b>DATA</b></summary>
<br>

There is no external dataset. The game records every match it plays, and those records are the training data. Matches are tagged as played by people, by simulated players, or as AI evaluation games. Human games store only the nickname typed in the menu.

</details>

<br>

## 07 / FEATURES

| # | Feature | Course topic |
| --- | --- | --- |
| 1 | Two-team racing game with the original (Classic) and AI (Arena) rules | Agents and environments |
| 2 | Arena rules: dark rows, hidden noise, steering cooldown, coins and attacks | Problem formulation |
| 3 | Fairness governor: human reaction time and key-press rate | Agent design |
| 4 | Route planner: A* with BFS, DFS, IDS, UCS and greedy baselines | Search (AIMA ch. 3) |
| 5 | Trap detection as a constraint satisfaction problem | CSP (AIMA ch. 5) |
| 6 | Belief filter that infers the rows hidden in the dark | Probabilistic reasoning (AIMA ch. 12–14) |
| 7 | Co-driver: expectiminimax, with minimax and alpha-beta as a benchmark | Adversarial search (AIMA ch. 6) |
| 8 | Rule base and referee by forward chaining; truth-table proof of the winner logic | Logic (AIMA ch. 7) |
| 9 | Win-probability model | Logistic regression (ISLP ch. 4) |
| 10 | Models of human play: decision tree, random forest, k-means play styles, PCA, Bayesian network | ISLP ch. 8, 12; AIMA ch. 13 |
| 11 | Weight tuning: genetic algorithm, hill climbing, simulated annealing | Local search (AIMA ch. 4) |
| 12 | Learning co-driver | Q-learning (AIMA ch. 22) |
| 13 | AI X-ray: live view of the plan, the belief and the chance of winning | Explainability |
| 14 | Match logging and a results dashboard with nine views | Data and evaluation |
| 15 | Experiments: search benchmark, ablation, alpha-beta node counts, calibration, human games | Evaluation |

<br>

## 08 / TEAM

| Member | Role | Name | Reg # | GitHub |
| --- | --- | --- | --- | --- |
| M1 | Environment and interface: game engine, logic and referee, match data, game client, dashboard | Fahad Rahman | 2025206 | [FahadRahman5](https://github.com/FahadRahman5) |
| M2 | Driver: route search, constraint satisfaction, belief filter, fairness governor | Ismail Bassam | 2025320 | [IsmailBassam](https://github.com/IsmailBassam) |
| M3 | Co-driver and learning: game-tree search, learned models, tuning, experiments | Taha Ahmed | 2025837 | [tahacodes-py](https://github.com/tahacodes-py) |

<br>

---

<div align="center">
<sub>
AI-211 ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING &nbsp;/&nbsp; FALL 2026 &nbsp;/&nbsp; GIK INSTITUTE
<br><br>
<a href="report/report.pdf">REPORT</a> &nbsp;&middot;&nbsp; <a href="report/proposal.pdf">PROPOSAL</a> 
<br><br>
Generative AI (Claude, by Anthropic) assisted with the code, the digital-logic maths and the report, and created the game interface. Full disclosure in the report.
</sub>
</div>
