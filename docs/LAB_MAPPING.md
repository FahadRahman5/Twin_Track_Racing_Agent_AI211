# How Twin Track relates to the AI211L lab notebooks

This page compares the lab notebooks (Python notebooks 1–6, the practice exercises, and Labs 1, 3 and 6–8) with the project code. For each lab it gives where the same idea is used, how closely the code follows the lab, and where it differs and why. The README's "Course concepts → code" table covers the lecture modules. This page covers the lab code.

## Summary

Every algorithm taught in the labs is used in the game's AI, except the binary search tree and the two lab example problems (tic-tac-toe and map colouring), which the game does not need. Those are in `labs_demo/` instead. The algorithm modules use the labs' structure and names. The differences are deliberate and listed below.

## Lab by lab

| Lab notebook | Project code | How close |
| --- | --- | --- |
| 1 Variables, datatypes, operators | everywhere | Same |
| 2 Lists and tuples | everywhere | Same |
| 3 Dictionaries, sets, conditionals, loops | everywhere; the lab's graph-as-dict appears in `labs_demo/lab3_bst_and_graph_search.py` | Same |
| 4 Functions, `*args`/`**kwargs`, lambda, map, filter, reduce | `lambda` for sort keys and callbacks (`agent/csp.py`, `train/ga.py`, `train/pipeline.py`); `map` in `train/ga.py`; all of map/filter/reduce in `labs_demo/lab4_match_stats_functional.py` | Partly: see difference 4 |
| 5 NumPy | `agent/belief.py`, `agent/adversarial.py`, `learn/bayesnet.py` | Same |
| 6 Pandas and visualisation (matplotlib, seaborn, heatmaps) | `lab/app.py` (pandas, matplotlib, seaborn), `report/make_figures.py` (matplotlib); `data/table.py` and `data/dataset.py` do the CSV reading and grouping in plain Python | Same in the dashboard |
| 1_Intelligent Agents (rule-based reflex agent, threshold classifier) | reflex bots in `train/bots.py`, `reflex_dodge` in `agent/driver.py`, the full agent in `agent/hybrid.py` | Same idea, more layers |
| Lab 3 Uninformed search (BST, BFS, DFS on a dict graph) | `bfs`, `dfs`, `ids` in `agent/search.py`; BST in `labs_demo/` | Same loop structure |
| Informed search (best-first, A*, grid practice with Manhattan distance) | `best_first_search`, `ucs`, `greedy`, `astar` in `agent/search.py` | Same loop structure |
| Practice / Task – Hill climbing (sideways moves, random restart, 2-D grid) | `hill_climb`, `simulated_annealing` in `train/local_search.py` | Same loop, all lab tasks included |
| Genetic Algorithm Lab (tournament, single-point crossover, bit-flip mutation, elitism) | `train/ga.py` | Same operators and function names |
| Lab 7 CSP (map colouring, `is_valid`, backtracking) | `CSP.is_valid`, `CSP.backtracking` in `agent/csp.py`; the map itself in `labs_demo/lab7_map_coloring_csp.py` | Same steps, plus MRV, forward checking, AC-3 |
| Lab 8 Minimax and alpha-beta (tic-tac-toe, node counter) | `StrategicSearch.minimax` / `min_value` in `agent/adversarial.py`; tic-tac-toe in `labs_demo/lab8_tictactoe_minimax.py` | Same structure, plus expectiminimax |
| Lab 9 Simple linear regression (scikit-learn, train/test split, metrics) | no continuous target to predict, so no linear model; the lab's `train_test_split` and scikit-learn metrics are used in `train/pipeline.py` and `train/fit_humans.py` | Same library, different model |
| Lab 10 Clustering and K-Means (`StandardScaler`, `KMeans` with k-means++, elbow) | play styles in `train/fit_humans.py`: `StandardScaler`, `KMeans(init="k-means++")`, elbow over k, plus silhouette and PCA | Same steps |
| Lab 11 Logistic regression (`LogisticRegression`, `predict_proba`, accuracy, confusion matrix) | the win model P(AI wins) in `train/pipeline.py`, and the softmax baseline and confusion matrices in `train/fit_humans.py` | Same |

## Where the project differs from the labs, and why

1. **Search nodes are `(t, lane)` pairs, not letters.** The lab's graph is a fixed dict such as `{'A': ['B', 'C']}`. The race track changes every row, so the project generates children on the fly with `LaneProblem.successors`. `labs_demo/lab3_bst_and_graph_search.py` builds the lab-style dict from the same problem and shows that both BFS versions reach the same goal.
2. **Best-first keeps a key per open node.** The lab picks the open node with the smallest `f(n)`. The project does the same, but it also records the order nodes were added, so ties always break the same way (the node added first wins). This keeps the AI's route choice reproducible.
3. **The CSP is generic.** The lab hard-codes three regions and "different colours". `agent/csp.py` takes any variables, domains, neighbours and constraint function, so the same class checks lane routes in the game and colours the lab map.
4. **List comprehensions are used more often than `map`/`filter`.** They do the same job. `map`, `filter` and `reduce` are shown on the real match log in `labs_demo/lab4_match_stats_functional.py`.
5. **Classes are used for things with state.** The labs mostly use plain functions. The game keeps state between frames (the belief about hidden rows, the opponent model, the Q-table), so those parts are classes. The algorithms inside them are still plain loops in the lab style.
6. **Minimax plays a race, not tic-tac-toe.** In the project the "board" is the race state (scores, lives, speeds, time left), the utility is the predicted chance of winning, and a chance layer (who crashes) is added for expectiminimax.
7. **The GA uses Gray-coded bit lists.** In the lab, chromosomes are binary strings and fitness is x². The project's chromosomes encode the agent's nine weights. With Gray coding, flipping one bit is always a small change. A whole generation is scored at once, on the same seeds.
8. **Extras the labs do not cover:** propositional logic (`logic/`), the belief filter, the Bayes net and Q-learning (`learn/`), and decision trees, random forests and PCA (scikit-learn, in `train/fit_humans.py`). These come from the lecture modules (see the README table).

## Lab demo scripts

Run them from the project folder. They only read files.

```bash
python -m labs_demo.lab3_bst_and_graph_search     # BST of match scores; lab BFS/DFS vs project BFS
python -m labs_demo.lab4_match_stats_functional   # lambda/map/filter/reduce on data/raw/matches.csv
python -m labs_demo.lab7_map_coloring_csp         # lab backtracking vs the project's CSP class
python -m labs_demo.lab8_tictactoe_minimax        # Lab 8 completed: minimax vs alpha-beta node counts
```

`tests/test_labs_demo.py` checks that each script still agrees with the project code.

## How the lab-style rewrite was checked

The algorithm modules (`agent/search.py`, `agent/csp.py`, `agent/adversarial.py`, `train/ga.py`, `train/local_search.py`, `logic/kb.py`, `learn/qlearning.py`) were restructured to use the labs' names and steps. The game code in `play/` and the dashboard in `lab/` were not touched. Before and after the change, a script recorded the exact outputs of:

* every search algorithm on 300 random route problems (route, cost, nodes expanded)
* the CSP on 300 random problems, with and without MRV and forward checking
* expectiminimax and minimax, with and without pruning (value, move, node count)
* GA, hill-climbing and simulated-annealing runs, and Q-learning updates
* 36 full AI matches in both game modes

All outputs were identical, and the existing test suite still passes. One cost: A* and UCS now scan a list instead of using a heap. At about 0.1–0.2 ms per plan (Experiment 2) this is far below one frame.
