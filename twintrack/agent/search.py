"""Route search over (row, lane) states: BFS, DFS, IDS, UCS, greedy and A* (AIMA ch. 3)."""
import time
from dataclasses import dataclass
from typing import List, Optional

LANES = 8


@dataclass
class Weights:
    """Step-cost weights (tuned by the GA)."""
    w_risk: float = 10.0
    w_move: float = 0.3
    w_coin: float = 1.0
    w_edge: float = 0.1


@dataclass
class SearchResult:
    """Path, cost and effort of one search."""
    algorithm: str
    path: Optional[List[int]]      # lanes for t = 1..H
    cost: float
    expanded: int
    ms: float

    @property
    def found(self):
        return self.path is not None


class LaneProblem:
    """Route problem over (row, lane) states with step costs and the A* heuristic."""
    def __init__(self, risk, coin, moves, lane, horizon, weights: Weights, allowed=None, tau=0.35):
        self.risk, self.coin, self.moves = risk, coin, moves
        self.start, self.H, self.w, self.tau = lane, horizon, weights, tau
        self.allowed = allowed or [set(range(LANES)) for _ in range(horizon)]
        self.maxcoin = [max(coin[t]) for t in range(horizon)]
        self.node_cost = [[self._node_cost(t, l) for l in range(LANES)] for t in range(horizon)]
        suffix = [0.0] * (horizon + 1)
        for t in range(horizon - 1, -1, -1):
            cands = [self.node_cost[t][l] for l in self.allowed[t]] or [0.0]
            suffix[t] = suffix[t + 1] + min(cands)
        self.suffix = suffix           # suffix[t] = h for a node at depth t

    def _node_cost(self, t, l):
        w = self.w
        return (w.w_risk * 100 * self.risk[t][l] + w.w_coin * (self.maxcoin[t] - self.coin[t][l])
                + (w.w_edge if l in (0, LANES - 1) else 0.0))

    def successors(self, t, lane, safe_only=False):
        """Reachable lanes on the next row with their step costs."""
        if t >= self.H:
            return
        m = self.moves[t]
        for l2 in range(max(0, lane - m), min(LANES - 1, lane + m) + 1):
            if l2 not in self.allowed[t]:
                continue
            if safe_only and self.risk[t][l2] >= self.tau:
                continue
            yield l2, self.node_cost[t][l2] + self.w.w_move * abs(l2 - lane)

    def h(self, t, lane):
        """A* heuristic: cheapest lane of every remaining row, ignoring steering (admissible)."""
        return self.suffix[t]

    def h_stay(self, t, lane):
        """Greedy heuristic: cost of staying in this lane (can overestimate)."""
        return sum(self.node_cost[u][lane] for u in range(t, self.H))

    def path_cost(self, path):
        """Total cost of a lane sequence."""
        c, prev = 0.0, self.start
        for t, l in enumerate(path):
            c += self.node_cost[t][l] + self.w.w_move * abs(l - prev)
            prev = l
        return c


def reconstruct_path(came_from, goal_node):
    """Walk came_from back from the goal; returns the lanes for t = 1..H."""
    path = []
    current = goal_node
    while current in came_from and came_from[current] is not None:
        path.append(current[1])          # keep only the lane of each (t, lane) node
        current = came_from[current]
    path.reverse()
    return path


def make_result(name, prob, path, expanded, t0):
    """Package a finished search as a SearchResult (cost is inf when no path)."""
    cost = prob.path_cost(path) if path is not None else float("inf")
    return SearchResult(name, path, cost, expanded, (time.perf_counter() - t0) * 1000)


def bfs(prob: LaneProblem) -> SearchResult:
    """Breadth-first search: FIFO queue, safe lanes only, ignores cost."""
    t0 = time.perf_counter()
    start = (0, prob.start)
    came_from: dict = {start: None}      # also the set of nodes already reached
    queue = [start]
    expanded = 0

    while len(queue) > 0:
        node = queue.pop(0)              # take from the front: first in, first out
        expanded += 1

        if node[0] == prob.H:
            return make_result("BFS", prob, reconstruct_path(came_from, node), expanded, t0)

        for next_lane, _ in prob.successors(*node, safe_only=True):
            child = (node[0] + 1, next_lane)
            if child not in came_from:
                came_from[child] = node
                queue.append(child)

    return make_result("BFS", prob, None, expanded, t0)


def dfs(prob: LaneProblem) -> SearchResult:
    """Depth-first search: LIFO stack, safe lanes only, ignores cost."""
    t0 = time.perf_counter()
    start = (0, prob.start)
    came_from: dict = {start: None}
    stack = [start]
    explored = set()
    expanded = 0

    while len(stack) > 0:
        node = stack.pop()               # take from the end: last in, first out
        if node in explored:
            continue
        explored.add(node)
        expanded += 1

        if node[0] == prob.H:
            return make_result("DFS", prob, reconstruct_path(came_from, node), expanded, t0)

        for next_lane, _ in prob.successors(*node, safe_only=True):
            child = (node[0] + 1, next_lane)
            if child not in explored:
                came_from[child] = node
                stack.append(child)

    return make_result("DFS", prob, None, expanded, t0)


def ids(prob: LaneProblem) -> SearchResult:
    """Iterative deepening: depth-limited DFS with limit 0, 1, 2, ..."""
    t0 = time.perf_counter()
    expanded = [0]                       # a list so the inner function can update it

    def depth_limited_search(node, limit, path, visited):
        """DFS that stops at depth `limit`."""
        expanded[0] += 1
        if node[0] == prob.H:
            return list(path)
        if limit == 0:
            return None
        for next_lane, _ in prob.successors(*node, safe_only=True):
            child = (node[0] + 1, next_lane)
            if child in visited:
                continue
            visited.add(child)
            path.append(next_lane)
            result = depth_limited_search(child, limit - 1, path, visited)
            if result is not None:
                return result
            path.pop()
        return None

    for limit in range(prob.H + 1):
        path = depth_limited_search((0, prob.start), limit, [], set())
        if path is not None:
            return make_result("IDS", prob, path, expanded[0], t0)
    return make_result("IDS", prob, None, expanded[0], t0)


def best_first_search(prob: LaneProblem, name, f):
    """Generic best-first search; f(g, t, lane) gives UCS, A* or greedy.

    Ties are broken by insertion order so routes are reproducible.
    """
    t0 = time.perf_counter()
    start = (0, prob.start)
    g = {start: 0.0}                     # cost from start to each node
    came_from: dict = {start: None}
    open_list = [start]
    key = {start: (f(0.0, *start), 0)}
    visited = set()
    expanded = order = 0

    while open_list:
        # A plain linear scan for the smallest f(n), as in the lab, instead of a heap.
        best_node = open_list[0]
        for node in open_list:
            if key[node] < key[best_node]:
                best_node = node

        open_list.remove(best_node)
        visited.add(best_node)
        expanded += 1

        if best_node[0] == prob.H:
            return make_result(name, prob, reconstruct_path(came_from, best_node), expanded, t0)

        for next_lane, cost in prob.successors(*best_node):
            neighbor = (best_node[0] + 1, next_lane)
            new_cost = g[best_node] + cost

            if neighbor not in g or new_cost < g[neighbor]:
                g[neighbor] = new_cost
                came_from[neighbor] = best_node
                order += 1
                new_key = (f(new_cost, *neighbor), order)

                if neighbor in visited:
                    continue                 # already expanded: never reopened
                if neighbor not in open_list:
                    open_list.append(neighbor)
                    key[neighbor] = new_key
                elif new_key < key[neighbor]:
                    key[neighbor] = new_key

    return make_result(name, prob, None, expanded, t0)


def ucs(prob):
    """Uniform-cost search: f(n) = g(n)."""
    return best_first_search(prob, "UCS", lambda g, t, lane: g)


def astar(prob):
    """A*: f(n) = g(n) + h(n), with the admissible heuristic prob.h."""
    return best_first_search(prob, "A*", lambda g, t, lane: g + prob.h(t, lane))


def greedy(prob):
    """Greedy best-first: f(n) = h_stay(n), the cost of staying in this lane."""
    return best_first_search(prob, "Greedy", lambda g, t, lane: prob.h_stay(t, lane))


ALGORITHMS = {"bfs": bfs, "dfs": dfs, "ids": ids, "ucs": ucs, "greedy": greedy, "astar": astar}
