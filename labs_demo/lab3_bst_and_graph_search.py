"""Lab 3: BST, and BFS/DFS on a dict graph, checked against the project's search."""
import csv
import os
import sys

import numpy as np

# Also runnable as a plain file (python labs_demo/lab3_bst_and_graph_search.py, or VS Code's Run button)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from twintrack.agent.search import LaneProblem, Weights, bfs  # noqa: E402

RAW_MATCHES = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "matches.csv")


# Part 1: BST
class Node:
    """BST node."""
    def __init__(self, v):
        self.val = v
        self.left = None
        self.right = None


def insert(root, node):
    """Insert a key into the BST."""
    if root is None:
        return node
    if root.val > node.val:
        root.left = insert(root.left, node)
    elif root.val < node.val:
        root.right = insert(root.right, node)
    # equal values are not inserted again (same as the lab)
    return root


def inOrder(root, out):
    """Collect the values in sorted order (the lab prints them instead)."""
    if not root:
        return None
    inOrder(root.left, out)
    out.append(root.val)
    inOrder(root.right, out)


def load_scores(limit=15):
    """Final scores of the first matches in the log, or the lab's numbers if there is no log."""
    if not os.path.exists(RAW_MATCHES):
        return [10, 5, 3, 7, 1, 4, 6, 8, 15, 12, 20, 11, 13, 18, 21]
    with open(RAW_MATCHES, newline="") as f:
        rows = list(csv.DictReader(f))[:limit]
    return [int(r["score_a"]) for r in rows]


# Part 2: graph BFS and DFS
def lane_problem():
    """A small route problem: a wall at t = 2 leaves only lanes 6 and 7 open."""
    H = 4
    risk = np.zeros((H, 8))
    risk[1, :6] = 1
    coin = np.zeros((H, 8))
    return LaneProblem(risk, coin, [2] * H, 3, H, Weights())


def to_graph(prob):
    """Build the lab's dictionary graph: node (t, lane) -> list of children."""
    d = {}
    q = [(0, prob.start)]
    while len(q) > 0:
        node = q.pop(0)
        if node in d:
            continue
        d[node] = [(node[0] + 1, lane) for lane, _ in prob.successors(*node, safe_only=True)]
        q.extend(d[node])
    return d


def is_goal(node, H):
    return node[0] == H


def BFS(d, start, H):
    """Breadth-first search (FIFO queue)."""
    q = []
    q.append(start)
    explored = []
    while len(q) > 0:
        node = q.pop(0)
        if node not in explored:
            explored.append(node)
        if is_goal(node, H):
            return explored
        child = d.get(node)
        for i in child:
            if i not in explored and i not in q:
                q.append(i)
    return explored


def DFS(d, start, H):
    """Depth-first search (LIFO stack)."""
    s = []
    s.append(start)
    explored = []
    while len(s) > 0:
        node = s.pop()
        if node not in explored:
            explored.append(node)
        if is_goal(node, H):
            return explored
        child = d.get(node)
        for i in child:
            if i not in explored and i not in s:
                s.append(i)
    return explored


def main():
    """Run the lab examples."""
    print("Part 1: binary search tree of match scores")
    scores = load_scores()
    print("Scores in file order:", scores)
    root = Node(scores[0])
    for value in scores[1:]:
        insert(root, Node(value))
    ordered = []
    inOrder(root, ordered)
    print("In-order traversal: ", ordered)

    print("\nPart 2: the AI's lane graph as a lab dictionary graph")
    prob = lane_problem()
    d = to_graph(prob)
    print(f"{len(d)} nodes, e.g. {(0, prob.start)} -> {d[(0, prob.start)]}")

    bfs_order = BFS(d, (0, prob.start), prob.H)
    dfs_order = DFS(d, (0, prob.start), prob.H)
    print("Lab BFS explored:", bfs_order)
    print("Lab DFS explored:", dfs_order)

    project = bfs(prob)
    print("Project BFS route (lanes for t = 1..H):", project.path)
    same_goal = project.path is not None and bfs_order[-1] == (prob.H, project.path[-1])
    print("Both BFS versions reach the same goal first:", same_goal)
    return ordered, bfs_order, dfs_order, project.path


if __name__ == "__main__":
    main()
