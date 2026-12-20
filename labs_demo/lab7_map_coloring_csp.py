"""Lab 7: map colouring with backtracking, using the project's CSP class."""
import os
import sys

# Also runnable as a plain file (python labs_demo/lab7_map_coloring_csp.py, or VS Code's Run button)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from twintrack.agent.csp import CSP  # noqa: E402

variables = ['A', 'B', 'C']

domains = {
    'A': ['Red', 'Green', 'Blue'],
    'B': ['Red', 'Green', 'Blue'],
    'C': ['Red', 'Green', 'Blue']
}

constraints = {
    'A': ['B', 'C'],
    'B': ['A', 'C'],
    'C': ['A', 'B']
}


def is_valid(variable, value, assignment):
    """Check whether assigning 'value' to 'variable' satisfies all constraints."""
    for neighbor in constraints[variable]:
        if neighbor in assignment:
            if assignment[neighbor] == value:
                return False
    return True


def backtracking(assignment):
    """Lab-style recursive backtracking."""
    if len(assignment) == len(variables):
        return assignment

    for variable in variables:
        if variable not in assignment:
            break

    for value in domains[variable]:
        if is_valid(variable, value, assignment):
            assignment[variable] = value
            result = backtracking(assignment)
            if result is not None:
                return result
            # Dead end: undo this colour and try the next one.
            del assignment[variable]
    return None


def solve_with_project_csp():
    """Same problem through twintrack.agent.csp.CSP (values are colour indices)."""
    colours = domains['A']
    csp = CSP(
        variables=list(variables),
        domains={v: set(range(len(colours))) for v in variables},
        neighbors={v: list(constraints[v]) for v in variables},
        constraint=lambda x, a, y, b: a != b,          # neighbours must differ
    )
    # No MRV / forward checking and the lab's value order, so the search is the lab's search
    solution = csp.backtrack(use_mrv=False, use_fc=False)
    if solution is None:
        return None, csp.stats
    return {v: colours[c] for v, c in solution.items()}, csp.stats


def main():
    """Colour the lab map both ways."""
    print("Variables:", variables)
    print("Constraints:")
    for variable in variables:
        print(variable, "cannot have the same color as", constraints[variable])

    print("\nPart 1: lab backtracking")
    solution = backtracking({})
    if solution:
        print("Solution Found!")
        for variable, value in solution.items():
            print(f"Region {variable} -> {value}")
    else:
        print("No solution exists.")

    print("\nPart 2: the project's CSP class")
    project_solution, stats = solve_with_project_csp()
    print("Solution:", project_solution)
    print(f"Assignments tried: {stats.assignments}, backtracks: {stats.backtracks}")
    print("Same answer as the lab:", project_solution == solution)
    return solution, project_solution


if __name__ == "__main__":
    main()
