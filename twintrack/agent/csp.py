"""Generic CSP solver (AC-3, backtracking, MRV, forward checking) and the lane-route CSP (AIMA ch. 5)."""
from dataclasses import dataclass, field
from typing import Callable, Dict, Generic, Hashable, List, Optional, Set, TypeVar

Var = TypeVar("Var", bound=Hashable)   # a variable: a row index in the driver, a region name in map colouring
Val = TypeVar("Val", bound=Hashable)   # a value: a lane in the driver, a colour in map colouring


@dataclass
class CSPStats:
    revisions: int = 0
    assignments: int = 0
    backtracks: int = 0


@dataclass
class CSP(Generic[Var, Val]):
    """Binary CSP: variables, domains, neighbours and a constraint function."""
    variables: List[Var]
    domains: Dict[Var, Set[Val]]
    neighbors: Dict[Var, List[Var]]
    constraint: Callable[[Var, Val, Var, Val], bool]
    stats: CSPStats = field(default_factory=CSPStats)

    def ac3(self, domains=None) -> bool:
        """Make every arc consistent. Returns False if some domain becomes empty."""
        d = domains if domains is not None else self.domains
        queue = [(x, y) for x in self.variables for y in self.neighbors[x]]
        while len(queue) > 0:
            x, y = queue.pop(0)
            if self.revise(d, x, y):
                if len(d[x]) == 0:
                    return False
                # x lost values, so every other neighbour of x must be rechecked
                for z in self.neighbors[x]:
                    if z != y:
                        queue.append((z, x))
        return True

    def revise(self, d, x, y) -> bool:
        """Remove values of x that have no supporting value in y."""
        self.stats.revisions += 1
        removed = set()
        for a in d[x]:
            if not any(self.constraint(x, a, y, b) for b in d[y]):
                removed.add(a)
        if removed:
            d[x] -= removed
        return len(removed) > 0

    def backtrack(self, use_mrv=True, use_fc=True, order_values=None) -> Optional[Dict[Var, Val]]:
        """Start backtracking from an empty assignment on a copy of the domains."""
        domains = {v: set(s) for v, s in self.domains.items()}
        return self.backtracking({}, domains, use_mrv, use_fc, order_values)

    def select_unassigned_variable(self, assignment, domains, use_mrv):
        """MRV picks the variable with the fewest values left; otherwise the first one."""
        unassigned = [v for v in self.variables if v not in assignment]
        if use_mrv:
            return min(unassigned, key=lambda v: (len(domains[v]), v))
        return unassigned[0]

    def is_valid(self, variable, value, assignment):
        """Check whether assigning `value` to `variable` satisfies all constraints."""
        for neighbor in self.neighbors[variable]:
            if neighbor in assignment:
                if not self.constraint(variable, value, neighbor, assignment[neighbor]):
                    return False
        return True

    def forward_check(self, variable, value, assignment, domains):
        """Shrink the domains of unassigned neighbours.

        Returns (saved_domains, ok). ok is False when a neighbour has no value left.
        """
        saved = {n: set(domains[n]) for n in self.neighbors[variable] if n not in assignment}
        ok = True
        for neighbor in saved:
            domains[neighbor] = {b for b in domains[neighbor] if self.constraint(variable, value, neighbor, b)}
            if len(domains[neighbor]) == 0:
                ok = False
        return saved, ok

    def backtracking(self, assignment, domains, use_mrv, use_fc, order_values):
        """Recursive backtracking with optional MRV and forward checking."""
        if len(assignment) == len(self.variables):
            return dict(assignment)

        variable = self.select_unassigned_variable(assignment, domains, use_mrv)

        # For the lane CSP, order_values tries the lane closest to the car first.
        if order_values:
            values = sorted(domains[variable], key=lambda a: order_values(variable, a))
        else:
            values = sorted(domains[variable])
        for value in values:
            if not self.is_valid(variable, value, assignment):
                continue

            self.stats.assignments += 1
            assignment[variable] = value

            saved = None
            ok = True
            if use_fc:
                saved, ok = self.forward_check(variable, value, assignment, domains)

            if ok:
                result = self.backtracking(assignment, domains, use_mrv, use_fc, order_values)
                if result is not None:
                    return result

            # Dead end: undo forward checking and this assignment, then try the next value.
            if saved:
                domains.update(saved)
            del assignment[variable]
            self.stats.backtracks += 1

        return None


@dataclass
class LaneCSPResult:
    """Result of the lane CSP."""
    feasible: bool
    safe_horizon: int              # longest prefix with a collision-free route
    domains: List[Set[int]]        # arc-consistent domains (empty if infeasible)
    route: Optional[List[int]]
    stats: CSPStats


def build_lane_csp(risk, moves, lane, tau, horizon):
    """CSP: one lane variable per row, |L_t - L_t-1| <= M_t."""
    variables = list(range(1, horizon + 1))
    domains = {}
    for t in variables:
        d = {l for l in range(8) if risk[t - 1][l] < tau}
        if t == 1:
            d = {l for l in d if abs(l - lane) <= moves[0]}
        domains[t] = d
    neighbors = {t: [u for u in (t - 1, t + 1) if 1 <= u <= horizon] for t in variables}

    def constraint(x, a, y, b):
        m = moves[max(x, y) - 1]          # moves available between judgments min..max
        return abs(a - b) <= m
    return CSP(variables, domains, neighbors, constraint)


def solve_lane_csp(risk, moves, lane, tau, horizon) -> LaneCSPResult:
    """Is there a safe route? If not, how many rows ahead is the trap?"""
    csp = build_lane_csp(risk, moves, lane, tau, horizon)
    doms = {v: set(s) for v, s in csp.domains.items()}
    if all(doms[v] for v in csp.variables) and csp.ac3(doms):
        csp.domains = doms
        sol = csp.backtrack(order_values=lambda v, a: abs(a - lane))
        return LaneCSPResult(True, horizon, [doms[t] for t in csp.variables],
                             [sol[t] for t in csp.variables] if sol else None, csp.stats)
    # no safe route: binary-search the longest prefix that still has one
    lo, hi = 0, horizon - 1
    stats = csp.stats
    while lo < hi:
        mid = (lo + hi + 1) // 2
        c = build_lane_csp(risk, moves, lane, tau, mid)
        d = {v: set(s) for v, s in c.domains.items()}
        ok = all(d.values()) and c.ac3(d)
        stats.revisions += c.stats.revisions
        if ok:
            lo = mid
        else:
            hi = mid - 1
    return LaneCSPResult(False, lo, [set() for _ in range(horizon)], None, stats)
