"""The board's winner logic, as sentences (for model checking) and as Horn rules."""
from .kb import HornKB
from .sentences import Iff, Not, Sym, conj, disj

Q1, DA, DB, TU = Sym("Q1"), Sym("DEAD_A"), Sym("DEAD_B"), Sym("TIME_UP")
GT, EQ, LT = Sym("A_GT_B"), Sym("A_EQ_B"), Sym("A_LT_B")
WA, WB, DR = Sym("WIN_A"), Sym("WIN_B"), Sym("DRAW")


def winner_equations():
    """The three output equations as biconditionals."""
    return [
        Iff(WA, conj(Q1, Not(DA), disj(DB, conj(TU, GT)))),
        Iff(WB, conj(Q1, Not(DB), disj(DA, conj(TU, LT)))),
        Iff(DR, conj(Q1, disj(conj(DA, DB), conj(Not(DA), Not(DB), TU, EQ)))),
    ]


def game_over_constraints():
    """Facts that hold whenever the FSM is in GAME OVER: the race ended by
    elimination or time-out, and the 3-chip comparator gives exactly one output."""
    return [
        Q1,
        disj(DA, DB, TU),
        disj(GT, EQ, LT),
        Not(conj(GT, EQ)), Not(conj(GT, LT)), Not(conj(EQ, LT)),
    ]


def referee_kb() -> HornKB:
    """The winner logic as Horn rules."""
    kb = HornKB()
    kb.tell(["Q1", "DEADN_A", "DEAD_B"], "WIN_A")
    kb.tell(["Q1", "DEADN_A", "TIME_UP", "A_GT_B"], "WIN_A")
    kb.tell(["Q1", "DEADN_B", "DEAD_A"], "WIN_B")
    kb.tell(["Q1", "DEADN_B", "TIME_UP", "A_LT_B"], "WIN_B")
    kb.tell(["Q1", "DEAD_A", "DEAD_B"], "DRAW")
    kb.tell(["Q1", "DEADN_A", "DEADN_B", "TIME_UP", "A_EQ_B"], "DRAW")
    return kb


_KB = referee_kb()


def facts_for(dead_a: bool, dead_b: bool, time_up: bool, score_a: int, score_b: int):
    """Facts describing the end of a race."""
    f = ["Q1", "DEAD_A" if dead_a else "DEADN_A", "DEAD_B" if dead_b else "DEADN_B"]
    if time_up:
        f.append("TIME_UP")
    f.append("A_GT_B" if score_a > score_b else ("A_LT_B" if score_a < score_b else "A_EQ_B"))
    return f


def decide(dead_a: bool, dead_b: bool, time_up: bool, score_a: int, score_b: int):
    """Return 'WIN_A', 'WIN_B', 'DRAW' or None (race still running)."""
    inferred = _KB.forward_chain(facts_for(dead_a, dead_b, time_up, score_a, score_b))
    for r in ("WIN_A", "WIN_B", "DRAW"):
        if r in inferred:
            return r
    return None
