"""Tests for the propositional logic package (the referee's winner logic)."""
from twintrack.logic.referee import DR, WA, WB, game_over_constraints, winner_equations
from twintrack.logic.sentences import Not, Or, conj
from twintrack.logic.tt_entails import tt_entails


def test_exactly_one_result_light_is_entailed():
    kb = conj(*(winner_equations() + game_over_constraints()))
    assert tt_entails(kb, Or(Or(WA, WB), DR))
    assert tt_entails(kb, Not(conj(WA, WB)))
    assert tt_entails(kb, Not(conj(WA, DR)))
    assert tt_entails(kb, Not(conj(WB, DR)))
