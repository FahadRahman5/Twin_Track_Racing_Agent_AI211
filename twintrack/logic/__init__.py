"""Propositional logic: sentences, truth-table entailment and a Horn-clause KB."""
from .kb import HornKB
from .referee import decide
from .sentences import And, Iff, Implies, Not, Or, Sym
from .tt_entails import tt_entails
