"""Truth-table entailment (AIMA TT-ENTAILS)."""
from itertools import product

from .sentences import Sentence


def tt_entails(kb: Sentence, alpha: Sentence) -> bool:
    """True if alpha holds in every model of kb."""
    syms = sorted(kb.symbols() | alpha.symbols())
    for values in product((False, True), repeat=len(syms)):
        model = dict(zip(syms, values))
        if kb.eval(model) and not alpha.eval(model):
            return False
    return True
