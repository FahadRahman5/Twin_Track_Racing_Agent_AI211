"""Propositional sentences and their evaluation in a model."""
from dataclasses import dataclass
from typing import Dict, FrozenSet


class Sentence:
    """Base class; operators build compound sentences."""
    def __and__(self, o): return And(self, o)
    def __or__(self, o): return Or(self, o)
    def __invert__(self): return Not(self)
    def __rshift__(self, o): return Implies(self, o)

    def symbols(self) -> FrozenSet[str]:
        raise NotImplementedError

    def eval(self, model: Dict[str, bool]) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class Sym(Sentence):
    """Propositional symbol."""
    name: str
    def symbols(self): return frozenset([self.name])
    def eval(self, m): return m[self.name]
    def __repr__(self): return self.name


@dataclass(frozen=True)
class Not(Sentence):
    """Negation."""
    a: Sentence
    def symbols(self): return self.a.symbols()
    def eval(self, m): return not self.a.eval(m)
    def __repr__(self): return f"~{self.a}"


@dataclass(frozen=True)
class And(Sentence):
    """Conjunction."""
    a: Sentence
    b: Sentence
    def symbols(self): return self.a.symbols() | self.b.symbols()
    def eval(self, m): return self.a.eval(m) and self.b.eval(m)
    def __repr__(self): return f"({self.a} & {self.b})"


@dataclass(frozen=True)
class Or(Sentence):
    """Disjunction."""
    a: Sentence
    b: Sentence
    def symbols(self): return self.a.symbols() | self.b.symbols()
    def eval(self, m): return self.a.eval(m) or self.b.eval(m)
    def __repr__(self): return f"({self.a} | {self.b})"


@dataclass(frozen=True)
class Implies(Sentence):
    """Implication."""
    a: Sentence
    b: Sentence
    def symbols(self): return self.a.symbols() | self.b.symbols()
    def eval(self, m): return (not self.a.eval(m)) or self.b.eval(m)
    def __repr__(self): return f"({self.a} => {self.b})"


@dataclass(frozen=True)
class Iff(Sentence):
    """Biconditional."""
    a: Sentence
    b: Sentence
    def symbols(self): return self.a.symbols() | self.b.symbols()
    def eval(self, m): return self.a.eval(m) == self.b.eval(m)
    def __repr__(self): return f"({self.a} <=> {self.b})"


def conj(*xs: Sentence) -> Sentence:
    """And of several sentences."""
    out = xs[0]
    for x in xs[1:]:
        out = And(out, x)
    return out


def disj(*xs: Sentence) -> Sentence:
    """Or of several sentences."""
    out = xs[0]
    for x in xs[1:]:
        out = Or(out, x)
    return out
