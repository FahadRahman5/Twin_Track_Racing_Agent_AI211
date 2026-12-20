"""Horn-clause knowledge base with forward chaining (AIMA PL-FC-ENTAILS)."""
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set, Tuple


@dataclass
class HornKB:
    """List of Horn rules (premises -> conclusion)."""
    rules: List[Tuple[Tuple[str, ...], str]] = field(default_factory=list)

    def tell(self, premises: Iterable[str], conclusion: str) -> None:
        self.rules.append((tuple(premises), conclusion))

    def forward_chain(self, facts: Iterable[str]) -> Set[str]:
        """Return every symbol entailed by the rules plus the given facts."""
        # count[i] = how many premises of rule i are still unknown
        count: Dict[int, int] = {i: len(p) for i, (p, _) in enumerate(self.rules)}
        inferred: Set[str] = set()
        # Start with the given facts plus the conclusions of rules that have no premises
        agenda = list(facts) + [c for p, c in self.rules if not p]

        while len(agenda) > 0:
            p = agenda.pop(0)
            if p in inferred:
                continue
            inferred.add(p)
            # Every rule that uses p now has one fewer unknown premise
            for i, (premises, conclusion) in enumerate(self.rules):
                if p in premises:
                    count[i] -= 1
                    if count[i] == 0:
                        agenda.append(conclusion)     # all premises known: the rule fires
        return inferred
