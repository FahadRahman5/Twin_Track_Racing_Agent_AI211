"""The Classic and Arena rule sets."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RuleSet:
    """One rule set (frozen)."""
    name: str
    lit_from: int           # first visible row: 0 lights the whole road, 3 is headlights only
    arena_gen: bool         # 16-bit Arena barrier generator instead of the DLD 8-bit one
    noise_p: float          # chance per row of hidden random noise the agent cannot predict
    steer_cooldown: int     # master ticks between lane changes
    coins: bool
    coin_value: int
    attacks: bool
    charge_every: int       # points needed to earn one attack charge
    max_charges: int
    attack_cooldown: int    # timer ticks between two attacks
    score_digits: int

    def with_(self, **kw) -> "RuleSet":
        return replace(self, **kw)


CLASSIC = RuleSet("classic", lit_from=0, arena_gen=False, noise_p=0.0, steer_cooldown=1,
                  coins=False, coin_value=0, attacks=False, charge_every=0, max_charges=0,
                  attack_cooldown=0, score_digits=3)

ARENA = RuleSet("arena", lit_from=3, arena_gen=True, noise_p=0.15, steer_cooldown=2,
                coins=True, coin_value=5, attacks=True, charge_every=40, max_charges=3,
                attack_cooldown=8, score_digits=4)

RULESETS = {"classic": CLASSIC, "arena": ARENA}
