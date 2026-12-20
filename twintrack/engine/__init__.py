"""Game engine. It never imports the agent; agents only receive an Observation."""
from .constants import *  # noqa: F401,F403
from .game import NOOP, Action, Game
from .observation import Observation, TeamView, observe
from .rules import ARENA, CLASSIC, RULESETS, RuleSet
