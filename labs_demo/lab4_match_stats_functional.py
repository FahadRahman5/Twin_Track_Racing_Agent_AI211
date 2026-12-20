"""Lab 4: map, filter and reduce on the match log."""
import csv
import os
from functools import reduce

RAW_MATCHES = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "matches.csv")


def load_matches(path=RAW_MATCHES):
    """Read matches.csv as a list of dicts."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ai_side(match):
    """'a' or 'b' for the side the AI drove, or None if no AI played."""
    if match["kind_a"] == "ai":
        return "a"
    if match["kind_b"] == "ai":
        return "b"
    return None


def summarise(matches):
    # filter: keep only matches with an AI on one side
    """AI win rate and score margin using map, filter and reduce."""
    ai_matches = list(filter(lambda m: ai_side(m) is not None, matches))

    # map: did the AI win? (1 = win, 0.5 = draw, 0 = loss)
    def outcome(m):
        if m["result"] == "DRAW":
            return 0.5
        return 1.0 if m["result"] == "WIN_" + ai_side(m).upper() else 0.0
    outcomes = list(map(outcome, ai_matches))

    # map with a lambda: score margin from the AI's point of view
    margins = list(map(lambda m: int(m["score_" + ai_side(m)]) - int(m["score_" + ("b" if ai_side(m) == "a" else "a")]),
                       ai_matches))

    # reduce: totals
    wins = reduce(lambda x, y: x + y, outcomes, 0.0)
    total_margin = reduce(lambda x, y: x + y, margins, 0)

    # map + set: which opponent kinds the AI met
    opponents = sorted(set(map(lambda m: m["kind_b"] if ai_side(m) == "a" else m["kind_a"], ai_matches)))

    return {
        "matches": len(matches),
        "ai_matches": len(ai_matches),
        "ai_win_rate": wins / len(ai_matches) if ai_matches else 0.0,
        "mean_margin": total_margin / len(ai_matches) if ai_matches else 0.0,
        "opponents": opponents,
    }


def main():
    """Print the summary."""
    matches = load_matches()
    if not matches:
        print("No match log found at", RAW_MATCHES)
        return None
    s = summarise(matches)
    print("Matches in the log:     ", s["matches"])
    print("Matches with the AI:    ", s["ai_matches"])
    print(f"AI win rate:             {s['ai_win_rate']:.2f}")
    print(f"Mean score margin (AI):  {s['mean_margin']:.1f}")
    print("Opponent kinds met:     ", s["opponents"])
    return s


if __name__ == "__main__":
    main()
