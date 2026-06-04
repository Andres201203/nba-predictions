#!/usr/bin/env python3
"""STEP 3 — Predict the 2026 Finals winner.

    python scripts/3_predict_finals.py            # uses config (SAS vs NYK)
    python scripts/3_predict_finals.py --demo      # synthetic numbers, no cache/model needed
    python scripts/3_predict_finals.py --a SAS --b NYK --home SAS

The --demo mode lets you see the output format and exercise the Monte Carlo
simulator without any NBA data or a trained model (useful in a sandbox).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402


def _demo():
    """Self-contained demo using illustrative (not real) numbers."""
    from src.model.simulate import (most_likely_result,
                                     net_rating_to_pergame_prob,
                                     simulate_series)
    from src.predict import _name

    # Illustrative season net ratings (NOT real data).
    net_a, net_b = 6.5, 4.0  # SAS, NYK
    net_diff = net_a - net_b
    pergame = net_rating_to_pergame_prob(net_diff)
    sim = simulate_series(pergame, team_a_has_home_court=(config.HOME_COURT_TEAM == config.TEAM_A))
    p_a = sim["p_team_a"]
    winner = config.TEAM_A if p_a >= 0.5 else config.TEAM_B
    mlr = most_likely_result(sim)
    mlr_team = config.TEAM_A if mlr[0] == "A" else config.TEAM_B

    print("\n*** DEMO MODE — illustrative numbers, NOT real NBA data ***\n")
    print(f"  {_name(config.TEAM_A)} vs {_name(config.TEAM_B)}")
    print(f"  Net-rating edge : {net_diff:+.1f}  (per-game P = {pergame:.1%})")
    print(f"  Monte Carlo P({config.TEAM_A}) : {p_a:.1%}")
    print(f"  >>> Predicted champion : {_name(winner)} "
          f"({(p_a if winner == config.TEAM_A else 1 - p_a):.1%})")
    print(f"  >>> Most likely result : {_name(mlr_team)} {mlr[1]} ({mlr[2]:.1%})")
    print("\n  (Run steps 1 & 2 with real data for an actual prediction.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="run with synthetic numbers")
    ap.add_argument("--a", default=config.TEAM_A)
    ap.add_argument("--b", default=config.TEAM_B)
    ap.add_argument("--home", default=config.HOME_COURT_TEAM)
    args = ap.parse_args()

    if args.demo:
        _demo()
        return

    from src.predict import forecast, render
    result = forecast(team_a=args.a, team_b=args.b, home_court_team=args.home)
    print(render(result))


if __name__ == "__main__":
    main()
