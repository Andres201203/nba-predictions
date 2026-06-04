"""Monte Carlo simulation of a best-of-7 NBA Finals series.

Given a per-game win probability for team A (with a home-court bump applied on
team A's home games), we simulate the full 2-2-1-1-1 schedule thousands of
times to estimate:
  * P(team A wins the series)
  * the distribution over final results (4-0, 4-1, 4-2, 4-3) for each team.

The Finals home schedule for the home-court team is games 1, 2, 5, 7.
"""

from __future__ import annotations

import numpy as np

import config

# Index (0-based) of games hosted by the home-court team, 2-2-1-1-1 format.
_HOME_GAME_INDICES = {0, 1, 4, 6}


def net_rating_to_pergame_prob(net_diff: float) -> float:
    """Map a season net-rating differential (A - B) to a neutral-court
    single-game win probability for A via a logistic curve."""
    logit = config.PERGAME_RATING_SLOPE * net_diff
    return 1.0 / (1.0 + np.exp(-logit))


def simulate_series(pergame_prob_neutral: float,
                    team_a_has_home_court: bool,
                    n_sims: int = config.N_SIMULATIONS,
                    seed: int = config.RANDOM_SEED) -> dict:
    """Simulate the series ``n_sims`` times.

    Parameters
    ----------
    pergame_prob_neutral:
        Team A's win probability on a neutral court.
    team_a_has_home_court:
        If True, the home-court bump is applied to team A in games 1,2,5,7;
        otherwise it is applied to team B in those games (i.e. subtracted from A).
    """
    rng = np.random.default_rng(seed)
    base_logit = np.log(pergame_prob_neutral / (1 - pergame_prob_neutral))

    a_series_wins = 0
    # result_counts[winner][losing_games] -> tally, winner in {"A","B"}
    result_counts = {"A": {0: 0, 1: 0, 2: 0, 3: 0},
                     "B": {0: 0, 1: 0, 2: 0, 3: 0}}

    for _ in range(n_sims):
        wins_a = wins_b = 0
        game = 0
        while wins_a < 4 and wins_b < 4:
            home_for_a = (game in _HOME_GAME_INDICES) == team_a_has_home_court
            bump = config.HOME_COURT_LOGIT_BUMP if home_for_a else -config.HOME_COURT_LOGIT_BUMP
            p = 1.0 / (1.0 + np.exp(-(base_logit + bump)))
            if rng.random() < p:
                wins_a += 1
            else:
                wins_b += 1
            game += 1
        if wins_a == 4:
            a_series_wins += 1
            result_counts["A"][wins_b] += 1
        else:
            result_counts["B"][wins_a] += 1

    p_a = a_series_wins / n_sims
    return {
        "p_team_a": p_a,
        "p_team_b": 1 - p_a,
        "result_distribution": {
            winner: {f"4-{losses}": cnt / n_sims for losses, cnt in d.items()}
            for winner, d in result_counts.items()
        },
        "n_sims": n_sims,
    }


def most_likely_result(sim: dict) -> tuple[str, str, float]:
    """Return (winner_label, '4-X', probability) of the single most likely line."""
    best = ("A", "4-0", -1.0)
    for winner, dist in sim["result_distribution"].items():
        for line, prob in dist.items():
            if prob > best[2]:
                best = (winner, line, prob)
    return best
