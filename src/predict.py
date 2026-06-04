"""End-to-end Finals forecast: combine the ML series model with Monte Carlo.

The two views are blended:
  * ML ensemble -> P(series) learned from 20 years of playoff outcomes.
  * Monte Carlo  -> P(series) + result distribution from per-game simulation,
    derived from the net-rating differential and home court.

Final series probability = average of the two; the Monte Carlo provides the
series-length distribution (4-0 ... 4-3).
"""

from __future__ import annotations

import config
from src.features.engineer import matchup_features, team_feature_row
from src.model.simulate import (most_likely_result,
                                net_rating_to_pergame_prob, simulate_series)
from src.model.train import load_model, predict_series_prob

# Pretty names for output.
TEAM_NAMES = {
    "SAS": "San Antonio Spurs", "NYK": "New York Knicks",
    "BOS": "Boston Celtics", "CLE": "Cleveland Cavaliers",
}


def _name(abbr: str) -> str:
    return TEAM_NAMES.get(abbr, abbr)


def forecast(season: str = config.CURRENT_SEASON,
             team_a: str = config.TEAM_A,
             team_b: str = config.TEAM_B,
             home_court_team: str = config.HOME_COURT_TEAM) -> dict:
    """Produce the full forecast dict for team_a vs team_b."""
    artifact = load_model()

    # --- ML view ---
    feats = matchup_features(season, team_a, team_b, home_court_team)
    p_ml = predict_series_prob(artifact, feats)

    # --- Monte Carlo view ---
    fa = team_feature_row(season, team_a)
    fb = team_feature_row(season, team_b)
    net_diff = fa["net_rating"] - fb["net_rating"]
    pergame = net_rating_to_pergame_prob(net_diff)
    sim = simulate_series(pergame, team_a_has_home_court=(home_court_team == team_a))
    p_mc = sim["p_team_a"]

    # --- Blend ---
    p_a = 0.5 * (p_ml + p_mc)
    winner = team_a if p_a >= 0.5 else team_b
    win_prob = p_a if winner == team_a else 1 - p_a

    return {
        "season": season, "team_a": team_a, "team_b": team_b,
        "home_court_team": home_court_team,
        "net_rating_diff": net_diff, "pergame_prob_a": pergame,
        "p_ml": p_ml, "p_mc": p_mc, "p_team_a": p_a,
        "predicted_winner": winner, "win_probability": win_prob,
        "simulation": sim,
    }


def render(result: dict) -> str:
    """Human-readable report."""
    a, b = result["team_a"], result["team_b"]
    sim = result["simulation"]
    winner = result["predicted_winner"]
    mlr = most_likely_result(sim)
    mlr_team = a if mlr[0] == "A" else b

    lines = [
        "=" * 60,
        f"  2026 NBA FINALS PREDICTION  —  {_name(a)} vs {_name(b)}",
        "=" * 60,
        f"  Home court        : {_name(result['home_court_team'])}",
        f"  Net-rating edge   : {result['net_rating_diff']:+.1f}  "
        f"(per-game P[{a}] = {result['pergame_prob_a']:.1%})",
        "",
        f"  ML ensemble  P({a} win) : {result['p_ml']:.1%}",
        f"  Monte Carlo  P({a} win) : {result['p_mc']:.1%}",
        "  " + "-" * 40,
        f"  >>> PREDICTED CHAMPION : {_name(winner)}",
        f"  >>> WIN PROBABILITY    : {result['win_probability']:.1%}",
        f"  >>> MOST LIKELY RESULT : {_name(mlr_team)} in "
        f"{int(mlr[1].split('-')[0]) + int(mlr[1].split('-')[1])} "
        f"({mlr[1]}, {mlr[2]:.1%})",
        "",
        "  Series-length distribution:",
    ]
    for who, label in (("A", a), ("B", b)):
        for line, prob in sorted(sim["result_distribution"][who].items()):
            lines.append(f"    {_name(label):<22} {line}: {prob:6.1%}")
    lines.append("=" * 60)
    return "\n".join(lines)
