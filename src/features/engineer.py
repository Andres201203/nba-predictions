"""Turn cached NBA stats into model-ready feature vectors.

Two entry points:
  * ``team_feature_row(season, team)``   -> one team's season profile.
  * ``matchup_features(season, a, b, home_court_team)`` -> the *differential*
    feature row (team A minus team B) used by both training and prediction.

Keeping training and prediction on the *same* differential representation is
what lets a model trained on 20 years of playoff series score the 2026 Finals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.data import cache

# Season advanced/base metrics we lift straight from LeagueDashTeamStats.
# (name_in_output, source_table, source_column)
_ADV_METRICS = [
    ("off_rating", "adv", "OFF_RATING"),
    ("def_rating", "adv", "DEF_RATING"),
    ("net_rating", "adv", "NET_RATING"),
    ("pace", "adv", "PACE"),
    ("efg_pct", "adv", "EFG_PCT"),
    ("ts_pct", "adv", "TS_PCT"),
    ("tov_pct", "adv", "TM_TOV_PCT"),
    ("oreb_pct", "adv", "OREB_PCT"),
    ("dreb_pct", "adv", "DREB_PCT"),
    ("ast_pct", "adv", "AST_PCT"),
]
_BASE_METRICS = [
    ("win_pct", "base", "W_PCT"),
    ("plus_minus", "base", "PLUS_MINUS"),
    ("pts", "base", "PTS"),
]

# Final ordered feature list (differential between the two teams).
FEATURE_COLUMNS = (
    [m[0] for m in _ADV_METRICS]
    + [m[0] for m in _BASE_METRICS]
    + ["recent_form", "h2h_win_pct", "home_court"]
)


def _team_row(table: pd.DataFrame, team: str) -> pd.Series:
    row = table[table["TEAM_ABBREVIATION"] == team]
    if row.empty:
        # Some seasons store only TEAM_NAME; fall back to a contains match.
        row = table[table.get("TEAM_NAME", pd.Series(dtype=str))
                    .astype(str).str.contains(team, case=False, na=False)]
    if row.empty:
        raise KeyError(f"Team '{team}' not found in season table.")
    return row.iloc[0]


def team_feature_row(season: str, team: str) -> dict:
    """Raw (non-differential) season metrics for a single team."""
    base = cache.load(f"team_stats_base_{season}")
    adv = cache.load(f"team_stats_adv_{season}")
    tables = {"base": base, "adv": adv}

    feats: dict[str, float] = {}
    for name, tbl, col in _ADV_METRICS + _BASE_METRICS:
        feats[name] = float(_team_row(tables[tbl], team)[col])

    feats["recent_form"] = _recent_form(season, team)
    return feats


def _recent_form(season: str, team: str) -> float:
    """Win rate over the team's last N regular-season games."""
    if not cache.exists(f"games_regular_{season}"):
        return np.nan
    games = cache.load(f"games_regular_{season}")
    tg = games[games["TEAM_ABBREVIATION"] == team].copy()
    if tg.empty:
        return np.nan
    tg = tg.sort_values("GAME_DATE").tail(config.RECENT_FORM_GAMES)
    return float((tg["WL"] == "W").mean())


def _head_to_head(season: str, team_a: str, team_b: str) -> float:
    """Team A's win share in regular-season meetings vs team B (0.5 if none)."""
    if not cache.exists(f"games_regular_{season}"):
        return 0.5
    games = cache.load(f"games_regular_{season}")
    mask = (games["TEAM_ABBREVIATION"] == team_a) & \
           (games["MATCHUP"].str.contains(team_b, na=False))
    meetings = games[mask]
    if meetings.empty:
        return 0.5
    return float((meetings["WL"] == "W").mean())


def matchup_features(season: str, team_a: str, team_b: str,
                     home_court_team: str) -> pd.Series:
    """Differential feature row (team_a - team_b) for one matchup."""
    fa = team_feature_row(season, team_a)
    fb = team_feature_row(season, team_b)

    diff: dict[str, float] = {}
    for name, _, _ in _ADV_METRICS + _BASE_METRICS:
        diff[name] = fa[name] - fb[name]

    diff["recent_form"] = (fa["recent_form"] - fb["recent_form"])
    diff["h2h_win_pct"] = _head_to_head(season, team_a, team_b)
    diff["home_court"] = 1.0 if home_court_team == team_a else -1.0

    return pd.Series(diff, index=FEATURE_COLUMNS)


def build_training_table() -> pd.DataFrame:
    """One differential row per historical playoff series, plus mirror rows.

    The label is ``team_a_won``.  We add the mirrored row (B vs A, label flipped)
    so the model can't learn a spurious "team listed first wins" bias.
    """
    series = cache.load("playoff_series")
    rows = []
    for _, s in series.iterrows():
        season = s["season"]
        try:
            # Higher-seeded team is unknown historically; use regular-season
            # win_pct to decide who "had home court" for the home_court feature.
            fa = team_feature_row(season, s["team_a"])
            fb = team_feature_row(season, s["team_b"])
        except (KeyError, FileNotFoundError):
            continue
        hca_team = s["team_a"] if fa["win_pct"] >= fb["win_pct"] else s["team_b"]

        feat = matchup_features(season, s["team_a"], s["team_b"], hca_team)
        feat["label"] = int(s["team_a_won"])
        feat["season"] = season
        rows.append(feat)

        # Mirror.
        feat_m = matchup_features(season, s["team_b"], s["team_a"], hca_team)
        feat_m["label"] = int(not s["team_a_won"])
        feat_m["season"] = season
        rows.append(feat_m)

    df = pd.DataFrame(rows)
    return df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
