"""Pull season + historical playoff data from nba_api and cache it.

RUN THIS ON A MACHINE THAT CAN REACH stats.nba.com.  In sandboxed / datacenter
environments the NBA blocks the connection, so the cache produced here is what
the rest of the pipeline consumes.

Produces these cached tables (under data/raw/):
    team_stats_base_<season>      LeagueDashTeamStats, Base measure
    team_stats_adv_<season>       LeagueDashTeamStats, Advanced measure
    games_regular_<season>        LeagueGameLog, Regular Season
    games_playoffs_<season>       LeagueGameLog, Playoffs
    playoff_series                reconstructed historical series winners
"""

from __future__ import annotations

import pandas as pd

import config
from src.data import cache
from src.data.client import call_endpoint


def fetch_team_stats(season: str) -> None:
    """Base + Advanced season team stats for one season."""
    from nba_api.stats.endpoints import LeagueDashTeamStats

    base = call_endpoint(
        LeagueDashTeamStats, season=season, season_type_all_star="Regular Season",
        measure_type_detailed_defense="Base",
    )
    adv = call_endpoint(
        LeagueDashTeamStats, season=season, season_type_all_star="Regular Season",
        measure_type_detailed_defense="Advanced",
    )
    cache.save(base, f"team_stats_base_{season}")
    cache.save(adv, f"team_stats_adv_{season}")


def fetch_games(season: str, season_type: str) -> pd.DataFrame:
    """Game logs for a season (Regular Season or Playoffs)."""
    from nba_api.stats.endpoints import LeagueGameLog

    df = call_endpoint(
        LeagueGameLog, season=season, season_type_all_star=season_type,
        player_or_team_abbreviation="T",
    )
    tag = "regular" if season_type == "Regular Season" else "playoffs"
    cache.save(df, f"games_{tag}_{season}")
    return df


def reconstruct_playoff_series(playoff_games: pd.DataFrame, season: str) -> pd.DataFrame:
    """Collapse playoff game logs into one row per series with a winner.

    LeagueGameLog has two rows per game (one per team).  We group by the pair of
    teams that met, count wins, and emit the series winner.  Series in a season
    are unique by team pair, which is sufficient for our purposes.
    """
    g = playoff_games.copy()
    # Identify wins from the WL column.
    g["is_win"] = (g["WL"] == "W").astype(int)
    # A stable key for the matchup independent of order.
    def pair_key(row):
        a, b = sorted([row["TEAM_ABBREVIATION"], _opponent_abbr(row)])
        return f"{a}_vs_{b}"

    # Opponent abbreviation is embedded in MATCHUP, e.g. "SAS vs. NYK".
    g["OPP_ABBR"] = g["MATCHUP"].str.extract(r"(?:vs\.|@)\s+([A-Z]{3})")
    g["PAIR"] = g.apply(
        lambda r: "_vs_".join(sorted([r["TEAM_ABBREVIATION"], r["OPP_ABBR"]]))
        if pd.notna(r["OPP_ABBR"]) else None,
        axis=1,
    )
    rows = []
    for pair, grp in g.groupby("PAIR"):
        if pair is None:
            continue
        wins = grp.groupby("TEAM_ABBREVIATION")["is_win"].sum()
        if len(wins) != 2:
            continue
        team_a, team_b = wins.index[0], wins.index[1]
        wins_a, wins_b = int(wins.iloc[0]), int(wins.iloc[1])
        if max(wins_a, wins_b) < 4:
            continue  # incomplete / not a best-of-7 we can resolve
        winner = team_a if wins_a > wins_b else team_b
        rows.append({
            "season": season,
            "team_a": team_a, "team_b": team_b,
            "wins_a": wins_a, "wins_b": wins_b,
            "winner": winner,
            "team_a_won": int(winner == team_a),
        })
    return pd.DataFrame(rows)


def _opponent_abbr(row) -> str:
    import re
    m = re.search(r"(?:vs\.|@)\s+([A-Z]{3})", row["MATCHUP"])
    return m.group(1) if m else ""


def fetch_all() -> None:
    """Full fetch: current season stats/games + every training season's playoffs."""
    print(f"Fetching CURRENT season {config.CURRENT_SEASON} ...")
    fetch_team_stats(config.CURRENT_SEASON)
    fetch_games(config.CURRENT_SEASON, "Regular Season")
    try:
        fetch_games(config.CURRENT_SEASON, "Playoffs")
    except Exception as e:  # noqa: BLE001 - playoffs may be incomplete
        print(f"  (current-season playoffs not fully available: {e})")

    all_series = []
    for season in config.TRAIN_SEASONS:
        print(f"Fetching training season {season} ...")
        fetch_team_stats(season)
        playoffs = fetch_games(season, "Playoffs")
        series = reconstruct_playoff_series(playoffs, season)
        all_series.append(series)
        print(f"  -> {len(series)} completed series")

    combined = pd.concat(all_series, ignore_index=True)
    cache.save(combined, "playoff_series")
    print(f"\nDone. {len(combined)} historical playoff series cached.")
