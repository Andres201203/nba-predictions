"""Central configuration for the 2026 NBA Finals prediction model.

Everything that you might want to tweak (the matchup, who has home court, how
many seasons to train on, how many Monte Carlo simulations to run) lives here.
"""

from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# --------------------------------------------------------------------------
# The matchup to predict
# --------------------------------------------------------------------------
# Team tri-codes as used by nba_api (e.g. SAS, NYK, BOS, LAL ...).
CURRENT_SEASON = "2025-26"          # season the Finals belong to

TEAM_A = "SAS"                       # San Antonio Spurs (West)
TEAM_B = "NYK"                       # New York Knicks (East)

# Who owns home-court advantage in the series.  The NBA Finals use the
# 2-2-1-1-1 format, so the home team plays Games 1, 2, 5 and 7.
# Set to TEAM_A or TEAM_B (per user: the Spurs hold home court).
HOME_COURT_TEAM = TEAM_A

# --------------------------------------------------------------------------
# Training data window
# --------------------------------------------------------------------------
# Historical seasons used to learn "what stat profile wins a playoff series".
# Format matches nba_api: "YYYY-YY".
def _season_range(start_year: int, end_year: int) -> list[str]:
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(start_year, end_year + 1)]


# 2005-06 through 2024-25 -> ~20 seasons of playoff series.
TRAIN_SEASONS = _season_range(2005, 2024)

# --------------------------------------------------------------------------
# Modeling / simulation settings
# --------------------------------------------------------------------------
N_SIMULATIONS = 50_000               # Monte Carlo trials for the 7-game series
RANDOM_SEED = 26

# Home-court bump applied to the single-game win probability (logit space).
# Empirically NBA home teams win ~ +0.06 over a coin flip baseline.
HOME_COURT_LOGIT_BUMP = 0.40

# How strongly net-rating differential maps to a single-game win probability.
# Fitted/anchored so a +10 net-rating edge ~ 75% per-game win prob.
PERGAME_RATING_SLOPE = 0.115

# Recent-form window (number of most recent games) for momentum features.
RECENT_FORM_GAMES = 15

# nba_api politeness: seconds to sleep between calls to avoid rate limiting.
REQUEST_SLEEP = 0.6
REQUEST_TIMEOUT = 30
