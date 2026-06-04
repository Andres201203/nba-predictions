# 2026 NBA Finals Prediction Model 🏀

Predicts the winner of the **2026 NBA Finals — San Antonio Spurs vs New York
Knicks** using a calibrated machine-learning ensemble trained on ~20 years of
playoff series, combined with a Monte Carlo 7-game series simulator.

- **Data:** [`nba_api`](https://github.com/swar/nba_api) (full-season team
  stats, advanced metrics, game logs, historical playoff results).
- **Model:** XGBoost + logistic regression ensemble (isotonic-calibrated),
  blended with a Monte Carlo simulation of the 2-2-1-1-1 Finals format.
- **Output:** predicted champion, win probability, and the most likely series
  result (e.g. *Spurs in 6 — 4-2*).

## ⚠️ Important: where to run the data fetch

The NBA blocks requests from datacenter / cloud IPs, and `stats.nba.com` is
unreachable from many CI/sandbox networks. **Run step 1 (`1_fetch_data.py`) on
a normal local machine.** It caches everything to `data/raw/`, after which
training and prediction (steps 2 & 3) work anywhere — including environments
with no NBA access.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Fetch + cache NBA data  (RUN LOCALLY — needs stats.nba.com access)
python scripts/1_fetch_data.py

# 2. Train + calibrate the ensemble (prints held-out log-loss / Brier / accuracy)
python scripts/2_train_model.py

# 3. Predict the Finals
python scripts/3_predict_finals.py

# See the output format without any data / model:
python scripts/3_predict_finals.py --demo
```

Predict an arbitrary matchup:

```bash
python scripts/3_predict_finals.py --a SAS --b NYK --home SAS
```

## Configuration

All knobs live in [`config.py`](config.py):

| Setting | Meaning |
|---|---|
| `TEAM_A`, `TEAM_B` | the matchup (default `SAS` vs `NYK`) |
| `HOME_COURT_TEAM` | who hosts Games 1, 2, 5, 7 (default `SAS`) |
| `CURRENT_SEASON` | season the Finals belong to (`2025-26`) |
| `TRAIN_SEASONS` | historical seasons used for training |
| `N_SIMULATIONS` | Monte Carlo trials (default 50,000) |
| `HOME_COURT_LOGIT_BUMP` | per-game home-court advantage |
| `PERGAME_RATING_SLOPE` | net-rating → per-game win-prob sensitivity |

## How it works

1. **Features** ([`src/features/engineer.py`](src/features/engineer.py)) — each
   team's season profile (offensive/defensive/net rating, pace, eFG%, TS%, TOV%,
   rebounding, assist rate, win%, point differential, recent form) is reduced to
   a **differential** (team A − team B), plus head-to-head record and a
   home-court flag.
2. **Training** ([`src/model/train.py`](src/model/train.py)) — historical
   playoff series become labeled rows (`team A won?`), mirrored to remove
   team-order bias. The calibrated XGBoost + logistic ensemble learns
   P(series win). Evaluated with a forward-chaining split (train old seasons,
   test recent).
3. **Simulation** ([`src/model/simulate.py`](src/model/simulate.py)) — the
   net-rating edge maps to a per-game win probability; the series is simulated
   50k times with the home-court bump on the home team's games to get the
   win probability and full series-length distribution.
4. **Blend** ([`src/predict.py`](src/predict.py)) — final series probability is
   the average of the ML and Monte Carlo estimates; the simulation supplies the
   4-0…4-3 breakdown.

## Project layout

```
config.py                 # all settings (matchup, home court, seasons, sim count)
src/data/                 # nba_api fetch + parquet cache
src/features/engineer.py  # feature engineering (differential rows)
src/model/train.py        # calibrated XGBoost + logistic ensemble
src/model/simulate.py     # Monte Carlo 7-game series simulator
src/predict.py            # end-to-end forecast + report
scripts/1_fetch_data.py   # STEP 1 (run locally)
scripts/2_train_model.py  # STEP 2
scripts/3_predict_finals.py  # STEP 3 (--demo available)
tests/                    # pytest unit tests (run anywhere)
```

## Tests

```bash
python -m pytest tests/ -q
```

## Notes & limitations

- **Injuries:** v1 assumes both teams are at full health (per project scope).
  `src/features/engineer.py` keeps an availability hook so a manual injury
  override can be added later without refactoring.
- Predictions are only as current as the cached data — re-run step 1 to refresh.
- This is a statistical model for entertainment/analysis; basketball is noisy
  and upsets happen.
