"""Unit tests for the Monte Carlo series simulator and feature wiring.

These run anywhere — no NBA data or trained model required.
    python -m pytest tests/ -q
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.model.simulate import (most_likely_result, net_rating_to_pergame_prob,
                                 simulate_series)


def test_pergame_prob_monotonic_and_centered():
    assert abs(net_rating_to_pergame_prob(0.0) - 0.5) < 1e-9
    assert net_rating_to_pergame_prob(10) > net_rating_to_pergame_prob(0) > \
        net_rating_to_pergame_prob(-10)
    assert 0.0 < net_rating_to_pergame_prob(50) < 1.0


def test_series_probabilities_sum_to_one():
    sim = simulate_series(0.55, team_a_has_home_court=True, n_sims=20_000, seed=1)
    assert abs(sim["p_team_a"] + sim["p_team_b"] - 1.0) < 1e-9
    total = sum(p for d in sim["result_distribution"].values() for p in d.values())
    assert abs(total - 1.0) < 1e-9


def test_stronger_team_more_likely_to_win():
    strong = simulate_series(0.65, team_a_has_home_court=True, n_sims=20_000, seed=2)
    weak = simulate_series(0.40, team_a_has_home_court=False, n_sims=20_000, seed=2)
    assert strong["p_team_a"] > weak["p_team_a"]
    assert strong["p_team_a"] > 0.5


def test_home_court_helps():
    with_hca = simulate_series(0.52, team_a_has_home_court=True, n_sims=30_000, seed=3)
    without_hca = simulate_series(0.52, team_a_has_home_court=False, n_sims=30_000, seed=3)
    assert with_hca["p_team_a"] > without_hca["p_team_a"]


def test_most_likely_result_is_valid_line():
    sim = simulate_series(0.55, team_a_has_home_court=True, n_sims=10_000, seed=4)
    winner, line, prob = most_likely_result(sim)
    assert winner in ("A", "B")
    assert line in ("4-0", "4-1", "4-2", "4-3")
    assert 0.0 < prob <= 1.0


def test_coin_flip_is_balanced():
    sim = simulate_series(0.5, team_a_has_home_court=True, n_sims=40_000, seed=5)
    # Slight edge to A from home court, but should be near even.
    assert 0.5 < sim["p_team_a"] < 0.62
