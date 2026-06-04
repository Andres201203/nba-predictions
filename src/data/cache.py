"""Tiny parquet-based cache so data is fetched once and reused everywhere.

The NBA blocks datacenter IPs (and some networks block stats.nba.com), so the
fetch step is meant to be run on a normal machine.  Everything downstream
(feature building, training, prediction) reads from this cache and therefore
works anywhere, including environments with no NBA access.
"""

from __future__ import annotations

import os

import pandas as pd

import config


def _path(name: str) -> str:
    os.makedirs(config.DATA_RAW_DIR, exist_ok=True)
    return os.path.join(config.DATA_RAW_DIR, f"{name}.parquet")


def save(df: pd.DataFrame, name: str) -> str:
    """Persist a dataframe to the raw cache and return its path."""
    path = _path(name)
    df.to_parquet(path, index=False)
    return path


def load(name: str) -> pd.DataFrame:
    """Load a cached dataframe, raising a helpful error if it is missing."""
    path = _path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cached data '{name}' not found at {path}.\n"
            f"Run `python scripts/1_fetch_data.py` on a machine that can reach "
            f"stats.nba.com to populate the cache first."
        )
    return pd.read_parquet(path)


def exists(name: str) -> bool:
    return os.path.exists(_path(name))
