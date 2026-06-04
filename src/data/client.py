"""Thin wrapper around nba_api endpoints with retries and rate-limit politeness.

stats.nba.com is finicky: it rate-limits, occasionally times out, and rejects
requests without browser-like headers.  nba_api already sends sane headers, so
here we mainly add retry/backoff and a small sleep between calls.
"""

from __future__ import annotations

import time
from typing import Callable

import pandas as pd

import config


def call_endpoint(endpoint_cls: Callable, max_retries: int = 4, **kwargs) -> pd.DataFrame:
    """Instantiate an nba_api endpoint and return its first dataframe.

    Parameters
    ----------
    endpoint_cls:
        An ``nba_api.stats.endpoints`` class, e.g. ``LeagueDashTeamStats``.
    kwargs:
        Passed straight through to the endpoint constructor.
    """
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            kwargs.setdefault("timeout", config.REQUEST_TIMEOUT)
            ep = endpoint_cls(**kwargs)
            df = ep.get_data_frames()[0]
            time.sleep(config.REQUEST_SLEEP)  # be polite
            return df
        except Exception as err:  # noqa: BLE001 - network errors vary widely
            last_err = err
            wait = 2 ** attempt
            print(f"  [retry {attempt + 1}/{max_retries}] {endpoint_cls.__name__}: "
                  f"{err} -- waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(
        f"Failed to fetch {endpoint_cls.__name__} after {max_retries} retries. "
        f"Last error: {last_err}"
    )
