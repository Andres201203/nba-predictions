#!/usr/bin/env python3
"""STEP 1 — Fetch NBA data into the local cache.

RUN THIS ON A MACHINE THAT CAN REACH stats.nba.com (a normal laptop/desktop).
Cloud sandboxes and many datacenters are blocked by the NBA, so this step will
fail there with connection timeouts — that is expected.

    python scripts/1_fetch_data.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.fetch import fetch_all  # noqa: E402

if __name__ == "__main__":
    fetch_all()
