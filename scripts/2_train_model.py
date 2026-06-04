#!/usr/bin/env python3
"""STEP 2 — Train and save the calibrated ensemble.

Requires the cache from step 1.  Works in any environment once the cache exists.

    python scripts/2_train_model.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.train import train_and_save  # noqa: E402

if __name__ == "__main__":
    train_and_save()
