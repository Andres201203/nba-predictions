"""Plot the series-length distribution from a Monte Carlo simulation result."""

from __future__ import annotations

import os

import config

# Team brand-ish colors for nicer charts.
_TEAM_COLORS = {
    "SAS": "#0b0b0b", "NYK": "#f58426", "BOS": "#007a33", "CLE": "#860038",
}


def plot_series_distribution(sim: dict, team_a: str, team_b: str,
                             team_names: dict, out_path: str,
                             title: str | None = None) -> str:
    """Save a bar chart of P(each team wins in 4/5/6/7) to ``out_path``."""
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    games = ["4-0", "4-1", "4-2", "4-3"]
    x_labels = ["in 4", "in 5", "in 6", "in 7"]
    a_probs = [sim["result_distribution"]["A"][g] for g in games]
    b_probs = [sim["result_distribution"]["B"][g] for g in games]

    import numpy as np
    x = np.arange(len(games))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ca = _TEAM_COLORS.get(team_a, "#1f77b4")
    cb = _TEAM_COLORS.get(team_b, "#ff7f0e")
    bars_a = ax.bar(x - width / 2, [p * 100 for p in a_probs], width,
                    label=f"{team_names.get(team_a, team_a)} ({sum(a_probs):.0%})", color=ca)
    bars_b = ax.bar(x + width / 2, [p * 100 for p in b_probs], width,
                    label=f"{team_names.get(team_b, team_b)} ({sum(b_probs):.0%})", color=cb)

    for bars in (bars_a, bars_b):
        for bar in bars:
            h = bar.get_height()
            if h > 0.3:
                ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Probability (%)")
    ax.set_xlabel("Series outcome")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_title(title or "2026 NBA Finals — series-length distribution")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
