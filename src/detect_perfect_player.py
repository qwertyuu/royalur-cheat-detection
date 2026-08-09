"""Power test: how many games to flag a move_delta=0 'perfect player' bot,
rating-conditioned, vs. the false-positive rate on real top players.

mean_move_delta is already "deviation from the site's solved-optimal move",
so a bot using the solved table plays move_delta=0 every turn -> 0 every
game. No need to simulate a solver; just test detection power against that.

Detector: one-sample z-test per rating decile. mu_d/sigma_d = real
population mean/std of mean_move_delta within that decile (game level).
After n games, z_n = (observed_mean - mu_d) * sqrt(n) / sigma_d.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from viz_common import AQUA, BLUE, INK_MUTED, RED, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
N_GAMES_MAX = 60
N_BOOTSTRAP = 5000
RNG = np.random.default_rng(0)


def load_finkel() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df = df[(df["mode"] == "ranked") & (~df["is_bot"]) & (~df["opponent_is_bot"]) & (df["settings"] == "finkel")]
    return df.dropna(subset=["mean_move_delta", "initial_rating"])


def decile_stats(df: pd.DataFrame, n_deciles: int = 10) -> pd.DataFrame:
    d = df.copy()
    d["decile"] = pd.qcut(d["initial_rating"], n_deciles, duplicates="drop")
    return d


def bot_z_curve(mu: float, sigma: float, n_max: int) -> np.ndarray:
    n = np.arange(1, n_max + 1)
    return (0.0 - mu) * np.sqrt(n) / sigma


def legit_player_z_quantiles(pool: np.ndarray, mu: float, sigma: float, n_max: int,
                              n_bootstrap: int = N_BOOTSTRAP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """bootstrap real games (with replacement) to get the z-trajectory distribution
    of an actual (non-cheating) player at this rating, for n=1..n_max games."""
    draws = RNG.choice(pool, size=(n_bootstrap, n_max), replace=True)
    cum_mean = np.cumsum(draws, axis=1) / np.arange(1, n_max + 1)
    n = np.arange(1, n_max + 1)
    z = (cum_mean - mu) * np.sqrt(n) / sigma
    return np.percentile(z, 1, axis=0), np.percentile(z, 50, axis=0), np.percentile(z, 99, axis=0)


def games_to_detect(z_curve: np.ndarray, threshold: float) -> int | None:
    hit = np.where(z_curve <= threshold)[0]
    return int(hit[0] + 1) if len(hit) else None


def main():
    style()
    df = decile_stats(load_finkel())
    deciles = sorted(df["decile"].unique())

    THRESHOLD = -3.09  # one-tailed p=0.001

    print(f"{'decile mid':>12s} {'mu':>8s} {'sigma':>8s} {'n_games to flag bot (z<=-3.09)':>32s}")
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = [BLUE, AQUA, RED]
    picks = [deciles[0], deciles[len(deciles) // 2], deciles[-1]]
    labels = ["bottom decile", "middle decile", "top decile"]

    for (dec, label, color) in zip(picks, labels, colors):
        g = df[df["decile"] == dec]
        mu, sigma = g["mean_move_delta"].mean(), g["mean_move_delta"].std()
        mid = g["initial_rating"].mean()
        z_bot = bot_z_curve(mu, sigma, N_GAMES_MAX)
        n_flag = games_to_detect(z_bot, THRESHOLD)
        print(f"{mid:12.0f} {mu:8.3f} {sigma:8.3f} {str(n_flag):>32s}")

        lo, med, hi = legit_player_z_quantiles(g["mean_move_delta"].to_numpy(), mu, sigma, N_GAMES_MAX)
        n = np.arange(1, N_GAMES_MAX + 1)
        ax.plot(n, z_bot, color=color, linewidth=2, label=f"{label} (rating≈{mid:.0f}): perfect-player bot")
        ax.fill_between(n, lo, hi, color=color, alpha=0.12, linewidth=0)
        ax.plot(n, med, color=color, linewidth=1, linestyle=":", alpha=0.6)

    ax.axhline(THRESHOLD, color=INK_MUTED, linewidth=1.2, linestyle="--")
    ax.text(N_GAMES_MAX, THRESHOLD, "  flag threshold (p=0.001)", va="center", fontsize=8, color=INK_MUTED)
    ax.set_xlabel("games observed")
    ax.set_ylabel("cumulative z-score of mean move delta vs. rating-decile baseline")
    ax.set_title("Cumulative detection z-score: perfect-play bot vs. real players, by rating decile",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="solid lines are a simulated bot that always plays the solved-optimal move "
                     "(move_delta=0 every game); shaded bands are the 1st-99th percentile range of "
                     "real players' own cumulative z-score trajectories, bootstrapped by resampling "
                     "actual recorded games with replacement (dotted line = median); z is a one-sample "
                     "z-test of the running average against that rating decile's real population "
                     "mean/std; the dashed line is a p=0.001 one-tailed flag threshold.",
        takeaway="the bot's z-score crosses the flag threshold within single-digit games at every "
                  "rating level and keeps falling, while real players' bootstrapped trajectories stay "
                  "within the shaded band near 0 - a rating-conditioned z-test on mean_move_delta alone "
                  "would catch an always-optimal bot almost immediately, with a low false-positive rate "
                  "against legitimate players of the same skill.",
        width=110,
    )
    fig.savefig(fig_path("12_perfect_player_detection.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved plot 12 -> ../output")


if __name__ == "__main__":
    main()
