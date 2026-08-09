"""How much can a smarter cheater get away with?

The always-optimal bot (plot 12) is a strawman - it gets caught in single
digits of games and even produces suspicious exact-0.000 game averages on
its own. A realistic cheater dials assistance down to blend in. Model:

    cheater_game = alpha * (bootstrapped real per-game move_delta)

alpha=1 -> indistinguishable from a real player (the false-positive check).
alpha=0 -> the plot-12 always-optimal bot. 0<alpha<1 -> partial assist that
proportionally shrinks mistakes every game (no telltale exact zeros).

Same rating-decile z-test detector as plot 12, calibrated on the real
(alpha=1) population's mu/sigma. Monte Carlo over a grid of alpha to get:
  - detection power by a fixed horizon (60 games)
  - median games-to-flag, among trials that do get flagged
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from viz_common import BLUE, INK_MUTED, RED, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
HORIZON = 60
N_TRIALS = 3000
THRESHOLD = -3.09  # p=0.001 one-tailed
ALPHAS = np.round(np.arange(0.0, 1.05, 0.1), 2)
RNG = np.random.default_rng(1)


def load_top_decile() -> tuple[np.ndarray, float, float]:
    df = pd.read_parquet(DATA_PATH)
    df = df[(df["mode"] == "ranked") & (~df["is_bot"]) & (~df["opponent_is_bot"]) & (df["settings"] == "finkel")]
    df = df.dropna(subset=["mean_move_delta", "initial_rating"])
    df["decile"] = pd.qcut(df["initial_rating"], 10, duplicates="drop")
    top = df[df["decile"] == sorted(df["decile"].unique())[-1]]
    pool = top["mean_move_delta"].to_numpy()
    return pool, pool.mean(), pool.std()


def simulate(pool: np.ndarray, mu: float, sigma: float, alpha: float) -> np.ndarray:
    """returns array of shape (N_TRIALS,): games-to-detect, or HORIZON+1 if never flagged by HORIZON"""
    draws = RNG.choice(pool, size=(N_TRIALS, HORIZON), replace=True) * alpha
    n = np.arange(1, HORIZON + 1)
    z = (np.cumsum(draws, axis=1) / n - mu) * np.sqrt(n) / sigma
    flagged = z <= THRESHOLD
    first_flag = np.where(flagged.any(axis=1), flagged.argmax(axis=1) + 1, HORIZON + 1)
    return first_flag


def main():
    style()
    pool, mu, sigma = load_top_decile()
    print(f"top decile: mu={mu:.3f} sigma={sigma:.3f} n_pool={len(pool)}")

    power, median_when_flagged = [], []
    for alpha in ALPHAS:
        detect_n = simulate(pool, mu, sigma, alpha)
        flagged = detect_n <= HORIZON
        p = flagged.mean()
        med = np.median(detect_n[flagged]) if flagged.any() else np.nan
        power.append(p)
        median_when_flagged.append(med)
        print(f"alpha={alpha:.1f}  detection power (by {HORIZON} games)={p:.3f}  "
              f"median games-to-flag if flagged={med}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    ax.plot(ALPHAS, power, "o-", color=BLUE, linewidth=2)
    ax.set_xlabel("alpha (fraction of natural mistakes kept; 1=legit, 0=always-optimal)")
    ax.set_ylabel(f"P(flagged within {HORIZON} games)")
    ax.set_title("Detection power vs. cheat intensity", loc="left", fontsize=11)
    ax.set_ylim(-0.02, 1.02)
    ax.invert_xaxis()
    strip_spines(ax)

    ax = axes[1]
    ax.plot(ALPHAS, median_when_flagged, "o-", color=RED, linewidth=2)
    ax.set_xlabel("alpha (fraction of natural mistakes kept; 1=legit, 0=always-optimal)")
    ax.set_ylabel("median games-to-flag (when flagged)")
    ax.set_title("Speed of detection, given it happens", loc="left", fontsize=11)
    ax.invert_xaxis()
    strip_spines(ax)

    fig.suptitle("Rating-conditioned z-test power against a partial (alpha-scaled) cheater", fontsize=12, y=1.03)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="a simulated cheater's per-game move delta is alpha times a real player's "
                     "bootstrapped game (alpha=1 is an unmodified real player, i.e. the false-positive "
                     "check; alpha=0 is the always-optimal bot from the previous plot); both panels sweep "
                     "alpha from 1 down to 0 (note the reversed x-axis - cheating gets stronger moving "
                     "right); left panel is the fraction of 3,000 simulated cheaters flagged by a "
                     "rating-conditioned z-test within 60 games; right panel is the median games-to-flag "
                     "among only the ones that got flagged.",
        takeaway="detection power stays near 0 until roughly alpha≈0.7 (cutting mistakes by about 30%), "
                  "then rises quickly - a cheater who trims mistakes lightly is statistically "
                  "indistinguishable from a strong human on accuracy alone within a normal number of "
                  "games, while heavier assistance (alpha below ~0.5) is caught reliably and fast. "
                  "This is the real threat model: a stealthy partial cheater beats this single-signal "
                  "detector; catching one needs additional signals (timing, move-choice patterns) "
                  "layered on top of accuracy.",
        width=115,
    )
    fig.savefig(fig_path("13_partial_cheater_power.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved plot 13 -> ../output")


if __name__ == "__main__":
    main()
