"""Calibrate a sequential, timing-only quantization detector.

The earlier Stouffer detector answered a useful research question, but is not
the right operational rule when accuracy is neutral: equal-weight fusion
dilutes a strong timing signal.  This script keeps quantization as its own
channel and calibrates the *maximum* evidence over games 1..10 by bootstrap.
That gives the whole monitoring window a 0.1% false-positive rate, rather
than incorrectly treating ten repeated one-game tests as independent.

The eight self-confirmed bots are used only as an empirical stress
distribution for power.  They are different configurations, so the result is
not a claim about the stability of one particular bot implementation.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from viz_common import AQUA, BLUE, RED, add_caption, fig_path, strip_spines, style

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TIMING_PATH = os.path.join(DATA_DIR, "timing_baseline_expanded.parquet")
HORIZON = 10
N_NULL = 300_000
N_BOT = 100_000
ALPHA = 0.001
RNG = np.random.default_rng(14)

# One timing score from each self-confirmed run. Kept explicit because these
# games are not part of the human timing parquet baseline.
BOT_TIGHTNESS = np.array([0.170, 0.191, 0.266, 0.373, 0.470, 0.322, 0.275, 0.288,
                          0.549, 0.446, 0.461, 0.492])


def sequential_evidence(draws: np.ndarray, human_mean: float, human_sd: float) -> np.ndarray:
    """Return the strongest lower-tail standardized mean through each game."""
    n = np.arange(1, draws.shape[1] + 1)
    z_low = (human_mean - np.cumsum(draws, axis=1) / n) * np.sqrt(n) / human_sd
    return np.maximum.accumulate(z_low, axis=1)


def main():
    style()
    if not os.path.exists(TIMING_PATH):
        raise FileNotFoundError(
            "Expanded timing baseline missing. Run expand_timing_baseline.py first."
        )
    human = pd.read_parquet(TIMING_PATH).dropna(subset=["quant_tightness"])["quant_tightness"].to_numpy()
    human_mean, human_sd = human.mean(), human.std(ddof=1)

    # The threshold is on the max statistic, so it controls false positives
    # across all ten looks, not merely at an individual game count.
    null_draws = RNG.choice(human, size=(N_NULL, HORIZON), replace=True)
    null_max = sequential_evidence(null_draws, human_mean, human_sd)[:, -1]
    threshold = np.quantile(null_max, 1 - ALPHA, method="higher")
    observed_fpr = (null_max >= threshold).mean()

    bot_draws = RNG.choice(BOT_TIGHTNESS, size=(N_BOT, HORIZON), replace=True)
    bot_evidence = sequential_evidence(bot_draws, human_mean, human_sd)
    power = (bot_evidence >= threshold).mean(axis=0)
    first_flag = np.where((bot_evidence >= threshold).any(axis=1),
                          (bot_evidence >= threshold).argmax(axis=1) + 1, HORIZON + 1)

    print(f"human baseline: n={len(human)} mean={human_mean:.3f} sd={human_sd:.3f}")
    print(f"sequential threshold: max lower-tail z >= {threshold:.3f}")
    print(f"bootstrap family-wise false-positive rate through {HORIZON} games: {observed_fpr:.4%}")
    print("empirical-bot power by game:", ", ".join(f"{i}={p:.1%}" for i, p in enumerate(power, start=1)))
    print(f"empirical-bot median games-to-flag (flagged trials only): {np.median(first_flag[first_flag <= HORIZON]):.0f}")

    # A fixed repeated score is deliberately a transparent sensitivity check,
    # not an estimate of any bot's run-to-run variance.
    repeated = np.repeat(BOT_TIGHTNESS[:, None], HORIZON, axis=1)
    repeated_evidence = sequential_evidence(repeated, human_mean, human_sd)
    games_to_flag = np.where((repeated_evidence >= threshold).any(axis=1),
                             (repeated_evidence >= threshold).argmax(axis=1) + 1, HORIZON + 1)
    print("fixed-score sensitivity:", ", ".join(
        f"bot{i}={n if n <= HORIZON else 'not by 10'}" for i, n in enumerate(games_to_flag, start=1)))

    games = np.arange(1, HORIZON + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))

    ax = axes[0]
    ax.plot(games, power, "o-", color=AQUA, linewidth=2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("completed games monitored")
    ax.set_ylabel("P(flagged by this game)")
    ax.set_title("Detection power from empirical bot timing scores", loc="left", fontsize=11)
    strip_spines(ax)

    ax = axes[1]
    order = np.argsort(BOT_TIGHTNESS)
    labels = [f"bot {i + 1}" for i in order]
    colors = [RED if n <= HORIZON else BLUE for n in games_to_flag[order]]
    values = np.minimum(games_to_flag[order], HORIZON + 0.5)
    ax.barh(labels, values, color=colors)
    for y, n in enumerate(games_to_flag[order]):
        ax.text(min(n, HORIZON) + 0.18, y, str(n) if n <= HORIZON else ">10", va="center", fontsize=8)
    ax.set_xlim(0, HORIZON + 1.4)
    ax.set_xlabel("games to flag if this exact score repeated")
    ax.set_title("Sensitivity to each confirmed bot score", loc="left", fontsize=11)
    strip_spines(ax)

    fig.suptitle("Sequential account-level detector using timing quantization only", fontsize=12, y=1.03)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read=f"the detector standardizes each game's quantization tightness against {len(human):,} human "
                    f"player-games, tracks the most extreme running mean through ten games, and flags only when "
                    f"that maximum exceeds a bootstrap-calibrated threshold (overall alpha={ALPHA:.3f}); the left "
                    "panel samples independently from the eight observed bot timing scores, while the right panel "
                    "shows a deliberately simple fixed-score sensitivity check for each individual run.",
        takeaway=f"sequential calibration keeps repeated monitoring honest: the bootstrap false-positive rate through "
                 f"ten games is {observed_fpr:.3%}, not ten times a one-game rate. Unlike equal-weight Stouffer fusion, "
                 "this timing-only channel never weakens when accuracy is human-plausible. Its empirical power is strong "
                 "for the observed scripted runs, but it applies only to automation that retains their timing fingerprint; "
                 "a human-paced assistant remains outside this detector's scope.",
        width=115,
    )
    fig.savefig(fig_path("23_sequential_quantization_detector.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved plot 23 -> ../output")


if __name__ == "__main__":
    main()
