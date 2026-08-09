"""Does adding timing-consistency (CV) to the accuracy detector help close
the alpha 0.7-0.9 blind spot from item 2?

Honesty constraint: we have no confirmed cheaters, so we don't actually know
how (or whether) engine assistance changes a player's timing. Two scenarios,
clearly separated:
  A) timing unaffected by cheating (cv_sim = cv_draw, alpha only scales
     accuracy) - the "no unevidenced assumptions" baseline.
  B) illustrative only: assistance compresses timing variability toward more
     mechanically uniform (cv_sim = (0.5 + 0.5*alpha) * cv_draw) - a common
     real-world anti-cheat heuristic (e.g. chess), NOT backed by evidence
     here. Shown to see what it *would* buy us if true.

Detector: Stouffer-combined z of accuracy and CV (both calibrated so "more
negative = more suspicious": low accuracy delta and low CV both flag).
Paired bootstrap draws from a 107-game top-decile sample (small - this is
the timing sample's rating-filtered subset, not the full 6480-game pool
item 2 used for accuracy alone), to preserve whatever real correlation
exists between the two signals (measured at r=-0.11, not significant).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from viz_common import AQUA, BLUE, ORANGE, add_caption, fig_path, strip_spines, style

GAMES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
TIMING_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "timing_sample.parquet")

HORIZON = 60
N_TRIALS = 4000
THRESHOLD = -3.09
ALPHAS = np.round(np.arange(0.0, 1.05, 0.1), 2)
RNG = np.random.default_rng(2)


def load_paired_top_decile_pool() -> pd.DataFrame:
    games = pd.read_parquet(GAMES_PATH)
    games = games[(games["mode"] == "ranked") & (~games["is_bot"]) & (~games["opponent_is_bot"])
                  & (games["settings"] == "finkel")]
    games = games.dropna(subset=["mean_move_delta", "initial_rating"])
    games["decile"] = pd.qcut(games["initial_rating"], 10, duplicates="drop")
    top_bound = sorted(games["decile"].unique())[-1].left

    timing = pd.read_parquet(TIMING_PATH).dropna(subset=["initial_rating", "cv_decision", "mean_move_delta"])
    return timing[timing["initial_rating"] > top_bound]


def simulate(pool: pd.DataFrame, alpha: float, mode: str) -> np.ndarray:
    idx = RNG.integers(0, len(pool), size=(N_TRIALS, HORIZON))
    acc = pool["mean_move_delta"].to_numpy()[idx] * alpha
    n = np.arange(1, HORIZON + 1)
    mu_acc, sigma_acc = pool["mean_move_delta"].mean(), pool["mean_move_delta"].std()
    z_acc = (np.cumsum(acc, axis=1) / n - mu_acc) * np.sqrt(n) / sigma_acc

    if mode == "accuracy_only":
        z = z_acc
    else:
        cv = pool["cv_decision"].to_numpy()[idx]
        if mode == "joint_A_unaffected":
            cv_sim = cv
        elif mode == "joint_B_illustrative":
            cv_sim = cv * (0.5 + 0.5 * alpha)
        else:
            raise ValueError(mode)
        mu_cv, sigma_cv = pool["cv_decision"].mean(), pool["cv_decision"].std()
        z_cv = (np.cumsum(cv_sim, axis=1) / n - mu_cv) * np.sqrt(n) / sigma_cv
        z = (z_acc + z_cv) / np.sqrt(2)

    flagged = z <= THRESHOLD
    first_flag = np.where(flagged.any(axis=1), flagged.argmax(axis=1) + 1, HORIZON + 1)
    return first_flag <= HORIZON  # boolean: flagged within horizon


def main():
    style()
    pool = load_paired_top_decile_pool()
    print(f"paired top-decile pool: n={len(pool)}")

    modes = ["accuracy_only", "joint_A_unaffected", "joint_B_illustrative"]
    power = {m: [] for m in modes}
    for alpha in ALPHAS:
        for m in modes:
            p = simulate(pool, alpha, m).mean()
            power[m].append(p)
        print(f"alpha={alpha:.1f}  " + "  ".join(f"{m}={power[m][-1]:.3f}" for m in modes))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {"accuracy_only": BLUE, "joint_A_unaffected": ORANGE, "joint_B_illustrative": AQUA}
    labels = {
        "accuracy_only": "accuracy only (item 2 detector, same small pool)",
        "joint_A_unaffected": "+ timing, honest: assumes cheating doesn't change timing",
        "joint_B_illustrative": "+ timing, illustrative: assumes assist compresses variability",
    }
    for m in modes:
        ax.plot(ALPHAS, power[m], "o-", color=colors[m], linewidth=2, label=labels[m])
    ax.invert_xaxis()
    ax.set_xlabel("alpha (fraction of natural mistakes kept; 1=legit, 0=always-optimal)")
    ax.set_ylabel(f"P(flagged within {HORIZON} games)")
    ax.set_title("Does adding timing-consistency help detect a partial cheater?", loc="left", fontsize=11)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8.5, loc="center left")
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="same alpha-scaled partial-cheater model as the previous plot, but bootstrapped from "
                     "a smaller paired sample (107 top-decile games with both accuracy and timing-CV "
                     "recorded) so the three curves are directly comparable; blue is accuracy alone; "
                     "orange adds a Stouffer-combined timing-CV score under the assumption cheating "
                     "doesn't change timing at all (cv drawn independent of alpha); aqua adds it under "
                     "an illustrative, NOT evidence-based assumption that engine assistance makes timing "
                     "more mechanically uniform as alpha drops.",
        takeaway="both joint curves underperform accuracy alone at every alpha - e.g. at alpha=0.8, "
                  "accuracy alone catches 55% of cheaters within 60 games, vs. 37% with the illustrative "
                  "timing-affected assumption and 16% with timing left unaffected. Timing-CV is itself a "
                  "much noisier metric than accuracy at this sample size (n=107, CV of the CV values "
                  "themselves ≈1.1), so combining it in dilutes a clean signal with a noisy one rather "
                  "than adding information - even under an assumption that timing IS affected by "
                  "cheating. This is a real negative result, not just the expected 'noise signal hurts' "
                  "case: naively combining signals isn't free, and this particular timing feature/sample "
                  "size doesn't clear the bar to help, though a bigger timing sample or a stronger true "
                  "cheating effect on timing could change that.",
        width=115,
    )
    fig.savefig(fig_path("16_joint_signal_power.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved plot 16 -> ../output")


if __name__ == "__main__":
    main()
