"""Does adding quantization_tightness to the accuracy detector close the
alpha 0.7-0.9 blind spot from item 2? Same structure as item 4 (which used
CV and failed) but with the much stronger, now real-bot-validated signal.

Two honesty-separated timing scenarios (accuracy alpha and timing automation
are logically separate axes - a cheater could manually click engine-
suggested moves [human timing] or run a scripted interface regardless of how
"human" the move choices are made to look [bot timing]):
  - "manual": cheater's timing stays drawn from the real human distribution
    regardless of alpha (negative control, matches item 4's honest scenario).
  - "scripted": cheater's timing is drawn from N(0.294, 0.096), the
    empirical mean/std of our eight real confirmed bots (0.170, 0.191,
    0.266, 0.373, 0.470, 0.322, 0.275, 0.288) - the spread keeps growing as
    more real examples come in (n=4 gave 0.209/0.050; n=8 gives 0.294/0.096
    - almost double). Real, not guessed, but clearly not converged yet.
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
RNG = np.random.default_rng(3)

BOT_TIGHTNESS_MEAN = 0.294  # empirical mean of 8 real confirmed bots
BOT_TIGHTNESS_STD = 0.096  # empirical sample std (ddof=1) of those 8 - still growing as n grows, not converged


def load_paired_top_decile_pool() -> pd.DataFrame:
    games = pd.read_parquet(GAMES_PATH)
    games = games[(games["mode"] == "ranked") & (~games["is_bot"]) & (~games["opponent_is_bot"])
                  & (games["settings"] == "finkel")]
    games = games.dropna(subset=["mean_move_delta", "initial_rating"])
    games["decile"] = pd.qcut(games["initial_rating"], 10, duplicates="drop")
    top_bound = sorted(games["decile"].unique())[-1].left

    timing = pd.read_parquet(TIMING_PATH).dropna(subset=["initial_rating", "quant_tightness", "mean_move_delta"])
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
        if mode == "manual":
            tight = pool["quant_tightness"].to_numpy()[idx]
        elif mode == "scripted":
            tight = RNG.normal(BOT_TIGHTNESS_MEAN, BOT_TIGHTNESS_STD, size=(N_TRIALS, HORIZON))
        else:
            raise ValueError(mode)
        mu_t, sigma_t = pool["quant_tightness"].mean(), pool["quant_tightness"].std()
        z_t = (np.cumsum(tight, axis=1) / n - mu_t) * np.sqrt(n) / sigma_t
        z = (z_acc + z_t) / np.sqrt(2)

    flagged = z <= THRESHOLD
    first_flag = np.where(flagged.any(axis=1), flagged.argmax(axis=1) + 1, HORIZON + 1)
    return first_flag <= HORIZON


def main():
    style()
    pool = load_paired_top_decile_pool()
    print(f"paired top-decile pool: n={len(pool)}")
    print(f"human quant_tightness in pool: mu={pool['quant_tightness'].mean():.3f} sigma={pool['quant_tightness'].std():.3f}")

    modes = ["accuracy_only", "manual", "scripted"]
    power = {m: [] for m in modes}
    for alpha in ALPHAS:
        for m in modes:
            p = simulate(pool, alpha, m).mean()
            power[m].append(p)
        print(f"alpha={alpha:.1f}  " + "  ".join(f"{m}={power[m][-1]:.3f}" for m in modes))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {"accuracy_only": BLUE, "manual": ORANGE, "scripted": AQUA}
    labels = {
        "accuracy_only": "accuracy only (item 2 detector)",
        "manual": "+ quantization, manual timing (honest: unaffected by cheating)",
        "scripted": "+ quantization, scripted timing (anchored on 8 real confirmed bots)",
    }
    for m in modes:
        ax.plot(ALPHAS, power[m], "o-", color=colors[m], linewidth=2, label=labels[m])
    ax.invert_xaxis()
    ax.set_xlabel("alpha (fraction of natural mistakes kept; 1=legit, 0=always-optimal)")
    ax.set_ylabel(f"P(flagged within {HORIZON} games)")
    ax.set_title("Does quantization-tightness close the partial-cheater blind spot?", loc="left", fontsize=11)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8.5, loc="center left")
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="same alpha-scaled accuracy model and paired top-decile bootstrap pool as the CV "
                     "version of this test; blue is accuracy alone; orange adds quantization-tightness "
                     "assuming a cheater's timing stays human (manual move entry, e.g. clicking an "
                     "assistant's suggestion) regardless of alpha; aqua adds it assuming the interface "
                     "itself stays scripted/automated, drawn from a distribution with the empirical "
                     "mean/std of eight real confirmed bots' tightness (mean=0.294, std=0.096 - up from "
                     "n=4's 0.250/0.092, still widening), independent of how conservatively the "
                     "automation picks moves.",
        takeaway="if timing stays human (orange), quantization doesn't help - consistent with the CV "
                  "result, timing that isn't actually affected by the cheat can't be used to detect it. "
                  "If the interface stays scripted regardless of move choice (aqua), detection is still "
                  "essentially instant across most of the alpha range - but this conclusion is softer "
                  "than it was at n=4: the loosest of the 8 real bots (z=-2.3 on a single game) would NOT "
                  "individually clear this -3.09 threshold on tightness alone, needing 2 games rather than "
                  "1. The core practical implication still holds - a cheater's vulnerability is mostly "
                  "about whether their input method is automated, not how conservatively it picks moves - "
                  "but 'essentially instant' should read as 'within a handful of games,' not 'day one,' "
                  "as the confirmed-bot sample grows toward the human boundary.",
        width=115,
    )
    fig.savefig(fig_path("19_joint_quantization_power.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved plot 19 -> ../output")


if __name__ == "__main__":
    main()
