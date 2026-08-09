"""Quantization-tightness: how cleanly a player's per-move decision times
cluster on exact multiples of a fixed base interval (polling-tick behavior),
vs. real human continuous response-time variability.

Validated against three real, self-confirmed bot games:
  - royalur.net/game/27h7tjow (API id 6z7257126u1c7bvw) - "first available
    move, as fast as possible" heuristic, no timing camouflage.
  - royalur.net/game/75ziy1pq (API id o4fbiioeukbt21bb) - always plays the
    solved-optimal move (mean_move_delta=0.0 exactly), live game vs. the
    built-in "Panda" bot.
  - API id 0cm1sr2sxgeebli4 - a third run, mean_move_delta=0.903.
  - API id roanhawokz4m59ak (royalur.net/game/lwky87qz) - a fourth, "more
    subtle" run: mean_move_delta=0.175 (human-plausible, would NOT be
    flagged on accuracy alone), quant_tightness=0.372-0.374 (still a large
    outlier, z=-5.9, but far softer than the first three and actually above
    the loosest real human observed in the 1,077-row sample).
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

from viz_common import BLUE, INK_MUTED, RED, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "timing_baseline_expanded.parquet")

BOTS = [
    {"label": "bot #1: first-available-move (27h7tjow)", "move_delta": 1.1136, "tightness": 0.170},
    {"label": "bot #2: always-optimal (75ziy1pq)", "move_delta": 0.0, "tightness": 0.191},
    {"label": "bot #3 (0cm1sr2sxgeebli4)", "move_delta": 0.9026, "tightness": 0.266},
    {"label": "bot #4, subtle (roanhawokz4m59ak)", "move_delta": 0.1749, "tightness": 0.373},
    {"label": "bot #5, subtlest yet, new acct (0qkyuxx8)", "move_delta": 0.0920, "tightness": 0.470},
    {"label": "bot #6 (3156vfci)", "move_delta": 0.1637, "tightness": 0.322},
    {"label": "bot #7 (t58p8pii)", "move_delta": 0.2564, "tightness": 0.275},
    {"label": "bot #8 (jvkx8kpi)", "move_delta": 0.1274, "tightness": 0.288},
    {"label": "bot #9 (3jctbktp)", "move_delta": 0.0832, "tightness": 0.549},
    {"label": "bot #10 (vsj05gey)", "move_delta": 0.0589, "tightness": 0.446},
    {"label": "bot #11 (t0i9owq1)", "move_delta": 0.0673, "tightness": 0.461},
    {"label": "bot #12 (6ex6jmuz)", "move_delta": 0.0881, "tightness": 0.492},
]


def plot_tightness_histogram(df: pd.DataFrame):
    mu, sigma = df["quant_tightness"].mean(), df["quant_tightness"].std()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.hist(df["quant_tightness"], bins=50, color=BLUE, alpha=0.85)
    ymax = ax.get_ylim()[1]
    for bot in BOTS:
        z = (bot["tightness"] - mu) / sigma
        ax.axvline(bot["tightness"], color=RED, linewidth=1.6, alpha=0.75, ymax=0.92)
        print(f"{bot['label']}: tightness={bot['tightness']:.3f} z={z:.1f}")
    ax.text(0.155, ymax * 0.97, "12 confirmed bots\n(red lines, 0.170-0.549)", color=RED, fontsize=9, va="top")
    ax.set_xlabel("quantization tightness (residual std / half-period, best-fit 300-1500ms)")
    ax.set_ylabel("player-game count")
    ax.set_title("Response-time quantization: real players vs. twelve confirmed bots", loc="left", fontsize=11)
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="for each player-game, fit their per-move decision times to the best integer-"
                     "multiple base period between 300-1500ms, then measure how tightly the times "
                     "cluster on those exact multiples (near 0 = suspiciously clock-like/scripted, "
                     "near 0.5+ = continuous, unstructured timing typical of human reaction/thinking); "
                     "the histogram is the expanded human timing baseline, the twelve red lines are twelve separate "
                     "real, self-confirmed bot runs across two accounts.",
        takeaway="the four newest bots push the observed timing range into and beyond the human cloud: "
                  "one scores 0.549, fully human-plausible on this feature. Quantization remains a strong "
                  "signal for some scripted interfaces, but is not a universal bot fingerprint. Treat any "
                  "single-example claim about where bots land as provisional.",
        width=112,
    )
    fig.savefig(fig_path("17_quantization_tightness.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_joint_view(df: pd.DataFrame):
    d = df.dropna(subset=["mean_move_delta", "quant_tightness"])
    d = d[d["mean_move_delta"] < 2.0]  # a couple of extreme real-player outliers dwarf the plot otherwise

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.scatter(d["mean_move_delta"], d["quant_tightness"], s=14, alpha=0.35, color=BLUE, label="real players")
    for i, bot in enumerate(BOTS, start=1):
        ax.scatter([bot["move_delta"]], [bot["tightness"]], s=130, color=RED, marker="X", zorder=5,
                   edgecolor="white", linewidth=1)
        ax.annotate(str(i), (bot["move_delta"], bot["tightness"]), textcoords="offset points",
                    xytext=(7, 6), fontsize=9, color=RED, fontweight="bold")
    ax.set_xlabel("mean move delta (accuracy loss - 0 = always optimal)")
    ax.set_ylabel("quantization tightness (0 = clock-like, 0.5+ = human-like)")
    ax.set_title("Your twelve games against the real-player background, both signals at once", loc="left", fontsize=11)
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each blue dot is one real player-game from the 1,077-row sample, plotted by "
                     "accuracy (x) and timing-quantization tightness (y); the eight numbered red X marks "
                     "are your twelve confirmed bot games, numbered in discovery order.",
        takeaway="most bots sit far below the entire real-player cloud on the y-axis regardless of x. "
                  "#4 and #5 are the most interesting points - their x-position lands inside or near the "
                  "real-player cloud, indistinguishable from a strong human on accuracy alone, while "
                  "their y-position still sits below or at the edge of the cloud. #5 in particular is the "
                  "closest any confirmed bot has come to the human region on both axes at once - this is "
                  "the clearest case yet for why the joint detector matters, and also the clearest case "
                  "for why it isn't a permanently solved problem.",
        width=112,
    )
    fig.savefig(fig_path("18_your_games_vs_background.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    df = pd.read_parquet(DATA_PATH)
    tdf = df.dropna(subset=["quant_tightness"])
    print(f"n = {len(tdf)}")
    mu, sigma = tdf["quant_tightness"].mean(), tdf["quant_tightness"].std()
    print(f"human mu={mu:.3f} sigma={sigma:.3f} min={tdf['quant_tightness'].min():.3f}")

    plot_tightness_histogram(tdf)
    plot_joint_view(df)
    print("saved plots 17-18 -> ../output")


if __name__ == "__main__":
    main()
