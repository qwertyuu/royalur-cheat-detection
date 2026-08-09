"""What actually characterizes early / mid / end game? Companion to
extract_phase_data.py. "Phase" = tercile of rel_position (normalized
turn-event index within the game, 0=first turn, 1=last turn) - justified by
plot 21, which shows this lines up with a genuine deployment -> contact ->
race-to-the-end structure in piece occupancy, not an arbitrary cut.

Plots 21-23:
  21 - pieces-on-board vs normalized game time (defines the phases)
  22 - forced-pass (mobility) rate and capture rate by phase x variant
  23 - rosette bonus-turn rate by phase, and decision time by phase x rating
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from viz_common import AQUA, BLUE, CATEGORICAL, ORANGE, RED, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "phase_moves.parquet")
PHASE_ORDER = ["early", "mid", "late"]
VARIANT_ORDER = ["finkel", "blitz", "masters3d"]
VARIANT_COLORS = dict(zip(VARIANT_ORDER, CATEGORICAL))


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df["phase"] = pd.cut(df["rel_position"], bins=[-0.001, 1 / 3, 2 / 3, 1.0], labels=PHASE_ORDER)
    return df


def plot_occupancy_curve(df: pd.DataFrame):
    d = df.copy()
    d["bin"] = pd.cut(d["rel_position"], bins=20, labels=False)
    occ = d.groupby(["settings", "bin"])["pieces_on_board_total"].mean().unstack(0)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = (occ.index + 0.5) / 20
    for variant in VARIANT_ORDER:
        ax.plot(x, occ[variant], color=VARIANT_COLORS[variant], linewidth=2.4, label=variant, marker="o", markersize=3)
    for edge in (1 / 3, 2 / 3):
        ax.axvline(edge, color="#c8c6bd", linewidth=1, linestyle="--", zorder=0)
    top = ax.get_ylim()[1]
    ax.text(1 / 6, top, "early", ha="center", va="top", fontsize=9, color="#898781")
    ax.text(0.5, top, "mid", ha="center", va="top", fontsize=9, color="#898781")
    ax.text(5 / 6, top, "late", ha="center", va="top", fontsize=9, color="#898781")
    ax.set_xlabel("normalized game time (0 = first turn, 1 = last turn)")
    ax.set_ylabel("mean pieces on board (both sides combined)")
    ax.set_title("Pieces on the board across normalized game time", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    strip_spines(ax)
    fig.tight_layout()

    peak_bin = {v: occ[v].idxmax() / 20 for v in VARIANT_ORDER}
    add_caption(
        fig,
        how_to_read="each line averages, across a sampled game-time bin (600 games stratified by rating "
                    "x variant, 580 with usable move records), the combined count of pieces both players "
                    "currently have on the board (entered but neither borne off nor sent home) - a direct, "
                    "rule-derived measure of board occupancy, not a modeling choice.",
        takeaway=f"every variant traces the same deploy -> contest -> race hump: occupancy rises sharply "
                  f"as pieces enter (roughly the first third), plateaus near its peak while both sides "
                  f"maneuver with most pieces live (peak around t={peak_bin['finkel']:.2f} for finkel, "
                  f"{peak_bin['blitz']:.2f} for blitz, {peak_bin['masters3d']:.2f} for masters3d), then "
                  f"falls as pieces bear off toward the end - which is exactly the early/mid/late tercile "
                  f"split used in the rest of this analysis.",
        width=112,
    )
    fig.savefig(fig_path("21_pieces_on_board_by_phase.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_mobility_and_contact(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    fp = df.groupby(["settings", "phase"], observed=True).apply(
        lambda g: (g["move_type"] == "forced_pass").mean(), include_groups=False).unstack(0)
    fp = fp.reindex(PHASE_ORDER)
    x = np.arange(len(PHASE_ORDER))
    width = 0.25
    for i, variant in enumerate(VARIANT_ORDER):
        ax.bar(x + (i - 1) * width, fp[variant] * 100, width, color=VARIANT_COLORS[variant], label=variant)
    ax.set_xticks(x)
    ax.set_xticklabels(PHASE_ORDER)
    ax.set_ylabel("forced-pass rate (%)")
    ax.set_title("Mobility: turns with zero legal moves", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    strip_spines(ax)

    ax = axes[1]
    mv = df[df["move_type"] == "move"]
    cap = mv.groupby(["settings", "phase"], observed=True)["captured"].mean().unstack(0)
    cap = cap.reindex(PHASE_ORDER)
    for i, variant in enumerate(VARIANT_ORDER):
        ax.bar(x + (i - 1) * width, cap[variant] * 100, width, color=VARIANT_COLORS[variant], label=variant)
    ax.set_xticks(x)
    ax.set_xticklabels(PHASE_ORDER)
    ax.set_ylabel("share of on-board moves that capture (%)")
    ax.set_title("Contact: captures as a share of moves", loc="left", fontsize=11)
    strip_spines(ax)

    fig.suptitle("Where the board opens up vs. where pieces actually collide", fontsize=12, y=1.03)
    fig.tight_layout()

    fp_all = df.groupby("phase", observed=True).apply(lambda g: (g["move_type"] == "forced_pass").mean(), include_groups=False)
    cap_all = mv.groupby("phase", observed=True)["captured"].mean()
    add_caption(
        fig,
        how_to_read="left: % of turns where a player rolled but had zero legal moves (board too clogged "
                     "to use the roll) - a direct mobility/luck-waste measure. Right: of turns that did "
                     "move a piece on the board, what share landed on and captured an opponent's piece. "
                     "Both split by game phase (tercile of normalized game time) and variant.",
        takeaway=f"forced passes roughly double from early/mid ({fp_all['early']*100:.1f}/"
                  f"{fp_all['mid']*100:.1f}%) to late game ({fp_all['late']*100:.1f}%) in every variant - "
                  f"the bear-off race needs specific rolls to finish pieces, so the endgame is where the "
                  f"dice bind hardest, consistent with the site developer's note that endgame win% swings "
                  f"are outsized. Masters3d is a structural outlier (near-zero forced passes until late, "
                  f"its board geometry gives far more open lanes). Captures peak at mid-game "
                  f"({cap_all['mid']*100:.1f}% vs {cap_all['early']*100:.1f}% early / "
                  f"{cap_all['late']*100:.1f}% late) in every variant - the contact zone is the middle "
                  f"third, when both sides have the most pieces live simultaneously (plot 21).",
        width=112,
    )
    fig.savefig(fig_path("22_mobility_and_contact_by_phase.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rosette_and_timing(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ros = df.groupby("phase", observed=True)["bonus_turn"].mean().reindex(PHASE_ORDER)
    ax.bar(PHASE_ORDER, ros.values * 100, color=[BLUE, ORANGE, AQUA])
    ax.set_ylabel("share of turns granting a bonus roll (%)")
    ax.set_title("Rosette bonus-turn rate by phase", loc="left", fontsize=11)
    strip_spines(ax)

    ax = axes[1]
    dec = df[(df["move_type"] != "forced_pass") & df["decision_ms"].notna()
             & (df["decision_ms"] > 0) & (df["decision_ms"] < 60000) & df["initial_rating"].notna()].copy()
    dec["rating_decile"] = pd.qcut(dec["initial_rating"], 5, labels=["1 (low)", "2", "3", "4", "5 (high)"])
    piv = dec.groupby(["rating_decile", "phase"], observed=True)["decision_ms"].median().unstack() / 1000
    piv = piv[PHASE_ORDER]
    for phase, color in zip(PHASE_ORDER, [BLUE, ORANGE, AQUA]):
        ax.plot(piv.index.astype(str), piv[phase], marker="o", color=color, linewidth=2, label=phase)
    ax.set_ylabel("median decision time (s)")
    ax.set_xlabel("rating quintile")
    ax.set_title("Decision time by phase x rating", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, title="phase")
    strip_spines(ax)

    fig.suptitle("Rosettes cluster early/mid; thinking time is a rating story, not a phase story", fontsize=12, y=1.03)
    fig.tight_layout()

    lo_spread = piv.iloc[0].max() - piv.iloc[0].min()
    hi_spread = piv.iloc[-1].max() - piv.iloc[-1].min()
    rating_drop = piv.iloc[0].mean() - piv.iloc[-1].mean()
    add_caption(
        fig,
        how_to_read="left: share of turns that landed on a rosette and earned an extra roll for the same "
                     "side (detected structurally - two consecutive turn-events for the same side with no "
                     "other rule that can produce that). Right: median real-decision time (forced passes "
                     "excluded) by phase, split into rating quintiles.",
        takeaway=f"bonus turns are {ros['early']*100:.0f}-{ros['mid']*100:.0f}% of turns early/mid vs "
                  f"{ros['late']*100:.0f}% late - fewer rosette opportunities once most pieces are already "
                  f"borne off. Decision time barely moves within a rating band across phases (max spread "
                  f"{lo_spread:.2f}s at the bottom quintile, {hi_spread:.2f}s at the top) - no phase is "
                  f"inherently more time-consuming to play. What moves the needle is skill: median time "
                  f"drops ~{rating_drop:.1f}s from bottom to top rating quintile, same gap in every phase - "
                  f"speed is a rating signature, not a game-phase one.",
        width=112,
    )
    fig.savefig(fig_path("23_rosette_and_timing_by_phase.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    df = load()
    print(f"n = {len(df)} move-rows, {df['game_id'].nunique()} games")
    plot_occupancy_curve(df)
    plot_mobility_and_contact(df)
    plot_rosette_and_timing(df)
    print("saved plots 21-23 -> ../output")


if __name__ == "__main__":
    main()
