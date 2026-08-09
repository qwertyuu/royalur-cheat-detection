"""Baseline analysis pass: distributions/heatmaps of 'normal' ranked play.

Two metrics come straight from the API's per-game analysis object:
  - mean_roll_delta: luck. How much better/worse a player's dice rolls were
    than an average roll, averaged over the game. Rolls are provably random
    (commit-reveal dice), so this should be ~N(0, sigma) and *uncorrelated*
    with rating - any correlation would itself be a red flag in the pipeline.
  - mean_move_delta: accuracy. How far, on average, a player's chosen move's
    value was from the best available move, per the site's own engine
    evaluation. Near 0 = playing near-optimally every turn.

This pass only characterizes the population (no per-player flagging yet) so
we know what "normal" looks like before building an anomaly detector on top.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from viz_common import (
    AQUA, BLUE, CATEGORICAL, INK, INK_MUTED, INK_SECONDARY, OUT_DIR, RED,
    SEQUENTIAL_CMAP, add_caption, fig_path, strip_spines, style,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    # human vs human ranked games only, with valid analysis, for the baseline
    df = df[(df["mode"] == "ranked") & (~df["is_bot"]) & (~df["opponent_is_bot"])]
    df = df.dropna(subset=["mean_roll_delta", "mean_move_delta", "initial_rating"])
    return df


SETTINGS_ORDER = ["finkel", "blitz", "masters3d"]


def plot_luck_accuracy_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (col, title, xlabel) in enumerate([
        ("mean_roll_delta", "Luck: mean roll delta", "roll delta (0 = average dice)"),
        ("mean_move_delta", "Accuracy: mean move delta", "move delta (0 = always optimal move)"),
    ]):
        ax = axes[i]
        for settings, color in zip(SETTINGS_ORDER, CATEGORICAL):
            sub = df.loc[df["settings"] == settings, col]
            sns.kdeplot(sub, ax=ax, color=color, label=settings, linewidth=2)
        ax.axvline(0, color=INK_MUTED, linewidth=1, linestyle="--")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.grid(axis="y", linewidth=0.6)
        strip_spines(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Per-game luck and accuracy density, by ranked game variant", fontsize=12, color=INK, y=1.03)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each line is a smoothed density (KDE) of one game variant's per-game values - "
                     "left panel is luck (roll delta), right is accuracy (move delta); a taller peak "
                     "means more games cluster at that value, and the three colors are ranked Finkel, "
                     "Blitz, and Masters.",
        takeaway="luck is roughly symmetric around 0 in all three variants, consistent with fair dice; "
                  "accuracy is right-skewed with a hard floor at 0, since no player can beat the "
                  "engine's optimal move.",
        width=110,
    )
    fig.savefig(fig_path("01_luck_accuracy_distributions.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_luck_vs_rating(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    sub = df[df["settings"] == "finkel"]
    ax.hexbin(sub["initial_rating"], sub["mean_roll_delta"], gridsize=45, cmap=SEQUENTIAL_CMAP, mincnt=1)
    ax.axhline(0, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("player rating at game start")
    ax.set_ylabel("mean roll delta (luck)")
    ax.set_title("Mean roll delta (luck) vs. player rating — ranked Finkel", loc="left", fontsize=11)
    strip_spines(ax)
    corr = sub["initial_rating"].corr(sub["mean_roll_delta"])
    ax.text(0.02, 0.02, f"pearson r = {corr:.3f}", transform=ax.transAxes, fontsize=9, color=INK_SECONDARY)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each hexagon bins games by player rating (x) and that game's luck (y); darker "
                     "hexagons contain more games. The annotated value is the Pearson correlation "
                     "between the two axes.",
        takeaway="the density band is flat around 0 at every rating level (r ≈ 0.01), confirming luck "
                  "is statistically independent of rating - the dice are fair regardless of skill or "
                  "account level.",
    )
    fig.savefig(fig_path("02_luck_vs_rating.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_vs_rating(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    sub = df[df["settings"] == "finkel"]
    hb = ax.hexbin(sub["initial_rating"], sub["mean_move_delta"], gridsize=45, cmap=SEQUENTIAL_CMAP, mincnt=1)
    ax.set_xlabel("player rating at game start")
    ax.set_ylabel("mean move delta (accuracy loss)")
    ax.set_title("Mean move delta (accuracy loss) vs. player rating — ranked Finkel", loc="left", fontsize=11)
    strip_spines(ax)
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("games", color=INK_SECONDARY)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each hexagon bins games by player rating (x) and that game's accuracy loss (y); "
                     "darker hexagons contain more games.",
        takeaway="the density band slopes down toward 0 as rating increases (r ≈ -0.50 for Finkel), "
                  "meaning higher-rated players deviate less from the engine's optimal move - accuracy "
                  "has to be judged relative to a player's rating bracket, not against one fixed "
                  "threshold.",
    )
    fig.savefig(fig_path("03_accuracy_vs_rating.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_luck_accuracy_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sub = df[df["settings"] == "finkel"]
    hb = ax.hexbin(sub["mean_roll_delta"], sub["mean_move_delta"], gridsize=50, cmap=SEQUENTIAL_CMAP, mincnt=1)
    ax.set_xlabel("mean roll delta (luck)")
    ax.set_ylabel("mean move delta (accuracy loss)")
    ax.set_title("Joint density of luck and accuracy — ranked Finkel", loc="left", fontsize=11)
    strip_spines(ax)
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("games", color=INK_SECONDARY)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each hexagon bins games jointly by luck (x) and accuracy loss (y) for ranked "
                     "Finkel; darker hexagons contain more games.",
        takeaway="games cluster in one blob near (0, low accuracy loss) with no visible ridge or tilt, "
                  "so a game's luck doesn't predict how carefully that same game was played.",
    )
    fig.savefig(fig_path("04_luck_accuracy_heatmap.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rating_change_vs_accuracy(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    sub = df[(df["settings"] == "finkel") & df["rating_change"].notna()]
    win = sub[sub["did_win"] == True]
    loss = sub[sub["did_win"] == False]
    ax.scatter(loss["mean_move_delta"], loss["rating_change"], s=6, alpha=0.25, color=RED, label="loss")
    ax.scatter(win["mean_move_delta"], win["rating_change"], s=6, alpha=0.25, color=BLUE, label="win")
    ax.axhline(0, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("mean move delta (accuracy loss)")
    ax.set_ylabel("rating change")
    ax.set_title("Rating swing vs. move accuracy, by outcome", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each point is one player-game, plotting accuracy loss (x) against the resulting "
                     "rating change (y); blue points are wins, red points are losses.",
        takeaway="both envelopes taper toward 0 as accuracy loss grows - sloppy wins gain less and "
                  "sloppy losses lose less - showing the rating system weighs performance quality, not "
                  "just win/loss, within a game.",
    )
    fig.savefig(fig_path("05_rating_change_vs_accuracy.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_player_mean_accuracy_tail(df: pd.DataFrame):
    sub = df[df["settings"] == "finkel"]
    player_stats = sub.groupby("username").agg(
        n_games=("game_id", "count"),
        mean_move_delta=("mean_move_delta", "mean"),
        mean_rating=("initial_rating", "mean"),
    )
    player_stats = player_stats[player_stats["n_games"] >= 10]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(player_stats["mean_move_delta"], bins=60, color=BLUE, alpha=0.85)
    mu, sigma = player_stats["mean_move_delta"].mean(), player_stats["mean_move_delta"].std()
    for k, style_ in [(-2, "--"), (-3, ":")]:
        ax.axvline(mu + k * sigma, color=RED, linewidth=1.2, linestyle=style_,
                    label=f"{k} sigma ({mu + k * sigma:.3f})")
    ax.set_xlabel("player's mean move delta across games (n>=10)")
    ax.set_ylabel("player count")
    ax.set_title("Per-player mean move delta, ranked Finkel (players with n≥10 games)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    strip_spines(ax)
    fig.tight_layout()
    leader = player_stats.sort_values("mean_move_delta").iloc[0]
    leader_z = (leader["mean_move_delta"] - mu) / sigma
    add_caption(
        fig,
        how_to_read="each bar counts players by their average move delta across all their ranked "
                     "Finkel games (minimum 10 games each); dashed/dotted red lines mark 2 and 3 "
                     "standard deviations below the population mean.",
        takeaway=f"the most accurate player in this population averages {leader['mean_move_delta']:.3f} "
                  f"move delta over {int(leader['n_games'])} games ({leader_z:+.2f} sigma from the mean) - "
                  f"a sample that large makes it a genuine skill signal rather than a lucky short streak, "
                  f"and this is the shape a rating-conditioned anomaly score would need to beat.",
    )
    fig.savefig(fig_path("06_player_mean_accuracy_tail.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return player_stats


def print_summary(df: pd.DataFrame):
    print("=== Baseline summary (human vs human, ranked) ===")
    for settings in SETTINGS_ORDER:
        sub = df[df["settings"] == settings]
        if sub.empty:
            continue
        print(f"\n-- {settings} -- n={len(sub)} games x2 sides")
        print(sub[["mean_roll_delta", "mean_move_delta", "initial_rating", "rating_change"]].describe().to_string())
        r = sub["initial_rating"].corr(sub["mean_roll_delta"])
        print(f"corr(rating, luck)     = {r:.4f}  (expect ~0 - dice are provably fair)")
        r2 = sub["initial_rating"].corr(sub["mean_move_delta"])
        print(f"corr(rating, accuracy) = {r2:.4f}  (expect negative - better players err less)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    style()
    df = load()
    print(f"loaded {len(df)} human-vs-human ranked player-game rows")
    print_summary(df)

    plot_luck_accuracy_distributions(df)
    plot_luck_vs_rating(df)
    plot_accuracy_vs_rating(df)
    plot_luck_accuracy_heatmap(df)
    plot_rating_change_vs_accuracy(df)
    player_stats = plot_player_mean_accuracy_tail(df)
    player_stats.sort_values("mean_move_delta").to_csv(
        os.path.join(OUT_DIR, "player_accuracy_ranked_finkel.csv"))

    print(f"\nsaved plots -> {OUT_DIR}")


if __name__ == "__main__":
    main()
