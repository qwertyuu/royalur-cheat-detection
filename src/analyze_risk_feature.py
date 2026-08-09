"""Visualize chosen_risk_score (geometry-free, empirically-calibrated square
hazard) vs. captured_rate for the confirmed bots. Companion to
engineer_risk_feature.py.
"""
import os

import duckdb
import matplotlib.pyplot as plt

from viz_common import BLUE, INK_MUTED, RED, add_caption, fig_path, strip_spines, style

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "royalur.duckdb")

BOT_SIDE = {
    "6z7257126u1c7bvw": "light", "o4fbiioeukbt21bb": "light", "0cm1sr2sxgeebli4": "light",
    "roanhawokz4m59ak": "dark", "lqd9tb97z69qcr0c": "dark", "sov5lr88zykx9r96": "light",
    "77ld91fi289xol87": "dark", "5khlcrin9bx8byve": "light",
}


def main():
    style()
    con = duckdb.connect(DB_PATH, read_only=True)
    con.execute("CREATE OR REPLACE TEMP TABLE bot_side AS SELECT * FROM (VALUES " +
                ", ".join(f"('{g}', '{s}')" for g, s in BOT_SIDE.items()) + ") AS t(game_id, user_side)")

    pop = con.execute("""
        SELECT r.chosen_risk_score, f.captured_rate
        FROM player_game_risk r JOIN player_game_features f ON r.game_id=f.game_id AND r.side=f.side
        WHERE NOT f.is_confirmed_bot AND f.initial_rating IS NOT NULL
    """).df()

    bots = con.execute("""
        SELECT f.bot_label, r.chosen_risk_score, f.captured_rate
        FROM player_game_risk r
        JOIN player_game_features f ON r.game_id=f.game_id AND r.side=f.side
        JOIN bot_side b ON r.game_id=b.game_id AND r.side=b.user_side
        ORDER BY f.bot_label
    """).df()

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(pop["captured_rate"], pop["chosen_risk_score"], s=12, alpha=0.3, color=BLUE, label="real players")
    for i, row in enumerate(bots.itertuples(), start=1):
        ax.scatter([row.captured_rate], [row.chosen_risk_score], s=130, color=RED, marker="X", zorder=5,
                   edgecolor="white", linewidth=1)
        ax.annotate(str(i), (row.captured_rate, row.chosen_risk_score), textcoords="offset points",
                    xytext=(7, 6), fontsize=9, color=RED, fontweight="bold")
    r = pop["chosen_risk_score"].corr(pop["captured_rate"])
    ax.text(0.02, 0.98, f"corr(risk score, captured rate)\namong real players = {r:.2f}",
            transform=ax.transAxes, fontsize=9, color=INK_MUTED, va="top")
    ax.set_xlabel("captured_rate (item 11 - actual capture outcomes)")
    ax.set_ylabel("chosen_risk_score (this pass - historical hazard of squares landed on)")
    ax.set_title("Does controlling for square risk clarify the capture signal?", loc="left", fontsize=11)
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each blue dot is a real player-game; x is the item-11 feature (how often their own "
                     "pieces actually got captured), y is this pass's feature (the average historical "
                     "capture-hazard, computed once across the full 729-game corpus, of the specific "
                     "squares they chose to land pieces on - independent of whether they were actually "
                     "captured this particular game); the eight numbered red X marks are the confirmed "
                     "bots.",
        takeaway="the two features correlate (r=0.65) but aren't the same thing, and separating them "
                  "weakens rather than strengthens the bot signal: most bots score only mildly high on "
                  "chosen_risk_score (z=0.2-0.7) despite scoring clearly high on captured_rate (z=0.6-2.8) "
                  "- only bot3 stands out on both. This suggests captured_rate's signal isn't mainly about "
                  "bots choosing objectively riskier squares; something else drives it (timing relative to "
                  "the opponent's specific pieces, defensive support, or just noisier/weaker overall play) "
                  "that this marginal per-square hazard model doesn't capture. A genuine negative result, "
                  "not a confirmation - worth knowing before leaning on either feature as a real detector.",
        width=112,
    )
    fig.savefig(fig_path("22_risk_feature_vs_captured_rate.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved plot 22 -> ../output")


if __name__ == "__main__":
    main()
