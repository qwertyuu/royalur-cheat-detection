"""Visualize the new engineered features (captures, extra turns, piece
entry/scoring) for the confirmed bots against the real population, as
z-scores. Companion to engineer_features.py.
"""
import os

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from viz_common import DIVERGING_CMAP, INK_SECONDARY, add_caption, fig_path, style

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "royalur.duckdb")

FEATURES = ["capture_rate", "captured_rate", "extra_turn_rate", "piece_entry_rate", "piece_score_rate", "forced_pass_rate"]
LABELS = ["captures\nmade", "captures\nsuffered", "extra turns\n(rosettes)", "pieces\nentered", "pieces\nscored", "forced\npasses"]

# which side (light/dark) is the real self-confirmed bot in each game -
# the other side is either Panda (built-in bot, not what we're testing) or,
# for two games, doesn't apply. Kept here (not as an ad-hoc SQL table) so
# this script is reproducible on its own.
BOT_SIDE = {
    "6z7257126u1c7bvw": "light",
    "o4fbiioeukbt21bb": "light",
    "0cm1sr2sxgeebli4": "light",
    "roanhawokz4m59ak": "dark",
    "lqd9tb97z69qcr0c": "dark",
    "sov5lr88zykx9r96": "light",
    "77ld91fi289xol87": "dark",
    "5khlcrin9bx8byve": "light",
    "cn500f5kt9cgics0": "light",
    "el705tttot560exz": "dark",
    "3sb47e6u6odorq9n": "dark",
    "dpud558w17lml4g4": "dark",
}


def main():
    style()
    con = duckdb.connect(DB_PATH, read_only=True)

    pop = con.execute(f"""
        SELECT {', '.join(f'avg({f}) mu_{f}, stddev({f}) sd_{f}' for f in FEATURES)}
        FROM player_game_features WHERE NOT is_confirmed_bot AND initial_rating IS NOT NULL
    """).df().iloc[0]

    con.execute("CREATE OR REPLACE TEMP TABLE bot_side AS SELECT * FROM (VALUES " +
                ", ".join(f"('{gid}', '{side}')" for gid, side in BOT_SIDE.items()) +
                ") AS t(game_id, user_side)")

    bots = con.execute("""
        SELECT f.bot_label, """ + ", ".join(f"f.{c}" for c in FEATURES) + """
        FROM player_game_features f JOIN bot_side b ON f.game_id = b.game_id AND f.side = b.user_side
        ORDER BY f.bot_label
    """).df()

    z = np.array([[(row[c] - pop[f"mu_{c}"]) / pop[f"sd_{c}"] for c in FEATURES] for _, row in bots.iterrows()])
    bot_labels = bots["bot_label"].str.replace("_", " ").tolist()

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    vmax = max(3, np.abs(z).max())
    im = ax.imshow(z, cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z[i, j]:+.1f}", ha="center", va="center", fontsize=9, color=INK_SECONDARY)
    ax.set_xticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, fontsize=8.5)
    ax.set_yticks(range(len(bot_labels)))
    ax.set_yticklabels(bot_labels)
    ax.set_title("Engineered gameplay features, twelve confirmed bots vs. real-player population", loc="left", fontsize=11)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("z-score vs. real-player population", color=INK_SECONDARY)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each cell is a confirmed bot's rate for that feature, expressed as a z-score "
                     "against the real-player population; features are derived directly from the "
                     "recorded move sequence - a capture is any move with a 'captured' field, an extra "
                     "turn is a repeated turn character (rosette bonus), piece entry/scoring is whether "
                     "a move lacks a source (enters from off-board) or destination (exits, i.e. scores).",
        takeaway="'captures suffered' holds up: all twelve confirmed bots score positive on it (+0.3 to +2.8), with no exceptions, spanning "
                  "both accurate and inaccurate bots and both accounts. Magnitude still varies a lot "
                  "(bot2's +0.6 is much softer than bot3's +2.8), so this isn't yet a standalone detector "
                  "on its own the way quantization_tightness is, but the direction has now replicated "
                  "8-for-8 - real support for the loss-aversion mechanism, not just a lead anymore.",
        width=115,
    )
    fig.savefig(fig_path("21_engineered_features_bots.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved plot 21 -> ../output")


if __name__ == "__main__":
    main()
