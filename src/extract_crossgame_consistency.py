"""Cross-game consistency baseline: how much does a single real player's own
quantization_tightness vary from game to game, compared to how much it
varies between different players (population sigma=0.027)?

If within-player spread is comparable to between-player spread, individual
humans don't have a distinctive personal "signature" beyond population
noise. If within-player spread is much smaller, each human has a stable
personal baseline - which would make "did this account's tightness suddenly
shift" a powerful future test. Either way, this is the necessary reference
before any claim about bot cross-session consistency can be evaluated -
we do NOT have a repeated-single-bot-config real example to test the other
side of this, only four different bot configs from one account, which is
not an apples-to-apples comparison and isn't used here for that purpose.
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from api_client import RoyalUrClient
from extract_timing_baseline import quantization_tightness

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crossgame_consistency.parquet")

PLAYERS = ["chthonic", "badger5751", "wwwera", "paphnutius5049", "thotsky1917"]
GAMES_PER_PLAYER = 25


def side_and_turn(row) -> str:
    return "L" if row["side"] == "light" else "D"


def main():
    df = pd.read_parquet(DATA_PATH)
    df = df[(df["mode"] == "ranked") & (~df["is_bot"]) & (~df["opponent_is_bot"]) & (df["settings"] == "finkel")]

    client = RoyalUrClient()
    rows = []
    for username in PLAYERS:
        sub = df[df["username"] == username]
        sample = sub.sample(n=min(GAMES_PER_PLAYER, len(sub)), random_state=0)
        print(f"{username}: sampling {len(sample)} of {len(sub)} games")
        for _, r in tqdm(sample.iterrows(), total=len(sample)):
            try:
                full = client.game(r["game_id"])
            except Exception as e:
                print(f"skip {r['game_id']}: {e}")
                continue
            states = full["game"].get("contents", {}).get("states", [])
            turn = side_and_turn(r)
            prev_t = 0
            vals = []
            for s in states:
                t = s.get("time")
                if t is None or s.get("turn") != turn:
                    continue
                dt = t - prev_t
                prev_t = t
                if s.get("type") == "move":
                    vals.append(dt)
            vals = np.array(vals[1:], dtype=float)
            period, tightness = quantization_tightness(vals)
            rows.append({
                "username": username, "game_id": r["game_id"],
                "n_decisions": len(vals), "quant_tightness": tightness,
            })

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nsaved {len(out)} rows -> {OUT_PATH}")

    out = out.dropna(subset=["quant_tightness"])
    print("\n-- within-player stats --")
    g = out.groupby("username")["quant_tightness"].agg(["mean", "std", "count"])
    print(g)
    print(f"\nmean within-player std: {g['std'].mean():.4f}")
    print("(compare to between-player population std: 0.027, from timing_sample.parquet)")


if __name__ == "__main__":
    main()
