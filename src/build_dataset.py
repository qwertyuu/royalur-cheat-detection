"""Flatten cached raw game JSON into a tidy per-player-per-game dataframe."""
import glob
import json
import os

import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")


def load_raw() -> list[dict]:
    games = []
    for path in glob.glob(os.path.join(RAW_DIR, "*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    games.append(json.loads(line))
    return games


def flatten(games: list[dict]) -> pd.DataFrame:
    rows = []
    for g in games:
        analysis = g.get("analysis") or {}
        for side in ("light", "dark"):
            player = g.get(f"{side}_player") or {}
            user = player.get("user")
            bot = player.get("bot")
            other_side = "dark" if side == "light" else "light"
            did_win = g.get("did_light_win") if side == "light" else (
                not g.get("did_light_win") if g.get("did_light_win") is not None else None
            )
            rows.append({
                "game_id": g["public_id"],
                "season": g.get("season"),
                "settings": g.get("settings"),
                "mode": g.get("mode"),
                "end_reason": g.get("end_reason"),
                "started_at": g.get("started_at"),
                "ended_at": g.get("ended_at"),
                "side": side,
                "is_bot": bot is not None,
                "bot_name": bot,
                "user_public_id": user["public_id"] if user else None,
                "username": user["username"] if user else None,
                "opponent_is_bot": (g.get(f"{other_side}_player") or {}).get("bot") is not None,
                "opponent_username": ((g.get(f"{other_side}_player") or {}).get("user") or {}).get("username"),
                "move_count": analysis.get(f"{side}_move_count"),
                "opp_move_count": analysis.get(f"{other_side}_move_count"),
                "mean_roll_delta": analysis.get(f"{side}_mean_roll_delta"),
                "mean_move_delta": analysis.get(f"{side}_mean_move_delta"),
                "opp_mean_roll_delta": analysis.get(f"{other_side}_mean_roll_delta"),
                "opp_mean_move_delta": analysis.get(f"{other_side}_mean_move_delta"),
                "initial_rating": analysis.get(f"{side}_initial_rating"),
                "opp_initial_rating": analysis.get(f"{other_side}_initial_rating"),
                "rating_change": analysis.get(f"{side}_rating_change"),
                "rating_cleared": analysis.get("rating_cleared"),
                "did_win": did_win,
            })
    df = pd.DataFrame(rows)
    df["started_at"] = pd.to_datetime(df["started_at"], errors="coerce")
    df["ended_at"] = pd.to_datetime(df["ended_at"], errors="coerce")
    df["duration_s"] = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    df["rating_diff"] = df["initial_rating"] - df["opp_initial_rating"]
    return df


def main():
    games = load_raw()
    print(f"loaded {len(games)} raw games")
    df = flatten(games)
    df = df.drop_duplicates(subset=["game_id", "side"])
    print(f"flattened to {len(df)} player-game rows")
    df.to_parquet(OUT_PATH, index=False)
    print(f"saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
