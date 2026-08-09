"""Check whether the tiny rating->luck correlation is a real effect or a
measurement artifact of how mean_roll_delta is computed.

Hypothesis under test: better positioning could let skilled players avoid
"wasted" rolls (rolled a nonzero value but had no legal move because their
own pieces block every landing square - a board-position effect, not a dice
effect). If the site's mean_roll_delta silently excludes those turns, a
skilled player's reported luck could rise even though the underlying dice
are provably fair and never influenced by position.

Strategy: pull full move-by-move records for a stratified sample of games
across the rating spectrum, and independently compute:
  - raw_all:  mean(roll.value) - 2 over EVERY roll event for that side,
    including forced-pass turns (type == "roll", empty moves).
  - move_only: same, but restricted to turns where a move was actually made
    (type == "move") - i.e. what the metric would look like if wasted
    rolls were silently dropped.
Then compare each to the API's own analysis.*_mean_roll_delta for that
side/game, and compare each metric's correlation with rating.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from api_client import RoyalUrClient

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "luck_mechanism_sample.parquet")

N_PER_DECILE = 60


def sample_game_ids(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["settings"] == "finkel"].dropna(subset=["initial_rating"]).copy()
    sub["decile"] = pd.qcut(sub["initial_rating"], 10, duplicates="drop")
    sub = sub.drop_duplicates(subset="game_id")
    parts = []
    rng = np.random.default_rng(0)
    for _, g in sub.groupby("decile", observed=True):
        n = min(N_PER_DECILE, len(g))
        parts.append(g.sample(n=n, random_state=0))
    return pd.concat(parts)


def compute_side_metrics(states: list[dict]) -> dict:
    """returns {side: {'raw_all': ..., 'move_only': ..., 'n_all': ..., 'n_move': ...}}"""
    rolls = {"L": {"all": [], "move_only": []}, "D": {"all": [], "move_only": []}}
    for s in states:
        turn = s.get("turn")
        if turn not in ("L", "D"):
            continue
        roll = s.get("roll")
        if roll is None:
            continue
        value = roll.get("value")
        rolls[turn]["all"].append(value)
        if s.get("type") == "move":
            rolls[turn]["move_only"].append(value)
    out = {}
    for side, key in [("L", "light"), ("D", "dark")]:
        all_vals = rolls[side]["all"]
        move_vals = rolls[side]["move_only"]
        out[key] = {
            "raw_all": (np.mean(all_vals) - 2.0) if all_vals else np.nan,
            "move_only": (np.mean(move_vals) - 2.0) if move_vals else np.nan,
            "n_all": len(all_vals),
            "n_move": len(move_vals),
        }
    return out


def main():
    df = pd.read_parquet(DATA_PATH)
    sample = sample_game_ids(df)
    print(f"sampling {len(sample)} unique games across rating deciles")

    client = RoyalUrClient()
    rows = []
    for game_id in tqdm(sample["game_id"].tolist()):
        try:
            full = client.game(game_id)
        except Exception as e:
            print(f"skip {game_id}: {e}")
            continue
        g = full["game"]
        states = g.get("contents", {}).get("states", [])
        metrics = compute_side_metrics(states)
        analysis = g.get("analysis") or {}
        for side in ("light", "dark"):
            rows.append({
                "game_id": game_id,
                "side": side,
                "api_mean_roll_delta": analysis.get(f"{side}_mean_roll_delta"),
                "raw_all": metrics[side]["raw_all"],
                "move_only": metrics[side]["move_only"],
                "n_all": metrics[side]["n_all"],
                "n_move": metrics[side]["n_move"],
                "initial_rating": analysis.get(f"{side}_initial_rating"),
            })

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PATH, index=False)
    print(f"saved {len(out)} rows -> {OUT_PATH}")

    out = out.dropna(subset=["api_mean_roll_delta", "raw_all", "initial_rating"])
    print(f"\nn = {len(out)}")
    print("\n-- does raw_all (every roll, position-independent) match the API's metric? --")
    r, p = stats.pearsonr(out["raw_all"], out["api_mean_roll_delta"])
    print(f"corr(raw_all, api_mean_roll_delta) = {r:.4f} (p={p:.2e})")
    diff = (out["api_mean_roll_delta"] - out["raw_all"]).abs()
    print(f"mean |api - raw_all| = {diff.mean():.4f}, median = {diff.median():.4f}")

    print("\n-- does move_only (excludes forced-pass turns) match better or worse? --")
    out2 = out.dropna(subset=["move_only"])
    r2, p2 = stats.pearsonr(out2["move_only"], out2["api_mean_roll_delta"])
    print(f"corr(move_only, api_mean_roll_delta) = {r2:.4f} (p={p2:.2e})")
    diff2 = (out2["api_mean_roll_delta"] - out2["move_only"]).abs()
    print(f"mean |api - move_only| = {diff2.mean():.4f}, median = {diff2.median():.4f}")

    print("\n-- does each metric correlate with rating on this sample? --")
    for col in ["api_mean_roll_delta", "raw_all", "move_only"]:
        r, p = stats.pearsonr(out[col], out["initial_rating"])
        print(f"corr(rating, {col}) = {r:+.4f}  p={p:.4f}  n={len(out)}")

    print("\n-- fraction of rolled turns that were forced-pass (no legal move), by rating decile --")
    out["decile"] = pd.qcut(out["initial_rating"], 5, duplicates="drop")
    out["wasted_frac"] = 1 - (out["n_move"] / out["n_all"])
    print(out.groupby("decile", observed=True)["wasted_frac"].mean())


if __name__ == "__main__":
    main()
