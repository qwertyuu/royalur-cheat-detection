"""Build a larger, cache-backed timing baseline from ranked Finkel games.

The original timing sample contains 600 games. This expands it to 3,000
rating-stratified games. Full records are fetched through ``game_cache``, so
an interrupted API pull resumes from the DuckDB cache and later analyses can
reuse the same records without another request.
"""
import os

import pandas as pd

import game_cache
from extract_timing_baseline import compute_side_timing

GAMES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "timing_baseline_expanded.parquet")
N_PER_DECILE = 300


def sample_game_ids(games: pd.DataFrame) -> list[str]:
    """Select unique human games across the player-rating distribution."""
    eligible = games[
        (games["mode"] == "ranked")
        & (games["settings"] == "finkel")
        & (~games["is_bot"])
        & (~games["opponent_is_bot"])
    ].dropna(subset=["initial_rating"]).copy()
    eligible["decile"] = pd.qcut(eligible["initial_rating"], 10, duplicates="drop")

    ids = []
    for i, (_, group) in enumerate(eligible.groupby("decile", observed=True)):
        # Oversample a little before deduplication because each game has two sides.
        picked = group.sample(n=min(N_PER_DECILE * 2, len(group)), random_state=100 + i)
        ids.extend(picked["game_id"].tolist())
    return list(dict.fromkeys(ids))[: N_PER_DECILE * 10]


def main():
    games = pd.read_parquet(GAMES_PATH)
    game_ids = sample_game_ids(games)
    print(f"target: {len(game_ids)} unique ranked Finkel human games")

    con = game_cache.connect()
    game_cache.ensure_cached(game_ids, con)
    raw = game_cache.get_raw(game_ids, con)
    con.close()
    print(f"loaded {len(raw)} cached games")

    rows = []
    for game_id, game in raw.items():
        timing = compute_side_timing(game.get("contents", {}).get("states", []))
        analysis = game.get("analysis") or {}
        for side in ("light", "dark"):
            rows.append({
                "game_id": game_id,
                "side": side,
                "initial_rating": analysis.get(f"{side}_initial_rating"),
                "mean_move_delta": analysis.get(f"{side}_mean_move_delta"),
                **timing[side],
            })

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PATH, index=False)
    usable = out["quant_tightness"].notna().sum()
    print(f"saved {len(out)} player-games ({usable} usable timing scores) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
