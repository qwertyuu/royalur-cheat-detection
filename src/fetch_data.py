"""Paginate the RoyalUr /games endpoint and cache raw results to data/raw/*.jsonl.

Filters by mode=ranked + settings (finkel/blitz/masters3d) rather than the
`season` param, which is currently ignored server-side (verified empirically).
"""
import argparse
import json
import os

from tqdm import tqdm

from api_client import RoyalUrClient

SETTINGS = ["finkel", "blitz", "masters3d"]

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def fetch_ranked(client: RoyalUrClient, settings: str, max_games: int | None, limit: int = 200) -> list[dict]:
    games: list[dict] = []
    before_game = None
    pbar = tqdm(total=max_games, desc=settings)
    while max_games is None or len(games) < max_games:
        page = client.games(mode="ranked", settings=settings, before_game=before_game, limit=limit)
        batch = page["games"]
        if not batch:
            break
        games.extend(batch)
        pbar.update(len(batch))
        before_game = batch[-1]["public_id"]
        if len(batch) < limit:
            break  # exhausted - reached the oldest ranked game for this settings type
    pbar.close()
    return games[:max_games] if max_games is not None else games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-games", type=int, default=None,
                         help="max games per settings type (default: unlimited, paginate until exhausted)")
    parser.add_argument("--settings", nargs="+", default=SETTINGS)
    args = parser.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    client = RoyalUrClient()

    for settings in args.settings:
        games = fetch_ranked(client, settings, args.max_games)
        out_path = os.path.join(RAW_DIR, f"ranked_{settings}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for g in games:
                f.write(json.dumps(g) + "\n")
        print(f"{settings}: saved {len(games)} games -> {out_path}")


if __name__ == "__main__":
    main()
