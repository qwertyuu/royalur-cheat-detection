"""Cache-backed access to full game move records.

Fixes a real inefficiency: verify_luck_mechanism.py and
extract_timing_baseline.py each independently re-fetched the same 600-game
stratified sample (same seed) because neither persisted the raw states.
This module fetches once, caches raw JSON in DuckDB keyed by game_id, and
everything downstream (feature engineering, new analyses) reads from the
cache instead of hitting the API again.
"""
import json
import os

import duckdb
from tqdm import tqdm

from api_client import RoyalUrClient

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "royalur.duckdb")


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS raw_games (
            game_id VARCHAR PRIMARY KEY,
            raw_json VARCHAR
        )
    """)
    return con


def ensure_cached(game_ids: list[str], con: duckdb.DuckDBPyConnection | None = None) -> duckdb.DuckDBPyConnection:
    """fetch and cache any game_ids not already in the raw_games table"""
    owns_con = con is None
    con = con or connect()
    game_ids = list(dict.fromkeys(game_ids))  # dedupe, preserve order

    existing = set(con.execute(
        "SELECT game_id FROM raw_games WHERE game_id = ANY(?)", [game_ids]
    ).df()["game_id"])
    missing = [g for g in game_ids if g not in existing]

    if missing:
        print(f"game_cache: {len(existing)} already cached, fetching {len(missing)} new")
        client = RoyalUrClient()
        for game_id in tqdm(missing):
            try:
                full = client.game(game_id)
            except Exception as e:
                print(f"skip {game_id}: {e}")
                continue
            con.execute("INSERT INTO raw_games VALUES (?, ?)", [game_id, json.dumps(full["game"])])
    else:
        print(f"game_cache: all {len(game_ids)} games already cached")

    if owns_con:
        pass  # leave open for caller to use/close
    return con


def get_raw(game_ids: list[str], con: duckdb.DuckDBPyConnection | None = None) -> dict[str, dict]:
    """return {game_id: parsed_game_dict} for cached games (does not fetch)"""
    con = con or connect()
    rows = con.execute("SELECT game_id, raw_json FROM raw_games WHERE game_id = ANY(?)", [game_ids]).fetchall()
    return {game_id: json.loads(raw) for game_id, raw in rows}
