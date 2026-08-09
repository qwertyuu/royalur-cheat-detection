"""Light-medium feature engineering pass: derive new per-player-game
features from cached raw move records that we haven't used anywhere else
in the project - captures, rosette extra-turns, piece-entry/scoring
patterns - then load everything into DuckDB for fast exploration.

None of these need a rules engine or legal-move enumeration (which we don't
have): they're all directly readable from the recorded move sequence.
  - captures_made / captures_suffered: move.captured is present exactly
    when that move captures an enemy piece.
  - extra_turn: consecutive states with the same "turn" character means
    that player landed on a rosette and got another roll (settings confirm
    rosettes_grant_rolls=true).
  - piece_entered: move has no "src" (a new piece enters from off-board).
  - piece_scored: move has no "dest" (a piece exits the board = scores).
"""
import json
import os

import duckdb
import pandas as pd

import game_cache
from verify_luck_mechanism import sample_game_ids

GAMES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
CROSSGAME_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crossgame_consistency.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "player_game_features.parquet")

CONFIRMED_BOTS = {
    "6z7257126u1c7bvw": "bot1_first_available",
    "o4fbiioeukbt21bb": "bot2_always_optimal",
    "0cm1sr2sxgeebli4": "bot3",
    "roanhawokz4m59ak": "bot4_subtle",
    "lqd9tb97z69qcr0c": "bot5_subtlest_newacct",
    "sov5lr88zykx9r96": "bot6",
    "77ld91fi289xol87": "bot7",
    "5khlcrin9bx8byve": "bot8",
    "cn500f5kt9cgics0": "bot9",
    "el705tttot560exz": "bot10",
    "3sb47e6u6odorq9n": "bot11",
    "dpud558w17lml4g4": "bot12",
}


def gather_target_game_ids() -> list[str]:
    games = pd.read_parquet(GAMES_PATH)
    sample = sample_game_ids(games)  # the 600-game stratified sample (already fetched twice elsewhere - cached now)
    ids = sample["game_id"].tolist()

    if os.path.exists(CROSSGAME_PATH):
        cg = pd.read_parquet(CROSSGAME_PATH)
        ids += cg["game_id"].tolist()

    ids += list(CONFIRMED_BOTS.keys())
    return list(dict.fromkeys(ids))


def compute_features(game: dict) -> dict:
    states = game.get("contents", {}).get("states", [])
    out = {"L": dict(captures_made=0, captures_suffered=0, extra_turns=0,
                      pieces_entered=0, pieces_scored=0, forced_pass=0, decisions=0),
           "D": dict(captures_made=0, captures_suffered=0, extra_turns=0,
                      pieces_entered=0, pieces_scored=0, forced_pass=0, decisions=0)}
    prev_turn = None
    for s in states:
        turn = s.get("turn")
        if turn not in ("L", "D"):
            prev_turn = None
            continue
        other = "D" if turn == "L" else "L"

        if turn == prev_turn:
            # this move's PRIOR turn earned an extra roll (rosette bonus)
            out[turn]["extra_turns"] += 1

        if s.get("type") == "roll":
            out[turn]["forced_pass"] += 1
        elif s.get("type") == "move":
            out[turn]["decisions"] += 1
            move = s.get("move", {})
            if "captured" in move:
                out[turn]["captures_made"] += 1
                out[other]["captures_suffered"] += 1
            if "src" not in move:
                out[turn]["pieces_entered"] += 1
            if "dest" not in move:
                out[turn]["pieces_scored"] += 1
        prev_turn = turn
    return out


def main():
    target_ids = gather_target_game_ids()
    print(f"target game_ids: {len(target_ids)}")

    con = game_cache.connect()
    game_cache.ensure_cached(target_ids, con)
    raw = game_cache.get_raw(target_ids, con)
    print(f"loaded {len(raw)} cached games")

    games = pd.read_parquet(GAMES_PATH)
    meta_lookup = {(r.game_id, r.side): r for r in games.itertuples()}

    rows = []
    for game_id, game in raw.items():
        feats = compute_features(game)
        analysis = game.get("analysis") or {}
        for turn, side in [("L", "light"), ("D", "dark")]:
            f = feats[turn]
            n_moves = f["decisions"]
            meta = meta_lookup.get((game_id, side))
            bot_label = CONFIRMED_BOTS.get(game_id)
            rows.append({
                "game_id": game_id, "side": side,
                "is_confirmed_bot": bot_label is not None,
                "bot_label": bot_label,
                "username": meta.username if meta is not None else None,
                "initial_rating": meta.initial_rating if meta is not None else None,
                "mean_move_delta": analysis.get(f"{side}_mean_move_delta"),
                "mean_roll_delta": analysis.get(f"{side}_mean_roll_delta"),
                "n_moves": n_moves,
                "capture_rate": f["captures_made"] / n_moves if n_moves else None,
                "captured_rate": f["captures_suffered"] / n_moves if n_moves else None,
                "extra_turn_rate": f["extra_turns"] / n_moves if n_moves else None,
                "piece_entry_rate": f["pieces_entered"] / n_moves if n_moves else None,
                "piece_score_rate": f["pieces_scored"] / n_moves if n_moves else None,
                "forced_pass_rate": f["forced_pass"] / (n_moves + f["forced_pass"]) if (n_moves + f["forced_pass"]) else None,
            })

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PATH, index=False)
    con.execute("CREATE OR REPLACE TABLE player_game_features AS SELECT * FROM out")
    print(f"saved {len(out)} rows -> {OUT_PATH} and DuckDB table player_game_features")
    con.close()


if __name__ == "__main__":
    main()
