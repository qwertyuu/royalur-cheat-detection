"""Extract per-move data tagged with position-in-game, to characterize what
early/mid/end game actually look like (piece deployment, contact, bear-off
race) rather than treating a game as one aggregate number.

`states[]` schema recap (see NOTES.md):
  - type == "roll", moves == [] -> forced pass (rolled, zero legal moves).
  - type == "move" -> move.src absent = entering a new piece from off-board;
    move.dest absent = bearing a piece off (removing it, i.e. progress);
    both present = a normal on-board move; move.captured present = this
    move landed on and sent home an opponent piece.
  - Landing on a rosette grants a bonus roll for the SAME side again -
    detected structurally as two consecutive turn-events with the same
    "turn" letter (no other rule produces that pattern; a forced pass on
    value 0 still records a turn-event and the turn still passes normally).

For each turn-event we track running "pieces on board" per side (entered -
borne_off - captured_away) to get a literal occupancy curve across
normalized game time - the cleanest way to see the deployment / contact /
race-to-the-end structure of a Royal Game of Ur game.

Sampled stratified by rating decile x settings (finkel/blitz/masters3d),
same spirit as verify_luck_mechanism.py's sample_game_ids but across all
three variants since game *structure* (not skill) is the thing under study
here.
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from api_client import RoyalUrClient

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "phase_moves.parquet")

N_PER_DECILE = 20


def sample_game_ids(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for settings, sub in df.dropna(subset=["initial_rating"]).groupby("settings"):
        sub = sub.drop_duplicates(subset="game_id").copy()
        sub["decile"] = pd.qcut(sub["initial_rating"], 10, duplicates="drop")
        for _, g in sub.groupby("decile", observed=True):
            n = min(N_PER_DECILE, len(g))
            parts.append(g.sample(n=n, random_state=0))
    return pd.concat(parts)


def extract_moves(game_id: str, settings: str, states: list[dict]) -> list[dict]:
    turn_events = [s for s in states if s.get("turn") in ("L", "D")]
    n = len(turn_events)
    on_board = {"L": 0, "D": 0}
    prev_t = 0
    rows = []
    for i, s in enumerate(turn_events):
        side = s["turn"]
        other = "D" if side == "L" else "L"
        t = s.get("time")
        dt = (t - prev_t) if (t is not None and t - prev_t >= 0) else np.nan
        if t is not None:
            prev_t = t

        if s.get("type") == "roll" and s.get("moves") == []:
            move_type = "forced_pass"
            captured = False
        elif s.get("type") == "move":
            m = s.get("move", {})
            has_src = "src" in m
            has_dest = "dest" in m
            if not has_src:
                move_type = "enter"
                on_board[side] += 1
            elif not has_dest:
                move_type = "bearoff"
                on_board[side] -= 1
            else:
                move_type = "move"
            captured = "captured" in m
            if captured:
                on_board[other] -= 1
        else:
            continue

        bonus_turn = (i + 1 < n) and (turn_events[i + 1]["turn"] == side)
        roll = s.get("roll") or {}

        rows.append({
            "game_id": game_id,
            "settings": settings,
            "side": "light" if side == "L" else "dark",
            "event_index": i,
            "rel_position": i / (n - 1) if n > 1 else 0.0,
            "move_type": move_type,
            "captured": captured,
            "bonus_turn": bonus_turn,
            "decision_ms": dt,
            "roll_value": roll.get("value"),
            "pieces_on_board_mover": on_board[side],
            "pieces_on_board_total": on_board["L"] + on_board["D"],
        })
    return rows


def main():
    df = pd.read_parquet(DATA_PATH)
    sample = sample_game_ids(df)
    print(f"sampling {len(sample)} unique games across rating deciles x {sample['settings'].nunique()} variants")
    print(sample["settings"].value_counts())

    client = RoyalUrClient()
    all_rows = []
    ratings = {}
    for _, row in tqdm(sample[["game_id", "settings"]].iterrows(), total=len(sample)):
        game_id, settings = row["game_id"], row["settings"]
        try:
            full = client.game(game_id)
        except Exception as e:
            print(f"skip {game_id}: {e}")
            continue
        g = full["game"]
        states = g.get("contents", {}).get("states", [])
        all_rows.extend(extract_moves(game_id, settings, states))
        analysis = g.get("analysis") or {}
        ratings[game_id] = {
            "light_initial_rating": analysis.get("light_initial_rating"),
            "dark_initial_rating": analysis.get("dark_initial_rating"),
        }

    out = pd.DataFrame(all_rows)
    rat = pd.DataFrame.from_dict(ratings, orient="index").reset_index().rename(columns={"index": "game_id"})
    out = out.merge(rat, on="game_id", how="left")
    out["initial_rating"] = np.where(out["side"] == "light", out["light_initial_rating"], out["dark_initial_rating"])
    out = out.drop(columns=["light_initial_rating", "dark_initial_rating"])

    out.to_parquet(OUT_PATH, index=False)
    print(f"saved {len(out)} move-rows from {out['game_id'].nunique()} games -> {OUT_PATH}")
    print(out["move_type"].value_counts())


if __name__ == "__main__":
    main()
