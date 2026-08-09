"""Geometry-free risk-exposure feature: for each path position, what
fraction of pieces that land there are eventually captured before moving
away again? Then score each player-game by the average historical hazard
of the squares they chose to land on - a "did you play into historically
dangerous squares" signal, independent of whether you got unlucky and
were actually captured in this specific game.

No board geometry (rosette positions etc.) is assumed - verified
empirically first (1,742/1,742 real captures satisfy captured == -dest),
so "was this landing eventually captured" can be tracked purely from the
move sequence: watch for a future opponent move whose `captured` field
matches this landing's position exactly.
"""
import os
from collections import defaultdict

import duckdb
import pandas as pd
from tqdm import tqdm

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "royalur.duckdb")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "player_game_risk.parquet")


def replay_game(states: list[dict]) -> tuple[list[tuple], dict]:
    """returns (landing_events, per_side_move_counts) where landing_events is
    a list of (side, position, outcome) - outcome is 'captured' or 'survived'."""
    occupant_landing_idx: dict[tuple, int] = {}  # (side, position) -> index into landings
    landings: list[dict] = []  # {side, position, outcome}
    move_idx = defaultdict(int)

    for s in states:
        if s.get("type") != "move":
            continue
        side = s["turn"]
        other = "D" if side == "L" else "L"
        move = s["move"]
        move_idx[side] += 1

        if "captured" in move:
            key = (other, move["captured"])
            if key in occupant_landing_idx:
                landings[occupant_landing_idx[key]]["outcome"] = "captured"
                del occupant_landing_idx[key]

        if "src" in move:
            key = (side, move["src"])
            if key in occupant_landing_idx:
                landings[occupant_landing_idx[key]]["outcome"] = "survived"
                del occupant_landing_idx[key]

        if "dest" in move:
            key = (side, move["dest"])
            landings.append({"side": side, "position": move["dest"], "outcome": "survived", "own_move_no": move_idx[side]})
            occupant_landing_idx[key] = len(landings) - 1
            # note: default outcome is "survived" (right-censored if never resolved by game end)

    return landings, dict(move_idx)


def main():
    con = duckdb.connect(DB_PATH)
    rows = con.execute("SELECT game_id, raw_json FROM raw_games").fetchall()
    print(f"replaying {len(rows)} cached games")

    hazard_counts = defaultdict(lambda: [0, 0])  # abs(position) -> [captured, total]
    per_game_landings = {}

    import json
    for game_id, raw in tqdm(rows):
        g = json.loads(raw)
        states = g.get("contents", {}).get("states", [])
        landings, move_counts = replay_game(states)
        per_game_landings[game_id] = landings
        for l in landings:
            p = abs(l["position"])
            hazard_counts[p][1] += 1
            if l["outcome"] == "captured":
                hazard_counts[p][0] += 1

    hazard = {p: c / t for p, (c, t) in hazard_counts.items() if t >= 20}
    print("\nempirical capture hazard by |position| (min 20 landings observed):")
    for p in sorted(hazard):
        c, t = hazard_counts[p]
        print(f"  |pos|={p:3d}  hazard={hazard[p]:.3f}  (n={t})")

    rows_out = []
    for game_id, landings in per_game_landings.items():
        by_side = defaultdict(list)
        for l in landings:
            p = abs(l["position"])
            if p in hazard:
                by_side[l["side"]].append(hazard[p])
        for turn, side_name in [("L", "light"), ("D", "dark")]:
            vals = by_side[turn]
            if vals:
                rows_out.append({
                    "game_id": game_id, "side": side_name,
                    "n_landings": len(vals),
                    "chosen_risk_score": sum(vals) / len(vals),
                })

    out = pd.DataFrame(rows_out)
    out.to_parquet(OUT_PATH, index=False)
    con.execute("CREATE OR REPLACE TABLE player_game_risk AS SELECT * FROM out")
    print(f"\nsaved {len(out)} rows -> {OUT_PATH} and DuckDB table player_game_risk")


if __name__ == "__main__":
    main()
