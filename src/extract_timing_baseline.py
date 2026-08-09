"""Establish the normal-play baseline for per-move decision time, before
trying to use timing as a second cheat-detection signal.

`states[].time` is cumulative ms since game start. Per-move decision time
for the acting side = time[i] - time[i-1] (time[-1] = 0). Split into:
  - "forced" turns (type == "roll", no legal move - zero decision to make,
    so this is close to a pure system/network latency floor)
  - "decision" turns (type == "move" - an actual choice was made)

Reuses the same stratified 10-decile x 60-game Finkel sample as
verify_luck_mechanism.py (same random_state, so it's the same games).
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from api_client import RoyalUrClient
from verify_luck_mechanism import sample_game_ids

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "timing_sample.parquet")


def quantization_tightness(times: np.ndarray, lo: float = 300, hi: float = 1500) -> tuple[float, float]:
    """Fit times to the best-matching integer-multiple base period in [lo, hi]ms.
    Returns (period, tightness) where tightness = resid_std / (period/2):
    ~0 = response times cluster tightly on exact multiples of a fixed tick
    (polling/scripted behavior); ~0.5+ = no periodic structure (real humans)."""
    if len(times) < 10:
        return np.nan, np.nan
    best = None
    for period in np.arange(lo, hi, 1):
        n = np.maximum(np.round(times / period), 1)
        resid = times - n * period
        score = np.mean(resid ** 2)
        if best is None or score < best[1]:
            best = (period, score)
    period = best[0]
    n = np.maximum(np.round(times / period), 1)
    resid = times - n * period
    return period, resid.std() / (period / 2)


def compute_side_timing(states: list[dict]) -> dict:
    prev_t = 0
    decision_ms = {"L": [], "D": []}
    forced_ms = {"L": [], "D": []}
    for s in states:
        turn = s.get("turn")
        t = s.get("time")
        if turn not in ("L", "D") or t is None:
            continue
        dt = t - prev_t
        prev_t = t
        if dt < 0:
            continue  # defensive: skip any out-of-order/garbage entries
        if s.get("type") == "move":
            decision_ms[turn].append(dt)
        elif s.get("type") == "roll":
            forced_ms[turn].append(dt)

    out = {}
    for side, key in [("L", "light"), ("D", "dark")]:
        dvals = np.array(decision_ms[side], dtype=float)
        fvals = np.array(forced_ms[side], dtype=float)
        period, tightness = quantization_tightness(dvals)
        out[key] = {
            "n_decisions": len(dvals),
            "median_decision_ms": np.median(dvals) if len(dvals) else np.nan,
            "cv_decision": (np.std(dvals) / np.mean(dvals)) if len(dvals) > 1 and np.mean(dvals) > 0 else np.nan,
            "n_forced": len(fvals),
            "median_forced_ms": np.median(fvals) if len(fvals) else np.nan,
            "quant_period_ms": period,
            "quant_tightness": tightness,
        }
    return out


def main():
    df = pd.read_parquet(DATA_PATH)
    sample = sample_game_ids(df)
    print(f"fetching full move records for {len(sample)} games")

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
        timing = compute_side_timing(states)
        analysis = g.get("analysis") or {}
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
    print(f"saved {len(out)} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
