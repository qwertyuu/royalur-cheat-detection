"""Replay cached Finkel games against RoyalUr's official solved lookup table.

For every decision, score the move actually played and every legal alternative.
The resulting per-game distribution features support detecting a player who
matches a human average error while retaining an unnatural mix of perfect moves
and deliberate misses.
"""
import os

import numpy as np
import pandas as pd
from royalur import Game, LutReader, PlayerType
from royalur.lut.board_encoder import SimpleGameStateEncoding

import game_cache

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "models", "finkel.rgu")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "move_error_features.parquet")


def light_win_value(game: Game, lut, encoder: SimpleGameStateEncoding) -> int:
    """Return solved light-win probability on the LUT's 0..65535 scale."""
    state = game.get_current_state()
    if state.is_finished():
        return 65535 if game.get_winner() == PlayerType.LIGHT else 0

    inverted = state.get_turn() != PlayerType.LIGHT
    if inverted:
        state = state.copy_inverted()
    value = lut.lookup(0, encoder.encode_game_state(state))
    return 65535 - value if inverted else value


def api_coordinates(move, turn: str) -> tuple[int | None, int | None]:
    sign = 1 if turn == "L" else -1
    src = None if move.source_piece is None else sign * (move.source_piece.path_index + 1)
    dest = None if move.dest_piece is None else sign * (move.dest_piece.path_index + 1)
    return src, dest


def replay_errors(raw_game: dict, lut, encoder: SimpleGameStateEncoding) -> dict[str, list[float]]:
    """Replay one API game and return loss in percentage points for each side."""
    game = Game.create_finkel()
    losses = {"L": [], "D": []}
    for state in raw_game.get("contents", {}).get("states", []):
        if "roll" not in state:
            continue  # terminal control state
        turn = state["turn"]
        game.roll_dice(state["roll"]["value"])
        if state.get("type") == "roll":
            continue  # forced pass

        target = state["move"]
        candidates = []
        for move in game.find_available_moves():
            copy = game.copy()
            copy.make_move(move)
            src, dest = api_coordinates(move, turn)
            candidates.append((move, src, dest, light_win_value(copy, lut, encoder)))
        chosen = [c for c in candidates if c[1] == target.get("src") and c[2] == target.get("dest")]
        if len(chosen) != 1:
            raise ValueError(f"could not map API move {target} to legal Finkel move")

        chosen_move, _, _, chosen_value = chosen[0]
        values = np.array([c[3] for c in candidates])
        loss = values.max() - chosen_value if turn == "L" else chosen_value - values.min()
        losses[turn].append(loss * 100 / 65535)
        game.make_move(chosen_move)
    return losses


def summarize(losses: list[float]) -> dict:
    values = np.asarray(losses, dtype=float)
    if not len(values):
        return dict(n_scored_moves=0, reconstructed_mean_move_delta=np.nan,
                    optimal_move_rate=np.nan, p90_move_loss=np.nan,
                    large_error_rate=np.nan, move_loss_std=np.nan)
    return {
        "n_scored_moves": len(values),
        "reconstructed_mean_move_delta": values.mean(),
        "optimal_move_rate": (values <= 1e-12).mean(),
        "p90_move_loss": np.quantile(values, 0.90),
        "large_error_rate": (values >= 1.0).mean(),
        "move_loss_std": values.std(ddof=1) if len(values) > 1 else 0.0,
    }


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing solved model: {MODEL_PATH}")
    con = game_cache.connect()
    raw = game_cache.get_raw(con.execute("SELECT game_id FROM raw_games").df()["game_id"].tolist(), con)
    con.close()
    finkel = {game_id: game for game_id, game in raw.items() if game.get("settings") == "finkel"}
    print(f"loading solved Finkel model; replaying {len(finkel)} cached Finkel games")
    lut = LutReader(MODEL_PATH).read()
    encoder = SimpleGameStateEncoding()

    rows, failures = [], []
    for game_id, game in finkel.items():
        try:
            losses = replay_errors(game, lut, encoder)
        except Exception as exc:
            failures.append((game_id, str(exc)))
            continue
        analysis = game.get("analysis") or {}
        for turn, side in (("L", "light"), ("D", "dark")):
            rows.append({
                "game_id": game_id,
                "side": side,
                "api_mean_move_delta": analysis.get(f"{side}_mean_move_delta"),
                **summarize(losses[turn]),
            })

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PATH, index=False)
    valid = out.dropna(subset=["api_mean_move_delta", "reconstructed_mean_move_delta"])
    correlation = valid["api_mean_move_delta"].corr(valid["reconstructed_mean_move_delta"])
    mae = (valid["api_mean_move_delta"] - valid["reconstructed_mean_move_delta"]).abs().mean()
    print(f"saved {len(out)} player-games -> {OUT_PATH}")
    print(f"validation: n={len(valid)} correlation={correlation:.4f} mean_abs_error={mae:.4f}")
    print(f"replay failures: {len(failures)}")
    for game_id, reason in failures[:5]:
        print(f"  {game_id}: {reason}")


if __name__ == "__main__":
    main()
