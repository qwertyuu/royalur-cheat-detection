import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.royalur.net/api/v1"


class RoyalUrClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ["ROYALUR_API_KEY"]
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {self.api_key}"

    def _get(self, path: str, params: dict | None = None) -> dict:
        url = f"{BASE_URL}{path}"
        while True:
            resp = self.session.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", "5"))
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()

    def me(self) -> dict:
        return self._get("/me")

    def games(self, season: str | None = None, settings: str | None = None,
              mode: str | None = None, before_game: str | None = None,
              limit: int = 200) -> dict:
        # NOTE: the `season` query param is currently ignored server-side
        # (verified empirically 2026-08-08 - filtered and unfiltered calls
        # return identical results). Use `mode` + `settings` instead, and
        # filter/derive season from the returned `season` field client-side.
        params = {"limit": limit}
        if settings:
            params["settings"] = settings
        if mode:
            params["mode"] = mode
        if before_game:
            params["before_game"] = before_game
        return self._get("/games", params=params)

    def game(self, game_public_id: str) -> dict:
        return self._get(f"/games/{game_public_id}")

    def user(self, user_public_id: str) -> dict:
        return self._get(f"/users/{user_public_id}")

    def user_by_username(self, username: str) -> dict:
        return self._get(f"/users/by_username/{username}")

    def rating_history(self, user_public_id: str, season: str) -> dict:
        return self._get(f"/users/{user_public_id}/rating_history", params={"season": season})

    def leaderboard(self, season: str) -> dict:
        return self._get("/leaderboard", params={"season": season})
