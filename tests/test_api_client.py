from src.api_client import BASE_URL, RoyalUrClient

def test_client_init():
    client = RoyalUrClient(api_key="dummy_key")
    assert client.api_key == "dummy_key"
    assert BASE_URL == "https://api.royalur.net/api/v1"

def test_headers():
    client = RoyalUrClient(api_key="test_token")
    assert client.session.headers["Authorization"] == "Bearer test_token"

