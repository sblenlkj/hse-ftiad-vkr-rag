"""HTTP adapter unit tests; no network calls."""
from unittest.mock import Mock

import pytest
import requests

from vkr_searcher.application.preprocessing.parsing.searcher import API_URL, HSEClient


def fake_client(status=200, content=None):
    session = Mock(spec=requests.Session)
    session.headers = {}
    response = Mock(spec=requests.Response)
    response.status_code = status
    response.url = API_URL
    response.json.return_value = {"data": []} if content is None else content
    session.get.return_value = response
    return HSEClient(delay=1.0, session=session), session, response


def test_hse_client_get_json():
    client, session, _ = fake_client()

    payload = client.get(API_URL, params={"page": 1})

    assert payload == {"data": []}
    session.get.assert_called_once_with(
        API_URL, params={"page": 1}, timeout=35, allow_redirects=True
    )


@pytest.mark.parametrize("status", [403, 429])
def test_hse_client_stops_on_denied_response(status):
    client, _, _ = fake_client(status=status)
    with pytest.raises(RuntimeError, match="Stop and verify access"):
        client.get(API_URL)


def test_hse_client_rejects_external_host():
    client, session, _ = fake_client()
    with pytest.raises(ValueError, match="outside allowed HSE host"):
        client.get("https://example.com/data")
    session.get.assert_not_called()


def test_hse_client_rejects_non_json_response():
    client, _, response = fake_client()
    response.json.side_effect = ValueError("invalid JSON")
    response.headers = {"Content-Type": "text/html"}
    with pytest.raises(RuntimeError, match="non-JSON"):
        client.get(API_URL)


def test_hse_client_rejects_redirect_outside_hse():
    client, _, response = fake_client()
    response.url = "https://example.com/redirect"
    with pytest.raises(ValueError, match="redirect outside HSE"):
        client.get(API_URL)


def test_hse_client_rejects_invalid_delay():
    with pytest.raises(ValueError, match="delay"):
        HSEClient(delay=0)
