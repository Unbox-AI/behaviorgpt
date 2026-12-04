"""`text_match`: keyword matching in a search, sent as the hybrid `boosts`."""

import asyncio
import json

import httpx
import pytest

from behaviorgpt import AsyncUnboxAIClient, Search, UnboxAIClient, View

PAGE = {"products": {"items": [], "offset": 0, "limit": 10}}
SEARCH = [[View("a"), Search("forest wallpaper")]]


def posted(history, **kwargs) -> tuple[str, dict]:
    """The path and JSON body `complete` posts for `history`."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=PAGE)

    client = UnboxAIClient("US", api_key="test", base_url="http://sdk.test/v1")
    client._http_client._transport = httpx.MockTransport(handler)
    client.complete(history, catalog_id="cat", **kwargs)
    return requests[0].url.path, json.loads(requests[0].content)


def test_left_out_nothing_is_sent():
    _, body = posted(SEARCH)
    assert "boosts" not in body


def test_a_number_weighs_name_words_against_the_model():
    path, body = posted(SEARCH, text_match=0.05)
    assert path.endswith("/vector/search")
    assert body["boosts"] == {"semantic": 1.0, "union": 0.05, "fields": ["name"]}


def test_a_dict_is_sent_as_it_is():
    boosts = {"semantic": 1, "phrase": 0.1, "fields": ["name", "search_terms"]}
    _, body = posted(SEARCH, text_match=boosts)
    assert body["boosts"] == boosts


def test_not_sent_without_a_search():
    path, body = posted([[View("a")]], text_match=0.05)
    assert not path.endswith("/search")
    assert "boosts" not in body


@pytest.mark.parametrize("bad", [-0.1, 11, True])
def test_bad_weights_are_refused(bad):
    with pytest.raises(ValueError, match="text_match"):
        posted(SEARCH, text_match=bad)


def test_async_sends_it_too():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=PAGE)

    client = AsyncUnboxAIClient("US", api_key="test", base_url="http://sdk.test/v1")
    client._http_client._transport = httpx.MockTransport(handler)

    async def go():
        await client.complete(SEARCH, catalog_id="cat", text_match=0.1)
        await client.aclose()

    asyncio.run(go())
    assert json.loads(requests[0].content)["boosts"]["union"] == 0.1
