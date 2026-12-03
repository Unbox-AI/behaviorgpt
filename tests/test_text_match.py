"""`text_match`: the full-text booster of a search, sent only to search."""

import asyncio
import json

import httpx
import pytest

from behaviorgpt import AsyncUnboxAIClient, Search, UnboxAIClient, View

PAGE = {"products": {"items": [], "offset": 0, "limit": 10}}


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


SEARCH = [[View("a"), Search("forest wallpaper")]]


def test_left_out_the_deployment_decides():
    _, body = posted(SEARCH)
    assert "fulltext_match_booster" not in body


@pytest.mark.parametrize("on", [True, False])
def test_on_or_off(on):
    path, body = posted(SEARCH, text_match=on)
    assert path.endswith("/search")
    assert body["fulltext_match_booster"] == {"enabled": on}


def test_a_number_is_the_text_weight():
    _, body = posted(SEARCH, text_match=0.6)
    assert body["fulltext_match_booster"] == {
        "enabled": True,
        "config": {"text_weight": 0.6},
    }


def test_not_sent_without_a_search():
    path, body = posted([[View("a")]], text_match=True)
    assert not path.endswith("/search")
    assert "fulltext_match_booster" not in body


@pytest.mark.parametrize("weight", [-0.1, 2.5])
def test_weight_out_of_range_is_refused(weight):
    with pytest.raises(ValueError, match="text_match"):
        posted(SEARCH, text_match=weight)


def test_async_sends_it_too():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=PAGE)

    client = AsyncUnboxAIClient("US", api_key="test", base_url="http://sdk.test/v1")
    client._http_client._transport = httpx.MockTransport(handler)

    async def go():
        await client.complete(SEARCH, catalog_id="cat", text_match=0.3)
        await client.aclose()

    asyncio.run(go())
    body = json.loads(requests[0].content)
    assert body["fulltext_match_booster"]["config"] == {"text_weight": 0.3}
