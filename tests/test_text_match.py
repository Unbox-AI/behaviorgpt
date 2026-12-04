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


def test_by_default_names_with_every_word_are_lifted():
    path, body = posted(SEARCH)
    assert path.endswith("/vector/search")
    assert body["boosts"] == {"semantic": 1.0, "intersection": 0.1, "fields": ["name"]}


def test_a_search_with_nothing_before_it_leans_more_on_its_words():
    # only its words to go on
    _, body = posted([[Search("eden soffa")]])
    assert body["boosts"] == {"semantic": 1.0, "intersection": 0.5, "fields": ["name"]}
    # an earlier search is a history too, and so is the one stored for a user_id
    _, body = posted([[Search("soffa"), Search("eden soffa")]])
    assert body["boosts"]["intersection"] == 0.1
    _, body = posted([[Search("eden soffa")]], user_id="u1")
    assert body["boosts"]["intersection"] == 0.1
    # a weight the caller names is used whatever came before
    _, body = posted([[Search("eden soffa")]], text_match=0.1)
    assert body["boosts"]["intersection"] == 0.1


def test_none_ranks_by_the_model_alone():
    _, body = posted(SEARCH, text_match=None)
    assert "boosts" not in body


def test_a_number_is_the_weight():
    _, body = posted(SEARCH, text_match=0.3)
    assert body["boosts"]["intersection"] == 0.3


def test_a_dict_is_sent_as_it_is():
    boosts = {"semantic": 1, "phrase": 0.1, "fields": ["name", "search_terms"]}
    _, body = posted(SEARCH, text_match=boosts)
    assert body["boosts"] == boosts


def test_not_sent_without_a_search():
    path, body = posted([[View("a")]])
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
    assert json.loads(requests[0].content)["boosts"]["intersection"] == 0.1


def test_autocomplete_sends_no_boosts():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=PAGE)

    client = UnboxAIClient("US", api_key="test", base_url="http://sdk.test/v1")
    client._http_client._transport = httpx.MockTransport(handler)
    client.autocomplete("forest wal", catalog_id="cat")
    assert all("boosts" not in json.loads(r.content) for r in requests)
