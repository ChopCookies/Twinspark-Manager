"""What a request gets while its model is not loaded because something else has the Sparks (docs/gateway.md)."""

from __future__ import annotations

import json

import httpx
import pytest

from twinspark.controller import kits as kit_ctl
from twinspark.controller.keys import KeyStore, digest
from twinspark.gateway.app import build_gateway_app
from twinspark.gateway.gateway import Gateway
from twinspark.gateway.state import apply_state, export_state
from twinspark.schemas.config import GatewaySettings
from twinspark.schemas.enums import Topology

from .conftest import draft
from .test_diffusion import image_draft
from .test_gateway_agents import response

CHAT = {"model": "default", "messages": [{"role": "user", "content": "hello"}]}


def client_of(gw, token="tsk_agent"):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=build_gateway_app(gw)), base_url="http://gw",
                             headers={"authorization": f"Bearer {token}"})


@pytest.fixture
def away():
    """The chat model ``default`` had to make room for a model that makes video."""
    asked = []

    async def backend(request):
        asked.append((request.url.host, json.loads(request.content)["model"]))
        return response(body={"choices": []})
    gw = Gateway(None, "backend-key", client=httpx.AsyncClient(transport=httpx.MockTransport(backend)))
    gw.set_keys([{"id": "agent", "sha256": digest("tsk_agent"), "aliases": []},
                 {"id": "people", "sha256": digest("tsk_people"), "aliases": [], "busy_reply": "message"},
                 {"id": "coder-only", "sha256": digest("tsk_coder"), "aliases": ["coder"]}], managed=True)
    gw.set_route("video", ["http://clips"], "clips-model", "r2", media="video")
    gw.set_known({"default": None, "video": "video", "image": "image"})
    gw.asked = asked
    return gw


async def test_an_agent_gets_an_error_that_says_what_the_sparks_do_and_when_to_come_back(away):
    async with client_of(away) as c:
        r = await c.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 503 and r.headers["retry-after"] == "30"
        err = r.json()["error"]
        assert err["code"] == "twinspark_unavailable"
        assert err["message"] == ("The Sparks are running a video model right now, so 'default' is not loaded. "
                                  "Try again later.")
        assert (await c.post("/v1/chat/completions", json={"messages": []})).status_code == 503     # "default" meant
        r = await c.post("/v1/images/generations", json={"prompt": "a cat"})
        assert r.status_code == 503 and "'image' is not loaded" in r.json()["error"]["message"]
        # a name nobody here ever had is still a mistake worth correcting, and the wrong kind of work too
        assert (await c.post("/v1/chat/completions", json={**CHAT, "model": "gpt-9"})).status_code == 404
        r = await c.post("/v1/images/generations", json={"model": "default", "prompt": "a cat"})
        assert r.status_code == 400 and r.json()["error"]["code"] == "wrong_model_kind"
    async with client_of(away, "tsk_coder") as c:
        assert (await c.post("/v1/chat/completions", json=CHAT)).status_code == 403
        assert (await c.get("/v1/models")).json()["data"] == []


async def test_a_chat_app_keeps_its_model_in_the_list_and_shows_a_sentence(away):
    async with client_of(away, "tsk_people") as c:
        listed = {m["id"]: m["twinspark"]["status"] for m in (await c.get("/v1/models")).json()["data"]}
        assert listed == {"video": "serving", "default": "idle"}
        assert (await c.get("/v1/models/default")).json()["id"] == "default"
        r = await c.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 200 and r.headers["x-twinspark-busy"] == "1"
        doc = r.json()
        assert doc["object"] == "chat.completion" and doc["model"] == "default"
        assert doc["choices"][0]["finish_reason"] == "stop"
        assert doc["choices"][0]["message"] == {
            "role": "assistant", "content": "The Sparks are running a video model right now, so 'default' is not "
                                            "loaded. Please try again later."}
        away.configure({"busy_message": "sparks are doing other stuff right now, try again later"})
        stream = {**CHAT, "stream": True, "stream_options": {"include_usage": True}}
        r = await c.post("/v1/chat/completions", json=stream)
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [line[6:] for line in r.text.split("\n\n") if line]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        assert "".join(ch["delta"].get("content", "") for e in chunks for ch in e["choices"]) == \
            "sparks are doing other stuff right now, try again later"
        assert chunks[1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["total_tokens"] == 0
        # whoever asks for JSON or for something else than a chat cannot use a sentence
        wants_json = {**CHAT, "response_format": {"type": "json_schema", "json_schema": {}}}
        assert (await c.post("/v1/chat/completions", json=wants_json)).status_code == 503
        assert (await c.post("/v1/embeddings", json={"model": "default", "input": "x"})).status_code == 503


async def test_during_the_switch_and_after_a_crash_the_sentence_fits(away):
    away.clear_route("video")
    away.set_route("default", ["http://chat"], "chat-model", "r1")
    away.begin_drain("default")
    async with client_of(away, "tsk_people") as c:
        def said(r):
            return r.json()["choices"][0]["message"]["content"]
        assert said(await c.post("/v1/chat/completions", json=CHAT)).startswith("The Sparks are switching models")
        away.cancel_drain("default")
        away.mark_down("default", "container ts-chat exited on http://127.0.0.1:18000")
        assert said(await c.post("/v1/chat/completions", json=CHAT)) == \
            "'default' is not working right now. Please try again later."
    async with client_of(away) as c:
        assert "exited" in (await c.post("/v1/chat/completions", json=CHAT)).json()["error"]["message"]


async def test_the_fallback_answers_the_whole_time_another_model_runs(away):
    away.configure({"fallbacks": {"default": {"url": "https://api.example.com/v1", "model": "small"}}},
                   fallback_api_key="ext")
    async with client_of(away, "tsk_people") as c:
        r = await c.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 200 and r.headers["x-twinspark-fallback"] == "external"
        assert "x-twinspark-busy" not in r.headers and away.asked == [("api.example.com", "small")]
        # also while another chat model took the place of "default": that is what the fallback was set for
        away.clear_route("video")
        away.set_route("coder", ["http://coder"], "coder-model")
        away.configure({"fallbacks": {"default": {"alias": "coder"}}})
        r = await c.post("/v1/chat/completions", json=CHAT)
        assert r.headers["x-twinspark-fallback"] == "alias:coder" and away.asked[-1] == ("coder", "coder-model")
        # without a fallback the client should notice that another model answers now
        away.configure({})
        assert (await c.post("/v1/chat/completions", json=CHAT)).status_code == 404


async def test_a_gateway_in_its_own_process_answers_the_same(away):
    away.configure({"busy_message": "later"})
    other = Gateway(None, "backend-key")
    apply_state(other, json.loads(json.dumps(export_state(away, 1))))
    assert other.known == away.known
    async with client_of(other, "tsk_people") as c:
        assert (await c.post("/v1/chat/completions", json=CHAT)).json()["choices"][0]["message"]["content"] == "later"
    old = {k: v for k, v in export_state(away, 2).items() if k != "known"}      # written by an older controller
    apply_state(other, old)
    assert other.known == away.known


async def test_the_controller_names_the_aliases_of_its_pinned_profiles(cluster):
    c = cluster.controller
    assert c.gateway.known == {}
    c.create_profile(draft("chat", Topology.SINGLE_A, repo="org/chat"))
    c.create_profile(image_draft("pics"))
    assert c.gateway.known == {"default": None, "image": "image"}
    for name in ("chat", "pics"):
        job = await cluster.wait_job((await c.activate(name)).job_id)
        assert job.state.value == "completed", job.error
    assert "default" not in c.gateway.routes
    _, rec = c.create_key("friends", busy_reply="message")
    async with client_of(c.gateway, c.gateway.inference_api_key) as h:
        r = await h.post("/v1/chat/completions", json=CHAT)
        assert r.status_code == 503 and "running a picture model" in r.json()["error"]["message"]
    c.gateway.known = {}
    c.publish_known_aliases()                                       # what a restarted controller does
    assert c.gateway.known == {"default": None, "image": "image"}
    c.delete_profile("chat")
    assert c.gateway.known == {"image": "image"}
    assert c.set_key_busy_reply(rec["id"], "error")["busy_reply"] == "error"


async def test_a_kits_alias_is_known_after_the_kit_has_gone(cluster, monkeypatch):
    async def probe(url, timeout=5.0):
        return True, "kit-model"
    monkeypatch.setattr(kit_ctl, "probe", probe)
    c = cluster.controller
    await kit_ctl.handover(c, "mia-qwen3.8-flash-next-tensorfold")
    assert c.gateway.known == {"default": None, "qwen": None}
    c.gateway.known = {}
    c.publish_known_aliases()                                       # no profile has this alias
    assert c.gateway.known == {"default": None, "qwen": None}


def test_a_key_carries_its_reply_through_the_api_and_the_store(cluster):
    from fastapi.testclient import TestClient

    from twinspark.controller.app import create_app
    api = TestClient(create_app(cluster.controller, "mgmt-key"), headers={"x-api-key": "mgmt-key"})
    made = api.post("/api/v1/keys", json={"name": "webui", "busy_reply": "message"}).json()
    assert made["busy_reply"] == "message"
    assert api.post("/api/v1/keys", json={"name": "x", "busy_reply": "poem"}).status_code == 422
    assert api.post("/api/v1/keys", json={"name": "hermes"}).json()["busy_reply"] == "error"
    assert api.patch(f"/api/v1/keys/{made['id']}", json={"busy_reply": "error"}).json()["busy_reply"] == "error"
    assert api.patch("/api/v1/keys/none", json={"busy_reply": "error"}).status_code == 404
    assert next(k for k in api.get("/api/v1/keys").json() if k["id"] == made["id"])["busy_reply"] == "error"
    settings = api.get("/api/v1/gateway").json()["settings"]
    assert settings["busy_message"] == ""
    saved = api.put("/api/v1/gateway", json={**settings, "busy_message": "  back soon "}).json()
    assert saved["settings"]["busy_message"] == "back soon"
    assert cluster.controller.gateway.settings["busy_message"] == "back soon"
    with pytest.raises(ValueError):
        GatewaySettings(busy_message="x" * 501)


def test_an_unknown_reply_is_refused_before_a_key_exists(cluster):
    store = KeyStore(cluster.controller.store)
    before = len(store.records())
    with pytest.raises(ValueError, match="busy_reply"):
        store.create("x", busy_reply="poem")
    with pytest.raises(ValueError, match="busy_reply"):
        store.set_busy_reply("default", "poem")
    with pytest.raises(KeyError):
        store.set_busy_reply("nobody", "error")
    assert len(store.records()) == before
