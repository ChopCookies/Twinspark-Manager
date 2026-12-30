"""Models that speak (engine ``vllm-omni``, media ``audio``): staging a repository with its sound decoder in a
folder, the image check, the start command, the sentence said after the start, and the gateway's speech
endpoint. The engine is a small stand-in with the answers of vLLM-Omni 0.34's own speech server."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from twinspark.agent import probe
from twinspark.controller import imagecheck, media, pinning
from twinspark.controller.integrations import alias_rows, export_client
from twinspark.controller.launch import LaunchPlanner
from twinspark.cookbook import _files, build_draft, list_recipes, recipe_modes
from twinspark.cookbook.catalog import version_tuple
from twinspark.gateway.app import build_gateway_app
from twinspark.gateway.gateway import Gateway
from twinspark.gateway.state import apply_state, export_state
from twinspark.resolver import resolve_hf_revision, spec_from_resolved
from twinspark.schemas.enums import Topology
from twinspark.schemas.profile import ProfileDraft
from twinspark.weights import select_files, snapshot_complete, write_manifest

from .conftest import SHA, draft, identity
from .test_diffusion import GIB, _hub, image_draft
from .test_schemas_and_plan import rev_for

RECIPE = "qwen3-tts-1.7b"
TTS = "Qwen3TTSForConditionalGeneration"
FILES = {"README.md": 9, "config.json": 9, "generation_config.json": 9, "merges.txt": 9, "vocab.json": 9,
         "tokenizer_config.json": 9, "preprocessor_config.json": 9, "model.safetensors": 4 * GIB,
         "speech_tokenizer/config.json": 9, "speech_tokenizer/model.safetensors": GIB}
WAV = b"RIFF\x24\x10\0\0WAVEfmt " + b"\0\1" * 2048


def speech_draft(name="voice", alias="speech", repo="org/voice", **kw):
    return image_draft(name, alias=alias, kind="audio", repo=repo, **kw)


# ---------------------------------------------------------------------------------------------- staging and pinning


def test_the_sound_decoder_in_its_folder_is_staged_and_counted(tmp_path):
    siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in FILES.items()]
    include = build_draft(RECIPE).advanced.download_include
    files = select_files(siblings, include)
    assert set(files) == set(FILES) - {"README.md"}
    snap = tmp_path / SHA
    for n in files:
        (snap / n).parent.mkdir(parents=True, exist_ok=True)
        (snap / n).write_bytes(b"x")
    write_manifest(snap, dict.fromkeys(files, 1), include=include)
    assert snapshot_complete(snap, include)
    (snap / "speech_tokenizer/model.safetensors").unlink()
    assert not snapshot_complete(snap, include)

    hub = [{"rfilename": n, "size": s} for n, s in FILES.items()]
    docs = {"config.json": {"architectures": [TTS], "talker_config": {}}}        # no layers where an LLM has them
    r = resolve_hf_revision("org/voice@main", client=_hub(hub, docs), include=include)
    assert r["weight_bytes"] == 5 * GIB
    spec = spec_from_resolved(r, "audio")
    assert spec.architectures == (TTS,) and spec.weight_bytes == 5 * GIB
    assert resolve_hf_revision("org/voice@main", client=_hub(hub, docs))["weight_bytes"] == 4 * GIB


async def test_a_speech_model_pins_in_either_layout_and_is_listed_for_what_it_is(cluster, monkeypatch):
    c = cluster.controller

    async def registry(*a, **k):
        return {"image": "vllm/vllm-omni", "digest": "sha256:" + "9" * 64, "source": "registry", "versions": {}}
    monkeypatch.setattr(pinning, "_registry_image", registry)
    for name, resolved in (("own", {"config": {"architectures": [TTS]}}),
                           ("pipe", {"config": None, "diffusers": {"_class_name": "StableAudioPipeline"}})):
        monkeypatch.setattr(pinning, "resolve_hf_revision",
                            lambda *a, _r=resolved, **k: {"revision": SHA, "weight_bytes": 5 * GIB, **_r})
        c.create_profile(speech_draft(name, alias=name, repo=f"org/{name}").model_copy(
            update={"image_hint": "vllm/vllm-omni:v0.34.0"}))
        await c.pin_profile(name)
        assert c.profile_fit(name)["media"] == "audio"
    assert c.gateway.known["own"] == "audio"
    job = await cluster.wait_job((await c.activate("own")).job_id)
    assert job.state.value == "completed", job.error
    assert "makes speech" in next(s.message for s in job.steps if s.stage == "validating")
    row = next(r for r in alias_rows(c) if r["alias"] == "own")
    assert row["media"] == "audio" and row["status"] == "serving"
    with pytest.raises(ValueError, match="makes speech"):
        export_client(c, "opencode", "own", "http://localhost:8000/v1")


def test_the_image_check_asks_the_registry_speech_models_are_in():
    part = SimpleNamespace(draft=speech_draft())
    spec = SimpleNamespace(architectures=(TTS,))
    req = imagecheck.requirements(part, ["vllm", "serve", "/x", "--omni"], spec)
    caps = {"engine": "vllm-omni", "flags": ["omni"], "architectures": ["WanPipeline"], "omni_architectures": [TTS]}
    assert imagecheck.compare(caps, req) == []
    assert "cannot load" in imagecheck.compare({**caps, "omni_architectures": ["Other"]}, req)[0]
    # an answer kept from before this was asked, or from an agent that was not updated, decides nothing
    assert imagecheck.compare({k: v for k, v in caps.items() if k != "omni_architectures"}, req) == []
    # and a speech model in a picture profile is still refused
    pictures = imagecheck.requirements(SimpleNamespace(draft=image_draft()), ["vllm", "serve", "/x", "--omni"], spec)
    assert "cannot load" in imagecheck.compare(caps, pictures)[0]
    compile(probe.SCRIPTS["vllm-omni"], "probe", "exec")
    line = 'TWINSPARK-PROBE {"engine": "vllm-omni", "omni_architectures": ["a", 1]}'
    assert probe.parse(line)["omni_architectures"] == ["a", "1"]


# ---------------------------------------------------------------------------------------------- the engine


class Voice:
    def __init__(self):
        self.seen, self.sound, self.voices = [], WAV, ["aiden", "default", "ryan"]
        self.app = Starlette(routes=[Route("/v1/audio/voices", self.listed),
                                     Route("/v1/audio/speech", self.speech, methods=["POST"])])

    async def listed(self, request):
        self.seen.append(("voices", request.headers.get("authorization")))
        return JSONResponse({"voices": self.voices, "uploaded_voices": []})

    async def speech(self, request):
        body = await request.json()
        self.seen.append(body)
        if body.get("voice") == "alloy":
            return JSONResponse({"error": {"message": "Invalid voice 'alloy'"}}, status_code=400)
        return Response(self.sound, media_type="audio/wav")


@pytest.fixture
def voice():
    engine = Voice()

    class Router(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.url.host != "voice":
                raise httpx.ConnectError("no such engine", request=request)
            return await httpx.ASGITransport(app=engine.app).handle_async_request(request)
    engine.client = httpx.AsyncClient(transport=Router())
    return engine


@pytest.fixture
def gateway(voice):
    gw = Gateway("client-key", "backend-key", client=voice.client)
    gw.set_route("speech", ["http://voice"], "voice-model", "r1", media="audio")
    gw.set_route("default", ["http://chat"], "chat-model", "r2")
    return gw


def client_of(gw):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=build_gateway_app(gw)), base_url="http://gw",
                             headers={"authorization": "Bearer client-key"})


async def test_text_goes_in_and_sound_comes_out(gateway, voice):
    async with client_of(gateway) as c:
        r = await c.post("/v1/audio/speech", json={"model": "speech", "input": "Moin", "voice": "ryan"})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content == WAV
        assert voice.seen[-1] == {"model": "voice-model", "input": "Moin", "voice": "ryan"}
        assert (await c.post("/v1/audio/speech", json={"input": "no model named"})).status_code == 200
        r = await c.post("/v1/audio/speech", json={"input": "x", "voice": "alloy"})
        assert r.status_code == 400 and "Invalid voice" in r.text                       # the engine's own words
        r = await c.post("/v1/audio/speech", json={"model": "default", "input": "x"})
        assert r.status_code == 400 and "does not make speech" in r.text
        r = await c.post("/v1/chat/completions", json={"model": "speech", "messages": []})
        assert r.status_code == 400 and "makes speech: use /v1/audio/speech" in r.text
        assert next(m for m in (await c.get("/v1/models")).json()["data"] if m["id"] == "speech")["type"] == "audio"
    usage = {(u["alias"], u["requests"], u["completion_tokens"]) for u in gateway.take_usage()["rows"]}
    assert usage == {("speech", 3, 0)}
    assert gateway.routes["speech"].inflight == 0


async def test_a_voice_sample_comes_with_the_request_never_as_a_path_or_an_address(gateway, voice):
    async with client_of(gateway) as c:
        for sample in ("file:///etc/passwd", "/etc/passwd", "http://10.0.0.1/a.wav",
                       ["data:audio/wav;base64,UklG", "/x"], {"url": "http://10.0.0.1"}, [["/x"]]):
            for field in ("ref_audio", "ref_audio_2"):
                r = await c.post("/v1/audio/speech", json={"input": "x", field: sample})
                assert r.status_code == 400 and r.json()["error"]["param"] == field, sample
        assert voice.seen == []
        r = await c.post("/v1/audio/speech", json={"input": "x", "ref_audio": "data:audio/wav;base64,UklG"})
        assert r.status_code == 200
        # storing voices on the Spark and the batch endpoint stay closed
        for path in ("voices", "speech/batch", "generate"):
            assert (await c.post(f"/v1/audio/{path}", json={})).status_code == 404


async def test_the_voices_are_the_running_models(gateway, voice):
    async with client_of(gateway) as c:
        assert (await c.get("/v1/audio/voices")).json()["voices"] == ["aiden", "default", "ryan"]
        assert (await c.get("/v1/audio/voices?model=speech")).status_code == 200
        assert (await c.get("/v1/audio/voices?model=default")).status_code == 404
        assert voice.seen[0] == ("voices", "Bearer backend-key")
        assert (await c.get("/v1/audio/voices", headers={"authorization": "Bearer nope"})).status_code == 401
        gateway.routes["speech"].backends = ["http://gone", "http://voice"]
        assert (await c.get("/v1/audio/voices")).status_code == 200
        gateway.routes["speech"].backends = ["http://gone"]
        assert (await c.get("/v1/audio/voices")).status_code == 502
        gateway.remove_route("speech")
        assert (await c.get("/v1/audio/voices")).status_code == 404
        gateway.set_known({"speech": "audio", "default": None})
        r = await c.post("/v1/audio/speech", json={"input": "x"})
        assert r.status_code == 503 and "'speech' is not loaded" in r.text


def test_the_standalone_gateway_knows_the_speech_model(gateway):
    other = Gateway("client-key", "backend-key")
    apply_state(other, json.loads(json.dumps(export_state(gateway, 1))))
    assert other.routes["speech"].media == "audio"


async def test_the_check_after_the_start_says_a_sentence(voice):
    async def check():
        return await media.smoke_test(voice.client, "http://voice", "voice-model", "audio", {})
    assert (await check()).startswith("test sentence in")
    assert voice.seen[-1]["voice"] == "aiden" and voice.seen[-1]["response_format"] == "wav"
    voice.voices = []
    assert (await check()).startswith("test sentence") and "voice" not in voice.seen[-1]
    voice.sound = b"RIFF"
    with pytest.raises(RuntimeError, match="no sound in it"):
        await check()
    voice.voices = ["alloy"]
    with pytest.raises(RuntimeError, match="returned 400: .*Invalid voice"):
        await check()


# ---------------------------------------------------------------------------------------------- the recipe


def test_the_recipe_reserves_far_less_than_the_engine_would(controller_config):
    row = next(r for r in list_recipes() if r["name"] == RECIPE)
    assert row["verification"] == "experimental" and row["media"] == "audio" and not row["measured"]
    assert any("GB10" in n and "docs/diffusion.md" in n for n in row["notes"])
    for mode in recipe_modes(_files()[RECIPE])[0]:
        d = build_draft(RECIPE, mode=mode)
        assert d.simple.aliases == ["speech"] and version_tuple(d.source["min_twinspark"]) >= (0, 9, 0)
        d.identity = identity(d.simple.model, d.simple.quantization)
        plan = LaunchPlanner(controller_config).plan(rev_for(d), d.advanced.gpu_memory_utilization)
        argv = plan.containers[0].command
        stages = json.loads(argv[argv.index("--stage-overrides") + 1])
        # both stages together stay below what TwinSpark makes sure is free before the start
        assert set(stages) == {"0", "1"}
        assert sum(s["gpu_memory_utilization"] for s in stages.values()) < d.advanced.gpu_memory_utilization
        assert "--enforce-eager" not in argv and "--gpu-memory-utilization" not in argv
        assert all(s.get("enforce_eager", False) is (mode != "graphs") for s in stages.values())
        assert all("enforce_eager" not in s for s in d.advanced.extra_vllm_flags["stage-overrides"].values())
        assert plan.route_media == {"speech": "audio"} and any("per stage" in n for n in plan.notes)
        assert plan.model_requirements[0]["include"] == ["speech_tokenizer/*"]


def test_a_speech_model_beside_a_language_model_on_the_other_spark():
    split = draft("both", Topology.SINGLE_A, repo="org/chat").model_dump(mode="json")
    split["simple"]["topology"] = "split"
    d = ProfileDraft.model_validate({**split, "secondary": speech_draft(topology=Topology.SINGLE_B)})
    assert [p.media for p in d.parts()] == [None, "audio"]
