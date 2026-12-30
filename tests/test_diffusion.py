"""Models that make pictures or video (engine ``vllm-omni``): profile rules, staging a Diffusers repository,
the start command, the switch around them, and the gateway's image and video endpoints. The engine is a small
stand-in with vLLM-Omni 0.34's answers; no GPU, no Docker, no network."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from twinspark.agent import probe
from twinspark.agent.transfers import _without_spare_shards
from twinspark.controller import imagecheck, media, pinning
from twinspark.controller.integrations import alias_rows, export_client
from twinspark.controller.launch import LaunchPlanner
from twinspark.controller.planner import MemoryPlanner, ModelSpec
from twinspark.cookbook import build_draft, list_recipes, recipe_modes
from twinspark.cookbook.catalog import version_tuple
from twinspark.gateway import multipart
from twinspark.gateway.app import build_gateway_app
from twinspark.gateway.gateway import Gateway
from twinspark.gateway.state import apply_state, export_state
from twinspark.resolver import resolve_hf_revision, spec_from_resolved
from twinspark.schemas.enums import Topology
from twinspark.schemas.profile import ProfileDraft
from twinspark.weights import is_diffusers, select_files, snapshot_complete, spare_shards, write_manifest

from .conftest import SHA, draft, identity
from .test_schemas_and_plan import rev_for

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5Er"
                       "kJggg==")
RECIPES = ("z-image-turbo", "flux2-klein-4b", "ltx-2.5-distilled", "wan2.2-ti2v-5b")
GIB = 1024 ** 3


def image_draft(name="pics", topology=Topology.SINGLE_A, alias="image", kind="image", repo="org/pictures", **simple):
    d = draft(name, topology, repo=repo, alias=alias, **simple).model_dump(mode="json")
    return ProfileDraft.model_validate({**d, "engine": "vllm-omni", "media": kind})


# ---------------------------------------------------------------------------------------------- the profile


def test_engine_and_media_belong_together_and_language_model_settings_are_refused():
    doc = image_draft().model_dump(mode="json")
    for change, words in [({"media": None}, "set media"), ({"engine": "vllm"}, "set media"),
                          ({"simple": {**doc["simple"], "topology": "tp2"}}, "one Spark"),
                          ({"simple": {**doc["simple"], "tool_calling": True}}, "language models"),
                          ({"advanced": {**doc["advanced"], "speculative_config": {"method": "x"}}}, "language models"),
                          ({"advanced": {**doc["advanced"], "mods": ["x"]}}, "mods")]:
        with pytest.raises(ValueError, match=words):
            ProfileDraft.model_validate({**doc, **change})
    for flag in ("omni", "stage-id", "omni-master-address"):
        with pytest.raises(ValueError, match="manager-owned"):
            ProfileDraft.model_validate({**doc, "advanced": {**doc["advanced"], "extra_vllm_flags": {flag: 1}}})


def test_the_start_names_the_staged_folder_because_the_engine_cannot_find_a_pinned_commit_by_name(controller_config):
    d = image_draft()
    d.advanced.eager_mode = True
    d.advanced.extra_vllm_flags = {"vae-use-tiling": True, "default-sampling-params": {"0": {"num_inference_steps": 9}}}
    plan = LaunchPlanner(controller_config).plan(rev_for(d), 0.4)
    (c,) = plan.containers
    argv = c.command
    assert argv[:2] == ["vllm", "serve"] and argv[2].endswith(f"/hub/models--org--pictures/snapshots/{SHA}")
    assert "--omni" in argv and "--revision" not in argv and "--enforce-eager" in argv
    assert argv[argv.index("--served-model-name") + 1] == "pics"
    assert argv[argv.index("--default-sampling-params") + 1] == '{"0":{"num_inference_steps":9}}'
    assert "--vae-use-tiling" in argv
    # a language model's flags have no meaning here, and some are refused by the engine
    assert not {"--gpu-memory-utilization", "--max-model-len", "--tensor-parallel-size", "--max-num-seqs",
                "--data-parallel-size", "--enable-prefix-caching"} & set(argv)
    # both waits last as long as TwinSpark's own
    limit = str(controller_config.runtime.health_timeout_s)
    assert argv[argv.index("--init-timeout") + 1] == argv[argv.index("--stage-init-timeout") + 1] == limit
    assert c.env["HF_HUB_OFFLINE"] == "1" and plan.route_media == {"image": "image"}
    assert not any("WARNING" in n for n in plan.notes) and plan.startup_limits == {}


def test_a_copy_on_each_spark_and_a_language_model_beside_it(controller_config):
    plan = LaunchPlanner(controller_config).plan(rev_for(image_draft(topology=Topology.REPLICATED)), 0.4)
    assert [c.node for c in plan.containers] == ["A", "B"] and len(plan.routes["image"]) == 2
    assert plan.containers[0].command[:3] == plan.containers[1].command[:3]

    chat = draft("both", Topology.SINGLE_A, repo="org/chat").model_dump(mode="json")
    chat["simple"]["topology"] = "split"
    pics = image_draft("pics-b", Topology.SINGLE_B)
    pics.identity = identity("org/pictures")
    split = ProfileDraft.model_validate({**chat, "secondary": pics.model_dump(mode="json")})
    plan = LaunchPlanner(controller_config).plan(rev_for(split), 0.8, node_utilization={"A": 0.8, "B": 0.4})
    a, b = plan.containers
    assert "--omni" not in a.command and "--omni" in b.command
    assert plan.route_media == {"image": "image"} and set(plan.routes) == {"default", "image"}
    from twinspark.controller.halves import scoped_plan
    assert scoped_plan(plan, ["A"]).route_media == {} and scoped_plan(plan, ["B"]).route_media == {"image": "image"}


# ---------------------------------------------------------------------------------------------- the model files


def files(*names, size=10):
    return [SimpleNamespace(rfilename=n, size=size) for n in names]


REPO = ("model_index.json", "README.md", "transformer/config.json", "transformer/a-1.safetensors",
        "transformer/m.safetensors.index.json", "transformer/spare.safetensors", "vae/config.json", "vae/v.safetensors",
        "tokenizer/tokenizer.json", "scheduler/scheduler_config.json", "assets/x/deep.json", "vae/v.bin",
        "whole-model.safetensors", "transformer_full/huge.safetensors")


def test_a_diffusers_repository_is_staged_part_by_part_without_its_duplicates():
    index_file = "transformer/m.safetensors.index.json"
    assert is_diffusers(REPO) and not is_diffusers([*REPO, "config.json"])
    got = select_files(files(*REPO))
    assert set(got) == set(REPO) - {"README.md", "assets/x/deep.json", "vae/v.bin", "whole-model.safetensors"}
    only = select_files(files(*REPO), ["transformer/*", "vae/*.safetensors"])
    assert {"model_index.json", "vae/v.safetensors"} <= set(only) and "transformer_full/huge.safetensors" not in only
    index = {index_file: {"weight_map": {"x": "a-1.safetensors"}}}
    assert spare_shards(got, index) == {"transformer/spare.safetensors"}
    # an index that names files the repository does not have decides nothing
    assert spare_shards(got, {index_file: {"weight_map": {"x": "gone.safetensors"}}}) == set()
    with pytest.raises(ValueError, match="model_index.json"):
        select_files(files("model_index.json", "vae/config.json"))
    # an ordinary checkpoint is chosen exactly as before
    assert set(select_files(files("config.json", "model.safetensors", "vae/v.safetensors"))) == {
        "config.json", "model.safetensors"}


def test_an_unreadable_index_costs_only_the_saving(monkeypatch, tmp_path):
    hub = SimpleNamespace(hf_hub_download=lambda *a, **k: str(tmp_path / "i.json"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)            # an optional dependency of the agent
    (tmp_path / "i.json").write_text(json.dumps({"weight_map": {"x": "a-1.safetensors"}}))
    got = select_files(files(*REPO))
    kept = _without_spare_shards(got, "o/r", SHA, str(tmp_path), None)
    assert set(got) - set(kept) == {"transformer/spare.safetensors"}

    def fail(*a, **k):
        raise OSError("401")
    monkeypatch.setattr(hub, "hf_hub_download", fail)
    assert _without_spare_shards(got, "o/r", SHA, str(tmp_path), None) == got


def test_a_staged_diffusion_model_counts_as_complete(tmp_path):
    snap = tmp_path / SHA
    for name in ("model_index.json", "vae/config.json", "vae/v.safetensors"):
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_bytes(b"{}")
    write_manifest(snap, {"model_index.json": 2, "vae/config.json": 2, "vae/v.safetensors": 2})
    assert snapshot_complete(snap)
    (snap / "vae/v.safetensors").unlink()
    assert not snapshot_complete(snap)


def _hub(siblings, documents):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/api/models/"):
            return httpx.Response(200, json={"sha": SHA, "siblings": siblings})
        name = path.split(f"/resolve/{SHA}/", 1)[1]
        return httpx.Response(200, json=documents[name]) if name in documents else httpx.Response(401)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_the_resolver_knows_a_diffusion_model_its_pipeline_and_what_will_be_staged():
    siblings = [{"rfilename": n, "size": GIB if n.endswith("safetensors") else 1} for n in REPO]
    docs = {"model_index.json": {"_class_name": "ZImagePipeline"},
            "transformer/m.safetensors.index.json": {"weight_map": {"x": "a-1.safetensors"}}}
    r = resolve_hf_revision("org/pictures@main", client=_hub(siblings, docs), include=["transformer/*", "vae/*"])
    assert r["revision"] == SHA and r["config"] is None and r["diffusers"]["_class_name"] == "ZImagePipeline"
    assert r["weight_bytes"] // GIB == 2        # the indexed shard and the VAE; not the spare, not the whole model
    spec = spec_from_resolved(r)
    assert spec.architectures == ("ZImagePipeline",) and spec.weight_bytes == r["weight_bytes"]
    # gated without a token: still a diffusion model, its size counted without the indexes
    gated = resolve_hf_revision("org/pictures@main", client=_hub(siblings, {}), include=["transformer/*", "vae/*"])
    assert gated["diffusers"] == {} and gated["weight_bytes"] // GIB == 3
    assert spec_from_resolved(gated).architectures == ()


@pytest.mark.parametrize("ref", [None, SHA])
async def test_pinning_refuses_a_model_of_the_other_kind(cluster, monkeypatch, ref):
    c = cluster.controller
    monkeypatch.setattr(pinning, "resolve_hf_revision", lambda *a, **k: {
        "revision": SHA, "config": None, "diffusers": {"_class_name": "WanPipeline"}, "weight_bytes": GIB})
    c.create_profile(draft("chat", Topology.SINGLE_A, repo="org/clips"))
    with pytest.raises(ValueError, match="diffusion model"):
        await c.pin_profile("chat", model_ref=ref, image=None)
    monkeypatch.setattr(pinning, "resolve_hf_revision", lambda *a, **k: {
        "revision": SHA, "config": {"num_hidden_layers": 1}, "weight_bytes": GIB})
    c.create_profile(image_draft("pics", repo="org/chat"))
    with pytest.raises(ValueError, match="model_index.json"):
        await c.pin_profile("pics", model_ref=ref, image=None)


# ---------------------------------------------------------------------------------------------- memory and image


def test_expected_memory_is_the_recipes_number_or_a_rule_of_thumb_within_bounds():
    share = MemoryPlanner.media_utilization
    assert share(0.6, 200 * GIB, 120) == 0.6
    assert share(None, 32 * GIB, 100) == 0.5                          # 32 x 1.25 + 10
    assert share(None, None, 100) == 0.5 and share(None, 500 * GIB, 100) == 0.88


def test_the_image_is_asked_for_the_pipeline_and_the_flags():
    d = image_draft()
    part = SimpleNamespace(draft=d)
    spec = ModelSpec(num_params=0, layers=0, num_kv_heads=0, head_dim=0, architectures=("LTX2Pipeline",))
    argv = ["vllm", "serve", "/x", "--omni", "--model-class-name", "LTX2DistilledOneStagePipeline"]
    caps = {"engine": "vllm-omni", "flags": ["omni", "model-class-name"], "architectures": ["LTX2Pipeline"]}
    req = imagecheck.requirements(part, argv, spec)
    assert req["architectures"] == ["LTX2DistilledOneStagePipeline"]
    assert "cannot load the pipeline LTX2DistilledOneStagePipeline" in imagecheck.compare(caps, req)[0]
    assert imagecheck.compare(caps, imagecheck.requirements(part, argv[:4], spec)) == []
    old = {"engine": "vllm-omni", "flags": ["model-class-name"]}
    assert "--omni" in imagecheck.compare(old, req)[0]
    compile(probe.SCRIPTS["vllm-omni"], "probe", "exec")
    assert "DiffusionModelRegistry" in probe.SCRIPTS["vllm-omni"]


# ---------------------------------------------------------------------------------------------- the stand-in engine


class Engine:
    """vLLM-Omni's answers, as its 0.34 routes give them."""

    def __init__(self, name: str):
        self.name, self.seen, self.jobs, self.clip = name, [], {}, b"\0\0\0\x18ftypmp42" + b"v" * 50_000
        self.picture = PNG
        self.app = Starlette(routes=[
            Route("/health", self.health), Route("/v1/models", self.models),
            Route("/v1/images/generations", self.generate, methods=["POST"]),
            Route("/v1/images/edits", self.form, methods=["POST"]),
            Route("/v1/videos", self.videos, methods=["GET", "POST"]),
            Route("/v1/videos/{job}", self.job, methods=["GET", "DELETE"]),
            Route("/v1/videos/{job}/content", self.content)])

    async def health(self, request):
        return Response()

    async def models(self, request):
        return JSONResponse({"data": [{"id": self.name}]})

    def _answer(self):
        return JSONResponse({"created": 1, "data": [{"b64_json": base64.b64encode(self.picture).decode()}]})

    async def generate(self, request):
        body = await request.json()
        self.seen.append({"auth": request.headers.get("authorization"), **body})
        if body["model"] != self.name:
            return JSONResponse({"detail": "Model mismatch"}, status_code=400)
        return self._answer()

    async def form(self, request):
        ctype, body = request.headers["content-type"], await request.body()
        self.seen.append({p.name: (p.filename, p.content_type, p.data) if p.filename else p.text()
                          for p in multipart.parse(ctype, body)})
        return self._answer()

    async def videos(self, request):
        if request.method == "GET":
            return JSONResponse({"data": [{"id": i, "status": s} for i, s in self.jobs.items()]})
        await self.form(request)
        self.jobs[f"video_gen_{len(self.jobs)}"] = "in_progress"
        return JSONResponse({"id": list(self.jobs)[-1], "status": "queued"})

    async def job(self, request):
        i = request.path_params["job"]
        if i not in self.jobs:
            return JSONResponse({"detail": "Video not found"}, status_code=404)
        if request.method == "DELETE":
            del self.jobs[i]
            return JSONResponse({"id": i, "deleted": True})
        return JSONResponse({"id": i, "status": self.jobs[i]})

    async def content(self, request):
        i = request.path_params["job"]
        if self.jobs.get(i) != "completed":
            detail = "Generation is still in-progress" if i in self.jobs else "Video not found"
            return JSONResponse({"detail": detail}, status_code=404)
        return Response(self.clip, media_type="video/mp4",
                        headers={"content-disposition": f'attachment; filename="{i}.mp4"'})


@pytest.fixture
def engines(monkeypatch):
    """``http://pics``, ``http://clips`` and ``http://clips-b`` answered in this process, for every httpx client
    the gateway and the controller open to them."""
    hosts = {"pics": Engine("pics-model"), "clips": Engine("clips-model"), "clips-b": Engine("clips-model")}

    class Router(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            engine = hosts.get(request.url.host)
            if engine is None:
                raise httpx.ConnectError("no such engine", request=request)
            return await httpx.ASGITransport(app=engine.app).handle_async_request(request)

    real = httpx.AsyncClient
    monkeypatch.setattr(media.httpx, "AsyncClient", lambda **k: real(**{"transport": Router(), **k}))
    hosts["client"] = real(transport=Router())
    return hosts


@pytest.fixture
def gateway(engines):
    gw = Gateway("client-key", "backend-key", client=engines["client"])
    gw.set_route("image", ["http://pics"], "pics-model", "r1", media="image")
    gw.set_route("video", ["http://clips", "http://clips-b"], "clips-model", "r2", media="video")
    gw.set_route("default", ["http://chat"], "chat-model", "r3")
    return gw


def client_of(gw):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=build_gateway_app(gw)), base_url="http://gw",
                             headers={"authorization": "Bearer client-key"})


async def test_pictures_from_text_and_from_a_picture(gateway, engines):
    async with client_of(gateway) as c:
        r = await c.post("/v1/images/generations", json={"model": "image", "prompt": "a cat"})
        assert r.status_code == 200 and base64.b64decode(r.json()["data"][0]["b64_json"]) == PNG
        assert engines["pics"].seen[-1] == {"auth": "Bearer backend-key", "model": "pics-model", "prompt": "a cat"}
        r = await c.post("/v1/images/edits", data={"model": "image", "prompt": "blauer Himmel, bitte"},
                         files={"image": ('Bild "ü".png', PNG, "image/png")})
        assert r.status_code == 200
        sent = engines["pics"].seen[-1]
        assert sent["model"] == "pics-model" and sent["prompt"] == "blauer Himmel, bitte"
        name, kind, data = sent["image"]
        assert data == PNG and kind == "image/png" and name.endswith(".png") and '"' not in name
        # no model named: the one that makes pictures, never the chat model "default"
        assert (await c.post("/v1/images/generations", json={"prompt": "x"})).status_code == 200
        listed = {m["id"]: m.get("type") for m in (await c.get("/v1/models")).json()["data"]}
        assert listed == {"image": "image", "video": "video", "default": None}
    rows = gateway.take_usage()["rows"]
    assert [(r["alias"], r["requests"], r["completion_tokens"], r["estimated_requests"]) for r in rows] == [
        ("image", 3, 0, 0)]


async def test_a_clip_is_a_job_found_on_whichever_spark_makes_it(gateway, engines):
    async with client_of(gateway) as c:
        ids = []
        for _ in range(2):
            r = await c.post("/v1/videos", data={"model": "video", "prompt": "a boat", "num_frames": "49"},
                             files={"input_reference": ("s.png", PNG, "image/png")})
            assert r.status_code == 200
            ids.append(r.json()["id"])
        assert len(engines["clips"].jobs) == len(engines["clips-b"].jobs) == 1       # one on each Spark
        engines["clips"].jobs.clear()
        engines["clips-b"].jobs = {"video_gen_b": "in_progress"}
        assert (await c.get("/v1/videos/video_gen_b")).json()["status"] == "in_progress"
        early = await c.get("/v1/videos/video_gen_b/content")
        assert early.status_code == 404 and "in-progress" in early.text                # not "unknown"
        engines["clips-b"].jobs["video_gen_b"] = "completed"
        gateway.begin_drain("video")                                          # a switch is waiting: still served
        done = await c.get("/v1/videos/video_gen_b/content")
        assert done.content == engines["clips-b"].clip and done.headers["content-type"] == "video/mp4"
        assert "video_gen_b.mp4" in done.headers["content-disposition"]
        assert (await c.post("/v1/videos", data={"model": "video", "prompt": "x"}, files={"a": b""})).status_code == 503
        gateway.cancel_drain("video")
        assert (await c.delete("/v1/videos/video_gen_b")).json()["deleted"] is True
        gone = await c.get("/v1/videos/video_gen_b")
        assert gone.status_code == 404 and "no longer running" in gone.json()["error"]["message"]
        for path in ("/v1/videos", "/v1/videos/a.b", "/v1/videos/x/other", "/v1/videos/x/content/y"):
            assert (await c.get(path)).status_code in (404, 405)
        assert (await c.post("/v1/videos/sync", data={"model": "video"})).status_code == 404
    st = gateway.routes["video"]
    assert st.busy == 0 and st.requests == 2


async def test_the_wrong_kind_of_model_says_what_it_is(gateway, engines):
    async with client_of(gateway) as c:
        r = await c.post("/v1/chat/completions", json={"model": "image", "messages": []})
        assert r.status_code == 400 and "makes pictures" in r.json()["error"]["message"]
        r = await c.post("/v1/images/generations", json={"model": "default", "prompt": "x"})
        assert r.status_code == 400 and "does not make pictures" in r.json()["error"]["message"]
        r = await c.post("/v1/images/generations", json={"model": "video", "prompt": "x"})
        assert r.status_code == 400 and "/v1/videos" in r.json()["error"]["message"]
        for field in ("lora", "frame_interpolation_model_path"):
            r = await c.post("/v1/images/generations", json={"model": "image", "prompt": "x", field: {"path": "/etc"}})
            assert r.status_code == 400 and field in r.json()["error"]["message"]
            r = await c.post("/v1/videos", data={"model": "video", "prompt": "x", field: "/etc"}, files={"f": b"x"})
            assert r.status_code == 400
        gateway.clear_route("video")
        r = await c.post("/v1/videos", files={"prompt": (None, "x")})
        assert r.status_code == 404 and "makes video" in r.json()["error"]["message"]
    assert not engines["pics"].seen and not engines["clips"].seen


async def test_a_limited_key_reaches_only_its_models_and_their_clips(gateway, engines):
    import hashlib
    gateway.set_keys([{"id": "k", "sha256": hashlib.sha256(b"pics-only").hexdigest(), "aliases": ["image"]}],
                     managed=True)
    engines["clips"].jobs["video_gen_x"] = "completed"
    async with client_of(gateway) as c:
        h = {"authorization": "Bearer pics-only"}
        r = await c.post("/v1/images/generations", json={"model": "image", "prompt": "x"}, headers=h)
        assert r.status_code == 200
        r = await c.post("/v1/videos", files={"model": (None, "video"), "prompt": (None, "x")}, headers=h)
        assert r.status_code == 403
        assert (await c.get("/v1/videos/video_gen_x/content", headers=h)).status_code == 404
        assert (await c.get("/v1/videos/video_gen_x", headers={"authorization": "Bearer nope"})).status_code == 401


async def test_a_fallback_never_crosses_from_text_to_pictures(gateway):
    gateway.configure({"fallbacks": {"default": {"alias": "image"}, "video": {"alias": "image"},
                                     "image": {"url": "https://api.example.com/v1", "model": "m"}}})
    assert gateway.fallback_for("default") is None and gateway.fallback_for("video", "video") is None
    assert gateway.fallback_for("image", "image") is None and gateway.fallback_for("image") is not None


def test_the_standalone_gateway_knows_what_a_model_makes(gateway):
    other = Gateway("client-key")
    apply_state(other, json.loads(json.dumps(export_state(gateway, 1))))
    assert {a: st.media for a, st in other.routes.items()} == {"image": "image", "video": "video", "default": None}
    old = export_state(gateway, 2)
    for r in old["routes"].values():
        r.pop("media")
    apply_state(other, old)                                                  # a file an older controller wrote
    assert other.routes["image"].media is None


# ---------------------------------------------------------------------------------------------- multipart


def form(*parts, boundary="XX"):
    body = b"".join(f"--{boundary}\r\n{head}\r\n\r\n".encode() + data + b"\r\n" for head, data in parts)
    return f"multipart/form-data; boundary={boundary}", body + f"--{boundary}--\r\n".encode()


def test_a_form_is_written_anew_from_what_was_checked():
    ctype, body = form(('Content-Disposition: form-data; name="prompt"', "ein Schiff".encode()),
                       ('content-disposition:form-data;name=model', b"video"),
                       ('Content-Disposition: form-data; name="image[]"; filename="a.png"\r\n'
                        "Content-Type: image/png\r\nX-A: b", b"\r\n--XY not a boundary\r\n"))
    parts = multipart.parse(ctype, body)
    assert [p.name for p in parts] == ["prompt", "model", "image[]"] and multipart.field(parts, "model") == "video"
    ctype2, body2 = multipart.build(multipart.with_field(parts, "model", "served"))
    again = {p.name: p for p in multipart.parse(ctype2, body2)}
    assert again["model"].text() == "served" and again["image[]"].data == b"\r\n--XY not a boundary\r\n"
    assert again["image[]"].content_type == "image/png" and b"X-A" not in body2


@pytest.mark.parametrize("bad", [
    ("application/json", b"{}"), ("multipart/form-data", b""), ("multipart/form-data; boundary=XX", b"nothing"),
    ("multipart/form-data; boundary=XX", b'--XX\r\nContent-Disposition: form-data; name="a"\r\n\r\nx'),       # cut off
    form(('Content-Disposition: form-data; name="a\\"; x="', b"1")),
    form(('Content-Disposition: form-data; name="a"; name="model"', b"1")),
    form(('Content-Disposition: form-data; name="a"\r\nContent-Disposition: form-data; name="lora"', b"1")),
    form(("Content-Disposition: form-data; name*=utf-8''lora", b"1")),
    form(('Content-Disposition: attachment; name="a"', b"1")), form(("X: y", b"1")),
    form(('Content-Disposition: form-data; name="a"\r\nContent-Transfer-Encoding: base64', b"MQ==")),
])
def test_a_form_that_could_be_read_two_ways_is_refused(bad):
    with pytest.raises(multipart.MultipartError):
        multipart.parse(*bad)


def test_a_field_named_twice_is_refused():
    parts = multipart.parse(*form(('Content-Disposition: form-data; name="model"', b"a"),
                                  ('Content-Disposition: form-data; name="model"', b"b")))
    with pytest.raises(multipart.MultipartError, match="more than once"):
        multipart.field(parts, "model")


# ---------------------------------------------------------------------------------------------- the switch


async def test_the_check_after_the_start_makes_a_picture(engines):
    async with media.httpx.AsyncClient() as c:
        h = {"authorization": "Bearer backend-key"}
        assert "test picture" in await media.smoke_test(c, "http://pics", "pics-model", "image", h)
        assert engines["pics"].seen[-1]["size"] == "512x512"
        engines["pics"].picture = b"not a picture"
        with pytest.raises(RuntimeError, match="no picture"):
            await media.smoke_test(c, "http://pics", "pics-model", "image", h)
        with pytest.raises(RuntimeError, match="Model mismatch"):
            await media.smoke_test(c, "http://pics", "other", "image", h)
        assert "ready" in await media.smoke_test(c, "http://clips", "clips-model", "video", h)
        with pytest.raises(RuntimeError, match="not listed"):
            await media.smoke_test(c, "http://clips", "other", "video", h)


async def test_a_switch_does_not_cut_a_clip_that_is_being_made(cluster, engines):
    c = cluster.controller
    c.create_profile(image_draft("clips", alias="video", kind="video", repo="org/clips"))
    job = await cluster.wait_job((await c.activate("clips")).job_id)
    assert job.state.value == "completed", job.error
    route = c.gateway.routes["video"]
    assert route.media == "video" and c.status()["active_detail"]["media"] == "video"
    route.backends = ["http://clips"]
    engines["clips"].jobs = {"one": "in_progress", "two": "queued", "old": "completed"}
    assert await media.running_clips(c.gateway, ["video", "nothing"]) == 2
    c.create_profile(draft("chat", Topology.SINGLE_A, repo="org/chat"))
    job = await cluster.wait_job((await c.activate("chat", drain={"timeout_s": 0.2})).job_id)
    assert job.state.value == "failed" and "2 of them clip(s) in the making" in job.error
    assert c.active()["profile"] == "clips" and not route.draining

    async def finish():
        await asyncio.sleep(0.3)
        engines["clips"].jobs = {"one": "completed", "two": "failed"}
    asyncio.create_task(finish())
    job = await cluster.wait_job((await c.activate("chat", drain={"policy": "wait"})).job_id)
    assert job.state.value == "completed", job.error
    assert "video" not in c.gateway.routes and c.gateway.routes["default"].media is None


async def test_an_engine_that_does_not_answer_never_blocks_a_switch(gateway):
    gateway.set_route("video", ["http://gone"], "x", media="video")
    assert await media.running_clips(gateway, ["video"]) == 0


async def test_a_picture_model_is_planned_and_listed_for_what_it_is(cluster):
    c = cluster.controller
    c.set_model_spec("org/pictures", ModelSpec(num_params=0, layers=0, num_kv_heads=0, head_dim=0,
                                               weight_bytes=32 * GIB, architectures=("ZImagePipeline",)))
    c.create_profile(image_draft("pics"))
    fit = c.profile_fit("pics")
    assert fit["known"] is False and fit["media"] == "image" and "32 GiB of model files" in fit["note"]
    job = await cluster.wait_job((await c.activate("pics")).job_id)
    assert job.state.value == "completed", job.error
    text = next(s.message for s in job.steps if s.stage == "validating")
    assert "makes pictures" in text and "expected memory" in text and "KV" not in text
    row = next(r for r in alias_rows(c) if r["alias"] == "image")
    assert row["media"] == "image" and row["status"] == "serving"
    with pytest.raises(ValueError, match="makes pictures"):
        export_client(c, "opencode", "image", "http://localhost:8000/v1")


# ---------------------------------------------------------------------------------------------- the recipes


@pytest.mark.parametrize("name", RECIPES)
def test_the_recipes_say_what_they_are_and_build_in_every_mode(name, controller_config):
    row = next(r for r in list_recipes() if r["name"] == name)
    assert row["verification"] == "experimental" and not row["measured"] and row["media"] in ("image", "video")
    if name == "ltx-2.5-distilled":
        assert any("Not yet run on a DGX Spark" in n for n in row["notes"])
    else:
        assert any("GB10" in n and "docs/diffusion.md" in n for n in row["notes"])
    from twinspark.cookbook import _files
    for mode in recipe_modes(_files()[name])[0]:
        d = build_draft(name, mode=mode)
        assert d.simple.aliases == [d.media] and d.engine == "vllm-omni"
        assert version_tuple(d.source["min_twinspark"]) >= (0, 9, 0)       # older versions cannot read this engine
        d.identity = identity(d.simple.model, d.simple.quantization)
        plan = LaunchPlanner(controller_config).plan(rev_for(d), 0.5)
        assert len(plan.containers) == (2 if mode == "both-sparks" else 1)
        argv = plan.containers[0].command
        defaults = json.loads(argv[argv.index("--default-sampling-params") + 1])["0"]
        if d.media == "video":
            assert defaults["width"] % 32 == defaults["height"] % 32 == 0 and defaults["num_frames"] % 8 == 1
            assert d.advanced.env["VLLM_OMNI_SERVER_STORAGE__FILE_TTL"].isdigit()
        else:
            assert defaults["num_inference_steps"] < 10                      # distilled: more steps only cost time
