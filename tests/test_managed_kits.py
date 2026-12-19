"""Mia's pinned TensorFold kits: no network downloads, SSH login or GPUs required."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from twinspark import cli_kits, kits, managed_kits
from twinspark.client.app import create_client_app
from twinspark.client.connections import Connection
from twinspark.client.session import ClientSession
from twinspark.client.ssh import RemoteResult
from twinspark.controller import kits as ctl
from twinspark.controller.app import create_app
from twinspark.controller.controller import BusyError
from twinspark.managed_kits import DEEPSEEK, Settings, Step, StepError
from twinspark.schemas.enums import Topology

from .conftest import draft

KIT = kits.get(DEEPSEEK)
PIN = "67f7fe4b014efc6c3b8cde50aacdd0ced9df83c7"
OPTIONS = Settings(worker="spark@10.0.0.2", fabric_peer="10.0.0.2", context=1048576)


def test_pins_and_reserved_bindings(monkeypatch, tmp_path):
    old = kits.get("mia-deepseek-v4.1-flash-1017")
    assert KIT.repo == old.repo and KIT.revision == PIN != old.revision
    assert KIT.container != old.container and KIT.min_available_gib == 110
    assert KIT.model == "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
    env = OPTIONS.environment(KIT)
    assert (env["HOST"], env["PORT"], env["CONTAINER_NAME"]) == ("127.0.0.1", "8888", KIT.container)
    assert env["VISION_CONTAINER"] == KIT.vision_container
    assert env["VISION_HOST"] == "127.0.0.1" and env["VISION_ON_WORKER"] == "0"
    assert env["POOL_TOKENS"] == "1572864" and env["CONTEXT"] == "1048576"
    assert env["DERISKED"] == "0" and env["SERVED_NAME"] == "DeepSeek-V4.1-Flash-1214"
    monkeypatch.setattr(cli_kits, "_output", lambda argv, cwd: KIT.revision)
    with pytest.raises(SystemExit, match="not at"):
        cli_kits._verify_revision(old, tmp_path)


@pytest.mark.parametrize("bad", [
    {"worker": "-oProxyCommand=x"}, {"worker": "user@b;echo bad"}, {"worker": "b\n"},
    {"context": 1048577}, {"parallel": 0}, {"port": 18950}, {"port": True}, {"fabric_peer": "$(id)"},
    {"env": {"HOST": "0.0.0.0"}}, {"pool_tokens": 32768}, {"model_dir": "/tmp"}, {"drafts": "0"},
    {"ssd_session_cache": "false"}, {"ssd_session_cache": 1}, {"ssd_session_cache": None},
])
def test_no_freeform_commands_or_invalid_geometry(bad):
    with pytest.raises((ValidationError, ValueError)):
        Settings.model_validate({**OPTIONS.model_dump(), **bad}).check(KIT)


@pytest.mark.skipif(sys.platform == "win32", reason="node A runs Bash")
def test_1214_both_ranks_keep_ram_and_only_mount_ssd_on_request(monkeypatch, tmp_path):
    start = tmp_path / KIT.start
    script = """#!/bin/bash
set -eu
dsv41_engine_env() {
  ENGINE_ENV=(TF_DSV41_SESSIONS=1 TF_DSV41_SESSION_SLOTS=1 TF_DSV41_SESSION_RAM_MIB=256
              TF_DSV41_SESSION_DISK=/sessions TF_DSV41_SESSION_DISK_GIB=64 TF_DSV41_SESSION_DISK_MIN=1024
              TF_DSV41_SLOTS=2)
}
dsv41_engine_env ENGINE_ENV
remote=(worker
    -v /cache-b:/sessions
    "${ENGINE_ENV[@]}")
here=(head
    -v "/cache-a:/sessions"
    "${ENGINE_ENV[@]}")
echo "$0"
echo "${remote[@]}"
echo "${here[@]}"
"""
    start.write_text(script)
    start.chmod(0o700)
    monkeypatch.setattr(managed_kits, "_DEEPSEEK_START_SHA256", hashlib.sha256(start.read_bytes()).hexdigest())
    assert OPTIONS.ssd_session_cache is False
    for enabled in (False, True):
        opts = OPTIONS.model_copy(update={"ssd_session_cache": enabled})
        command = managed_kits._launch_command(KIT, tmp_path, opts)
        name, worker, head = subprocess.check_output(command, text=True).splitlines()
        assert name == str(start) and start.read_text() == script
        for line in (worker, head):
            assert "TF_DSV41_SESSIONS=1" in line and "TF_DSV41_SESSION_SLOTS=1" in line
            assert "TF_DSV41_SESSION_RAM_MIB=256" in line and "TF_DSV41_SLOTS=2" in line
            assert (":/sessions" in line) == enabled
            assert line.count("TF_DSV41_SESSION_DISK") == (3 if enabled else 0)
    other = kits.get("mia-deepseek-v4.1-flash-1017")
    assert managed_kits._launch_command(other, tmp_path, OPTIONS) == [str(tmp_path / other.start)]
    with pytest.raises(ValueError, match="only configurable"):
        OPTIONS.model_copy(update={"ssd_session_cache": True}).check(other)


@pytest.mark.skipif(sys.platform == "win32", reason="node A is Linux")
@pytest.mark.parametrize("mirror", ["weights", "assets"])
def test_worker_mirror_never_adopts_an_existing_unmarked_folder(tmp_path, mirror):
    target = tmp_path / "twinspark-kits" / "managed" / DEEPSEEK / mirror
    target.mkdir(parents=True)
    (target / "mine").write_text("keep")
    result = subprocess.run([sys.executable, "-c", managed_kits._WORKER_DIR, "prepare"],
                            env={**os.environ, "HOME": str(tmp_path)}, capture_output=True)
    assert result.returncode != 0 and b"unmarked" in result.stderr and (target / "mine").read_text() == "keep"


@pytest.mark.skipif(sys.platform == "win32", reason="node A uses POSIX paths")
def test_prepare_downloads_before_sync_and_launch_checks_the_pin_and_settings(tmp_path, monkeypatch):
    base = tmp_path / "twinspark-kits" / "managed" / DEEPSEEK
    path = base / PIN
    (path / ".git").mkdir(parents=True)
    start = path / KIT.start
    start.write_text("dsv41_engine_env ENGINE_ENV\n")
    monkeypatch.setattr(managed_kits, "_DEEPSEEK_START_SHA256", hashlib.sha256(start.read_bytes()).hexdigest())
    calls = []

    def fake(argv, cwd, log, env, label, *, capture=False):
        assert "TSM_KEY" not in env
        calls.append((argv, dict(env)))
        if argv[:2] == ["git", "rev-parse"]:
            return PIN
        if label == "Record containers on A":
            return "a" * 64 + "\n" + "c" * 64
        if label == "Record container on B":
            return "b" * 64
        if argv[0] == "ssh" and capture:
            return f"/home/spark/twinspark-kits/managed/{DEEPSEEK}"
        return ""

    monkeypatch.setattr(managed_kits, "_run", fake)
    monkeypatch.setenv("TSM_KEY", "never-shared")
    log = io.StringIO()

    from twinspark.demo import free_port
    settings_for_test = OPTIONS.model_copy(update={"port": free_port()})

    def run(action, settings=settings_for_test):
        managed_kits.execute(KIT, Step(action=action, settings=settings, revision=PIN), tmp_path, log)

    with pytest.raises(StepError, match="Prepare"):
        run("check")
    monkeypatch.setattr(managed_kits.shutil, "disk_usage", lambda _: SimpleNamespace(free=100))
    with pytest.raises(StepError, match="600 GiB"):
        run("prepare")
    assert not any(c[0][0] == "hf" for c in calls)
    monkeypatch.setattr(managed_kits.shutil, "disk_usage", lambda _: SimpleNamespace(free=700 * 1024**3))
    run("prepare")
    assert calls[-2][0] == ["hf", "download", KIT.model, "--local-dir", str(base / "weights")]
    assert calls[-1][0] == [str(path / KIT.prepare)]
    remote = f"/home/spark/twinspark-kits/managed/{DEEPSEEK}"
    assert calls[-1][1]["WORKER_MODEL_DIR"] == f"{remote}/weights"
    assert calls[-1][1]["WORKER_ASSETS_DIR"] == f"{remote}/assets"
    assert calls[-1][1]["CACHE_ROOT"] == str(base / "cache")
    marker = base / "prepared.json"
    legacy = Step(action="prepare", revision=PIN, settings=settings_for_test).model_dump(exclude={"since"})
    del legacy["settings"]["ssd_session_cache"]
    assert json.loads(marker.read_text()) == legacy
    marker.write_text(json.dumps(legacy, separators=(",", ":")))
    with pytest.raises(StepError, match="Prepare"):
        run("launch", Settings(worker="other"))
    run("check")
    run("launch")
    assert calls[-1][0][:2] == ["/bin/bash", "-c"] and calls[-1][1]["PREPARE"] == "0"
    opt_in = settings_for_test.model_copy(update={"ssd_session_cache": True})
    run("check", opt_in)
    run("launch", opt_in)
    assert calls[-1][0] == [str(path / KIT.start)] and calls[-1][1]["PREPARE"] == "0"
    assert len([c for c in calls if c[0][0] == "hf"]) == 1
    managed_kits.execute(KIT, Step(action="launch", settings=settings_for_test, revision=PIN, since=123.0),
                         tmp_path, log)
    assert json.loads((base / "launched.json").read_text()) == {
        "since": 123.0, "revision": PIN,
        "ids": {"A": {KIT.container: "a" * 12, KIT.vision_container: "c" * 12}, "B": {KIT.container: "b" * 12}}}
    start.write_text("changed upstream")
    with pytest.raises(StepError, match="launcher changed"):
        run("check")
    (path / ".env").write_text("HOST=0.0.0.0")
    with pytest.raises(StepError, match="Modified"):
        run("launch")


@pytest.fixture
def docker_pair(cluster, monkeypatch):
    async def facts():
        return {node: {"runtime_mode": "docker", "foreign_inference": rt.foreign}
                for node, rt in cluster.runtimes.items()}

    monkeypatch.setattr(cluster.controller, "refresh_hardware", facts)
    return cluster


async def test_a_real_script_must_not_run_on_dry_run_agents(cluster):
    with pytest.raises(ctl.KitStateError, match="Docker mode"):
        await ctl.handover(cluster.controller, DEEPSEEK, revision=PIN, preparing=True)


async def test_reservation_blocks_activation_and_never_adopts_another_jobs_containers(docker_pair):
    cluster = docker_pair
    c = cluster.controller
    c.create_profile(draft("base", Topology.TP2))
    reserve = await ctl.handover(c, DEEPSEEK, revision=PIN, preparing=True)
    assert not reserve["external"]["containers"]
    with pytest.raises(BusyError, match="kit operation"):
        await c.activate("base")
    with pytest.raises(ctl.KitStateError, match="changed"):
        await ctl.detach(c, True, since=0)
    await ctl.detach(c, False, since=reserve["external"]["since"])
    assert (await cluster.wait_job((await c.activate("base")).job_id)).state.value == "completed"
    with pytest.raises(ctl.KitStateError, match="stop the active"):
        await ctl.handover(c, DEEPSEEK, revision=PIN, preparing=True)
    with pytest.raises(ctl.KitStateError, match="revision"):
        await ctl.handover(c, DEEPSEEK, revision="a" * 40)
    assert c.active()["profile"] == "base"


async def test_watchdog_finishes_a_managed_launch_if_the_workstation_disappears(docker_pair, monkeypatch, tmp_path):
    c = docker_pair.controller
    hand = await ctl.handover(c, DEEPSEEK, revision=PIN, context_length=OPTIONS.context)
    since = hand["external"]["since"]
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    base = tmp_path / "twinspark-kits" / "managed" / DEEPSEEK
    base.mkdir(parents=True)
    ids = {"A": {KIT.container: "a" * 12, KIT.vision_container: "c" * 12}, "B": {KIT.container: "b" * 12}}
    for node, rt in docker_pair.runtimes.items():
        rt.foreign = [{"name": name, "id": cid, "image": "tensorfold-dsv41", "command": "serve"}
                      for name, cid in ids[node].items()]

    async def probe(url):
        if replace_rank:
            docker_pair.runtimes["B"].foreign[0]["id"] = "e" * 12
        return True, served

    replace_rank = False
    served = KIT.served_name
    monkeypatch.setattr(ctl, "probe", probe)
    receipt = base / "launched.json"
    await c.watchdog_tick()  # no completion record yet
    assert not c.gateway.routes["deepseek"].backends
    for generation, pin, rank in [(0, PIN, "b"), (since, "wrong", "b"), (since, PIN, "d")]:
        ids["B"][KIT.container] = rank * 12
        receipt.write_text(json.dumps({"since": generation, "revision": pin, "ids": ids}))
        await c.watchdog_tick()
        assert not c.gateway.routes["deepseek"].backends
    ids["B"][KIT.container] = "b" * 12
    receipt.write_text(json.dumps({"since": since, "revision": PIN, "ids": ids}))
    served = "another-model"
    await c.watchdog_tick()
    assert not c.gateway.routes["deepseek"].backends
    served = KIT.served_name
    replace_rank = True
    await c.watchdog_tick()
    assert not c.gateway.routes["deepseek"].backends
    replace_rank = False
    docker_pair.runtimes["B"].foreign[0]["id"] = "b" * 12
    await c.watchdog_tick()
    assert (ctl.state(c) or {}).get("state") == "serving"
    for alias in ("default", "deepseek"):
        route = c.gateway.routes[alias]
        assert route.keyless and route.served_model == KIT.served_name and route.backends
        assert route.max_model_len == OPTIONS.context
    # A late workstation must not see a conflict and tear down the recovered kit.
    attached = ctl.state(c)
    assert (await ctl.attach(c, DEEPSEEK, since=since))["external"] == attached
    with pytest.raises(ctl.KitStateError, match="changed"):
        await ctl.attach(c, DEEPSEEK, since=0)


@pytest.mark.parametrize("failure,ssd", [("", False), ("", True), ("launch", False), ("wrong-model", False),
                                        ("preflight", False), ("lost-reply", False)])
async def test_workstation_to_controller_with_fake_ssh(docker_pair, tmp_path, monkeypatch, failure, ssd):
    cluster = docker_pair
    c = cluster.controller
    calls = []
    host = Connection(id="lab", name="Sparks", host="spark-a", mode="tailscale", ssh_user="spark")
    mon = {"served": KIT.served_name}

    async def probe(url):
        assert url == "http://127.0.0.1:8888"
        return True, mon["served"]

    async def ssh(conn, argv, **kw):
        assert conn is host and argv[-1] == KIT.name
        assert "mgmt-key" not in repr((argv, kw))
        step = Step.model_validate_json(kw["input"])
        expected = ssd and step.action != "prepare"
        assert step.settings == OPTIONS.model_copy(update={"ssd_session_cache": expected}) and step.revision == PIN
        assert ("ssd_session_cache" in json.loads(kw["input"])["settings"]) == (step.action != "prepare")
        calls.append(step.action)
        if step.action == "prepare":
            assert ctl.state(c)["state"] == "preparing"
        if step.action == "check":
            assert not ctl.state(c)
            if failure == "preflight":
                return RemoteResult(1, "", "preflight failed")
        if step.action == "launch":
            assert ctl.state(c)["state"] == "starting"
            assert ctl.state(c)["ssd_session_cache"] is ssd
            assert step.since == ctl.state(c)["since"]
            for rt in cluster.runtimes.values():
                rt.foreign = [{"name": KIT.container, "image": "tensorfold-dsv41", "command": "serve"}]
            cluster.runtimes["A"].foreign.append({"name": KIT.vision_container, "image": "tensorfold-dsv41",
                                                  "command": "vision"})
            if failure == "launch":
                return RemoteResult(1, "", "start failed")
            if failure == "wrong-model":
                mon["served"] = "DeepSeek-V4.1-Flash-1017"
        return RemoteResult(0, "ok", "")

    monkeypatch.setattr(ctl, "probe", probe)
    node = create_app(c, "mgmt-key", run_startup=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=node)) as node_http:
        session = ClientSession(home=tmp_path, run=ssh, http=node_http)
        session.current, session.phase = host, "connected"
        session.node_cfg = {"nodes": {"B": {"qsfp_ip": "10.0.0.2", "ssh_user": "spark"}}}
        monkeypatch.setattr(session, "node_url", lambda: "http://node")
        monkeypatch.setattr(session, "management_key", lambda: "mgmt-key")
        app = create_client_app(session, "local")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as ui:
            url = "/api/v1/client/kits"
            assert (await ui.get(url)).status_code == 401
            ui.headers["x-api-key"] = "local"
            assert (await ui.get(url)).json()["worker"] == OPTIONS.worker
            assert (await ui.get("/api/v1/kits")).json()["ssd_session_cache_kits"] == [DEEPSEEK]
            request = {"action": "prepare", "revision": PIN, "connection": host.id, "confirm": KIT.name,
                       "settings": OPTIONS.model_dump()}
            # A matching recipe pin alone doesn't tell us whether node A can turn off SSD writes.
            if not failure and not ssd:
                request_node = session.node_request

                async def old_catalog(method, path, **kwargs):
                    response = await request_node(method, path, **kwargs)
                    catalog = response.json()
                    catalog.pop("ssd_session_cache_kits", None)
                    return httpx.Response(200, json=catalog)

                with monkeypatch.context() as legacy:
                    legacy.setattr(session, "node_request", old_catalog)
                    r = await ui.post(url + "/" + KIT.name, json={**request, "action": "start"})
                    assert r.status_code == 409 and "Update TwinSpark on node A" in r.text
                assert not calls and not ctl.state(c)
            for invalid in [{"confirm": "yes"}, {"connection": "another"}, {"revision": "0" * 40},
                            {"settings": {"worker": "somewhere", "fabric_peer": "10.0.0.2"}}, {"command": "x"}]:
                r = await ui.post(url + "/" + KIT.name, json={**request, **invalid})
                assert r.status_code in (409, 422)
            assert not calls

            async def submit(action):
                r = await ui.post(url + "/" + KIT.name, json={**request, "action": action})
                assert r.status_code == 202, r.text
                async with asyncio.timeout(10):
                    while (job := (await ui.get(url)).json()["job"])["state"] == "running":
                        await asyncio.sleep(0.01)
                return job

            assert (await submit("prepare"))["state"] == "done"
            assert not ctl.state(c)
            if failure == "lost-reply":
                request_node = session.node_request

                async def lose_reply(method, path, **kwargs):
                    response = await request_node(method, path, **kwargs)
                    if "/attach?" in path:
                        raise ConnectionError("lost reply after successful attach")
                    return response

                monkeypatch.setattr(session, "node_request", lose_reply)
            if ssd:
                request["settings"]["ssd_session_cache"] = True
            else:
                del request["settings"]["ssd_session_cache"]
            job = await submit("start")
            if failure == "lost-reply":
                assert (ctl.state(c) or {}).get("state") == "serving"
                assert c.gateway.routes["deepseek"].backends
                return
            assert calls == (["prepare", "check"] if failure == "preflight" else ["prepare", "check", "launch"])
            if failure:
                assert job["state"] == "failed" and not ctl.state(c)
            else:
                assert job["state"] == "done", job
                assert ctl.state(c)["sidecars"] == {"A": KIT.vision_container}
                await ctl.reattach(c)
                assert ctl.state(c)["ssd_session_cache"] is ssd
                route = c.gateway.routes["deepseek"]
                assert route.keyless and route.served_model == KIT.served_name
                assert route.max_model_len == OPTIONS.context
                assert session._summarize(c.status(), None)["model"]["ready"]
                # Playground reads this catalog, not /v1/models. A planned profile must not hide a kit.
                c.create_profile(draft("base", Topology.TP2))
                catalog = (await ui.get("/api/v1/integrations")).json()
                shown = {a["alias"]: a for a in catalog["aliases"] if a["status"] == "serving"}
                assert set(shown) == {"default", "deepseek"}
                assert shown["default"]["kit"] == DEEPSEEK and shown["default"]["recipe_commit"] == PIN
                assert shown["default"]["context_length"] == OPTIONS.context
                export = await ui.get("/api/v1/integrations/export", params={
                    "client": "opencode", "alias": "deepseek", "base_url": "http://spark:8000/v1",
                })
                assert export.status_code == 200 and str(OPTIONS.context) in export.text
                check = await ui.post("/api/v1/integrations/check", json={"alias": "deepseek"})
                assert check.status_code == 202
                assert (await cluster.wait_job(check.json()["job_id"])).state.value == "completed"
                aliases = (await ui.get("/api/v1/integrations")).json()["aliases"]
                assert next(a for a in aliases if a["alias"] == "deepseek")["latest_check"]["dry_run"]
                mon["served"] = "other"
                await ctl.watch(c)
                assert not session._summarize(c.status(), None)["model"]["ready"]
                assert not (await c.stop()).error
            assert not any(rt.foreign for rt in cluster.runtimes.values())
            assert not any(st.backends for st in c.gateway.routes.values())
