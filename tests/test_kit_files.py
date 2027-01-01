"""The removal tests operate only in disposable homes. No SSH, system services, Docker or GPUs."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import httpx
import pytest

from twinspark import kits
from twinspark.agent import kit_files as kf
from twinspark.agent.actions import ActionError, AgentActions
from twinspark.controller.agent_client import AgentActionError
from twinspark.controller.app import create_app
from twinspark.managed_kits import DEEPSEEK
from twinspark.schemas.config import AgentConfig, NodeIdentity

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Spark filesystem operations are POSIX")
URL = "/api/v1/models/files/kits/delete"


def _file(home, rel, content="data"):
    p = home / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p


def _home(tmp_path, node):
    home = tmp_path / node
    base = home / kf.BASE
    base.mkdir(parents=True, mode=0o700)
    if node == "A":
        (base / kf.PIN / ".git").mkdir(parents=True)
        for marker in ("run.log", "prepared.json", "launched.json"):
            _file(base, marker)
        _file(base, "cache/assets-" + kf.MODEL + "-ctx1048576/kernel")
    else:
        _file(base, ".twinspark-mirror", "")
    for path in kf._targets(home, node):
        _file(home, path / "nested" / "blob")
    _file(home, kf.WORKER / "engram-unrelated" / "untouched")
    _file(home, kf.WORKER / "logs" / "untouched")
    _file(home, kf.BASE / "cache" / "unknown" / "untouched")
    _file(home, ".cache/huggingface/hub/unrelated/untouched")
    return home


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(kf.subprocess, "check_output", lambda *a, **kw: "")
    return {n: _home(tmp_path, n) for n in "AB"}


def test_previous_checkout_stays_visible_during_recipe_upgrade(pair):
    home = pair["A"]
    (home / kf.BASE / kf.PIN).rename(home / kf.BASE / kf._PREVIOUS_PIN)
    assert kf.inventory(home, "A")[kf.KIT]["managed"]
    (home / kf.BASE / kf._PREVIOUS_PIN).rename(home / kf.BASE / ("f" * 40))
    assert not kf._managed(home, "A")


def test_pinned_paths_and_private_cache_are_distinct_from_hub(pair):
    kit = kits.get(DEEPSEEK)
    assert (kf.KIT, kf.PIN, kf.MODEL) == (DEEPSEEK, kit.revision, kit.model.split("/")[1])
    assert set(kf.OBSERVED) <= set(kits.load_all())
    _file(pair["B"], ".cache/aevonix-glm53/model/weights.bin")
    for node, home in pair.items():
        rows = kf.inventory(home, node)
        if node == "B":
            assert not rows["mia-glm-5.3-flash-tensorfold-1104"]["managed"]
        row = rows[kf.KIT]
        assert row["managed"]
        assert row["size_bytes"] == sum(p.stat().st_blocks * 512 for p in home.rglob("*")
                                        if p.name in ("blob", "kernel"))
        assert {"SSD sessions", "Prepared weights", "Weights", "Engram", "GPU assets"} <= {
            g["label"] for g in row["groups"]}
        assert all("huggingface" not in g["path"] for g in row["groups"])
        if node == "B":
            assert any(g["path"].startswith("~/.cache/dsv41-tensorfold/prepared-") for g in row["groups"])


@pytest.mark.parametrize("node", ["A", "B"])
def test_scopes_and_reprepare(pair, node):
    home = pair[node]
    base = home / kf.BASE
    sessions = kf.plan(home, node, "sessions")
    assert len(sessions["groups"]) == 1
    assert (base / "weights/nested/blob").exists()
    kf.plan(home, node, "sessions", expected=sessions["stamp"], worker=True)
    assert kf.plan(home, node, "sessions")["size_bytes"] == 0
    assert (base / "weights/nested/blob").exists()
    if node == "A":
        assert (base / "prepared.json").exists()
    prev = kf.plan(home, node, "all")
    assert prev["size_bytes"] > 0
    assert kf.plan(home, node, "all", expected=prev["stamp"], worker=True)["size_bytes"] == prev["size_bytes"]
    assert kf.KIT not in kf.inventory(home, node)
    assert len(list(home.rglob("untouched"))) == 4
    if node == "A":
        assert not any((base / p).exists() for p in ("prepared.json", "launched.json", "weights"))
        assert (base / "run.log").exists() and (base / kf.PIN / ".git").exists()
    else:
        assert (base / ".twinspark-mirror").is_file()
        assert all((base / p).is_dir() for p in ("weights", "assets"))


def test_rejects_changes_locks_mounts_and_unmarked_trees(pair, monkeypatch):
    import fcntl

    home = pair["A"]
    base = home / kf.BASE
    prev = kf.plan(home, "A", "all")
    _file(base, "weights/new")
    with pytest.raises(RuntimeError, match="changed"):
        kf.plan(home, "A", "all", expected=prev["stamp"], worker=True)
    assert (base / "prepared.json").exists()
    with (base / "run.log").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="in progress"):
            kf.plan(home, "A", "all")
    (pair["B"] / kf.BASE / ".twinspark-mirror").unlink()
    with pytest.raises(RuntimeError, match="marker"):
        kf.plan(pair["B"], "B", "all")
    monkeypatch.setattr(kf, "_mount", lambda fd: str(fd))
    with pytest.raises(RuntimeError, match="mount"):
        kf.plan(home, "A", "all")


@pytest.mark.parametrize("kind", ["file", "ancestor", "hardlink"])
def test_does_not_follow_links(pair, kind):
    home = pair["B"]
    outside = _file(home, "private/untouched")
    if kind == "ancestor":
        (home / kf.WORKER).rename(home / "previous")
        (home / kf.WORKER).symlink_to(outside.parent)
    elif kind == "file":
        (home / kf.BASE / "weights/link").symlink_to(outside)
    else:
        os.link(outside, home / kf.BASE / "weights/link")
    with pytest.raises(RuntimeError):
        kf.plan(home, "B", "all")
    assert kf.inventory(home, "B")[kf.KIT]["error"]
    assert outside.read_text() == "data"


@pytest.mark.parametrize("name", ["dsv41-1214-vision", "dsv41-1214-exl3-tf", "other"])
def test_detached_and_foreign_containers_block_removal(pair, name, monkeypatch):
    source = pair["A"] / kf.BASE / "weights"
    mounts = [{"Source": str(source)}] if name == "other" else []
    monkeypatch.setattr(kf.subprocess, "check_output",
                        lambda cmd, **kw: "abc\n" if cmd[1] == "ps" else f"/{name} {json.dumps(mounts)}\n")
    with pytest.raises(RuntimeError, match="Stop|using"):
        kf.plan(pair["A"], "A", "all")


def test_privileged_worker_never_accepts_paths_or_arbitrary_selections():
    for params in ({"node": "../", "scope": "all"}, {"node": "A", "scope": "weights"},
                   {"node": "A", "scope": "all", "path": "/tmp"}, {"node": "A", "scope": "all", "stamp": "bad"}):
        with pytest.raises(RuntimeError, match="Invalid"):
            kf.privileged({"stamp": "a" * 64, **params})


def test_agent_refuses_dry_run_and_path_arguments(runtime_settings, tmp_path):
    cfg = AgentConfig(node=NodeIdentity(node_id="A", role="agent"), runtime=runtime_settings,
                      secrets_dir=str(tmp_path / "secrets"))
    agent = AgentActions(cfg)
    params = {"node": "A", "kit": kf.KIT, "preview": True, "scope": "all"}
    with pytest.raises(ActionError, match="live Spark"):
        agent.kit_files_delete(params)
    agent.runtime = SimpleNamespace()
    with pytest.raises(ActionError, match="Invalid"):
        agent.kit_files_delete(dict(params, path=".."))


async def test_files_api_previews_both_checks_again_and_uses_only_confirmed_scopes(cluster, pair, monkeypatch):
    ctrl = cluster.controller
    writes = []
    failures = set()

    def fake(node):
        async def call(action, **kw):
            if action == "weights_inventory":
                return {"repos": [], "kit_files": kf.inventory(pair[node], node)}
            assert action == "kit_files_delete" and kw["node"] == node
            if (node, kw["preview"]) in failures:
                raise AgentActionError(action, node, "offline")
            if kw["preview"]:
                return kf.plan(pair[node], node, kw["scope"])
            writes.append(node)
            row = kf.plan(pair[node], node, kw["scope"], expected=kw["stamp"], worker=True)
            return {"freed_bytes": row["size_bytes"]}
        return call

    for n, agent in ctrl.agents.items():
        monkeypatch.setattr(agent, "call", fake(n))
    server = create_app(ctrl, "key", run_startup=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="http://test") as cl:
        req = {"kit": kf.KIT, "scope": "all"}
        assert (await cl.post(URL, json=req)).status_code == 401
        cl.headers["x-api-key"] = "key"
        assert (await cl.post(URL, json=dict(req, path="/"))).status_code == 422
        assert (await cl.post(URL, json=dict(req, kit="../"))).status_code == 409
        assert (await cl.post(URL, json=dict(req, preview=False))).status_code == 422
        inv = (await cl.get("/api/v1/models/files")).json()
        assert not inv["models"]
        row, = inv["kit_files"]
        assert not row["blocked"] and row["size_bytes"] == sum(x["size_bytes"] for x in row["nodes"].values())
        prev = (await cl.post(URL, json=req)).json()
        assert prev["preview"] and set(prev["results"]) == {"A", "B"} and not writes
        remove = dict(req, confirm=kf.KIT, stamps=prev["stamps"], preview=False)
        for state in ("serving", "preparing", "starting", "stop-failed"):
            ctrl.store.kv_set(kits.STATE_KEY, {"kit": kf.KIT, "state": state})
            assert (await cl.get("/api/v1/models/files")).json()["kit_files"][0]["blocked"]
            assert (await cl.post(URL, json=remove)).status_code == 409
        ctrl.store.kv_set(kits.STATE_KEY, {})
        async with ctrl._lock:
            assert (await cl.post(URL, json=remove)).status_code == 409
        failures.add(("B", True))
        assert (await cl.post(URL, json=remove)).status_code == 409
        failures.clear()
        _file(pair["B"], kf.BASE / "weights/extra")
        assert (await cl.post(URL, json=remove)).status_code == 409 and not writes
        remove["stamps"] = (await cl.post(URL, json=req)).json()["stamps"]
        failures.add(("A", False))
        assert (await cl.post(URL, json=remove)).json()["results"]["B"]["error"] and not writes
        failures.clear()
        res = (await cl.post(URL, json=remove)).json()
        assert writes == ["A", "B"] and all(r["freed_bytes"] for r in res["results"].values())
        assert not (await cl.get("/api/v1/models/files")).json()["kit_files"]


def test_start_uses_prepared_geometry_but_never_the_worker_or_ssd_setting(tmp_path, monkeypatch):
    from twinspark.managed_kits import Settings, Step, prepared_settings

    monkeypatch.setenv("HOME", str(tmp_path.resolve()))
    kit = kits.get(kf.KIT)
    settings = Settings(worker="spark@10.0.0.2", parallel=2, pool_tokens=1048576, ssd_session_cache=True)
    step = Step(action="prepare", revision=kit.revision, settings=settings)
    marker = _file(tmp_path, kf.BASE / "prepared.json", step.model_dump_json())
    saved = prepared_settings(kit)
    assert saved["parallel"] == 2 and saved["pool_tokens"] == 1048576
    assert not {"worker", "fabric_peer", "ssd_session_cache"}.intersection(saved)
    for invalid in ("", "{}", step.model_copy(update={"revision": "old"}).model_dump_json()):
        marker.write_text(invalid)
        assert prepared_settings(kit) is None
