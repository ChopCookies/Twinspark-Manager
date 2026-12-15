"""The researched TP2 kits carry their lane settings through every CLI lifecycle step."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

import pytest

from twinspark import cli_kits, kits

INKLING = "mia-inkling-2-small-tensorfold"
GLM = "mia-glm-5.3-flash-tensorfold-1104"


def test_december_kits_describe_the_stock_tp2_lanes_and_their_evidence():
    inkling, glm = kits.get(INKLING), kits.get(GLM)
    assert inkling.model == "Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw"
    assert inkling.container == "inkling2-small-tf"
    assert inkling.as_dict()["script_settings"] == {"TP": "2", "STOP_WORKERS": "active", "DERISKED": "0"}
    assert glm.model == "Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold"
    assert glm.container == "glm53-spark" and glm.port == 8020
    assert glm.env()["DRAFTER"] == "mtp" and glm.env()["FP8"] == "0"
    assert "MTP drafter probe" in glm.measured["note"]
    assert "DFlash2" in glm.measured["note"] and glm.measured["single_stream_tok_s"] == 37.47
    assert all("experimental" in k.title for k in (inkling, glm))
    assert "#13" in " ".join(inkling.notes) and "#24" in " ".join(inkling.notes)


@pytest.mark.parametrize("settings", [
    [], {"lower_case": "2"}, {"TP": 2}, {"TP": "2\x00"}, {"TP": "2\n4"},
    {"HOST": "0.0.0.0"}, {"PORT": "80"}, {"CONTAINER_NAME": "untracked"},
])
def test_script_settings_reject_invalid_values_and_reserved_bindings(settings):
    doc = json.loads((kits.KITS_DIR / f"{INKLING}.json").read_text())
    doc["script_settings"] = settings
    with pytest.raises(kits.KitError, match="script_settings"):
        kits.parse(doc)


def test_script_settings_cannot_replace_a_custom_host_binding():
    doc = json.loads((kits.KITS_DIR / f"{INKLING}.json").read_text())
    doc["script_env"] = {"host": "BIND_HOST", "port": "API_PORT", "container": "ENGINE_NAME"}
    doc["script_settings"] = {"BIND_HOST": "0.0.0.0"}
    with pytest.raises(kits.KitError, match="cannot replace"):
        kits.parse(doc)


class KitApi:
    def __init__(self, kit, port):
        self.kit, self.port = kit, port
        self.external = None
        self.calls = []

    def __call__(self, method, path, **kwargs):
        self.calls.append(path)
        if path == "/api/v1/status":
            return {"active": None}
        if path == "/api/v1/kits":
            return {"external": self.external}
        if path.endswith("/handover"):
            self.external = {"kit": self.kit.name, "port": self.port}
            return {"external": self.external, "memory": {}}
        if path.endswith("/attach"):
            return {"external": {**self.external, "aliases": ["default"], "served": self.kit.served_name}}
        if path.endswith("/detach"):
            self.external = None
            return {"problems": []}
        raise AssertionError(path)


@pytest.fixture
def kit_scripts(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("kit scripts run on Linux")
    monkeypatch.setattr(cli_kits, "_user", lambda: ("me", tmp_path, os.getuid()))
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    # An ambient four-rank or alternate-weight setup must not change this two-Spark kit's lane.
    for key, value in {"TP": "4", "STOP_WORKERS": "all", "DERISKED": "1",
                       "DRAFTER": "dflash2", "ABLIT": "1", "FP8": "1", "HOST": "0.0.0.0"}.items():
        monkeypatch.setenv(key, value)

    def create(name, start_code=0):
        kit = kits.get(name)
        path = tmp_path / name
        (path / "scripts").mkdir(parents=True)
        log = tmp_path / "scripts.log"
        settings = list(dict(kit.script_settings))
        variables = [*settings, "HOST", "PORT", "CONTAINER_NAME"]
        for action, rel in (("prepare", kit.prepare), ("start", kit.start), ("stop", kit.stop)):
            script = path / rel
            line = '|'.join([action, *(f'{key}=${key}' for key in variables)])
            script.write_text(f'#!/bin/sh\nprintf "%s\\n" "{line}" >> {shlex.quote(str(log))}\n'
                              f'exit {start_code if action == "start" else 0}\n')
            script.chmod(0o755)
        args = argparse.Namespace(name=name, dir=str(path), alias=None, port=9100, yes=True, extra=[],
                                  api="http://127.0.0.1:8443", key="k", secrets_dir="/nonexistent", json=False)
        api = KitApi(kit, 9100)
        monkeypatch.setattr(cli_kits, "_api", lambda args: api)
        return kit, args, api, log

    return create


@pytest.mark.parametrize("name", [INKLING, GLM])
def test_required_lane_settings_reach_preparation_start_and_stop(kit_scripts, name):
    kit, args, api, log = kit_scripts(name)
    with pytest.raises(SystemExit) as prepared:
        cli_kits._prepare(args, kit)
    assert prepared.value.code == 0
    cli_kits._start(args, kit)
    cli_kits._stop(args, kit)
    lines = log.read_text().splitlines()
    assert [line.split('|')[0] for line in lines] == ["prepare", "start", "stop"]
    for line in lines:
        settings = dict(piece.split('=', 1) for piece in line.split('|')[1:])
        assert all(settings[key] == value for key, value in kit.script_settings)
        assert settings["HOST"] == "127.0.0.1" and settings["CONTAINER_NAME"] == kit.container
    assert "PORT=9100" in lines[1] and "PORT=9100" in lines[2]
    assert api.external is None


def test_failed_inkling_start_cleans_up_only_active_tp2_worker(kit_scripts):
    kit, args, api, log = kit_scripts(INKLING, start_code=3)
    with pytest.raises(SystemExit, match="did not start"):
        cli_kits._start(args, kit)
    lines = log.read_text().splitlines()
    assert [line.split('|')[0] for line in lines] == ["start", "stop"]
    assert all("TP=2|STOP_WORKERS=active|DERISKED=0" in line for line in lines)
    assert api.calls[-1] == "/api/v1/kits/detach" and api.external is None
