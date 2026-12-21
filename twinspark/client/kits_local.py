"""Orchestrate curated kits over the workstation's existing, host-key-checked SSH connection.

Only the management API handles credentials. SSH gets a fixed CLI command and typed settings on stdin.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from .. import kits
from ..managed_kits import DEEPSEEK, SUPPORTED, Settings, Step
from .connections import Connection
from .discovery import _FIND_TSM
from .session import ClientSession
from .ssh import SSHError

_COMMAND = _FIND_TSM + """
[ -n "$t" ] || exit 127
exec "$t" kit managed "$1" --yes
"""


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["prepare", "start"]
    connection: str
    confirm: str
    revision: str
    settings: Settings


class OperationError(Exception):
    pass


def _worker(session: ClientSession) -> tuple[set[str], str, str]:
    node = session.node_cfg.get("nodes", {}).get("B") or {}
    peer = node.get("qsfp_ip") or ""
    host = urlparse(node.get("agent_url") or "").hostname or ""
    user = node.get("ssh_user") or ""
    return {peer, host} - {""}, (user + "@" if user else "") + (peer or host), peer


async def _node(session: ClientSession, conn: Connection, path: str, **kw: Any) -> dict:
    if session.current is not conn:
        raise OperationError("Connection changed. Check the original cluster's dashboard before retrying.")
    r = await session.node_request("POST" if "json" in kw else "GET", "/api/v1/kits" + path, timeout=900, **kw)
    if not r.is_success:
        raise OperationError(f"Node A: {str(r.json().get('detail', r.status_code))[:400]}")
    return r.json()


async def _step(session: ClientSession, conn: Connection, kit: kits.Kit, step: Step) -> None:
    if session.current is not conn:
        raise OperationError("Connection changed; no further commands sent")
    # Keep unrelated kits and preparation compatible with older SSH helpers. For
    # 1214 preflight send even False so a legacy helper cannot silently use SSD.
    cache_option = kit.name == DEEPSEEK and step.action != "prepare"
    payload = step.model_dump_json(exclude_none=True, exclude=None if cache_option else {
        "settings": {"ssd_session_cache"}})
    result = await session.run(conn, ["sh", "-c", _COMMAND, "tsm-kit", kit.name], home=session.home,
                               timeout=86400 if step.action == "prepare" else 3600,
                               input=payload.encode())
    if not result.ok:
        if result.rc == 127:
            raise OperationError("Install TwinSpark on node A first")
        raise OperationError(result.stderr.strip()[-450:] or f"Kit {step.action} failed on A (exit {result.rc})")


async def _execute(session: ClientSession, conn: Connection, kit: kits.Kit, req: Request, job: dict) -> None:
    preparing = req.action == "prepare"
    try:
        if not preparing:
            job["phase"] = "Checking the prepared kit and both nodes"
            await _step(session, conn, kit, Step(action="check", revision=kit.revision, settings=req.settings))
        job["phase"] = "Reserving the idle Sparks" if preparing else "Stopping the current model and freeing memory"
        hand = await _node(session, conn, f"/{kit.name}/handover", json={
            "confirm": kit.name, "revision": kit.revision, "preparing": preparing,
            "port": req.settings.port, "context_length": req.settings.context,
            **({"ssd_session_cache": req.settings.ssd_session_cache} if kit.name == DEEPSEEK and not preparing else {}),
        })
        since = hand["external"]["since"]
        release = True
        try:
            if preparing:
                job["phase"] = "Preparing both Sparks · checks existing weights and builds GPU assets as needed"
                await _step(session, conn, kit, Step(action="prepare", revision=kit.revision, settings=req.settings))
            else:
                job["phase"] = "Launching TensorFold on both Sparks"
                await _step(session, conn, kit, Step(action="launch", revision=kit.revision, settings=req.settings,
                                                     since=hand.get("receipt_since")))
                job["phase"] = "Checking health and served model"
                await _node(session, conn, f"/{kit.name}/attach?since={since}", json={})
                release = False
        except (SSHError, ConnectionError, asyncio.CancelledError):
            # A lost attach response can mean a successful launch. Never tear down a
            # potentially serving kit or release a build still running over SSH.
            release = False
            raise
        finally:
            if release:
                result = await _node(session, conn, "/detach", json={
                    "kit": kit.name, "stop": not preparing, "since": since,
                })
                if result.get("problems"):
                    raise OperationError("Could not release both Sparks; check the dashboard and retry Stop")
        job.update(state="done", phase="Prepared · ready to start" if preparing else "Launch completed")
    except SSHError:
        job.update(state="failed", phase="Lost SSH. Check run.log on A before releasing a reservation with Stop.")
    except (OperationError, ConnectionError) as exc:
        job.update(state="failed", phase=str(exc))
    except Exception:  # noqa: BLE001 - never return remote tracebacks or keys
        job.update(state="failed", phase="Unexpected kit response. Check node A and the dashboard before retrying.")


def add_kit_routes(app: FastAPI, session: ClientSession, connected: Callable[[], None]) -> None:
    task: asyncio.Task | None = None
    job: dict[str, Any] = {}

    @app.get("/api/v1/client/kits")
    async def status():
        connected()
        conn = session.current
        assert conn is not None
        _, worker, peer = _worker(session)
        return {"connection": conn.id, "ssh": conn.uses_ssh, "worker": worker, "fabric_peer": peer,
                "pins": {k.name: k.revision for k in kits.load_all().values() if k.name in SUPPORTED},
                "job": job if job.get("connection") == conn.id else None}

    @app.post("/api/v1/client/kits/{name}", status_code=202)
    async def start(name: str, req: Request):
        nonlocal task, job
        connected()
        conn = session.current
        if not conn or conn.id != req.connection or not conn.uses_ssh or conn.ssh_user == "root":
            raise HTTPException(409, "Connect to node A as a non-root user over SSH or Tailscale SSH")
        if req.confirm != name or name not in SUPPORTED:
            raise HTTPException(422, "Confirm the exact name of a managed kit")
        kit = kits.get(name)
        try:
            req.settings.check(kit)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        hosts, _, peer = _worker(session)
        if (req.settings.worker.split("@")[-1] not in hosts or req.settings.worker.startswith("root@")
                or (peer and req.settings.fabric_peer != peer)):
            raise HTTPException(422, "Use node B's configured SSH host and QSFP address")
        try:
            catalog = await _node(session, conn, "")
        except (ConnectionError, OperationError) as exc:
            raise HTTPException(503, str(exc)) from None
        if (catalog.get("managed_protocol") != 1 or req.revision != kit.revision or not any(
                k["name"] == name and k.get("revision") == kit.revision for k in catalog["kits"])):
            raise HTTPException(409, "Update the workstation and node A to the same kit revision")
        if name == DEEPSEEK and req.action == "start" and name not in catalog.get("ssd_session_cache_kits", []):
            raise HTTPException(409, "Update TwinSpark on node A before starting DeepSeek with session cache controls")
        if catalog.get("external") or session.current is not conn or (task and not task.done()):
            raise HTTPException(409, "Stop the current kit or wait for the pending operation first")
        job = {"connection": conn.id, "kit": name, "phase": "Queued", "state": "running", "since": time.time()}
        task = asyncio.create_task(_execute(session, conn, kit, req, job))
        return job
