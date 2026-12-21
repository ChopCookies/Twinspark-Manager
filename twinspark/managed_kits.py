"""Non-root steps on A for the workstation. No controller key, sudo or user-provided shell."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from ipaddress import IPv4Address
from pathlib import Path
from typing import IO, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import kits
from .client.paths import atomic_write

DEEPSEEK = "mia-deepseek-v4.1-flash-1214"
SUPPORTED = {DEEPSEEK, "mia-deepseek-v4.1-flash-1017", "mia-qwen3.8-flash-next-tensorfold"}
_DEEPSEEK_START_SHA256 = "04cada3dd346f0a208d0b6c71c6cc30157eb07236450e699d093930c35b29239"


class Settings(BaseModel):
    """Only these values cross the SSH boundary. In particular, no path, ref, arbitrary env or argv."""

    model_config = ConfigDict(extra="forbid", strict=True)
    worker: str = Field(max_length=160, pattern=r"^([a-z_][a-z0-9_-]{0,31}@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    fabric_peer: str = ""
    context: int = Field(default=524288, ge=32768, le=1048576)
    parallel: int = Field(default=4, ge=1, le=4)
    port: int = Field(default=8888, ge=1024, le=65535)
    thinking: bool = True
    drafts: bool = True
    vision: bool = True
    pool_tokens: int = Field(default=1572864, ge=32768, le=1572864)
    ssd_session_cache: bool = False

    @field_validator("fabric_peer")
    @classmethod
    def validate_peer(cls, value: str) -> str:
        return str(IPv4Address(value)) if value else ""

    def check(self, kit: kits.Kit) -> None:
        if kit.name not in SUPPORTED or not kit.revision:
            raise ValueError("this kit has no managed launcher")
        if self.ssd_session_cache and kit.name != DEEPSEEK:
            raise ValueError("SSD session caching is only configurable for DeepSeek 1214")
        if kit.name == DEEPSEEK:
            if self.pool_tokens < self.context:
                raise ValueError("the shared pool must cover at least one context window")
            if self.port in (18950, 29571):
                raise ValueError("this port is reserved by TensorFold")

    def environment(self, kit: kits.Kit) -> dict[str, str]:
        self.check(kit)
        env = dict(WORKER=self.worker, FABRIC_PEER=self.fabric_peer, CONTEXT=str(self.context),
                   PARALLEL=str(self.parallel), THINKING=str(int(self.thinking)), DRAFTS=str(int(self.drafts)),
                   PREPARE="0", SERVED_NAME=kit.served_name, API_KEY="0")
        if kit.name == DEEPSEEK:
            env.update(POOL_TOKENS=str(self.pool_tokens), VISION=str(int(self.vision)), MODEL_REPO=kit.model)
        return {**env, **kit.launch_env(self.port)}


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["prepare", "check", "launch"]
    revision: str
    settings: Settings
    since: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class StepError(Exception):
    pass


def prepared_settings(kit: kits.Kit) -> dict | None:
    """Offer the SSH user's saved preparation when the controller shares that home.

    The SSH preflight still checks the exact marker, checkout and both nodes.
    Never derive an SSH destination or SSD opt-in from a file on the server.
    """
    path = Path.home() / "twinspark-kits" / "managed" / kit.name / "prepared.json"
    try:
        if kit.name not in SUPPORTED or not path.is_file() or path.resolve() != path:
            return None
        with path.open("rb") as stream:
            raw = stream.read(8193)
        if len(raw) > 8192:
            return None
        step = Step.model_validate_json(raw)
        step.settings.check(kit)
        if step.action != "prepare" or step.revision != kit.revision:
            return None
        return step.settings.model_dump(include={"parallel", "pool_tokens", "context", "vision",
                                                 "port", "drafts", "thinking"})
    except (OSError, RuntimeError, ValueError):
        return None


def _run(argv: list[str], cwd: Path, log: IO, env: dict[str, str], label: str, *, capture: bool = False) -> str:
    """The build and downloads can be very verbose; don't send them or credentials to the browser."""
    print(f"\n--- {label} ---", file=log, flush=True)
    try:
        p = subprocess.run(argv, cwd=cwd, stdin=subprocess.DEVNULL, env=env, stderr=log,
                           stdout=subprocess.PIPE if capture else log, text=True)
    except OSError as exc:
        raise StepError(f"{label}: cannot run {argv[0]}") from exc
    if p.returncode:
        raise StepError(f"{label} failed (exit {p.returncode})")
    return p.stdout.strip() if capture else ""


def _source(kit: kits.Kit, base: Path, log: IO, env: dict[str, str], prepare: bool) -> Path:
    path = base / kit.revision
    if prepare and not path.exists():
        _run(["git", "clone", "--no-checkout", kit.repo, kit.revision], base, log, env, "Clone recipe")
        _run(["git", "checkout", "--detach", kit.revision], path, log, env, "Select recipe version")
    if not (path / ".git").is_dir() or path.is_symlink():
        raise StepError("Prepare this kit first")
    if _run(["git", "rev-parse", "HEAD"], path, log, env, "Check pin", capture=True) != kit.revision:
        raise StepError("Unexpected kit revision")
    # local.sh is executable bash and .env can change build sources. Managed checkouts use neither.
    if any((path / name).exists() for name in ("scripts/local.sh", ".env")) or _run(
            ["git", "status", "--porcelain"], path, log, env, "Check recipe files", capture=True):
        raise StepError("Modified managed checkout; review it before preparing again")
    return path


# Both upstream rsyncs use --delete. Keep their destinations in a dedicated, marked tree; never let a
# settings field select it. Check on B itself (its login user and home may be different from A's).
_WORKER_DIR = """
import shutil
import sys
from pathlib import Path
home = Path.home().resolve()
root = home / "twinspark-kits" / "managed" / "mia-deepseek-v4.1-flash-1214"
targets = (root / "weights", root / "assets")
if any(p.resolve() != p or p.is_mount() for p in targets):
    raise SystemExit("refusing a symlinked or mounted destination")
marker = root / ".twinspark-mirror"
if not marker.exists():
    if sys.argv[1] != "prepare":
        raise SystemExit("prepare the worker mirror first")
    if any(p.exists() for p in targets):
        raise SystemExit("refusing an existing unmarked worker directory")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 300 * 1024**3:
        raise SystemExit("allow 300 GiB free on the worker")
    for p in targets:
        p.mkdir(mode=0o700)
    marker.touch(exist_ok=False)
elif not all(p.is_dir() for p in targets) or marker.is_symlink() or not marker.is_file():
    raise SystemExit("invalid worker mirror")
print(root)
"""


def _launch_command(kit: kits.Kit, path: Path, settings: Settings) -> list[str]:
    """Keep live session reuse on both ranks without giving TensorFold a disk tier."""
    start = path / kit.start
    if kit.name != DEEPSEEK or settings.ssd_session_cache:
        return [str(start)]

    # 67f7fe4 hardcodes /sessions in the shared environment and both Docker commands.
    # A smaller disk budget merely evicts files after writing. Adapt only this reviewed
    # script in memory, leaving the managed checkout and the preparation pin intact.
    raw = start.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DEEPSEEK_START_SHA256:
        raise StepError("DeepSeek launcher changed. Review RAM-only session support before switching models.")
    script = "".join(line for line in raw.decode().splitlines(keepends=True) if ":/sessions" not in line)
    setup = "dsv41_engine_env ENGINE_ENV"
    script = script.replace(setup, setup + """
for key in "${!ENGINE_ENV[@]}"; do
  case "${ENGINE_ENV[$key]}" in
    TF_DSV41_SESSION_DISK=*|TF_DSV41_SESSION_DISK_*=*) unset 'ENGINE_ENV[key]' ;;
  esac
done
unset key
""", 1)
    # start.sh resolves its recipe directory from $0. No user values enter the script.
    return ["/bin/bash", "-c", script, str(start)]


def execute(kit: kits.Kit, step: Step, home: Path, log: IO) -> None:
    opts = step.settings
    opts.check(kit)
    if step.revision != kit.revision:
        raise StepError("Recipe version mismatch; update the workstation and node A")
    base = home / "twinspark-kits" / "managed" / kit.name
    # Inherit login paths and the user's HF/SSH access, never TSM_KEY or arbitrary engine overrides.
    env = {k: os.environ[k] for k in ("PATH", "USER", "LANG", "SSH_AUTH_SOCK", "HF_HOME")
           if k in os.environ}
    # install.sh puts hf beside tsm in its virtualenv, not necessarily on a non-interactive SSH PATH.
    env.update(HOME=str(home), PATH=f"{Path(sys.executable).parent}:{home}/.local/bin:{env.get('PATH', os.defpath)}")
    env.update(opts.environment(kit), STATE_DIR=str(base / "state"))
    prepare = step.action == "prepare"
    path = _source(kit, base, log, env, prepare)
    marker = base / "prepared.json"
    # Launch-only choices must also match prepared.json files written before the toggle existed.
    identity = step.model_copy(update={"action": "prepare"}).model_dump_json(
        exclude={"since": True, "settings": {"ssd_session_cache"}})
    if not prepare and (not marker.is_file() or marker.read_text() != identity):
        raise StepError("Prepare this kit with these settings first")
    if prepare:
        marker.write_text("")  # a failed rebuild must not be reported as prepared
    worker = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
              "--", opts.worker]
    _run(["docker", "info"], path, log, env, "Docker on A")
    _run([*worker, "docker info"], path, log, env, "SSH and Docker on B")
    if kit.name == DEEPSEEK:
        local = base / "weights"
        if prepare and not local.exists() and shutil.disk_usage(base).free < 600 * 1024**3:
            raise StepError("Allow 600 GiB free on node A for the first 1214 preparation")
        remote = _run([*worker, shlex.join(["python3", "-c", _WORKER_DIR, step.action])], path, log, env,
                      "Check worker mirror (allow 300 GiB on B for first prepare)", capture=True)
        cache = base / "cache"
        if (not re.fullmatch(r"/[a-zA-Z0-9_./-]+", remote) or ".." in remote
                or not remote.endswith(f"/twinspark-kits/managed/{kit.name}")
                or local.resolve() != local or cache.is_symlink()):
            raise StepError("Unsafe weight directory")
        env.update(MODEL_DIR=str(local), WORKER_MODEL_DIR=f"{remote}/weights", MODEL_NAME=kit.model.split("/")[1],
                   CACHE_ROOT=str(cache), WORKER_ASSETS_DIR=f"{remote}/assets")
        if prepare:
            _run(["hf", "download", kit.model, "--local-dir", str(local)], path, log, env, "Download EXL3 weights")
    if prepare:
        _run([str(path / kit.prepare)], path, log, env, "Build image and prepare both nodes")
        marker.write_text(identity)
        return
    # Validate the reviewed launcher during preflight, before a handover stops the active model.
    command = _launch_command(kit, path, opts)
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", opts.port))
        except OSError as exc:
            raise StepError("The engine port on A is already in use") from exc
    if step.action == "launch":
        try:
            if kit.name == DEEPSEEK:
                mode = "RAM and SSD" if opts.ssd_session_cache else "RAM only"
                print(f"Session cache on both Sparks: {mode}", file=log, flush=True)
            _run(command, path, log, env, "Start both ranks")
        except StepError:
            _run([str(path / kit.stop)], path, log, env, "Clean up failed launch")
            raise
        if step.since is not None:
            # Only a successful pinned launch can leave a receipt. Keep the workstation's
            # normal attach available even when Docker inspection or recording fails.
            names = [kit.container]
            if kit.vision_container and opts.vision:
                names.append(kit.vision_container)
            inspect = ["docker", "inspect", "--type", "container", "--format", "{{.Id}}"]
            try:
                local_ids = _run([*inspect, *names], path, log, env, "Record containers on A", capture=True)
                remote_id = _run([*worker, shlex.join([*inspect, kit.container])], path, log, env,
                                 "Record container on B", capture=True)
                ids = {"A": dict(zip(names, local_ids.splitlines(), strict=True)), "B": {kit.container: remote_id}}
                if not all(re.fullmatch("[0-9a-f]{64}", cid) for group in ids.values() for cid in group.values()):
                    raise ValueError("invalid Docker ID")
                short = {n: {name: cid[:12] for name, cid in group.items()} for n, group in ids.items()}
                receipt = {"since": step.since, "revision": step.revision, "ids": short}
                atomic_write(base / "launched.json", json.dumps(receipt).encode())
            except (OSError, ValueError, StepError):
                print("Could not record launch; workstation attach required", file=log)


def run_step(kit: kits.Kit) -> None:
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        sys.exit("Managed kits require a non-root SSH login on node A")
    import fcntl

    home = Path.home().resolve()
    base = home / "twinspark-kits" / "managed" / kit.name
    try:
        step = Step.model_validate_json(sys.stdin.buffer.read(8192))
        step.settings.check(kit)
        if base.resolve() != base or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(home)):
            raise StepError("Managed kits need a local, non-symlinked kit folder and a simple home path")
        os.umask(0o077)
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        if base.stat().st_uid != os.geteuid() or base.stat().st_mode & 0o077:
            raise StepError("Managed kit directory must be private and owned by the SSH user")
        with (base / "run.log").open("a", encoding="utf-8") as log:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(kit, step, home, log)
    except BlockingIOError:
        sys.exit("Another step is already running on node A")
    except (ValidationError, ValueError):
        sys.exit("Invalid kit settings")
    except StepError as exc:
        sys.exit(f"{exc}. See {base}/run.log on node A.")
    except OSError as exc:
        sys.exit(f"Kit filesystem error ({exc.strerror}); check {base} on node A")
