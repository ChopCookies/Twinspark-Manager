"""Mia's TensorFold data outside the Hub. This module is also a standalone cleanup worker.

Only fixed paths for the reviewed 1214 layout are eligible for removal. The controller,
agent and privileged helper never accept a path, pattern, command, home or login name.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

KIT = "mia-deepseek-v4.1-flash-1214"
PIN = "308cad0fea33d3fddb29c8f4a483b84fa8ae1882"
# Keep existing managed installs visible before the first preparation on the new pin.
_PREVIOUS_PIN = "67f7fe4b014efc6c3b8cde50aacdd0ced9df83c7"
MODEL = "DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
BASE = Path("twinspark-kits/managed") / KIT
WORKER = Path(".cache/dsv41-tensorfold")
# These default locations can also belong to a manual install. Never remove them.
OBSERVED = {
    "mia-deepseek-v4.1-flash-1017": {
        ".cache/huggingface/tensorfold-dsv41/45ee5d0f": "Prepared data",
        ".cache/dsv41-tensorfold/rank-cache-45ee5d0f": "Runtime cache",
        ".cache/dsv41-tensorfold/engram-1bae0e10": "Engram",
    },
    "mia-qwen3.8-flash-next-tensorfold": {".cache/tensorfold-qwen38fn": "Kernel cache and logs"},
    "mia-glm-5.3-flash-tensorfold-1104": {
        ".cache/aevonix-glm53/model": "Weights", ".cache/aevonix-glm53/zig-home": "Runtime cache",
    },
    "mia-inkling-2-small-tensorfold": {
        "models/hf/Inkling-2-Small-EXL3-2.55bpw-g28": "Weights",
        ".cache/tensorfold-inkling2-small": "Kernel cache and logs",
    },
}


def _targets(home: Path, node: str) -> dict[Path, str]:
    cache = BASE / "cache" if node == "A" else WORKER
    targets = {BASE / "weights": "Weights",
               cache / f"prepared-{MODEL}": "Prepared weights",
               cache / f"engram-1589ebaa-r{0 if node == 'A' else 1}": "Engram",
               cache / f"cache-{MODEL}": "Runtime cache",
               cache / f"sessions-{MODEL}": "SSD sessions"}
    if node == "B":
        targets[BASE / "assets"] = "GPU assets"
    elif _exists(home, cache):
        for entry in (home / cache).iterdir():
            if re.fullmatch(rf"assets-{re.escape(MODEL)}-ctx[0-9]{{5,7}}", entry.name):
                targets[cache / entry.name] = "GPU assets"
        targets[cache / "engram-r1-stage"] = "Engram staging"
    return targets


def _exists(home: Path, rel: Path) -> bool:
    path = home
    for part in rel.parts:
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(info.st_mode):
            raise RuntimeError(f"Expected a local directory at ~/{rel}")
    return True


def _mount(fd: int) -> str:
    # st_dev alone misses bind mounts. Both the agent and the cleaner run on Linux.
    if sys.platform != "linux":
        return str(os.fstat(fd).st_dev)
    for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines():
        if line.startswith("mnt_id:"):
            return line.split()[1]
    raise RuntimeError("Cannot check for nested mounts")


@contextmanager
def _directory(root: int, relative: Path, *, worker: bool = False) -> Iterator[int]:
    """Descend one directory at a time, never following symlinks or crossing mounts."""
    with ExitStack() as stack:
        current = root
        seen = Path()
        for part in relative.parts:
            seen /= part
            if part in ("..", "/"):
                raise RuntimeError("Unsafe kit directory")
            child = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=current)
            stack.callback(os.close, child)
            if _mount(current) != _mount(child) and not (worker and seen in (BASE, WORKER)):
                raise RuntimeError("Refusing to cross a mount in kit storage")
            current = child
        yield current


def _walk(fd: int, digest: Any, *, clear: bool = False) -> int:
    """Count allocated file blocks. Removal uses the same descriptor-relative traversal."""
    size = 0
    for name in sorted(os.listdir(fd)):
        st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        digest.update(repr((name, st.st_dev, st.st_ino, st.st_ctime_ns, st.st_size, st.st_blocks)).encode())
        if stat.S_ISDIR(st.st_mode):
            with _directory(fd, Path(name)) as child:
                size += _walk(child, digest, clear=clear)
            if clear:
                os.rmdir(name, dir_fd=fd)
        elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            size += st.st_blocks * 512
            if clear:
                os.unlink(name, dir_fd=fd)
        else:
            raise RuntimeError("Linked or special file in kit storage. Review the directory first.")
    return size


def _managed(home: Path, node: str) -> bool:
    base = home / BASE
    if not _exists(home, BASE):
        return False
    marker = base / ("run.log" if node == "A" else ".twinspark-mirror")
    if not marker.is_file() or marker.is_symlink() or base.stat().st_uid != home.stat().st_uid:
        return False
    return (marker.stat().st_uid == home.stat().st_uid and marker.stat().st_nlink == 1
            and not base.stat().st_mode & 0o077
            and (node == "B" or any(_exists(home, BASE / pin / ".git") for pin in (PIN, _PREVIOUS_PIN))))


def _scan(home: Path, targets: dict[Path, str], *, worker: bool = False) -> dict:
    groups: list[dict] = []
    digest = hashlib.sha256()
    for rel, label in sorted(targets.items()):
        if not _exists(home, rel):
            continue
        # The transient service has a separate writable bind mount at each of these roots.
        root = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with _directory(root, rel, worker=worker) as fd:
                info = os.fstat(fd)
                digest.update(repr((str(rel), info.st_dev, info.st_ino, info.st_ctime_ns)).encode())
                size = _walk(fd, digest)
        finally:
            os.close(root)
        groups.append({"path": f"~/{rel}", "label": label, "size_bytes": size})
    return {"groups": groups, "size_bytes": sum(g["size_bytes"] for g in groups), "stamp": digest.hexdigest()}


def inventory(home: Path, node: str) -> dict:
    rows = {}
    for name in (KIT, *OBSERVED):
        try:
            targets = (_targets(home, node) if name == KIT else
                       {Path(p): label for p, label in OBSERVED[name].items()})
            row = _scan(home, targets)
            if row["size_bytes"]:
                row["managed"] = name == KIT and _managed(home, node)
                rows[name] = row
        except (RuntimeError, OSError) as exc:
            rows[name] = {"error": str(exc), "managed": False}
    return rows


def _idle(home: Path, targets: dict[Path, str]) -> None:
    """Check all running containers, including a detached kit, a sidecar or an unrelated mount user."""
    ids = subprocess.check_output(["/usr/bin/docker", "ps", "-q"], text=True, timeout=10).split()
    if not ids:
        return
    fmt = "{{.Name}} {{json .Mounts}}"
    rows = subprocess.check_output(["/usr/bin/docker", "inspect", "--type", "container", "--format", fmt, *ids],
                                   text=True, timeout=15).splitlines()
    if len(rows) != len(ids):
        raise RuntimeError("Cannot verify Docker mounts")
    for row in rows:
        name, mounts = row.split(" ", 1)
        if name.lstrip("/") in {"dsv41-1214-exl3-tf", "dsv41-1214-vision"}:
            raise RuntimeError("Stop DeepSeek 1214 on both Sparks before removing files")
        for mount in json.loads(mounts) or []:
            if source := mount.get("Source"):
                path = Path(source).resolve()
                if any((home / rel).is_relative_to(path) or path.is_relative_to(home / rel) for rel in targets):
                    raise RuntimeError(f"Container {name} is using the model files")


def plan(home: Path, node: str, scope: str, *, expected: str = "", worker: bool = False) -> dict:
    """Validate a preview again under the launcher's lock immediately before removal."""
    import fcntl

    if node not in ("A", "B") or scope not in ("all", "sessions"):
        raise RuntimeError("Unknown kit storage selection")
    targets = _targets(home, node)
    if scope == "sessions":
        targets = {p: label for p, label in targets.items() if label == "SSD sessions"}
    managed = _managed(home, node)
    if not managed and (node == "A" or any(_exists(home, p) for p in targets)):
        raise RuntimeError("Missing or unsafe managed kit marker. Manual installations are read-only.")
    with ExitStack() as stack:
        root = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, root)
        if managed:
            base = stack.enter_context(_directory(root, BASE, worker=worker))
            lock = os.open("run.log" if node == "A" else ".twinspark-mirror",
                           os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=base)
            stack.callback(os.close, lock)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A kit operation is still in progress") from exc
        row = _scan(home, targets, worker=worker)
        if expected and row["stamp"] != expected:
            raise RuntimeError("Kit files changed. Preview the removal again.")
        _idle(home, targets)
        if worker:
            if not expected or not managed:
                raise RuntimeError("Missing removal preview or managed kit")
            if node == "A" and scope == "all":
                # Invalidate first. Even interrupted cleanup must require a fresh Prepare.
                for name in ("prepared.json", "launched.json"):
                    try:
                        os.unlink(name, dir_fd=base)
                    except FileNotFoundError:
                        pass
            for rel in targets:
                if not _exists(home, rel):
                    continue
                with _directory(root, rel, worker=True) as fd:
                    _walk(fd, hashlib.sha256(), clear=True)
                # Keep B's two mirror directories and marker together for subsequent rsync.
                if node == "A" and rel == BASE / "weights":
                    os.rmdir("weights", dir_fd=base)
        return {**row, "managed": managed}


def privileged(params: dict) -> dict:
    """privd has ProtectHome=true. Use a short-lived, read-only unit with two fixed write exceptions.

    Docker writes prepared files under root-owned directories. Do not change their ownership,
    grant write access to the agent, run recipe code, or expose a general-purpose remove action.
    """
    import pwd

    from . import selfupdate

    node, scope, stamp = (params.get(k) for k in ("node", "scope", "stamp"))
    if (set(params) != {"node", "scope", "stamp"} or node not in ("A", "B") or scope not in ("all", "sessions")
            or not isinstance(stamp, str) or not re.fullmatch("[0-9a-f]{64}", stamp)):
        raise RuntimeError("Invalid DeepSeek removal request")
    user = selfupdate.service_user()
    if not user:
        raise RuntimeError("Cannot verify the agent account")
    account = pwd.getpwnam(user)
    home = Path(account.pw_dir)
    if not account.pw_uid or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", str(home)) or ".." in home.parts:
        raise RuntimeError("Expected a non-root agent account with a local home")
    selfupdate.install_venv()
    script = Path(__file__).absolute()
    selfupdate._root_controlled(script)
    paths = [home / BASE] + ([home / WORKER] if node == "B" else [])
    args = ["/usr/bin/systemd-run", "--quiet", "--wait", "--pipe", "--collect",
            "-p", "ProtectSystem=strict", "-p", "ReadWritePaths=" + " ".join("-" + str(p) for p in paths),
            "-p", "PrivateNetwork=yes", "-p", "NoNewPrivileges=yes", "-p", "PrivateTmp=yes",
            "-p", "CapabilityBoundingSet=CAP_DAC_OVERRIDE", "-p", "RuntimeMaxSec=100",
            "/usr/bin/python3", "-IS", str(script), user, node, scope, stamp]
    p = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=115)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-350:] or "Kit cleanup failed. Check the node and refresh Model files.")
    return json.loads(p.stdout)


if __name__ == "__main__":
    import pwd

    login, side, selection, preview = sys.argv[1:]
    account = pwd.getpwnam(login)
    path = Path(account.pw_dir)
    if os.geteuid() != 0 or not account.pw_uid or path.resolve() != path or path.stat().st_uid != account.pw_uid:
        sys.exit("Cannot verify the managed kit home")
    try:
        result = plan(path, side, selection, expected=preview, worker=True)
        print(json.dumps({"freed_bytes": result["size_bytes"]}))
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
