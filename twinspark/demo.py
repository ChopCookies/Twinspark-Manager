"""``tsm demo`` — the whole stack on this machine, no Spark required.

Two dry-run agents, the controller, the gateway and the web GUI, each a real HTTP server
started from config files produced by the same code ``tsm setup`` uses (node B joins with a
real join code). Containers are simulated; model downloads and registry lookups are NOT
(they go through the normal code paths and need internet), so browse, import recipes, plan
and click around freely.

It is also the harness for process-level tests: :class:`DemoCluster` starts and stops the
servers inside any asyncio loop.
"""

from __future__ import annotations

import asyncio
import getpass
import os
import re
import socket
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Optional

import uvicorn

from . import provision, serve
from .cookbook import build_draft, list_recipes
from .provision import Answers, Layout, Provisioner
from .security import SecretsVault


class DemoError(RuntimeError):
    """The demo cannot start on this machine (reported as one line, not a traceback)."""


def _any_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, 0))
        except OSError as e:
            if host == "127.0.0.1":
                raise
            # Linux and Windows route all of 127.0.0.0/8 to loopback; macOS only has 127.0.0.1
            raise DemoError(f"the demo's node B needs the loopback address {host}, which this machine does "
                            f"not have ({e.strerror}). On macOS: sudo ifconfig lo0 alias {host} up") from None
        return s.getsockname()[1]


def _bindable(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
        return True


def free_port(*hosts: str) -> int:
    """A TCP port free on every one of ``hosts`` (default: 127.0.0.1).

    Agents A and B (and their terminals) share one port number but listen on 127.0.0.1 and 127.0.0.2.
    A port the kernel hands out as free on 127.0.0.2 can be taken on 127.0.0.1 by any local service,
    so the demo asks for one that is free on both.
    """
    hosts = hosts or ("127.0.0.1",)
    for _ in range(64):
        port = _any_port(hosts[0])
        if all(_bindable(h, port) for h in hosts[1:]):
            return port
    raise DemoError(f"no TCP port is free on all of {', '.join(hosts)}")


def seed_recipes(controller) -> int:
    n = 0
    for r in list_recipes():
        try:
            controller.create_profile(build_draft(r["name"]))
            n += 1
        except Exception:  # noqa: BLE001 - a duplicate or invalid recipe must not stop the demo
            continue
    return n


class DemoCluster:
    """Controller + gateway + agents A and B on loopback addresses (127.0.0.1 / 127.0.0.2)."""

    def __init__(self, base: Optional[Path] = None, seed: bool = True, mgmt_port: Optional[int] = None,
                 gateway_port: Optional[int] = None, extra: Optional[dict] = None,
                 remote: Optional[dict] = None):
        if (remote or {}).get("terminal") and sys.platform != "linux":
            raise ValueError("the demo terminal requires Linux PTYs; run the demo without --with-terminal")
        self._tmp = None
        if base is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="twinspark-demo-")
            base = Path(self._tmp.name)
        self.base = Path(base)
        self.seed = seed
        self.mgmt_port = mgmt_port or free_port()
        self.gateway_port = gateway_port or free_port()
        # agent A listens on 127.0.0.1, agent B on 127.0.0.2 — the same port must be free on both
        self.agent_port = free_port("127.0.0.2", "127.0.0.1")
        self.terminal_port = free_port("127.0.0.2", "127.0.0.1")
        # remote-management switches to turn on in both nodes' policy ({} = everything off, the default)
        self.remote = dict(remote or {})
        self.extra = extra or {}
        self.a_layout = Layout(self.base / "node-a")
        self.b_layout = Layout(self.base / "node-b")
        self.servers: list[uvicorn.Server] = []
        self.tasks: list[asyncio.Task] = []
        self.controller = None
        self.key = ""

    # ---- provisioning (the same code path as a real install) ------------------------------
    def provision(self) -> None:
        user = getpass.getuser()
        if not provision._USER_RE.fullmatch(user):
            # Sandbox service files describe Linux users, even when the demo runs on Windows.
            user = "twinspark-demo"
        common = dict(service_user=user, mgmt_port=self.mgmt_port,
                      gateway_port=self.gateway_port, gateway_bind="127.0.0.1", agent_port=self.agent_port,
                      terminal_port=self.terminal_port, remote=dict(self.remote),
                      vllm_port=free_port(), runtime_mode="dry-run", peer_ssh_user=user)
        a = Answers(role="controller", node_id="A", hostname="demo-a", qsfp_iface="lo", qsfp_ip="127.0.0.1",
                    peer_ip="127.0.0.2", peer_iface="lo", hf_cache_dir=str(self.base / "node-a" / "hf"),
                    docker_group=False, gateway_mode="in-process",
                    **common)
        a.agent_port = self.agent_port
        pa = Provisioner(a, self.a_layout, systemd=False)
        pa.apply()
        cy = self.a_layout.controller_yaml
        if not re.search(r"(?m)^demo: true$", cy.read_text(encoding="utf-8")):
            with cy.open("a", encoding="utf-8") as f:
                f.write("\n# tsm demo: the GUI notes that its commands are meant for real Sparks\ndemo: true\n")
        # a reused --dir keeps its earlier config files (and their ports): report what will really listen
        from .schemas.config import ControllerConfig, load_config
        cfg = load_config(cy, ControllerConfig)
        self.mgmt_port, self.gateway_port = cfg.listener.port, cfg.gateway_listener.port
        code = provision.make_join(a, pa.vault, pa.pubkey)
        info = provision.decode_join(code)
        b = Answers(role="agent", node_id="B", hostname="demo-b", qsfp_iface="lo",
                    hf_cache_dir=str(self.base / "node-b" / "hf"), docker_group=False, **common)
        provision.apply_join(b, info)
        Provisioner(b, self.b_layout, systemd=False).apply()
        self.key = SecretsVault(self.a_layout.secrets).get("management_api_key")

    # ---- lifecycle ------------------------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.mgmt_port}"

    @property
    def gateway_url(self) -> str:
        return f"http://127.0.0.1:{self.gateway_port}"

    async def _boot(self, servers: list[uvicorn.Server]) -> None:
        for s in servers:
            self.servers.append(s)
            self.tasks.append(asyncio.create_task(s.serve()))
        for _ in range(200):
            if all(s.started for s in servers):
                return
            dead = [t for t in self.tasks if t.done()]
            if dead:
                exc = dead[0].exception()
                await self.stop()
                raise RuntimeError(f"demo server failed to start: {exc!r}")
            await asyncio.sleep(0.05)
        await self.stop()
        raise RuntimeError("demo servers did not start in 10 s")

    async def start(self) -> "DemoCluster":
        self.provision()
        q = "warning"
        # agents first: like a real boot where the controller must wait for them
        servers = [serve.build_agent_server(str(self.a_layout.agent_yaml), q),
                   serve.build_agent_server(str(self.b_layout.agent_yaml), q)]
        if self.remote.get("terminal"):
            servers += [serve.build_termd_server(str(self.a_layout.agent_yaml), q),
                        serve.build_termd_server(str(self.b_layout.agent_yaml), q)]
        await self._boot(servers)
        self.controller, mgmt, gw = serve.build_servers(
            str(self.a_layout.controller_yaml), seed=seed_recipes if self.seed else None, log_level=q)
        await self._boot([mgmt, gw])
        # The HTTP listener comes up before the background hardware check finishes.
        # A client connecting to the demo immediately needs both agents' versions.
        for _ in range(200):
            if all(self.controller.store.kv_get(f"hardware:{n}") for n in self.controller.agents):
                return self
            await asyncio.sleep(0.05)
        await self.stop()
        raise RuntimeError("demo agents did not report their hardware in 10 s")

    async def stop(self) -> None:
        for s in self.servers:
            s.should_exit = True
        for t in self.tasks:
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(t, timeout=10)
        self.servers, self.tasks = [], []
        if self.controller is not None:
            self.controller.store.close()
            self.controller = None
        if self._tmp:
            self._tmp.cleanup()
            self._tmp = None

    async def __aenter__(self) -> "DemoCluster":
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.stop()


def banner(demo: DemoCluster, *, with_terminal: bool = False) -> str:
    """What ``tsm demo`` prints once everything is up: every URL, key and command to get going."""
    inference = SecretsVault(demo.a_layout.secrets).get("inference_api_key")
    env = (f"$env:TSM_API='{demo.url}'; $env:TSM_KEY='{demo.key}'" if os.name == "nt"
           else f"export TSM_API={demo.url} TSM_KEY={demo.key}")
    lines = [
        "TwinSpark demo — two simulated Sparks on this machine (containers are NOT run).",
        f"  Web GUI      {demo.url}/",
        f"  API key      {demo.key}",
        f"  Gateway      {demo.gateway_url}/v1   (inference key {inference})",
        f"  CLI          {env}",
        "               then e.g. tsm status, tsm cookbook list, tsm plan <profile> --draft",
        f"  Files        {demo.base}",
        "  Try: open a profile in the GUI and press Plan. Pinning resolves the model and the image",
        "       online (huggingface.co and the image registry), so it needs internet access.",
        "  Ctrl-C stops everything" + (" and deletes the demo files." if demo._tmp
                                       else f" (files stay in {demo.base})."),
    ]
    if with_terminal:
        lines.append("  Remote page: the terminal is switched on — it opens a real shell as YOUR user on this machine.")
    return "\n".join(lines)


def cmd_demo(args, api=None) -> None:
    async def main() -> None:
        base = Path(args.dir) if args.dir else None
        demo = DemoCluster(base, seed=not args.empty, mgmt_port=args.port,
                           remote={"terminal": True} if getattr(args, "with_terminal", False) else None)
        await demo.start()
        print(banner(demo, with_terminal=getattr(args, "with_terminal", False)))
        try:
            await asyncio.gather(*demo.tasks)
        finally:
            await demo.stop()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\ndemo stopped")
    except DemoError as e:
        raise SystemExit(f"tsm demo: {e}") from None


def add_parsers(sub, cmd) -> None:
    s = cmd("demo", cmd_demo, "try the GUI and CLI on this machine with two simulated Sparks")
    s.add_argument("--port", type=int, help="web GUI port (default: any free port)")
    s.add_argument("--dir", help="keep demo files here instead of a temp dir")
    s.add_argument("--empty", action="store_true", help="do not pre-load the built-in recipes")
    s.add_argument("--with-terminal", action="store_true",
                   help="switch the Remote page's terminal on (opens a real shell as your user on this machine)")
    cmd_demo.local = True
