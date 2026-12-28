"""Controller and Agent configuration models + YAML loading.

Mirrors /etc/twinspark/controller.yaml and /etc/twinspark/agent.yaml (spec §44).
Secrets are never stored in these files — they live in the vault under
``secrets_dir`` and are referenced by slot name only (spec §40).
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Literal, Optional, TypeVar
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .enums import HeadlessMode

_IFACE_RE = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
_MAC_RE = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$")
_HEADER_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")


# Where Cookbook → Community looks by default: eugr's recipes, and NVIDIA's for one or two DGX Sparks.
DEFAULT_RECIPE_SOURCES = (
    "eugr/spark-vllm-docker:recipes",
    "NVIDIA/local-ai-inference-recipes:models/*/dgx-spark-2gpu/linux/vllm/*recipe.yaml",
    "NVIDIA/local-ai-inference-recipes:models/*/dgx-spark/linux/vllm/*recipe.yaml",
)


class Listener(BaseModel):
    bind: str = "127.0.0.1"
    port: int
    tls_cert: Optional[str] = None
    tls_key: Optional[str] = None


class WakeSettings(BaseModel):
    """Wake-on-LAN: the controller broadcasts a magic packet for the node's MAC address."""

    model_config = ConfigDict(extra="forbid")          # a typo such as `mac_address` must not be ignored silently

    mac: str
    # send from this interface / to this broadcast address (the QSFP subnet's broadcast to wake the
    # other Spark over the direct link; 255.255.255.255 on the local LAN)
    iface: Optional[str] = None
    broadcast: str = "255.255.255.255"
    port: int = Field(default=9, ge=1, le=65535)

    @field_validator("mac")
    @classmethod
    def _mac(cls, v: str) -> str:
        v = v.strip().lower().replace("-", ":")
        if not _MAC_RE.match(v):
            raise ValueError(f"not a MAC address: {v!r} (expected aa:bb:cc:dd:ee:ff)")
        return v

    @field_validator("iface")
    @classmethod
    def _iface(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not _IFACE_RE.match(v):
            raise ValueError(f"invalid interface name: {v!r}")
        return v

    @field_validator("broadcast")
    @classmethod
    def _bcast(cls, v: str) -> str:
        try:
            ipaddress.IPv4Address(v)
        except ValueError as exc:
            raise ValueError(f"broadcast must be an IPv4 address: {v!r}") from exc
        return v


class PlugRequest(BaseModel):
    """One HTTP call that switches a smart plug / PDU outlet. Taken from the config file only —
    never from an API caller — so it may point at a private address."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["GET", "POST", "PUT"] = "GET"
    url: str
    body: Optional[str] = Field(default=None, max_length=4096)
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        parts = urlsplit(v)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("plug URL must be http:// or https:// with a host name")
        return v

    @field_validator("headers")
    @classmethod
    def _headers(cls, v: dict[str, str]) -> dict[str, str]:
        for k, val in v.items():
            if not _HEADER_RE.match(k) or "\n" in val or "\r" in val:
                raise ValueError(f"invalid header {k!r}")
        return v


class PlugSettings(BaseModel):
    """Out-of-band power for a node whose OS is hung or off. ``${secret:plug_token}`` in the URL,
    body or a header is replaced from the vault (``sudo tsm remote plug-token``)."""

    model_config = ConfigDict(extra="forbid")

    on: Optional[PlugRequest] = None
    off: Optional[PlugRequest] = None
    cycle: Optional[PlugRequest] = None     # a single call that cuts and restores power, if the plug can
    settle_s: float = Field(default=8.0, ge=1, le=120)   # off -> on pause when there is no `cycle`

    @model_validator(mode="before")
    @classmethod
    def _yaml_booleans(cls, data):
        """YAML 1.1 reads an unquoted ``on:`` / ``off:`` key as the booleans True / False. That is exactly
        what a person writes here, so accept it instead of silently dropping the plug's actions."""
        if isinstance(data, dict) and (True in data or False in data):
            data = {("on" if k is True else "off" if k is False else k): v for k, v in data.items()}
        return data


class NodeEndpoint(BaseModel):
    """How the controller reaches one Spark and how vLLM on it is wired."""

    agent_url: str                          # e.g. http://192.168.100.2:9443
    qsfp_ip: Optional[str] = None           # IP on the direct 200G link (NCCL / sync)
    qsfp_iface: Optional[str] = None        # e.g. enp1s0f1np1 (NCCL_SOCKET_IFNAME)
    # RoCE devices NCCL may use (NCCL_IB_HCA). Each GB10 QSFP port is fed by TWO
    # PCIe Gen5 x4 links that show up as two RoCE devices (e.g. rocep1s0f1 and
    # roceP2p1s0f1). Listing both lets NCCL reach ~200 Gb/s; one alone caps at ~100.
    rdma_hcas: list[str] = Field(default_factory=list)
    ib_gid_index: Optional[int] = Field(default=None, ge=0, le=255)   # RoCE v2 IPv4 GID
    ssh_user: Optional[str] = None          # rsync target user for weight sync
    ssh_host: Optional[str] = None          # defaults to qsfp_ip
    ssh_port: int = Field(default=22, ge=1, le=65535)    # only probed, to tell "agent down" from "host down"
    # remote management (all optional; see docs/remote-management.md)
    terminal_port: int = Field(default=9444, ge=1024, le=65535)   # tsm-termd on that node
    wake: Optional[WakeSettings] = None
    plug: Optional[PlugSettings] = None

    @field_validator("rdma_hcas")
    @classmethod
    def _hca_names(cls, v: list[str]) -> list[str]:
        for h in v:
            if not _IFACE_RE.match(h):
                raise ValueError(f"invalid RDMA device name: {h!r}")
        return v

    @field_validator("qsfp_iface")
    @classmethod
    def _iface(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not _IFACE_RE.match(v):
            raise ValueError(f"invalid interface name: {v!r}")
        return v

    @property
    def sync_host(self) -> Optional[str]:
        return self.ssh_host or self.qsfp_ip


class RuntimeSettings(BaseModel):
    """Where vLLM listens internally, where model weights live, container options."""

    vllm_port: int = 8100                   # internal; the stable gateway is on 8000
    hf_cache_dir: str = "/var/lib/twinspark/hf-cache"
    compile_cache_dir: str = "/var/cache/twinspark/compile"   # survives switches (§24)
    mods_dir: str = "/var/lib/twinspark/mods"                 # eugr-style mods (run.sh)
    master_port: int = 29501                # torch.distributed rendezvous (native)
    ray_port: int = 6379
    health_timeout_s: int = 2400            # big models + CUDA graph capture are slow
    drain_timeout_s: int = 30
    # what a switch does with requests still running after drain_timeout_s: abort the switch (the old
    # model keeps serving), wait for them (up to drain_wait_max_s), or force (end them)
    drain_policy: Literal["abort", "wait", "force"] = "abort"
    drain_wait_max_s: int = Field(default=3600, ge=1)
    # before the old model is stopped, ask the pinned image whether it knows the profile's flags, parsers,
    # speculative method and architecture (agent.probe): enforce = refuse the switch, warn = note it, off
    image_check: Literal["enforce", "warn", "off"] = "enforce"
    max_download_gib: Optional[float] = Field(default=None, gt=0)
    min_disk_free_gib: float = Field(default=2.0, ge=0)
    allow_image_pull: bool = True

    # ---- container wiring -------------------------------------------------
    # "rdma": --device /dev/infiniband + IPC_LOCK (enough for NCCL over RoCE).
    # "privileged": --privileged, exactly like eugr/spark-vllm-docker's default.
    container_mode: Literal["rdma", "privileged"] = "rdma"
    shm_size: str = "16g"
    nofile_limit: int = Field(default=1048576, ge=1024)
    # Persist FlashInfer / Triton / TileLang / vLLM JIT caches across switches
    # (cold start drops from ~9 min to a couple of minutes on a warm cache).
    cache_mounts: bool = True

    # ---- memory hygiene on unified memory -------------------------------------
    # vLLM's startup gate on GB10 reads *free* memory; page cache left over from
    # loading 150+ GB of weights counts as used. Dropping it before start is what
    # every dual-Spark recipe does by hand. Needs tsm-privd (root helper).
    drop_caches_before_start: bool = True
    # Refuse to start (and roll back) instead of letting vLLM fail after minutes
    # when free memory is below gpu_memory_utilization * MemTotal.
    free_memory_gate: bool = True
    privd_socket: str = "/run/twinspark/privd.sock"

    # ---- transfers -----------------------------------------------------------
    download_workers: int = Field(default=8, ge=1, le=64)
    verify_hashes: bool = True             # sha256 vs. the Hub's LFS metadata
    sync_streams: int = Field(default=4, ge=1, le=16)   # parallel rsync over QSFP
    ssh_cipher: str = "aes128-gcm@openssh.com"
    # Dedicated key + known_hosts for A -> B weight sync (written by `tsm setup`). Unset: the
    # service user's default ~/.ssh identities are used.
    ssh_key: Optional[str] = None
    ssh_known_hosts: Optional[str] = None

    @field_validator("shm_size")
    @classmethod
    def _shm(cls, v: str) -> str:
        if not re.match(r"^[0-9]+[bkmg]?$", v.lower()):
            raise ValueError("shm_size must look like '16g'")
        return v


class WatchdogSettings(BaseModel):
    """Post-activation health watch (the model can still die after 'healthy')."""

    enabled: bool = True
    interval_s: float = Field(default=15.0, gt=0)
    auto_recover: bool = True               # re-activate the same revision
    max_recoveries_per_hour: int = Field(default=3, ge=0)


_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,62}$")


class FallbackTarget(BaseModel):
    """Where an alias's requests go while it is switching or down: another alias of this gateway, or an
    external OpenAI-compatible endpoint (its key in the vault slot ``fallback_api_key``)."""
    model_config = ConfigDict(extra="forbid")

    alias: Optional[str] = None
    url: Optional[str] = None              # ``https://host/v1``
    model: Optional[str] = Field(None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def _one_target(self) -> "FallbackTarget":
        if bool(self.alias) == bool(self.url):
            raise ValueError("a fallback is either another alias or an external url")
        if self.alias and not _ALIAS_RE.match(self.alias):
            raise ValueError("fallback alias: letters, digits and . _ : - (up to 63)")
        if self.url:
            parts = urlsplit(self.url)
            if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password \
                    or parts.query or parts.fragment or any(ord(c) < 33 for c in self.url) or len(self.url) > 2048:
                raise ValueError("fallback url: http(s)://host[:port]/path without credentials, query or fragment")
            # its key and the prompts travel there: plain http only to this machine (a local proxy)
            if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("an external fallback must use https:// (plain http only to localhost)")
            if not self.model:
                raise ValueError("an external fallback needs the model name to ask it for")
        return self


class GatewaySettings(BaseModel):
    """How the gateway picks a backend (master plan §3.3). Editable at runtime (GUI, `tsm gateway set`)."""
    model_config = ConfigDict(extra="forbid")

    affinity: bool = True                  # replicated: a session (session-id / prompt_cache_key) stays on a node
    balance: Literal["least-inflight", "round-robin"] = "least-inflight"
    weights: dict[Literal["A", "B"], float] = Field(default_factory=dict)   # replicated: share per node
    fallbacks: dict[str, FallbackTarget] = Field(default_factory=dict, max_length=32)
    # what people read in their chat app while the model is not loaded (keys with busy_reply "message");
    # empty: a sentence that says what the Sparks do instead
    busy_message: str = Field(default="", max_length=500)

    @field_validator("busy_message")
    @classmethod
    def _busy_message(cls, v: str) -> str:
        return v.strip()

    @field_validator("weights")
    @classmethod
    def _weights(cls, v: dict) -> dict:
        for node, w in v.items():
            if not (0 <= w <= 100) or w != w:
                raise ValueError(f"weight of node {node} must be between 0 and 100")
        return v

    @model_validator(mode="after")
    def _no_loops(self) -> "GatewaySettings":
        for alias, fb in self.fallbacks.items():
            if not _ALIAS_RE.match(alias):
                raise ValueError(f"invalid alias {alias!r}")
            if fb.alias == alias:
                raise ValueError(f"{alias} cannot fall back to itself")
        return self


CATALOG_URL = "https://raw.githubusercontent.com/ChopCookies/Twinspark-Manager/main/catalog/index.json"


class CookbookSettings(BaseModel):
    """The recipe catalog and community reports (docs/cookbook.md)."""
    model_config = ConfigDict(extra="forbid")
    # new and corrected recipes from the repository's main branch; "" switches it off (air-gapped)
    catalog_url: Optional[str] = CATALOG_URL
    catalog_refresh_hours: float = Field(default=24.0, ge=0, le=720)     # 0: only on `tsm cookbook refresh`
    # where `tsm cookbook report` sends a result (opt-in, previewed) and the Cookbook reads totals from;
    # a TwinSpark community endpoint (community/strato) — unset: no reports, no totals
    community_url: Optional[str] = None

    @field_validator("catalog_url", "community_url")
    @classmethod
    def _https(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        parts = urlsplit(v)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("must be an https:// URL without credentials")
        return v


class ControllerConfig(BaseModel):
    node: "NodeIdentity"
    db_path: str = "/var/lib/twinspark/state.db"
    secrets_dir: str = "/etc/twinspark/secrets"
    listener: Listener = Field(default_factory=lambda: Listener(bind="127.0.0.1", port=8443))
    gateway_listener: Listener = Field(default_factory=lambda: Listener(bind="0.0.0.0", port=8000))
    # standalone: the gateway runs as its own service (twinspark-gateway.service), so a controller restart
    # keeps running streams (master plan §3.2); in-process: 0.6's single process. See docs/gateway.md.
    gateway_mode: Literal["in-process", "standalone"] = "in-process"
    gateway_state_path: str = "/var/lib/twinspark/gateway-state.json"
    gateway_control_socket: str = "/run/twinspark-gateway/control.sock"
    nodes: dict[str, NodeEndpoint] = Field(default_factory=dict)   # {"A": ..., "B": ...}
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    autostart: bool = True                  # re-activate the last healthy revision at boot
    demo: bool = False                      # set by `tsm demo`: the GUI says its commands are for real Sparks
    # after a power cut both nodes boot together: wait this long for the other agent before the
    # autostart decides what to do (0 = do not wait)
    startup_wait_s: int = Field(default=180, ge=0, le=1800)
    auto_rollback: bool = True              # restart previous known-good on failure
    watchdog: WatchdogSettings = Field(default_factory=WatchdogSettings)
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    metrics_interval_s: float = Field(default=10.0, gt=0)
    # which node downloads from the Hub when no node has the weights yet
    download_node: Literal["A", "B"] = "A"
    # GitHub folders ("owner/repo:path[@ref]"), patterns over a repository (a path with "*") and HTTPS
    # Community /api/v1/recipes registries
    recipe_sources: list[str] = Field(default_factory=lambda: list(DEFAULT_RECIPE_SOURCES))
    cookbook: CookbookSettings = Field(default_factory=CookbookSettings)

    management_auth: Literal["none", "apikey"] = "apikey"
    csrf_protection: bool = True
    rate_limit_per_min: int = 600
    remote: dict[str, bool] = Field(
        default_factory=lambda: {"ssh_tunnel": True, "tailscale": False, "lan": False}
    )

    @model_validator(mode="after")
    def _check_nodes(self) -> "ControllerConfig":
        unknown = set(self.nodes) - {"A", "B"}
        if unknown:
            raise ValueError(f"node keys must be 'A' and/or 'B', got {sorted(unknown)}")
        if self.management_auth == "none" and self.listener.bind not in ("127.0.0.1", "::1"):
            raise ValueError("management_auth 'none' is only allowed on a localhost listener")
        return self


class NodeIdentity(BaseModel):
    node_id: Literal["A", "B"]
    role: Literal["controller", "agent"]
    hostname: str = ""


class RemoteMgmtSettings(BaseModel):
    """Where this node keeps remote-management state. What is *allowed* is decided by the
    root-owned policy file, never by this (user-writable-by-root-only, but still) config."""

    policy_path: str = "/etc/twinspark/remote-policy.json"
    # False only for sandbox installs and tests, where nothing is owned by root
    require_root_owned: bool = True
    record_dir: str = "/var/lib/twinspark/terminal"      # terminal session recordings (0600)
    terminal_port: int = Field(default=9444, ge=1024, le=65535)
    shell: Optional[str] = None             # default: the service user's login shell


class AgentConfig(BaseModel):
    node: NodeIdentity
    listener: Listener = Field(default_factory=lambda: Listener(bind="127.0.0.1", port=9443))
    secrets_dir: str = "/etc/twinspark/secrets"
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    # "docker" drives real containers. "dry-run" records every command it WOULD run
    # and simulates healthy containers — safe to use next to an existing vLLM setup.
    runtime_mode: Literal["docker", "dry-run"] = "dry-run"
    docker_bin: str = "docker"
    headless_mode: HeadlessMode = HeadlessMode.HEADLESS_SAFE
    remote_mgmt: RemoteMgmtSettings = Field(default_factory=RemoteMgmtSettings)


ControllerConfig.model_rebuild()

T = TypeVar("T", bound=BaseModel)


def load_config(path: str | Path, model: type[T]) -> T:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # written before 0.8 by `tsm demo` / `tsm setup` on Windows, in the ANSI code page
        text = Path(path).read_text(encoding="cp1252", errors="replace")
    data = yaml.safe_load(text) or {}
    return model.model_validate(data)
