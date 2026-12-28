# TwinSpark Manager

[![CI](https://github.com/ChopCookies/Twinspark-Manager/actions/workflows/ci.yml/badge.svg)](https://github.com/ChopCookies/Twinspark-Manager/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-chopcookies.github.io-blue)](https://chopcookies.github.io/Twinspark-Manager/)

Manage **two NVIDIA DGX Spark (GB10) machines** from your Mac, Windows PC or Linux workstation.
The TwinSpark client gives you a local web GUI for switching models, browsing recipes and managing
the cluster. The Sparks run inference headlessly and keep one stable OpenAI-compatible endpoint.

| Where | What runs there |
|---|---|
| Your workstation | `tsm client`: local GUI, saved SSH connections, recipe research and app integrations |
| Spark A | Controller, OpenAI-compatible gateway, node agent and inference runtime |
| Spark B | Node agent and inference runtime |

The client does not replace the node services. Install those once on a new cluster; if TwinSpark
is already running on the Sparks, just install and connect the client. Closing the client ends its
SSH forwards, but deployments and jobs on the Sparks keep running.

> **Status: alpha (0.9.0).** The control path is covered by automated tests (about 1,750). Real Docker
> activation, chat, streaming and shutdown passed on two DGX Sparks with a 135M model (single node
> and two-node PP2) on 2026-09-28, at the code of that day — see the
> [validation note](docs/notes/small-model-validation-2026-09-28.md). Large models, other topologies
> and the newer features (remote management, `tsm qsfp`, everything new in 0.7, `tsm update`) still need
> on-site validation, which is why a new install starts in **dry-run** (nothing is run on your machines) until you
> say otherwise.

---

## Try it first — no Spark needed (1 minute)

```bash
git clone https://github.com/ChopCookies/Twinspark-Manager && cd Twinspark-Manager
python3.12 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/tsm demo
```

`tsm demo` starts two simulated Sparks, the controller, the gateway and the web GUI on this
machine (real HTTP between them, containers simulated) and prints the URL, the keys and a line that
points the CLI at it. Open a profile and press *Plan*, browse the Cookbook; pinning a recipe looks up
the model and image online, so it needs internet access. Ctrl-C removes everything.

Linux and Windows (use `.venv\Scripts\tsm`) work as they are. On macOS the simulated node B needs a
second loopback address first: `sudo ifconfig lo0 alias 127.0.0.2 up`.

## Get started

### 1. Install the client on your workstation

You need Python 3.12 or later, [pipx](https://pipx.pypa.io/) and an OpenSSH client.

```bash
pipx install git+https://github.com/ChopCookies/Twinspark-Manager
tsm client
```

This opens the GUI at `http://127.0.0.1:18765` by default. If the Sparks already run TwinSpark,
skip to [Connect to Spark A](#3-connect-to-spark-a). Otherwise, set up the two nodes once.

### 2. Set up the Spark services (new clusters only)

You need: both Sparks cabled QSFP-to-QSFP, Docker (ships with DGX OS), Python 3.12+ (Ubuntu 24.04
has it), and a user with `sudo`. Setup does not change your network configuration unless you say so
(see the QSFP step below).

**On Spark A** (the machine that hosts the controller and the OpenAI endpoint):

```bash
git clone https://github.com/ChopCookies/Twinspark-Manager && cd Twinspark-Manager
sudo ./install.sh
```

The installer puts the program in `/opt/twinspark`, then starts the guided `tsm setup`. It
detects almost everything and only asks what it cannot know:

| Step | What it does for you |
|---|---|
| QSFP link | finds the cabled interface, its addresses and both RoCE devices; if the link has no (or only one) address it shows the two-subnet plan and **asks** before writing any netplan file — [`tsm qsfp`](docs/qsfp-link.md) |
| Who / where | reuses your existing Hugging Face cache (`~/.cache/huggingface`) and runs as your user, so your docker group and SSH setup just work |
| Reach the GUI | `localhost` + SSH tunnel by default; offers your Tailscale address if it sees one |
| Ports | moves to a free port if `8000` / `8100` are taken by a hand-started vLLM |
| Safety | starts in **dry-run**: containers are simulated until `tsm go-live` |

It then writes the configs, creates the secrets and a dedicated SSH key for weight sync,
installs the systemd units and prints the exact line to run on node B.

**On Spark B** — use the join code Spark A printed. It contains shared secrets; treat it like a password.
Pass `--join -` and paste the code when prompted to keep it out of shell history and the process list:

```bash
git clone https://github.com/ChopCookies/Twinspark-Manager && cd Twinspark-Manager
sudo ./install.sh --join -
```

Lost the code? `sudo tsm join-code` on Spark A prints it again.

### 3. Connect to Spark A

In the workstation GUI, open **Connection → Add a Spark** and enter Spark A's LAN or Tailscale
address and your SSH user. Verify the host key when prompted. The client manages the SSH forwards
and tries to read the API keys; if your SSH user cannot read the vault, paste the keys from
`sudo tsm init --show` on Spark A. **Get started** checks both nodes and shows what to do next.
See the [workstation client guide](docs/client.md) for connection and key storage options.

**Mia's AI Lab on two Sparks:** in the SSH-connected workstation client, open
**Cookbook → TensorFold kits**. Prepare and start DeepSeek V4.1 Flash **1214** (EXL3 mul1), the
separate **1017** checkpoint, or Qwen3.8 Flash Next. These use pinned launchers, not vLLM flags.
Managed 1214 launches reuse prompts in RAM by default. Choose **SSD session caching on both Sparks**
in the **Start** dialog to retain sessions across restarts.
**Model files → Mia’s AI Lab** shows disk usage per Spark. After stopping managed 1214 you can
[remove its model files or clear only its SSD sessions](docs/kits.md#tensorfold-storage).
The [kit guide](docs/kits.md) covers storage, trust, prerequisites and switching back.

Without the client it works as before: `ssh -L 8443:localhost:8443 you@node-a`, browse to
<http://localhost:8443/> and paste the management key (`tsm init --show` prints it again).

### 4. Plan and run a model

Use **Cookbook** in the workstation GUI to import a recipe, pin it and review the plan before
activation. The equivalent CLI commands below run on Spark A, or on your workstation after
configuring the CLI to use the [client's SSH forward](docs/client.md#connect).

```bash
tsm cookbook list                          # built-in single- and dual-Spark recipes
tsm cookbook show glm-5.3-flash-nvfp4-tp2  # what it needs: image, weights, mods
tsm cookbook import glm-5.3-flash-nvfp4-tp2
tsm pin glm-5.3-flash-nvfp4-tp2            # freezes the model commit + image digest (needs Hub + registry access)
tsm plan glm-5.3-flash-nvfp4-tp2           # the exact docker/vllm commands for A and B, nothing started
tsm activate glm-5.3-flash-nvfp4-tp2       # simulates the deployment in dry-run; launches on live nodes
```

Each recipe lists what it needs. Some use a public image that pinning resolves and activation pulls (the
GLM example above, about 184 GiB of weights). Others, such as `deepseek-v4-flash-0731-b12x`, run on a
vLLM image you build yourself with [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker);
`tsm cookbook show` says how.

Clients use `http://node-a:8000/v1`, model `default`, with the `inference_api_key`
(`tsm init --show`). Apps on the computer that runs `tsm client` can use its forward instead; the
Connection page shows that address and copies the key.

**Go live when ready.** While in dry-run, `activate` walks the whole pipeline with simulated
containers, so you can compare `tsm plan` with the command you run by hand today. When it
matches, stop any hand-started vLLM (`tsm foreign ls`) and on **each** node run:

```bash
sudo tsm go-live        # runtime_mode: docker + restarts the agent;  `--revert` goes back
```

Start small: the `smollm2-135m-smoke` recipe (260 MiB) checks the whole path in a minute. Import it and
pin it with the image of the recipe you plan to run (`tsm cookbook import smollm2-135m-smoke`, then
`tsm pin smollm2-135m-smoke --image <image>`), then activate the smoke profile with both nodes live.
`tsm doctor` checks everything
a fast, stable dual-Spark setup needs (driver parity, RDMA, headless, privd, SSH, disk).

### Unattended / scripted

```bash
sudo ./install.sh --yes --qsfp-iface enp1s0f1np1 --qsfp-ip 192.168.100.1 --runtime-mode dry-run
sudo tsm setup --dry          # show what would be written, change nothing
tsm setup --root /tmp/stage --yes --no-start           # build a complete install in a scratch directory (no root needed)
```

`tsm setup --help` lists every flag. Re-running setup is safe: existing config files are kept
(`--force` regenerates them and keeps a `.bak-…` copy), secrets and keys are never rotated.

---

## What you get

- **Workstation client** (`tsm client`): the GUI on your own computer, connected to node A
  by address over SSH or Tailscale with managed forwards, host-key confirmation and a one-time key
  install; three separate states (client connected · agents compatible · model ready). Recipe research
  and agent-app setup run there, so the Sparks keep only lean services (≈100 MiB on node A, ≈50 MiB on
  node B, measured on x86). [docs/client.md](docs/client.md)
- **Web GUI** (served by the client, or by the controller as before): Get started, Dashboard, System
  status, Updates, Profiles, Cookbook, **Integrations**, Model files, Mods, Planner, Diagnostics,
  **Remote**, Jobs, Logs.
- **Recipes → profiles.** Built-in researched configs and community recipes (eugr/spark-vllm-docker
  and NVIDIA's DGX Spark recipes) by URL, paste or file; immutable revisions (model commit + image digest); diff, duplicate,
  known-good tracking; *Pin & prepare* stages weights without touching the model that is serving.
  Reviewed imports can pin and prepare automatically; source updates retain local experiment settings
  and show conflicts before creating an updated profile.
- **Agent clients and evaluation harnesses.** Generate setup files for OpenCode, Aider,
  LangGraph/LangChain, OpenClaw, Hermes and LM Evaluation Harness from stable model aliases.
  Use separate coding/planning models, check protocol compatibility, and record evaluation metrics
  against exact recipe revisions. Simulated checks and imported reports keep their evidence labels.
  With the client, **Hermes** is detected, configured (previewed diff, backup, restore), validated and
  launched on your computer or on node A.
- **Topologies:** `single-a`, `single-b`, `replicated`, `tp2`, `pp2`, `tp-ep`, plus **split**
  profiles (a different model on each node). Native multi-node vLLM or Ray.
- **Safe switching:** preflight → download / rsync A→B over QSFP → drain → stop → reclaim memory →
  start → health → smoke test → route. Before the stop stage the old model keeps serving; after it,
  a failure restores the previous known-good deployment.
- **Stable gateway:** aliases, real SSE streaming, in-flight draining with a choice of what happens to long
  requests. **One key per app** (limited to aliases, expirable, revocable) with tokens per key and day;
  **session affinity** and least-in-flight balancing across replicas; a **fallback** (another alias or an
  external endpoint) or a **busy reply** (an error for agents, a readable sentence for people) while the model is not
  loaded. It runs as **its own service**, so a controller restart
  or update keeps running streams. [docs/gateway.md](docs/gateway.md)
- **Measured, not guessed:** a **benchmark runner** (peak throughput and its knee, the most requests that
  meet a latency target, context ladder with retrieval, tool calls) stored per revision and compared; a
  **Prometheus export** with a Grafana dashboard and 24 h of history; **validation records** that say what
  exactly ran. [docs/benchmarks.md](docs/benchmarks.md) · [docs/metrics.md](docs/metrics.md)
- **Cookbook that keeps up:** recipes with **modes** (latency / throughput), a **catalog** in this repo that
  brings new and corrected recipes without an update (hash-checked, never changes your profiles), opt-in
  **community results** (success rate, median tok/s, the settings people changed), and a **playground** with
  time to first token and tok/s. [docs/cookbook.md](docs/cookbook.md) · [performance lab](docs/perf-lab.md)
- **Pictures, video and speech (experimental):** recipes for Z-Image Turbo, FLUX.2 klein, LTX-2.5, Wan 2.2 and
  Qwen3-TTS on one Spark, a small studio in the playground, and OpenAI-style endpoints under the same keys.
  [docs/diffusion.md](docs/diffusion.md)
- **Engines:** vLLM and **SGLang**, with an image check before a switch that refuses an image that cannot
  serve the profile. [docs/engines.md](docs/engines.md)
- **Kits:** set-ups that run with their author's own scripts, such as Mia's AI Lab's TensorFold kits for DeepSeek
  V4.1 Flash, Qwen3.8 Flash Next, GLM 5.3 Flash and Inkling 2 Small. `sudo tsm kit start <kit>` hands the Sparks
  over, and your apps keep TwinSpark's endpoint and keys. [docs/kits.md](docs/kits.md)
- **Your apps:** short guides for [Open WebUI, n8n, LiteLLM, Continue, Cherry Studio, Aider and
  OpenCode](docs/integrations/README.md).
- **Memory aware:** `gpu_memory_utilization` is derived from the unified-memory reserve; page cache is
  dropped before launch (via the root helper); headless modes free the desktop's memory.
- **Operations:** system status (CPU / GPU / shm / network per node), opt-in coordinated OS/driver
  updates (B before A) with checkpoints, watchdog with auto-recovery, audit log.
- **Hands-off boot:** the controller adopts running containers after a restart and resumes the last
  healthy model after a reboot.
- **Remote management for headless nodes** (opt-in, per node): a recorded browser/CLI terminal, node
  logs and a redacted support bundle, reboot / power-off with typed confirmation, boot-once from
  network or USB, Wake-on-LAN, smart-plug power-cycling and a "why can't I reach it?" triage. See
  [docs/remote-management.md](docs/remote-management.md).

## How it fits together

```
 your computer: tsm client ──SSH, -L 8443 / 8000──┐   clients ──► :8000 (OpenAI API, needs inference key)
   (GUI, recipes, Hermes)                         ▼                 │
   ┌──────────────────── node A ───────────────────────┐   QSFP    ┌──────── node B ────────┐
   │ controller + gateway ─► agent A ─► docker (vLLM)  │◄═════════►│ agent B ─► docker (vLLM)│
   │ web GUI / API (:8443)    │                        │ 200 Gb/s  │   │                     │
   │ SQLite state, vault      └─► tsm-privd (root)     │ NCCL/RoCE │   └─► tsm-privd (root)  │
   └───────────────────────────────────────────────────┘ + rsync   └─────────────────────────┘
```

- The **agent** only ever performs a fixed list of typed actions (start/stop *its own* labelled
  containers, download, verify, sync, telemetry…). There is no generic "run this command" action,
  and a hand-started vLLM is never touched.
- **`tsm-privd`** is a tiny root helper over a Unix socket with an allowlist (drop page cache,
  headless switch, maintenance).
- Secrets live in the vault (encrypted files, mode 0600, owned by the service user); configs contain none.
- The service user is in the `docker` group, which makes it root-equivalent on that machine — keep the
  management key as safe as a root password. See [docs/security.md](docs/security.md).

| Port | Where | Purpose |
|---|---|---|
| 8443 | A, `127.0.0.1` | web GUI + management API (needs the management key) |
| 8000 | A, all interfaces | OpenAI-compatible gateway (needs the inference key) |
| 9443 | A `127.0.0.1`, B QSFP address only | agent (bearer token) |
| 8100 | each node | internal vLLM port (must not collide with a hand-started vLLM) |
| 9444 | same address as the agent | terminal, only when switched on (systemd socket; the process starts on demand) |
| 18765 | your computer, `127.0.0.1` | `tsm client` GUI (per-launch session key) |

| File | Purpose |
|---|---|
| `/etc/twinspark/controller.yaml`, `agent.yaml` | configuration (safe to edit; comments explain) |
| `/etc/twinspark/secrets/` | encrypted vault (keys, tokens) |
| `/var/lib/twinspark/` | state database, mods, sync key |
| `/etc/systemd/system/twinspark-{privd,agent,controller,gateway}.service` | services (the gateway as its own service on new installs; plus `twinspark-terminal.{socket,service}` when the terminal is on) |

## Everyday commands

```bash
tsm status                     # active model, routes, memory, live serving metrics
tsm doctor                     # full health check with a fix for every finding
tsm models ls                  # model files on both nodes;  tsm models rm org/repo
tsm logs                       # container logs of the active deployment on both nodes
tsm job <id>                   # what a job did; a failed start lists the saved logs of every rank
tsm job <id> --log FILE        # print one of those saved startup logs
tsm headless status            # desktop, boot target and how you can reach each node remotely
tsm headless headless-max      # stop the desktop session now, free its memory (asks first; -y skips)
tsm bench run max-throughput   # peak tokens/s and the knee, through the gateway (docs/benchmarks.md)
sudo tsm prometheus key        # read-only scrape key for /metrics (docs/metrics.md)
tsm activate duo --half B      # split profiles: restart only node B's model; A keeps serving
tsm gateway set --fallback default=alias:secondary   # answer from another alias while switching
tsm keys create "OpenClaw" --alias coder   # one key per app (shown once); tsm usage: tokens per key
tsm cookbook refresh           # new and corrected recipes from the catalog (never changes your profiles)
tsm cookbook report glm-batch  # share how a recipe went: shows the exact document first, opt-in
tsm link --mode rdma           # QSFP / NCCL link test (both nodes must be live, not dry-run)
tsm rdma --apply               # write discovered RoCE devices into controller.yaml
tsm qsfp status                # QSFP link on THIS node: both twins, addresses, MTU, RoCE (docs/qsfp-link.md)
tsm stop                       # drain and stop the active model
```

Everything in the GUI is the same API the CLI uses; `tsm --help` lists all commands.

On your own computer:

```bash
tsm client                     # the GUI on 127.0.0.1, connected to node A by address
tsm client add home 192.168.1.20 --user spark && tsm client connect home   # the same in a terminal
eval "$(tsm client env home)" && tsm status   # the tsm CLI through the client's forward
```

### The QSFP link (both interfaces, ~200 Gb/s)

Each QSFP port is fed by two PCIe halves — two interfaces, two RoCE devices — and NCCL only reaches
~200 Gb/s when both have an address, on **separate subnets** (the layout NVIDIA's playbook and
[eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) use). `tsm qsfp` sets that up
without the controller and without risking the management network:

```bash
tsm qsfp plan --node A                    # what would change; writes nothing
sudo tsm qsfp apply --node A --temporary  # try it: addresses only until the next reboot
tsm qsfp verify                           # ping the other Spark through each twin, jumbo frames
sudo tsm qsfp apply --node A              # make it permanent (netplan; `sudo tsm qsfp revert` undoes it)
```

It refuses the interface that carries the default route or your remote session, never edits a netplan
file it did not write, validates with `netplan generate`, and puts the old settings back if the
addresses do not come up. `tsm setup` offers the same step (answer *no* by default; `--configure-qsfp`
does it unattended) and `tsm node doctor` reports the link. Details and the honest status — tested
against a fake machine, not yet on real Sparks — are in [docs/qsfp-link.md](docs/qsfp-link.md).

### When a node misbehaves (headless)

```bash
tsm remote reach B             # agent / SSH / terminal probes → what to do next
tsm remote logs B --source previous-boot     # what happened before the last reboot
tsm remote bundle B            # one redacted tar.gz for a bug report
sudo tsm remote enable terminal      # on a node: switch on a recorded shell (off by default)
tsm remote terminal B          # open it (or use the Remote page)
sudo tsm node doctor           # on a node, with or without the controller
tsm remote tailscale-serve     # on node A: reach the GUI from your tailnet (shows the command; --apply saves it)
```

Power control, Wake-on-LAN, smart plugs and network boot are covered in
[docs/remote-management.md](docs/remote-management.md). Everything that changes a node is off until you
switch it on, on that node.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `cannot reach the controller` | `systemctl status twinspark-controller`; from a laptop use `tsm client`, or the SSH tunnel (`ssh -L 8443:localhost:8443 …`) |
| The client says *Not connected to the Sparks* | its Connection page names the step (host key, SSH login, keys, network); see [docs/client.md](docs/client.md#troubleshooting) |
| GUI says *invalid management key* | `tsm init --show` on node A prints it |
| Node B "unreachable" on Get started | `journalctl -u twinspark-agent` on B. `401` = token mismatch: re-run `sudo tsm join-code` on A and `sudo tsm setup --join …` on B. Otherwise check B's QSFP address (`ip -br addr`) |
| NCCL tops out near 100 Gb/s | only one QSFP interface has an address: `tsm qsfp status`, then `sudo tsm qsfp apply` (see [docs/qsfp-link.md](docs/qsfp-link.md)) |
| `rdma_hcas is empty` / NCCL falls back to TCP | `sudo tsm rdma --apply && sudo systemctl restart twinspark-controller` |
| `tsm-privd … is only open to the 'twinspark' group` | setup added you to the group; log out and back in (or `newgrp twinspark`) |
| `permission denied … docker.sock` | the service user needs the docker group: `sudo usermod -aG docker <user>` and restart the agent |
| `port 8000 / 8100 already in use` | a hand-started vLLM is running: `tsm foreign ls` / `tsm foreign stop`, or let setup pick other ports |
| Weight sync fails | `tsm doctor` shows the SSH check; node B must accept node A's sync key (setup installs it from the join code) |
| `sudo: a terminal is required` over Tailscale SSH | start the session with `ssh -t`, or use `tmux`; setup itself only needs one `sudo` |
| Activation fails and the old model comes back | by design — `tsm job <id>` shows the first error from each rank and the saved logs (`tsm job <id> --log FILE`); the containers themselves are gone |
| A node stopped answering | `tsm remote reach B` says which case it is; the checklist is in [docs/remote-management.md](docs/remote-management.md) |

## Updating and removing

```bash
tsm update                               # what runs where, and the newest release on GitHub
tsm update sparks                        # both Sparks: node B, then node A — the model keeps serving
tsm update here                          # this computer (the workstation client)
sudo ./install.sh --uninstall            # stop services, remove the program; config, models and state stay
sudo ./install.sh --uninstall --purge    # …and delete /etc/twinspark and /var/lib/twinspark
```

`tsm update` (and **Updates → TwinSpark** in the GUI) installs a release on each node next to a backup, and
goes back to the previous version on its own if the new one does not start. It is described in
[docs/updating.md](docs/updating.md). Coming from 0.7 or older, update once by hand on each node:
`git pull && sudo ./install.sh --no-setup`, then restart the services
(`sudo systemctl restart twinspark-privd twinspark-agent twinspark-controller`, and `twinspark-gateway` on
node A in standalone mode). Coming from 0.5 with the terminal switched on, also run
`sudo tsm remote enable terminal` once on each node.

## TwinSpark vs. general cluster managers

General LLM cluster managers — [GPUStack](https://github.com/gpustack/gpustack) is a good one — run models on
many nodes from many vendors for many users. TwinSpark does one thing: **two DGX Sparks**, as well as it can.
If you have a rack of mixed GPUs, several teams and need quotas, use a general manager. If you have two
Sparks on a QSFP cable, the narrow focus buys you:

| | A general cluster manager (GPUStack, reviewed at `bac363f`) | TwinSpark |
|---|---|---|
| Memory planning | weights × a factor plus a constant, against the VRAM limit | per node, bucket by bucket for unified memory (OS, Docker, weights, drafter, first-prefill peak, CUDA graphs, NCCL, KV), each labelled measured / calibrated / estimated / unknown, and a verdict that names its numbers |
| On the nodes | a server with PostgreSQL, a gateway, Prometheus and Grafana; Docker | about 100 MiB on node A and 50 MiB on node B; the heavy work (GUI, recipe research, benchmarks) runs on your computer |
| Switching models | rollout and health recovery | drain → stop → reclaim memory → start → test → route, back to the known-good deployment on failure, a restart journal, start-up evidence and failure classes |
| Two Sparks | a generic scheduler | GB10, QSFP twins and RoCE, unified memory, headless operation, both PCIe halves for NCCL |
| Agent apps | integration guides | the same guides, and Hermes managed end to end (detect, preview, apply with a backup, validate, restore) |
| Connecting | a server URL and a worker token | the workstation client: host-key confirmation, one-time key install, supervised SSH forwards |

What TwinSpark took from GPUStack's ideas (not its code): the benchmark presets, per-key usage, session
affinity and fallbacks, engines next to image families, recipe modes and a catalog, and leaving virtual
interfaces out of the network discovery. What it deliberately leaves out: Kubernetes, multi-cloud, an
embedded PostgreSQL, Prometheus or Grafana on the nodes, prefill/decode disaggregation, Ray by default.

## More documentation

All of it as a site: **[chopcookies.github.io/Twinspark-Manager](https://chopcookies.github.io/Twinspark-Manager/)**.

- [The workstation client: connect by address, local GUI, Hermes on your computer](docs/client.md)
- [Recipe and split-model workflow](docs/recipe-workflow.md)
- [The Cookbook: recipe modes, the recipe catalog, community results, the playground](docs/cookbook.md)
- [Performance lab: what runs on two Sparks, and how fast](docs/perf-lab.md)
- [Kits: other people's set-ups run by their own scripts (Mia's AI Lab)](docs/kits.md)
- [Using the Sparks from your apps: Open WebUI, n8n, LiteLLM, Continue, Cherry Studio, Aider, OpenCode](docs/integrations/README.md)
- [Automatic recipe imports and source updates](docs/recipe-automation.md)
- [Agent clients and evaluation harnesses](docs/agent-integrations.md)
- [Monitoring and coordinated maintenance](docs/maintenance.md)
- [Remote management: terminal, logs, power, Wake-on-LAN, network boot](docs/remote-management.md)
- [The QSFP link: both interfaces, addresses, MTU, verification](docs/qsfp-link.md)
- [Validation records and the hardware matrix](docs/validation.md)
- [Benchmarks: throughput, latency targets, context and quality, compared per revision](docs/benchmarks.md)
- [Metrics: Prometheus export, Grafana dashboard, 24-hour history](docs/metrics.md)
- [The gateway: one key per app and usage, routing, fallbacks and busy replies, its own process](docs/gateway.md)
- [Engines (vLLM, SGLang) and the image check before a switch](docs/engines.md)
- [Development, testing and the demo harness](docs/development.md)
- [Security model and known limits](docs/security.md) · [Reporting a vulnerability](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Field notes and research](docs/notes/): the first hardware validation, a DeepSeek launch with eugr's
  launcher, the research behind the built-in profiles

**Not in this alpha:** mTLS between nodes (bearer token over the direct QSFP link for now),
web OAuth / multi-user (single management key).

## Licence and credits

MIT — see [LICENSE](LICENSE). The bundled DeepSeek recipe is eugr's (MIT) and the GUI ships xterm.js
(MIT); notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The recipe format, the
two-subnet QSFP layout and much of what TwinSpark knows about running vLLM on two Sparks come from
[eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker), NVIDIA's DGX Spark playbooks and
the community recipe authors credited in each built-in recipe.
