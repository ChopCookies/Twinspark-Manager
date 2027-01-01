# Kits: other people's set-ups, run by their own scripts

Some two-Spark set-ups are faster than anything a recipe can describe. They come with their own engine and
launcher, and their authors update them almost every day. [Mia's AI Lab](https://mia-ai.net/models?for=spark%3A2)
runs DeepSeek V4.1 Flash, Qwen3.8 Flash Next, GLM 5.3 Flash and Inkling 2 Small on TensorFold, a separate
engine written in Zig.

A **kit** uses the author's engine and launch scripts. TwinSpark keeps your existing endpoint.

1. `sudo tsm kit start <kit>` stops TwinSpark's model on both Sparks and waits until their memory is free.
2. It runs the kit's own `start.sh` on node A, as you.
3. TwinSpark's gateway forwards your requests to the kit's server.

Your apps keep TwinSpark's address, keys and model names. A switch to a TwinSpark profile stops the kit first.

## The kits

| Kit | Model and engine | One request (source) | Free memory at start | Disk |
|---|---|---|---|---|
| `mia-deepseek-v4.1-flash-1214` | DeepSeek V4.1 Flash 1214, EXL3 mul1, TP2 | 65.7 tok/s (prose, DERISKED v1.7.0) | 110 GiB per Spark | ~600 GiB on A, ~300 GiB on B plus images |
| `mia-deepseek-v4.1-flash-1017` | DeepSeek V4.1 Flash 1017, EXL3 2.9 bpw on TensorFold | 80.7 tok/s (code 118) | 112 GiB per Spark | ~530 GB on A, ~310 GB on B |
| `mia-qwen3.8-flash-next-tensorfold` | Qwen3.8 Flash Next NVFP4 on TensorFold, MTP drafts | 67.4 tok/s (390 at 16 requests) | ~102 GiB per Spark (1M window) | ~150 GB each |
| `mia-glm-5.3-flash-tensorfold-1104` (experimental) | GLM 5.3 Flash EXL3 4 bpw, TP2 + MTP | 37.47 tok/s (Nov 3 MTP probe) | 100 GiB per Spark, including parked pages | ~220 GiB each |
| `mia-inkling-2-small-tensorfold` (experimental) | Inkling 2 Small EXL3 2.55 bpw, TP2 + DSpark | 40.7 tok/s (83.4 at four requests) | ~111 GiB per Spark | ~228 GiB on A; image on B with NFS |

`tsm kit` lists them. The numbers are the authors' own measurements. TwinSpark has not measured them.

The new kits use their stock checkpoints on two Sparks. GLM selects the checkpoint's MTP head during
preparation and serving; the author's headline 47.8 tok/s result uses a separate noncommercial DFlash2
drafter. Inkling 2 Small uses the EXL3 quant that fits the pair. Upstream v1.2 has reports of repeated
tool-call IDs, prompt-cache invalidation and KV-pool exhaustion; see the
[December research note](notes/recipe-survey-2026-12-07.md) before using it for agent loops.

## Using one

### Workstation: prepare and switch without a shell

Use the updated client and controller. **Cookbook → TensorFold kits** lists node A's catalog. The
managed controls require matching client and node recipe pins and SSH (LAN or Tailscale). A direct
HTTPS connection or the node-only GUI can monitor and stop kits, not start third-party code. The
controller and agents never run the scripts. This is experimental; validate it on your hardware.

1. Use a non-root SSH account with Docker access. A must already trust B's SSH host key and be able
   to connect to B without a password. Both agents must be in Docker mode. Check each card's storage
   and networking requirements. Docker access is powerful: review the linked source before running it.
2. Stop the active model. Choose **Prepare**, check B's username and address, and choose context,
   concurrency, thinking, speculation and the loopback port. 1214 also has a shared KV pool and
   optional vision. Confirm the download. Settings are remembered in this browser by connection and kit.
3. Keep the workstation client connected until the operation finishes. Preparation reserves the idle
   pair. **Start** checks the same settings, checkout, Docker, worker and port before handing over.
   Changes to preparation settings require another **Prepare**. You can change 1214 session caching
   at each start. The upstream tools reuse cached files. For later switches from a
   regular profile, Start stops that profile after the checks. Stop any other kit first.
4. The dashboard shows the kit. Use the usual **OpenAI** gateway and keys, including in Playground.
   Managed launches verify the model ID before serving and advertise the configured context.
   Integrations can export app settings and check protocol support per launch. Evaluation imports
   still require an immutable profile revision.
   The upstream Anthropic endpoint is not exposed by this integration. Stop or switch to a profile
   to release both ranks and the 1214 vision container. A failed launch does not restore a prior profile.

Managed files are separate from manual installs: `~/twinspark-kits/managed/<kit>/` on A contains the
checkout, settings marker and private `run.log`. No local shell overrides are accepted there.

If the workstation disconnects after **Start**, the engine may finish loading without the client
connecting it to the gateway. After the pinned launch script succeeds, the launcher records the
handover, revision and Docker IDs in `launched.json` beside `run.log`. With the watchdog enabled,
node A can then finish connecting the original aliases without a reload. It checks the receipt against
both running ranks, any launched sidecar, the kit revision, server health and model ID. This requires
updated workstation and node software and a controller that shares the SSH user's home directory.
Without a matching receipt, the usual workstation attach is still required. Check `tsm kit status`
and `tsm status`. In Hermes, open `/model` and select the gateway alias (for example `deepseek`), not
the engine's full model ID. If the picker uses a saved catalog, add the alias to the existing TwinSpark
provider alongside its other models. The alias is usable only while its kit is serving.

This recovery does not apply to **Prepare** or manual launches. Check `run.log` and the containers
**before** releasing any stale reservation with Dashboard → Stop. Stop cannot cancel an in-progress
SSH script. Never start another model while one is still launching. Failed container stops stay
tracked; fix connectivity and retry Stop.

### What changed for 1214

The [Mia v1.7.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/308cad0fea33d3fddb29c8f4a483b84fa8ae1882)
builds patched TensorFold. Its defaults are 1,048,576 tokens per stream, four streams
and 1,572,864 tokens **shared**. It needs dual-rail ConnectX-7 RoCEv2, matched GPU clocks, local NVMe,
NVIDIA Docker and rsync on both nodes, and Git and `hf` on A (the client checks TwinSpark's virtualenv
for `hf`). The managed first download checks for 600 GiB free on A and 300 GiB on B; also check
Docker image and HF cache space if they use separate disks. No NFS is required. The source pin
is a Git commit, not a guarantee of immutable weights or base images.

**Coming from an earlier pin?** Update the workstation client and both nodes together. Run
**Prepare** once for v1.7.2. Check the stream count and shared pool before submitting. If you used
two streams with a 1,048,576-token shared pool, reselect those values. Matching stock weights and
packed Engram tables can be reused. The image and generated assets may change.

TwinSpark enables [Mia's faster prefill](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/v1.7.2/CHANGELOG.md)
with `PREFILL_FAST=1` and `PREFILL_PIECES=1`. This keeps the bit-exact path and allows active
streams to keep generating while a long prompt is processed. The table quotes Mia's separate
DERISKED benchmark. TwinSpark continues to use the stock checkpoint.

Prepare first fetches the [stock EXL3 weights](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
(~198 GiB) with `hf download`; upstream preparation only **syncs** them. It also downloads ~189 GiB of
Engram shards, packs them and builds GPU assets. On B, both `weights/` and `assets/` under
`~/twinspark-kits/managed/mia-deepseek-v4.1-flash-1214/` are synchronized with deletion:
do not store other files there. In contrast, [1017](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/c7f2b85100f0a7b099c92a4e21825e30d93c9c51)
uses mcg weights and NFS. Both versions now live in the same repository; never pull main for 1017.

### TensorFold storage

Open **Model files → Mia’s AI Lab** or run `tsm models ls`. Expand each Spark to inspect
the folders and allocated file sizes. The total includes **both** copies. A managed DeepSeek 1214
installation stores the checkpoint in `~/twinspark-kits/managed/mia-deepseek-v4.1-flash-1214/weights`
on each Spark. Its prepared weights, packed Engram tables, assets and SSD sessions can take as much
space again. A uses the kit's `cache/`. B keeps its assets beside the weights and its other data
in `~/.cache/dsv41-tensorfold/`. Ordinary Hub downloads still appear under **Hugging Face snapshots**.

1. Stop DeepSeek and wait for any preparation or launch to finish.
2. Select **Clear SSD sessions** to keep the preparation or **Remove model** to remove the managed
   checkpoint, prepared weights, tables, assets, runtime cache and sessions on both Sparks.
3. Check both estimates. Full removal requires typing `DELETE`. The two machines are checked again
   before deletion. If a node fails during removal, check the per-node result and refresh before retrying.
   The checkout, state directory, logs, images and Hub cache stay in place. Run **Prepare** before the
   next start after a full removal.

Update the client and both nodes, including the privileged helpers. Each agent looks only in its
service user's home. Removal requires the standard systemd installation, a managed checkout on A
and a marked worker mirror for B's data. A temporary service clears only the selected kit folders,
including files generated by root inside Docker. Linked files, mounted subfolders and folders in use
by a container block removal. Keep personal files out of the kit's model data folders.

Known default folders for DeepSeek 1017, Qwen3.8, GLM 5.3 and Inkling appear read-only when found.
Custom paths and other users' homes are outside the scan. Manual setups may share the same default
TensorFold cache as B. Check the displayed paths before removing a managed kit.

**After reboot**, try **Start** first. When node A's controller shares the SSH user's home, the
client fills in the settings from the matching preparation record. A different stream count or KV
pool can trigger a request to prepare again even with all weights present. During preparation,
`run.log` in the managed kit folder on A distinguishes file checks, transfers and GPU asset generation.

### DeepSeek 1214 session caching

Open **Cookbook → TensorFold kits → DeepSeek V4.1 Flash 1214 → Start** in the SSH-connected
workstation client. **SSD session caching on both Sparks** starts unchecked. The browser remembers
your choice for that connection and kit. To change it while serving, stop the kit and start it again.
Existing preparations work with either choice. The active kit card shows the selected mode.

- **RAM only** keeps prompt reuse enabled for live sessions. After eviction or restart, the engine
  may have to process a long prompt again. The launcher omits the disk session variables and
  `/sessions` mounts for both ranks.
- **RAM and SSD** uses the upstream session store. Allow about 64 GiB per Spark per configuration.
  Separate configurations can retain separate files. The budget limits retained data, and repeated
  writes can exceed it. Turning the option off leaves existing snapshots on disk.

This setting only controls TensorFold session snapshots. Model weights, prepared caches and Hermes
history are independent. Update the workstation client and node A together. TwinSpark checks the
pinned launch script before switching. Managed starts pass Mia's native `SESSION_DISK=0` for RAM
only or `SESSION_DISK=1` for RAM and SSD. The TwinSpark CLI also supplies `SESSION_DISK=0` for
1214. Running Mia's script directly uses its own defaults, which enable SSD sessions.

### CLI: manual checkout on A

On node A, as your own user:

```bash
tsm kit get mia-qwen3.8-flash-next-tensorfold        # clones the author's repository to ~/twinspark-kits/<kit>
cd ~/twinspark-kits/mia-qwen3.8-flash-next-tensorfold
cp scripts/local.sh.example scripts/local.sh         # set WORKER=<you>@<node B's address>
tsm kit prepare mia-qwen3.8-flash-next-tensorfold    # once: image and checkpoint; TwinSpark's model keeps serving
sudo tsm kit start mia-qwen3.8-flash-next-tensorfold
```

`tsm kit get` lists what the kit needs. The common items are:

- key-based ssh from node A to node B;
- your user in the `docker` group on both;
- free disk;
- for DeepSeek **1017 only**, an NFS export of node A's Hugging Face cache to node B. The steps are in the kit's
  `docs/requirements.md`.

Inkling uses `.env` with `WORKER1`, `MASTER_ADDR` and `MODEL_DIR`, plus a read-only NFS export of the
checkpoint directory to node B (or an identical local copy). GLM 1104 uses `scripts/local.sh` with
`WORKER`. Follow each kit's printed requirements; the Qwen example above does not configure the other kits.

Apps then use the kit through TwinSpark's endpoint. The model name is `default`, or `qwen` / `deepseek`;
`--alias` chooses others. The dashboard shows the kit and its state.

```bash
tsm kit status                                       # which kit serves, on which aliases
tsm kit update mia-qwen3.8-flash-next-tensorfold     # select the catalog's pinned revision
sudo tsm kit stop mia-qwen3.8-flash-next-tensorfold  # the kit's stop.sh; nothing serves afterwards
tsm activate <profile>                               # back to a TwinSpark model (stops a running kit first)
```

**Stop** in the GUI, `tsm stop` and a switch to a profile all stop the kit's containers on both Sparks.
One kit serves at a time: stop a kit before you start it again or start another.

For manual 1214 installs, set `WORKER` and `FABRIC_PEER` in `scripts/local.sh` and run
`hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`
before preparing. Use dedicated empty `WORKER_MODEL_DIR` and `WORKER_ASSETS_DIR` directories on B.
The CLI trusts your own local scripts.
Review local changes before updating an old checkout. An explicit `--dir` on prepare/start selects your
own trusted checkout without checking the pin; the GUI never uses that override.

## What TwinSpark does, and what it does not

- **The kit's scripts run as you, never as root.** With `sudo tsm kit start`, they run as the user who ran
  `sudo`, in that user's login shell: your `PATH` (with `~/.local/bin`, where `pip install --user` puts the
  `hf` command), your ssh key files and your Docker. A key that only an ssh agent holds needs
  `sudo --preserve-env=SSH_AUTH_SOCK tsm kit start …`. The checkout must be yours and not writable by every
  user.
- **The controller never runs a kit's code.** It stops TwinSpark's own containers, routes, watches the kit's
  `/health`, and stops the kit's containers by name.
- **The kit's server listens on `127.0.0.1` only.** `tsm kit start` and `stop` set three variables for the
  kit's scripts: `HOST=127.0.0.1`, `PORT`, and `CONTAINER_NAME`. They win over the kit's own
  `scripts/local.sh`, so the containers always carry the name TwinSpark stops. Your apps reach the kit only
  through the gateway, with TwinSpark's keys. The gateway never sends TwinSpark's backend key to it.
- **The selected lane is consistent across preparation, start and stop.** A kit may declare fixed
  `script_settings`, passed as literal environment values. The GLM kit fixes TP2, MTP and the stock EXL3
  checkpoint. Inkling fixes TP2, the stock checkpoint and `STOP_WORKERS=active`, so its stop script targets
  the active pair. These values take precedence over the caller's environment and the upstream launcher's
  local settings. Inspect them with `tsm kit get` or the kit JSON before preparing it.
- **Nothing of TwinSpark's stays loaded.** The hand-over stops every TwinSpark container on both Sparks, also
  one that a failed switch left behind, and refuses while a Spark cannot be reached. On GB10, two engines in
  one Spark's memory freeze the machine.
- **Memory.** After the hand-over, `tsm kit start` prints what each Spark has available and warns when it is
  less than the kit asks for with its default settings. The kit's own check decides: the 1017 kit refuses
  to start below 112 GiB available on either Spark. If the kit does not start, or starts but cannot be
  served, `tsm kit start` runs the kit's `stop.sh` and releases the Sparks.
- **Stopping is checked.** After the kit's `stop.sh`, TwinSpark asks both Sparks itself and stops a container
  that still runs. A stop script that could not reach node B can end with success all the same. If a
  container cannot be stopped, the kit stays listed as `stop-failed`: fix the node and stop again.
- **The watchdog only reports.** While the kit does not answer, its aliases answer 503 and the dashboard says
  why. TwinSpark does not restart it: `sudo tsm kit stop <kit>` and start it again, or switch to a profile.
- **What you see.** While a kit serves, TwinSpark's own serving metrics stay empty. `tsm status` and the
  dashboard name the kit, and doctor lists its container instead of warning about a foreign engine. The
  kit's logs are the container's: `docker logs -f <container>` on each Spark (`tsm kit` names the container).
- **Model files.** Kits can use both the SSH user's Hugging Face cache and separate
  [TensorFold storage](#tensorfold-storage). Separate copies of a checkpoint take space on each disk.
- **The first start is long.** The image, the checkpoint (and for DeepSeek, ~200 GB of tables and the weight
  files) come first. `tsm kit prepare` does that beforehand. DeepSeek 1017's
  preparation writes two ~106 GB files and competes for memory with a large loaded model, so stop the model
  for that part.

## Adding a kit

A kit is one JSON file in `twinspark/cookbook/kits/`. It names:

- the GitHub repository;
- the container name, the same on both Sparks;
- the port;
- the aliases;
- the scripts, relative to the checkout;
- `script_env`, if its scripts read the address, the port and the container name from other variables than
  `HOST`, `PORT` and `CONTAINER_NAME`;
- `script_settings`, optional fixed string environment values used by prepare, start, failed-start cleanup
  and stop. They cannot replace host, port or container bindings;
- what it needs and what its author measured.

Scripts outside the checkout, other hosts than GitHub and container names Docker would not accept are refused
when the catalog loads.
