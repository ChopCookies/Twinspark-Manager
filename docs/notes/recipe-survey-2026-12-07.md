# Recipe additions, December 7, 2026

This follows the [November 23 survey](nvidia-recipes.md). These additions are based on upstream recipes
and reports, not a TwinSpark hardware run. All three native recipes are experimental; both new kits say
so in their titles and requirements. Imported profiles still require Pin, preparation and an activation
smoke test on the pair.

## Native recipes

| Recipe | Topology | Runtime | Evidence and limits |
|---|---|---|---|
| `nemotron-3.5-super-vl-nvfp4-tp2` | TP2 | eugr local `vllm-node` | Dual-Spark support added November 24; LiLiCorr/DFlash7, FP8 KV, image/video settings. No TP2 speed is claimed. |
| `qwen4-35b-a3b-fp8-single` | Single A | `vllm/vllm-openai:qwen4` | NVIDIA's December 4 experimental recipe, official FP8 checkpoint, MTP3 and FP8 KV. Published 43.08 tok/s on one Spark. |
| `inkling-2-mini-single` | Single A | `vllm/vllm-openai:inkling-2-mini` | NVIDIA's dedicated tested image, 262K context and bundled DSpark draft head. Published 56.61 tok/s on one Spark. |

The recipes cite immutable upstream commits and keep source measurements separate from local validation.
The public image tags are mutable: Pin records their digests and can report a difference from the source
measurement. The dedicated Inkling image is used instead of assuming a released general image supports
the architecture; stock vLLM 0.34.0 does not.

For Nemotron, use the matching eugr build on both nodes and pin its local image ID. NVIDIA also publishes
a one-Spark lane on vLLM 0.34.0, but its 51.03 tok/s result does not establish TP2 performance or stock-image
TP2 compatibility. The separate LiLiCorr checkpoint must be staged alongside the target model.

Qwen4's number is for coding prompts, concurrency one and 8,192 output tokens. Inputs were 49–2,596
tokens: a 1M context configuration is not a measured 1M-token prompt. GB10 uses FP8 KV; the model's native
NVFP4 KV format is not supported on SM121. The new single-Spark recipes can be combined with another
single-Spark recipe in a split profile; importing one does not create two concurrent deployments.

Sources:

- [eugr's November 24 TP2 change](https://github.com/eugr/spark-vllm-docker/commit/caec66cc4753b6fcdffdc6565c9f9dac8149b673)
  and [Nemotron recipe](https://github.com/eugr/spark-vllm-docker/blob/caec66cc4753b6fcdffdc6565c9f9dac8149b673/recipes/nemotron-3.5-super-vl-nvfp4.yaml).
- [NVIDIA Qwen4 recipe](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/qwen/qwen4-35b-a3b/dgx-spark/linux/vllm/fp8/recipe.yaml)
  and [measurement](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/qwen/qwen4-35b-a3b/dgx-spark/linux/vllm/fp8/performance.yaml).
- [NVIDIA Inkling 2 Mini recipe](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/thinkingmachines/inkling-2-mini/dgx-spark/linux/vllm/128gb/fp4-fp8-mixed/recipe.yaml)
  and [measurement](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/thinkingmachines/inkling-2-mini/dgx-spark/linux/vllm/128gb/fp4-fp8-mixed/performance.yaml).
- [Current vLLM Inkling recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/thinkingmachines/Inkling-2-Mini.yaml)
  and [Qwen4 serving notes](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B).

## TensorFold kits

`mia-inkling-2-small-tensorfold` uses the author's December 3 v1.2 EXL3 2.55 bpw checkpoint, about 188 GiB.
This quant fits TP2; the earlier NVFP4/MXFP8 checkpoint did not fit the pair. The source reports 40.7 tok/s
single-stream, 83.4 aggregate at four streams, and 2,471.9 tok/s prefill at 32K. Its default 512K per-stream
limit shares a 1M-token int4 KV pool across conversations. It needs the author's custom engine build,
NFS or identical local weights, SSH and the ConnectX-7 link.

The kit fixes `TP=2`, `DERISKED=0` and `STOP_WORKERS=active`. The upstream stop script otherwise attempts
workers beyond the pair. Main was still v1.2 when researched, with reports of
[repeated tool-call IDs](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/issues/13),
[cross-conversation prompt-cache invalidation](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/issues/24)
and [KV-pool exhaustion](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/8).
The [v1.3 fixes](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/25) were not merged.
Use the [stock kit's instructions](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks); its separately
gated Cyber checkpoint is not selected.

`mia-glm-5.3-flash-tensorfold-1104` fills an older omission. It uses the stock EXL3 4 bpw checkpoint
(about 164 GiB), TP2 and the target's MTP head. `DRAFTER=mtp` applies during preparation too, so it avoids
downloading the default DFlash2 weights, which carry CC BY-NC-ND 4.0 terms. The source's headline
47.8 tok/s is DFlash2; this kit records the earlier November 3 MTP probe (37.47 tok/s single-stream,
57.60 aggregate at four), explicitly dated rather than presented as a current TwinSpark result.
See the [1104 kit](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104) and its
[MTP results](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/main/docs/speed/RESULTS.md).

Kit repositories continue to update through `tsm kit update`; their exact current scripts remain the
author's. Fixed lane settings are visible in their catalog JSON and passed to prepare, start and stop.

## Discovery

NVIDIA's single-Spark vLLM recipes now appear alongside its two-Spark recipes by default. Separate exact
hardware paths keep four- and eight-Spark recipes out. Existing custom `recipe_sources` lists are not
rewritten; add the single-Spark source shown in [the Cookbook guide](../cookbook.md#nvidias-recipes) to
include these entries. The recipe catalog distributes the three native additions; the new kits and fixed
script-setting support require an updated TwinSpark installation.
