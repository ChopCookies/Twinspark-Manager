# Performance lab: models on one or two DGX Sparks

What runs on a pair of NVIDIA DGX Sparks (GB10, 2 × 128 GB unified memory, 200 Gb/s QSFP between them), and how
fast. The Nodes column distinguishes single-node recipes from models spread over both Sparks.
Every row is a Cookbook recipe: import it, pin it, switch to it, and measure it yourself with the same
settings.

**Read the numbers with their source.** *Measured by* is who measured: the recipe's author, with their own
launcher, unless the row says otherwise. *Status* is the recipe's verification: `verified` (ran on the
maintainers' two Sparks — the recipe's notes say how), `community` (a published, measured dual-Spark
recipe), `experimental` (derived or not yet tested). None of these numbers was measured by `tsm bench` yet:
that is what the validation runs of 0.7 add, row by row. Your numbers depend on the image, the model revision and the prompt — compare like with
like with [`tsm bench`](benchmarks.md).

## Results

<!-- results:start (scripts/build_perf_lab.py) -->
| Recipe | Name | Mode | Nodes | Status | Measured | Measured by |
|---|---|---|---|---|---|---|
| DeepSeek V4 Flash 0731 — B12X + DSpark (eugr recipe) | `deepseek-v4-flash-0731-b12x` | — | tp2 | verified | context: max-model-len auto → 1,048,576 tokens on two DGX Sparks<br>speculation: DSpark, 5 tokens, probabilistic drafting<br>gpu-memory-utilization: 0.85 (the recipe now uses 0.8, as upstream does since 2026-10-26) | [eugr/spark-vllm-docker (MIT licence) — snapshot of 2026-09-28, run by the TwinSpark maintainers](https://github.com/eugr/spark-vllm-docker/blob/main/recipes/deepseek-v4-flash-0731.yaml) |
| FLUX.2 [klein] 4B — pictures and edits | `flux2-klein-4b` | One Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/black-forest-labs/FLUX.2-klein.md) |
| FLUX.2 [klein] 4B — pictures and edits | `flux2-klein-4b` | A copy on each Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/black-forest-labs/FLUX.2-klein.md) |
| GLM-5.3-Flash NVFP4 (RedHatAI) — TP2 + DFlash2 k=7 | `glm-5.3-flash-nvfp4-dflash2-tp2` | Latency — DFlash2 k=7 | tp2 | experimental | one request, tok/s: 46.9<br>6 at once, tok/s total: 56.2<br>structured output, tok/s: 54-61 (temp 0)<br>KV cache: 581,040 tokens at 262K<br>start-up: ~15 min | [seanlinmt / tonyd2wild (recipe + image), incoai (drafter)](https://github.com/seanlinmt/GLM-5.3-Flash-NVFP4-DFlash2-2x-DGX-Spark) |
| GLM-5.3-Flash NVFP4 (RedHatAI) — TP2 + DFlash2 k=7 | `glm-5.3-flash-nvfp4-dflash2-tp2` | Throughput — no drafter, 8 sequences | tp2 | experimental | not measured yet | [seanlinmt / tonyd2wild (recipe + image), incoai (drafter)](https://github.com/seanlinmt/GLM-5.3-Flash-NVFP4-DFlash2-2x-DGX-Spark) |
| GLM-5.3-Flash NVFP4 (RedHatAI) — TP2 + MTP3 | `glm-5.3-flash-nvfp4-tp2` | Latency — MTP k=3 | tp2 | community | one request, tok/s: 26.5<br>4 at once, tok/s total: 57.7<br>8 at once, tok/s total: 76.2<br>KV cache: 7.48 GiB ≈ 1.15M tokens at 262K<br>start-up: ~13-15 min (checkpoint load dominates) | [himorishige (settings), tonyd2wild (image), RedHatAI (checkpoint)](https://github.com/himorishige/glm53-flash-2x-dgx-spark-recipe) |
| GLM-5.3-Flash NVFP4 (RedHatAI) — TP2 + MTP3 | `glm-5.3-flash-nvfp4-tp2` | Throughput — no speculation, 8 sequences | tp2 | community | not measured yet | [himorishige (settings), tonyd2wild (image), RedHatAI (checkpoint)](https://github.com/himorishige/glm53-flash-2x-dgx-spark-recipe) |
| Inkling 2 Mini — NVIDIA single-Spark DSpark recipe | `inkling-2-mini-single` | — | single-a | experimental | one request, tok/s: 56.61<br>note: NVIDIA, 2026-11-24: one 128 GB DGX Spark, SPEED-Bench coding, concurrency 1, 8,192 output tokens; mean across two fresh server starts (56.48 and 56.75 tok/s), using the dedicated inkling-2-mini image at the cited digest. Not measured with TwinSpark. | [NVIDIA local-ai-inference-recipes (recipe and measurement)](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/thinkingmachines/inkling-2-mini/dgx-spark/linux/vllm/128gb/fp4-fp8-mixed/recipe.yaml) |
| LTX-2.5 distilled — video with sound | `ltx-2.5-distilled` | One Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/LTX/LTX-2.5.md) |
| LTX-2.5 distilled — video with sound | `ltx-2.5-distilled` | A copy on each Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/LTX/LTX-2.5.md) |
| MiMo-V2.6-Flash-RL — TP2, 300K, fp8 KV | `mimo-v2.6-flash-tp2` | — | tp2 | experimental | one request, tok/s: 53.3<br>6 at once, tok/s total: 155.8<br>time to first token, s: 0.37<br>KV cache: 1.87M tokens (12.6 GiB, fp8, 300K)<br>note: numbers include the bundled DFlash drafter (k=7); without it expect roughly half on code | [tonyd2wild (recipe + image), Plaaasma / MiaAI-Lab (alternatives)](https://github.com/tonyd2wild/MiMo-V2.6-Flash-2x-DGX-Spark) |
| Nemotron 3.5 Super VL NVFP4 — eugr TP2 + LiLiCorr | `nemotron-3.5-super-vl-nvfp4-tp2` | Text, images and video — eugr TP2 | tp2 | experimental | not measured yet | [eugr/spark-vllm-docker (dual-Spark recipe), NVIDIA (checkpoint and drafter)](https://github.com/eugr/spark-vllm-docker/blob/caec66cc4753b6fcdffdc6565c9f9dac8149b673/recipes/nemotron-3.5-super-vl-nvfp4.yaml) |
| Nemotron 3.5 Super VL NVFP4 — eugr TP2 + LiLiCorr | `nemotron-3.5-super-vl-nvfp4-tp2` | Text only | tp2 | experimental | not measured yet | [eugr/spark-vllm-docker (dual-Spark recipe), NVIDIA (checkpoint and drafter)](https://github.com/eugr/spark-vllm-docker/blob/caec66cc4753b6fcdffdc6565c9f9dac8149b673/recipes/nemotron-3.5-super-vl-nvfp4.yaml) |
| Qwen3-TTS 1.7B — speech from text | `qwen3-tts-1.7b` | One Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Qwen/Qwen3-TTS.md) |
| Qwen3-TTS 1.7B — speech from text | `qwen3-tts-1.7b` | Compiled graphs | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Qwen/Qwen3-TTS.md) |
| Qwen3-TTS 1.7B — speech from text | `qwen3-tts-1.7b` | A copy on each Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Qwen/Qwen3-TTS.md) |
| Qwen3.8-27B NVFP4 — TP2 + DFlash2 on stock vLLM 0.31 (NVIDIA) | `qwen3.8-27b-nvfp4-dflash2-tp2` | Text and images — as NVIDIA ran it | tp2 | community | one request, tok/s: 54.7<br>note: NVIDIA, 2026-10-14: SPEED-Bench coding, one request at a time, 8,192 output tokens. | [NVIDIA local-ai-inference-recipes (recipe and measurement), z-lab (drafter)](https://github.com/NVIDIA/local-ai-inference-recipes/blob/main/models/qwen/qwen3.8-27b/dgx-spark-2gpu/linux/vllm/128gb/nvfp4/recipe.yaml) |
| Qwen3.8-27B NVFP4 — TP2 + DFlash2 on stock vLLM 0.31 (NVIDIA) | `qwen3.8-27b-nvfp4-dflash2-tp2` | Text only | tp2 | community | not measured yet | [NVIDIA local-ai-inference-recipes (recipe and measurement), z-lab (drafter)](https://github.com/NVIDIA/local-ai-inference-recipes/blob/main/models/qwen/qwen3.8-27b/dgx-spark-2gpu/linux/vllm/128gb/nvfp4/recipe.yaml) |
| Qwen3.8-Flash-Next NVFP4 — TP2+EP, MTP3 | `qwen3.8-flash-next-nvfp4-tp2` | — | tp-ep | experimental | one request, tok/s: 55.8<br>8 at once, tok/s total: 126.1 | [getrefined (vLLM lane), MiaAI-Lab (SGLang lane)](https://github.com/getrefined/Qwen3.8-Flash-Next-NVFP4-vLLM-DGX-Spark) |
| Qwen3.8-Flash-Next NVFP4 — stock vLLM 0.30, TP2+EP, MTP3 | `qwen3.8-flash-next-nvfp4-tp2-vllm030` | — | tp-ep | experimental | one request, tok/s: 52.5<br>8 at once, tok/s total: 194.4<br>KV cache: 1,467,072 tokens (BF16 KV, gpu-memory-utilization 0.80)<br>start-up: ~11 min until the KV cache is allocated (the source's launch, weights already on both nodes)<br>note: prose, from the source's 'v0.30 stock' column (code: 61.5 / 316.5). Measured with vLLM's default breakable CUDA graphs, which this recipe turns off: on the source's lane that made decode steadier and 13–19% faster at 2+ streams. | [Mia's AI Lab (vLLM 0.30 lane, measurements), based on getrefined's TP2 recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks) |
| Qwen4-35B-A3B FP8 — NVIDIA single-Spark MTP3 recipe | `qwen4-35b-a3b-fp8-single` | Text and images — NVIDIA recipe | single-a | experimental | one request, tok/s: 43.08<br>note: NVIDIA, 2026-12-04: one Spark, SPEED-Bench coding, concurrency 1, 8,192 output tokens. Inputs 49–2,596 tokens; not a 1M prompt or image benchmark. | [NVIDIA local-ai-inference-recipes (recipe and measurement)](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/qwen/qwen4-35b-a3b/dgx-spark/linux/vllm/fp8/recipe.yaml) |
| Qwen4-35B-A3B FP8 — NVIDIA single-Spark MTP3 recipe | `qwen4-35b-a3b-fp8-single` | Text only | single-a | experimental | not measured yet | [NVIDIA local-ai-inference-recipes (recipe and measurement)](https://github.com/NVIDIA/local-ai-inference-recipes/blob/acef2a320c22eb3e1b530e5315253c0dc8932d25/models/qwen/qwen4-35b-a3b/dgx-spark/linux/vllm/fp8/recipe.yaml) |
| Wan 2.2 TI2V 5B — 720p video | `wan2.2-ti2v-5b` | One Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Wan-AI/Wan2.2-TI2V-5B-A100.md) |
| Wan 2.2 TI2V 5B — 720p video | `wan2.2-ti2v-5b` | A copy on each Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Wan-AI/Wan2.2-TI2V-5B-A100.md) |
| Z-Image Turbo — pictures from text | `z-image-turbo` | Standard (BF16) | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Tongyi-MAI/Z-Image-Turbo.md) |
| Z-Image Turbo — pictures from text | `z-image-turbo` | FP8 | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Tongyi-MAI/Z-Image-Turbo.md) |
| Z-Image Turbo — pictures from text | `z-image-turbo` | A copy on each Spark | single-a | experimental | not measured yet | [vLLM-Omni project (Apache-2.0); settings for the Spark by the TwinSpark maintainers](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Tongyi-MAI/Z-Image-Turbo.md) |
<!-- results:end -->

*tok/s* is output (decode) tokens per second; *N at once* is the total over N parallel requests. A mode without
numbers has not been measured yet — that is where a benchmark of yours helps most.

## Measuring a recipe yourself

```bash
tsm cookbook import glm-5.3-flash-nvfp4-tp2 --mode throughput --as glm-batch
tsm pin glm-batch && tsm activate glm-batch
tsm bench run max-throughput --alias default        # the knee: where more parallel requests stop paying
tsm bench run latency-slo --alias default           # the most requests that still meet a TTFT/TPOT target
tsm bench run context --alias default               # speed and retrieval as the context grows
tsm validation export glm-batch --markdown         # the validation record: what exactly was measured
```

The presets, the knee and the methodology are in [docs/benchmarks.md](benchmarks.md); what a validation record
contains in [docs/validation.md](validation.md). Results are stored against the exact revision, so a
comparison names what changed between two runs.

## Adding results here

- **Share the result** from the profile (*Share result…*, or `tsm cookbook report <profile>`): the Cookbook's
  community totals then include it ([docs/cookbook.md](cookbook.md#community-results)).
- **Open a recipe report** on GitHub (*New issue → Recipe report*) with the validation record and the
  benchmark: a recipe whose numbers TwinSpark reproduced becomes `verified`, and its row here shows them.
- **Correct a recipe** with a pull request: the recipe file, `python scripts/build_catalog.py` and
  `python scripts/build_perf_lab.py` — every installation gets the corrected recipe from the
  [catalog](../catalog/README.md) without an update.
