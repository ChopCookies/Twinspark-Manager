# Pictures, video and speech

The Cookbook has recipes for models that make pictures, short video clips or speech. They are pinned, staged, started
and stopped like every other profile. The program in the container is
[vLLM-Omni](https://github.com/vllm-project/vllm-omni), vLLM's sister project for models that make something else than
text; TwinSpark calls this engine `vllm-omni`.

> **Experimental.** The [hardware checks](#hardware-checks) cover single-Spark generation through the gateway.
> LTX-2.5 still needs a hardware run with an account that has accepted its licence.

## The recipes

| Recipe | Makes | Model files per Spark | Licence | Good to know |
|---|---|---|---|---|
| `z-image-turbo` | pictures from text, redraws a picture | 31 GiB | Apache-2.0 | 9 steps; 9.5 s per 1024×1024 picture on an RTX 5880 (vLLM-Omni). An FP8 mode uses less memory |
| `flux2-klein-4b` | pictures from text, edits a picture | 15 GiB | Apache-2.0 | 4 steps, the smallest |
| `ltx-2.5-distilled` | video **with sound**, from text or a start picture | about 65 GiB | LTX-2.x Community License | 960×544, 8 steps. Needs a Hugging Face token (below) |
| `wan2.2-ti2v-5b` | silent 720p video, from text or a start picture | 32 GiB | Apache-2.0 | slow: about 14 minutes for 5 seconds was reported on a Spark (in ComfyUI) |
| `qwen3-tts-1.7b` | **speech** from text: 9 voices, 10 languages | 4.2 GiB | Apache-2.0 | takes a style in your own words ("calm and warm"). Small, see [Speech](#speech) |

Each runs on **one Spark**. The mode *A copy on each Spark* puts the same model on both, which makes two results
at the same time; a single one is not faster, because vLLM-Omni does not spread one of these models over two
machines.

All of them use the official image `vllm/vllm-omni:v0.34.0` (about 13.5 GB to download for ARM).

## Hardware checks

These are single observations on one ASUS Ascent GX10 with a GB10, 121 GiB of unified memory, BIOS 0107,
Ubuntu 24.04, kernel `7.0.0-1028-nvidia` and NVIDIA driver `580.196.11`. The client and both node agents ran
TwinSpark 0.9.0 from [PR #32](https://github.com/ChopCookies/Twinspark-Manager/pull/32). Each model ran on
A alone, with an authenticated request through the gateway. The ARM64 image was `vllm/vllm-omni:v0.34.0`
at `sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791`.

| Recipe and model revision | Switch | Result after the switch |
|---|---:|---|
| Qwen3-TTS 1.7B · `0c0e3051` | 117 s | A 5.28 s mono WAV at 24 kHz in 2.44 s with `ryan`. Nine named voices listed. |
| FLUX.2 klein 4B · `e7b7dc27` | 95 s | A 512×512 PNG in 0.80 s. An edit took 1.43 s and kept the boat and lighthouse while changing daylight to sunset. |
| Z-Image Turbo · `f332072a` | 46 s | A 1024×1024 PNG in 7.28 s. A 512×512 redraw took 1.45 s. |
| Wan 2.2 TI2V 5B · `b8fff731` | 105 s | Text to 1280×704, 25 frames at 24 fps in about 90 s. A 17-frame clip from a FLUX start image at 640×352 took about 35 s. |
| LTX-2.5 | — | Untested. The Hub denied access to the gated files without a token and licence acceptance. |

Switch times include stopping the previous deployment if present, loading and the startup check. The model
and container were already on disk. The first request may take longer while kernels warm up. The runs used
the standard single-Spark settings, including the per-stage speech fix below. Replication, splitting with a language model, compiled speech and FP8
remain unmeasured. These timings are examples from one system.

- **Speech.** vLLM-Omni 0.34 rejects a global `--enforce-eager` for Qwen's two stages. TwinSpark now applies
  `enforce_eager` inside each stage override. If an old custom draft added the global flag manually, remove it
  and pin the corrected draft. An invalid voice and a chat request to `speech` both returned HTTP 400 as expected.
- **Editing.** For a targeted change, try FLUX first. Z-Image's first redraw kept daylight. A stronger redraw
  produced sunset but lost the foreground boat. Describe the whole desired scene when redrawing.
- **Video.** The startup check only lists the model. To verify generation, download the MP4 and inspect its
  frames. A text-only 640×352 test showed severe colour artefacts despite returning a valid file. The same
  prompt and seed produced a clear boat at the recipe's 1280×704 size with 25 frames. Stay near the
  [model's intended 720p resolution](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) for text prompts.
  Cancellation returned HTTP 200 and a subsequent lookup returned 404. GPU work continued for about 26 s
  after cancellation in one short test. Check utilisation before assuming the GPU is idle.
- **Gateway.** While Wan rendered, requests for the inactive pinned `speech` and `image` aliases returned
  HTTP 503 with `Retry-After: 30`. A request for models without the key returned HTTP 401.

## The first picture

1. **Cookbook** → filter *Pictures* → `z-image-turbo` → **Import**, then **Pin**.
2. **Prepare recipe** downloads the model while your language model keeps running.
3. **Switch**. This stops the running model, as every switch does; the picture model needs a few minutes to load.
   At the end TwinSpark lets it make one small picture as a check.
4. **Playground** now shows a small studio: describe the picture, press **Make picture**, download it. *Start from
   a picture…* redraws or edits one of yours.

On the command line:

```bash
tsm cookbook import z-image-turbo
tsm pin z-image-turbo
tsm prepare z-image-turbo
tsm activate z-image-turbo
```

To go back, switch to your language model's profile again. **TwinSpark does not switch back by itself yet**, and
an agent cannot trigger the switch: queued jobs with an automatic hand-over are planned, not built.

### A clip from a picture

Make a picture, press **Use as start picture** under it, switch to a video recipe, open the Playground again: the
picture is still set. Describe what should move and press **Make clip**. The page shows the time so far and finds
the clip again after a reload in the same browser tab.

Finished clips live inside the container: for a day at most, and only **until the model stops**. Download what you
want to keep.

### Speech

`qwen3-tts-1.7b` reads text aloud. Import, pin, prepare and switch as above; filter *Speech* in the Cookbook. At the end
of the switch it says one sentence as a check. The Playground then offers a voice, a language, a style ("How should it
sound?") and a player for the result.

- **Voices:** `aiden` and `ryan` (English), `vivian`, `serena`, `uncle_fu`, `dylan`, `eric` (Chinese), `ono_anna`
  (Japanese), `sohee` (Korean). Every voice speaks all ten languages (Chinese, English, French, German, Italian,
  Japanese, Korean, Portuguese, Russian, Spanish); its own language is where it is best, say the authors.
- **Memory:** the engine reserves a share for each of its two steps. Its own setting takes 60% of a Spark for this
  small model; the recipe takes 20% (24 GiB) and lets TwinSpark check that 25% is free. If the start fails for lack of
  memory, raise both numbers under `stage-overrides` in the full draft and *Expected memory* with them.
- The mode *Compiled graphs* leaves out eager mode: it should speak sooner, and is less certain to start.
- **Not offered:** copying a voice from a recording. The gateway passes a sample on only when it is part of the request
  (`data:`), and this recipe's model does not use one.

It is small enough to stay up next to a language model on the other Spark:
[A language model beside it](#a-language-model-beside-it).

### LTX-2.5 needs a token

The model is behind a form on Hugging Face. Accept the licence on
[its page](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), make a *read* token in your Hugging Face settings,
then store it on Spark A, which downloads the models and copies them to B:

```bash
read -rs TOKEN                                   # paste it; nothing is shown, nothing lands in the shell history
sudo tsm init --hf-token "$TOKEN"; unset TOKEN
sudo systemctl restart twinspark-controller      # a running model keeps running
```

A profile that runs only on B downloads there: store the token on B too (`sudo tsm init --role agent --hf-token …`).

The licence is free for companies below 10 million US dollars of yearly revenue; read it before commercial use.

## From your apps

The gateway serves these models under the names `image`, `video` and `speech`, with the same keys as everything else.

```bash
# a picture; the answer holds it as base64
curl http://<node-a>:8000/v1/images/generations \
  -H "Authorization: Bearer $TWINSPARK_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "image", "prompt": "a lighthouse at dawn, watercolour", "size": "1024x1024"}' \
  | jq -r '.data[0].b64_json' | base64 -d > picture.png

# edit a picture
curl http://<node-a>:8000/v1/images/edits -H "Authorization: Bearer $TWINSPARK_API_KEY" \
  -F model=image -F image=@picture.png -F size=1024x1024 -F prompt="make it night" \
  | jq -r '.data[0].b64_json' | base64 -d > night.png

# a clip: answers with a job at once
curl http://<node-a>:8000/v1/videos -H "Authorization: Bearer $TWINSPARK_API_KEY" \
  -F model=video -F prompt="a paper boat crosses the bay" -F num_frames=121 -F input_reference=@picture.png
curl http://<node-a>:8000/v1/videos/<id> -H "Authorization: Bearer $TWINSPARK_API_KEY"               # queued, in_progress, completed, failed
curl http://<node-a>:8000/v1/videos/<id>/content -H "Authorization: Bearer $TWINSPARK_API_KEY" -o clip.mp4

# speech: answers with the sound
curl http://<node-a>:8000/v1/audio/speech \
  -H "Authorization: Bearer $TWINSPARK_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "speech", "voice": "ryan", "input": "Der erste Zug fährt um sechs Uhr.", "response_format": "mp3"}' \
  -o speech.mp3
```

| Endpoint | |
|---|---|
| `POST /v1/images/generations` | JSON: `prompt`, `size`, `n`, `seed`, `num_inference_steps`, `guidance_scale` |
| `POST /v1/images/edits` | form: `image`, `prompt`, and the same options |
| `POST /v1/videos` | form: `prompt`, `size`, `num_frames`, `fps`, `seed`, `input_reference` |
| `GET`, `DELETE /v1/videos/{id}` | a clip's state; delete it, or cancel it while it is being made |
| `GET /v1/videos/{id}/content` | the finished clip |
| `POST /v1/audio/speech` | JSON: `input`, `voice`, `language`, `instructions` (the style), `response_format` (`wav`, `mp3`, `flac`, `opus`, `pcm`), `speed`; `stream` for sound while it is made |
| `GET /v1/audio/voices` | the voices of the speech model |

- **Leave out what you do not care about.** The recipes set the steps, guidance and video size their model is made
  for, so an app that sends only a prompt gets the intended result.
- A request that names no `model` goes to the running picture, video or speech model, never to `default`.
- `num_frames` is 24 per second plus one: 49, 73, 121. Video width and height must be divisible by 32.
- Uploads are limited to 32 MiB per request. `lora` and `frame_interpolation_model_path` are refused: they would
  let a client name files on the Spark.
- Voices of other services (`alloy`, `nova`, …) do not exist here: the error lists the ones that do.
- Chat requests to `image`, `video` or `speech` get an error that says what the model does. Agent clients (Hermes, OpenCode, …)
  are only offered language models on the *Integrations* page.
- Open WebUI's image generation (engine *OpenAI*) should work with the gateway's address, a key and the model
  `image`, and its text-to-speech (engine *OpenAI*) with the model `speech` and one of the voices above; neither has been
  tried.
- While one of these models has the Sparks, requests for your language model get a
  [busy reply or a fallback](gateway.md#while-the-model-is-not-loaded).

## A language model beside it

A split profile runs one model per Spark, so a language model that fits on one Spark can stay up while the other
one makes pictures:

```bash
tsm cookbook import qwen4-35b-a3b-fp8-single
tsm cookbook import z-image-turbo
tsm split chat-and-pictures qwen4-35b-a3b-fp8-single z-image-turbo --alias-a default --alias-b image
```

The same with a voice: `qwen3-tts-1.7b` and `--alias-b speech`.

or **Profiles → Combine two recipes**. Then pin and switch as usual. A model that needs the memory of both Sparks
does not fit in half of a split.

## How it differs from a language model

- **Memory.** Picture and video models have no KV cache and no context length. vLLM-Omni takes what it needs and reserves nothing, so
  TwinSpark checks before the start that enough is free: the recipe's *Expected memory*, or an estimate from the size
  of the model files (plus a quarter, plus 10 GiB). If your own runs show less, lower it in the profile's settings.
  A speech model is a small language model with a sound decoder: the engine does reserve memory for it
  ([Speech](#speech)).
- **Switching away.** A clip goes on after its request was answered. A switch therefore asks the engine for clips in
  the making and treats them like running requests: it waits, and then gives up, waits on or ends them, as you chose.
- **Model files.** These repositories keep each part of the model in a folder of its own (transformer, text encoder,
  decoder). TwinSpark stages exactly those parts at the pinned commit and leaves out copies of the same weights in
  another format.
- **The image check** asks the image for the model's pipeline and for every flag, as for the
  [other engines](engines.md#the-image-check-before-a-switch).
- Benchmarks, the memory plan's verdicts and tokens per second do not apply.

## Your own model

Any model with a `model_index.json` whose pipeline vLLM-Omni 0.34 supports can be a profile, and any speech model it
lists for `/v1/audio/speech`. Duplicate a recipe and
change the full draft:

```json
{
  "engine": "vllm-omni",
  "media": "image",
  "simple": {"model": "org/model", "quantization": "bf16", "topology": "single-a", "api_alias": "image"},
  "advanced": {
    "download_include": [],
    "extra_vllm_flags": {
      "default-sampling-params": {"0": {"num_inference_steps": 20, "guidance_scale": 4.0}}
    }
  },
  "image_hint": "vllm/vllm-omni:v0.34.0"
}
```

`media` is `image`, `video` or `audio` (speech). `download_include` narrows a large repository to the folders one pipeline loads
(`["transformer/*", "vae/*", …]`). For a speech model without `model_index.json` it adds folders
beside the main weights (`["speech_tokenizer/*"]`). Offloading flags do not help on a Spark: CPU and GPU share one memory.

**Left out on purpose:** MiniMax H3 and HunyuanVideo exclude the European Union in their licences; Seedance has no
open weights. The licences of Fish Audio S2 Pro, Higgs Audio v3 and Voxtral TTS do not allow commercial use. Music models
are not supported yet.

## When it does not work

| You see | Try |
|---|---|
| *only N GiB available, but this model is expected to need about M GiB* | another program holds memory; or lower *Expected memory* if you measured less |
| the start fails while loading | **Jobs** → the job → the log excerpt. Include the recipe, revision, image digest and the first engine error when reporting it |
| the download of LTX-2.5 answers 401 or 403 | the token is missing on the Spark that downloads, or the licence was not accepted with the same account |
| `video not found` | the model was switched or restarted since, or a day has passed |
| `Invalid voice` | the app sends a voice of another service: choose one of the list in the message |
| a picture looks burnt or empty | the app sends its own steps or guidance; leave them out |
