# Pictures and video

The Cookbook has recipes for models that make pictures or short video clips. They are pinned, staged, started
and stopped like every other profile. The program in the container is
[vLLM-Omni](https://github.com/vllm-project/vllm-omni), vLLM's sister project for diffusion models; TwinSpark
calls this engine `vllm-omni`.

> **Experimental, and not yet run on a DGX Spark by the maintainers.** Checked without one: every start command
> with vLLM-Omni 0.34's own parser and model registry, and the whole way from start to download with vLLM-Omni itself
> on a CPU, using tiny random models of the FLUX.2 klein and Wan kind. Whether a real model fits and how fast it is on a
> Spark is still open. Speeds below are other people's numbers.

## The recipes

| Recipe | Makes | Model files per Spark | Licence | Good to know |
|---|---|---|---|---|
| `z-image-turbo` | pictures from text, redraws a picture | 31 GiB | Apache-2.0 | 9 steps; 9.5 s per 1024×1024 picture on an RTX 5880 (vLLM-Omni). An FP8 mode uses less memory |
| `flux2-klein-4b` | pictures from text, edits a picture | 15 GiB | Apache-2.0 | 4 steps, the smallest |
| `ltx-2.5-distilled` | video **with sound**, from text or a start picture | about 65 GiB | LTX-2.x Community License | 960×544, 8 steps. Needs a Hugging Face token (below) |
| `wan2.2-ti2v-5b` | silent 720p video, from text or a start picture | 32 GiB | Apache-2.0 | slow: about 14 minutes for 5 seconds was reported on a Spark (in ComfyUI) |

Each runs on **one Spark**. The mode *A copy on each Spark* puts the same model on both, which makes two results
at the same time; a single one is not faster, because vLLM-Omni does not spread one of these models over two
machines.

All four use the official image `vllm/vllm-omni:v0.34.0` (about 13.5 GB to download for ARM).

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

The gateway serves these models under the names `image` and `video`, with the same keys as everything else.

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
```

| Endpoint | |
|---|---|
| `POST /v1/images/generations` | JSON: `prompt`, `size`, `n`, `seed`, `num_inference_steps`, `guidance_scale` |
| `POST /v1/images/edits` | form: `image`, `prompt`, and the same options |
| `POST /v1/videos` | form: `prompt`, `size`, `num_frames`, `fps`, `seed`, `input_reference` |
| `GET`, `DELETE /v1/videos/{id}` | a clip's state; delete it, or cancel it while it is being made |
| `GET /v1/videos/{id}/content` | the finished clip |

- **Leave out what you do not care about.** The recipes set the steps, guidance and video size their model is made
  for, so an app that sends only a prompt gets the intended result.
- A request that names no `model` goes to the running picture or video model, never to `default`.
- `num_frames` is 24 per second plus one: 49, 73, 121. Video width and height must be divisible by 32.
- Uploads are limited to 32 MiB per request. `lora` and `frame_interpolation_model_path` are refused: they would
  let a client name files on the Spark.
- Chat requests to `image` or `video` get an error that says what the model does. Agent clients (Hermes, OpenCode, …)
  are only offered language models on the *Integrations* page.
- Open WebUI's image generation (engine *OpenAI*) should work with the gateway's address, a key and the model
  `image`; this has not been tried.

## A language model beside it

A split profile runs one model per Spark, so a language model that fits on one Spark can stay up while the other
one makes pictures:

```bash
tsm cookbook import qwen4-35b-a3b-fp8-single
tsm cookbook import z-image-turbo
tsm split chat-and-pictures qwen4-35b-a3b-fp8-single z-image-turbo --alias-a default --alias-b image
```

or **Profiles → Combine two recipes**. Then pin and switch as usual. A model that needs the memory of both Sparks
does not fit in half of a split.

## How it differs from a language model

- **Memory.** There is no KV cache and no context length. vLLM-Omni takes what it needs and reserves nothing, so
  TwinSpark checks before the start that enough is free: the recipe's *Expected memory*, or an estimate from the size
  of the model files (plus a quarter, plus 10 GiB). If your own runs show less, lower it in the profile's settings.
- **Switching away.** A clip goes on after its request was answered. A switch therefore asks the engine for clips in
  the making and treats them like running requests: it waits, and then gives up, waits on or ends them, as you chose.
- **Model files.** These repositories keep each part of the model in a folder of its own (transformer, text encoder,
  decoder). TwinSpark stages exactly those parts at the pinned commit and leaves out copies of the same weights in
  another format.
- **The image check** asks the image for the model's pipeline and for every flag, as for the
  [other engines](engines.md#the-image-check-before-a-switch).
- Benchmarks, the memory plan's verdicts and tokens per second do not apply.

## Your own model

Any model with a `model_index.json` whose pipeline vLLM-Omni 0.34 supports can be a profile. Duplicate a recipe and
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

`media` is `image` or `video`. `download_include` narrows a large repository to the folders one pipeline loads
(`["transformer/*", "vae/*", …]`). Offloading flags do not help on a Spark: CPU and GPU share one memory.

**Left out on purpose:** MiniMax H3 and HunyuanVideo exclude the European Union in their licences; Seedance has no
open weights. Speech and music models are not supported yet.

## When it does not work

| You see | Try |
|---|---|
| *only N GiB available, but this model is expected to need about M GiB* | another program holds memory; or lower *Expected memory* if you measured less |
| the start fails while loading | **Jobs** → the job → the log excerpt. Report it with the recipe's name: nobody has run these on a Spark yet |
| the download of LTX-2.5 answers 401 or 403 | the token is missing on the Spark that downloads, or the licence was not accepted with the same account |
| `video not found` | the model was switched or restarted since, or a day has passed |
| a picture looks burnt or empty | the app sends its own steps or guidance; leave them out |
