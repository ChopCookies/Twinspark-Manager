/* TwinSpark Manager — "Playground" page (master plan §4.1). Loaded after app.js, before client.js.
   Chat with a served alias, or two side by side, through /api/v1/playground (the management session; no
   app key needed). Shows time to first token and tokens per second as an app sees them, and the same
   request as curl for an app's key. With a model that makes pictures or video the page is a small studio
   instead. Everything dynamic goes through esc(). */
"use strict";

Object.assign(ICON, {
  playground: '<path d="M4 5h16v11H9l-5 4zM8 9h8M8 12h5" stroke="currentColor" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
});
NAV.splice(Math.max(0, NAV.findIndex(n => n[0] === "integrations")), 0, ["playground", "Playground"]);
ROUTES.push([/^\/playground$/, () => viewPlayground()]);

/** Split a server-sent-events buffer into the data payloads of complete events, and the unfinished rest. */
function sseEvents(buffer) {
  const out = [];
  let rest = buffer.replace(/\r\n/g, "\n"), i;
  while ((i = rest.indexOf("\n\n")) >= 0) {
    const block = rest.slice(0, i); rest = rest.slice(i + 2);
    const data = block.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).replace(/^ /, "")).join("\n");
    if (data) out.push(data);
  }
  return { events: out, rest };
}

/** TTFT, decode rate and totals from timestamps (ms) and the stream's usage, when it sent one. */
function playgroundStats({ t0, first, end, usage, chunks }) {
  const completion = usage?.completion_tokens ?? chunks;
  const decodeS = first != null && end > first ? (end - first) / 1000 : 0;
  return {
    ttft_ms: first == null ? null : Math.round(first - t0),
    tok_s: decodeS > 0 && completion > 1 ? Math.round((completion - 1) / decodeS * 10) / 10 : null,
    completion_tokens: completion, prompt_tokens: usage?.prompt_tokens ?? null,
    total_ms: Math.round(end - t0), estimated: !usage,
  };
}

/** The request as curl, for an app: the key comes from the environment, never from this page. */
function playgroundCurl(baseUrl, body) {
  const base = (baseUrl || "http://<node-a>:8000/v1").replace(/\/+$/, "");
  const json = JSON.stringify({ ...body, stream: false, stream_options: undefined }, null, 2).replace(/'/g, "'\\''");
  return `curl ${base}/chat/completions \\\n  -H "Authorization: Bearer $TWINSPARK_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d '${json}'`;
}

function playgroundRequest(alias, messages, params) {
  const body = { model: alias, messages, stream: true, stream_options: { include_usage: true } };
  for (const [k, v] of Object.entries(params || {})) if (v !== "" && v !== null && v !== undefined && Number.isFinite(+v)) body[k] = +v;
  return body;
}

/** One streamed answer. onDelta(text, reasoning) on every piece; resolves to {text, reasoning, stats}. */
async function streamChat(body, onDelta, signal) {
  const headers = { "Content-Type": "application/json" };
  if (S.key) headers["x-api-key"] = S.key;
  const t0 = performance.now();
  let r;
  try { r = await fetch("/api/v1/playground/v1/chat/completions", { method: "POST", headers, body: JSON.stringify(body), signal }); }
  catch (e) { if (e.name === "AbortError") throw e; throw new ApiError("controller not reachable", 0); }
  if (r.status === 401) throw unauthorized(r);
  if (!r.ok) {
    const data = await r.json().catch(() => null);
    throw new ApiError(data?.error?.message || data?.detail || `HTTP ${r.status}`, r.status, data);
  }
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "", text = "", reasoning = "", first = null, usage = null, chunks = 0, error = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const parsed = sseEvents(buf + dec.decode(value, { stream: true }));
    buf = parsed.rest;
    for (const data of parsed.events) {
      if (data === "[DONE]") continue;
      let j; try { j = JSON.parse(data); } catch (_) { continue; }
      if (j.error) { error = j.error.message || String(j.error); continue; }
      if (j.usage) usage = j.usage;
      const delta = j.choices?.[0]?.delta || {};
      const piece = delta.content || "", think = delta.reasoning_content || delta.reasoning || "";
      if (!piece && !think) continue;
      if (first === null) first = performance.now();
      chunks++; text += piece; reasoning += think;
      onDelta(text, reasoning);
    }
  }
  const stats = playgroundStats({ t0, first, end: performance.now(), usage, chunks });
  if (error) throw new ApiError(error, 502);
  return { text, reasoning, stats };
}

/* ---- models that make pictures, video or speech (engine vllm-omni) ---- */

/** Sizes every recipe's model accepts (video: both sides divisible by 32). "" leaves it to the recipe. */
function playgroundSizes(kind, withPicture) {
  return kind === "image"
    ? [["", withPicture ? "Like the start picture" : "Square · 1024×1024"], ["1344x768", "Landscape · 1344×768"], ["768x1344", "Portrait · 768×1344"], ["512x512", "Small · 512×512"]]
    : [["", "The recipe's size"], ["832x480", "Small landscape · 832×480"], ["480x832", "Small portrait · 480×832"], ["960x544", "Landscape · 960×544"],
       ["544x960", "Portrait · 544×960"], ["1280x704", "Large landscape · 1280×704"], ["704x1280", "Large portrait · 704×1280"]];
}

/** The size for redrawing a picture: its own proportions at about one megapixel, sides divisible by 16. */
function playgroundFitSize(w, h) {
  if (!(w > 0 && h > 0)) return "";
  const f = Math.min(1, Math.sqrt(1024 * 1024 / (w * h))), side = (v) => Math.max(256, Math.round(v * f / 16) * 16);
  return `${side(w)}x${side(h)}`;
}

/** What to send: `{path, fields}`. Fields left empty are the recipe's; a clip is n seconds at 24 frames, plus one. */
function playgroundMediaRequest(kind, alias, st) {
  if (kind === "audio") {
    const fields = { model: alias, input: st.prompt, response_format: "wav" };
    for (const [k, to] of [["voice", "voice"], ["language", "language"], ["style", "instructions"]]) if (st[k]) fields[to] = st[k];
    return { path: "/v1/audio/speech", fields };
  }
  const fields = { model: alias, prompt: st.prompt };
  if (st.size) fields.size = st.size; else if (kind === "image") fields.size = "1024x1024";
  if (kind === "video" && +st.seconds > 0) { fields.num_frames = +st.seconds * 24 + 1; fields.fps = 24; }
  if (kind === "image" && st.picture) fields.size = st.size || playgroundFitSize(st.picture.width, st.picture.height) || "1024x1024";
  for (const [k, to] of [["steps", "num_inference_steps"], ["seed", "seed"]]) if (/^\d+$/.test(String(st[k] ?? "").trim())) fields[to] = +st[k];
  return { path: kind === "video" ? "/v1/videos" : st.picture ? "/v1/images/edits" : "/v1/images/generations", fields };
}

/** The same as curl, for an app: the key from the environment, a start picture as a file next to it. */
function playgroundMediaCurl(baseUrl, kind, request, withPicture) {
  const base = (baseUrl || "http://<node-a>:8000/v1").replace(/\/+$/, ""), q = (s) => `'${String(s).replace(/'/g, "'\\''")}'`;
  const url = base + request.path.replace(/^\/v1/, ""), auth = '-H "Authorization: Bearer $TWINSPARK_API_KEY"';
  if (kind === "audio") return `curl ${url} \\\n  ${auth} \\\n  -H "Content-Type: application/json" \\\n  -d ${q(JSON.stringify(request.fields))} \\\n  -o speech.wav`;
  if (request.path === "/v1/images/generations") return `curl ${url} \\\n  ${auth} \\\n  -H "Content-Type: application/json" \\\n  -d ${q(JSON.stringify(request.fields))} \\\n  | jq -r '.data[0].b64_json' | base64 -d > picture.png`;
  const form = Object.entries(request.fields).map(([k, v]) => `--form-string ${q(`${k}=${v}`)}`);
  if (withPicture) form.push(`-F '${kind === "video" ? "input_reference" : "image"}=@start.png'`);
  const post = `curl ${url} \\\n  ${auth} \\\n  ${form.join(" \\\n  ")}`;
  return kind === "image" ? `${post} \\\n  | jq -r '.data[0].b64_json' | base64 -d > picture.png`
    : `${post}\n\n# answers with the clip's id at once; ask until its status is "completed", then fetch it\ncurl ${auth} ${url}/<id>\ncurl ${auth} ${url}/<id>/content -o clip.mp4`;
}

async function playgroundFetch(method, path, { json, form, signal } = {}) {
  const headers = S.key ? { "x-api-key": S.key } : {};
  if (json) headers["Content-Type"] = "application/json";
  let r;
  try { r = await fetch("/api/v1/playground" + path, { method, headers, body: json ? JSON.stringify(json) : form, signal }); }
  catch (e) { if (e.name === "AbortError") throw e; throw new ApiError("controller not reachable", 0); }
  if (r.status === 401) throw unauthorized(r);
  if (!r.ok) {
    const d = await r.json().catch(() => null), text = d?.error?.message || d?.detail;
    throw new ApiError(typeof text === "string" ? text : `HTTP ${r.status}`, r.status, d);
  }
  return r;
}

/** Clips being made survive a reload of the page in this tab: a quarter of an hour of work is not lost. */
const CLIPS_KEY = "tsm.playground.clips";
function rememberClips(results) {
  try { sessionStorage.setItem(CLIPS_KEY, JSON.stringify(results.filter(r => r.id && r.state === "working").map(({ id, alias, prompt, at }) => ({ id, alias, prompt, at })))); } catch (_) { }
}
function rememberedClips() {
  try { return JSON.parse(sessionStorage.getItem(CLIPS_KEY) || "[]").filter(c => c && typeof c.id === "string").map(c => ({ ...c, kind: "video", state: "working" })); } catch (_) { return []; }
}

function playgroundResultHtml(r, i) {
  const took = r.seconds != null ? `${num(r.seconds, r.seconds < 10 ? 1 : 0)} s` : "";
  const body = r.state === "working" ? `<div class="pg-wait ${r.kind === "audio" ? "short" : ""}"><span class="spin"></span><span data-clip="${i}">${{ video: "Making the clip", audio: "Speaking" }[r.kind] || "Making the picture"}…</span></div>`
    : r.state === "failed" ? `<div class="callout warn"><div>${esc(r.error || "failed")}</div></div>`
    : r.kind === "audio" ? `<audio src="${esc(r.url)}" controls></audio>`
    : r.kind === "video" ? `<video src="${esc(r.url)}" controls loop playsinline></video>` : `<img src="${esc(r.url)}" alt="${esc(r.prompt)}"/>`;
  const acts = r.state === "working" ? (r.id ? `<button class="btn sm" data-act="pg-media-cancel" data-i="${i}">Cancel</button>` : "")
    : r.state === "done" ? `<button class="btn sm" data-act="pg-media-save" data-i="${i}">Download</button>${r.kind === "image" ? `<button class="btn sm ghost" data-act="pg-media-reuse" data-i="${i}">Use as start picture</button>` : ""}` : "";
  return `<figure class="pg-shot">${body}<figcaption><span>${esc(r.prompt)}</span><small class="muted">${esc([r.alias, took].filter(Boolean).join(" · "))}</small><div class="row">${acts}</div></figcaption></figure>`;
}

function playgroundFinish(r, blob) { r.blob = blob; r.url = URL.createObjectURL(blob); r.state = "done"; r.seconds = (Date.now() - r.at) / 1000; }
function playgroundSave(r) {
  const link = document.createElement("a"), ext = { video: "mp4", audio: "wav" }[r.kind] || (r.blob.type.split("/")[1] || "png").replace("jpeg", "jpg");
  link.href = r.url; link.download = `twinspark-${new Date(r.at).toISOString().slice(0, 19).replace(/[-:T]/g, "")}.${ext}`;
  document.body.appendChild(link); link.click(); link.remove();
}
/** What was asked for on this page and earlier visits: pictures, clips and sentences in one list. */
function playgroundMediaState() {
  return S.playgroundMedia || (S.playgroundMedia = { prompt: "", size: "", seconds: "5", steps: "", seed: "", picture: null, text: "", voice: "", language: "", style: "", results: rememberedClips() });
}
/** Shared by every visit to the page: a result that was asked for on an earlier one still appears. */
function playgroundShowResults(st, waiting) {
  const show = S.playgroundShow = () => { const el = $("#pg-media-results"); if (el) el.innerHTML = st.results.map(playgroundResultHtml).join("") || `<div class="empty small">${esc(waiting)}</div>`; };
  show();
  return show;
}
async function playgroundCopyCurl(text) {
  try { await navigator.clipboard.writeText(text); toast("curl command copied — set TWINSPARK_API_KEY to an app key (Keys & usage)", "good"); }
  catch (_) { await modal({ title: "The request as curl", wide: true, body: codeBlock(text) }); }
}

const SPEECH_LANGUAGES = ["Chinese", "English", "French", "German", "Italian", "Japanese", "Korean", "Portuguese", "Russian", "Spanish"];
async function viewPlaygroundSpeech(g, chosen, base, options, pick) {
  const st = playgroundMediaState();
  const listed = await playgroundFetch("GET", `/v1/audio/voices?model=${enc(chosen.alias)}`).then(r => r.json()).catch(() => null);
  if (!current(g)) return;
  const voices = (listed?.voices || []).filter(v => typeof v === "string" && v !== "default");      // "default" only stands for "none named"
  if (!voices.includes(st.voice)) st.voice = "";
  const select = (id, label, first, rows, value) => `<label class="field"><span>${label}</span><select id="${id}"><option value="">${first}</option>${rows.map(v => `<option value="${esc(v)}" ${v === value ? "selected" : ""}>${esc(v.replace(/_/g, " "))}</option>`).join("")}</select></label>`;
  if (!render(g, `<div class="view"><div class="view-head"><div><p class="eyebrow">Try a model</p><h1>Playground</h1><p>Let the model that is running read a text aloud.</p></div></div>
    <div class="card"><div class="form pg-form">
      <label class="field"><span>Model</span><select id="pg-media-alias">${options(chosen.alias)}</select></label>
      ${select("pg-voice", "Voice", "The model's own choice", voices, st.voice)}
      ${select("pg-language", "Language", "Recognise it from the text", SPEECH_LANGUAGES, st.language)}
      <label class="field"><span>How should it sound?</span><input id="pg-style" maxlength="500" placeholder="optional: calm and warm, like a radio host" value="${esc(st.style)}"/></label>
    </div>
    <label class="field" style="margin-top:10px"><span>What should it say?</span><textarea id="pg-media-prompt" rows="4" placeholder="The text to read — Ctrl+Enter starts">${esc(st.text)}</textarea></label>
    <div class="row end" style="margin-top:8px"><button class="btn sm ghost" data-act="pg-media-curl">Copy as curl</button><button class="btn primary" data-act="pg-media-go">Speak</button></div></div>
    <div class="pg-shots" id="pg-media-results"></div></div>`)) return;
  const show = playgroundShowResults(st, "What it says appears here.");
  const remember = () => { st.text = $("#pg-media-prompt").value.trim(); st.voice = $("#pg-voice").value; st.language = $("#pg-language").value; st.style = $("#pg-style").value.trim(); };
  const request = (text) => playgroundMediaRequest("audio", chosen.alias, { ...st, prompt: text });
  $("#pg-media-alias").onchange = (e) => { remember(); pick(e.target.value); viewPlayground(); };
  $("#pg-media-prompt").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('[data-act="pg-media-go"]').click(); } };
  onAct({
    "pg-media-go": async (el) => {
      remember();
      if (!st.text) { toast("Write what it should say first.", "warn"); return; }
      const { path, fields } = request(st.text), r = { kind: "audio", alias: [chosen.alias, st.voice.replace(/_/g, " ")].filter(Boolean).join(" · "), prompt: st.text, at: Date.now(), state: "working" };
      st.results.unshift(r); show(); el.disabled = true;
      try {
        const sound = await playgroundFetch("POST", path, { json: fields }).then(x => x.blob());
        if (!sound.type.startsWith("audio/")) throw new Error("The model answered without sound.");
        playgroundFinish(r, sound);
      } catch (e) { r.state = "failed"; r.error = e.message; }
      el.disabled = false; S.playgroundShow();
    },
    "pg-media-save": (el) => { const r = st.results[+el.dataset.i]; if (r) playgroundSave(r); },
    "pg-media-curl": async () => { remember(); await playgroundCopyCurl(playgroundMediaCurl(base, "audio", request(st.text || "Good morning. The first train leaves at six."))); },
  });
}

async function viewPlaygroundMedia(g, chosen, aliases, base, options, pick) {
  if (chosen.media === "audio") return viewPlaygroundSpeech(g, chosen, base, options, pick);
  const kind = chosen.media, what = kind === "image" ? "picture" : "clip";
  const st = playgroundMediaState();
  if (!playgroundSizes(kind).some(([v]) => v === st.size)) st.size = "";
  const select = (id, label, rows, value) => `<label class="field"><span>${label}</span><select id="${id}">${rows.map(([v, l]) => `<option value="${esc(v)}" ${v === value ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></label>`;
  if (!render(g, `<div class="view"><div class="view-head"><div><p class="eyebrow">Try a model</p><h1>Playground</h1><p>${kind === "image" ? "Make pictures with the model that is running, or have it redraw one of yours." : "Make video clips with the model that is running, from words alone or starting from a picture."}</p></div></div>
    <div class="card"><div class="form pg-form">
      <label class="field"><span>Model</span><select id="pg-media-alias">${options(chosen.alias)}</select></label>
      ${select("pg-media-size", "Size", playgroundSizes(kind, !!st.picture), st.size)}
      ${kind === "video" ? select("pg-media-seconds", "Length", [["2", "2 seconds"], ["3", "3 seconds"], ["5", "5 seconds"]], st.seconds) : ""}
      <label class="field"><span>Steps</span><input id="pg-media-steps" inputmode="numeric" placeholder="the recipe's" value="${esc(st.steps)}"/></label>
      <label class="field"><span>Seed</span><input id="pg-media-seed" inputmode="numeric" placeholder="random" value="${esc(st.seed)}"/></label>
    </div>
    <label class="field" style="margin-top:10px"><span>What should it show?</span><textarea id="pg-media-prompt" rows="3" placeholder="Describe the ${what} — Ctrl+Enter starts">${esc(st.prompt)}</textarea></label>
    <div class="row between" style="margin-top:8px"><div class="row"><label class="btn sm">${st.picture ? "Change start picture" : "Start from a picture…"}<input type="file" id="pg-media-file" accept="image/png,image/jpeg,image/webp" hidden/></label>${st.picture ? `<img class="pg-start" src="${esc(st.picture.url)}" alt="Start picture"/><span class="small muted">${esc(st.picture.name)}</span><button class="btn sm ghost" data-act="pg-media-drop">Remove</button>` : ""}</div>
      <div class="row"><button class="btn sm ghost" data-act="pg-media-curl">Copy as curl</button><button class="btn primary" data-act="pg-media-go">Make ${what}</button></div></div>
    ${kind === "video" ? '<p class="small muted" style="margin:8px 0 0">A clip takes minutes. Finished clips are gone when the model stops: download what you want to keep.</p>' : ""}</div>
    <div class="pg-shots" id="pg-media-results"></div></div>`)) return;
  const show = playgroundShowResults(st, `Your ${kind === "image" ? "pictures" : "clips"} appear here.`);
  const remember = () => { st.prompt = $("#pg-media-prompt").value.trim(); st.size = $("#pg-media-size").value; st.steps = $("#pg-media-steps").value.trim(); st.seed = $("#pg-media-seed").value.trim(); if ($("#pg-media-seconds")) st.seconds = $("#pg-media-seconds").value; };
  const again = () => viewPlayground();
  const setPicture = async (blob, name) => {
    const url = URL.createObjectURL(blob), size = await new Promise(done => { const im = new Image(); im.onload = () => done([im.naturalWidth, im.naturalHeight]); im.onerror = () => done(null); im.src = url; });
    if (!size) { URL.revokeObjectURL(url); throw new Error("This file is not a picture the browser can read. Use PNG, JPEG or WebP."); }
    st.picture = { blob, name, url, width: size[0], height: size[1] };
  };
  const follow = async (r) => {           // one clip, until it is done; stops with the page and goes on when it is opened again
    r.follower = g;                       // the page that follows it: an older one lets go
    try {
      while (current(g) && r.follower === g && r.state === "working") {
        const job = await playgroundFetch("GET", `/v1/videos/${enc(r.id)}`).then(x => x.json()).catch(e => { if (e.status) throw e; return null; });
        if (job?.status === "completed") { playgroundFinish(r, await playgroundFetch("GET", `/v1/videos/${enc(r.id)}/content`).then(x => x.blob())); break; }
        const el = $(`[data-clip="${st.results.indexOf(r)}"]`);
        if (el) el.textContent = `${job?.status === "queued" ? "Waiting for its turn" : "Making the clip"} · ${num((Date.now() - r.at) / 60000, 1)} min`;
        await new Promise(done => setTimeout(done, 3000));
      }
    } catch (e) { r.state = "failed"; r.error = e.detail?.error?.message || e.message; }
    if (r.state !== "working") { rememberClips(st.results); S.playgroundShow(); }
  };
  $("#pg-media-alias").onchange = (e) => { remember(); pick(e.target.value); again(); };
  $("#pg-media-file").onchange = async (e) => { const f = e.target.files[0]; if (!f) return; remember(); try { await setPicture(f, f.name); again(); } catch (err) { toast(err.message, "bad"); } };
  $("#pg-media-prompt").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('[data-act="pg-media-go"]').click(); } };
  onAct({
    "pg-media-go": async (el) => {
      remember();
      if (!st.prompt) { toast("Describe what it should show first.", "warn"); return; }
      const { path, fields } = playgroundMediaRequest(kind, chosen.alias, st), r = { kind, alias: chosen.alias, prompt: st.prompt, at: Date.now(), state: "working" };
      let body = { json: fields };
      if (path !== "/v1/images/generations") {
        const form = new FormData();
        Object.entries(fields).forEach(([k, v]) => form.append(k, String(v)));
        if (st.picture) form.append(kind === "video" ? "input_reference" : "image", st.picture.blob, "start.png");
        body = { form };
      }
      st.results.unshift(r); show(); el.disabled = true;
      try {
        const answer = await playgroundFetch("POST", path, body).then(x => x.json());
        if (kind === "video") { r.id = answer.id; rememberClips(st.results); show(); follow(r); }
        else {
          const raw = atob(answer.data?.[0]?.b64_json || ""), type = answer.output_format === "jpeg" ? "image/jpeg" : answer.output_format === "webp" ? "image/webp" : "image/png";
          if (!raw) throw new Error("The model answered without a picture.");
          playgroundFinish(r, new Blob([Uint8Array.from(raw, c => c.charCodeAt(0))], { type }));
        }
      } catch (e) { r.state = "failed"; r.error = e.message; }
      el.disabled = false; S.playgroundShow();
    },
    "pg-media-cancel": async (el) => {
      const r = st.results[+el.dataset.i]; if (!r) return;
      await busy(el, () => playgroundFetch("DELETE", `/v1/videos/${enc(r.id)}`)).catch(() => null);
      r.state = "failed"; r.error = "cancelled"; rememberClips(st.results); show();
    },
    "pg-media-save": (el) => { const r = st.results[+el.dataset.i]; if (r) playgroundSave(r); },
    "pg-media-reuse": async (el) => { const r = st.results[+el.dataset.i]; if (!r) return; remember(); await setPicture(r.blob, "your picture"); toast("Set as the start picture. It stays while you switch to a video recipe.", "good"); again(); },
    "pg-media-drop": () => { remember(); st.picture = null; again(); },
    "pg-media-curl": async () => {
      remember();
      const text = playgroundMediaCurl(base, kind, playgroundMediaRequest(kind, chosen.alias, { ...st, prompt: st.prompt || `A ${what} of a lighthouse at dawn` }), !!st.picture);
      await playgroundCopyCurl(text);
    },
  });
  st.results.filter(r => r.kind === "video" && r.state === "working" && r.id).forEach(follow);
}

/** One line of numbers for an export. */
function playgroundStatsLine(st) {
  if (!st) return "";
  return [st.ttft_ms == null ? "" : `TTFT ${st.ttft_ms} ms`, st.tok_s == null ? "" : `${st.tok_s} tok/s`,
    `${st.completion_tokens}${st.estimated ? " (counted)" : ""} tokens`, `${(st.total_ms / 1000).toFixed(1)} s`].filter(Boolean).join(" · ");
}

/** The conversation as Markdown: the question, each model's answer and its numbers — to keep or to paste. */
function playgroundMarkdown(state, cols, when = new Date()) {
  const out = [`# TwinSpark playground · ${when.toISOString().slice(0, 16).replace("T", " ")} UTC`, ""];
  const settings = [state.temperature ? `temperature ${state.temperature}` : "", state.max_tokens ? `max_tokens ${state.max_tokens}` : ""].filter(Boolean);
  if (settings.length) out.push(`Settings: ${settings.join(" · ")}`, "");
  if (state.system) out.push("**System prompt**", "", ...String(state.system).split("\n").map(l => `> ${l}`), "");
  for (const c of cols) {
    if (cols.length > 1) out.push(`## ${c.alias}`, "");
    for (const t of c.turns) {
      if (t.role === "user") { out.push("**You**", "", t.content, ""); continue; }
      out.push(`**${c.alias}**`, "");
      if (t.reasoning) out.push("<details><summary>Reasoning</summary>", "", t.reasoning, "", "</details>", "");
      if (t.content) out.push(t.content, "");
      if (t.error) out.push(`> error: ${t.error}`, "");
      if (t.stats) out.push(`_${playgroundStatsLine(t.stats)}_`, "");
    }
  }
  return out.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";
}

/** The same as JSON (format twinspark-playground/1): messages in the shape the chat API takes, plus the numbers. */
function playgroundJson(state, cols, when = new Date()) {
  const params = {};
  for (const k of ["temperature", "max_tokens"]) if (state[k] !== "" && Number.isFinite(+state[k])) params[k] = +state[k];
  return JSON.stringify({
    format: "twinspark-playground/1", exported_at: when.toISOString(), system: state.system || null, params,
    columns: cols.map(c => ({ alias: c.alias, messages: c.turns.map(t => {
      const m = { role: t.role, content: t.content };
      if (t.reasoning) m.reasoning = t.reasoning;
      if (t.error) m.error = t.error;
      if (t.stats) m.stats = t.stats;
      return m;
    }) })),
  }, null, 2) + "\n";
}

function playgroundStatsHtml(st) {
  if (!st) return "";
  const parts = [["Time to first token", st.ttft_ms == null ? "—" : `${num(st.ttft_ms)} ms`], ["Decode", st.tok_s == null ? "—" : `${st.tok_s} tok/s`],
    ["Tokens", `${num(st.completion_tokens)}${st.estimated ? " (counted)" : ""}${st.prompt_tokens != null ? ` · prompt ${num(st.prompt_tokens)}` : ""}`], ["Total", `${(st.total_ms / 1000).toFixed(1)} s`]];
  return `<div class="pg-stats">${parts.map(([k, v]) => `<span><small>${esc(k)}</small><b>${esc(v)}</b></span>`).join("")}</div>`;
}

function playgroundTurns(column) {
  return column.turns.map(t => t.role === "user" ? `<div class="pg-msg user"><div class="pg-role">You</div><div class="pg-text">${esc(t.content)}</div></div>`
    : `<div class="pg-msg assistant"><div class="pg-role">${esc(column.alias)}</div>${t.reasoning ? `<details class="pg-think"><summary>Reasoning</summary><div class="pg-text">${esc(t.reasoning)}</div></details>` : ""}<div class="pg-text">${esc(t.content)}</div>${t.error ? `<div class="callout warn"><div>${esc(t.error)}</div></div>` : ""}${playgroundStatsHtml(t.stats)}</div>`).join("")
    || `<div class="empty small">Ask something to see how ${esc(column.alias || "the model")} answers and how fast.</div>`;
}

async function viewPlayground() {
  const g = S.gen;
  const info = await GET("/api/v1/integrations");
  if (!current(g)) return;
  const aliases = (info.aliases || []).filter(a => a.status === "serving");
  const state = S.playground || (S.playground = { compare: false, columns: [{ alias: "", turns: [] }, { alias: "", turns: [] }], system: "", temperature: "", max_tokens: "1024" });
  state.columns.forEach((c, i) => { if (!aliases.some(a => a.alias === c.alias)) c.alias = (aliases[i] || aliases[0])?.alias || ""; });
  const base = (S.client && S.clientStatus?.endpoint?.base_url) || info.gateway?.suggested_base_url || "";
  const head = `<div class="view-head"><div><p class="eyebrow">Try a model</p><h1>Playground</h1><p>Chat with what is being served, as an app would: streamed through the gateway, with time to first token and tokens per second.</p></div></div>`;
  if (!aliases.length) {
    render(g, `<div class="view">${head}${empty("Nothing is being served", "Switch to a profile first — the Playground talks to the models that are running.")}</div>`);
    return;
  }
  const options = (sel, rows = aliases) => rows.map(a => `<option value="${esc(a.alias)}" ${a.alias === sel ? "selected" : ""}>${esc(a.alias)} · ${esc(a.profile || "")}</option>`).join("");
  const first = aliases.find(a => a.alias === state.columns[0].alias);
  if (first?.media) return viewPlaygroundMedia(g, first, aliases, base, options, (alias) => { state.columns[0] = { alias, turns: [] }; });
  if (aliases.find(a => a.alias === state.columns[1].alias)?.media) state.columns[1] = { alias: first.alias, turns: [] };      // chat only, side by side
  const cols = state.compare ? state.columns : state.columns.slice(0, 1);
  if (!render(g, `<div class="view">${head}
    <div class="card"><div class="form pg-form">
      ${cols.map((c, i) => `<label class="field"><span>${state.compare ? (i ? "Right" : "Left") : "Model"}</span><select data-col="${i}" class="pg-alias">${options(c.alias, i ? aliases.filter(a => !a.media) : aliases)}</select></label>`).join("")}
      <label class="field"><span>Temperature</span><input id="pg-temp" inputmode="decimal" placeholder="the profile's" value="${esc(state.temperature)}"/></label>
      <label class="field"><span>Max tokens</span><input id="pg-max" inputmode="numeric" value="${esc(state.max_tokens)}"/></label>
    </div>
    <label class="check" style="margin-top:8px"><input type="checkbox" id="pg-compare" ${state.compare ? "checked" : ""} ${aliases.length < 2 && !state.compare ? "" : ""}/> Two side by side (the same question to both)</label>
    <details style="margin-top:8px" ${state.system ? "open" : ""}><summary>System prompt</summary><textarea id="pg-system" rows="3" spellcheck="false">${esc(state.system)}</textarea></details></div>
    <div class="grid ${state.compare ? "cols-2" : ""} pg-cols">${cols.map((c, i) => `<div class="card pg-col"><div class="card-head"><h2 class="mono">${esc(c.alias)}</h2><div class="row"><button class="btn sm ghost" data-act="pg-curl" data-col="${i}">Copy as curl</button><button class="btn sm ghost" data-act="pg-clear" data-col="${i}">Clear</button></div></div><div class="pg-log" id="pg-log-${i}">${playgroundTurns(c)}</div></div>`).join("")}</div>
    <div class="card pg-input"><textarea id="pg-msg" rows="3" placeholder="Message — Ctrl+Enter sends"></textarea>
      <div class="row between"><div class="row"><button class="btn sm ghost" data-act="pg-export" data-format="md" ${cols.some(c => c.turns.length) ? "" : "disabled"}>Export Markdown</button><button class="btn sm ghost" data-act="pg-export" data-format="json" ${cols.some(c => c.turns.length) ? "" : "disabled"}>JSON</button></div>
        <div class="row"><button class="btn" data-act="pg-stop" disabled>Stop</button><button class="btn primary" data-act="pg-send">Send</button></div></div></div>
  </div>`)) return;

  const remember = () => {
    state.temperature = $("#pg-temp").value.trim(); state.max_tokens = $("#pg-max").value.trim(); state.system = $("#pg-system").value;
  };
  $$(".pg-alias").forEach(el => { el.onchange = () => { state.columns[+el.dataset.col].alias = el.value; state.columns[+el.dataset.col].turns = []; remember(); viewPlayground(); }; });
  $("#pg-compare").onchange = (e) => { state.compare = e.target.checked; remember(); viewPlayground(); };
  $("#pg-msg").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('[data-act="pg-send"]').click(); } };
  let running = null;
  const messagesFor = (c) => {
    const sys = $("#pg-system").value.trim();
    return [...(sys ? [{ role: "system", content: sys }] : []), ...c.turns.filter(t => !t.error).map(t => ({ role: t.role, content: t.content }))];
  };
  onAct({
    "pg-send": async () => {
      const text = $("#pg-msg").value.trim();
      if (!text || running) return;
      remember();
      const params = { temperature: state.temperature, max_tokens: state.max_tokens };
      running = new AbortController();
      $('[data-act="pg-stop"]').disabled = false; $('[data-act="pg-send"]').disabled = true;
      $("#pg-msg").value = "";
      await Promise.all(cols.map(async (c, i) => {
        c.turns.push({ role: "user", content: text });
        const body = playgroundRequest(c.alias, messagesFor(c), params);
        const turn = { role: "assistant", content: "", reasoning: "" };
        c.turns.push(turn);
        const log = () => { const el = $(`#pg-log-${i}`); if (el && current(g)) { el.innerHTML = playgroundTurns(c); el.scrollTop = el.scrollHeight; } };
        log();
        try {
          const res = await streamChat(body, (t, r) => { turn.content = t; turn.reasoning = r; log(); }, running.signal);
          Object.assign(turn, { content: res.text, reasoning: res.reasoning, stats: res.stats });
        } catch (e) {
          turn.error = e.name === "AbortError" ? "stopped" : e.message;
        }
        log();
      }));
      running = null;
      if (current(g)) { $('[data-act="pg-stop"]').disabled = true; $('[data-act="pg-send"]').disabled = false; $$('[data-act="pg-export"]').forEach(b => { b.disabled = false; }); $("#pg-msg").focus(); }
    },
    "pg-stop": () => { if (running) running.abort(); },
    "pg-export": (el) => {
      remember();
      const when = new Date(), stamp = when.toISOString().slice(0, 16).replace(/[-:T]/g, "");
      const md = el.dataset.format === "md";
      downloadIntegrationFile({ name: `twinspark-playground-${stamp}.${md ? "md" : "json"}`,
        content: md ? playgroundMarkdown(state, cols, when) : playgroundJson(state, cols, when) });
    },
    "pg-clear": (el) => { state.columns[+el.dataset.col].turns = []; viewPlayground(); },
    "pg-curl": async (el) => {
      const c = cols[+el.dataset.col];
      remember();
      const last = [...c.turns].reverse().find(t => t.role === "user");
      const body = playgroundRequest(c.alias, [...messagesFor(c).filter(m => m.role === "system"), { role: "user", content: last?.content || "Hello!" }], { temperature: state.temperature, max_tokens: state.max_tokens });
      const text = playgroundCurl(base, body);
      try { await navigator.clipboard.writeText(text); toast("curl command copied — set TWINSPARK_API_KEY to an app key (Keys & usage)", "good"); }
      catch (_) { await modal({ title: "The request as curl", wide: true, body: codeBlock(text) }); }
    },
  });
}
