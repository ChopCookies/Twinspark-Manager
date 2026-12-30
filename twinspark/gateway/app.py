"""ASGI app for the stable gateway (spec §15, §43)."""

from __future__ import annotations

import json
import re
import secrets
import time

import anyio
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import multipart
from .gateway import Gateway, RouteState

# Endpoints forwarded to vLLM. /v1/models is answered by the gateway itself.
_FORWARDED = {"chat/completions", "completions", "embeddings", "responses", "rerank",
              "score", "tokenize", "detokenize", "classify", "pooling"}
# Endpoints of the other models (engine vllm-omni) and what they make. Making a clip takes minutes, so
# POST /v1/videos answers at once with a job; the clip is asked for and fetched under /v1/videos/{id}.
_MEDIA = {"images/generations": "image", "images/edits": "image", "videos": "video", "audio/speech": "audio"}
_MULTIPART = {"images/edits", "videos"}
_MADE = {"image": "pictures", "video": "video", "audio": "speech"}
_ASK_AT = {"image": "/v1/images/generations or /v1/images/edits", "video": "/v1/videos", "audio": "/v1/audio/speech"}
# Fields that make the engine open a file or fetch another model by path or name: a client has no say in that.
_REFUSED_FIELDS = ("lora", "frame_interpolation_model_path")
_SAMPLE_FIELDS = ("ref_audio", "ref_audio_2")
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
_HOP_BY_HOP = {"content-length", "transfer-encoding", "connection", "keep-alive",
               "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade"}
# Only failures before sending a request may move a POST to another replica.
# A read/write failure can mean the first backend already accepted an agent turn.
_RETRYABLE_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
# An explicit unavailable reply rejects the turn. Gateway timeout/error replies
# (502/504) may follow an accepted turn and therefore must not be replayed.
_FAILOVER_STATUS = {503}


# A request body is parsed in the controller process (which also serves the GUI), so it is bounded.
# 32 MiB holds a prompt of about a million tokens or a few inline images.
MAX_REQUEST_BYTES = 32 * 1024 ** 2


async def _read_bounded(request: Request, limit: int) -> bytes | None:
    """The request body, or None when it is (or turns out to be) larger than ``limit``."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        return None
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


class _ResponseLimitExceeded(httpx.ReadError):
    """The in-process compatibility proxy exceeded its upstream byte budget."""


def _error(status: int, message: str, code: str, headers: dict | None = None, **extra) -> JSONResponse:
    body = {"error": {"message": message, "type": code, "code": code, **extra}}
    return JSONResponse(body, status_code=status, headers=headers)


_SESSION_HEADERS = ("session-id", "x-session-id", "x-twinspark-session")
_TAIL = 16 * 1024
_PROMPT_RE = re.compile(rb'"prompt_tokens"\s*:\s*(\d+)')
_COMPLETION_RE = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')


def _wrong_kind(st: RouteState, kind: str | None) -> JSONResponse:
    """The alias has a model that cannot do what was asked: say what it does and where to ask instead."""
    if st.media is None:
        does = "answers with text; it does not make " + _MADE[kind or "image"]
    else:
        does = f"makes {_MADE[st.media]}: use {_ASK_AT[st.media]}"
    return _error(400, f"{st.alias!r} {does}", "wrong_model_kind", param="model")


def _refused_field(body: dict, given: set[str]) -> str | None:
    """The first field of a media request that would make the engine open a file or an address of the client's
    choice. A voice sample may come along in the request itself (``data:``), never as a path or a URL."""
    for f in _REFUSED_FIELDS:
        if f in given:
            return f
    for f in _SAMPLE_FIELDS:
        v = body.get(f)
        if v is not None and not all(isinstance(x, str) and x.startswith("data:")
                                     for x in (v if isinstance(v, list) else [v])):
            return f
    return None


def _wants_prose(body: dict) -> bool:
    """A sentence is an acceptable answer: a request for JSON would fail on it in a confusing way."""
    fmt = body.get("response_format")
    return not isinstance(fmt, dict) or fmt.get("type") in (None, "text")


def _busy_chat(alias: str, body: dict, text: str) -> Response:
    """"Try again later" as an ordinary chat answer, for the keys of apps people talk to. An agent must not get
    this: it would take the sentence for the model's work and go on with it (keys answer 503 by default)."""
    base = {"id": "chatcmpl-busy-" + secrets.token_hex(8), "created": int(time.time()), "model": alias}
    headers = {"X-TwinSpark-Busy": "1"}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not body.get("stream"):
        return JSONResponse({**base, "object": "chat.completion", "usage": usage, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}, headers=headers)
    chunk = {**base, "object": "chat.completion.chunk"}
    events = [{**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                                     "finish_reason": None}]},
              {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    options = body.get("stream_options")
    if isinstance(options, dict) and options.get("include_usage"):
        events.append({**chunk, "choices": [], "usage": usage})
    sse = "".join(f"data: {json.dumps(e, separators=(',', ':'))}\n\n" for e in events) + "data: [DONE]\n\n"
    return Response(sse, media_type="text/event-stream", headers={**headers, "Cache-Control": "no-cache"})


def _usage(tail: bytes, events: int) -> tuple[int, int, bool]:
    """Tokens of one response from its ``usage`` (a JSON body, or the last chunk of a stream that asked for
    ``stream_options.include_usage``); otherwise the number of streamed events, marked estimated."""
    p, c = _PROMPT_RE.findall(tail), _COMPLETION_RE.findall(tail)
    if c:
        return (int(p[-1]) if p else 0), int(c[-1]), False
    return 0, max(0, events - 1), True             # the last event is [DONE]


def _affinity_key(request: Request, body: dict) -> str | None:
    """A session key: the same session goes to the same replica, whose prefix cache has its history."""
    for h in _SESSION_HEADERS:
        v = request.headers.get(h)
        if v:
            return v[:256]
    v = body.get("prompt_cache_key")
    return v[:256] if isinstance(v, str) and v else None


def _model_entry(st: RouteState) -> dict:
    entry = {"id": st.alias, "object": "model", "owned_by": "twinspark",
             "root": st.served_model, "twinspark": st.to_payload()}
    if st.max_model_len:
        entry["max_model_len"] = st.max_model_len
    if st.media:
        entry["type"] = st.media
    return entry


def build_gateway_app(gateway: Gateway, *, max_response_bytes: int | None = None,
                      max_request_bytes: int = MAX_REQUEST_BYTES) -> Starlette:
    # Probes use a cap before their in-process ASGI transport can buffer a body.
    # Ordinary inference traffic keeps its existing streaming behavior.
    if max_response_bytes is not None and (isinstance(max_response_bytes, bool)
                                           or not isinstance(max_response_bytes, int) or max_response_bytes < 1):
        raise ValueError("max_response_bytes must be a positive integer or None")
    async def list_models(request: Request):
        key = gateway.authenticate(request.headers.get("authorization"))
        if key is None:
            return _error(401, "invalid api key", "invalid_api_key")
        return JSONResponse({
            "object": "list",
            "data": [_model_entry(st) for st in [r for r in gateway.routes.values() if r.backends or r.draining]
                     + gateway.absent_chat() if gateway.allows(key, st.alias)],
        })

    async def get_model(request: Request):
        key = gateway.authenticate(request.headers.get("authorization"))
        if key is None:
            return _error(401, "invalid api key", "invalid_api_key")
        name = request.path_params["model"]
        st = gateway.resolve(name)
        if st is None or not (st.backends or st.draining):
            st = next((r for r in gateway.absent_chat() if r.alias == name), None)
        if st is None or not gateway.allows(key, st.alias):
            return _error(404, "unknown model", "model_not_found")
        return JSONResponse(_model_entry(st))

    async def status(request: Request):
        key = gateway.authenticate(request.headers.get("authorization"))
        if key is None:
            return _error(401, "invalid api key", "invalid_api_key")
        # a key limited to some aliases sees only those
        return JSONResponse({"routes": [
            {k: v for k, v in st.to_payload().items() if k not in ("last_error",)}
            for st in gateway.routes.values() if gateway.allows(key, st.alias)]})

    async def health(request: Request):
        serving = any(st.status == "serving" for st in gateway.routes.values())
        return JSONResponse({"status": "ok" if serving else "unavailable"},
                            status_code=200 if serving else 503)

    async def forward(request: Request):
        path = request.path_params["path"]
        kind = _MEDIA.get(path)
        if path not in _FORWARDED and kind is None:
            return _error(404, f"unsupported endpoint /v1/{path}", "not_found")
        key = gateway.authenticate(request.headers.get("authorization"))
        if key is None:
            return _error(401, "invalid api key", "invalid_api_key")
        raw = await _read_bounded(request, max_request_bytes)
        if raw is None:
            return _error(413, f"request body larger than {max_request_bytes // 1024 ** 2} MiB",
                          "invalid_request_error")
        parts: list[multipart.Part] = []
        body: dict = {}
        if path in _MULTIPART:
            try:
                parts = multipart.parse(request.headers.get("content-type", ""), raw)
                model = multipart.field(parts, "model")
            except multipart.MultipartError as exc:
                return _error(400, str(exc), "invalid_request_error")
            given = {p.name for p in parts}
        else:
            try:
                body = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                return _error(400, "request body must be JSON", "invalid_request_error")
            if not isinstance(body, dict):
                return _error(400, "request body must be a JSON object", "invalid_request_error")
            model = body.get("model")
            given = {k for k, v in body.items() if v is not None}
        if kind and (refused := _refused_field(body, given)):
            return _error(400, f"{refused!r} is not accepted through the gateway"
                          + (" as a path or an address: send the sample itself as data:audio/…;base64,…"
                             if refused in _SAMPLE_FIELDS else ""), "invalid_request_error", param=refused)
        if model is not None and (not isinstance(model, str) or not model.strip()):
            return _error(400, "model must be a non-empty string", "invalid_request_error", param="model")

        if kind and model is None:
            # "default" is the chat model's name: without one, the model that makes this is meant
            st = next(iter(gateway.media_routes(kind, key)), None) or next(
                (r for a, k in sorted(gateway.known.items())
                 if k == kind and gateway.allows(key, a) and (r := gateway.absent(a)) is not None), None)
            if st is None:
                return _error(404, f"no model that makes {_MADE[kind]} is running", "model_not_found")
        else:
            st = gateway.resolve(model) or gateway.absent(model or "default")
        if st is None:
            return _error(404, f"unknown model/alias: {str(model)[:120]!r}", "model_not_found")
        if not gateway.allows(key, st.alias):
            return _error(403, f"this key may not use {st.alias!r}", "permission_denied")
        target, served, backend_base_headers, fallback = st, st.served_model, gateway.backend_headers(st), None
        if not st.backends and gateway.known.get(st.alias, kind) != kind:
            return _wrong_kind(RouteState(st.alias, media=gateway.known[st.alias]), kind)
        if st.draining or not st.backends or st.down_reason:
            fb = gateway.fallback_for(st.alias, kind)
            if fb is None:
                why = gateway.why_unavailable(st)
                if key.get("busy_reply") == "message" and path == "chat/completions" and _wants_prose(body):
                    if st.down_reason:           # the reason names addresses and containers: not for a chat
                        why = f"{st.alias!r} is not working right now"
                    return _busy_chat(st.alias, body, gateway.settings.get("busy_message") or
                                      why + ". Please try again later.")
                return _error(503, why + ". Try again later.", "twinspark_unavailable",
                              headers={"Retry-After": str(st.retry_after)}, state=st.to_payload())
            # answered elsewhere while this alias is away: the drain does not wait for these requests
            target, served, backend_base_headers, fallback = fb
        elif st.media != kind:
            return _wrong_kind(st, kind)

        if path in _MULTIPART:
            content_type, payload = multipart.build(multipart.with_field(parts, "model", served or ""))
            backend_base_headers = {**backend_base_headers, "content-type": content_type}
        else:
            body["model"] = served
            payload = json.dumps(body, separators=(",", ":")).encode()
        parts, raw = [], b""                     # an uploaded clip is not held twice while the engine works
        tok = target.acquire()
        upstream = None
        backend = None
        last_exc: Exception | None = None
        try:
            candidates = gateway.order(target, _affinity_key(request, body))
            for i, backend in enumerate(candidates):
                backend_headers = dict(backend_base_headers)
                if max_response_bytes is not None:
                    backend_headers["Accept-Encoding"] = "identity"
                req = gateway._client.build_request(
                    "POST", f"{backend}/v1/{path}", content=payload, headers=backend_headers)
                try:
                    resp = await gateway._client.send(req, stream=True)
                except _RETRYABLE_CONNECT_ERRORS as exc:
                    target.backend_failed(backend)
                    last_exc = exc
                except httpx.HTTPError as exc:
                    # Do not replay potentially accepted inference/tool requests.
                    last_exc = exc
                    break
                else:
                    if resp.status_code in _FAILOVER_STATUS and i + 1 < len(candidates):
                        target.backend_failed(backend)
                        try:
                            with anyio.CancelScope(shield=True):
                                await resp.aclose()
                        except httpx.HTTPError:
                            pass
                        continue
                    upstream = resp
                    break
        except BaseException:
            # Cancellation before upstream headers must not block future drains.
            target.release(tok)
            raise
        extra = {"X-TwinSpark-Fallback": fallback} if fallback else {}
        if upstream is None:
            target.errors += 1
            target.last_error = f"backend request failed: {type(last_exc).__name__}"
            target.release(tok)
            status_code = 504 if isinstance(last_exc, httpx.TimeoutException) else 502
            return _error(status_code, target.last_error, "backend_error", headers=extra or None)
        target.backend_started(backend)
        if upstream.status_code >= 500:
            target.errors += 1
            target.last_error = f"backend returned {upstream.status_code}"
            target.backend_failed(backend)

        released = False
        tail = bytearray()                      # the end of the response: where the usage numbers are
        events = 0                              # SSE data events: the estimate when no usage is reported

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                target.backend_done(backend)
                target.release(tok)
                prompt, completion, estimated = (0, 0, False) if kind else _usage(bytes(tail), events)
                gateway.record_usage(key.get("id") or "?", st.alias, prompt, completion, estimated)

        if (max_response_bytes is not None
                and upstream.headers.get("content-encoding", "identity").lower() != "identity"):
            # A compressed wire-byte cap does not bound decompressed ASGI bodies.
            try:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
            except httpx.HTTPError:
                pass
            finally:
                release()
            return _error(502, "compatibility checks require uncompressed upstream responses", "backend_error")

        connection_headers = {h.strip().lower() for h in upstream.headers.get("connection", "").split(",")}
        skip_headers = _HOP_BY_HOP | connection_headers
        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in skip_headers}
        headers.update(extra)

        async def body_iter():
            # the in-flight counter only drops once the client got the last byte,
            # the client went away, or the backend stream broke — exactly once
            nonlocal events
            total = 0
            try:
                async for chunk in upstream.aiter_raw():
                    total += len(chunk)
                    if max_response_bytes is not None and total > max_response_bytes:
                        raise _ResponseLimitExceeded("backend response exceeded the compatibility check size limit")
                    events += chunk.count(b"data: ")
                    tail.extend(chunk)
                    if len(tail) > _TAIL:
                        del tail[:-_TAIL]
                    yield chunk
            except httpx.CloseError as exc:
                # httpx also closes after the last byte; a cleanup error does
                # not invalidate a response that was already fully delivered.
                target.errors += 1
                target.last_error = f"stream close failed: {type(exc).__name__}"
            except httpx.HTTPError as exc:
                target.errors += 1
                target.last_error = f"stream interrupted: {type(exc).__name__}"
                # Headers have already been sent; abort the response instead of
                # presenting incomplete tool arguments as a successful stream.
                raise
            finally:
                try:
                    # Starlette cancels its stream task when the caller disconnects.
                    # Shield cleanup so the backend connection is released as well.
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()
                except httpx.HTTPError as exc:
                    target.errors += 1
                    target.last_error = f"stream close failed: {type(exc).__name__}"
                finally:
                    release()

        is_sse = headers.get("content-type", "").lower().startswith("text/event-stream")
        if max_response_bytes is not None and not is_sse:
            # JSON/errors must be bounded before sending response headers. Reading
            # incrementally avoids the unbounded Response.aread() path.
            data = bytearray()
            try:
                async for chunk in body_iter():
                    data.extend(chunk)
            except _ResponseLimitExceeded:
                return _error(502, "backend response exceeded the compatibility check size limit",
                              "backend_response_too_large")
            except httpx.HTTPError:
                return _error(502, "backend response transfer failed", "backend_error")
            return Response(bytes(data), status_code=upstream.status_code, headers=headers)

        return StreamingResponse(body_iter(), status_code=upstream.status_code, headers=headers)

    async def video(request: Request):
        """A video job: its state, its clip (``/content``), or delete it.

        Job numbers are the engine's own, so nothing is remembered here: every video model the key may use is
        asked, and the one that knows the job answers. Also while a switch drains the alias, because a client
        still wants the clip it is waiting for."""
        key = gateway.authenticate(request.headers.get("authorization"))
        if key is None:
            return _error(401, "invalid api key", "invalid_api_key")
        job, part = request.path_params["job"], request.path_params.get("part")
        if not _VIDEO_ID.fullmatch(job) or part not in (None, "content") or (part and request.method != "GET"):
            return _error(404, "video not found", "not_found")
        failure, path = None, f"/v1/videos/{job}" + ("/content" if part else "")
        for st in gateway.media_routes("video", key):
            for backend in list(st.backends):
                tok = st.acquire()
                st.requests -= 1                 # asking for a clip is not another request to the model
                try:
                    answer = await _relay(st, tok, backend, request.method, path)
                except httpx.HTTPError as exc:
                    failure = exc
                    continue
                if answer is not None:
                    return answer
        if failure is not None:
            return _error(502, f"backend request failed: {type(failure).__name__}", "backend_error")
        return _error(404, "video not found: it was made by a model that is no longer running, or it was deleted",
                      "not_found")

    async def voices(request: Request):
        """The voices of the speech model: of ``?model=``, else of the one the key may use."""
        key = gateway.authenticate(request.headers.get("authorization"))
        if key is None:
            return _error(401, "invalid api key", "invalid_api_key")
        wanted, failure = request.query_params.get("model"), None
        for st in gateway.media_routes("audio", key):
            for backend in list(st.backends) if wanted in (None, "", st.alias) else ():
                tok = st.acquire()
                st.requests -= 1                 # not a request to the model either
                try:
                    answer = await _relay(st, tok, backend, "GET", "/v1/audio/voices")
                except httpx.HTTPError as exc:
                    failure = exc
                    continue
                if answer is not None:
                    return answer
        if failure is not None:
            return _error(502, f"backend request failed: {type(failure).__name__}", "backend_error")
        return _error(404, "no model that makes speech is running", "model_not_found")

    async def _relay(st: RouteState, tok: int, backend: str, method: str, path: str) -> Response | None:
        """One request to one backend, streamed back; None when it answers 404 for a job it does not know."""
        upstream = None
        try:
            headers = {k: v for k, v in gateway.backend_headers(st).items() if k != "content-type"}
            upstream = await gateway._client.send(
                gateway._client.build_request(method, backend + path, headers=headers), stream=True)
            if upstream.status_code == 404:
                body = await upstream.aread()
                st.release(tok)
                # the engine also says 404 for a clip that is not finished: that is an answer
                return Response(body, 404, media_type="application/json") if b"in-progress" in body else None
        except BaseException:
            if upstream is not None:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
            st.release(tok)
            raise
        keep = {k: v for k, v in upstream.headers.items() if k.lower() in ("content-type", "content-disposition",
                                                                          "content-length", "content-encoding")}

        async def chunks():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                st.release(tok)

        return StreamingResponse(chunks(), status_code=upstream.status_code, headers=keep)

    return Starlette(routes=[
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/v1/models/{model:path}", get_model, methods=["GET"]),
        Route("/v1/videos/{job}", video, methods=["GET", "DELETE"]),
        Route("/v1/videos/{job}/{part}", video, methods=["GET"]),
        Route("/v1/audio/voices", voices, methods=["GET"]),
        Route("/v1/{path:path}", forward, methods=["POST"]),
        Route("/twinspark/status", status, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
    ])
