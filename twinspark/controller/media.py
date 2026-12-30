"""What is different about a model that makes pictures, video or speech (engine ``vllm-omni``).

* A clip is a job inside the engine: the request that starts it is answered at once and the engine works on for
  minutes. The gateway's count of running requests does not see that, so a switch asks the engine itself.
* There is no text completion to test with: an image model makes one small picture, a speech model says one
  sentence, a video model has to be listed (its engine already made a short clip of its own while starting).
"""

from __future__ import annotations

import base64
import binascii
import time
from typing import Any, Iterable

import httpx

_WORKING = ("queued", "in_progress")
_PICTURES = (b"\x89PNG", b"\xff\xd8\xff", b"RIFF")


async def running_clips(gateway: Any, aliases: Iterable[str]) -> int:
    """Clips the engines behind ``aliases`` are still making. An engine that does not answer counts as idle:
    it cannot finish anything, and a switch must stay possible."""
    routes = [st for a in set(aliases) if (st := gateway.routes.get(a)) is not None and st.media == "video"]
    backends = {b: st for st in routes for b in st.backends}
    if not backends:
        return 0
    running = 0
    async with httpx.AsyncClient(timeout=5) as client:
        for url, st in backends.items():
            try:
                r = await client.get(f"{url}/v1/videos", params={"limit": 100}, headers=gateway.backend_headers(st))
                jobs = r.json().get("data") if r.status_code == 200 else None
            except (httpx.HTTPError, ValueError, AttributeError):
                continue
            running += sum(1 for j in jobs or [] if isinstance(j, dict) and j.get("status") in _WORKING)
    return running


async def smoke_test(client: httpx.AsyncClient, url: str, model: str, media: str, headers: dict[str, str]) -> str:
    """One check that the started engine does its work; raises with the engine's own words when it does not."""
    if media == "video":
        r = await client.get(f"{url}/v1/models", headers=headers)
        if r.status_code != 200 or model not in r.text:
            raise RuntimeError(f"smoke test on {url}: model {model!r} is not listed by /v1/models")
        return "video model ready (no test clip: one takes minutes)"
    t0 = time.perf_counter()
    if media == "audio":
        return await _say_something(client, url, model, headers, t0)
    r = await client.post(f"{url}/v1/images/generations", headers=headers, timeout=600, json={
        "model": model, "prompt": "a red apple on a white table", "size": "512x512", "n": 1, "seed": 1,
        "num_inference_steps": 4})
    if r.status_code != 200:
        raise RuntimeError(f"smoke test on {url} returned {r.status_code}: {r.text[:300]}")
    try:
        picture = base64.b64decode(r.json()["data"][0]["b64_json"], validate=True)
    except (ValueError, KeyError, IndexError, TypeError, binascii.Error):
        picture = b""
    if not picture.startswith(_PICTURES):
        raise RuntimeError(f"smoke test on {url}: the answer has no picture in it: {r.text[:200]}")
    return f"test picture in {time.perf_counter() - t0:.1f} s"


async def _say_something(client: httpx.AsyncClient, url: str, model: str, headers: dict[str, str], t0: float) -> str:
    ask: dict[str, Any] = {"model": model, "input": "This is a test of the voice.", "response_format": "wav"}
    try:                                         # not every speech model has voices of its own to choose from
        voices = (await client.get(f"{url}/v1/audio/voices", headers=headers)).json()["voices"]
        ask["voice"] = next(v for v in voices if isinstance(v, str))
    except (ValueError, KeyError, TypeError, StopIteration):
        pass
    r = await client.post(f"{url}/v1/audio/speech", headers=headers, timeout=600, json=ask)
    if r.status_code != 200:
        raise RuntimeError(f"smoke test on {url} returned {r.status_code}: {r.text[:300]}")
    if not r.content.startswith(b"RIFF") or len(r.content) < 1024:
        raise RuntimeError(f"smoke test on {url}: the answer has no sound in it ({len(r.content)} bytes)")
    return f"test sentence in {time.perf_counter() - t0:.1f} s"
