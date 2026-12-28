"""``multipart/form-data`` bodies of the image and video endpoints: read, checked, written anew.

The gateway has to know which model a request names and to put the served name in its place. It never edits the
bytes a client sent: the body is taken apart, and a new one is written from the parts. What the engine reads is
therefore exactly what was checked here, however a client spelled its headers.

Pictures and clips are not decoded; a part's content passes through untouched. No dependency: the gateway's
process stays small.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from typing import Optional

MAX_PARTS = 200
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,80}(\[\])?")
_TYPE = re.compile(r"[A-Za-z0-9!#$&^_.+-]{1,80}/[A-Za-z0-9!#$&^_.+-]{1,80}")
_BOUNDARY = re.compile(r"""boundary=(?:"([^"\r\n]{1,200})"|([^\s;,"]{1,200}))""", re.IGNORECASE)
_DISPOSITION = re.compile(rb"content-disposition\s*:\s*form-data\s*(;.*)?", re.IGNORECASE | re.DOTALL)
_PARAM = re.compile(rb';\s*([A-Za-z0-9_*-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s;"]+))\s*')


class MultipartError(ValueError):
    """The body is not a form this gateway forwards; the message is for the client."""


@dataclass
class Part:
    name: str
    data: bytes
    filename: Optional[str] = None
    content_type: Optional[str] = None

    def text(self) -> str:
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError:
            raise MultipartError(f"field {self.name!r} is not text") from None


def _params(rest: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    pos = 0
    while pos < len(rest):
        m = _PARAM.match(rest, pos)
        if m is None:
            if rest[pos:].strip():
                raise MultipartError("malformed Content-Disposition")
            break
        key = m.group(1).decode("ascii").lower()
        if key in out:
            raise MultipartError("malformed Content-Disposition")
        raw = re.sub(rb"\\(.)", rb"\1", m.group(2)) if m.group(2) is not None else m.group(3)
        out[key] = raw.decode("utf-8", "replace")
        pos = m.end()
    return out


def parse(content_type: str, body: bytes) -> list[Part]:
    """The parts of a form. Raises :class:`MultipartError` for anything that is not one, plainly."""
    m = _BOUNDARY.search(content_type or "")
    if not (content_type or "").lower().lstrip().startswith("multipart/form-data") or m is None:
        raise MultipartError("this endpoint takes multipart/form-data")
    mark = b"--" + (m.group(1) or m.group(2)).encode("latin-1", "replace")
    # every delimiter follows a line break; the first one may start the body
    chunks = (b"\r\n" + body).split(b"\r\n" + mark)
    if len(chunks) < 2:
        raise MultipartError("the form has no parts")
    if len(chunks) - 2 > MAX_PARTS:
        raise MultipartError(f"the form has more than {MAX_PARTS} parts")
    parts: list[Part] = []
    for chunk in chunks[1:]:
        if chunk.startswith(b"--"):
            return parts
        line, sep, rest = chunk.partition(b"\r\n")
        if not sep or line.strip(b" \t"):
            raise MultipartError("malformed form boundary")
        head, sep, data = (b"\r\n" + rest).partition(b"\r\n\r\n")
        if not sep:
            raise MultipartError("a form part has no header end")
        disposition, kind = None, None
        for header in head.split(b"\r\n"):
            low = header.lower()
            if low.startswith(b"content-disposition"):
                if disposition is not None or (d := _DISPOSITION.fullmatch(header)) is None:
                    raise MultipartError("malformed Content-Disposition")
                disposition = _params(d.group(1) or b"")
            elif low.startswith(b"content-type"):
                kind = header.partition(b":")[2].split(b";")[0].strip().decode("latin-1")
            elif low.startswith(b"content-transfer-encoding") and \
                    header.partition(b":")[2].strip().lower() not in (b"binary", b"8bit", b"7bit"):
                raise MultipartError("encoded form parts are not supported")
        name = (disposition or {}).get("name", "")
        if not _NAME.fullmatch(name) or "name*" in (disposition or {}):
            raise MultipartError("a form part has no usable name")
        filename = (disposition or {}).get("filename")
        if filename is None and "filename*" in (disposition or {}):
            filename = "file"
        parts.append(Part(name, data, filename, kind if kind and _TYPE.fullmatch(kind) else None))
    raise MultipartError("the form ends early")


def build(parts: list[Part]) -> tuple[str, bytes]:
    """``(content type, body)`` of a new form with these parts."""
    boundary = "twinspark-" + secrets.token_hex(16)
    while any(boundary.encode() in p.data for p in parts):      # practically never; cheap to be sure
        boundary = "twinspark-" + secrets.token_hex(16)
    out = bytearray()
    for p in parts:
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{p.name}"'.encode()
        if p.filename is not None:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", p.filename)[-100:] or "file"
            out += f'; filename="{safe}"\r\nContent-Type: {p.content_type or "application/octet-stream"}'.encode()
        out += b"\r\n\r\n" + p.data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", bytes(out)


def field(parts: list[Part], name: str) -> Optional[str]:
    """The text of the one field ``name``; None without it. Twice is refused: which one counts is undefined."""
    found = [p for p in parts if p.name == name]
    if len(found) > 1:
        raise MultipartError(f"the form names {name!r} more than once")
    return found[0].text() if found and found[0].filename is None else None


def with_field(parts: list[Part], name: str, value: str) -> list[Part]:
    return [p for p in parts if p.name != name] + [Part(name, value.encode())]
