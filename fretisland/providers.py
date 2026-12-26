"""Explicit HTTP and in-process adapters. No provider SDK or implicit fallback."""

import json
import os
from base64 import b64encode
from urllib import error, parse, request

from .evidence import GUIDE
from .session import canonical


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def payload(protocol, model, packet, mode):
    data, png, wav = packet
    prompt = GUIDE + "\n" + canonical(data)
    img = b64encode(png).decode("ascii") if mode in ("image", "both") else None
    audio = b64encode(wav).decode("ascii") if mode in ("audio", "both") else None
    if protocol == "chat":
        content = [{"type": "text", "text": prompt}]
        if img:
            content.append(
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}
            )
        if audio:
            content.append({"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}})
        return dict(model=model, messages=[dict(role="user", content=content)])
    if protocol == "generate":
        parts = [{"text": prompt}]
        for mime, value in [("image/png", img), ("audio/wav", audio)]:
            if value:
                parts.append({"inlineData": {"mimeType": mime, "data": value}})
        return dict(
            contents=[dict(role="user", parts=parts)],
            generationConfig=dict(responseMimeType="application/json"),
        )
    if protocol == "messages":
        if audio:
            raise ValueError("The messages adapter supports image or text")
        content = [{"type": "text", "text": prompt}]
        if img:
            content.append(
                dict(type="image", source=dict(type="base64", media_type="image/png", data=img))
            )
        return dict(model=model, max_tokens=2048, messages=[dict(role="user", content=content)])
    raise ValueError("Unknown protocol")


def decode(protocol, raw):
    if protocol == "chat":
        answer = raw["choices"][0]["message"]["content"]
    elif protocol == "generate":
        answer = raw["candidates"][0]["content"]["parts"][0]["text"]
    else:
        answer = raw["content"][0]["text"]
    answer = answer.strip()
    if answer.startswith("```json") and answer.endswith("```"):
        answer = answer[7:-3]
    return json.loads(answer)


def call(packet, *, endpoint, model, protocol="chat", mode="image", allow_remote=False):
    url = parse.urlsplit(endpoint)
    if url.username or url.password or url.query or url.fragment or not url.hostname:
        raise ValueError("Supply a full endpoint without credentials, query or fragment")
    local = url.hostname in {"127.0.0.1", "localhost", "::1"}
    if url.scheme not in {"http", "https"} or (
        not local and (not allow_remote or url.scheme != "https")
    ):
        raise ValueError("Remote review requires HTTPS and --allow-remote")
    key = os.environ.get("FRET_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if protocol == "messages":
        headers["anthropic-version"] = "2023-06-01"
    if key:
        if protocol == "chat":
            headers["Authorization"] = "Bearer " + key
        else:
            headers["x-goog-api-key" if protocol == "generate" else "x-api-key"] = key
    body = canonical(payload(protocol, model, packet, mode)).encode()
    # Never forward a key or a clip to a redirect target. Bypass proxies for loopback.
    handlers = [NoRedirect()]
    if local:
        handlers.append(request.ProxyHandler({}))
    op = request.build_opener(*handlers)
    try:
        with op.open(request.Request(endpoint, data=body, headers=headers), timeout=90) as response:
            reply = response.read(1024 * 1024 + 1)
    except error.HTTPError as exc:
        raise ValueError(f"Model endpoint returned HTTP {exc.code}") from None
    if len(reply) > 1024 * 1024:
        raise ValueError("Response exceeds 1 MiB")
    try:
        return decode(protocol, json.loads(reply))
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        raise ValueError("Expected one JSON patch in the model response") from None
