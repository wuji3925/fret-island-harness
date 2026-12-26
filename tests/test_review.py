import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

import pytest
import soundfile as sf
from PIL import Image

from fretisland.cli import parser, run
from fretisland.evidence import packet
from fretisland.fixture import demo
from fretisland.providers import call, payload
from fretisland.session import accept, binding, load, save, start, state


@pytest.fixture
def take(tmp_path):
    demo(tmp_path / "in")
    root = tmp_path / "test"
    start(tmp_path / "in/lead.wav", root, rhythm=tmp_path / "in/rhythm.wav", bpm=120)
    return root


def patch(root, bar=1, pick="B"):
    session, history, score = state(root)
    event = next(e for e in score["events"] if e["bar"] == bar and e["uncertain"])
    return {
        "bar": bar,
        "binding": binding(session, score, bar),
        "edits": [{"id": event["id"], "pick": pick}],
    }


def command(*args):
    run(parser().parse_args(list(map(str, args))))


def test_frozen_clock_and_replay(take):
    old = state(take)[2]
    change = patch(take)
    dest = take / "proposal.json"
    save(dest, change)
    command("check", take, dest)
    assert not (take / "history.json").exists()
    command("apply", take, dest)
    session, hist, after = state(take)
    assert after != old
    assert [e["ms"] for e in after["events"]] == [e["ms"] for e in old["events"]]
    assert after == load(take / "score.json")
    with pytest.raises(ValueError, match="Stale"):
        command("apply", take, dest)
    command("undo", take)
    assert state(take)[2] == old


@pytest.mark.parametrize(
    "change",
    ["unknown", "locked", "repeat", "outside", "type", "id", "pick", "path", "wrong_binding"],
)
def test_reject(take, change):
    req = patch(take)
    edit = req["edits"][0]
    if change == "unknown":
        edit["id"] = "e99999"
    elif change == "locked":
        edit["id"] = "e00002"
    elif change == "repeat":
        req["edits"].append(edit)
    elif change == "outside":
        edit["id"] = patch(take, 2)["edits"][0]["id"]
    elif change == "type":
        req["bar"] = True
    elif change == "id":
        edit["id"] = []
    elif change == "pick":
        edit["pick"] = "F#"
    elif change == "path":
        req["path"] = "../example"
    else:
        req["binding"] = "0" * 64
    session, hist, _ = state(take)
    with pytest.raises(ValueError):
        accept(session, hist, req)


def test_batch_atomicity_and_removal(take):
    files = [take / "a.json", take / "b.json"]
    save(files[0], patch(take))
    save(files[1], patch(take, 2, "X"))
    with pytest.raises(ValueError, match="allow-removal"):
        command("apply", take, *files)
    assert not (take / "history.json").exists()
    command("apply", take, *files, "--allow-removal")
    assert len(state(take)[1]) == 2
    assert any(e["tab"] == [] and e["pick"] == "X" for e in state(take)[2]["events"])


def test_packet_and_privacy(take):
    session, hist, score = state(take)
    data, png, wav = packet(take, session, score, 1)
    assert Image.open(BytesIO(png)).width == 1024
    clip, sr = sf.read(BytesIO(wav))
    assert abs(len(clip) * 1000 / sr - data["clip_ms"][1]) < 1
    assert all(e["ms"] < 2000 for e in data["events"])
    for mode in ["text", "image", "audio", "both"]:
        raw = json.dumps(payload("chat", "local", (data, png, wav), mode))
        assert (base64.b64encode(wav).decode() in raw) == (mode in ("audio", "both"))
        assert (base64.b64encode(png).decode() in raw) == (mode in ("image", "both"))
        assert "lead.wav" not in raw
    with pytest.raises(ValueError):
        payload("messages", "test", (data, png, wav), "audio")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.invalid",
        "http://remote.invalid",
        "http://localhost:80/a?key=hidden",
        "https://user@localhost/a",
    ],
)
def test_remote_off_by_default(url):
    with pytest.raises(ValueError):
        call(None, endpoint=url, model="m")


@pytest.mark.parametrize("protocol", ["chat", "generate", "messages"])
def test_local_server_protocols(take, protocol, monkeypatch):
    proposal = patch(take)
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            hits.append((raw, dict(self.headers)))
            text = json.dumps(proposal)
            answer = {
                "chat": {"choices": [{"message": {"content": text}}]},
                "messages": {"content": [{"text": text}]},
                "generate": {"candidates": [{"content": {"parts": [{"text": text}]}}]},
            }[protocol]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

    monkeypatch.setenv("FRET_API_KEY", "test-only")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.handle_request, daemon=True)
        thread.start()
        command(
            "review",
            take,
            "--bar",
            1,
            "--endpoint",
            f"http://127.0.0.1:{server.server_port}/test",
            "--protocol",
            protocol,
            "--model",
            "test",
        )
        thread.join(5)
    body, headers = hits[0]
    assert proposal["binding"] in json.dumps(body) and "image/png" in json.dumps(body)
    assert any("test-only" in v for v in headers.values())
    assert not (take / "history.json").exists()
    assert load(next((take / "proposals").glob("*.json"))) == proposal


def test_preview_and_label_comparison(take, tmp_path, capsys):
    path = tmp_path / "proposed.json"
    preview = tmp_path / "preview"
    save(path, patch(take))
    original = state(take)[2]
    command(
        "check", take, path, "--preview", preview, "--reference", tmp_path / "in/reference.json"
    )
    output = capsys.readouterr().out
    assert '"before":' in output and '"proposal":' in output
    assert (preview / "review.html").is_file()
    assert load(preview / "score.json") != original
    assert state(take)[2] == original and not (take / "history.json").exists()
    with pytest.raises(FileExistsError):
        command("check", take, path, "--preview", preview)
