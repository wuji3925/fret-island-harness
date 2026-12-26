"""An MCP client gets a single run, no shell and no choice of filesystem paths."""

from base64 import b64encode

from mcp.server.fastmcp import FastMCP
from mcp.types import AudioContent, ImageContent, TextContent

from .evidence import packet
from .session import accept, canonical, digest, save, state


def create(folder, include_audio=False):
    state(folder)
    app = FastMCP(
        "FretIsland",
        instructions=(
            "Call overview, inspect a bar, then propose only supported event choices. "
            "A is the baseline, X is a suppressed attack. Abstain on weak evidence. "
            "Proposals are staged locally for review. Scores remain unchanged."
        ),
    )

    @app.tool()
    def overview() -> dict:
        """Report tempo and bar numbers with unresolved decisions for this take."""
        _, _, score = state(folder)
        return {
            "bpm": score["bpm"],
            "meter": score["meter"],
            "capo": score["capo"],
            "audio_available": include_audio,
            "tracks": list(score["sources"]),
            "unresolved_bars": sorted(
                {e["bar"] for e in score["events"] if e["uncertain"] and not e.get("reviewed")}
            ),
        }

    @app.tool()
    def inspect_bar(bar: int):
        """Get a bar's JSON evidence, pitch spectrogram and optional WAV excerpt.
        Vertical markers are detected attacks. Strength values are heuristic.
        Only events marked editable support a proposal. Times are absolute ms."""
        session, _, score = state(folder)
        data, png, wav = packet(folder, session, score, bar)
        blocks = [
            TextContent(type="text", text=canonical(data)),
            ImageContent(type="image", mimeType="image/png", data=b64encode(png).decode()),
        ]
        if include_audio:
            blocks.append(
                AudioContent(type="audio", mimeType="audio/wav", data=b64encode(wav).decode())
            )
        return blocks

    @app.tool()
    def propose(binding: str, bar: int, edits: list[dict[str, str]]) -> dict:
        """Stage a proposal without changing the score. Copy binding and bar.
        Each edit needs id and pick from the inspected event, e.g. {"id":"e00001","pick":"A"}."""
        session, history, before = state(folder)
        patch = {"binding": binding, "bar": bar, "edits": edits}
        after = accept(session, history, patch)
        decisions = []
        for a, b in zip(before["events"], after["events"], strict=True):
            if a["pick"] != b["pick"]:
                decisions.append({"id": a["id"], "from": a["midi"], "to": b["midi"]})
        if not edits:
            return {"staged": False, "changes": []}
        dest = folder / "proposals"
        if dest.is_symlink():
            raise ValueError("Proposal directory must be local to the run")
        dest.mkdir(exist_ok=True)
        filename = f"{bar:04d}-{digest(patch)[:16]}.json"
        save(dest / filename, patch)
        return {"staged": True, "file": "proposals/" + filename, "changes": decisions}

    return app
