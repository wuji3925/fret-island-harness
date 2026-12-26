import asyncio
import json
import sys

import pytest

from fretisland.fixture import demo
from fretisland.session import start

pytest.importorskip("mcp")


@pytest.mark.parametrize("audio", [False, True])
def test_stdio(tmp_path, audio):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    demo(tmp_path / "fixture")
    root = tmp_path / "run"
    start(tmp_path / "fixture/rhythm.wav", root, bpm=120)

    async def exercise():
        args = ["-m", "fretisland", "mcp", str(root)]
        if audio:
            args.append("--include-audio")
        server = StdioServerParameters(command=sys.executable, args=args)
        async with stdio_client(server) as (receive, send), ClientSession(receive, send) as client:
            await client.initialize()
            tools = await client.list_tools()
            assert {t.name for t in tools.tools} == {"overview", "inspect_bar", "propose"}
            summary = await client.call_tool("overview", {})
            assert not summary.isError
            result = await client.call_tool("inspect_bar", {"bar": 1})
            assert not result.isError
            assert [c.type for c in result.content] == ["text", "image"] + (
                ["audio"] if audio else []
            )
            data = json.loads(result.content[0].text)
            patch = {"binding": data["binding"], "bar": 1, "edits": [{"id": "e00001", "pick": "B"}]}
            staged = await client.call_tool("propose", patch)
            assert not staged.isError
            assert not (root / "history.json").exists()
            assert len(list((root / "proposals").glob("*.json"))) == 1
            patch["edits"][0]["id"] = "../other"
            assert (await client.call_tool("propose", patch)).isError

    asyncio.run(asyncio.wait_for(exercise(), timeout=45))
