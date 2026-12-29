r"""Peran host MCP: menerjemahkan tools/list menjadi definisi tool API model, dan tool call model menjadi tools/call.
[dijalankan] SDK mcp 2.4.1, server mcp_server_mini.py lewat stdio, ±3 dtk. Tidak ada model sungguhan: blok tool_use
di bawah ditulis tangan dengan bentuk persis seperti yang dikembalikan Messages API (lihat kartu anthropic.messages.tools).

Yang ditunjukkan:
  1. host memberi awalan nama server ("dunia__") agar tool dari server berbeda tidak bertabrakan;
  2. inputSchema (MCP, camelCase) → input_schema (Anthropic); deskripsi diteruskan apa adanya;
  3. tool call model → pemeriksaan izin host → call_tool ke server yang tepat → hasil dibungkus sebagai tool_result.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = Path(__file__).with_name("mcp_server_mini.py")
AWALAN = "dunia__"
IZIN = {"dunia__cari_fakta"}          # kebijakan host: hanya tool ini yang boleh dijalankan tanpa bertanya


def ke_definisi_api(tool) -> dict:
    """Satu tool MCP → satu definisi tool Anthropic Messages API."""
    return {"name": AWALAN + tool.name, "description": tool.description, "input_schema": tool.input_schema}


async def main() -> None:
    async with Client(StdioServerParameters(command=sys.executable, args=[str(SERVER)])) as client:
        tools = (await client.list_tools()).tools
        definisi = [ke_definisi_api(t) for t in tools]
        print("1) parameter tools untuk API model:")
        print(json.dumps(definisi[0], ensure_ascii=False, indent=1))
        # 2) model (tiruan) menulis tool call; host yang memutuskan
        for blok in ({"type": "tool_use", "id": "toolu_01a", "name": "dunia__cari_fakta",
                      "input": {"nama": "dewi", "atribut": "hewan"}},
                     {"type": "tool_use", "id": "toolu_02a", "name": "dunia__tambah", "input": {"a": 3, "b": 4}}):
            if blok["name"] not in IZIN:
                hasil = {"type": "tool_result", "tool_use_id": blok["id"], "is_error": True,
                         "content": "ditolak host: tool ini butuh persetujuan pengguna"}
            else:
                r = await client.call_tool(blok["name"].removeprefix(AWALAN), blok["input"])
                hasil = {"type": "tool_result", "tool_use_id": blok["id"], "is_error": r.is_error,
                         "content": r.content[0].text}
            print(f"2) {blok['name']}{json.dumps(blok['input'])} -> {json.dumps(hasil, ensure_ascii=False)}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
