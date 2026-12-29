r"""Client MCP mini: menghubungkan host tiruan ke mcp_server_mini.py lewat stdio.  [dijalankan] mcp 2.4.1, ±3 dtk.

Tidak ada model bahasa di skrip ini. Yang terlihat hanya dua pihak protokol: client (bagian dari host) dan server.
Di aplikasi sungguhan, host menerjemahkan hasil list_tools menjadi definisi tool untuk API model, lalu
menerjemahkan tool call model menjadi call_tool di bawah ini, sesudah memeriksa izin.

Client() default mode='auto': mencoba `server/discover` (spesifikasi 2026-07-28) dan mundur ke handshake
`initialize` bila server hanya bicara versi lama. Jalankan:  python mcp_client_mini.py
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = Path(__file__).with_name("mcp_server_mini.py")


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with Client(params) as client:
        print("protocol_version:", client.protocol_version)
        print("server_info:", client.server_info)
        for t in (await client.list_tools()).tools:          # field snake_case di SDK 2.x: input_schema
            print("tool:", t.name, "| input_schema:", json.dumps(t.input_schema, ensure_ascii=False))
        r1 = await client.call_tool("cari_fakta", {"nama": "dewi", "atribut": "hewan"})
        print("call cari_fakta(dewi, hewan) -> is_error:", r1.is_error, "| content:", r1.content[0].text,
              "| structured:", r1.structured_content)
        r2 = await client.call_tool("cari_fakta", {"nama": "rina", "atribut": "hewan"})
        print("call cari_fakta(rina, hewan) -> is_error:", r2.is_error, "| content:", r2.content[0].text)
        r3 = await client.call_tool("tambah", {"a": 3, "b": "empat"})
        print("call tambah(3, 'empat') -> is_error:", r3.is_error, "| content:", r3.content[0].text.splitlines()[0])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
