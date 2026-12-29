r"""Tiga jebakan saat menyalin tutorial MCP tahun 2025 ke SDK `mcp` 2.4.1.  [dijalankan] ±2 dtk, tanpa jaringan.

  1. Impor lama `mcp.server.fastmcp` → ModuleNotFoundError (FastMCP berganti nama menjadi MCPServer).
  2. Exception biasa di dalam tool → pesannya disamarkan ("Error executing tool …"); ToolError → pesan sampai.
  3. Docstring "Args:" tidak masuk ke inputSchema; Annotated[..., Field(description=...)] masuk.
Client dihubungkan langsung ke objek server di memori (Client(server)), tanpa proses anak.
"""
import asyncio
import json
import sys
from typing import Annotated

from pydantic import Field

from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# --- 1. impor gaya tutorial 2025 -------------------------------------------------------------------------------
try:
    import mcp.server.fastmcp  # noqa: F401
except ModuleNotFoundError as e:
    print("1) import mcp.server.fastmcp ->", type(e).__name__ + ":", str(e).split(";")[0])

# --- 2 & 3. satu server, dua cara melapor error, dua cara menulis deskripsi parameter ---------------------------
s = MCPServer("uji-jebakan")


@s.tool()
def versi_valueerror(nama: str) -> str:
    """Contoh buruk: exception biasa.

    Args:
        nama: nama orang (deskripsi ini TIDAK masuk ke inputSchema)
    """
    raise ValueError(f"Nama '{nama}' tidak ada di tabel dunia.")


@s.tool()
def versi_toolerror(nama: Annotated[str, Field(description="nama orang, huruf kecil")]) -> str:
    """Contoh baik: ToolError + Annotated."""
    raise ToolError(f"Nama '{nama}' tidak ada di tabel dunia.")


async def main() -> None:
    async with Client(s) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        for nama in ("versi_valueerror", "versi_toolerror"):
            r = await c.call_tool(nama, {"nama": "rina"})
            print(f"2) {nama}: is_error={r.is_error} | {r.content[0].text}")
        for nama in ("versi_valueerror", "versi_toolerror"):
            print(f"3) {nama}.input_schema.properties = {json.dumps(tools[nama].input_schema['properties'], ensure_ascii=False)}")


asyncio.run(main())
