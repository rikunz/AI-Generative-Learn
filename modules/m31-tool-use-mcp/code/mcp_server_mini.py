r"""Server MCP mini: dunia Bahasa Mini sebagai tool.  [dijalankan] SDK resmi `mcp` 2.4.1, spesifikasi MCP 2026-07-28.

Server ini tidak dijalankan langsung oleh manusia. Client (mcp_client_mini.py) atau host (aplikasi chat, IDE)
meluncurkannya sebagai proses anak dan berbicara lewat stdin/stdout (transport stdio). Karena stdout adalah
kanal JSON-RPC, server tidak boleh mencetak apa pun ke stdout; log SDK ditulis ke stderr.

Pelajaran yang ditanam di sini (dicek di venv kursus, 26 Des 2026):
  * `from mcp.server.mcpserver import MCPServer` — nama lama `FastMCP` sudah tidak ada di SDK 2.x.
  * Deskripsi parameter dari docstring "Args:" TIDAK masuk ke inputSchema. Pakai Annotated[..., Field(description)].
  * Literal[...] menjadi "enum" di inputSchema.
  * Exception biasa di dalam tool disamarkan SDK menjadi "Error executing tool …" tanpa pesan. Lempar ToolError
    bila pesannya memang ditujukan untuk model.
"""
from typing import Annotated, Literal

from pydantic import Field

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

# Tabel dunia Bahasa Mini v1 (FOUNDATION-SPEC §4, WORLD_SEED = 1948). rina dan joko sengaja tidak punya baris.
DUNIA = {
    "budi": {"hewan": "anjing", "warna": "putih", "tempat": "sawah"},
    "sari": {"hewan": "kambing", "warna": "merah", "tempat": "sawah"},
    "made": {"hewan": "anjing", "warna": "merah", "tempat": "sekolah"},
    "ucok": {"hewan": "ayam", "warna": "hitam", "tempat": "dapur"},
    "dewi": {"hewan": "kucing", "warna": "merah", "tempat": "dapur"},
    "agus": {"hewan": "ayam", "warna": "hitam", "tempat": "sawah"},
}

server = MCPServer("dunia-mini", version="0.1.0",
                   instructions="Server fakta dunia Bahasa Mini. Hanya enam nama yang punya data.")


@server.tool()
def cari_fakta(
    nama: Annotated[str, Field(description="Nama orang dalam huruf kecil, mis. budi")],
    atribut: Annotated[Literal["hewan", "warna", "tempat"], Field(description="Fakta yang dicari")],
) -> str:
    """Cari satu fakta dunia Bahasa Mini; nama di luar tabel menghasilkan error dan tidak boleh ditebak."""
    baris = DUNIA.get(nama)
    if baris is None:
        # error EKSEKUSI: dikirim sebagai hasil isError=true yang bisa dibaca model, bukan error protokol
        raise ToolError(f"Nama '{nama}' tidak ada di tabel dunia. Nama yang ada: {', '.join(DUNIA)}.")
    return baris[atribut]


@server.tool()
def tambah(a: int, b: int) -> int:
    """Jumlahkan dua bilangan bulat (aturan hitungan T6 Bahasa Mini)."""
    return a + b


if __name__ == "__main__":
    server.run()  # transport bawaan: stdio
