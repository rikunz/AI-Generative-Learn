r"""Rekam pesan JSON-RPC mentah antara client dan mcp_server_mini.py.  [dijalankan] mcp 2.4.1, ±4 dtk.

Tanpa SDK di sisi client: skrip menulis baris JSON ke stdin server dan membaca balasannya dari stdout, persis
seperti yang terjadi di "kabel" transport stdio. Dua koneksi terpisah:
  1. "nyata"  — spesifikasi 2026-07-28: server/discover, tools/list, tools/call yang sah dan tools/call ke tool
                yang tidak ada (semuanya dengan _meta lengkap),
                lalu dua permintaan yang SENGAJA salah: tools/list tanpa _meta dan handshake initialize gaya lama.
  2. "lama"   — koneksi baru yang diawali initialize 2025-11-25: server yang sama masih melayani versi lama
                (kompatibilitas mundur), tanpa _meta dan tanpa resultType.
Keluaran: cetakan ringkas ke stdout + berkas rekaman_wire.json (dipakai lab-aliran-mcp-3d).
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
SERVER = HERE / "mcp_server_mini.py"
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "host-mini", "version": "0.1.0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}
NYATA = [
    {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": META}},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": META}},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
     "params": {"_meta": META, "name": "cari_fakta", "arguments": {"nama": "dewi", "atribut": "hewan"}}},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
     "params": {"_meta": META, "name": "tidak_ada", "arguments": {}}},                 # tool tak dikenal
    {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}},                       # tanpa _meta wajib
    {"jsonrpc": "2.0", "id": 6, "method": "initialize",                                      # handshake versi lama
     "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "host-lama", "version": "0.0.1"}}},
]
LAMA = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize",
     "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "host-lama", "version": "0.0.1"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},                               # notifikasi: tanpa id
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "tambah", "arguments": {"a": 2, "b": 3}}},
]


def rekam(pesan: list[dict]) -> list[dict]:
    p = subprocess.Popen([sys.executable, str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
    log = []
    for m in pesan:
        p.stdin.write(json.dumps(m, ensure_ascii=False) + "\n")
        p.stdin.flush()
        log.append({"arah": "client→server", "pesan": m})
        if "id" in m:                                       # notifikasi tidak dibalas
            log.append({"arah": "server→client", "pesan": json.loads(p.stdout.readline())})
    p.stdin.close()
    p.wait(timeout=20)
    return log


def ringkas(m: dict) -> str:
    s = json.dumps(m, ensure_ascii=False, separators=(",", ":"))
    return s if len(s) <= 230 else s[:227] + "..."


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    hasil = {"_sumber": "modules/m31-tool-use-mcp/code/mcp_wire_mentah.py, SDK mcp 2.4.1, server mcp_server_mini.py",
             "_tanggal": "2026-12-26", "nyata": rekam(NYATA), "lama": rekam(LAMA)}
    for nama in ("nyata", "lama"):
        print(f"== koneksi {nama}")
        for e in hasil[nama]:
            print(">>>" if e["arah"] == "client→server" else "<<<", ringkas(e["pesan"]))
    (HERE / "rekaman_wire.json").write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    n_meta = sum(1 for e in hasil["nyata"] if e["arah"] == "client→server" and "_meta" in e["pesan"].get("params", {}))
    print(f"request ber-_meta di koneksi nyata: {n_meta} dari {sum(e['arah'] == 'client→server' for e in hasil['nyata'])}")
