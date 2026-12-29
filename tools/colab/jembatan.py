"""Jembatan Colab khusus proyek ini: server MCP sendiri (port 47046) dan notebook sendiri.

Kenapa ada: colab-mcp bawaan selalu membuka notebooks/empty.ipynb. Bagi Colab itu satu notebook dengan satu runtime, jadi
sesi AI Voice, AI Image, dan AI Generative berebut kernel yang sama. Jembatan ini membuka notebook lain (baru, atau yang
tercatat di tools/colab/notebook.json) dan bisa dipakai agent lewat baris perintah.

Colab gratis hanya mengizinkan satu sesi GPU: nyalakan layanan ini hanya saat sesi AI Voice dan AI Image sudah selesai.

Layanan (biarkan berjalan di latar; pengguna menyetujui koneksi di tab Colab yang terbuka):
  uvx --from git+https://github.com/googlecolab/colab-mcp python -u tools/colab/jembatan.py layani [--baru | --notebook URL] [--tanpa-tab]   (--baru: notebook baru, bila akun Chrome bukan pemilik notebook.json)
Perintah (Python apa pun, dari folder mana pun):
  python tools/colab/jembatan.py status
  python tools/colab/jembatan.py jalankan berkas.py | -c "kode"   [--batas 60]
  python tools/colab/jembatan.py unggah <lokal> </content/...>
  python tools/colab/jembatan.py unduh </content/...> <lokal>
  python tools/colab/jembatan.py alat [nama '{"argumen": "json"}']
Server MCP untuk sesi Claude (dipakai .mcp.json; port 47048, notebook proyek ini):
  uvx --from git+https://github.com/googlecolab/colab-mcp python tools/colab/jembatan.py mcp
Protokolnya sama dengan colab-mcp (Google, Apache-2.0): Colab menyambung ke ws://localhost:<port> dengan token acak per jalan.
"""
import base64, hashlib, json, os, secrets, socket, sys, time
from pathlib import Path

AKAR = Path(__file__).resolve().parents[2]
KERJA = AKAR / ".work" / "colab"
KEADAAN, CATATAN = KERJA / "jembatan.json", Path(__file__).with_name("notebook.json")
PORT, KONTROL, PORT_MCP = 47046, 47047, 47048
COLAB = "https://colab.research.google.com"
MAKS = 64 * 2**20          # pesan terbesar; bawaan websockets 1 MiB memutus unduhan berkas
POTONG = 1_200_000         # byte per potongan unggah/unduh (sebelum base64)


# ---------------------------------------------------------------- layanan
def layani(argv):
    import asyncio, datetime, webbrowser
    import anyio, websockets
    import mcp.types as types
    from mcp.client.session import ClientSession
    from mcp.shared.message import SessionMessage
    from websockets.datastructures import Headers
    from websockets.http11 import Response
    from websockets.typing import Subprotocol

    token, rahasia = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
    S = dict(sesi=None, alat=[], sel=None, sejak=None)
    kunci = asyncio.Lock()
    log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)

    def izin(ws, req):
        if f"access_token={token}" in req.path or req.headers.get("Authorization", "") == f"Bearer {token}":
            return None
        return Response(403, "token salah", Headers([]))

    async def colab(ws):
        if S["sesi"]:
            await ws.close(1013, "sudah ada notebook yang tersambung")
            return
        ke_sesi, dari_ws = anyio.create_memory_object_stream(256)
        ke_ws, dari_sesi = anyio.create_memory_object_stream(256)

        async def masuk():
            async for m in ws:
                try:
                    await ke_sesi.send(SessionMessage(types.JSONRPCMessage.model_validate_json(m)))
                except ValueError as e:
                    await ke_sesi.send(e)

        async def keluar():
            async for m in dari_sesi:
                await ws.send(m.message.model_dump_json(by_alias=True, exclude_none=True))

        kerja = {asyncio.create_task(masuk()), asyncio.create_task(keluar())}
        try:
            async with ClientSession(dari_ws, ke_ws, read_timeout_seconds=datetime.timedelta(seconds=1800)) as s:
                await s.initialize()
                S.update(sesi=s, alat=(await s.list_tools()).tools, sel=None, sejak=time.strftime("%H:%M:%S"))
                log("TERSAMBUNG ke Colab; alat:", ", ".join(t.name for t in S["alat"]))
                await asyncio.wait(kerja, return_when=asyncio.FIRST_COMPLETED)
        except Exception as e:
            log("koneksi berhenti:", type(e).__name__, str(e)[:200])
        finally:
            S["sesi"] = None
            for k in kerja:
                k.cancel()
            log("TERPUTUS dari Colab")

    async def panggil(nama, args, batas):
        if not S["sesi"]:
            raise RuntimeError("belum tersambung ke Colab")
        h = await S["sesi"].call_tool(nama, args, read_timeout_seconds=datetime.timedelta(seconds=batas))
        return dict(galat=bool(h.isError), teks="\n".join(getattr(c, "text", "") or "" for c in h.content), data=h.structuredContent)

    async def kontrol(r, w):
        try:
            q = json.loads(await r.readline())
            if q.get("rahasia") != rahasia:
                raise PermissionError("rahasia salah")
            if q["op"] == "status":
                j = dict(tersambung=bool(S["sesi"]), sejak=S["sejak"], alat=[t.name for t in S["alat"]])
            elif q["op"] == "alat":
                j = [dict(nama=t.name, ket=t.description, skema=t.inputSchema) for t in S["alat"]]
            elif q["op"] == "jalankan":     # tulis sel + jalankan dalam satu kunci, supaya perintah paralel tidak saling menimpa
                async with kunci:
                    if not S["sel"]:
                        h = await panggil("add_code_cell", dict(cellIndex=0, language="python", code="# sel kerja jembatan"), 60)
                        S["sel"] = cari_id(h)
                    h = await panggil("update_cell", dict(cellId=S["sel"], content=q["kode"]), 60)
                    if h["galat"]:
                        S["sel"] = None
                        raise RuntimeError("sel kerja tidak bisa ditulis: " + h["teks"][:300])
                    j = await panggil("run_code_cell", dict(cellId=S["sel"]), q.get("batas", 60))
            else:
                async with kunci:
                    j = await panggil(q["nama"], q.get("args", {}), q.get("batas", 120))
            j = dict(ok=True, hasil=j)
        except Exception as e:
            j = dict(ok=False, galat=f"{type(e).__name__}: {e}"[:2000])
        w.write(json.dumps(j).encode() + b"\n")
        try:
            await w.drain()
        finally:
            w.close()

    async def utama():
        nb = None if "--baru" in argv else argv[argv.index("--notebook") + 1] if "--notebook" in argv else (json.loads(CATATAN.read_text("utf-8")).get("url") if CATATAN.exists() else None)
        mcp = f"mcpProxyToken={token}&mcpProxyPort={PORT}"
        url = f"{nb.split('#')[0]}#{mcp}" if nb else f"{COLAB}/#create=true&{mcp}"
        KERJA.mkdir(parents=True, exist_ok=True)
        KEADAAN.write_text(json.dumps(dict(kontrol=KONTROL, port=PORT, rahasia=rahasia, url=url, pid=os.getpid())), "utf-8")
        async with websockets.serve(colab, "localhost", PORT, subprotocols=[Subprotocol("mcp")], origins=[COLAB, "https://colab.google.com"], process_request=izin, max_size=MAKS, ping_timeout=120):
            async with await asyncio.start_server(kontrol, "127.0.0.1", KONTROL, limit=MAKS):
                log(f"SIAP di port {PORT} (kontrol {KONTROL});", "notebook " + nb if nb else "membuat notebook baru")
                if "--tanpa-tab" not in argv:
                    webbrowser.open_new(url)
                await asyncio.Future()

    asyncio.run(utama())


def server_mcp():
    """colab-mcp asli, tetapi membuka notebook proyek ini dan mendengar di port tetap."""
    import colab_mcp, colab_mcp.session as sesi, colab_mcp.websocket_server as ws
    sesi.COLAB, sesi.SCRATCH_PATH = "", json.loads(CATATAN.read_text("utf-8"))["url"].split("#")[0]
    asli = ws.websockets.serve
    ws.websockets.serve = lambda *a, **k: asli(*a, **{**k, "port": PORT_MCP, "max_size": MAKS})
    sys.argv = sys.argv[:1]
    colab_mcp.main()


# ---------------------------------------------------------------- perintah
def minta(op, batas=120, **q):
    k = json.loads(KEADAAN.read_text("utf-8"))
    with socket.create_connection(("127.0.0.1", k["kontrol"]), timeout=10) as c:
        c.settimeout(batas + 600)     # antre di belakang perintah lain juga dihitung
        c.sendall(json.dumps(dict(op=op, rahasia=k["rahasia"], batas=batas, **q)).encode() + b"\n")
        b = bytearray()
        while not b.endswith(b"\n"):
            d = c.recv(1 << 20)
            if not d:
                break
            b += d
    j = json.loads(b)
    if not j["ok"]:
        raise SystemExit("GAGAL: " + j["galat"])
    return j["hasil"]


def teks_keluaran(h):
    """Gabungkan stream, hasil, dan traceback dari jawaban run_code_cell menjadi teks biasa."""
    d = h.get("data") or {}
    if not d:
        try:
            d = json.loads(h["teks"])
        except ValueError:
            return h["teks"], h["galat"]
    outs = d.get("outputs") or (d.get("result") or {}).get("outputs") if isinstance(d, dict) else None
    if outs is None:
        return h["teks"], h["galat"]
    t, salah = [], h["galat"]
    gab = lambda v: "".join(v) if isinstance(v, list) else str(v)
    for o in outs:
        j = o.get("output_type")
        if j == "stream":
            t.append(gab(o.get("text", "")))
        elif j == "error":
            salah = True
            t.append(gab(o.get("traceback") and "\n".join(o["traceback"]) or o.get("evalue", "")))
        elif "data" in o:
            t.append(gab(o["data"].get("text/plain", "")) + "\n")
    return "".join(t), salah


def jalankan(kode, batas=60):
    """Jalankan kode di satu sel yang dipakai ulang. Kembalian (teks, gagal). Tiap jalan diberi tanda acak: bila mesinnya sudah dilepas,
    Colab seketika mengembalikan keluaran LAMA, dan itu harus gagal, bukan terbaca sebagai kabar baru."""
    tanda = "tanda-" + os.urandom(6).hex()
    t, gagal = teks_keluaran(minta("jalankan", kode=f"print({tanda!r})\n{kode}", batas=batas))
    if tanda not in t and not gagal:
        raise RuntimeError("sel tidak dijalankan: mesin Colab terputus, yang kembali keluaran lama")
    return t.replace(tanda + "\n", "", 1), gagal


def cari_id(h):
    import re
    d = h.get("data") or {}
    for v in (d, d.get("result") if isinstance(d.get("result"), dict) else {}):
        for a in ("newCellId", "cellId", "id"):
            if isinstance(v, dict) and v.get(a):
                return v[a]
    m = re.search(r'"(?:newCellId|cellId|id)"\s*:\s*"([^"]+)"', h["teks"]) or re.search(r"\b([\w-]{10,})\b", h["teks"])
    if not m:
        raise RuntimeError("tidak menemukan id sel di: " + h["teks"][:300])
    return m[1]


def di_colab(p):
    """Git Bash mengubah argumen /content/x menjadi C:/Program Files/Git/content/x; kembalikan."""
    p = p.replace("\\", "/")
    return p[p.index("/content/"):] if "/content/" in p else p


def unggah(lokal, jauh):
    b = Path(lokal).read_bytes()
    sidik = hashlib.sha256(b).hexdigest()
    for i in range(0, max(1, len(b)), POTONG):
        p = base64.b64encode(b[i:i + POTONG]).decode()
        t, g = jalankan(f"import base64, os\nos.makedirs(os.path.dirname({jauh!r}), exist_ok=True)\nopen({jauh!r}, {'wb' if i == 0 else 'ab'!r}).write(base64.b64decode('{p}'))")
        if g:
            raise SystemExit(t[-1500:])
    t, g = jalankan(f"import hashlib\nprint(hashlib.sha256(open({jauh!r}, 'rb').read()).hexdigest())")
    if sidik not in t:
        raise SystemExit("sidik SHA-256 berbeda setelah unggah: " + t[-300:])
    print(f"terunggah {jauh} ({len(b)} byte, SHA-256 cocok)")


def unduh(jauh, lokal):
    t, g = jalankan(f"import hashlib, os\nb = open({jauh!r}, 'rb').read()\nprint(len(b), hashlib.sha256(b).hexdigest())")
    if g:
        raise SystemExit(t[-1500:])
    n, sidik = t.split()[:2]
    b, potong = bytearray(), POTONG
    while len(b) < int(n):
        t, g = jalankan(f"import base64\nf = open({jauh!r}, 'rb'); f.seek({len(b)})\nprint(base64.b64encode(f.read({potong})).decode())", 120)
        if g:
            raise SystemExit(t[-1500:])
        try:
            d = base64.b64decode(t.strip(), validate=True)
        except ValueError:
            d = b""
        if len(d) != min(potong, int(n) - len(b)):     # keluaran sel terpotong: ulangi dengan potongan lebih kecil
            potong //= 2
            if potong < 20_000:
                raise SystemExit("keluaran sel terus terpotong; pakai files.download di notebook")
            continue
        b += d
    if hashlib.sha256(b).hexdigest() != sidik:
        raise SystemExit("sidik SHA-256 berbeda setelah unduh")
    Path(lokal).parent.mkdir(parents=True, exist_ok=True)
    Path(lokal).write_bytes(b)
    print(f"terunduh {lokal} ({n} byte, SHA-256 cocok)")


def main():
    a = sys.argv[1:]
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    if not a:
        raise SystemExit(__doc__)
    batas = float(a[a.index("--batas") + 1]) if "--batas" in a else 60
    if a[0] == "layani":
        layani(a)
    elif a[0] == "mcp":
        server_mcp()
    elif a[0] == "status":
        print(json.dumps(minta("status"), ensure_ascii=False))
    elif a[0] == "alat" and len(a) > 1:
        print(json.dumps(minta("panggil", nama=a[1], args=json.loads(a[2]) if len(a) > 2 else {}, batas=batas), ensure_ascii=False)[:6000])
    elif a[0] == "alat":
        print(json.dumps(minta("alat"), ensure_ascii=False, indent=1))
    elif a[0] == "jalankan":
        t, g = jalankan(a[2] if a[1] == "-c" else Path(a[1]).read_text("utf-8"), batas)
        print(t.rstrip())
        sys.exit(1 if g else 0)
    elif a[0] == "unggah":
        unggah(a[1], di_colab(a[2]))
    elif a[0] == "unduh":
        unduh(di_colab(a[1]), a[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
