"""Terima hasil Colab dari folder Downloads: periksa, pasang, dan uji tiap video format detail. Berjalan terus sampai semua yang diminta selesai.

  python -X utf8 tools/video/terima.py <id> [...]                    tunggu dan proses video-aigen-<id>.zip dan aigen-<id>-narator.zip
  python -X utf8 tools/video/terima.py --dari <folder> --sekali ...  sumber lain, satu putaran saja (untuk uji)

Tiap video: ZIP utuh, kalimatnya sama dengan naskah.json, MP4 diputar di Chrome dan dibandingkan dengan potret Colab (cuplik.mjs), dipasang
(pasang.py), lalu halaman modulnya diuji (check-page.mjs). Tiap ZIP suara: kata yang terdengar lain dicatat (KATA) untuk ditinjau.
Berkas di Downloads dipindah ke .work/colab/ dan .work/suara-detail/aigen-suara/, tidak dihapus. Catatannya .work/suara-detail/terima.log.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

A = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(A / "tools" / "colab"), str(A / "tools" / "video")]
import narasi  # beda(): kata yang terdengar lain
import pasang

LOG, SELESAI = A / ".work/suara-detail/terima.log", A / ".work/suara-detail/terima.json"
COLAB, SUARA = A / ".work/colab", A / ".work/suara-detail/aigen-suara"
HARI_INI = time.time() - 24 * 3600


def log(*a):
    s = f"[{time.strftime('%H:%M:%S')}] " + " ".join(map(str, a))
    print(s, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(s + "\n")


def utuh(p):
    """Unduhan yang sudah selesai: ukurannya tetap dan ZIP-nya bisa dibuka."""
    try:
        n = p.stat().st_size
        time.sleep(2)
        return n > 0 and p.stat().st_size == n and zipfile.ZipFile(p).testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def terbaru(folder, pola):
    """{id: berkas terbaru}; peramban memberi nama "x (1).zip" bila x.zip sudah ada."""
    out = {}
    for p in folder.glob("*.zip"):
        if (m := re.fullmatch(pola + r"(?: ?\(\d+\))?\.zip", p.name)) and p.stat().st_mtime > HARI_INI:
            if m[1] not in out or p.stat().st_mtime > out[m[1]].stat().st_mtime:
                out[m[1]] = p
    return out


def jalan(*a, batas=200, kali=2):
    r = None
    for _ in range(kali):  # Chrome kadang kehabisan memori: coba sekali lagi
        try:
            r = subprocess.run([str(x) for x in a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=batas, cwd=A)
        except subprocess.TimeoutExpired:
            continue
        if not r.returncode:
            break
        time.sleep(5)
    return (r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()) if r else (99, "melewati batas waktu")


def gabung(q, p):
    """Rekaman susulan (hanya sebagian kalimat) digabung ke ZIP yang sudah ada; kalimat yang sama ditimpa yang baru."""
    B, H = {}, {}
    for f in (q, p):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n.endswith("hasil.json"):
                    H |= json.loads(z.read(n))
                else:
                    B[Path(n).name] = z.read(n)
    t = q.with_suffix(".tmp")
    with zipfile.ZipFile(t, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in B.items():
            z.writestr(n, d)
        z.writestr("hasil.json", json.dumps(H, ensure_ascii=False, indent=1))
    os.replace(t, q)


def suara(v, p):
    SUARA.mkdir(parents=True, exist_ok=True)
    q = SUARA / f"{v}.zip"
    with zipfile.ZipFile(p) as z:
        H = json.loads(z.read(next(n for n in z.namelist() if n.endswith("hasil.json"))))
    if q.exists():
        gabung(q, p)
        p.unlink()
    else:
        shutil.move(str(p), str(q))
    K = []
    for h in H.values():
        if not isinstance(h, dict):
            continue
        D = narasi.beda(h.get("teks") or "", h.get("dengar") or "")[1]
        if h.get("periksa"):
            K.append(f"PERIKSA «{h.get('teks')}» | terdengar «{h.get('dengar')}»")
        elif D:
            K.append("; ".join(f"«{a}» terdengar «{b}»" for a, b in D) + f" | {h.get('dengar')}")
    log(f"SUARA {v}: {len(H)} kalimat" + ("" if K else ", semua kata cocok"))
    for k in K:
        log(f"  KATA {v}: {k}")


def video(v, p):
    t0, q = time.time(), COLAB / f"aigen-{v}.zip"
    if p != q:
        shutil.move(str(p), str(q))
    d = pasang.buka(v, False)
    k, t = jalan("node", A / "tools/video/cuplik.mjs", q)
    ket = t.splitlines()[-1][-160:] if t else ""
    if k:
        log(f"BERMASALAH {v}: cuplik kode {k} | {t[-600:]}")
        return False
    pasang.buka(v, True)
    pasang.di_modul(v, d, True)
    pasang.di_sumber(v, d, True)
    mod = pasang.naskah(v)["halaman"][0]["modul"]
    c, t = jalan("node", A / "tools/check-page.mjs", A / "modules" / mod, "--brief", "--limit", "120", kali=3)
    log(f"{'BERMASALAH' if c else 'JADI'} {v}: {d:.1f} detik, {q.stat().st_size / 1e6:.1f} MB, {mod[:3].upper()} kode {c} ({time.time() - t0:.0f} s) | {ket}" + (f" | {t[-400:]}" if c else ""))
    return not c


def main():
    a = sys.argv[1:]
    dari = Path(a.pop(a.index("--dari") + 1)) if "--dari" in a else Path(os.path.expanduser("~/Downloads"))
    ids = [x for x in a if not x.startswith("--")]
    if not ids:
        sys.exit(__doc__)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    S = json.loads(SELESAI.read_text("utf-8")) if SELESAI.exists() else {}
    gagal, t0 = {}, time.time()
    log("menunggu:", " ".join(v for v in ids if v not in S) or "tidak ada")
    while time.time() - t0 < 14 * 3600:
        for pola, kerja, jenis in ((r"aigen-(v-[a-z0-9-]+?)(?:-tambah\d+)?-narator", suara, "suara"), (r"video-aigen-(v-[a-z0-9-]+?)", video, "video")):
            for v, p in terbaru(dari, pola).items():
                kunci = (v, jenis, p.stat().st_mtime)
                if v not in ids or kunci in gagal or not utuh(p):
                    continue
                try:
                    ok = kerja(v, p)
                    if jenis == "video":
                        if ok:
                            S[v] = time.strftime("%Y-%m-%d %H:%M")
                            SELESAI.write_text(json.dumps(S, indent=1), "utf-8")
                        else:
                            gagal[kunci] = 1
                except Exception:
                    gagal[kunci] = 1
                    log("GALAT", v, jenis, traceback.format_exc()[-900:])
        if all(v in S for v in ids):
            log(f"SEMUA SELESAI: {len(ids)} video")
            break
        if "--sekali" in a:
            break
        time.sleep(15)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
