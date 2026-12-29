"""Jalankan sesi Colab proyek ini dari laptop: kirim ZIP, mulai suara dan render, lalu tarik hasilnya ke folder Downloads. Jembatannya
(jembatan.py layani) harus sudah menyala dan tersambung, dan T4 dipilih user di notebook-nya: MCP tidak bisa memilih GPU.

  python -X utf8 tools/colab/jaga.py gpu                 tipe mesin notebook sekarang (menyalakan runtime-nya bila belum)
  python -X utf8 tools/colab/jaga.py mulai <zip>         kirim ZIP dari "kemas_render.py --lengkap", ekstrak, lalu mulai()
  python -X utf8 tools/colab/jaga.py jaga <jumlah>       tiap 2 menit: kemajuan, dan ZIP baru ditarik ke Downloads (tidak lewat unduhan Chrome).
                                                         PERIKSA/GAGAL dicatat di terima.log. Berhenti bila semua sudah ditarik, terputus > 10 menit, atau --menit (600)
  python -X utf8 tools/colab/jaga.py lanjut <zip> <jumlah>  menunggu mesinnya menyala lagi (user menekan Reconnect, T4), lalu mulai dan jaga
  python -X utf8 tools/colab/jaga.py sel "<kode>"        satu sel dengan alat sesinya sudah dimuat, misalnya gen_ulang("v-id", {"awal kalimat": ["ejaan"]})
  python -X utf8 tools/colab/jaga.py matikan             putuskan runtime (hasil yang belum ditarik hilang). Butuh ±20 detik;
                                                         jangan menjalankan sel lagi sesudahnya, Colab akan menyalakan mesin baru

Pemasangannya tetap oleh tools/video/terima.py, yang menunggu video-aigen-<id>.zip dan aigen-<id>-narator.zip di Downloads.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jembatan as J  # noqa: E402

UNDUHAN, CATATAN, LOG = Path.home() / "Downloads", J.KERJA / "jaga.json", J.AKAR / ".work/suara-detail/terima.log"
GPU = "import socket, subprocess\nprint('MESIN', socket.gethostname(), '|', subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip() or 'tanpa GPU')"
MUAT = "if 'gen_kabar' not in globals() or 'mulai' not in globals(): exec(open('/content/v/aigen/tools/video/colab/colab.py').read())\n"  # bila kernelnya dimulai ulang
DAFTAR = """
import glob as g_, hashlib as h_, os as o_, time as t_
for z in sorted(g_.glob('/content/v/aigen-suara/*-narator.zip') + g_.glob('/content/v/out/aigen-*.zip')):
    if t_.time() - o_.path.getmtime(z) > 8: print('ZIP', z, o_.path.getsize(z), h_.sha256(open(z, 'rb').read()).hexdigest())
"""
jam = lambda: time.strftime("%H:%M:%S")


def sel(kode, batas=120):
    t, gagal = J.jalankan(kode, batas)
    if gagal:
        raise RuntimeError(t[-700:])
    return t


def mulai(zip_):
    m = sel(GPU, 240).strip()
    print(jam(), m, flush=True)
    if "tanpa GPU" in m or "MESIN" not in m:
        sys.exit("T4 belum dipilih di notebook: Runtime > Change runtime type > T4 GPU > Save")
    J.unggah(zip_, "/content/" + Path(zip_).name)
    print(sel(f"import zipfile; z = zipfile.ZipFile('/content/{Path(zip_).name}'); z.extractall('/content/v'); print(len(z.namelist()), 'berkas terekstrak')").strip())
    print(sel("exec(open('/content/v/aigen/tools/video/colab/colab.py').read()); mulai()", 180).strip(), flush=True)


def tunggu(menit):
    """Tunggu sampai notebook benar-benar menjalankan sel lagi di mesin ber-GPU, misalnya sesudah Colab melepas mesinnya."""
    akhir, lapor = time.time() + 60 * menit, ""
    while time.time() < akhir:
        try:
            m = sel(GPU, 60).strip()
        except (RuntimeError, SystemExit, OSError, ValueError) as e:
            m = "belum: " + str(e).strip()[-110:]
        if m != lapor:
            print(jam(), m, flush=True)
            lapor = m
        if "MESIN" in m and "tanpa GPU" not in m:
            return
        time.sleep(20)
    sys.exit("mesinnya tidak menyala sampai batas waktu")


def jaga(n, menit):
    S = json.loads(CATATAN.read_text("utf-8")) if CATATAN.exists() else {"ditarik": {}, "lapor": []}
    simpan = lambda: CATATAN.write_text(json.dumps(S, ensure_ascii=False, indent=1), "utf-8")
    akhir, putus = time.time() + 60 * menit, None
    while time.time() < akhir:
        try:
            t = sel(MUAT + "gen_kabar()\n" + DAFTAR, 200)
            putus = None
        except (RuntimeError, SystemExit, OSError, ValueError) as e:
            putus = putus or time.time()
            print(jam(), "tidak terjawab:", str(e).strip()[-200:], flush=True)
            if time.time() - putus > 600:
                sys.exit(f"{jam()} TERPUTUS lebih dari 10 menit: periksa tab Colab-nya")
            time.sleep(30)
            continue
        for z, _, sidik in re.findall(r"^ZIP (\S+) (\d+) (\w{64})$", t, re.M):
            if S["ditarik"].get(z) == sidik:
                continue
            tujuan = UNDUHAN / (("video-" if "/out/" in z else "aigen-") + z.rsplit("/", 1)[1])
            try:
                J.unduh(z, tujuan)  # ditulis utuh sekali jadi, sesudah sidiknya cocok
            except (RuntimeError, SystemExit, OSError, ValueError) as e:
                print(jam(), "gagal menarik", tujuan.name, "|", str(e).strip()[-160:], "| dicoba lagi", flush=True)
                break
            S["ditarik"][z] = sidik
            simpan()
        kabar = re.sub(r"(?m)^ZIP .*\n?", "", t).strip()
        baru = [b for b in re.findall(r"^.*(?:PERIKSA|GAGAL|Error|MATI).*$", kabar, re.M) if b not in S["lapor"]]
        S["lapor"] += baru
        simpan()
        jadi = sum("/out/" in z for z in S["ditarik"])
        print(jam(), f"video ditarik {jadi}/{n} |", " | ".join(x.strip()[:170] for x in kabar.splitlines() if x.strip() and x not in baru)[:520], flush=True)
        if baru:  # dicatat untuk ditinjau; penarikan hasil tidak ikut berhenti
            print("PERLU DILIHAT:\n" + "\n".join(baru), flush=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.writelines(f"[{jam()}] TANDA COLAB: {b[-420:]}\n" for b in baru)
        if jadi >= n:
            print(f"{jam()} SEMUA {n} VIDEO SUDAH DITARIK", flush=True)
            return
        time.sleep(120)
    print("batas waktu, belum selesai")


if __name__ == "__main__":
    a = sys.argv[1:]
    menit = float(a.pop(a.index("--menit") + 1)) if "--menit" in a else 600
    a = [x for x in a if x != "--menit"]
    if a[:1] == ["gpu"]:
        print(jam(), sel(GPU, 240).strip())
    elif a[:1] == ["mulai"] and len(a) == 2:
        mulai(a[1])
    elif a[:1] == ["lanjut"] and len(a) == 3:
        tunggu(menit)
        mulai(a[1])
        jaga(int(a[2]), menit)
    elif a[:1] == ["jaga"]:
        jaga(int(a[1]), menit)
    elif a[:1] == ["sel"] and len(a) == 2:
        print(sel(MUAT + a[1], 240))
    elif a[:1] == ["matikan"]:
        print(sel(MUAT + "matikan()"))
    else:
        sys.exit(__doc__)
