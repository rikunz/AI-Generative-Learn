"""Campur suara dan render video penjelasan di Google Colab, supaya laptop tidak terbebani. Dibawa ke Colab oleh kemas_render.py.

  python buat_video.py siap   [video ...]            kumpulkan suara, selaraskan kata, campur, lalu potret tiap kalimat dan contoh suara
  python buat_video.py potret <video> <detik,...>    montase beberapa frame -> out/aigen-<video>.potret.jpg
  python buat_video.py penuh  [video ...]            render + suara, diperiksa, lalu dikemas -> out/aigen-<video>.zip

Tanpa nama video: semua yang suaranya sudah lengkap ("penuh": semua yang sudah dicampur dan belum punya ZIP). Yang belum lengkap disebut.

Letaknya di Colab: /content/v/aigen/ (isi ZIP, susunan foldernya sama dengan proyek) dan /content/v/aigen-suara/ (potongan suara
narator dari pelayan, boleh dalam subfolder: <kunci>.wav dan hasil*.json). Keluarannya di /content/v/out/. Butuh ffmpeg, node, dan scipy;
"siap" juga librosa + torchaudio bila hasil.json belum memuat waktu kata. Gambarnya dari panggung.mjs (Node + Skia), tanpa peramban.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

A = Path(__file__).resolve().parents[2]  # akar proyek di Colab
V = A.parent
OUT, CACHE, SUMBER, MASUK = V / "out", A / ".work" / "suara-detail", A / "videos" / "src", V / "aigen-suara"
os.environ["AI_GEN_AKAR"] = str(A)
sys.path.insert(0, str(A / "tools" / "video"))
FPS = 30
BT709 = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
# Dengan NVENC tiap potongan langsung bermutu akhir, lalu disambung tanpa dimampatkan ulang. Tanpa GPU: potongan ringan, lalu x264 sekali lagi.
NVENC = ["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0", "-maxrate", "12M", "-bufsize", "24M", "-spatial-aq", "1", "-g", "60", "-bf", "0"]
X264 = ["-c:v", "libx264", "-preset", "medium", "-tune", "animation", "-crf", "21", "-maxrate", "9M", "-bufsize", "18M", "-g", "60", "-pix_fmt", "yuv420p", *BT709]


# ---------------------------------------------------------------- perender
PANGGUNG = A / "tools" / "video" / "panggung.mjs"
FONT = {  # paket Debian yang sama dengan pemeriksaan di laptop
    "f/fonts-inter/fonts-inter_4.1+ds-1_all.deb": "a4dbb3dc2f8b012a881cd2be5b39e14b779a69dc9c1688eb15a8ea13f33fcb96",
    "f/fonts-jetbrains-mono/fonts-jetbrains-mono_2.304+ds-5_all.deb": "a3b42e1de29a93d8e78ae14ea6898a4534af5838ce946234ec3d8c7ab8ac271d",
}


def alat_panggung():
    """Folder berisi node_modules dan font untuk panggung.mjs; dipasang sekali. Sama dengan milik AI Image, jadi dipakai bersama."""
    d = V / "panggung"
    if not (d / "siap").exists():
        (d / "font").mkdir(parents=True, exist_ok=True)
        (d / "package.json").write_text('{"private": true}')
        subprocess.run(["npm", "install", "--no-audit", "--no-fund", "--ignore-scripts", "@napi-rs/canvas@1.2.1", "mathjax-full@3.2.2"], cwd=d, check=True, stdout=subprocess.DEVNULL)
        for u, sidik in FONT.items():
            p = d / Path(u).name
            urllib.request.urlretrieve("http://deb.debian.org/debian/pool/main/" + u.replace("+", "%2B"), p)
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sidik, f"font berubah: {u}"
            subprocess.run(["dpkg", "-x", str(p), str(d / "isi")], check=True)
        for f in (d / "isi").rglob("*.[ot]tf"):
            shutil.copy2(f, d / "font" / f.name)
        (d / "siap").touch()
    return d


def node(*a):
    subprocess.run(["node", str(PANGGUNG), *map(str, a)], env=dict(os.environ, AI_GEN_AKAR=str(A), PANGGUNG_ALAT=str(alat_panggung())), check=True)


def dialog(video):
    return json.loads((SUMBER / video / "dialog.js").read_text(encoding="utf-8").split("window.DIALOG = ")[1].rstrip().rstrip(";"))


def detik_potret(D):
    """Saat yang dipotret: 70% tiap kalimat, lalu tengah tiap contoh suara. cuplik.mjs memakai urutan yang sama."""
    return [round(q["mulai"] + 0.7 * (q["akhir"] - q["mulai"]), 2) for q in D["kalimat"]] + [round((q["mulai"] + q["akhir"]) / 2, 2) for q in D["putar"]]


def potret(video, detik):
    node("potret", video, ",".join(map(str, detik)), OUT / f"aigen-{video}.potret.jpg")


# ---------------------------------------------------------------- suara
def kumpulkan():
    """Potongan suara dari pelayan -> cache suara.py. Kembalikan keterangan tiap potongan."""
    d, H = CACHE / "narator", {}
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(MASUK.rglob("hasil*.json")):
        H.update({k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if isinstance(v, dict)})
    for f in MASUK.rglob("*.wav"):
        shutil.copy2(f, d / f.name)
    return H


def selaraskan(P, H):
    """Isi H[kunci]["kata"] = [[mulai, selesai], ...] per kata dengan forced alignment MMS_FA (torchaudio), bila belum ada."""
    import suara as S

    P = [p for p in P if len(H.setdefault(p["kunci"], {}).get("kata") or []) != len(S.pecah(p["baca"]))]
    if not P:
        return
    import librosa
    import torch
    import torchaudio

    B, alat = torchaudio.pipelines.MMS_FA, "cuda" if torch.cuda.is_available() else "cpu"
    M, sejajar, token = B.get_model().to(alat).eval(), B.get_aligner(), B.get_tokenizer()
    for p in P:
        x = librosa.resample(S.baca_wav(S.POTONGAN / f"{p['kunci']}.wav"), orig_sr=S.SR, target_sr=16000)
        with torch.inference_mode():
            e, _ = M(torch.tensor(x)[None].to(alat))
        r = len(x) / 16000 / e.shape[1]
        H[p["kunci"]]["kata"] = [[round(q[0].start * r, 3), round(q[-1].end * r, 3)] for q in sejajar(e[0].cpu(), token(S.pecah(p["baca"])))]
    print(f"kata diselaraskan: {len(P)} kalimat", flush=True)


GAGAL = []


def coba(v, kerja):
    """Kesalahan di satu video tidak menghentikan video lain; yang gagal dicatat dan disebut di akhir."""
    try:
        kerja()
    except (Exception, SystemExit) as e:
        GAGAL.append(v)
        print(f"GAGAL {v}: {e!r}"[:900], flush=True)


def siap(nama):
    H = kumpulkan()
    import suara as S

    video = []
    for v in nama or S.NASKAH["video"]:
        kurang = [p for p in S.kalimat(v) if not (S.POTONGAN / f"{p['kunci']}.wav").exists()]
        if kurang:
            print(f"BELUM {v}: {len(kurang)} suara belum ada, misalnya {kurang[0]['teks']}", flush=True)
        else:
            video.append(v)
    if not video:
        raise SystemExit("tidak ada video yang suaranya lengkap")
    P = [p for v in video for p in S.kalimat(v)]
    try:
        selaraskan(P, H)
    except Exception as e:
        print("penyelarasan dilewati, waktu kata memakai perkiraan:", repr(e)[:300], flush=True)
    (S.POTONGAN / "hasil.json").write_text(json.dumps(H, ensure_ascii=False, indent=1), encoding="utf-8")
    for p in P:
        h = H.get(p["kunci"], {})
        if h.get("cocok", 1) < 0.95 or h.get("periksa"):
            print(f"PERIKSA {p['video']} {h.get('cocok', 0):.0%}: {p['teks']} | terdengar: {h.get('dengar')}", flush=True)
    for v in video:
        coba(v, lambda: (S.campur(v), potret(v, detik_potret(dialog(v)))))
    print("SIAP BERES", *video, "| gagal:", *(GAGAL or ["tidak ada"]), flush=True)


# ---------------------------------------------------------------- gambar
def potongan(a):
    video, i, f0, f1, enkoder = a
    node("render", video, f0, f1, OUT / f"aigen-{video}.p{i}.mp4", json.dumps([*enkoder, *BT709]))


def penuh(video):
    import suara as S

    t0, n, D = time.time(), os.cpu_count(), dialog(video)
    durasi = D["durasi"]
    node("sampul", video, S.detik_sampul(video, D), OUT / f"aigen-{video}.jpg")
    F = round(durasi * FPS)
    gpu = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.5", "-pix_fmt", "yuv420p", *NVENC, "-f", "null", "-"], stderr=subprocess.DEVNULL).returncode == 0
    enkoder = NVENC if gpu else ["-c:v", "libx264", "-crf", "14", "-preset", "ultrafast", "-g", "60"]
    print(f"{video}: {F} frame, {n} proses, enkoder {enkoder[1]}", flush=True)
    b = [round(F * i / n) for i in range(n + 1)]
    with ProcessPoolExecutor(n) as ex:
        list(ex.map(potongan, [(video, i, b[i], b[i + 1], enkoder) for i in range(n)]))
    daftar, hasil = OUT / f"aigen-{video}.txt", OUT / f"aigen-{video}.mp4"
    daftar.write_text("".join(f"file 'aigen-{video}.p{i}.mp4'\n" for i in range(n)))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(daftar), "-i", str(CACHE / "hasil" / f"{video}.wav"), "-map", "0:v", "-map", "1:a", *(["-c:v", "copy"] if gpu else X264), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(hasil)], check=True)
    for i in range(n):
        (OUT / f"aigen-{video}.p{i}.mp4").unlink()
    daftar.unlink()
    q = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,nb_read_frames,duration", "-of", "json", str(hasil)], capture_output=True, text=True, check=True).stdout)["streams"]
    rusak = subprocess.run(["ffmpeg", "-v", "error", "-i", str(hasil), "-f", "null", "-"], capture_output=True, text=True).stderr
    print(f"SELESAI {video}: {hasil.stat().st_size / 1e6:.1f} MB, {q[0]['nb_read_frames']}/{F} frame, gambar {float(q[0]['duration']):.2f} s, suara {float(q[1]['duration']):.2f} s, dekode {'tanpa error' if not rusak else rusak[-300:]}, {time.time() - t0:.0f} s", flush=True)
    assert int(q[0]["nb_read_frames"]) == F and not rusak and abs(float(q[0]["duration"]) - float(q[1]["duration"])) < 0.1


def kemas(v):
    """ZIP yang dibawa pulang: video, sampul, dialog.js (waktu sebenarnya), dan potret untuk pembanding."""
    f = OUT / f"aigen-{v}.zip"
    with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
        for a in (OUT / f"aigen-{v}.mp4", OUT / f"aigen-{v}.jpg", OUT / f"aigen-{v}.potret.jpg"):
            if a.exists():
                z.write(a, a.name.replace("aigen-", ""))
        z.write(SUMBER / v / "dialog.js", f"{v}.dialog.js")
    print("KEMAS", f, f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    a = sys.argv[1:]
    if a[:1] == ["siap"]:
        siap(a[1:])
    elif a[:1] == ["potret"] and len(a) == 3:
        potret(a[1], [float(t) for t in a[2].split(",")])
    elif a[:1] == ["penuh"]:
        nama = a[1:] or sorted(f.stem for f in (CACHE / "hasil").glob("*.wav") if not (OUT / f"aigen-{f.stem}.zip").exists())
        for v in nama:
            coba(v, lambda: (penuh(v), kemas(v)))
        print("PENUH BERES", *nama, "| gagal:", *(GAGAL or ["tidak ada"]), flush=True)
    else:
        sys.exit(__doc__)
