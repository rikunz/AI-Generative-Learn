"""Suara dan garis waktu video penjelasan (satu narator + contoh suara). Ringan; model suaranya sendiri jalan di Colab.

  python suara.py takar      [video ...]   tabel waktu perkiraan tiap kalimat, tanpa menulis apa pun
  python suara.py pratinjau  [video ...]   dialog.js dan contoh.js dengan panjang kalimat perkiraan, untuk memeriksa gambar sebelum suaranya ada
  python suara.py daftar     [video ...]   kalimat yang belum bersuara, untuk Colab -> <cache>/aigen-suara.txt  (--semua: termasuk yang sudah ada)
  python suara.py campur     [video ...]   narasi + contoh + musik + efek -> <cache>/hasil/<video>.wav, serta dialog.js dan contoh.js

Naskah: videos/src/<video>/naskah.json. Narator, jeda, dan ejaan bersama: videos/narasi.json. Panduan: _swarm/VIDEO-DETAIL-GUIDE.md.
Garis waktunya mengikuti ucapan; gambar tidak pernah menunggu dan suara tidak pernah dipercepat.

Potongan suara narator ada di <cache>/narator/<kunci>.wav (48 kHz, mono, PCM16), keterangannya di hasil.json. Kuncinya ikut berubah
bila ejaan kalimat atau suara acuannya berubah. Contoh suara dibaca dari "contoh" di naskah (WAV 48 kHz, mono, PCM16); isinya tidak
diolah selain dikuatkan atau dipelankan, dan WAV yang sama disalin ke contoh.js supaya gambarnya dihitung dari suara yang terdengar.

Suara narator dibuat VoxCPM2 (Apache-2.0) dari suara rancangan, bukan rekaman orang. Musik dan efek dihitung dari rumus di sini.
"""
import base64
import hashlib
import json
import math
import os
import re
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np

AKAR = Path(os.environ.get("AI_GEN_AKAR") or Path(__file__).resolve().parents[2])
CACHE = AKAR / ".work" / "suara-detail"
POTONGAN, HASIL, SUMBER = CACHE / "narator", CACHE / "hasil", AKAR / "videos" / "src"
NASKAH = json.loads((AKAR / "videos" / "narasi.json").read_text(encoding="utf-8")) | {"video": {}}
for _f in sorted(SUMBER.glob("*/naskah.json")):
    try:
        _n = json.loads(_f.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:  # naskah yang sedang ditulis agent lain tidak boleh mengganggu video ini
        print(f"DILEWATI, JSON belum benar: {_f}: {e}", file=sys.stderr)
        continue
    if "adegan" in _n:  # empat video lama memakai format kit/ (kunci "narasi"), bukan format ini
        NASKAH["video"][_f.parent.name] = _n

SR, FPS = 48000, 30
AWAL, EKOR = 0.9, 1.8  # hening sebelum kalimat pertama dan sesudah yang terakhir
HURUF_PER_DETIK, JEDA_TANDA = 18.4, 0.40  # laju narator dan diam di tiap tanda baca, dari 191 kalimat jadi (meleset 0,03% totalnya)
KERAS_NARATOR, KERAS_CONTOH, PUNCAK_CONTOH = -18.0, -18.0, -3.0  # LUFS, LUFS, dBFS
MUSIK_BICARA, MUSIK_CONTOH = -7.0, -28.0  # dB: musik mengecil selama narator bicara, hampir diam selama contoh diputar


# ---------------------------------------------------------------- naskah
PENANDA = re.compile(r"\s*\[(?:\+(\d+(?:\.\d+)?)|putar ([\w-]+))\]$")


def ejaan(teks, nama):
    """Tulisan yang dikirim ke model suara: istilah diganti bunyinya ("lafal" di narasi.json, ditambah "lafal" milik videonya)."""
    L = {**NASKAH["lafal"], **NASKAH["video"][nama].get("lafal", {})}
    return re.sub(r"(?<!\w)(" + "|".join(map(re.escape, sorted(L, key=len, reverse=True))) + r")(?!\w)", lambda m: L[m[1]], teks)


def kalimat(nama):
    """Semua kalimat satu video, berurutan. 'g' = nomor adegan, 'sesudah' = [("diam", detik) | ("putar", nama contoh), ...]."""
    out = []
    for g, a in enumerate(NASKAH["video"][nama]["adegan"]):
        for k in a["kalimat"]:
            oleh, _, teks = k.partition(": ")
            if oleh != "narator" or not teks:
                sys.exit(f'{nama}: kalimat harus diawali "narator: ": {k!r}')
            sesudah = []
            while m := PENANDA.search(teks):
                sesudah.insert(0, ("diam", float(m[1])) if m[1] else ("putar", m[2]))
                teks = teks[: m.start()]
            if "[" in teks:
                sys.exit(f"{nama}: penanda tidak dikenal, atau tidak di akhir kalimat: {k!r}")
            baca = ejaan(teks, nama)
            kunci = hashlib.sha1("|".join(["voxcpm", NASKAH["narator"]["acuan"], baca]).encode()).hexdigest()[:16]
            out.append(dict(video=nama, g=g, teks=teks, baca=baca, kunci=kunci, sesudah=sesudah, jeda=a.get("jeda", NASKAH["jeda_adegan"])))
    return out


def baca_wav(f):
    with wave.open(str(f)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            sys.exit(f"{f}: harus WAV 48 kHz, mono, PCM16; ternyata {w.getframerate()} Hz, {w.getnchannels()} kanal, {8 * w.getsampwidth()} bit")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def contoh(nama, wajib=True):
    """{nama contoh: {"x": gelombang, "lama": detik, ...isi naskah}}. "berkas" bawaannya suara/<nama>.wav. Berkas yang belum ada: bila naskahnya
    memuat "teks" (ucapan yang menunggu dibuat di Colab), sementara diganti hening sepanjang perkiraannya; selain itu berhenti."""
    C = {}
    for n, c in NASKAH["video"][nama].get("contoh", {}).items():
        berkas = c.get("berkas", f"suara/{n}.wav")
        f = SUMBER / nama / berkas
        if f.exists():
            x = baca_wav(f)
        elif "teks" in c or not wajib:
            x = np.zeros(int(SR * (len(c["teks"]) / 15 + 0.2 if "teks" in c else 1.5)), np.float32)
            print(f"  SEMENTARA {nama}: {berkas} belum ada, dihitung {len(x) / SR:.1f} s hening", file=sys.stderr)
        else:
            sys.exit(f"{nama}: {berkas} belum ada; jalankan videos/src/{nama}/contoh.py")
        C[n] = {"label": c.get("teks", n), **c, "berkas": berkas, "x": x, "lama": len(x) / SR}
    for n, c in C.items():
        if c.get("ikut", n) not in C:
            sys.exit(f'{nama}: contoh {n} "ikut" {c["ikut"]}, yang tidak ada')
    for p in kalimat(nama):
        for jenis, v in p["sesudah"]:
            if jenis == "putar" and v not in C:
                sys.exit(f'{nama}: [putar {v}] tidak ada di "contoh": {p["teks"]!r}')
    return C


def jadwal(P, C):
    """Isi 'mulai', 'akhir', dan 'putar' = [{nama, mulai, akhir}] tiap kalimat dari 'lama'-nya. Kembalikan panjang video (kelipatan 0,1 s)."""
    t = AWAL
    for a, b in zip(P, [*P[1:], None]):
        a["mulai"], a["akhir"], a["putar"] = t, t + a["lama"], []
        t = a["akhir"]
        for jenis, v in a["sesudah"]:
            if jenis == "diam":
                t += v
            else:
                t += NASKAH["jeda_contoh"]
                a["putar"].append(dict(nama=v, mulai=t, akhir=t + C[v]["lama"]))
                t += C[v]["lama"]
        t += EKOR if b is None else a["jeda"] if a["g"] != b["g"] else NASKAH["jeda_kalimat"]
    return math.ceil(t * 10 - 1e-6) / 10


def periksa(nama, P, durasi, C):
    """Hal yang biasanya keliru di naskah. Hanya mengingatkan."""
    V, out = NASKAH["video"][nama], []
    for i, p in enumerate(P):
        if len(p["teks"]) > 118:
            out.append(f"kalimat {i}: {len(p['teks'])} huruf, sebaiknya paling banyak 110")
        if re.search(r"\d", re.sub(r"\S*[A-Za-z]\S*", "", p["teks"])):
            out.append(f"kalimat {i}: ada angka; tulis dengan huruf")
        for q in p["putar"]:
            for t, jenis, _ in efek(nama, P):
                if q["mulai"] - 0.6 < t < q["akhir"]:
                    out.append(f"efek {jenis} di {t:.1f} s menimpa contoh {q['nama']}")
    if not 150 <= durasi <= 190:
        out.append(f"panjang {durasi:.0f} s, targetnya 150-190 s")
    for h in V.get("halaman", []):
        f = AKAR / "modules" / h["modul"] / "index.html"
        if f.exists() and (n := f.read_text(encoding="utf-8").count(h["setelah"])) != 1:
            out.append(f"halaman {h['modul']}: {h['setelah']!r} ada {n} kali, harus tepat 1")
    diputar = {q["nama"] for p in P for q in p["putar"]}
    for n in V.get("contoh", {}):
        if n not in diputar and not V["contoh"][n].get("gambar"):
            out.append(f'contoh {n} tidak pernah diputar (beri "gambar": true bila memang hanya untuk digambar)')
    for n, g in penguatan(C).items():
        if n in diputar and "ikut" not in C[n] and C[n]["x"].any() and (kurang := C[n].get("lufs", KERAS_CONTOH) - lufs(C[n]["x"][:, None] * g)) > 2.5:
            out.append(f"contoh {n} {kurang:.0f} dB lebih pelan dari sasarannya, karena puncaknya tajam; beri limiter di contoh.py bila harus terdengar keras")
    return out


def detik_sampul(nama, D):
    """Detik gambar sampul. "sampul" = [nomor kalimat, bagian 0..1] atau ["nama contoh", bagian 0..1] saat contoh itu diputar."""
    a, u = NASKAH["video"][nama]["sampul"]
    k = next(q for q in D["putar"] if q["nama"] == a) if isinstance(a, str) else D["kalimat"][a]
    return k["mulai"] + u * (k["akhir"] - k["mulai"])


def tabel(nama, P, durasi):
    bunyi = sum(q["akhir"] - q["mulai"] for p in P for q in p["putar"])
    print(f"\n{nama}: {durasi:.1f} s, {len(P)} kalimat, {P[-1]['g'] + 1} adegan; narasi {100 * sum(p['lama'] for p in P) / durasi:.0f}%, contoh suara {bunyi:.1f} s")
    for i, p in enumerate(P):
        if i == 0 or P[i - 1]["g"] != p["g"]:
            print(f"  adegan {p['g'] + 1}")
        print(f"  {i:3d} {p['mulai']:6.2f}  {p['lama']:4.1f} s  {p['teks']}")
        for q in p["putar"]:
            print(f"      {q['mulai']:6.2f}  {q['akhir'] - q['mulai']:4.1f} s  > {q['nama']}")


# ---------------------------------------------------------------- dialog.js dan contoh.js
def pecah(teks):
    """Kata seperti yang dilihat penyelaras waktu: huruf kecil, tanpa tanda baca, tanda hubung memisah kata."""
    return re.sub(r"[^\w\s]", " ", teks.lower().replace("-", " ")).split()


def waktu_kata(p, H):
    """Detik mulai tiap kata di layar. Dari penyelaras (hasil.json) bila ada; kalau tidak, dibagi menurut banyaknya huruf."""
    K, W = p["teks"].split(" "), H.get(p["kunci"], {}).get("kata") or []
    n = [len(pecah(ejaan(k, p["video"]))) for k in K]
    if sum(n) == len(W) == len(pecah(p["baca"])):
        i = np.cumsum([0, *n[:-1]])
        return [round(p["mulai"] + max(0.0, float(W[min(k, len(W) - 1)][-2]) - p.get("buang", 0)), 3) for k in i]
    j = HURUF_PER_DETIK * JEDA_TANDA
    h = np.cumsum([0, *[len(ejaan(k, p["video"])) + 1 + (j if k[-1] in ",.!?:" else 0) for k in K]])
    h = h[:-1] / (h[-1] - (j if K[-1][-1] in ",.!?:" else 0))
    return [round(p["mulai"] + 0.04 + float(u) * (p["lama"] - 0.14), 3) for u in h]


def tulis_js(nama, P, C, durasi, H):
    """dialog.js: waktu kalimat, waktu kata, dan waktu contoh. contoh.js: isi WAV contohnya, supaya gambar memakai suara yang sama."""
    D = dict(durasi=durasi, kalimat=[dict(adegan=p["g"], mulai=round(p["mulai"], 3), akhir=round(p["akhir"], 3), teks=p["teks"], kata=waktu_kata(p, H)) for p in P])
    D["putar"] = [dict(nama=q["nama"], label=C[q["nama"]]["label"], kalimat=i, mulai=round(q["mulai"], 3), akhir=round(q["akhir"], 3)) for i, p in enumerate(P) for q in p["putar"]]
    B = {n: dict(sr=SR, lama=round(c["lama"], 4), pcm=base64.b64encode((c["x"] * 32768).round().astype("<i2").tobytes()).decode()) for n, c in C.items()}
    for f, awal, isi in (("dialog.js", "window.DIALOG", D), ("contoh.js", "window.CONTOH", B)):
        (SUMBER / nama / f).write_text(f"// Dibuat tools/video/suara.py dari naskah.json dan suaranya. Jangan diedit manual.\n{awal} = {json.dumps(isi, ensure_ascii=False, separators=(',', ':'))};\n", encoding="utf-8", newline="\n")


def kira(P):
    """Panjang kalimat perkiraan dari laju bicara narator."""
    for p in P:
        p["lama"] = len(p["baca"]) / HURUF_PER_DETIK + JEDA_TANDA * len(re.findall(r"[,.!?:](?=\s)", p["baca"]))
    return P


# ---------------------------------------------------------------- pengolah suara
def db(v):
    return 10 ** (v / 20)


def lufs(x):
    """Loudness terintegrasi ITU-R BS.1770-4 untuk sinyal (n, kanal) pada 48 kHz."""
    from scipy.signal import lfilter

    if len(x) < 0.4 * SR:  # lebih pendek dari satu blok: diulang, supaya tidak tercampur hening
        x = np.tile(x, (math.ceil(0.4 * SR / len(x)), 1))
    h = int(0.1 * SR)
    e = np.zeros(max(4, math.ceil(len(x) / h)))
    for c in range(x.shape[1]):  # satu kanal sekali jalan, supaya hemat RAM
        y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x[:, c])
        y = lfilter([1.0, -2.0, 1.0], [1, -1.99004745483398, 0.99007225036621], y)
        y *= y
        y = np.add.reduceat(y, np.arange(0, len(y), h))
        e[: len(y)] += y
    z = (e[:-3] + e[1:-2] + e[2:-1] + e[3:]) / (4 * h)  # blok 400 ms, bergeser 100 ms
    L = lambda v: -0.691 + 10 * np.log10(np.maximum(v, 1e-12))
    z = z[L(z) > -70]
    if not len(z):
        return -99.0
    z = z[L(z) > L(z.mean()) - 10]
    return float(L(z.mean()))


def rapikan(x):
    """Suara narator: buang dengung rendah dan hening di ujung, haluskan tepi, samakan kerasnya. Kembalikan (x, detik yang dibuang di depan)."""
    from scipy.signal import butter, sosfiltfilt

    x = sosfiltfilt(butter(2, 75, "highpass", fs=SR, output="sos"), x).astype(np.float32)
    e = np.abs(x) > 0.012 * max(1e-6, float(np.abs(x).max()))
    a, b = int(np.argmax(e)), len(x) - int(np.argmax(e[::-1]))
    a = max(0, a - int(0.03 * SR))
    x = x[a : min(len(x), b + int(0.10 * SR))].copy()
    n = int(0.008 * SR)
    x[:n] *= np.linspace(0, 1, n)
    x[-n:] *= np.linspace(1, 0, n)
    return x * db(KERAS_NARATOR - lufs(x[:, None])), a / SR


def penguatan(C):
    """Penguatan tiap contoh. Kerasnya disamakan dengan narator, atau "lufs" di naskah (nada tinggi: -26 atau lebih pelan), dengan puncak
    paling tinggi -3 dBFS. "ikut": "nama lain" = memakai penguatan contoh itu, supaya beda keras di antara keduanya tetap terdengar."""
    G = {}
    for n, c in C.items():
        if "ikut" in c:
            continue
        kelompok = [n, *[m for m, d in C.items() if d.get("ikut") == n]]
        puncak = max(float(np.abs(C[m]["x"]).max()) for m in kelompok)
        g = min(db(c.get("lufs", KERAS_CONTOH) - lufs(c["x"][:, None])), db(PUNCAK_CONTOH) / max(puncak, 1e-6))
        G |= {m: g for m in kelompok}
    return G


PENTA = [0, 2, 4, 7, 9]


def hz(nada, akar):
    """Tangga nada pentatonik mayor; nada 0 = C5 digeser 'akar' semiton."""
    return 523.251 * 2 ** ((akar + 12 * (nada // 5) + PENTA[nada % 5]) / 12)


def nada_petik(f, lama=1.1):
    t = np.arange(int(lama * SR)) / SR
    return ((np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-9 * t)) * np.exp(-4.2 * t) * np.minimum(1, t / 0.004)).astype(np.float32)


def nada_denting(f, lama=2.4):
    t = np.arange(int(lama * SR)) / SR
    s = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-d * t) for r, a, d in [(1, 1, 2.0), (2.0, 0.45, 3.2), (2.76, 0.22, 4.6), (5.4, 0.08, 8.0)])
    return (s * np.minimum(1, t / 0.003)).astype(np.float32)


def suara_geser(r, lama=0.8):
    """Desir pelan untuk pindah adegan: derau yang pita frekuensinya naik lalu turun."""
    n = round(lama * SR)
    t = np.arange(n) / n
    d, out, lo, bp = r.standard_normal(n), np.zeros(n), 0.0, 0.0
    f = 2 * np.sin(np.pi * (250 + 1500 * np.sin(np.pi * t) ** 2) / SR)
    for i in range(n):  # filter state-variable: frekuensinya boleh berubah tiap sampel
        lo += f[i] * bp
        bp += f[i] * (d[i] - lo - 0.9 * bp)
        out[i] = bp
    return (out * np.sin(np.pi * t) ** 2).astype(np.float32)


def taruh(buf, x, t, kuat, pan=0.0):
    """Tambahkan x (mono) ke buffer stereo mulai detik t."""
    i = int(round(t * SR))
    n = min(len(x), len(buf) - i)
    if n > 0:
        buf[i : i + n, 0] += x[:n] * kuat * math.cos((pan + 1) * math.pi / 4) * math.sqrt(2)
        buf[i : i + n, 1] += x[:n] * kuat * math.sin((pan + 1) * math.pi / 4) * math.sqrt(2)


def musik(lama, akar, r):
    """Latar tenang: empat akor panjang yang saling menyilang + arpeggio jarang + gema. Tanpa sampel atau model."""
    from scipy.signal import butter, oaconvolve, sosfilt

    n = round(lama * SR)
    buf = np.zeros((n, 2), np.float32)
    akor, panjang = [[0, 4, 7, 14], [-3, 4, 7, 12], [-7, 0, 9, 16], [-5, 2, 7, 11]], 8.0  # Cadd9, Am, Fmaj7-ish, G
    dasar = 130.813 * 2 ** (akar / 12)
    for k in range(math.ceil(lama / panjang) + 1):
        A, t0, d = akor[k % 4], k * panjang - 1.5, panjang + 3.5
        t = np.arange(int(d * SR)) / SR
        selubung = np.minimum(1, t / 2.6) * np.minimum(1, (d - t) / 3.2)
        for j, s in enumerate(A):
            f = dasar * 2 ** (s / 12)
            for kiri, cent in ((-0.75, -4), (0.75, 4)):
                ff, fase = f * 2 ** (cent / 1200), r.uniform(0, 2 * np.pi, 5)
                g = sum(np.sin(2 * np.pi * ff * h * t + fase[h - 1]) / h**1.9 for h in range(1, 6)) * selubung * (1 + 0.12 * np.sin(2 * np.pi * 0.13 * t + j))
                i = max(0, int(-t0 * SR))
                taruh(buf, g[i:].astype(np.float32), max(0.0, t0), 0.10, kiri)
        for m in range(8):  # satu nada petik tiap detik, sesekali diam
            tt = k * panjang + m
            if tt < lama - 2 and r.random() < 0.72:
                s = A[[0, 2, 1, 3, 2, 1, 3, 2][m]] + 12
                taruh(buf, nada_petik(dasar * 2 ** (s / 12), 1.6), tt, 0.055 * r.uniform(0.7, 1.0), 0.55 * (-1) ** m)
    m = int(1.7 * SR)
    ir = r.standard_normal((m, 2)).astype(np.float32) * np.exp(-3.6 * np.arange(m) / SR)[:, None].astype(np.float32)
    ir = sosfilt(butter(1, 3200, fs=SR, output="sos"), ir, axis=0).astype(np.float32)
    ir /= np.sqrt((ir**2).sum(axis=0))
    lembut = butter(2, 2600, fs=SR, output="sos")
    t = np.arange(n, dtype=np.float32) / SR
    tepi = np.minimum(1, t / 1.2) * np.minimum(1, (lama - t) / 2.5)
    for c in (0, 1):
        buf[:, c] = sosfilt(lembut, 0.75 * buf[:, c] + 0.45 * oaconvolve(buf[:, c], ir[:, c])[:n]) * tepi
    return buf


def batasi(x, puncak):
    """Limiter dengan antisipasi 5 ms: puncak ditekan halus tanpa mengubah bagian lain."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    w = int(0.005 * SR) | 1
    g = np.minimum(1, puncak / np.maximum(maximum_filter1d(np.abs(x).max(axis=1), 2 * w + 1), 1e-9))
    return np.clip(x * uniform_filter1d(g, w)[:, None], -puncak, puncak)


def efek(nama, P):
    """(detik, jenis, nada). Efek di naskah menunjuk kalimat: "k" = nomornya, "u" = bagian 0..1 darinya. Desir pindah adegan otomatis."""
    for e in NASKAH["video"][nama].get("efek", []):
        for n in range(e.get("banyak", 1)):
            p = P[e["k"]]
            yield p["mulai"] + e.get("u", 0) * p["lama"] + n * e.get("tiap", 0), e["jenis"], e.get("nada", 0) + n * e.get("naik", 0)
    for a, b in zip(P, P[1:]):
        if a["g"] != b["g"]:  # di tengah jeda terakhir sebelum adegan berikutnya
            yield b["mulai"] - a["jeda"] / 2, "geser", 0


def tulis_wav(f, x, sr=SR):
    x = np.atleast_2d(x.T).T
    with wave.open(str(f), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes())


def ambil_potongan(nama):
    P = kalimat(nama)
    hilang = [p for p in P if not (POTONGAN / f"{p['kunci']}.wav").exists()]
    if hilang:
        sys.exit(f"{nama}: {len(hilang)} suara belum ada, misalnya {hilang[0]['teks']!r}. Buat dulu di Colab: python suara.py daftar")
    for p in P:
        p["x"], p["buang"] = rapikan(baca_wav(POTONGAN / f"{p['kunci']}.wav"))
        p["lama"] = len(p["x"]) / SR
    return P


def campur(nama):
    from scipy.ndimage import uniform_filter1d

    P, C, f = ambil_potongan(nama), contoh(nama), POTONGAN / "hasil.json"
    if hening := [n for n, c in C.items() if not c["x"].any() and not c.get("hening")]:  # "hening": true = memang sengaja hening
        sys.exit(f"{nama}: contoh suara belum dibuat: {', '.join(hening)}")
    H = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    lama, akar, G = jadwal(P, C), NASKAH["video"][nama].get("akar", 0), penguatan(C)
    n, r = round(lama * SR), np.random.default_rng(int(hashlib.sha1(nama.encode()).hexdigest()[:8], 16))
    out, bicara, diam = np.zeros((n, 2), np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    for p in P:
        taruh(out, p["x"], p["mulai"], 1.0)
        bicara[max(0, int((p["mulai"] - 0.25) * SR)) : int((p["akhir"] + 0.35) * SR)] = 1
        for q in p["putar"]:
            taruh(out, C[q["nama"]]["x"], q["mulai"], G[q["nama"]])
            diam[max(0, int((q["mulai"] - 0.25) * SR)) : int((q["akhir"] + 0.2) * SR)] = 1
    bicara, diam = uniform_filter1d(bicara, int(0.5 * SR)), uniform_filter1d(diam, int(0.3 * SR))
    M = musik(lama, akar, r)
    M *= db(-27 - lufs(M))
    E, geser = np.zeros((n, 2), np.float32), suara_geser(r)
    for t, jenis, nada in efek(nama, P):
        if jenis == "geser":
            taruh(E, geser, t - 0.4, 0.10)
        else:
            taruh(E, (nada_denting if jenis == "denting" else nada_petik)(hz(nada, akar)), t, 0.075 if jenis == "denting" else 0.06, 0.25 * math.sin(3 * t))
    M *= db(MUSIK_BICARA * bicara + MUSIK_CONTOH * diam)[:, None]
    E *= db(-3.0 * bicara + MUSIK_CONTOH * diam)[:, None]
    out += M
    out += E
    del M, E, bicara, diam
    out = batasi(out * db(-16 - lufs(out)), db(-1.5))
    HASIL.mkdir(parents=True, exist_ok=True)
    tulis_wav(HASIL / f"{nama}.wav", out)
    tulis_js(nama, P, C, lama, H)
    tabel(nama, P, lama)
    print(f"  -> {nama}.wav: {len(out) / SR:.1f} s, {lufs(out):.1f} LUFS, puncak {20 * math.log10(float(np.abs(out).max())):.1f} dB; waktu kata dari {'penyelaras' if all(H.get(p['kunci'], {}).get('kata') for p in P) else 'perkiraan panjang kata'}")


# ---------------------------------------------------------------- perintah
def daftar(nama):
    """Kalimat yang belum punya suara: "kunci|narator||teks|lafal" per baris (lafal hanya bila berbeda), didahului "# <video>".
    Suara dihitung sudah ada bila tersimpan di <cache>/narator/ atau di ZIP unduhan <cache>/aigen-suara/."""
    ada = {f.name for f in POTONGAN.glob("*.wav")}
    for z in (CACHE / "aigen-suara").glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            ada |= {Path(n).name for n in f.namelist()}
    L, sudah = [], set()
    for v in nama:
        P = [p for p in kalimat(v) if ("--semua" in sys.argv or f"{p['kunci']}.wav" not in ada) and not (p["kunci"] in sudah or sudah.add(p["kunci"]))]
        L += [f"# {v}"] * bool(P) + ["|".join([p["kunci"], "narator", "", p["teks"]] + ([p["baca"]] if p["baca"] != p["teks"] else [])) for p in P]
    f = CACHE / "aigen-suara.txt"
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(("\n".join(L) + "\n").encode())
    print(f"{len(sudah)} kalimat -> {f} · SHA-256 {hashlib.sha256(f.read_bytes()).hexdigest()}")
    for v in nama:
        for n, c in NASKAH["video"][v].get("contoh", {}).items():
            if "teks" in c and not (SUMBER / v / c.get("berkas", f"suara/{n}.wav")).exists():
                print(f"  contoh ucapan yang masih harus dibuat: {v}/{c.get('berkas', f'suara/{n}.wav')} | {c.get('suara', '')} | f0 {c.get('f0')} | {c['teks']}")


def butuh_ram(gb, untuk):
    """Di laptop: berhenti bila RAM bebas kurang, supaya tidak mengganggu proses lain."""
    if os.name != "nt" or "--paksa" in sys.argv:
        return
    import ctypes

    s = (ctypes.c_ulonglong * 8)()
    ctypes.cast(s, ctypes.POINTER(ctypes.c_ulong))[0] = 64
    ctypes.windll.kernel32.GlobalMemoryStatusEx(s)
    if s[2] / 2**30 < gb:
        sys.exit(f"RAM bebas {s[2] / 2**30:.1f} GB, sedangkan {untuk} butuh cadangan {gb} GB. Tunggu proses lain selesai, atau tambahkan --paksa.")


def main():
    a = sys.argv[1:]
    nama = [x for x in a[1:] if not x.startswith("--")] or list(NASKAH["video"])
    for v in nama:
        if v not in NASKAH["video"]:
            sys.exit(f"{v}: tidak ada videos/src/{v}/naskah.json berformat adegan")
    if a[:1] == ["daftar"]:
        daftar(nama)
    elif a[:1] in (["takar"], ["pratinjau"]):
        for v in nama:
            P, C = kira(kalimat(v)), contoh(v, wajib=a[0] == "pratinjau")
            durasi = jadwal(P, C)
            tabel(v, P, durasi)
            for s in periksa(v, P, durasi, C):
                print("  PERHATIKAN", s)
            if a[0] == "pratinjau" and (AKAR / "videos" / f"{v}.mp4").exists() and "--paksa" not in sys.argv:
                print(f"  DILEWATI: videos/{v}.mp4 sudah terpasang, dan dialog.js-nya berisi waktu suara yang sebenarnya. Untuk membuat ulang: --paksa")
            elif a[0] == "pratinjau":
                tulis_js(v, P, C, durasi, {})
                print(f"  -> videos/src/{v}/dialog.js dan contoh.js")
    elif a[:1] == ["campur"]:
        butuh_ram(0.8, "mencampur audio")
        for v in nama:
            campur(v)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
