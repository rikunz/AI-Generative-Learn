"""Susun suara mentah menjadi campuran akhir, dan renggangkan waktu gambar supaya menunggu ucapan.

  python videos/kit/campur.py <id> [<id> ...]          (ringan: tanpa GPU dan tanpa FFmpeg)

Masukan : videos/src/<id>/naskah.json, .work/suara-mentah/<id>/n<nomor>.flac (dari Colab), .work/suara-mentah/penutup/n0.flac,
          dan MP4 senyap (.work/video-senyap/<id>.mp4, atau videos/<id>.mp4 bila belum bersuara).
Keluaran: .work/suara/<id>/campur.wav (48 kHz stereo, -16 LUFS) dan campur.json (lama tiap frame, waktu tiap kalimat, gerak mulut).

Tiap tokoh punya tempo sendiri, sedangkan waktu di naskah dihitung untuk satu tempo. Kalimat yang lebih panjang daripada jatahnya
TIDAK dipercepat: frame di rentang kalimat itu ditampilkan lebih lama. Frame yang diam (P-frame kecil) menyerap sebagian besar tambahan
waktunya, frame yang bergerak seperempatnya, jadi animasi hanya sedikit melambat. Gambarnya sendiri tidak diubah; yang berubah hanya
tabel waktu MP4 (stts), dipasang oleh `video-rs --tempel`. Musik latar dihitung dari rumus (tanpa sampel atau model)."""
import json, math, struct, subprocess, sys
from pathlib import Path

import numpy as np, pyloudnorm as pyln, soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, oaconvolve, resample_poly, sosfilt, sosfiltfilt

AKAR = Path(__file__).resolve().parents[2]
SRC, MENTAH, HASIL, SENYAP = AKAR / "videos/src", AKAR / ".work/suara-mentah", AKAR / ".work/suara", AKAR / ".work/video-senyap"
SR, FPS, TS = 48000, 30, 90000
JARAK = .30                     # hening paling sedikit antara dua kalimat (detik)
PENJELAS = "hening"
meter = pyln.Meter(SR)
db = lambda v: 10 ** (v / 20)


def ukuran_frame(f):
    """Ukuran byte tiap frame dari tabel stsz trek video: petunjuk murah frame mana yang diam."""
    b = f.read_bytes()

    def cari(jalur, i, j):
        while i + 8 <= j:
            n, k = struct.unpack(">I4s", b[i:i + 8])
            if n < 8:
                return None
            if k == jalur[0]:
                r = (i + 8, i + n) if len(jalur) == 1 else cari(jalur[1:], i + 8, i + n)
                if r:
                    return r
            i += n
    a, _ = cari([b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsz"], 0, len(b))
    n = struct.unpack(">I", b[a + 8:a + 12])[0]
    return np.array(struct.unpack(f">{n}I", b[a + 12:a + 12 + 4 * n]), float)


def renggang(ukuran, narasi, adegan, lama):
    """(tik tiap frame pada 90 kHz, waktu baru tiap batas frame, faktor renggang tiap kalimat)."""
    n, u = len(ukuran), ukuran.copy()
    for i in range(0, n, 4 * FPS):
        u[i] = u[i + 1] if i + 1 < n else u[i - 1]                    # keyframe selalu besar walau gambarnya diam
    gerak = np.clip(np.log(np.maximum(u, 1) / 400) / np.log(20), 0, 1)     # 0: <= 400 B (diam), 1: >= 8 KB (bergerak)
    w = uniform_filter1d(1 - .75 * gerak, 9, mode="nearest")
    skala, faktor = np.ones(n), []
    for k, (q, d) in enumerate(zip(narasi, lama, strict=True)):
        ujung = min([a for a in adegan if a > q["mulai"] + .01] + [n / FPS + .05]) - .05
        if k + 1 < len(narasi):
            ujung = min(ujung, narasi[k + 1]["mulai"] - JARAK)
        a, b = int(math.ceil(q["mulai"] * FPS)), int(ujung * FPS)
        ada = ujung - q["mulai"]
        assert b - a > 5, f"kalimat {k}: ruangnya kurang dari 0,2 detik"
        if d > ada:
            skala[a:b] += (d - ada) * FPS * w[a:b] / w[a:b].sum()
        faktor.append(round(max(1., d / ada), 2))
    t = np.concatenate([[0], np.cumsum(skala)]) / FPS
    tik = np.round(t * TS).astype(np.int64)
    return np.diff(tik), tik / TS, faktor


def muat(f, target=-18.):
    """Satu kalimat: mono 48 kHz, tanpa dengung rendah, ujung halus, keras yang sama."""
    x, s = sf.read(f, dtype="float32", always_2d=True)
    x = x.mean(1)
    if s != SR:
        g = math.gcd(s, SR); x = resample_poly(x, SR // g, s // g)
    x = sosfiltfilt(butter(2, 70, "highpass", fs=SR, output="sos"), x).astype(np.float32)
    n = int(.01 * SR); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
    return x * db(target - meter.integrated_loudness(np.tile(x, max(1, math.ceil(.5 * SR / len(x))))))


def musik(n, dur, benih):
    """Latar tenang: akor sinus yang berganti tiap 8 detik, digaungkan dan ditumpulkan."""
    r = np.random.default_rng(benih); mus = np.zeros((n, 2), np.float32); naik = benih % 5 - 2; P = 8.
    akor = [[0, 7, 12, 16], [-3, 4, 12, 16], [-7, 5, 9, 12], [-5, 2, 7, 14]]
    for k in range(math.ceil(dur / P) + 1):
        t0 = k * P - 1.5; d = P + 3.5; tt = np.arange(int(d * SR)) / SR; env = np.minimum(1, tt / 2.6) * np.minimum(1, (d - tt) / 3.2)
        for s in akor[k % 4]:
            for ch in (0, 1):
                f = 130.813 * 2 ** ((s + naik + (ch - .5) * .07) / 12)
                g = sum(np.sin(2 * np.pi * f * h * tt + r.uniform(0, 6.28)) / h ** 1.9 for h in range(1, 5)) * env * .1
                i0 = max(0, int(-t0 * SR)); j = max(0, int(t0 * SR)); m = min(len(g) - i0, n - j)
                if m > 0:
                    mus[j:j + m, ch] += g[i0:i0 + m]
    ir = r.standard_normal((int(1.6 * SR), 2)) * np.exp(-3.8 * np.arange(int(1.6 * SR)) / SR)[:, None]; ir /= np.sqrt((ir ** 2).sum(0)); lp = butter(2, 2200, fs=SR, output="sos")
    for c in (0, 1):
        mus[:, c] = sosfilt(lp, .75 * mus[:, c] + .45 * oaconvolve(mus[:, c], ir[:, c])[:n])
    q = np.arange(n) / SR
    mus *= (np.minimum(1, q / 1.2) * np.minimum(1, (dur - q) / 2.2))[:, None]
    return mus * db(-31 - meter.integrated_loudness(mus))


def susun(id, naskah=None, mentah=None, tutup=None, hasil=None):
    """Lokasi bawaan bisa diganti, misalnya untuk video contoh yang tidak boleh menimpa video terpasang."""
    N = json.loads(Path(naskah or SRC / id / "naskah.json").read_text("utf-8")); Q = N["narasi"]; mentah = Path(mentah or MENTAH / id); solo = all(q["oleh"] == "narator" for q in Q)
    adegan = json.loads(subprocess.run(["node", str(AKAR / "tools/naskah.mjs"), "adegan", id], capture_output=True, text=True, encoding="utf-8", check=True).stdout)[id]
    suara = [muat(mentah / f"n{k}.flac") for k in range(len(Q))]; tutup = muat(tutup or MENTAH / ("penutup-narator/n0.flac" if solo else "penutup/n0.flac"))
    lama = [len(x) / SR for x in suara]
    senyap = SENYAP / f"{id}.mp4"
    ukuran = ukuran_frame(senyap if senyap.exists() else AKAR / f"videos/{id}.mp4"); assert len(ukuran) == round(N["durasi"] * FPS), (id, len(ukuran))
    tik, t, faktor = renggang(ukuran, Q, adegan, lama)
    mulai = [float(np.interp(q["mulai"] * FPS, np.arange(len(t)), t)) for q in Q]
    mulai_tutup = max(t[-1] + .15, mulai[-1] + lama[-1] + .45)
    isi = [*zip(mulai, suara, [q["oleh"] for q in Q]), (mulai_tutup, tutup, "narator" if solo else PENJELAS)]
    dur = math.ceil((mulai_tutup + len(tutup) / SR + .9) * FPS) / FPS; n = int(round(dur * SR))
    vok, segs = np.zeros((n, 2), np.float32), []
    for a, v, o in isi:
        i = int(a * SR); geser = 0 if o == "narator" else -.10 if o == PENJELAS else .10     # narator tunggal di tengah; dua tokoh: penjelas sedikit ke kiri, penanya ke kanan
        vok[i:i + len(v), 0] += v[:n - i] * (1 - geser) ** .5; vok[i:i + len(v), 1] += v[:n - i] * (1 + geser) ** .5
        segs.append((a, a + len(v) / SR))
    mus, turun = musik(n, dur, sum(map(ord, id))), np.zeros(n)
    for a, b in segs:
        turun[max(0, int((a - .25) * SR)):int((b + .3) * SR)] = 1
    mus *= db(-6 * uniform_filter1d(turun, int(.5 * SR)))[:, None]             # musik mengecil saat ada ucapan
    out = vok + mus; out *= db(-16 - meter.integrated_loudness(out))
    w = int(.005 * SR) | 1; pk = db(-1.5); g = np.minimum(1, pk / np.maximum(maximum_filter1d(np.abs(out).max(1), 2 * w + 1), 1e-9))
    out = np.clip(out * uniform_filter1d(g, w)[:, None], -pk, pk)
    # bukti bahwa tiap kalimat utuh dan berada di waktunya: korelasi campuran dengan suara aslinya
    utuh = [float(np.corrcoef(out[int(a * SR):int(a * SR) + len(v)].sum(1)[:len(v)], v[:max(0, n - int(a * SR))])[0, 1]) for a, v, _ in isi]
    d = Path(hasil or HASIL / id); d.mkdir(parents=True, exist_ok=True)
    sf.write(d / "campur.wav", out, SR, subtype="PCM_16")
    langkah = []
    for v in tik.tolist():
        if langkah and langkah[-1][1] == v:
            langkah[-1][0] += 1
        else:
            langkah.append([1, v])
    mulut = []
    for _, v, _ in isi:
        e = np.sqrt([float((v[i:i + SR // FPS] ** 2).mean()) for i in range(0, len(v), SR // FPS)]); mulut.append([round(float(x), 2) for x in np.clip(e / (np.percentile(e, 92) + 1e-9), 0, 1)])
    tumpang = [k for k, (x, y) in enumerate(zip(segs, segs[1:])) if x[1] > y[0] + .01]
    J = dict(id=id, durasi_asal=N["durasi"], durasi_gambar=round(float(t[-1]), 3), durasi=round(dur, 3), lufs=round(meter.integrated_loudness(out), 2), puncak=round(float(np.abs(out).max()), 3),
             kalimat=[[round(a, 3), round(b, 3), o] for (a, b), (_, _, o) in zip(segs, isi)], faktor=faktor, utuh_terendah=round(min(utuh), 4), tumpang=tumpang, langkah=langkah, mulut=mulut)
    (d / "campur.json").write_text(json.dumps(J), "utf-8")
    print(f"{id}: gambar {N['durasi']} -> {t[-1]:.1f} s, total {dur:.1f} s, renggang terbesar {max(faktor):.2f}x, {J['lufs']} LUFS, puncak {J['puncak']}, kalimat utuh >= {min(utuh):.3f}, tumpang tindih {tumpang or 'tidak ada'}")
    return J


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for i in sys.argv[1:]:
        susun(i)
