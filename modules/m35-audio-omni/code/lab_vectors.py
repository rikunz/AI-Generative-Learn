"""lab_vectors.py — inti simulator lab latensi, Thinker-Talker, dan full-duplex (M35).

Fungsi di sini adalah acuan Python untuk labs.js (lab-latensi-suara, lab-thinker-talker, lab-duplex-3d);
selftest halaman membandingkan angka JavaScript dengan keluaran skrip ini.
Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\lab_vectors.py
Tingkat verifikasi: [dijalankan] (pustaka standar saja, < 1 detik).
Sumber angka masukan: tabel latensi Pipecat/Daily (voiceaiandvoiceagents.com), Tabel 2 Qwen3-Omni (arXiv 2509.17765),
konstanta Moshi (arXiv 2410.00037); semua dibuka riset R35 pada 24 Des 2026.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- latensi
PIPECAT = [("macOS mic input", 40), ("opus encoding", 21), ("network stacks and transit", 10), ("packet handling", 2),
           ("jitter buffer", 40), ("opus decoding", 1), ("transcription and endpointing", 300), ("llm ttfb", 650),
           ("sentence aggregation", 20), ("tts ttfb", 120), ("opus encoding", 21), ("packet handling", 2),
           ("network stacks and transit", 10), ("jitter buffer", 40), ("opus decoding", 1), ("macOS speaker output", 15)]


def waterfall(tahap):
    """Batang berurutan: tiap tahap mulai saat tahap sebelumnya selesai. -> (bar, total)."""
    t, bar = 0.0, []
    for nama, d in tahap:
        bar.append((nama, t, t + d))
        t += d
    return bar, t


def berantai(naik=114, eot_asr=300, llm=650, agregasi=20, tts=120, turun=89):
    return waterfall([("audio naik", naik), ("endpointing + ASR", eot_asr), ("LLM TTFB", llm),
                      ("agregasi", agregasi), ("TTS TTFB", tts), ("audio turun", turun)])[1]


def langsung(naik=114, eot=500, model=234, turun=89):
    return waterfall([("audio naik", naik), ("endpointing", eot), ("model audio pertama", model), ("audio turun", turun)])[1]


def agregasi_ms(n_token, laju):
    return 1000.0 * n_token / max(1.0, laju)


# ---------------------------------------------------------------- Thinker-Talker
def thinker_talker(t_pre=72, ttft_th=88, r_think=75.0, n_lead=1, ttft_ta=57, r_talk=140.0, t_mtp=14,
                   C=1, L=0, t_dec=3, s_text=3.5, n_frame=60, frame_ms=80.0):
    t_frame = 1000.0 / r_talk + t_mtp                                  # waktu membuat 1 frame berikutnya
    t_text = lambda m: t_pre + ttft_th + (m - 1) * 1000.0 / r_think    # token teks ke-m tersedia
    need = lambda k: max(1, math.ceil(k * frame_ms / 1000.0 * s_text - 1e-9)) + (n_lead - 1)
    ready = [0.0] * (n_frame + 1)
    ready[1] = t_text(need(1)) + ttft_ta + t_mtp
    for k in range(2, n_frame + 1):
        ready[k] = max(ready[k - 1], t_text(need(k))) + t_frame
    play, stall, prev_end = [], 0.0, None
    for i in range(1, math.ceil(n_frame / C) + 1):
        dec = ready[min(n_frame, (i + L) * C)] + t_dec                  # potongan i butuh lookahead L potongan
        start = dec if prev_end is None else max(dec, prev_end)
        if prev_end is not None:
            stall += max(0.0, dec - prev_end)
        dur = (min(n_frame, i * C) - (i - 1) * C) * frame_ms
        play.append((i, start, start + dur))
        prev_end = start + dur
    return dict(ttfa=play[0][1], t_frame=t_frame, stall=stall, selesai=prev_end, rt_ok=t_frame <= frame_ms,
                ready=ready[1:6])


KONK = {4: dict(t_pre=94, ttft_th=468, r_think=63, ttft_ta=145, r_talk=125, t_mtp=16, t_dec=5),
        6: dict(t_pre=100, ttft_th=673, r_think=53, ttft_ta=376, r_talk=110, t_mtp=18, t_dec=5)}


# ---------------------------------------------------------------- full-duplex (Moshi)
FRAME_S, Q, TAU = 0.08, 8, 1


def fr(t):
    return round(t / FRAME_S)


def isi(jalur, a, b):
    for k in range(fr(a), min(len(jalur), fr(b))):
        jalur[k] = 1


def duplex(skenario, reaksi=2, mode="full", vad_hening=0.5, deteksi=3, panjang_s=6.0):
    """Skenario M35 §7.3. mode 'full': model memodelkan dua aliran; 'half': aturan VAD (pembanding)."""
    n = fr(panjang_s)
    user, model = [0] * n, [0] * n
    info = {}
    if skenario == "giliran":
        isi(user, 0.4, 2.4)
        mulai = 2.4 + (reaksi * FRAME_S if mode == "full" else vad_hening)
        isi(model, mulai, mulai + 2.64)                     # jawaban 33 frame (2,64 s)
        info["jeda_s"] = round(mulai - 2.4, 4)
        info["model_mulai_s"] = round(mulai, 4)
    elif skenario == "sela":
        isi(model, 0.4, 4.0)                                # rencana bicara model
        isi(user, 2.0, 3.6)                                 # pengguna menyela
        henti = 2.0 + (reaksi if mode == "full" else deteksi) * FRAME_S
        for k in range(fr(henti), fr(4.0)):
            model[k] = 0                                    # model berhenti
        mulai = 3.6 + (2 * FRAME_S if mode == "full" else vad_hening)
        isi(model, mulai, mulai + 1.84)                     # jawaban 23 frame (1,84 s)
        info["waktu_berhenti_s"] = round(henti - 2.0, 4)
    elif skenario == "backchannel":
        isi(user, 0.4, 4.4)
        if mode == "full":
            isi(model, 1.6, 1.84)                           # "mhm" tanpa mengambil giliran
        mulai = 4.4 + (reaksi * FRAME_S if mode == "full" else vad_hening)
        isi(model, mulai, mulai + 1.28)                     # jawaban 16 frame (1,28 s)
    overlap = sum(1 for k in range(n) if user[k] and model[k])
    info.update(frame=n, token_per_langkah=2 * Q + 1, token_total=n * (2 * Q + 1), token_per_detik=(2 * Q + 1) / FRAME_S,
                frame_bicara_user=sum(user), frame_bicara_model=sum(model), overlap_s=round(overlap * FRAME_S, 4),
                latensi_teoretis_ms=round(1000 * (FRAME_S + TAU * FRAME_S)))
    return user, model, info


def monolog(kata, n_frame):
    """Teks batin: kata ke-j di frame round(mulai_j/0.08), token kata berurutan, EPAD di frame sebelumnya bila masih PAD."""
    T = ["PAD"] * n_frame
    for j, (mulai, n_tok) in enumerate(kata):
        f0 = fr(mulai)
        if j > 0 and 0 <= f0 - 1 < n_frame and T[f0 - 1] == "PAD":
            T[f0 - 1] = "EPAD"
        for t in range(n_tok):
            if f0 + t < n_frame:
                T[f0 + t] = "W"
    pad, epad, w = T.count("PAD"), T.count("EPAD"), T.count("W")
    return dict(frame=n_frame, pad=pad, epad=epad, token_kata=w, frac_pad=round(pad / n_frame, 4))


if __name__ == "__main__":
    print("== Pipecat waterfall == total", waterfall(PIPECAT)[1])
    print("berantai default", berantai(), "| LLM TTFB 300:", berantai(llm=300), "| endpointing 800:", berantai(eot_asr=800))
    print("agregasi 8 token @60 tok/s =", round(agregasi_ms(8, 60), 4), "ms")
    print("langsung (VAD 500 + Qwen3-Omni 234):", langsung(), "| VAD 200:", langsung(eot=200),
          "| full-duplex Moshi praktik (eot 0, model 200):", langsung(eot=0, model=200),
          "| Qwen3-Omni 4 konkurensi (728):", langsung(model=728))
    kasus = [("default Qwen3-Omni 1 konkurensi", {}), ("4 konkurensi", KONK[4]), ("6 konkurensi", KONK[6]),
             ("chunk 4 frame", dict(C=4)), ("chunk 4 + lookahead 1", dict(C=4, L=1)), ("n_lead 5 token teks", dict(n_lead=5)),
             ("Thinker lambat 2 tok/s", dict(r_think=2.0)), ("Talker lambat 15 tok/s", dict(r_talk=15.0))]
    for nama, kw in kasus:
        r = thinker_talker(**kw)
        print(f"{nama:32s} TTFA={r['ttfa']:.4f} ms  t_frame={r['t_frame']:.4f}  stall={r['stall']:.4f}  "
              f"selesai={r['selesai']:.4f}  rt_ok={r['rt_ok']}  ready[1..5]={[round(x, 4) for x in r['ready']]}")
    for sk, kw in [("giliran", {}), ("sela", {}), ("sela", dict(reaksi=4)), ("backchannel", {}),
                   ("giliran", dict(mode="half")), ("sela", dict(mode="half")), ("backchannel", dict(mode="half"))]:
        u, m, info = duplex(sk, **kw)
        selama = sum(1 for k in range(len(u)) if u[k] and m[k])
        print(f"duplex {sk:11s} {str(kw):22s}", info, "| frame model selama pengguna bicara:", selama)
    print("teks batin contoh:", monolog([(0.0, 1), (0.48, 2), (0.96, 1), (1.36, 2), (1.92, 1), (2.32, 3)], 42))
