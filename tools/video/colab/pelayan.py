"""Pelayan suara: model VoxCPM2 + Whisper tetap di memori, mengerjakan tugas/*.py satu per satu (urut nama).
Isi satu tugas biasanya hanya:  suarakan("v-id")   -> membaca <id>/naskah.json, menulis <id>/suara/*.wav dan <id>/suara/hasil.json"""
import glob, json, os, re, time, traceback
from difflib import SequenceMatcher
import librosa, numpy as np, soundfile as sf, torch
from transformers import pipeline
from voxcpm import VoxCPM
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
M = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); SR = M.tts_model.sample_rate; log("model siap", SR)
def percepat_t4(M):
    """T4 tidak mendukung bf16 di torch.compile, jadi akselerasi model dilewati. Dengan fp16 dan kompilasi ulang: 3,1 kali lebih cepat,
    lama ucapan dan F0 sama, beda warna suara paling besar 1,2 dB (diuji 28 Des 2026). Pemanasan sekali, 4 menit."""
    tm = M.tts_model
    for lm in (tm.base_lm, tm.residual_lm): lm.__dict__.pop("forward_step", None)
    tm.feat_encoder = tm._feat_encoder_raw; e = tm.feat_decoder.estimator; tm.feat_decoder.estimator = getattr(e, "_orig_mod", e)
    torch._dynamo.reset()                                  # tanpa ini tanda "lewati" dari percobaan bf16 ikut terbawa dan torch.compile gagal
    with torch.no_grad():
        for n, m in tm.named_children():
            if n != "audio_vae": m.to(torch.float16)
        for q in tm.parameters(recurse=False): q.data = q.data.to(torch.float16)
    tm.config.dtype = "float16"
    for lm in (tm.base_lm, tm.residual_lm): lm.setup_cache(1, tm.config.max_length, tm.device, torch.float16)
    tm.optimize(); torch.cuda.empty_cache(); torch.manual_seed(1); M.generate(text="Ini pemanasan pertama untuk format baru.", cfg_value=2.0, inference_timesteps=10)
if "T4" in torch.cuda.get_device_name(0): percepat_t4(M); log("mode cepat T4 siap")
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", dtype=torch.float16, device=0); log("whisper siap")
SATUAN = "nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas".split()
def bilang(n):
    if n < 12: return SATUAN[n]
    if n < 20: return SATUAN[n - 10] + " belas"
    if n < 100: return SATUAN[n // 10] + " puluh" + (" " + bilang(n % 10) if n % 10 else "")
    if n < 200: return "seratus" + (" " + bilang(n - 100) if n > 100 else "")
    if n < 1000: return SATUAN[n // 100] + " ratus" + (" " + bilang(n % 100) if n % 100 else "")
    if n < 2000: return "seribu" + (" " + bilang(n - 1000) if n > 1000 else "")
    if n < 10**6: return bilang(n // 1000) + " ribu" + (" " + bilang(n % 1000) if n % 1000 else "")
    return bilang(n // 10**6) + " juta" + (" " + bilang(n % 10**6) if n % 10**6 else "")
def kata(s):
    s = re.sub(r"(?<=\d)\.(?=\d{3})", "", s.lower().replace("-", " ").replace("%", " persen")); s = re.sub(r"(\d+),(\d+)", lambda m: bilang(int(m[1])) + " koma " + " ".join(bilang(int(c)) for c in m[2]), s)
    return " ".join(re.sub(r"[^\w\s]", " ", re.sub(r"\d+", lambda m: bilang(int(m[0])), s)).split())
def dengar(w): return asr({"raw": librosa.resample(w, orig_sr=SR, target_sr=16000), "sampling_rate": 16000}, generate_kwargs={"language": "indonesian", "task": "transcribe"})["text"].strip()
def nilai(w, teks): h = dengar(w); return SequenceMatcher(None, kata(teks), kata(h)).ratio(), h
def f0semua(w): f, v, _ = librosa.pyin(librosa.resample(w, orig_sr=SR, target_sr=16000), fmin=65, fmax=600, sr=16000); return f[v]
def f0med(w): f = f0semua(w); return float(np.nanmedian(f)) if len(f) else 0.
def buat(teks, seeds, awal="", f0=None, lafal=None, cukup=9, **kw):
    """Versi terbaik dari beberapa seed: (cocok, gelombang, terdengar, seed, nilai, F0). Berhenti setelah 'cukup' versi yang lolos."""
    best, lolos = None, 0
    for s in seeds:
        torch.manual_seed(s); w = np.asarray(M.generate(text=awal + (lafal or teks), cfg_value=2.0, inference_timesteps=10, **kw), np.float32).ravel(); w, _ = librosa.effects.trim(w, top_db=38)
        r, h = nilai(w, teks); F = f0med(w); n = r - (0 if f0 is None or f0[0] <= F <= f0[1] else .5); log(f"  seed {s}: cocok {r:.0%} F0 {F:.0f} Hz {len(w)/SR:.1f} s | {h}")
        if best is None or n > best[4] + .005: best = (r, w, h, s, n, F)
        lolos += n >= .97
        if lolos >= cukup: break
    return best
def narator():
    """(rekaman acuan, transkrip, rentang F0) suara video pertama. Jangan dirancang ulang: seed yang sama bisa menghasilkan suara lain."""
    return "kit/narator.wav", json.load(open("kit/narator.json", encoding="utf-8"))["teks"], (88, 165)
def narasi(teks, lafal=None, seeds=(7, 21), cadangan=(42, 63, 84)):
    w, ref, f0 = narator(); kw = dict(f0=f0, lafal=lafal, reference_wav_path=w, prompt_wav_path=w, prompt_text=ref); r = buat(teks, seeds, cukup=1, **kw)
    if r[4] < .95: q = buat(teks, cadangan, cukup=1, **kw); r = q if q[4] > r[4] else r
    return r
def lurus(w, teks):
    """Forced alignment: [[huruf, detik_mulai, detik_selesai, skor], ...] dan emisi CTC (T x 29 label) model MMS_FA."""
    import torchaudio
    B = torchaudio.pipelines.MMS_FA; A = B.get_model().cuda().eval(); x = librosa.resample(w, orig_sr=SR, target_sr=16000)
    with torch.inference_mode(): em, _ = A(torch.tensor(x)[None].cuda())
    sp = B.get_aligner()(em[0].cpu(), B.get_tokenizer()(kata(teks).split())); r = len(x) / 16000 / em.shape[1]
    out = [[c, round(s.start * r, 3), round(s.end * r, 3), round(float(s.score), 3)] for q, ss in zip(kata(teks).split(), sp) for c, s in zip(q, ss)]; E = em[0].float().cpu().numpy(); del A; torch.cuda.empty_cache(); return out, E, list(B.get_labels())
def suarakan(id):
    N = json.load(open(f"{id}/naskah.json")); d = f"{id}/suara"; os.makedirs(d, exist_ok=True); H = {"narasi": [], "contoh": {}}
    for nama, c in N.get("contoh", {}).items():
        if c.get("buatan"): continue
        r = narasi(c["teks"], c.get("lafal")) if c.get("suara") == "narator" else buat(c["teks"], c.get("seeds", [14, 33, 2, 8]), c["suara"], tuple(c["f0"]) if c.get("f0") else None, c.get("lafal"), cukup=2)
        w = np.concatenate([np.zeros(int(.04 * SR), np.float32), r[1], np.zeros(int(.04 * SR), np.float32)]); sf.write(f"{d}/{nama}.wav", w, SR); H["contoh"][nama] = dict(teks=c["teks"], cocok=r[0], dengar=r[2], seed=r[3], F0=r[5], lama=len(w) / SR)
        if c.get("lurus"):
            h, E, L = lurus(w, c["teks"]); H["contoh"][nama]["huruf"] = h; np.savez_compressed(f"{d}/{nama}.emisi.npz", logp=E, label=np.array(L))
        log(f"== contoh {nama}: {r[0]:.0%} F0 {r[5]:.0f}")
    for i, q in enumerate(N["narasi"]):
        r = narasi(q["teks"], q.get("lafal")); sf.write(f"{d}/n{i:02d}.wav", r[1], SR); H["narasi"].append(dict(cocok=r[0], dengar=r[2], seed=r[3], F0=r[5], lama=len(r[1]) / SR)); log(f"== {id} {i}: {r[0]:.0%} F0 {r[5]:.0f}{'  PERIKSA' if r[4] < .95 else ''}")
    json.dump(H, open(f"{d}/hasil.json", "w"), ensure_ascii=False, indent=1); open(f"log/{id}.suara.ok", "w").close()
def dengar_campuran(id):
    d = json.loads(open(f"{id}/data.js").read()[12:-1]); x, _ = sf.read(f"{id}/suara/campur.wav", dtype="float32"); x = x.mean(1); N = json.load(open(f"{id}/naskah.json")); hs = []
    for i, (a, b) in enumerate(d["segs"]): r, h = nilai(x[max(0, int((a - .1) * SR)):int((b + .25) * SR)], N["narasi"][i]["teks"]); hs.append(r); log(f"campuran {id} {i}: {r:.0%} | {h}")
    log(f"CAMPURAN {id} terendah {min(hs):.0%}"); open(f"log/{id}.dengar.ok", "w").close()
sudah = set(); log("PELAYAN SIAP"); open("log/pelayan.ok", "w").close()
while not os.path.exists("tugas/berhenti"):
    for f in sorted(glob.glob("tugas/*.py")):
        if f in sudah: continue
        sudah.add(f); log("mulai", f)
        try: exec(open(f).read(), globals()); log("BERES", f)
        except Exception: traceback.print_exc(); log("GAGAL", f)
    time.sleep(.5)
