"""Pelayan suara di Colab (T4): VoxCPM2 + Whisper tetap di memori, mengerjakan tugas/*.json satu per satu (urut nama).

Tugas : {"id": "v-…", "kalimat": [[nomor, tokoh, teks, lafal atau null], …]}
Hasil : keluar/<id>.zip berisi n<nomor>.flac (48 kHz mono) dan hasil.json; campuran dan waktu gambarnya dikerjakan videos/kit/campur.py di laptop.
Tokoh : kit/tokoh/<nama>.wav + .json, suara RANCANGAN VoxCPM2 dari deskripsi teks (katalog kursus AI Voice), bukan rekaman orang."""
import glob, json, os, re, time, traceback, zipfile
from difflib import SequenceMatcher
import librosa, numpy as np, soundfile as sf, torch
from transformers import pipeline
from voxcpm import VoxCPM

os.chdir("/content/n"); t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
def muat(): return VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
def percepat_t4(M):
    """fp16 + torch.compile untuk T4 (T4 tidak mendukung bf16 di torch.compile). Resep dan uji dari kursus AI Voice, 28 Des 2026: 3,1 kali
    lebih cepat, lama ucapan dan nada sama, beda warna suara paling besar 1,2 dB. Pemanasan sekali, +-4 menit."""
    tm = M.tts_model
    for lm in (tm.base_lm, tm.residual_lm): lm.__dict__.pop("forward_step", None)
    tm.feat_encoder = tm._feat_encoder_raw; e = tm.feat_decoder.estimator; tm.feat_decoder.estimator = getattr(e, "_orig_mod", e); torch._dynamo.reset()
    with torch.no_grad():
        for n, m in tm.named_children():
            if n != "audio_vae": m.to(torch.float16)
        for q in tm.parameters(recurse=False): q.data = q.data.to(torch.float16)
    tm.config.dtype = "float16"
    for lm in (tm.base_lm, tm.residual_lm): lm.setup_cache(1, tm.config.max_length, tm.device, torch.float16)
    tm.optimize(); torch.cuda.empty_cache(); torch.manual_seed(1); M.generate(text="Ini pemanasan pertama untuk format baru.", cfg_value=2.0, inference_timesteps=10)
M = muat(); SR = M.tts_model.sample_rate; log("model siap", SR)
if torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0):
    try: percepat_t4(M); log("mode cepat T4 siap")
    except Exception as e: log("mode cepat gagal, kembali ke mode biasa:", type(e).__name__, e); del M; torch.cuda.empty_cache(); M = muat()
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
    if n < 10**9: return bilang(n // 10**6) + " juta" + (" " + bilang(n % 10**6) if n % 10**6 else "")
    return bilang(n // 10**9) + " miliar" + (" " + bilang(n % 10**9) if n % 10**9 else "")
def kata(s):
    s = re.sub(r"rp\s?([\d.,]*\d)", r"\1 rupiah", s.lower())                                          # Whisper menulis "Rp500", "-8", "+2", "1/10"
    s = re.sub(r"(?<![\w,.])[-−](?=\d)", "minus ", s); s = re.sub(r"\+\s?(?=\d)", "plus ", s); s = re.sub(r"\b1/(\d+)", lambda m: "seper" + bilang(int(m[1])), s)
    s = re.sub(r"(?<=\d)\.(?=\d{3})", "", s.replace("-", " ").replace("%", " persen"))
    s = re.sub(r"(\d+),(\d+)", lambda m: bilang(int(m[1])) + " koma " + " ".join(bilang(int(c)) for c in m[2]), s)
    return " ".join(re.sub(r"[^\w\s]", " ", re.sub(r"\d+", lambda m: " " + bilang(int(m[0])) + " ", s)).split())
def rapat(s): return kata(s).replace(" ", "")          # tanpa spasi: "layernorm" = "layer norm"
def dengar(w): return asr({"raw": librosa.resample(w, orig_sr=SR, target_sr=16000), "sampling_rate": 16000}, generate_kwargs={"language": "indonesian", "task": "transcribe"})["text"].strip()
def cocok(teks, h): return SequenceMatcher(None, rapat(teks), rapat(h), autojunk=False).ratio()
def f0med(w):
    f, v, _ = librosa.pyin(librosa.resample(w, orig_sr=SR, target_sr=16000), fmin=65, fmax=600, sr=16000); f = f[v]
    return float(np.nanmedian(f)) if len(f) else 0.

def ucap(teks, oleh, lafal=None, seeds=(7, 21, 42, 63, 84)):
    """Versi terbaik satu kalimat; berhenti di versi pertama yang jelas (>= 97%), senada dengan acuannya, dan tidak terburu-buru."""
    a = f"kit/tokoh/{oleh}.wav"; A = json.load(open(a[:-3] + "json", encoding="utf-8")); best = None
    for i, s in enumerate(seeds):
        torch.manual_seed(s); w = np.asarray(M.generate(text=lafal or teks, cfg_value=2.0, inference_timesteps=10, reference_wav_path=a, prompt_wav_path=a, prompt_text=A["teks"]), np.float32).ravel()
        w = librosa.effects.trim(w, top_db=38)[0]; h = dengar(w); r = cocok(teks, h); F = f0med(w); laju = len(teks) / (len(w) / SR)
        n = r - (.3 if not .65 < F / A["F0"] < 1.5 else 0) - .02 * max(0, laju - A.get("laju_maks", 18)); log(f"  {oleh} seed {s}: {r:.0%} F0 {F:.0f} {len(w)/SR:.2f} s {laju:.1f} huruf/s | {h}")
        if best is None or n > best["nilai"] + .002: best = dict(nilai=n, w=w, cocok=r, dengar=h, seed=s, F0=F)
        if best["nilai"] >= .97 or (i >= 2 and best["nilai"] >= .95): break
    return best

def kerjakan(q):
    id = q["id"]; os.makedirs(f"{id}/suara", exist_ok=True); fh = f"{id}/suara/hasil.json"; lama = {h["nomor"]: h for h in json.load(open(fh))} if os.path.exists(fh) else {}; H = []
    for no, oleh, teks, lafal in q["kalimat"]:
        f, s = f"{id}/suara/n{no}.flac", lama.get(no)
        if s and [s["oleh"], s["teks"], s["lafal"]] == [oleh, teks, lafal] and not s["periksa"] and os.path.exists(f): H.append(s); continue        # sudah jadi dan tidak berubah
        b = ucap(teks, oleh, lafal); sf.write(f, b["w"], SR, subtype="PCM_16"); H.append(dict(nomor=no, oleh=oleh, teks=teks, lafal=lafal, dengar=b["dengar"], cocok=round(b["cocok"], 4), F0=round(b["F0"], 1), seed=b["seed"], lama=round(len(b["w"]) / SR, 3), periksa=b["nilai"] < .95)); log(f"== {id} {no} {oleh}: {b['cocok']:.0%}{' PERIKSA' if b['nilai'] < .95 else ''}")
        json.dump(H + [v for k, v in lama.items() if k not in {h["nomor"] for h in H}], open(fh, "w"), ensure_ascii=False)
    json.dump(H, open(fh, "w"), ensure_ascii=False, indent=1); os.makedirs("keluar", exist_ok=True)
    with zipfile.ZipFile(f"keluar/{id}.zip.tmp", "w") as z: [z.write(f"{id}/suara/n{h['nomor']}.flac", f"n{h['nomor']}.flac") for h in H]; z.write(fh, "hasil.json")
    os.replace(f"keluar/{id}.zip.tmp", f"keluar/{id}.zip"); log(f"JADI {id}: {len(H)} kalimat, terendah {min(h['cocok'] for h in H):.0%}")

os.makedirs("log", exist_ok=True); sudah = set(); log("PELAYAN SIAP"); open("log/pelayan.ok", "w").close()
while not os.path.exists("tugas/berhenti"):
    for f in sorted(glob.glob("tugas/*.json")):
        if f in sudah: continue
        sudah.add(f); log("mulai", f); ok = f"log/{os.path.basename(f)[:-5]}.selesai"
        try: kerjakan(json.load(open(f, encoding="utf-8"))); json.dump(dict(ok=True), open(ok, "w")); log("BERES", f)
        except Exception as e: traceback.print_exc(); json.dump(dict(ok=False, galat=f"{type(e).__name__}: {e}"[-1500:]), open(ok, "w")); log("GAGAL", f)
    time.sleep(.5)
