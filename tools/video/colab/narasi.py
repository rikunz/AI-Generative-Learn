"""Narasi banyak kalimat dengan narator video pertama. Dipakai di tugas pelayan:
  exec(open("kit/narasi.py").read(), globals()); narator_set("aivoice-suara", "v-id-narator", "wav")   # atau ulang_set(...)
Membaca <folder>/<video>.json = [[kunci, "narator", teks, lafal], ...]; menulis <folder>/<video>/<kunci>.<jenis>|json, hasil.json (waktu tiap kata), dan <folder>/<video>.zip.
Versi pertama langsung dipakai kalau semua katanya terdengar sama dan intonasinya hidup; kalau tidak, dibuat versi lain lalu dipilih yang terbaik."""
import zipfile, torchaudio
def kata(s):
    s = re.sub(r"rp\s?([\d.,]*\d)", r"\1 rupiah", s.lower()); s = re.sub(r"(?<=\d)\s*[x\u00d7]\s*(?=\d)", " kali ", s); s = re.sub(r"\b1/2\b", "setengah", s); s = re.sub(r"\b([2-9]\d*)/(\d+)\b", r"\1 per \2", s).replace("=", " sama dengan ")
    s = re.sub(r"\b(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh) setengah\b", r"\1 koma lima", s); s = re.sub(r"(?<![\w,.])[-\u2212](?=\d)", "minus ", s); s = re.sub(r"\+\s?(?=\d)", "plus ", s); s = re.sub(r"\b1/(\d+)", lambda m: "seper" + bilang(int(m[1])), s)
    s = re.sub(r"(?<=\d)\.(?=\d{3})", "", s.replace("-", " ").replace("%", " persen")); s = re.sub(r"(\d+),(\d+)", lambda m: bilang(int(m[1])) + " koma " + " ".join(bilang(int(c)) for c in m[2]), s)
    return " ".join(re.sub(r"[^\w\s]", " ", re.sub(r"\d+", lambda m: " " + bilang(int(m[0])) + " ", s)).split())
def cocok_(teks, h):
    """Whisper menulis "1-16" untuk "satu sampai enam belas" maupun "satu kurang enam belas": ambil bacaan yang paling dekat."""
    a = kata(teks).replace(" ", ""); return max(SequenceMatcher(None, a, kata(re.sub(r"(?<=\d)\s*[-\u2013]\s*(?=\d)", g, h)).replace(" ", ""), autojunk=False).ratio() for g in ("-", " sampai ", " kurang "))
class LurusKata:
    """Waktu tiap kata (MMS_FA): with LurusKata() as L: L(gelombang, teks) -> [[kata, mulai, selesai], ...]"""
    def __enter__(self): B = torchaudio.pipelines.MMS_FA; self.B, self.A, self.al, self.tk = B, B.get_model().cuda().eval(), B.get_aligner(), B.get_tokenizer(); return self
    def __exit__(self, *a): del self.A; torch.cuda.empty_cache()
    def __call__(self, w, teks):
        x = librosa.resample(w, orig_sr=SR, target_sr=16000); K = kata(teks).split()
        with torch.inference_mode(): em, _ = self.A(torch.tensor(x)[None].cuda())
        r = len(x) / 16000 / em.shape[1]; return [[k, s[0].start * r, s[-1].end * r] for k, s in zip(K, self.al(em[0].cpu(), self.tk(K)))]
def kemas_(folder, video, Q, d, jenis):
    """Waktu tiap kata, hasil.json, lalu ZIP."""
    H = {}
    with LurusKata() as L:
        for k, o, teks, lafal in Q:
            h = json.load(open(f"{d}/{k}.json"))
            try: h["kata"] = [[q, round(x, 3), round(y, 3)] for q, x, y in L(sf.read(f"{d}/{k}.{jenis}", dtype="float32")[0], lafal or teks)]
            except Exception as e: h["kata"] = None; log("lurus gagal", k, e)
            if re.fullmatch(r'n\d+', k): h['nomor'] = int(k[1:])
            H[k] = h
    json.dump(H, open(f"{d}/hasil.json", "w"), ensure_ascii=False, indent=1)
    with zipfile.ZipFile(f"{d}.zip.tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for q in Q: z.write(f"{d}/{q[0]}.{jenis}", f"{q[0]}.{jenis}")
        z.write(f"{d}/hasil.json", "hasil.json")
    os.replace(f"{d}.zip.tmp", f"{d}.zip"); log(f"== SELA {video} BERES, terendah {min(h['cocok'] for h in H.values()):.0%}, {sum(h['periksa'] for h in H.values())} perlu diperiksa"); open(f"log/{folder}.{video}.ok", "w").close()
KATA_ = {"query": r"quer|kueri|kweri", r"key\b": r"\bkeys?\b|\bkii?\b", "value": r"valu|velyu|falue", "softmax": r"soft\s?-?max", "mask": r"\bmas[kc]|masking", "causal": r"[ck]ausal", "token": r"token", "attention": r"at+ention|atensi",
         "vektor": r"\bve[kc]tor", "embedding": r"embed", "gradien": r"gradien", "merge": r"\bmer[jg]", "encoder": r"[ei]n[ck]oder", "decoder": r"d[ei][ck]oder", "kernel": r"[kc]ernel", "noise": r"nois", "laten": r"laten", "matriks": r"matri", "piksel": r"pi(ks|x)el"}
BUNYI_ = ((r"ct\b", "k"), ("ph", "f"), ("v", "f"), (r"(?<=[a-z])x|x(?=[a-z])", "ks"), ("qu", "ku"), ("q", "k"), (r"c(?=[aoulrkt])", "k"), ("z", "s"), (r"([a-z])\1", r"\1"))
SATUAN_ = ((r"byte\b", "bait"), (r"(?<![a-z])mbit\b", " megabit"), (r"(?<![a-z])mb\b", " megabait"), (r"(?<![a-z])gb\b", " gigabait"), (r"(?<![a-z])kb\b", " kilobait"), (r"(?<![a-z])khz\b", " kilohertz"), (r"(?<![a-z])hz\b", " hertz"), (r"(?<![a-z])dbfs\b", " desibel ef es"), (r"(?<![a-z])db\b", " desibel"), (r"(?<=\d)\s?ms\b", " milidetik"), (r"(?<![a-z])kbps\b", " kilobit per detik"), (r"\u00b0", " derajat "))
def rapi_(s):
    """Samakan ejaan yang bunyinya sama di teks dan di transkrip sebelum dibandingkan: key = ki, 10.1 = 10 titik 1, aktifasi = aktivasi, produk = product."""
    s = re.sub(r"(?<=\d)\.(?=\d{1,2}(?!\d))", " titik ", re.sub(r"\bkii?\b", "key", s.lower()))
    for p, g in SATUAN_: s = re.sub(p, g, s)
    for p, g in BUNYI_: s = re.sub(p, g, s)
    return s
UCAP_ = {"key": "ki", "decoder": "dekoder", "encoder": "enkoder"}                 # ejaan untuk model suara saja; teks di layar tetap
def ejaan_(s): return re.sub(r"\b(" + "|".join(UCAP_) + r")\b", lambda m: UCAP_[m[1].lower()].capitalize() if m[1][0].isupper() else UCAP_[m[1].lower()], s, flags=re.I)
def cocok_nar(teks, lafal, h): return max(cocok_(rapi_(t), rapi_(h)) for t in {teks, lafal or teks})
def tepi_(teks, lafal, h, n=9):
    """Bunyi tambahan atau potongan di awal dan akhir kalimat: n huruf pertama dan terakhir harus mirip (dibaca dari teks atau lafal)."""
    s = lambda x: kata(rapi_(x)).replace(" ", ""); b = s(h); m = lambda p, q: SequenceMatcher(None, p, q, autojunk=False).ratio(); U = [s(x) for x in {teks, lafal or teks}]
    return max(m(u[:n], b[:n]) for u in U) >= .6 and max(m(u[-n:], b[-n:]) for u in U) >= .6
if "_f0asli" not in globals(): _f0asli, _F0C = f0semua, {}
def f0semua(w):
    """Sama dengan pyin aslinya, tapi hasil untuk gelombang yang sama disimpan: buat() dan hidup_() mengukur gelombang yang sama."""
    k = (len(w), float(np.abs(w).sum()), float(w[len(w) // 3]))
    if k not in _F0C: _F0C.clear(); _F0C[k] = _f0asli(w)
    return _F0C[k]
def hidup_(w): f = f0semua(w); f = f[np.isfinite(f)]; return float(np.std(12 * np.log2(f / np.median(f)))) if len(f) > 8 else 0.
def narator_set(folder, video, jenis="flac", seeds=(7, 21, 42, 63, 84), hidup_cukup=3.6):      # simpangan nada dalam semiton; median narasi video pertama 3,9
    Q = json.load(open(f"{folder}/{video}.json")); d = f"{folder}/{video}"; os.makedirs(d, exist_ok=True); A = json.load(open("kit/narator.json", encoding="utf-8")); w = "kit/narator.wav"
    for i, (k, o, teks, lafal) in enumerate(Q):
        if os.path.exists(f"{d}/{k}.json"): continue
        laf = ejaan_(lafal or teks); C = []
        for n, s in enumerate(seeds):
            r = buat(teks, [s], f0=(88, 165), lafal=laf, reference_wav_path=w, prompt_wav_path=w, prompt_text=A["teks"]); L = len(r[1]) / SR; v = len(laf) / L; h = r[2].lower(); c = cocok_nar(teks, laf, r[2])
            kurang = [q for q, p in KATA_.items() if re.search(rf"\b{q}", teks.lower()) and not re.search(p, h)]; wajar = 88 <= r[5] <= 165 and 8 <= v <= 20 and not kurang and tepi_(teks, laf, r[2]); C.append((c >= .995 and wajar, c, hidup_(r[1]), r, L, kurang, v, wajar))
            if C[-1][0] and C[-1][2] >= hidup_cukup: break
            if n >= 2 and any(x[0] or (x[7] and x[1] >= .985) for x in C): break      # nama asing (ConvNeXt, U-Net) selalu ditulis lain oleh Whisper
        B = [x for x in C if x[0]]; b = max(B, key=lambda x: min(x[2], 5.)) if B else max(C, key=lambda x: (x[7], round(x[1], 2), min(x[2], 5.)))
        _, c, h, r, L, kurang, v, wajar = b; ok = c >= .97 and wajar; sf.write(f"{d}/{k}.{jenis}", r[1], SR, subtype="PCM_16")
        json.dump(dict(oleh=o, acuan=A["nama"], teks=teks, lafal=laf if laf != teks else "", dengar=r[2], cocok=round(c, 4), F0=round(r[5]), seed=r[3], lama=round(L, 3), hidup=round(h, 2), periksa=not ok), open(f"{d}/{k}.json", "w"), ensure_ascii=False); Q[i][3] = laf if laf != teks else ""
        log(f"== NARATOR {video} {i+1}/{len(Q)}: {c:.0%} F0 {r[5]:.0f} hidup {h:.1f} dari {len(C)} versi, laju {v:.1f}, seed {r[3]}{'  PERIKSA ' + str(kurang) + ' | ' + r[2] if not ok else ''}")
    json.dump(Q, open(f"{folder}/{video}.json", "w"), ensure_ascii=False)
    if os.path.exists(f"{d}.zip"): os.remove(f"{d}.zip")
    kemas_(folder, video, Q, d, jenis)
def ulang_set(folder, video, U, jenis="flac", syarat={}, seeds=(7, 21, 42, 63)):
    """Rekam ulang kalimat yang salah ucap, lalu kemas lagi. U = {kunci: [ejaan 1, ejaan 2, ...]}, dicoba berurutan; syarat = {kunci: regex yang harus terdengar}.
    Lihat dulu semua percobaan di log: versi yang benar sering sudah ada, hanya syaratnya yang terlalu ketat."""
    Q = json.load(open(f"{folder}/{video}.json")); d = f"{folder}/{video}"; A = json.load(open("kit/narator.json", encoding="utf-8")); w = "kit/narator.wav"
    for i, (k, o, teks, _) in enumerate(Q):
        if k not in U: continue
        C = []
        for laf in U[k]:
            for s in seeds:
                r = buat(teks, [s], f0=(88, 165), lafal=laf, reference_wav_path=w, prompt_wav_path=w, prompt_text=A["teks"]); L = len(r[1]) / SR; h = r[2].lower(); c = cocok_nar(teks, laf, r[2])
                kurang = [q for q, p in KATA_.items() if re.search(rf"\b{q}", teks.lower()) and not re.search(p, h)]; ok = not kurang and 88 <= r[5] <= 165 and c >= .97 and (k not in syarat or bool(re.search(syarat[k], h))); C.append((ok, c, hidup_(r[1]), r, L, laf))
                if sum(x[0] for x in C) >= 2: break
            if any(x[0] for x in C): break
        ok, c, h, r, L, laf = max(C, key=lambda x: (x[0], round(x[1], 2), min(x[2], 5.))); sf.write(f"{d}/{k}.{jenis}", r[1], SR, subtype="PCM_16"); Q[i][3] = laf if laf != teks else ""
        json.dump(dict(oleh=o, acuan=A["nama"], teks=teks, lafal=Q[i][3], dengar=r[2], cocok=round(c, 4), F0=round(r[5]), seed=r[3], lama=round(L, 3), hidup=round(h, 2), periksa=not ok), open(f"{d}/{k}.json", "w"), ensure_ascii=False); log(f"== NARATOR ulang {video} {i+1}: {c:.0%} F0 {r[5]:.0f} hidup {h:.1f} | {r[2]}{'' if ok else '  PERIKSA'}")
    json.dump(Q, open(f"{folder}/{video}.json", "w"), ensure_ascii=False)
    if os.path.exists(f"{d}.zip"): os.remove(f"{d}.zip")
    kemas_(folder, video, Q, d, jenis)
