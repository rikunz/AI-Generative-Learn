"""Pengendali narasi video: Colab (T4) membuat suara per kalimat, laptop memasangnya ke MP4 tanpa merender ulang komposisi.

  python tools/colab/narasi.py daftar                tulis .work/colab/kalimat.txt: semua kalimat, urut prioritas, untuk pelayan suara mana pun
  python tools/colab/narasi.py periksa [id ...]      mutu suara mentah di .work/suara-mentah/<id>/ (n<nomor>.flac + hasil.json)
  python tools/colab/narasi.py terima <id> <nomor> <alasan ...>    loloskan satu kalimat bertanda yang sudah dinilai layak (terikat pada berkas suaranya)
  python tools/colab/narasi.py pasang [id ...] [--tokoh] [--paksa]    campur, renggangkan waktu gambar, pasang ke videos/<id>.mp4
                                                     --tokoh: wajah kedua tokoh ikut digambar (gambar dienkode ulang, +-1 menit per video)
Membuat suara di notebook proyek ini sendiri (`jembatan.py layani` menyala, runtime T4):
  python tools/colab/narasi.py otomatis              tunggu sambungan, lalu kerjakan semua langkah di bawah sampai suara lengkap
  python tools/colab/narasi.py siapkan               cek T4, unggah kit, pasang paket, nyalakan videos/kit/pelayan.py di latar
  python tools/colab/narasi.py status                kemajuan paket, model, dan antrean
  python tools/colab/narasi.py kirim [id ...]        antrekan kalimat (tanpa id: semua video yang suaranya belum lengkap)
  python tools/colab/narasi.py ambil                 unduh suara mentah yang sudah jadi
  python tools/colab/narasi.py selesai               hentikan pelayan dan lepas runtime (sesudah semua hasil terunduh)
"""
import base64, difflib, hashlib, io, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jembatan import AKAR, jalankan, minta, unduh, unggah

KIT, SRC, MENTAH, HASIL, SENYAP = AKAR / "videos/kit", AKAR / "videos/src", AKAR / ".work/suara-mentah", AKAR / ".work/suara", AKAR / ".work/video-senyap"
TERIMA = HASIL / "terima.json"      # {id: {nomor: {"sidik": SHA-256 FLAC, "alasan": ...}}}: kalimat bertanda yang sudah dinilai layak; batal sendiri bila rekamannya berganti
ALAT, JAUH = AKAR / "tools/video-rs/target/release/video-rs.exe", "/content/n/"
PAKET = "voxcpm==2.0.3"
PENUTUP = [0, "narator", "Suara di video ini dibuat dengan AI.", None]
URUT = """v-grpo v-self-attention v-bpe v-perjalanan-token v-fc-layer v-backprop v-prediksi-token v-training-loop v-word2vec v-rope v-kv-cache
v-router-moe v-attention-jarang v-sejarah-80-tahun v-dot-product v-lora v-sampling v-alur-rag v-loop-agent v-hnsw v-lstm-gate v-attention-lahir""".split()


def kalimat(id):
    """[[nomor, tokoh, teks, lafal], ...] dari naskah; "penutup" = kalimat penutup bersama."""
    return [PENUTUP] if id == "penutup" else [[k, q["oleh"], q["teks"], q.get("lafal")] for k, q in enumerate(json.loads((SRC / id / "naskah.json").read_text("utf-8"))["narasi"])]


def asal(id):
    """Folder suara mentah: <id>-narator untuk naskah satu narator, <id> untuk naskah lama yang bertokoh."""
    return MENTAH / (f"{id}-narator" if all(q[1] == "narator" for q in kalimat(id)) else id)


def daftar():
    b = []
    for i in ["penutup", *URUT]:
        b += ["# " + i, *("|".join(str(x) for x in q if x is not None) for q in kalimat(i))]
    f = AKAR / ".work/colab/kalimat.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(("\n".join(b) + "\n").encode())
    print(f"{f}\n{len(b) - len(URUT) - 1} kalimat, {f.stat().st_size} byte, SHA-256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


# ---------------------------------------------------------------- suara mentah -> MP4
SATUAN = "nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas".split()
SAMA = dict(los="loss", indekser="indexer", ekspert="expert", ekspor="expert", kausal="causal", merj="merge", ki="key", k="key", kes="cache", kesh="cache", agen="agent", temperatur="temperature", matrik="matriks", softmaks="softmax", kosain="cosine", kosin="cosine", cosain="cosine",
            gibibait="gibibyte", kibibait="kibibyte", terabait="terabyte", bait="byte", rop="rope", lora="lora", taim="time", be="b", en="n", ge="g", ka="k", relu="relu", backdrop="backprop", backprob="backprop", tweet="twit", aktifasi="aktivasi", gradient="gradien", produknya="productnya", dekoder="decoder", enkoder="encoder", transformernya="transformernya")


def ucap(n):
    """Bilangan bulat sebagai kata: 236 -> dua ratus tiga puluh enam."""
    if n < 12:
        return SATUAN[n]
    if n < 20:
        return SATUAN[n - 10] + " belas"
    for b, nama in ((10 ** 12, "triliun"), (10 ** 9, "miliar"), (10 ** 6, "juta"), (1000, "ribu"), (100, "ratus"), (10, "puluh")):
        if n >= b:
            q, r = divmod(n, b)
            return ("se" + nama if q == 1 and b in (100, 1000) else f"{ucap(q)} {nama}") + (" " + ucap(r) if r else "")


def beda(teks, dengar):
    """(kemiripan 0-1, [(kata naskah, kata terdengar), ...]). Angka digit dari Whisper dieja dulu; ejaan yang bunyinya sama dianggap sama."""
    kata = lambda s: [SAMA.get(w, w) for w in re.findall(r"[a-z0-9]+", s.lower().replace("top-", "top "))]
    a = kata(teks); rapat = "".join(a)

    def eja(m):
        t, C = m[0].rstrip("%"), []
        if re.fullmatch(r"[1-9]\d{0,2}(?:[.,]\d{3})+", t):
            C.append(ucap(int(re.sub(r"[.,]", "", t))))
        if p := re.fullmatch(r"(\d+)[.,](\d+)", t):
            for s in ("koma", "titik"):
                C += [f"{ucap(int(p[1]))} {s} " + " ".join(SATUAN[int(x)] for x in p[2]), f"{ucap(int(p[1]))} {s} {ucap(int(p[2]))}"]
        if t.isdigit():
            C.append(ucap(int(t)))
        C = [c + (" persen" if m[0].endswith("%") else "") for c in C] or [t]
        return " " + next((c for c in C if c.replace(" ", "") in rapat), C[0]) + " "
    b = kata(re.sub(r"\d+(?:[.,]\d+)*%?", eja, dengar)); D = []
    for op, i, j, k, l in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal" and "".join(a[i:j]) != "".join(b[k:l]):
            D.append((" ".join(a[i:j]), " ".join(b[k:l])))
    return difflib.SequenceMatcher(None, rapat, "".join(b), autojunk=False).ratio(), D


def mutu(id):
    """(lengkap, daftar masalah, ringkasan) suara mentah satu video terhadap naskah yang berlaku sekarang."""
    d, Q = asal(id), kalimat(id)
    if not (d / "hasil.json").exists():
        return False, ["belum ada suara"], ""
    H = json.loads((d / "hasil.json").read_text("utf-8")); H = {int(h["nomor"]): h for h in (H if isinstance(H, list) else H.values())}; G = []; T = json.loads(TERIMA.read_text("utf-8")).get(id, {}) if TERIMA.exists() else {}       # daftar, atau {"n0": {…}} dari sesi AI Voice
    for no, oleh, teks, lafal in Q:
        h = H.get(no)
        if not h or not (d / f"n{no}.flac").exists():
            G.append(f"#{no} belum ada"); continue
        if h["teks"] != teks or h["oleh"] != oleh:
            G.append(f"#{no} dibuat dari naskah lama: {h['oleh']}: {h['teks']}")
        if str(no) in T and T[str(no)]["sidik"] == hashlib.sha256((d / f"n{no}.flac").read_bytes()).hexdigest():
            continue
        acuan, laju = json.loads((KIT / f"tokoh/{oleh}.json").read_text("utf-8"))["F0"], len(teks) / h["lama"]
        if (max(h["cocok"], beda(teks, h["dengar"])[0]) if oleh == "narator" else h["cocok"] - bool(h.get("periksa"))) < .95:
            G.append(f"#{no} {oleh} cocok {h['cocok']:.0%}\n        naskah: {teks}\n        dengar: {h['dengar']}")
        if not .65 < h["F0"] / acuan < 1.5:
            G.append(f"#{no} {oleh} nada {h['F0']:.0f} Hz, acuannya {acuan:.0f} Hz")
        if laju > 21:
            G.append(f"#{no} {oleh} terlalu cepat ({laju:.1f} huruf/detik)")
    ada = [H[q[0]] for q in Q if q[0] in H]
    return len(ada) == len(Q), G, f"{len(ada)}/{len(Q)} kalimat, cocok terendah {min(h['cocok'] for h in ada):.0%}, {sum(h['lama'] for h in ada):.0f} s suara" if ada else ""


def terima(a):
    """terima <id> <nomor> <alasan ...>: loloskan satu kalimat bertanda yang sudah dinilai layak."""
    S = json.loads(TERIMA.read_text("utf-8")) if TERIMA.exists() else {}
    S.setdefault(a[0], {})[a[1]] = dict(sidik=hashlib.sha256((asal(a[0]) / f"n{a[1]}.flac").read_bytes()).hexdigest(), alasan=" ".join(a[2:]))
    TERIMA.write_text(json.dumps(S, ensure_ascii=False, indent=1), "utf-8"); periksa([a[0]])


def periksa(ids):
    for i in ids or [i for i in ["penutup", *URUT] if (asal(i) / "hasil.json").exists()]:
        lengkap, G, r = mutu(i); print(("LOLOS   " if lengkap and not G else "PERIKSA ") + f"{i}: {r}" + "".join("\n     " + g for g in G))


def pasang(ids, tokoh=False, paksa=False):
    sys.path.insert(0, str(KIT)); import campur
    SENYAP.mkdir(parents=True, exist_ok=True)
    for i in ids or [i for i in URUT if mutu(i)[0]]:
        lengkap, G, _ = mutu(i)
        if not lengkap or (G and not paksa):
            print(f"DILEWATI {i}: " + "; ".join(G)[:300]); continue
        asli, jadi, d = SENYAP / f"{i}.mp4", AKAR / f"videos/{i}.mp4", HASIL / i
        if not asli.exists():
            shutil.copy2(jadi, asli)
        campur.susun(i, mentah=asal(i)); baru = d / "jadi.mp4"
        r = subprocess.run([str(ALAT), "--tokoh" if tokoh else "--tempel", str(asli), str(d / "campur.wav"), str(baru), str(d / "campur.json"), *(["--qp", "22"] if tokoh else [])], capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            print(f"GAGAL {i}: {(r.stderr or r.stdout)[-600:]}"); continue
        os.replace(baru, jadi); print(f"TERPASANG {i}: " + " | ".join(r.stdout.strip().splitlines()[-2:]), flush=True)


# ---------------------------------------------------------------- notebook proyek ini
def di_colab(kode, batas=60):
    t, gagal = jalankan(kode, batas)
    if gagal:
        raise SystemExit("GAGAL di Colab:\n" + t[-2500:])
    return t.strip()


def siapkan():
    gpu = di_colab('import subprocess\nprint(subprocess.run("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || echo TANPA-GPU", shell=True, capture_output=True, text=True).stdout)')
    print("GPU:", gpu)
    if "TANPA-GPU" in gpu or not gpu:
        raise SystemExit("Runtime belum memakai GPU. Di Colab: Runtime > Change runtime type > T4 GPU > Save, lalu ulangi.")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(KIT / "pelayan.py", "kit/pelayan.py"); [z.write(f, "kit/tokoh/" + f.name) for f in sorted((KIT / "tokoh").glob("*")) if f.suffix in (".wav", ".json")]
    f = AKAR / ".work/colab/kit.zip"; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b.getvalue()); unggah(f, JAUH + "kit.zip")
    print(di_colab(f'''import os, subprocess, zipfile
z = zipfile.ZipFile("{JAUH}kit.zip"); z.extractall("{JAUH}"); print("kit:", len(z.namelist()), "berkas"); os.makedirs("{JAUH}log", exist_ok=True); os.makedirs("{JAUH}tugas", exist_ok=True)
hidup = subprocess.run("pgrep -f kit/pelayan.py", shell=True, capture_output=True, text=True).stdout.split()
if hidup: print("pelayan sudah berjalan", hidup)
else:
    subprocess.Popen("cd {JAUH} && pip install -q {PAKET} > log/pip.txt 2>&1 && echo PAKET SIAP >> log/pip.txt && python -u kit/pelayan.py > log/pelayan.txt 2>&1 || echo BERHENTI >> log/pip.txt", shell=True, start_new_session=True)
    print("paket dipasang di latar, lalu pelayan menyala")'''))


def status(n=14):
    print(di_colab(f'''import glob, json, os
def ekor(f, n):
    try: return "".join(open(f, encoding="utf-8", errors="replace").readlines()[-n:])
    except OSError: return "(belum ada)\\n"
print("PIP:", ekor("{JAUH}log/pip.txt", 2).strip()); print(ekor("{JAUH}log/pelayan.txt", {n}))
s = {{os.path.basename(f)[:-8]: json.load(open(f)) for f in glob.glob("{JAUH}log/*.selesai")}}; t = [os.path.basename(f)[:-5] for f in sorted(glob.glob("{JAUH}tugas/*.json"))]
print("beres", sum(q["ok"] for q in s.values()), "| gagal", [k + ": " + q["galat"][:200] for k, q in s.items() if not q["ok"]], "| antre", [k for k in t if k not in s])'''))


def kirim(ids):
    ids = ids or [i for i in ["penutup", *URUT] if not mutu(i)[0] or mutu(i)[1]]
    v = [i for i in ids if i != "penutup"]
    if v and subprocess.run(["node", str(AKAR / "tools/naskah.mjs"), "cek", *v], capture_output=True).returncode:
        raise SystemExit("naskah belum lolos `node tools/naskah.mjs cek`; tidak ada yang dikirim")
    cap, isi = time.strftime("%d%H%M%S"), base64.b64encode(json.dumps([dict(id=i, kalimat=kalimat(i)) for i in ids]).encode()).decode()
    print(di_colab(f'''import base64, json, os
os.makedirs("{JAUH}tugas", exist_ok=True)
for n, q in enumerate(json.loads(base64.b64decode("{isi}"))):
    f = f"{JAUH}tugas/{cap}{{n:02d}}_{{q['id']}}.json"; open(f + ".sementara", "w").write(json.dumps(q)); os.replace(f + ".sementara", f)
print("antre:", len(os.listdir("{JAUH}tugas")), "tugas")'''))


def ambil():
    for i, sidik in json.loads(di_colab(f'''import glob, hashlib, json, os
print(json.dumps([[os.path.basename(f)[:-4], hashlib.sha256(open(f, "rb").read()).hexdigest()] for f in sorted(glob.glob("{JAUH}keluar/*.zip"))]))''')):
        d, cap = MENTAH / i, MENTAH / i / "sidik.txt"
        if cap.exists() and cap.read_text() == sidik:
            continue                                    # hasil yang sama sudah diunduh
        f = AKAR / f".work/colab/{i}.zip"; unduh(f"{JAUH}keluar/{i}.zip", f)
        with zipfile.ZipFile(f) as z:
            z.extractall(d)
        cap.write_text(sidik); f.unlink(); periksa([i])


def otomatis(jam=8):
    """Dari menunggu sambungan sampai semua suara terunduh. Tahan putus: tiap kali tersambung lagi, yang belum ada diantrekan ulang."""
    t0, terakhir = time.time(), None
    kabar = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
    kurang = lambda: [i for i in ["penutup", *URUT] if not mutu(i)[0]]
    while time.time() - t0 < jam * 3600 and kurang():
        try:
            if not minta("status", 10)["tersambung"]:
                raise ConnectionError("notebook belum tersambung")
            hidup = di_colab(f'import os, subprocess\nprint(bool(subprocess.run("pgrep -f kit/pelayan.py", shell=True, capture_output=True, text=True).stdout.strip()), os.path.exists("{JAUH}log/pelayan.ok"), len([f for f in (os.listdir("{JAUH}tugas") if os.path.isdir("{JAUH}tugas") else []) if f.endswith(".json")]))').split()
            if hidup[0] != "True":
                siapkan()
            if hidup[2] == "0" or hidup[0] != "True":
                kirim(kurang())
            ambil(); s = f"{len(URUT) + 1 - len(kurang())}/{len(URUT) + 1} paket suara di laptop"
        except (Exception, SystemExit) as e:
            s = f"menunggu: {str(e).strip().splitlines()[-1][:160] if str(e).strip() else type(e).__name__}"
        if s != terakhir:
            kabar(s); terakhir = s
        time.sleep(45 if s.startswith("menunggu") else 60)
    kabar("SUARA LENGKAP" if not kurang() else "belum lengkap: " + ", ".join(kurang()))


def selesai():
    print(di_colab(f'open("{JAUH}tugas/berhenti", "w").close(); print("pelayan berhenti sesudah tugas ini")'))
    try:
        jalankan("from google.colab import runtime; runtime.unassign()", 20)
    except SystemExit:
        pass                                            # runtime lepas sebelum sempat menjawab
    print("runtime dilepas; slot GPU bebas untuk notebook lain")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    a = [x for x in sys.argv[2:] if not x.startswith("--")]; op = sys.argv[1] if len(sys.argv) > 1 else ""
    if op == "pasang": pasang(a, "--tokoh" in sys.argv, "--paksa" in sys.argv)
    elif op in ("periksa", "kirim", "terima"): globals()[op](a)
    elif op in ("daftar", "otomatis", "siapkan", "status", "ambil", "selesai"): globals()[op]()
    else: raise SystemExit(__doc__)
