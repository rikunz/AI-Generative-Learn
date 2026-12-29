"""Menumpang di sesi Colab proyek lain (AI Image atau AI Voice) yang pelayan suaranya sudah berjalan. Ekstrak ZIP dari
"kemas_render.py --lengkap" ke /content/v, lalu di satu sel notebook itu:

  exec(open("/content/v/aigen/tools/video/colab/tumpang.py").read()); gen_mulai()

gen_mulai()      memasukkan antrean aigen: SATU tugas suara tiap kali antrean pelayan kosong, jadi tugas pemilik sesi selalu didahulukan;
                 render aigen hanya dimulai saat tidak ada render lain. Aman dipanggil ulang (misalnya sesudah ZIP baru diekstrak)
gen_kabar()      kemajuan dan baris PERIKSA saja
gen_putaran()    gen_kabar() ditambah unduhan hasil baru lewat peramban: video-aigen-<id>.zip dan aigen-<id>-narator.zip
gen_ulang(...)   rekam ulang kalimat yang salah ucap: gen_ulang("v-id", {"awal kalimat": ["ejaan 1", "ejaan 2"]}, {"awal kalimat": r"regex"})
gen_berhenti()   menghentikan antrean dan render aigen saja

Semua nama di sini berawalan gen_ atau GEN_, jadi tidak menimpa fungsi milik sesi itu (mulai, antre, putaran, ...).
Yang dipakai bersama: /content/v/kit/{pelayan,narasi}.py, tugas/, log/, panggung/, dan out/.
"""
import ast as gen_ast, glob as gen_glob, hashlib as gen_hash, json as gen_json, os as gen_os, re as gen_re, shutil as gen_shutil, subprocess as gen_sp, time as gen_time

GEN_R = "/content/v"
GEN_RANTAI = r'''
import glob, importlib, json, os, re, subprocess, sys, threading, time
os.environ["AI_GEN_AKAR"] = os.path.abspath("aigen"); sys.path.insert(0, "aigen/tools/video"); import suara
S, U, kunci = "aigen-suara", os.path.getmtime, threading.Lock()
cetak = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
baca = lambda f: open(f, errors="replace").read() if os.path.exists(f) else ""
def naskah():
    with kunci: importlib.reload(suara); N = suara.NASKAH["video"]; return {v: suara.kalimat(v) for v in sorted(N, key=lambda v: (N[v]["modul"], v)) if os.path.exists(f"aigen/videos/src/{v}/index.html")}   # urut modul: yang awal dulu
def ada():
    A = {}
    for h in glob.glob(S + "/*/hasil.json"):
        for k in json.load(open(h)):
            if os.path.exists(f"{os.path.dirname(h)}/{k}.wav"): A[k] = max(A.get(k, 0), U(h))
    return A
def antrean_kosong():
    L = baca("log/tts.txt"); beres = set(re.findall(r"(?:BERES|GAGAL) (tugas/\S+\.py)", L))
    return os.path.exists("log/pelayan.ok") and not (set(glob.glob("tugas/*.py")) - beres)
def antre_suara():
    sudah = set()
    while True:
        try:
            if antrean_kosong():
                A = ada()
                for v, P in naskah().items():
                    baru = [p for p in P if p["kunci"] not in A]; sidik = (v, tuple(p["kunci"] for p in baru))
                    if not baru or sidik in sudah: continue
                    sudah.add(sidik); nama = f"{v}-narator" if not os.path.exists(f"{S}/{v}-narator") else f"{v}-tambah{int(time.time())}-narator"   # hasil.json yang sudah ada tidak boleh tertimpa daftar sebagian
                    json.dump([[p["kunci"], "narator", p["teks"], p["baca"] if p["baca"] != p["teks"] else ""] for p in baru], open(f"{S}/{nama}.json", "w"), ensure_ascii=False)
                    isi = f'exec(open("kit/narasi.py").read(), globals()); narator_set("{S}", "{nama}", "wav")\n'; f = f"tugas/080_aigen_{v}_{int(time.time())}.py"
                    open(f + ".tmp", "w").write(isi); os.replace(f + ".tmp", f); cetak("suara diantrekan:", v, len(baru), "kalimat"); break
        except Exception as e: cetak("antre:", repr(e)[:300])
        time.sleep(5)
def render():
    mulai = {}
    while True:
        try:
            A, siap = ada(), []
            for v, P in naskah().items():
                if P and all(p["kunci"] in A for p in P):
                    baru = max([A[p["kunci"]] for p in P] + [U(f"aigen/videos/src/{v}/{f}") for f in ("index.html", "naskah.json")])
                    if baru > mulai.get(v, U(z) if os.path.exists(z := f"out/aigen-{v}.zip") else 0) and time.time() - baru > 8: siap.append((baru, v))   # sesudah gen_mulai() lagi: yang ZIP-nya lebih baru sudah jadi
            memuat = subprocess.run(["pgrep", "-f", "[k]it/pelayan.py"], capture_output=True).stdout and not os.path.exists("log/pelayan.ok")   # memuat model butuh hampir seluruh RAM
            if not siap or memuat or subprocess.run(["pgrep", "-f", "[b]uat_video.py"], capture_output=True).stdout: time.sleep(6); continue
            v = min(siap)[1]; mulai[v] = time.time()
            for m in ("siap", "penuh"):
                f = f"log/aigen-{m}-{v}.txt"; r = subprocess.run(["nice", "-n", "17", "python", "aigen/tools/video/buat_video.py", m, v], stdout=open(f, "w"), stderr=subprocess.STDOUT); q = baca(f)
                cetak(v, m, r.returncode, "|", " / ".join(l[:200] for l in q.splitlines() if l.startswith(("GAGAL", "BELUM", "SELESAI", "KEMAS"))))
                if r.returncode or "GAGAL" in q or "BELUM" in q: break
        except Exception as e: cetak("render:", repr(e)[:300]); time.sleep(6)
threading.Thread(target=antre_suara, daemon=True).start(); render()
'''
gen_hidup = lambda pola: [l.split()[0] for l in gen_sp.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines() if pola in l and "ps -eo" not in l]


def gen_mulai():
    for d in ("log", "tugas", "out", "aigen-suara"):
        gen_os.makedirs(f"{GEN_R}/{d}", exist_ok=True)
    for f in ("pelayan.py", "narasi.py", "narator.json", "narator.wav"):
        if not gen_os.path.exists(f"{GEN_R}/kit/{f}"):
            raise SystemExit(f"kit/{f} belum ada: pelayan suara sesi ini belum disiapkan (panggil mulai() milik sesinya dulu)")
    a, b = gen_json.load(open(f"{GEN_R}/kit/narator.json")), gen_json.load(open(f"{GEN_R}/aigen/tools/video/colab/narator.json"))
    if a["nama"] != b["nama"] or a["teks"] != b["teks"]:
        raise SystemExit(f"suara acuannya berbeda: {a['nama']} dan {b['nama']}")
    gen_berhenti(diam=True)
    gen_ast.parse(GEN_RANTAI)
    open(f"{GEN_R}/kit/rantai-aigen.py", "w").write(GEN_RANTAI)
    gen_sp.Popen(["bash", "-c", "until [ -f log/paket.ok ]; do sleep 1; done; exec python kit/rantai-aigen.py"], cwd=GEN_R, stdout=open(f"{GEN_R}/log/rantai-aigen.txt", "a"), stderr=gen_sp.STDOUT, start_new_session=True)
    print("antrean aigen dimulai:", len(gen_glob.glob(GEN_R + "/aigen/videos/src/*/index.html")), "video | pelayan suara", "hidup" if gen_hidup("kit/pelayan.py") else "BELUM hidup; aigen menunggu sampai pelayan sesi ini dinyalakan")


def gen_berhenti(diam=False):
    P = gen_hidup("kit/rantai-aigen.py")
    for p in P:
        gen_sp.run(["kill", p])
    if not diam:
        print("rantai aigen dihentikan:", P or "memang tidak berjalan")


def gen_kabar():
    gen_putaran(False)


def gen_putaran(unduh=True):
    global GEN_BARIS, GEN_KIRIM
    baca = lambda f: open(f"{GEN_R}/log/{f}.txt", errors="replace").read().splitlines() if gen_os.path.exists(f"{GEN_R}/log/{f}.txt") else []
    V = {gen_os.path.basename(gen_os.path.dirname(f)) for f in gen_glob.glob(GEN_R + "/aigen/videos/src/*/index.html")}
    L = [l for l in baca("tts") if gen_re.search(r"== NARATOR", l) and any(f" {v}-" in l for v in V)]
    a = globals().get("GEN_BARIS", 0)
    GEN_BARIS = len(L)
    B = L[a:]
    print("AIGEN:", len(B), "kalimat baru;", "\n".join(l[:240] for l in B if "PERIKSA" in l) or "semua lolos")
    print("terakhir:", (L or ["-"])[-1][:150])
    print("\n".join(l[:300] for l in baca("rantai-aigen")[-4:]))
    S, O = sorted(gen_glob.glob(GEN_R + "/aigen-suara/*-narator.zip")), sorted(gen_glob.glob(GEN_R + "/out/aigen-*.zip"))
    print(f"suara {len(S)}/{len(V)} | video {len(O)}/{len(V)} | pelayan {'hidup' if gen_hidup('kit/pelayan.py') else 'MATI'} | rantai aigen {'hidup' if gen_hidup('kit/rantai-aigen.py') else 'MATI'}")
    if not unduh:
        return
    from google.colab import files
    GEN_KIRIM = globals().get("GEN_KIRIM", {})
    gen_os.makedirs("/tmp/kirim", exist_ok=True)
    for z in S + O:
        if gen_time.time() - gen_os.path.getmtime(z) < 10:
            continue
        s = gen_hash.sha256(open(z, "rb").read()).hexdigest()
        if GEN_KIRIM.get(z) != s:
            n = "/tmp/kirim/" + ("video-" if "/out/" in z else "aigen-") + gen_os.path.basename(z)
            gen_shutil.copy2(z, n)
            files.download(n)
            GEN_KIRIM[z] = s
            print("unduh", gen_os.path.basename(n), gen_os.path.getsize(n), s)
            gen_time.sleep(1.5)


def gen_ulang(v, U, syarat={}):
    d = f"{GEN_R}/aigen-suara/{v}-narator"
    K = {h["teks"]: k for k, h in gen_json.load(open(d + "/hasil.json")).items()}
    g = lambda t: next(k for t0, k in K.items() if t0.startswith(t))
    isi = f'exec(open("kit/narasi.py").read(), globals()); ulang_set("aigen-suara", "{v}-narator", {({g(t): x for t, x in U.items()})!r}, "wav", {({g(t): x for t, x in syarat.items()})!r})\n'
    gen_ast.parse(isi)
    f = f"{GEN_R}/tugas/081_aigen_ulang_{v}_{int(gen_time.time())}.py"
    open(f + ".tmp", "w").write(isi)
    gen_os.replace(f + ".tmp", f)
    print("rekam ulang diantrekan:", v, len(U), "kalimat")
