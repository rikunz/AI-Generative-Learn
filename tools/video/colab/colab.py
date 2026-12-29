"""Alat notebook untuk satu sesi Colab milik proyek ini: suara narator, lalu render. Dipakai sesudah ZIP dari kemas_render.py --lengkap diekstrak ke
/content/v. Dari laptop cukup: python tools/colab/jaga.py mulai <zip>. Isinya satu sel:

  exec(open("/content/v/aigen/tools/video/colab/colab.py").read()); mulai()

mulai()      memasang paket, mengunduh model, menyalakan pelayan suara (siap dalam +-8 menit), dan memulai antrean suara + render. Aman dipanggil ulang
gen_kabar()  kemajuan dan baris PERIKSA (dari tumpang.py)
gen_ulang("v-id", {"awal kalimat": ["ejaan 1", "ejaan 2"]}, {"awal kalimat": r"regex yang harus terdengar"})   rekam ulang kalimat yang salah ucap
matikan()    memutus runtime. Semua berkas di Colab hilang, jadi pastikan hasilnya sudah ada di laptop

Antreannya satu implementasi dengan saat menumpang di sesi lain (tumpang.py): urut nomor modul, satu tugas suara sekaligus, render begitu suara
satu video lengkap, dan yang sudah jadi tidak diulang. Butuh GPU T4; tanpa GPU, suaranya terlalu lambat.
"""
import ast, os, shutil, subprocess, threading, time
R = "/content/v"; KIT = R + "/aigen/tools/video/colab"
exec(open(KIT + "/tumpang.py").read())
jalan_ = lambda c, f: subprocess.Popen(["bash", "-c", c], cwd=R, stdout=open(f"{R}/log/{f}.txt", "w"), stderr=subprocess.STDOUT, start_new_session=True)
# PyTorch menunggu GPU sambil berputar: +-70% CPU pelayan suara habis untuk menunggu, padahal render berebut dua thread yang sama. Tanda
# CU_CTX_SCHED_BLOCKING_SYNC membuatnya tidur: waktu suara tetap, render 8 -> 20 frame per detik (temuan sesi AI Image, 28 Des 2026).
TIDUR = r'''
if "_tidur_gpu" not in globals():
    import ctypes as _c
    _C, _x, _d, _f = _c.CDLL("libcuda.so.1"), _c.c_void_p(), _c.c_int(), _c.c_uint()
    _C.cuDeviceGet(_c.byref(_d), 0); _C.cuDevicePrimaryCtxRetain(_c.byref(_x), _d); _C.cuCtxPushCurrent_v2(_x); _C.cuCtxGetFlags(_c.byref(_f))
    _tidur_gpu = _C.cuCtxSetFlags((_f.value & ~7) | 4); _C.cuCtxGetFlags(_c.byref(_f)); _C.cuCtxPopCurrent_v2(_c.byref(_x)); log("menunggu GPU sambil tidur: kode", _tidur_gpu, "tanda", _f.value)
'''


def mulai():
    g = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    assert g, "tidak ada GPU: Runtime > Change runtime type > T4 GPU, lalu unggah ZIP lagi"
    for d in ("log", "tugas", "kit", "out", "aigen-suara"):
        os.makedirs(f"{R}/{d}", exist_ok=True)
    for f in ("pelayan.py", "narasi.py", "narator.json"):
        shutil.copy2(f"{KIT}/{f}", f"{R}/kit/{f}")
    s = open(f"{R}/kit/narasi.py").read().rstrip("\n") + "\n" + TIDUR   # tiap tugas suara memuat narasi.py lebih dulu, jadi tandanya terpasang sebelum kalimat pertama
    ast.parse(s)
    open(f"{R}/kit/narasi.py", "w").write(s)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{KIT}/narator.flac", "-c:a", "pcm_s16le", f"{R}/kit/narator.wav"], check=True)
    if not os.path.exists(R + "/log/paket.ok") and not gen_hidup("log/paket.ok"):
        jalan_("(command -v uv || pip install -q uv) && uv pip install --system -q voxcpm pyloudnorm && apt-get install -y -q fonts-inter fonts-jetbrains-mono rubberband-cli && touch log/paket.ok", "paket")
        jalan_("python -c \"from huggingface_hub import snapshot_download as d; d('openbmb/VoxCPM2'); d('openai/whisper-large-v3-turbo', allow_patterns=['*.json','*.txt','model.safetensors'])\" && touch log/bobot.ok", "bobot")
    nyalakan_()
    gen_mulai()
    print("GPU:", g, "| paket dan model disiapkan")


def nyalakan_():
    """Memuat model butuh hampir seluruh RAM (12,7 GB), jadi tidak bersamaan dengan render: pelayan menunggu render selesai, dan antrean menunggu pelayan siap."""
    if gen_hidup("kit/pelayan.py"):
        return
    if os.path.exists(R + "/log/pelayan.ok"):
        os.remove(R + "/log/pelayan.ok")
    jalan_("until [ -f log/paket.ok ] && [ -f log/bobot.ok ] && ! pgrep -f '[b]uat_video.py' > /dev/null; do sleep 1; done; exec python kit/pelayan.py", "tts")
    print("pelayan suara dinyalakan")


def matikan():
    from google.colab import runtime
    threading.Timer(4, runtime.unassign).start()
    print("runtime dimatikan 4 detik lagi", time.strftime("%H:%M:%S"))
