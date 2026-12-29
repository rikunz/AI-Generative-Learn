"""Periksa lingkungan Python untuk kursus Generative AI Engineering dan proyek llm_mini.

Pemilik: modul M00 (Orientasi, Peta Jalan & Setup). Versi awal ditulis orchestrator pada Fase 0A
(24 Des 2026); builder M00 melengkapinya dengan pemeriksaan tambahan yang semuanya berupa CATATAN atau
PERINGATAN, tidak mengubah kode keluar.

Pakai (dari root kursus):
    python project/check_env.py

Kode keluar:
    0  pemeriksaan inti lolos: Python >= 3.12, `import torch` berhasil dan perkalian matriks kecil
       memberi hasil benar, `import transformers` berhasil;
    1  salah satu pemeriksaan inti gagal (alasannya dicetak di bagian GAGAL).

Mengapa Python 3.12: numpy 2.5.5 yang dipin kursus (tools/requirements-venv.txt) meminta Python >= 3.12,
walaupun torch 2.16.0 sendiri menerima >= 3.11.

Catatan yang dicetak (tidak memengaruhi kode keluar):
- RAM dalam GiB (dibagi 2**30). RAM "16 GB" di label laptop tampil sekitar 15,7 GiB di sini.
- Core fisik vs CPU logis, dan apakah OMP_NUM_THREADS di-set. Tanpa variabel itu torch memakai jumlah
  core fisik; venv kursus men-set OMP_NUM_THREADS=4 supaya beberapa proses bisa berbagi CPU.
- Akselerator yang terlihat torch (CUDA, MPS, XPU). "tidak ada (CPU)" itu normal: seluruh kursus
  bisa diikuti di CPU.
- CLI `hf` (huggingface_hub >= 1.0; pengganti `huggingface-cli`) dan ruang kosong di drive HF_HOME.
- Versi dibandingkan dengan packaging.version.Version, bukan sebagai string: "5.27.1" < "5.3" bernilai
  True kalau dibandingkan sebagai string.

Tingkat verifikasi: [dijalankan] di mesin pembuat kursus (Windows 11, CPU, venv .work/venv);
keluaran nyatanya ada di modules/m00-orientasi/code/README.md.
"""
import os
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

PAKET = [
    "torch", "transformers", "tokenizers", "datasets", "accelerate", "peft", "trl",
    "safetensors", "huggingface_hub", "sentencepiece", "tiktoken", "einops", "torchinfo",
    "numpy", "scipy", "scikit-learn",
]
RUANG_MIN_GB = 20  # aturan praktis kursus: model 7B bf16 saja sudah +-14-16 GB


def versi(nama):
    """Versi paket terpasang (str) atau None bila tidak terpasang."""
    try:
        return metadata.version(nama)
    except metadata.PackageNotFoundError:
        return None


def parse_versi(teks):
    """Objek versi yang bisa dibandingkan dengan benar.

    Memakai packaging.version.Version (ikut terpasang bersama transformers dan huggingface_hub).
    Cadangan bila packaging tidak ada: tuple angka, mis. "5.27.1" -> (5, 27, 1).
    """
    try:
        from packaging.version import Version

        return Version(teks)
    except Exception:  # noqa: BLE001 - packaging tidak ada atau format aneh
        angka = []
        for bagian in teks.split("+")[0].split("."):
            digit = "".join(ch for ch in bagian if ch.isdigit())
            angka.append(int(digit) if digit else 0)
        return tuple(angka)


def ram_gib():
    """(total, tersedia) dalam GiB (2**30 byte), atau (None, None) bila tidak bisa dibaca."""
    try:
        import psutil

        m = psutil.virtual_memory()
        return m.total / 2**30, m.available / 2**30
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class MemStat(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        s = MemStat()
        s.dwLength = ctypes.sizeof(MemStat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return s.ullTotalPhys / 2**30, s.ullAvailPhys / 2**30
    elif hasattr(os, "sysconf"):
        try:
            hal = os.sysconf("SC_PAGE_SIZE")
            return hal * os.sysconf("SC_PHYS_PAGES") / 2**30, hal * os.sysconf("SC_AVPHYS_PAGES") / 2**30
        except (ValueError, OSError):
            pass
    return None, None


def core_fisik():
    """Jumlah core fisik (psutil), atau None bila psutil tidak terpasang."""
    try:
        import psutil

        return psutil.cpu_count(logical=False)
    except ImportError:
        return None


def lokasi_hf_cli():
    """Path CLI `hf`: dicari di PATH, lalu di folder Scripts/bin milik interpreter ini (venv tidak aktif)."""
    jalan = shutil.which("hf")
    if jalan:
        return jalan
    kandidat = Path(sys.executable).parent / ("hf.exe" if os.name == "nt" else "hf")
    return str(kandidat) if kandidat.exists() else None


def akselerator(torch):
    """Teks ringkas akselerator yang terlihat torch."""
    nama = []
    if torch.cuda.is_available():
        nama.append(f"CUDA ({torch.cuda.device_count()} GPU)")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        nama.append("MPS (Apple)")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and hasattr(xpu, "is_available") and xpu.is_available():
        nama.append("XPU (Intel)")
    acc = getattr(torch, "accelerator", None)  # API seragam (ada di torch 2.16)
    if not nama and acc is not None and acc.is_available():
        nama.append(str(acc.current_accelerator()))
    return ", ".join(nama) if nama else "tidak ada (CPU)"


def main():
    gagal, catatan = [], []

    # 1. Python dan sistem
    print(f"Python      {platform.python_version()}  ({sys.executable})")
    print(f"Sistem      {platform.system()} {platform.release()}, {platform.machine()}")
    if sys.version_info < (3, 12):
        gagal.append("Python minimal 3.12 (numpy 2.5.5 yang dipin kursus memintanya)")

    # 2. Mesin: RAM, CPU, thread, cache Hugging Face
    total, ada = ram_gib()
    if total is not None:
        print(f"RAM         {total:.1f} GiB total, {ada:.1f} GiB tersedia")
    fisik = core_fisik()
    print(f"CPU logis   {os.cpu_count()}" + (f", core fisik {fisik}" if fisik else ""))
    omp = os.environ.get("OMP_NUM_THREADS")
    print(f"OMP_NUM_THREADS {omp if omp else '(belum di-set: torch memakai core fisik)'}")
    hf_home = os.environ.get("HF_HOME")
    print(f"HF_HOME     {hf_home if hf_home else '(belum di-set: cache di folder profil pengguna)'}")

    # 3. Versi paket (metadata, tanpa import)
    print("\nPaket:")
    for nama in PAKET:
        print(f"  {nama:<16}{versi(nama) or '-- tidak terpasang'}")
    tok = versi("tokenizers")
    if tok and parse_versi(tok) >= parse_versi("1.0"):
        catatan.append(f"PERINGATAN: tokenizers {tok} terpasang. API 1.x tidak punya tokenizers.trainers"
                       " maupun Tokenizer.encode; kode kursus memakai 0.23.3 (lihat M06).")
    trf = versi("transformers")
    if trf and parse_versi(trf) < parse_versi("5.0"):
        catatan.append(f"PERINGATAN: transformers {trf} < 5. Kursus memakai API v5 (mis. dtype=, bukan torch_dtype=).")

    # 4. torch: import, thread, akselerator, perkalian matriks kecil
    try:
        import torch

        print(f"\ntorch       {torch.__version__}, thread {torch.get_num_threads()},"
              f" CUDA {'ya' if torch.cuda.is_available() else 'tidak'}")
        print(f"akselerator {akselerator(torch)}")
        x = torch.ones(2, 3) @ torch.ones(3, 2)
        if x.sum().item() != 12.0:
            gagal.append("perkalian matriks torch memberi hasil salah")
        if omp:
            catatan.append(f"CATATAN: OMP_NUM_THREADS={omp} membatasi thread torch"
                           f" (default tanpa variabel itu = core fisik{f' = {fisik}' if fisik else ''}).")
    except Exception as e:  # noqa: BLE001 - laporkan apa pun penyebabnya
        gagal.append(f"import torch gagal: {e}")

    # 5. transformers
    try:
        import transformers

        print(f"transformers {transformers.__version__}")
    except Exception as e:  # noqa: BLE001
        gagal.append(f"import transformers gagal: {e}")

    # 6. CLI hf dan ruang kosong cache
    hf = lokasi_hf_cli()
    print(f"CLI hf      {hf if hf else 'tidak ditemukan (pasang huggingface_hub >= 1.0)'}")
    folder_cache = Path(hf_home) if hf_home else Path.home()
    while not folder_cache.exists() and folder_cache != folder_cache.parent:
        folder_cache = folder_cache.parent
    try:
        bebas = shutil.disk_usage(folder_cache).free / 1e9
        print(f"Ruang kosong {bebas:.1f} GB di drive cache ({folder_cache.anchor or folder_cache})")
        if bebas < RUANG_MIN_GB:
            catatan.append(f"PERINGATAN: ruang kosong drive cache < {RUANG_MIN_GB} GB. Set HF_HOME ke drive yang lega"
                           " sebelum mengunduh model.")
    except OSError:
        pass

    if catatan:
        print()
        for c in catatan:
            print(c)
    if gagal:
        print("\nGAGAL:")
        for g in gagal:
            print(f"  - {g}")
        return 1
    print("\nOK: pemeriksaan inti lolos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
