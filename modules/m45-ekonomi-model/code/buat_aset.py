r"""Pembuat aset assets/models/harga-snapshot.js dari sidecar riset R45.  [dijalankan] — pustaka standar, < 1 detik.

Pemakaian (dari root proyek):
    .work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\buat_aset.py

Aset ini hanya MENGEMAS data bersumber dan bertanggal dari research/data/R45-ekonomi-model.json
(FOUNDATION-SPEC §5: "aset tabel bersumber berasal langsung dari sidecar riset; builder hanya mengemasnya").
Tidak ada angka yang diubah. Tambahan builder: (1) syarat mesin untuk aturan pemilih model, disalin dari
tabel R45 §7.5 (sidecar hanya memuat saran, alasan, dan pertanyaan); (2) metadata, sumber, dan lisensi.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIDECAR = ROOT / "research" / "data" / "R45-ekonomi-model.json"
KELUAR = ROOT / "assets" / "models" / "harga-snapshot.js"

# Syarat aturan dari tabel R45 §7.5 (AND antar-kunci, OR di dalam daftar). Teks syarat ditampilkan apa adanya di lab.
SYARAT = {
    "R1": ({"privasi": ["tidak boleh keluar"]}, "privasi = data tidak boleh keluar jaringan"),
    "R2": ({"privasi": ["residensi"]}, "privasi = wajib residensi wilayah"),
    "R3": ({"latensi": ["bebas"], "volume": ["sedang", "tinggi"]}, "latensi = boleh menunggu, dan volume sedang/tinggi"),
    "R4": ({"latensi": ["real-time"]}, "latensi = real-time"),
    "R5": ({"mutu": ["terdepan"]}, "mutu = terdepan"),
    "R6": ({"tugas": ["klasifikasi", "ekstraksi"], "mutu": ["rendah", "sedang"]}, "tugas klasifikasi/ekstraksi, dan mutu rendah/sedang"),
    "R7": ({"volume": ["tinggi"], "tugas": ["campuran"]}, "volume tinggi, dan tugas campuran"),
    "R8": ({"konteks": ["100K-272K", ">272K"]}, "konteks 100K–272K atau > 272K"),
    "R9": ({"modalitas": ["gambar", "audio", "video"]}, "modalitas selain teks"),
    "R10": ({"bobot_terbuka": [True]}, "perlu bobot terbuka"),
    "R11": ({"volume": ["rendah"]}, "volume rendah"),
}


def main() -> int:
    d = json.loads(SIDECAR.read_text(encoding="utf-8"))
    aturan = []
    for a in d["pemilih_aturan"]["aturan"]:
        syarat, teks = SYARAT[a["id"]]
        aturan.append(dict(a, syarat=syarat, syarat_teks=teks))
    aider = [
        {
            "model": r["model"], "tanggal": r["tanggal"], "lulus": r["lulus_pct"],
            "usd": r["usd_per_tugas"], "n": r["n_tugas"], "detik": r["detik_per_tugas"], "format": r["edit_format"],
        }
        for r in d["biaya_per_tugas_aider"]["baris"]
    ]
    aset = {
        "format": "harga-snapshot-v1",
        "meta": {
            "judul": "Snapshot harga resmi LLM API + data pendukung ekonomi model (M45)",
            "tanggal_data": d["harga_snapshot"]["_tanggal"],
            "dikemas": "2026-12-26",
            "skrip": "modules/m45-ekonomi-model/code/buat_aset.py",
            "sumber_riset": "research/data/R45-ekonomi-model.json",
            "catatan": (
                "USD per 1 juta token, tarif Standard. Harga adalah fakta dari halaman resmi vendor pada tanggal baca; "
                "berubah bulanan. Token tulis cache pada vendor tanpa tarif tulis terpisah (null atau 0) ditagih tarif input "
                "biasa (koreksi builder M45, lihat NOTICE). Peta effort ke token thinking adalah asumsi ilustratif."
            ),
        },
        "model": d["harga_snapshot"]["model"],
        "model_sumber": d["harga_snapshot"]["_sumber"],
        "model_catatan": d["harga_snapshot"]["_catatan"],
        "pengubah": d["pengubah_harga"]["baris"],
        "deret": {"sumber": d["deret_harga"]["_sumber"], "catatan": d["deret_harga"]["_catatan"], "seri": d["deret_harga"]["seri"]},
        "setara": {
            "sumber": d["harga_kemampuan_setara"]["_sumber"],
            "gpqa": d["harga_kemampuan_setara"]["gpqa_setara_gpt4_0314"],
            "mmlu": d["harga_kemampuan_setara"]["mmlu_setara_gpt4_0314"],
            "laju": d["harga_kemampuan_setara"]["laju_bersumber"],
        },
        "aider": {
            "sumber": d["biaya_per_tugas_aider"]["_sumber"],
            "lisensi": "Apache-2.0 (repositori Aider-AI/aider); subset field disalin apa adanya dengan atribusi",
            "catatan": (
                "225 latihan Exercism (C++, Go, Java, JavaScript, Python, Rust); usd = total_cost / test_cases per run "
                "(223–225); lulus = pass_rate_2; usd null = biaya tidak tercatat (model lokal/gratis/tidak dilaporkan)."
            ),
            "baris": aider,
        },
        "tokenizer": {"sumber": d["tokenizer_banding"]["_sumber"], "karakter": d["tokenizer_banding"]["karakter"], "hasil": d["tokenizer_banding"]["hasil"]},
        "gpu": {"sumber": d["gpu_sewa"]["_sumber"], "baris": d["gpu_sewa"]["baris"], "b200_2026_03_28": d["gpu_sewa"]["pembanding_2026_03_28_B200"]},
        "permukaan": {
            "catatan": d["permukaan_biaya"]["_sumber"],
            "effort": d["permukaan_biaya"]["effort_token_thinking"],
            "konteks": d["permukaan_biaya"]["konteks_input"],
            "jawaban": d["permukaan_biaya"]["token_jawaban"],
            "usd": d["permukaan_biaya"]["usd"],
        },
        "pemilih": {"sumber": d["pemilih_aturan"]["_sumber"] + "; syarat dari tabel R45 §7.5", "aturan": aturan, "vektor": d["pemilih_aturan"]["vektor_uji"]},
        "vektor_uji": d["vektor_uji"],
    }
    js_json = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
    sha = hashlib.sha256(js_json.encode("utf-8")).hexdigest()[:16]
    teks = (
        "/* harga-snapshot — harga resmi LLM API (24 Des 2026) + data pendukung M45 Ekonomi LLM & Memilih Model\n"
        "   Dikemas builder M45 (2026-12-26) oleh modules/m45-ekonomi-model/code/buat_aset.py dari research/data/R45-ekonomi-model.json.\n"
        f"   Sumber, lisensi, dan perubahan: harga-snapshot.NOTICE.md. SHA-256 JSON berawalan {sha}. */\n"
        "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
        f"V.assets['harga-snapshot'] = {js_json};\n"
        "})();\n"
    )
    KELUAR.write_text(teks, encoding="utf-8")
    print(f"model {len(aset['model'])} | pengubah {len(aset['pengubah'])} | seri {len(aset['deret']['seri'])} | "
          f"aider {len(aider)} (berbiaya {sum(1 for r in aider if r['usd'])}) | aturan {len(aturan)} | vektor pemilih {len(aset['pemilih']['vektor'])}")
    print(f"tulis {KELUAR.relative_to(ROOT).as_posix()}: {KELUAR.stat().st_size:,} byte; sha256 JSON {sha}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
