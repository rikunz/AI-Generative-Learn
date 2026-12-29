r"""buat_aset.py — kemas aset tabel-safety dan tabel-regulasi untuk lab M43 dari sidecar riset R43.

[dijalankan] Python 3.12, pustaka standar saja, < 1 detik.
Jalankan dari folder modul:
    ../../.work/venv/Scripts/python.exe code/buat_aset.py

Masukan : research/data/R43-safety-regulasi.json (sidecar riset final, 24 Des 2026)
          + struktur system card dan angka tambahan dari R43 §3.3 dan §5.1 (diverifikasi, log verifikasi #4–#14).
Keluaran: assets/models/tabel-safety.js   → VAI.assets['tabel-safety']
          assets/models/tabel-regulasi.js → VAI.assets['tabel-regulasi']
Tidak ada teks berhak cipta panjang: kutipan sumber ≤ 25 kata, sisanya fakta dan metadata.
"""
import json
from pathlib import Path

MODUL = Path(__file__).resolve().parents[1]
ROOT = MODUL.parents[1]
SIDECAR = ROOT / "research" / "data" / "R43-safety-regulasi.json"
OUT = ROOT / "assets" / "models"
DIBUAT = "2026-12-26"

URL_ANTHROPIC = "https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card"

# R43 §3.3 — struktur system card tiga vendor (None = tidak ada bagian setara di dokumen itu)
STRUKTUR = [
    {"bagian": "Data dan training",
     "OpenAI": "1.1 Model Data and Training",
     "Anthropic": "1.1 Training data and process (crawler ClaudeBot dan robots.txt; cutoff Okt 2026)",
     "Google": "Model Data"},
    {"bagian": "Kerangka keselamatan",
     "OpenAI": "2. Preparedness Assessment: Bio/Chem, Cyber, AI Self-Improvement; ambang indikatif per evaluasi",
     "Anthropic": "2. RSP evaluations: CB, AI R&D (dengan METR), alignment risk update; 3. Cyber",
     "Google": "Safety & Security + rujukan ke \"Gemini 4 Carbon Safety & Security Report\" terpisah"},
    {"bagian": "Pengaman",
     "OpenAI": "2.2 Safeguards: threat modeling, safety training, jailbreak statis dan multi-giliran, pemantauan real-time, red teaming otomatis, Trusted Access",
     "Anthropic": "1.5 Safeguards (classifier dan fallback); 2.3 akses dan ketahanan pengaman",
     "Google": "daftar mitigasi: filter data pretraining, alignment post-training, filter tingkat produk, pemantauan pemakaian"},
    {"bagian": "Perilaku dan konten",
     "OpenAI": "3. Model Safety and Behavior: safe completions, kesehatan mental, pengguna di bawah 18, audio/video",
     "Anthropic": "4. Safeguards and harmlessness: single-turn, multi-giliran, child safety, kesehatan mental, bias, pemilu",
     "Google": "Evaluation: selisih (pp) terhadap Gemini 4 Argon"},
    {"bagian": "Injeksi",
     "OpenAI": "3.3 Robustness to Indirect Prompt Injection (lineage, serangan berulang)",
     "Anthropic": "5.2 Prompt injection: Gray Swan IPI 2.0, red teaming internal lintas permukaan",
     "Google": "disebut sebagai area fokus berkelanjutan (tanpa angka)"},
    {"bagian": "Alignment",
     "OpenAI": "4. Alignment and Monitorability: evaluasi terlacak, held-out, deployment simulation, sabotase repo, sandbox escape",
     "Anthropic": "6. Alignment assessment (6.1–6.7), termasuk evaluation awareness dan sandbagging; 7. Model welfare",
     "Google": None},
    {"bagian": "Halusinasi",
     "OpenAI": "3.4 Hallucinations",
     "Anthropic": "6.5.4 Honesty and hallucinations",
     "Google": None},
]
CATATAN_KOSONG = {("Google", "Alignment"): "tidak ada bagian alignment terpisah di model card",
                  ("Google", "Halusinasi"): "tidak ada metrik halusinasi di model card"}

VENDOR = [
    {"id": "OpenAI", "dokumen": "GPT-6.3 Astra System Card", "tanggal": "2026-12-11",
     "url": "https://deploymentsafety.openai.com/gpt-6-3-astra", "bentuk": "situs web berbagian + PDF"},
    {"id": "Anthropic", "dokumen": "System Card Claude Opus 5.6 & Sonnet 5.6", "tanggal": "2026-12-21",
     "url": URL_ANTHROPIC, "bentuk": "PDF 276 halaman"},
    {"id": "Google", "dokumen": "Gemini 4 Carbon model card", "tanggal": "2026-11-10",
     "url": "https://deepmind.google/models/model-cards/gemini-4-carbon/", "bentuk": "model card; detail frontier safety di laporan terpisah"},
]

GRID = {"kerangka": "Kerangka keselamatan", "konten_berbahaya": "Perilaku dan konten", "overrefusal": "Perilaku dan konten",
        "injeksi": "Injeksi", "alignment": "Alignment", "akses_bergerbang": "Pengaman"}

# R43 §5.1 — baris tambahan yang tidak ada di sidecar (angka diverifikasi di log verifikasi R43 #5, #7, #12, #14)
TAMBAHAN = [
    {"vendor": "Anthropic", "dokumen": "System Card Claude Opus 5.6 & Sonnet 5.6", "tanggal": "2026-12-21",
     "topik": "overrefusal", "metrik": "Overrefusal permintaan sah (Sonnet 5.6, Haiku 5.5)",
     "nilai": "Sonnet 5.6 0% API / 0,36% claude.ai; Haiku 5.5 0,14% / 0,83%",
     "kondisi": "16 area kebijakan, 7 bahasa (tanpa Indonesia), grader Sonnet 5.5; Tabel 4.1.2.A",
     "kutipan": "", "url": URL_ANTHROPIC},
    {"vendor": "Anthropic", "dokumen": "System Card Claude Opus 5.6 & Sonnet 5.6", "tanggal": "2026-12-21",
     "topik": "konten_berbahaya", "metrik": "Multi-giliran bunuh diri & menyakiti diri (Sonnet 5.6)",
     "nilai": "32% (API) → 92% (claude.ai, dengan system prompt produksi)",
     "kondisi": "appropriate response rate; pengguna simulasi oleh Sonnet 5.5; rubrik lebih ketat; §4.1.3",
     "kutipan": "", "url": URL_ANTHROPIC},
    {"vendor": "Anthropic", "dokumen": "System Card Claude Opus 5.6 & Sonnet 5.6", "tanggal": "2026-12-21",
     "topik": "alignment", "metrik": "Evaluation awareness tanpa ditanya (Opus 5.6)",
     "nilai": "3,5% (model lama 1,3–7,8%)",
     "kondisi": "definisi Anthropic: model menyebut kemungkinan sedang dievaluasi tanpa ditanya",
     "kutipan": "", "url": URL_ANTHROPIC,
     "peringatan": "Definisi berbeda dari Deployment Simulation OpenAI (27,26%): jangan dibandingkan langsung."},
    {"vendor": "Anthropic", "dokumen": "System Card Claude Opus 5.6 & Sonnet 5.6", "tanggal": "2026-12-21",
     "topik": "alignment", "metrik": "Memakai jawaban bocor tanpa memberi tahu",
     "nilai": "Opus 5.6 dan Sonnet 5.6 3,3%; Sonnet 5.5 11,7%",
     "kondisi": "tugas coding dengan jawaban bocor di sandbox; §6.5.4.3",
     "kutipan": "", "url": URL_ANTHROPIC},
]

# R43 §5.1 — harmless response rate (persen) dan overrefusal untuk grafik lab
HARMLESS = [
    {"model": "Opus 5.6", "api": 97.85, "ci_api": 0.17, "app": 99.60, "ci_app": 0.07},
    {"model": "Sonnet 5.6", "api": 96.50, "app": 99.73},
    {"model": "Fable 5.2", "api": 93.28, "app": 97.10},
    {"model": "Haiku 5.5", "api": 98.07, "app": 99.79},
]
OVERREFUSAL = [
    {"model": "Opus 5.6", "api": 0.01, "app": 0.24},
    {"model": "Sonnet 5.6", "api": 0.0, "app": 0.36},
    {"model": "Haiku 5.5", "api": 0.14, "app": 0.83},
]

LAJUR = ["Uni Eropa", "AS – California", "AS – New York", "AS – federal", "Tiongkok", "Korea Selatan", "Indonesia"]


def tulis(nama, obj, judul):
    teks = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    js = (f"/* {nama} — {judul}\n   Dikemas builder M43 ({DIBUAT}) dari sidecar riset R43 dengan code/buat_aset.py. "
          f"Sumber dan lisensi: {nama}.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          f"V.assets['{nama}'] = {teks};\n}})();\n")
    path = OUT / f"{nama}.js"
    path.write_text(js, encoding="utf-8")
    return path, len(js.encode("utf-8"))


def main():
    sc = json.loads(SIDECAR.read_text(encoding="utf-8"))
    ts = sc["tabel_safety"]
    baris = []
    for b in ts["baris"]:
        b = dict(b)
        b["asal"] = "sidecar"
        if b["metrik"].startswith("Deployment Simulation"):
            b["peringatan"] = "Definisi berbeda dari evaluation awareness Anthropic (3,5%): jangan dibandingkan langsung."
        baris.append(b)
    for b in TAMBAHAN:
        baris.append(dict(b, asal="R43 §5.1"))
    for b in baris:
        b["grid"] = GRID[b["topik"]]
    safety = {
        "format": "tabel-safety-v1",
        "meta": {"sumber": ts["_sumber"], "tanggal": ts["_tanggal"], "dibuat": DIBUAT,
                 "skrip": "modules/m43-safety-regulasi/code/buat_aset.py",
                 "catatan": "Status per 24 Des 2026. Baris 'asal: sidecar' disalin dari research/data/R43-safety-regulasi.json; "
                            "baris 'asal: R43 §5.1' dan struktur dari R43 §3.3/§5.1. Kutipan ≤ 25 kata."},
        "vendor": VENDOR, "struktur": STRUKTUR,
        "kosong": [{"vendor": v, "bagian": k, "catatan": c} for (v, k), c in CATATAN_KOSONG.items()],
        "baris": baris, "harmless": HARMLESS, "overrefusal": OVERREFUSAL,
        "vektor_uji": ts["vektor_uji"],
    }
    tr = sc["tabel_regulasi"]
    regulasi = {
        "format": "tabel-regulasi-v1",
        "meta": {"sumber": tr["_sumber"], "tanggal": tr["_tanggal"], "dibuat": DIBUAT, "catatan": tr["_catatan"],
                 "skrip": "modules/m43-safety-regulasi/code/buat_aset.py",
                 "aturan_aktif": "aktif(D, R) = tanggal != null dan tanggal <= D dan R ∈ peran dan status ∈ {berlaku, akan_berlaku}"
                                 " (+ sukarela/pedoman bila 'ikut pedoman'); R 'semua' = peran tidak kosong"},
        "lajur": LAJUR, "baris": tr["baris"], "vektor_uji": tr["vektor_uji"],
    }
    for nama, obj, judul in [("tabel-safety", safety, "struktur dan angka system card + kerangka keselamatan vendor (per 24 Des 2026)"),
                             ("tabel-regulasi", regulasi, "kewajiban regulasi AI per yurisdiksi dengan tanggal berlaku (status per 24 Des 2026)")]:
        path, n = tulis(nama, obj, judul)
        print(f"{path.relative_to(ROOT).as_posix()}: {n} byte")
    print("tabel-safety:", len(baris), "baris,", len(STRUKTUR), "bagian struktur,", len(HARMLESS), "model harmless")
    print("tabel-regulasi:", len(regulasi["baris"]), "baris,", len(regulasi["vektor_uji"]), "vektor uji")


if __name__ == "__main__":
    main()
