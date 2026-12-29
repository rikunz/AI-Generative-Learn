"""buat_aset.py — kemas sidecar riset R44 menjadi aset browser assets/models/frontier-data.js.

Tingkat verifikasi: [dijalankan] (Python 3.12, hanya pustaka standar).

Pemakaian (dari folder modules/m44-frontier-2026):
    python code/buat_aset.py

Yang dilakukan:
1. membaca research/data/R44-frontier-2026.json (sidecar final, 24 Des 2026);
2. menerapkan tiga koreksi teks yang terdokumentasi (KOREKSI di bawah, alasan di NOTICE);
3. membuang `vektor_uji` (dipakai selftest lewat nilai tertulis di labs.js, bukan dari aset);
4. memvalidasi dengan validasi_frontier.validasi (harus 0 pelanggaran);
5. menghitung ulang vektor uji lab dari data (cocokkan dengan R44 §7);
6. menulis skrip klasik yang mengisi VAI.assets['frontier-data'] (tanpa fetch, aman untuk file://).
"""
import json
import statistics
import sys
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from validasi_frontier import validasi  # noqa: E402

SIDECAR = ROOT / "research" / "data" / "R44-frontier-2026.json"
OUT = ROOT / "assets" / "models" / "frontier-data.js"

# (id klaim, kolom, teks lama yang harus ada, teks baru, alasan)
KOREKSI = [
    ("K049", "sumber", "Anthropic, Measuring model capabilities for pacing the frontier (J. Kaplan)",
     "Anthropic, Measuring model capabilities for pacing the frontier",
     "nama penulis tidak terverifikasi (R44 §15; verifikator menghapusnya dari §13)"),
    ("K095", "penjelasan", "Selisih waktu sejak 2024 berkisar 1-7,5 bulan pada indeks ini.",
     "Sejak 2025 selisihnya 1,1–7,5 bulan (median 5,7; 13 titik) pada indeks ini; pada April–Juni 2024 masih 13–15 bulan.",
     "data frontier_terbuka_tertutup.selisih: Mixtral 8x22B 13,1, Llama 3-70B 13,2, Qwen2-72B 14,8 bulan (2024)"),
    ("K096", "kutipan",
     "Asal-usul: kesan dari era GPT-4 (2023). Data ECI 2024-2026 menunjukkan selisih 1-7,5 bulan; DeepSeek-R1 hanya ±1 bulan di belakang o1.",
     "Asal-usul: kesan dari era GPT-4 (2023). Data ECI sejak 2025 menunjukkan selisih 1,1–7,5 bulan (pada April–Juni 2024 masih 13–15 bulan); DeepSeek-R1 hanya ±1 bulan di belakang o1.",
     "sama dengan K095"),
]


def terapkan_koreksi(data):
    per_id = {b["id"]: b for b in data["klaim_berlabel"]["baris"]}
    log = []
    for kid, kol, lama, baru, alasan in KOREKSI:
        b = per_id[kid]
        if b[kol] != lama:
            raise SystemExit(f"koreksi {kid}.{kol}: teks lama tidak cocok, cek ulang sidecar")
        b[kol] = baru
        log.append({"id": kid, "kolom": kol, "lama": lama, "baru": baru, "alasan": alasan})
    return log


def median_jeda(baris, awal, akhir):
    """Median selisih hari antar-TANGGAL UNIK rilis tertutup tiga vendor besar dalam [awal, akhir]."""
    tgl = sorted({b["tanggal"] for b in baris if b["vendor"] in ("OpenAI", "Anthropic", "Google")
                  and b["jenis"] == "tertutup" and awal <= b["tanggal"] <= akhir})
    d = [date.fromisoformat(t) for t in tgl]
    jeda = [(b - a).days for a, b in zip(d, d[1:])]
    return statistics.median(jeda), len(tgl)


def terbaru(baris, vendor, t):
    c = [b for b in baris if b["vendor"] == vendor and b["jenis"] == "tertutup" and b["tanggal"] <= t]
    return c[-1]["model"] if c else None


def vektor_uji(data):
    """Hitung ulang vektor uji R44 §7 dari data aset."""
    out = {}
    e = data["enam_alasan"]
    terbuka, tertutup = ["DeepSeek", "Kimi (Moonshot)", "Qwen (Alibaba)"], ["GPT (OpenAI)", "Claude (Anthropic)", "Gemini (Google)"]
    rata = lambda kel, idx: sum(e["sel"][k][i]["kekuatan"] for k in kel for i in idx) / (len(kel) * len(idx))
    out["enam: rata alasan 3-4 terbuka/tertutup"] = (round(rata(terbuka, [2, 3]), 4), round(rata(tertutup, [2, 3]), 4))
    out["enam: rata alasan 5-6 terbuka/tertutup"] = (round(rata(terbuka, [4, 5]), 4), round(rata(tertutup, [4, 5]), 4))
    out["enam: total per keluarga"] = [sum(c["kekuatan"] for c in e["sel"][k]) for k in e["keluarga"]]
    m = data["matriks_keterbukaan"]
    inti = ["arsitektur", "jumlah_parameter", "compute"]
    out["matriks: status per vendor"] = {v["vendor"]: dict(Counter(c["status"] for c in v["sel"].values())) for v in m["baris"]}
    out["matriks: 'tidak' inti per vendor"] = {v["vendor"]: sum(v["sel"][a]["status"] == "tidak" for a in inti) for v in m["baris"]}
    n_tidak = sum(c["status"] == "tidak" for v in m["baris"] for c in v["sel"].values())
    out["matriks: porsi 'tidak'"] = f"{n_tidak}/{len(m['baris']) * len(m['aspek'])} = {n_tidak / (len(m['baris']) * len(m['aspek'])):.4f}"
    L = data["linimasa_rilis"]["baris"]
    out["linimasa: baris per vendor"] = dict(Counter(b["vendor"] for b in L))
    out["linimasa: median jeda 2025 (hari, n tanggal)"] = median_jeda(L, "2025-01-01", "2025-12-31")
    out["linimasa: median jeda 1 Jul-24 Des 2026"] = median_jeda(L, "2026-07-01", "2026-12-24")
    for t in ("2026-10-01", "2026-12-24"):
        out[f"linimasa: terbaru per {t}"] = [terbaru(L, v, t) for v in ("OpenAI", "Anthropic", "Google")]
    T = {b["id_api"]: b for b in data["snapshot_tier"]["baris"]}
    a, l = T["gpt-6.3-astra"], T["gpt-6-luna"]
    out["tier: rasio harga Astra:Luna"] = (a["harga_input"] / l["harga_input"], a["harga_output"] / l["harga_output"])
    out["tier: campuran 3:1 Astra, Haiku"] = ((3 * 8 + 40) / 4, (3 * 0.1 + 0.5) / 4)
    out["tier: selisih ECI Astra-Luna"] = round(a["eci"]["eci"] - l["eci"]["eci"], 4)
    pwin = lambda ra, rb: 1 / (1 + 10 ** (-(ra - rb) / 400))
    out["tier: pWin Astra-Luna"] = round(pwin(a["arena"]["rating"], l["arena"]["rating"]), 4)
    out["tier: pWin Fable-Haiku"] = round(pwin(T["claude-fable-5-2"]["arena"]["rating"], T["claude-haiku-5-5"]["arena"]["rating"]), 4)
    out["tier: rasio Carbon:Helium (input)"] = round(T["gemini-4-carbon"]["harga_input"] / T["gemini-helium"]["harga_input"], 4)
    k = data["klaim_berlabel"]["baris"]
    per = {b["id"]: b for b in k}
    kunci = [per[i]["label"] for i in data["kuis_urutan"]["id"]]
    out["kuis: kunci 15 soal"] = kunci
    out["kuis: skor bila semua 'resmi'"] = sum(x == "resmi" for x in kunci)
    tukar = {"resmi": "terukur", "terukur": "resmi", "spekulasi": "spekulasi"}
    out["kuis: skor bila resmi/terukur tertukar"] = sum(tukar[x] == x for x in kunci)
    out["kuis: label seluruh tabel"] = dict(Counter(b["label"] for b in k))
    out["kuis: label klaim kuis"] = dict(Counter(b["label"] for b in k if b.get("kuis")))
    return out


def main():
    data = json.loads(SIDECAR.read_text(encoding="utf-8"))
    log = terapkan_koreksi(data)
    data.pop("vektor_uji", None)
    salah = validasi(data)
    if salah:
        raise SystemExit(f"validasi gagal: {salah[:5]}")
    aset = {
        "format": "frontier-data-v1",
        "meta": {
            "judul": "Data frontier berlabel R44: klaim, matriks keterbukaan, enam alasan, linimasa rilis, snapshot tier, garis depan ECI",
            "tanggal_data": "2026-12-24",
            "dikemas": "2026-12-26",
            "sumber": "research/data/R44-frontier-2026.json (riset swarm R44, status final, diverifikasi 24 Des 2026)",
            "skrip": "modules/m44-frontier-2026/code/buat_aset.py",
            "lisensi_data": "Klaim = kutipan pendek beratribusi dari dokumen primer (URL per baris). Skor papan yang dibundel hanya Epoch AI ECI dan dataset Arena (keduanya CC BY 4.0). Angka Artificial Analysis dan ARC Prize hanya muncul sebagai kalimat kutipan, tidak sebagai data plot (ToS melarang reproduksi).",
            "koreksi": log,
        },
    }
    for k, v in data.items():
        aset[k] = v
    js = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
    js = js.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    head = ("/* frontier-data — data frontier berlabel R44 (data 24 Des 2026)\n"
            "   Dikemas builder M44 (2026-12-26) oleh modules/m44-frontier-2026/code/buat_aset.py dari research/data/R44-frontier-2026.json.\n"
            "   Sumber, lisensi, dan koreksi: frontier-data.NOTICE.md. */\n")
    OUT.write_text(head + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
                   + "V.assets['frontier-data'] = " + js + ";\n})();\n", encoding="utf-8")
    print(f"ditulis {OUT.relative_to(ROOT).as_posix()} ({OUT.stat().st_size / 1024:.1f} kB); koreksi: {[c['id'] for c in log]}")
    for k, v in vektor_uji(data).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
