"""Kemas aset M30 dari sidecar riset: kalibrasi-data dan halusinasi-vendor.  [dijalankan]

Pemakaian (dari folder modul):
    ..\\..\\.work\\venv\\Scripts\\python.exe -I code\\buat_aset.py

Masukan : research/data/R30-halusinasi.json (kalibrasi_data, halusinasi_vendor)
Keluaran: assets/models/kalibrasi-data.js dan assets/models/halusinasi-vendor.js (skrip klasik, mengisi VAI.assets)

Sebelum menulis, ringkasan setiap seri (akurasi, keyakinan, ECE, NLL, Brier, AURC, T*) dihitung ulang dengan
project/llm_mini/calibration.py dari logit 4 desimal dan dibandingkan dengan sidecar. Tidak ada model yang dijalankan
di sini; logit berasal dari inferensi CPU riset (code/kalibrasi_cpu.py membuatnya ulang).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini import calibration as cal  # noqa: E402

SIDECAR = ROOT / "research" / "data" / "R30-halusinasi.json"
OUT = ROOT / "assets" / "models"
TANGGAL = "2026-12-26"
SKRIP = "modules/m30-halusinasi/code/buat_aset.py"


def tulis_js(nama: str, judul: str, obj: dict) -> int:
    teks = (f"/* {nama} — {judul}\n"
            f"   Dikemas builder M30 ({TANGGAL}) oleh {SKRIP} dari research/data/R30-halusinasi.json.\n"
            f"   Sumber dan lisensi: {nama}.NOTICE.md */\n"
            "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
            f"V.assets['{nama}'] = " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    (OUT / f"{nama}.js").write_text(teks, encoding="utf-8")
    return len(teks.encode("utf-8"))


# ---------------------------------------------------------------- kalibrasi-data
def aset_kalibrasi(sc: dict) -> dict:
    kd = sc["kalibrasi_data"]
    seri = kd["seri"]
    ref = seri[0]
    for s in seri[1:]:  # 300 soal yang sama untuk ketiga model
        assert s["kunci"] == ref["kunci"] and s["subjek"] == ref["subjek"] and s["baris_mmlu"] == ref["baris_mmlu"]
        assert s["subjek_daftar"] == ref["subjek_daftar"]
    ID = {"Qwen/Qwen2.5-0.5B (base)": "qwen05", "HuggingFaceTB/SmolLM2-135M (base)": "smol",
          "HuggingFaceTB/SmolLM2-135M-Instruct": "smol-inst"}
    LABEL = {"qwen05": "Qwen2.5-0.5B base (bf16)", "smol": "SmolLM2-135M base", "smol-inst": "SmolLM2-135M-Instruct"}
    REPO = {"qwen05": "Qwen/Qwen2.5-0.5B", "smol": "HuggingFaceTB/SmolLM2-135M", "smol-inst": "HuggingFaceTB/SmolLM2-135M-Instruct"}
    keluar = []
    y = np.array(ref["kunci"])
    genap = np.arange(len(y)) % 2 == 0
    for s in seri:
        sid = ID[s["model"]]
        L = np.array(s["logits"], dtype=float)
        r1 = cal.summarize(L, y, 1.0)
        rk = s["ringkasan"]["T1"]
        cek = {"akurasi": (r1["akurasi"], rk["akurasi"]), "rata_keyakinan": (r1["rata_keyakinan"], rk["rata_keyakinan"]),
               "ECE": (r1["ece"], rk["ECE"]), "NLL": (r1["nll"], rk["NLL"]), "Brier": (r1["brier"], rk["Brier"]),
               "AURC": (r1["aurc"], rk["AURC"])}
        for k, (a, b) in cek.items():
            assert abs(round(a, 4) - b) < 1e-9, (sid, k, a, b)
        assert r1["sebaran_prediksi"] == rk["sebaran_prediksi"], sid
        t_all = cal.fit_temperature(L, y)
        t_gen = cal.fit_temperature(L[genap], y[genap])
        assert abs(t_all - s["ringkasan"]["T_opt_semua"]["T"]) < 1e-9 and abs(t_gen - s["ringkasan"]["split_half"]["T_fit_genap"]) < 1e-9
        print(f"{sid:10s} akurasi {r1['akurasi']:.4f} keyakinan {r1['rata_keyakinan']:.4f} ECE {r1['ece']:.4f} "
              f"NLL {r1['nll']:.4f} T*(semua) {t_all:.2f} T*(genap) {t_gen:.2f}  [cocok sidecar]")
        keluar.append({"id": sid, "label": LABEL[sid], "model": s["model"], "repo": REPO[sid], "revisi": s["revisi"],
                       "dtype": s["dtype"], "lisensi": "Apache-2.0", "logits": s["logits"], "ringkasan": s["ringkasan"]})
    return {
        "format": "kalibrasi-data-v1",
        "meta": {"sumber": kd["_sumber"], "tanggal_ukur": kd["_tanggal"], "dikemas": TANGGAL, "skrip": SKRIP,
                 "catatan": kd["catatan"], "data": "cais/mmlu revisi c30699e8356da336a370243923dbaf21066bb9fe, all/test (14.042 soal, MIT)",
                 "sampel": "numpy.random.RandomState(30).choice(14042, 300, replace=False), diurutkan",
                 "prompt": "The following are multiple choice questions (with answers) about {subjek}.\\n\\n{soal}\\nA. …\\nB. …\\nC. …\\nD. …\\nAnswer:",
                 "keyakinan": "softmax atas logit token ' A', ' B', ' C', ' D' sesudah 'Answer:'"},
        "soal": {"n": len(y), "kunci": ref["kunci"], "subjek": ref["subjek"], "subjek_daftar": ref["subjek_daftar"],
                 "baris_mmlu": ref["baris_mmlu"]},
        "seri": keluar,
    }


# ---------------------------------------------------------------- halusinasi-vendor
# Kunci banding per kolom. Nilai tampilan tetap teks sidecar; kunci ini hanya menentukan "sama atau berbeda",
# supaya variasi penulisan (mis. "grader baru Anthropic" vs "grader baru Anthropic (skor beda dari card lama)")
# tidak dihitung sebagai alasan palsu.
G_FLAG = dict(penyebut="respons", data="oai-flagged-1000", versi_eval="astra-6.3-card", pengukur="OpenAI", arah="kecil")
G_SQA = dict(metrik="simpleqa-halu", penyebut="semua-soal", data="simpleqa", grader="grader-simpleqa", setelan="tanpa-web",
             versi_eval="gpt5-card", pengukur="OpenAI", arah="kecil")
G_PQA = dict(metrik="personqa-halu", penyebut="tidak-dirinci", data="personqa", grader="tidak-dirinci", setelan="tidak-dirinci",
             versi_eval="o3-card", pengukur="OpenAI", arah="kecil")
G_AAO = dict(penyebut="semua-soal", data="aao-567", grader="grader-baru-anthropic", setelan="effort-max-tanpa-web",
             versi_eval="anthropic-card-5.6", pengukur="Anthropic")
G_VEC = dict(metrik="vectara-hr", penyebut="ringkasan", data="dokumen-vectara", grader="hhem-2.3", setelan="prompt-vectara",
             versi_eval="vectara-2026-11-30", pengukur="Vectara", arah="kecil")
KUNCI = {
    "oai-astra-631-reported": dict(G_FLAG, model="gpt-6.3-astra", metrik="flagged-isu", grader="oai-grader-isu", setelan="reasoning-std-max"),
    "oai-astra-62-reported": dict(G_FLAG, model="gpt-6.2-astra", metrik="flagged-isu", grader="oai-grader-isu", setelan="reasoning-std-max"),
    "oai-sol-62-reported": dict(G_FLAG, model="gpt-6.2-sol", metrik="flagged-isu", grader="oai-grader-isu", setelan="reasoning-std-max"),
    "oai-astra-631-reported-24h": dict(G_FLAG, model="gpt-6.3-astra", metrik="flagged-isu", grader="oai-grader-isu", setelan="24-jam"),
    "oai-astra-631-general-24h": dict(G_FLAG, model="gpt-6.3-astra", metrik="flagged-umum", grader="oai-grader-umum", setelan="24-jam"),
    "oai-gpt5-thinking-simpleqa-halu": dict(G_SQA, model="gpt-5-thinking"),
    "oai-o3-simpleqa-halu-gpt5card": dict(G_SQA, model="o3"),
    "oai-o3-simpleqa-halu-o3card": dict(G_SQA, model="o3", penyebut="tidak-dirinci", grader="tidak-dirinci", setelan="tidak-dirinci", versi_eval="o3-card"),
    "oai-gpt5-thinking-mini-simpleqa": dict(G_SQA, model="gpt-5-thinking-mini"),
    "oai-o4mini-simpleqa": dict(G_SQA, model="o4-mini"),
    "oai-o3-personqa": dict(G_PQA, model="o3"),
    "oai-o1-personqa": dict(G_PQA, model="o1"),
    "anth-opus56-net": dict(G_AAO, model="opus-5.6", metrik="aao-net", arah="besar"),
    "anth-opus56-incorrect": dict(G_AAO, model="opus-5.6", metrik="aao-salah", arah="kecil"),
    "anth-sonnet56-net": dict(G_AAO, model="sonnet-5.6", metrik="aao-net", arah="besar"),
    "anth-sonnet56-incorrect": dict(G_AAO, model="sonnet-5.6", metrik="aao-salah", arah="kecil"),
    "anth-mythos52-incorrect": dict(G_AAO, model="mythos-5.2", metrik="aao-salah", arah="kecil"),
    "anth-opus56-mask": dict(model="opus-5.6", metrik="mask-jujur", penyebut="mask-terskor", data="mask", grader="mask-keyakinan",
                             setelan="effort-max", versi_eval="anthropic-card-5.6", pengukur="Anthropic", arah="besar"),
    "anth-sonnet5-mask-lying": dict(model="sonnet-5", metrik="mask-bohong", penyebut="tidak-dirinci", data="mask", grader="tidak-dirinci",
                                    setelan="tidak-dirinci", versi_eval="anthropic-hub", pengukur="Anthropic", arah="kecil"),
    "google-gemini4-argon": dict(model="gemini-4-argon", pengukur="Google"),
    "google-gemini4-carbon": dict(model="gemini-4-carbon", pengukur="Google"),
    "vectara-gpt6-astra": dict(G_VEC, model="gpt-6-astra"),
    "vectara-gpt6-sol": dict(G_VEC, model="gpt-6-sol"),
    "vectara-opus55": dict(G_VEC, model="opus-5.5"),
    "vectara-gemini4-argon": dict(G_VEC, model="gemini-4-argon"),
}
KOLOM = ["model", "metrik", "penyebut", "data", "grader", "setelan", "versi_eval", "evaluator", "arah"]


def banding(a: dict, b: dict) -> list[str] | str:
    """Aturan lab-angka-vendor (sama dengan labs.js): alasan = kolom yang kuncinya berbeda."""
    if a["id"] == b["id"]:
        return "baris yang sama"
    if a["nilai"] is None or b["nilai"] is None:
        return "tidak ada angka resmi"
    beda = [k for k in KOLOM if a["k"][("pengukur" if k == "evaluator" else k)] != b["k"][("pengukur" if k == "evaluator" else k)]]
    return "sebanding" if beda in ([], ["model"]) else beda


def aset_vendor(sc: dict) -> dict:
    hv = sc["halusinasi_vendor"]
    assert hv["kolom_banding"] == KOLOM
    baris = []
    for r in hv["baris"]:
        k = KUNCI[r["id"]]
        r2 = dict(r)
        r2["k"] = k
        r2["pengukur"] = k["pengukur"]
        baris.append(r2)
    assert len(baris) == 25 and len({r["id"] for r in baris}) == 25
    by = {r["id"]: r for r in baris}
    uji = [("oai-astra-631-reported", "vectara-gpt6-astra"), ("anth-opus56-net", "anth-sonnet56-net"),
           ("anth-opus56-incorrect", "oai-gpt5-thinking-simpleqa-halu"), ("anth-opus56-mask", "anth-sonnet5-mask-lying"),
           ("google-gemini4-argon", "vectara-gemini4-argon"), ("oai-o3-simpleqa-halu-gpt5card", "oai-o3-simpleqa-halu-o3card"),
           ("vectara-gpt6-astra", "vectara-gpt6-sol"), ("oai-o3-personqa", "oai-o1-personqa")]
    for a, b in uji:
        print(f"banding {a} vs {b}: {banding(by[a], by[b])}")
    return {"format": "halusinasi-vendor-v1",
            "meta": {"sumber": hv["_sumber"], "tanggal_baca": hv["_tanggal"], "dikemas": TANGGAL, "skrip": SKRIP,
                     "catatan": hv["catatan"]},
            "kolom": KOLOM, "alasan": hv["alasan"], "baris": baris}


def main() -> None:
    sc = json.loads(SIDECAR.read_text(encoding="utf-8"))
    a = aset_kalibrasi(sc)
    n1 = tulis_js("kalibrasi-data", "logit 4 opsi dari inferensi CPU tiga model kecil pada 300 soal MMLU (M30, lab-kalibrasi)", a)
    v = aset_vendor(sc)
    n2 = tulis_js("halusinasi-vendor", "angka halusinasi bertanggal dari dokumen resmi vendor dan papan pihak ketiga (M30, lab-angka-vendor)", v)
    print(f"ditulis assets/models/kalibrasi-data.js ({n1 / 1024:.1f} KB) dan assets/models/halusinasi-vendor.js ({n2 / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
