"""buat_tabel_moe.py — kemas tabel MoE bersumber menjadi aset kursus assets/models/tabel-moe.js.

Tingkat verifikasi: [dijalankan] (pengemasan data, < 1 detik). Tidak ada model yang dijalankan.
Jalankan dari folder modul (modules/m19-mixture-of-experts/), SESUDAH code/hitung_aktif.py:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\hitung_aktif.py
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\buat_tabel_moe.py

Masukan:
  - research/data/R19-mixture-of-experts.json → tabel_moe.baris (29 model; config.json + metadata API HF + kartu model,
    dibaca riset M19 24 Des 2026). Disalin apa adanya, kecuali satu catatan Gemma 4 yang diperbarui sesuai log verifikasi R19
    butir 17 (cabang MLP padat paralel kini terkonfirmasi dari kode transformers 5.27.1).
  - code/out/hitung_aktif.json → rincian per preset kalkulator (d, L_moe, E, k, f, N_expert, N_bersama, …), hasil skrip ini sendiri.
  - code/data/konfig_moe.json → jumlah parameter per dtype (metadata API) untuk dua preset 2026 yang tidak dihitung penuh.
Keluaran: assets/models/tabel-moe.js (mengisi VAI.assets['tabel-moe']).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIDECAR = ROOT / "research" / "data" / "R19-mixture-of-experts.json"
HITUNG = HERE / "out" / "hitung_aktif.json"
KONFIG = HERE / "data" / "konfig_moe.json"
OUT = ROOT / "assets" / "models" / "tabel-moe.js"

# Preset kalkulator: 9 model yang hitungannya cocok persis dengan safetensors.total (R19 §7.3), urutan tampil di lab
PRESET = [
    ("mixtral-8x7b", "Mixtral 8x7B", "mistralai/Mixtral-8x7B-v0.1", 47, 13, "paper arXiv 2401.04088: 47B / 13B aktif"),  # angka paper; 46,7B / 12,9B adalah hitungan config (review M19, 25 Des 2026)
    ("olmoe-1b-7b", "OLMoE-1B-7B", "allenai/OLMoE-1B-7B-0924", 7, 1, "kartu model: 1B aktif / 7B total"),
    ("deepseek-v2", "DeepSeek-V2", "deepseek-ai/DeepSeek-V2", 236, 21, "README: 236B / 21B"),
    ("deepseek-v3", "DeepSeek-V3 (tanpa MTP)", "deepseek-ai/DeepSeek-V3", 671, 37, "README + paper 2412.19437: 671B / 37B"),
    ("qwen3-30b-a3b", "Qwen3-30B-A3B", "Qwen/Qwen3-30B-A3B", 30.5, 3.3, "kartu model: 30,5B / 3,3B"),
    ("qwen3-235b-a22b", "Qwen3-235B-A22B", "Qwen/Qwen3-235B-A22B", 235, 22, "kartu model: 235B / 22B"),
    ("kimi-k2", "Kimi K2", "moonshotai/Kimi-K2-Instruct", 1000, 32, "kartu model: 1T / 32B"),
    ("gpt-oss-20b", "gpt-oss-20b", "openai/gpt-oss-20b", 21, 3.6, "kartu model: 21B / 3,6B"),
    ("gpt-oss-120b", "gpt-oss-120b", "openai/gpt-oss-120b", 117, 5.1, "kartu model: 117B / 5,1B"),
]
# Dua preset 2026 "sebagian dari kartu model": N_bersama = total tersimpan − jumlah parameter ber-dtype expert (metadata API)
KASAR = [
    ("deepseek-v4-pro", "DeepSeek-V4-Pro", "deepseek-ai/DeepSeek-V4-Pro", "I8", dict(d=7168, L_moe=62, E=384, k=6, f=3072, n_shared=1, de=7168), 1600, 49, "README: 1,6T / 49B"),
    ("kimi-k3", "Kimi K3", "moonshotai/Kimi-K3", "U8", dict(d=7168, L_moe=92, E=896, k=16, f=3072, n_shared=2, de=3584), 2800, 104, "kartu model + paper 2607.24653: 2,8T / 104B"),
]


def main() -> None:
    side = json.loads(SIDECAR.read_text(encoding="utf-8"))["tabel_moe"]
    hit = {r["repo"]: r for r in json.loads(HITUNG.read_text(encoding="utf-8"))}
    konf = {m["repo"]: m for m in json.loads(KONFIG.read_text(encoding="utf-8"))["model"]}
    baris = []
    for b in side["baris"]:
        b = dict(b)
        b["url"] = f"https://huggingface.co/{b['repo']}"
        if b["model"].startswith("Gemma 4"):
            b["catatan"] = "cfg juga punya intermediate_size 2112: cabang MLP padat paralel dengan blok MoE (kode transformers 5.27.1; log verifikasi R19 #17); config tidak menyebutnya shared expert"
        baris.append(b)
    preset = []
    for pid, nama, repo, tB, aB, sumber in PRESET:
        h = hit[repo]
        keep = ("d", "L", "L_moe", "E", "k", "f", "n_shared", "f_shared", "V", "tied", "expert_bias", "router_per_layer", "shared_per_layer",
                "n_expert", "emb", "head", "n_bersama", "bersama_lain", "total", "mtp", "aktif_dgn_emb", "aktif_tanpa_emb", "safetensors_total")
        p = {k: h[k] for k in keep}
        p.update(id=pid, nama=nama, repo=repo, resmi=dict(total_B=tB, aktif_B=aB, sumber=sumber))
        assert p["total"] + p["mtp"] == p["safetensors_total"] or repo == "moonshotai/Kimi-K2-Instruct", repo
        preset.append(p)
    for pid, nama, repo, dt, g, tB, aB, sumber in KASAR:
        m = konf[repo]; st = m["safetensors"]
        n_expert = 3 * g["de"] * g["f"]
        routed = g["L_moe"] * g["E"] * n_expert
        assert st["parameters"][dt] == routed, (repo, st["parameters"][dt], routed)
        bersama = st["total"] - routed
        preset.append(dict(id=pid, nama=nama, repo=repo, kasar=True, d=g["d"], L_moe=g["L_moe"], E=g["E"], k=g["k"], f=g["f"], d_expert=g["de"],
                           n_shared=g["n_shared"], n_expert=n_expert, n_bersama=bersama, total=st["total"], routed=routed, dtype_expert=dt,
                           aktif_dgn_emb=bersama + g["L_moe"] * g["k"] * n_expert, safetensors_total=st["total"],
                           resmi=dict(total_B=tB, aktif_B=aB, sumber=sumber),
                           catatan=f"N_bersama = total tersimpan − parameter ber-dtype {dt} (= L_moe·E·3·{g['de']}·{g['f']}, metadata API HF); "
                                   "aktif dari rumus ini kasar: bagian tersimpan yang tidak aktif per token tidak dirinci"))
    asset = dict(format="tabel-moe-v1",
                 meta=dict(sumber=side["_sumber"], tanggal=side["_tanggal"], catatan=side["_catatan"], dibuat="2026-12-25",
                           skrip="modules/m19-mixture-of-experts/code/buat_tabel_moe.py",
                           preset="hitung code/hitung_aktif.py dari config.json resmi (cocok persis dengan safetensors.total kecuali Kimi K2: selisih 3.416)"),
                 baris=baris, preset=preset)
    js = ("/* tabel-moe — tabel MoE per model (expert, aktif, shared, skor router, penyeimbang, total/aktif resmi) + preset kalkulator.\n"
          "   Dikemas builder M19 (25 Des 2026) dari sidecar riset R19 dan code/hitung_aktif.py. Sumber dan lisensi: tabel-moe.NOTICE.md. */\n"
          "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
          "V.assets['tabel-moe'] = " + json.dumps(asset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n")
    OUT.write_text(js, encoding="utf-8")
    print(f"tulis {OUT.relative_to(ROOT)}: {OUT.stat().st_size:,} byte; {len(baris)} baris, {len(preset)} preset")
    for p in preset:
        print(f"  {p['nama']:26s} total {p['total']:>17,}  aktif(+emb) {p['aktif_dgn_emb']:>16,}  N_bersama {p['n_bersama']:>16,}  N_expert {p['n_expert']:>12,}")


if __name__ == "__main__":
    main()
