r"""Mengemas aset lab `base-vs-chat` (assets/models/base-vs-chat.js).  [dijalankan]

Pemilik: M22 Instruction tuning & chat. Resep: research/R22-instruction-tuning.md §7.4, §7.5.
Sumber angka:
  - keluaran greedy 64 token SmolLM2-135M vs -Instruct (20 prompt × 3 konfigurasi) dan uji template salah
    (10 prompt × 4 varian): sidecar riset research/data/R22-instruction-tuning.json (inferensi CPU 24 Des 2026),
    diperiksa ulang builder dengan code/base_vs_chat_cpu.py pada 10 sampel (25 Des 2026, 10/10 identik);
  - selisih bobot per tensor: sidecar `weight_diff`, dihitung ulang dengan `base_vs_chat_cpu.py bobot` (angka global sama);
  - config kedua model: config.json di cache HF (rev 93efa2f dan 12fd25f).
Jalankan dari root proyek:
    .work/venv/Scripts/python.exe modules/m22-instruction-tuning/code/buat_aset_base_vs_chat.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
SC = json.load(open("research/data/R22-instruction-tuning.json", encoding="utf-8"))
HUB = os.path.join(".work", "cache", "hf", "hub")


def config_of(repo):
    p = glob.glob(os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots", "*", "config.json"))[0]
    return json.load(open(p, encoding="utf-8"))


cb, ci = config_of("HuggingFaceTB/SmolLM2-135M"), config_of("HuggingFaceTB/SmolLM2-135M-Instruct")
KEYS = ["architectures", "model_type", "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "vocab_size", "max_position_embeddings", "tie_word_embeddings", "rope_theta", "rms_norm_eps",
        "hidden_act", "bos_token_id", "eos_token_id", "pad_token_id"]
config = []
for k in KEYS:
    a, b = cb.get(k), ci.get(k)
    config.append([k, a, b])
beda = [k for k, a, b in config if a != b]
print("field config yang berbeda:", beda)

bvc, ts, wd = SC["base_vs_chat"], SC["template_salah"], SC["weight_diff"]


def pack(rows, with_input):
    out = []
    for r in rows:
        o = {"i": r["i"], "out": r["output"], "n": r["n_new"], "stop": bool(r["stopped_eos"]), "nin": r["n_input"]}
        if with_input:
            o["in"] = r["input_text"]
        out.append(o)
    return out


# verifikasi ulang builder (base_vs_chat_cpu.py --cek), dicatat dari log
verif = []
for name in ("inst_chat", "base_raw", "ts_template_gemma4", "ts_teks_mentah"):
    p = f".work/scratch/build-M22/bvc_{name}.json"
    if os.path.exists(p):
        rows = json.load(open(p, encoding="utf-8"))
        verif.append({"konfigurasi": name, "idx": [r["i"] for r in rows]})
aset = {
    "versi": 1, "dibuat": "2026-12-25",
    "model": {"base": {"repo": "HuggingFaceTB/SmolLM2-135M", "sha": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"},
              "inst": {"repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "sha": "12fd25f77366fa6b3b4b768ec3050bf629380bac"},
              "lisensi": "Apache-2.0", "param": wd["n_param"], "tensor": wd["n_tensor"], "byte": 269060552},
    "decoding": "greedy (do_sample=False), max_new_tokens=64, fp32, CPU 4 thread, transformers 5.27.1",
    "tanggalInferensi": bvc["_tanggal"], "verifikasiBuilder": {"tanggal": "2026-12-25", "sampel": verif, "identik": "10/10"},
    "prompts": [{"lang": r["lang"], "p": r["prompt"]} for r in bvc["base_mentah"]],
    "base": pack(bvc["base_mentah"], False),
    "inst": pack(bvc["instruct_template"], True),
    "baseChatml": pack(bvc["base_dengan_chatml"], True),
    "ringkasan": bvc["ringkasan"],
    "salah": {"idx": ts["indeks_prompt"], "benar": pack(ts["benar"], True), "tanpaGen": pack(ts["tanpa_generation_prompt"], True),
              "gemma4": pack(ts["template_gemma4"], True), "mentah": pack(ts["teks_mentah"], True), "ringkasan": ts["ringkasan"]},
    "bobot": {"global": wd["global_rel"], "identikPersen": wd["persen_elemen_identik"], "kontrol": wd["embedding_token_kontrol"],
              "tensor": [[t["nama"].replace("model.", ""), t["rel"], t["cos"], t["shape"]] for t in wd["per_tensor"]]},
    "config": config, "configBeda": beda,
}
js = json.dumps(aset, ensure_ascii=False, separators=(",", ":"))
open(".work/scratch/build-M22/base-vs-chat.json", "w", encoding="utf-8").write(js)
head = ("/* base-vs-chat — keluaran praterhitung SmolLM2-135M vs SmolLM2-135M-Instruct (greedy 64 token, CPU) dan selisih bobot\n"
        "   per tensor. Dikemas builder M22 (25 Des 2026) oleh modules/m22-instruction-tuning/code/buat_aset_base_vs_chat.py.\n"
        "   Sumber dan lisensi: base-vs-chat.NOTICE.md. */\n")
open("assets/models/base-vs-chat.js", "w", encoding="utf-8").write(
    head + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\nV.assets['base-vs-chat'] = " + js + ";\n})();\n")
print(f"tulis assets/models/base-vs-chat.js: {os.path.getsize('assets/models/base-vs-chat.js') / 1024:.1f} kB")
