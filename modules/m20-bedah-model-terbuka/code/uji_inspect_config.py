r"""Uji llm_mini.inspect_config terhadap angka resmi (safetensors.total API Hub, 24–25 Des 2026).

Modul M20 · tingkat verifikasi: [dijalankan] (< 5 detik, tanpa jaringan; butuh konfig/*.json).
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "project"))            # agar `import llm_mini` berjalan tanpa instalasi

from llm_mini.inspect_config import active_params, layer_pattern, load_config, summarize  # noqa: E402

t0 = time.time()
# id → (total parameter, perkiraan tersimpan = API, aktif atau None)
ACUAN = {
    "gpt2-small": (124_439_808, 137_022_720, None),
    "smollm2-135m": (134_515_008, 134_515_008, None),
    "llama-3.1-8b": (8_030_261_248, 8_030_261_248, None),
    "mistral-7b-v0.3": (7_248_023_552, 7_248_023_552, None),
    "qwen3-0.6b": (596_049_920, 596_049_920, None),          # API 751.632.384: lm_head tersimpan ganda (hanya di header)
    "mixtral-8x7b": (46_702_792_704, 46_702_792_704, 12_748_853_248),
    "olmoe-1b-7b": (6_919_161_856, 6_919_161_856, 1_178_994_688),
    "qwen3-30b-a3b": (30_532_122_624, 30_532_122_624, 3_041_867_776),
    "gpt-oss-20b": (20_914_757_184, 20_914_757_184, 3_608_307_264),
    "deepseek-v3": (682_636_487_424, 684_489_845_504, 36_625_618_432),
    "kimi-k2-instruct": (1_026_408_232_448, 1_026_408_232_448, 31_687_095_808),  # API +3.416 buffer inv_freq
}
lolos = 0
for pid, (tot, stored, act) in ACUAN.items():
    s = summarize(load_config(str(HERE / "konfig" / f"{pid}.json")))
    assert s["total"] == tot, (pid, s["total"], tot)
    assert s["stored_estimate"] == stored, (pid, s["stored_estimate"], stored)
    assert s["active"] == act, (pid, s["active"], act)
    lolos += 1
    print(f"  OK  {pid:18s} total {s['total']:>17,}  tersimpan {s['stored_estimate']:>17,}" + (f"  aktif {s['active']:,}" if act else ""))

s = summarize(load_config(str(HERE / "konfig" / "deepseek-v3.json")))
assert s["total"] - s["components"]["mtp"] == 671_026_419_200
print("  OK  deepseek-v3 model utama tanpa MTP = 671,026,419,200")

# stories260K (llama2.c: d 64, L 5, H 8, K 4, hidden 172, V 512, tied) dalam bentuk config gaya HF
st = summarize({"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 5, "num_attention_heads": 8,
                "num_key_value_heads": 4, "intermediate_size": 172, "vocab_size": 512, "tie_word_embeddings": True})
assert st["total"] == 260_032, st["total"]
print(f"  OK  stories260K total {st['total']:,}")

# model hibrida 2026: rumus tidak tersedia, pola layer tetap terbaca
POLA = {"qwen4-35b-a3b": ({"linear": 30, "sparse": 10}, {"moe": 40}),
        "deepseek-v4-flash": ({"compressed": 20, "local": 2, "sparse": 21}, {"moe": 40, "moe-hash": 3}),
        "kimi-k3": ({"full": 24, "linear": 69}, {"dense": 1, "moe": 92}),
        "nemotron-cascade-3-30b-a3b": ({"full": 6, "linear": 23}, {"moe": 23}),
        "gpt-oss-20b": ({"full": 12, "local": 12}, {"moe": 24})}
for pid, (mix, ffn) in POLA.items():
    s = summarize(load_config(str(HERE / "konfig" / f"{pid}.json")))
    assert s["mixer_counts"] == mix and s["ffn_counts"] == ffn, (pid, s["mixer_counts"], s["ffn_counts"])
    print(f"  OK  {pid:27s} mixer {s['mixer_counts']}  ffn {s['ffn_counts']}" + ("" if s["total"] else "  (total: rumus tidak tersedia)"))
p = layer_pattern(load_config(str(HERE / "konfig" / "gpt-oss-20b.json")))
assert p[0] == ("local", "moe") and p[1] == ("full", "moe")
print(f"semua uji lolos ({lolos} model acuan + stories260K + 5 pola) dalam {time.time() - t0:.2f} detik")
