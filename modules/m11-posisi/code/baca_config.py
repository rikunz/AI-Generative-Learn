"""M11 · Detektif config: membaca skema posisi model dari config.json.

Tingkat verifikasi: [dijalankan] — hanya config.json (beberapa KB per model) dari cache Hugging Face kursus,
tanpa bobot dan tanpa jaringan (local_files_only=True). CPU, ±5 detik termasuk impor transformers.
Berkas config diunduh agen riset M11/M20 pada 24 Des 2026 ke HF_HOME=.work/cache/hf.
Jalankan dari folder modules/m11-posisi/:  python code/baca_config.py
"""
import json
import math

from huggingface_hub import hf_hub_download
from transformers import AutoConfig

REPOS = [
    "openai-community/gpt2", "google-bert/bert-base-uncased", "google-t5/t5-small", "bigscience/bloom-560m",
    "EleutherAI/gpt-neox-20b", "mistralai/Mistral-7B-v0.1", "unsloth/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-7B",
    "deepseek-ai/DeepSeek-V3", "microsoft/Phi-4-mini-instruct", "unsloth/Llama-4-Scout-17B-16E-Instruct",
    "Qwen/Qwen3-8B", "mistralai/Mistral-Small-3.2-24B-Instruct-2506", "HuggingFaceTB/SmolLM3-3B",
    "moonshotai/Kimi-K2-Instruct", "openai/gpt-oss-20b", "Qwen/Qwen3.5-0.8B", "google/gemma-4-31B-it",
    "deepseek-ai/DeepSeek-V4-Flash", "MiniMaxAI/MiniMax-M3", "moonshotai/Kimi-K3",
    "mistralai/Mistral-Large-4-1T-A52B", "zai-org/GLM-5.4", "Qwen/Qwen4-35B-A3B",
]


def raw(repo: str) -> dict:
    """config.json apa adanya; model multimodal menyimpan field teks di text_config."""
    with open(hf_hub_download(repo, "config.json", local_files_only=True), encoding="utf-8") as f:
        c = json.load(f)
    return dict(c.get("text_config") or c, model_type=c.get("model_type"))


def skema(c: dict) -> dict:
    """Ringkas skema posisi dari field yang ada (nama field berbeda antar generasi)."""
    out = {"max_pos": c.get("max_position_embeddings") or c.get("n_positions")}
    rp = c.get("rope_parameters")
    if isinstance(rp, dict) and all(isinstance(v, dict) for v in rp.values()):   # bersarang per jenis layer (Gemma 4)
        rp = rp.get("full_attention") or next(iter(rp.values()))
    rp = dict(rp or {})
    sc = c.get("rope_scaling") or {}
    theta = rp.get("rope_theta", c.get("rope_theta", c.get("rotary_emb_base")))
    typ = rp.get("rope_type") or sc.get("rope_type") or sc.get("type")
    partial = rp.get("partial_rotary_factor", c.get("partial_rotary_factor", c.get("rotary_pct")))
    nrl = c.get("no_rope_layers")
    if c.get("model_type") in ("gpt2", "bert"):
        out["skema"] = "terlatih absolut"
    elif c.get("relative_attention_num_buckets"):
        out["skema"] = f"bias relatif, {c['relative_attention_num_buckets']} bucket"
    elif c.get("model_type") == "bloom":
        out["skema"] = "ALiBi"
    elif c.get("mla_use_nope"):
        out["skema"] = "NoPE di layer MLA (mla_use_nope)"
    elif theta is not None:
        out["skema"] = "RoPE" + (f" + {nrl.count(0)}/{len(nrl)} layer NoPE" if isinstance(nrl, list) else "")
    else:
        out["skema"] = "?"
    if theta is not None and not c.get("mla_use_nope"):
        hd = c.get("qk_rope_head_dim") or c.get("global_head_dim") or c.get("head_dim") or \
            c["hidden_size"] // c["num_attention_heads"]
        rot = int(hd * (partial or 1)) if not c.get("qk_rope_head_dim") else hd
        if typ == "proportional":                                    # Gemma 4: frekuensi atas head penuh
            rot_pairs = int((partial or 1) * hd // 2)
            lam = 2 * math.pi * theta ** (2 * (rot_pairs - 1) / hd)
        else:
            lam = 2 * math.pi * theta ** ((rot - 2) / rot)
        out.update(theta=theta, rot_dim=rot, lam_max=lam)
    f, L0 = sc.get("factor", rp.get("factor")), sc.get("original_max_position_embeddings",
                                                         rp.get("original_max_position_embeddings"))
    if typ and typ not in ("default", "proportional") and f:
        out["skala"] = f"{typ} ×{f:g}" + (f" (L_orig {L0}, factor×L_orig {'=' if f * L0 == out['max_pos'] else '≠'} max_pos)"
                                          if L0 else "")
    elif typ == "proportional":
        out["skala"] = "proportional"
    if partial and partial != 1:
        out["partial"] = partial
    return out


def main() -> None:
    for repo in REPOS:
        s = skema(raw(repo))
        extra = " | ".join(f"{k} {v:,.0f}".replace(",", ".") if k == "lam_max" else f"{k} {v}"
                           for k, v in s.items() if k not in ("skema", "max_pos"))
        print(f"{repo:46s} {s['skema']:34s} max_pos {s['max_pos']} | {extra}")

    # transformers v5 menormalkan config lama: rope_theta + rope_scaling → rope_parameters
    c = AutoConfig.from_pretrained("openai/gpt-oss-20b", local_files_only=True)
    print("\nAutoConfig gpt-oss-20b:", type(c).__name__, "| rope_parameters =", c.rope_parameters)
    print("hasattr(config, 'rope_theta') =", hasattr(c, "rope_theta"), "| rope_scaling is rope_parameters:",
          c.rope_scaling is c.rope_parameters)


if __name__ == "__main__":
    main()
