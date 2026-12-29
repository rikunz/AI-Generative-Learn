r"""Bedah config.json model terbuka: hitung parameter total/aktif, peta jenis layer.

Pemilik: M20 Bedah model terbuka · rancangan: research/R20-bedah-model-terbuka.md §11.
Antarmuka publik dari stub Fase 0B dipertahankan: ``summarize(config: dict) -> dict`` (semula direncanakan
untuk ukuran memori di M45; M45 akhirnya tidak memakainya). Fungsi lain di bawah adalah tambahan M20.
Tingkat verifikasi: [dijalankan] (uji: modules/m20-bedah-model-terbuka/code/uji_inspect_config.py).
Dependensi inti hanya pustaka standar; ``huggingface_hub`` diimpor malas di ``load_config``/``compare_with_hub``
karena inti llm_mini hanya boleh bergantung pada torch, numpy, regex (FOUNDATION-SPEC §3.4).

Cakupan rumus (cocok persis dengan safetensors.total API Hub pada 24–25 Des 2026):
  gpt2 · llama/mistral/qwen2/qwen3 (dense) · mixtral/qwen3_moe/olmoe (MoE) · gpt_oss · deepseek_v3/kimi_k2 (MLA).
Model hibrida 2026 (Gated DeltaNet, CSA/HCA, mHC, tabel n-gram) tidak bisa dihitung dari config saja;
``summarize`` tetap memberi pola layer dan menandai ``total=None``. Dekomposisi mereka dibaca dari header
safetensors (lihat skrip bedah_*.py modul M20).

Contoh CLI (dari folder project/):
    python -m llm_mini.inspect_config openai-community/gpt2
    python -m llm_mini.inspect_config ../modules/m20-bedah-model-terbuka/code/konfig/gpt-oss-20b.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

__all__ = ["summarize", "load_config", "detect_family", "count_params", "expected_extras", "active_params",
           "layer_pattern", "compare_with_hub"]

_MIX = {"sliding_attention": "local", "full_attention": "full", "linear_attention": "linear", "indexed_attention": "sparse"}


# --------------------------------------------------------------------------- membaca config
def _t(cfg: dict) -> dict:
    """Bagian teks: model multimodal 2025–2026 menaruhnya di text_config."""
    return cfg.get("text_config", cfg)


def load_config(source: str) -> dict:
    """Muat config.json mentah dari path lokal (berkas config atau rekaman M20 berisi kunci "config") atau id repo Hub.

    Tidak pernah memakai AutoConfig/trust_remote_code: JSON dibaca apa adanya, jadi repo berkode kustom
    (Kimi K3) dan model_type yang belum dikenal (GLM-5.4) tetap bisa dibaca.
    """
    p = Path(source)
    if p.exists():
        if p.is_dir():
            p = p / "config.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        return data["config"] if isinstance(data.get("config"), dict) and "repo" in data else data
    from huggingface_hub import hf_hub_download  # impor malas: bukan dependensi inti

    with open(hf_hub_download(source, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def detect_family(cfg: dict) -> str:
    """Keluarga rumus: 'gpt2', 'llama', 'moe', 'gpt_oss', 'mla', atau 'lain' (rumus tidak tersedia)."""
    mt = str(_t(cfg).get("model_type") or cfg.get("model_type") or "")
    if mt == "gpt2":
        return "gpt2"
    if mt in ("llama", "mistral", "qwen2", "qwen3"):
        return "llama"
    if mt in ("mixtral", "qwen3_moe", "olmoe"):
        return "moe"
    if mt == "gpt_oss":
        return "gpt_oss"
    if mt in ("deepseek_v3", "kimi_k2"):
        return "mla"
    return "lain"


def _n_experts(t: dict) -> int:
    return t.get("num_experts") or t.get("n_routed_experts") or t.get("num_local_experts") or 0


def _tied(cfg: dict) -> bool:
    t = _t(cfg)
    if "tie_word_embeddings" in t:
        return bool(t["tie_word_embeddings"])
    if "tie_word_embeddings" in cfg:
        return bool(cfg["tie_word_embeddings"])
    return detect_family(cfg) == "gpt2"          # GPT2Config default: tied


# --------------------------------------------------------------------------- pola jenis layer
def layer_pattern(cfg: dict) -> list[tuple[str | None, str | None]]:
    """Pola (mixer, ffn) per layer, dinormalkan dari lima cara penulisan (R20 §2.1).

    mixer ∈ {full, local, linear, sparse, compressed, mla}; ffn ∈ {dense, moe, moe-hash}. Pada pola huruf
    Nemotron (hybrid_override_pattern) setiap layer hanya berisi satu blok, sehingga salah satu bernilai None.
    Arti compress_ratios {0, 1, 2} (DeepSeek-V4.1) belum terverifikasi: pemetaannya tebakan berlabel.
    """
    t = _t(cfg)
    L = t.get("num_hidden_layers", t.get("n_layer"))
    mixer: list[str | None] = [None] * L
    ffn: list[str | None] = [None] * L
    huruf = False
    if isinstance(t.get("layer_types"), list):
        idx = t.get("indexer_budget") is not None
        for i in range(L):
            m = _MIX.get(t["layer_types"][i], "unknown")
            mixer[i] = "sparse" if (m == "full" and idx) else m   # Qwen4: berkas menulis full_attention untuk layer ber-indexer
    elif isinstance(t.get("compress_ratios"), list):
        cr = t["compress_ratios"][:L]
        peta = {0: "local", 4: "sparse", 128: "compressed"} if (4 in cr or 128 in cr) else {0: "local", 1: "sparse", 2: "compressed"}
        mixer = [peta.get(x, "unknown") for x in cr]                # entri ke-L dst. milik MTP
    elif isinstance(t.get("linear_attn_config"), dict) and "full_attn_layers" in t["linear_attn_config"]:
        full, kda = set(t["linear_attn_config"]["full_attn_layers"]), set(t["linear_attn_config"].get("kda_layers", []))
        mixer = ["full" if i + 1 in full else "linear" if i + 1 in kda else "unknown" for i in range(L)]   # indeks mulai 1
    elif isinstance(t.get("hybrid_override_pattern"), str):
        huruf = True
        for i, ch in enumerate(t["hybrid_override_pattern"][:L]):
            if ch == "M":
                mixer[i] = "linear"
            elif ch == "*":
                mixer[i] = "full"
            elif ch == "E":
                ffn[i] = "moe"
            elif ch == "-":
                ffn[i] = "dense"
    elif isinstance(t.get("sparse_attention_config"), dict) and "sparse_attention_freq" in t["sparse_attention_config"]:
        mixer = ["sparse" if x else "full" for x in t["sparse_attention_config"]["sparse_attention_freq"][:L]]
    elif t.get("kv_lora_rank") is not None:
        mixer = ["mla"] * L
    else:
        mixer = ["full"] * L
    if not huruf:
        E, fk, nh = _n_experts(t), t.get("first_k_dense_replace") or 0, t.get("num_hash_layers") or 0
        if isinstance(t.get("mlp_layer_types"), list):
            ffn = ["moe" if x == "sparse" else "dense" for x in t["mlp_layer_types"][:L]]
        elif isinstance(t.get("moe_layer_freq"), list):
            ffn = ["moe" if x else "dense" for x in t["moe_layer_freq"][:L]]
        elif E:
            ffn = ["dense" if i < fk else "moe" for i in range(L)]
        else:
            ffn = ["dense"] * L
        for i in range(min(nh, L)):
            ffn[i] = "moe-hash"
    return list(zip(mixer, ffn))


# --------------------------------------------------------------------------- hitungan parameter
def _gpt2(t: dict) -> tuple[dict[str, int], dict]:
    V, T, d, L = t["vocab_size"], t["n_positions"], t["n_embd"], t["n_layer"]
    f = t.get("n_inner") or 4 * d                    # n_inner tidak ada di berkas resmi → 4d dari kode
    attn = d * 3 * d + 3 * d + d * d + d
    mlp = d * f + f + f * d + d
    return ({"embedding token": V * d, "embedding posisi": T * d, "attention": L * attn, "ffn": L * mlp,
             "norm": L * 4 * d + 2 * d}, {"mixer": attn + 2 * d, "ffn": mlp + 2 * d})


def _per_layer(cfg: dict) -> list[dict[str, int]]:
    """Komponen per layer untuk keluarga llama/moe/gpt_oss/mla."""
    t, fam = _t(cfg), detect_family(cfg)
    d, H = t["hidden_size"], t["num_attention_heads"]
    K = t.get("num_key_value_heads", H)
    hd = t.get("head_dim") or d // H
    mt = str(t.get("model_type", ""))
    out = []
    for mix, kind in layer_pattern(cfg):
        c: dict[str, int] = {"norm": 2 * d}
        if fam == "mla":
            rq, rkv = t["q_lora_rank"], t["kv_lora_rank"]
            dn, dr, dv = t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
            c["attention"] = d * rq + rq + rq * H * (dn + dr) + d * (rkv + dr) + rkv + rkv * H * (dn + dv) + H * dv * d
        else:
            b = bool(t.get("attention_bias"))
            c["attention"] = d * H * hd + 2 * d * K * hd + H * hd * d + ((H * hd + 2 * K * hd + d) if b else 0)
            if mt in ("qwen3", "qwen3_moe"):
                c["qk_norm"] = 2 * hd                         # q_norm, k_norm per head
            if mt == "olmoe":
                c["qk_norm"] = H * hd + K * hd                # QK-norm atas seluruh proyeksi
            if fam == "gpt_oss":
                c["sink"] = H                                 # satu logit sink per head
        if kind == "dense":
            c["ffn"] = 3 * d * t["intermediate_size"]
        else:
            E, S = _n_experts(t), t.get("n_shared_experts") or 0
            fe = t["intermediate_size"] if fam == "gpt_oss" else (t.get("moe_intermediate_size") or t["intermediate_size"])
            rb = E if (fam == "gpt_oss" or (fam == "mla" and t.get("topk_method") == "noaux_tc")) else 0
            c["router"] = E * d + rb
            c["experts"] = E * (3 * fe * d + (2 * fe + d if fam == "gpt_oss" else 0))
            if S:
                c["shared"] = S * 3 * fe * d
        out.append(c)
    return out


def count_params(cfg: dict) -> dict[str, int]:
    """Rincian parameter unik per komponen (tanpa buffer dan tanpa salinan tersimpan). Kunci 'total' = jumlah.

    Raise ValueError untuk keluarga yang rumusnya tidak tersedia (hibrida 2026).
    """
    fam, t = detect_family(cfg), _t(cfg)
    if fam == "lain":
        raise ValueError(f"rumus tidak tersedia untuk model_type={t.get('model_type') or cfg.get('model_type')!r}; "
                         "dekomposisi dari header safetensors")
    if fam == "gpt2":
        comps, _ = _gpt2(t)
    else:
        d, V = t["hidden_size"], t["vocab_size"]
        comps = {"embedding token": V * d}
        for c in _per_layer(cfg):
            for k, v in c.items():
                comps[k] = comps.get(k, 0) + v
        comps["norm"] += d                                    # norm akhir
        if not _tied(cfg):
            comps["lm_head"] = V * d
        nm = t.get("num_nextn_predict_layers") or 0
        if fam == "mla" and nm:
            last = _per_layer(cfg)[-1]                        # modul MTP: satu layer MoE + enorm/hnorm + eh_proj + norm
            comps["mtp"] = nm * (sum(last.values()) + 2 * d + 2 * d * d + d)
    comps = {k: v for k, v in comps.items() if v}
    comps["total"] = sum(comps.values())
    return comps


def expected_extras(cfg: dict) -> dict[str, int]:
    """Elemen tersimpan di luar parameter unik yang bisa diturunkan dari config.

    Tidak semua bisa: lm_head tersimpan ganda Qwen3-0.6B (+155.582.464) dan buffer inv_freq Kimi K2 (+3.416)
    hanya terlihat di header, jadi tidak dimasukkan.
    """
    fam, t = detect_family(cfg), _t(cfg)
    out: dict[str, int] = {}
    if fam == "gpt2":
        out["buffer attn.bias (mask causal)"] = t["n_layer"] * t["n_positions"] ** 2
    nm = t.get("num_nextn_predict_layers") or 0
    if fam == "mla" and nm:
        out["salinan embed_tokens + shared_head.head di MTP"] = nm * 2 * t["vocab_size"] * t["hidden_size"]
    return out


def active_params(cfg: dict) -> int:
    """Parameter aktif per token, tanpa embedding masukan (lookup) dan tanpa modul MTP.

    Untuk model dense = total − embedding masukan (+ lm_head bila tied, karena matriksnya dikalikan di keluaran).
    """
    fam, t = detect_family(cfg), _t(cfg)
    comps = count_params(cfg)
    if fam == "gpt2":
        return comps["total"] - comps["embedding posisi"]      # wte tetap dikalikan sebagai lm_head (tied)
    d, V = t["hidden_size"], t["vocab_size"]
    total = comps["total"] - comps.get("mtp", 0)
    if fam == "llama":
        return total if _tied(cfg) else total - V * d
    k, E = t.get("num_experts_per_tok"), _n_experts(t)
    tidak_aktif = comps.get("experts", 0) * (E - k) // E
    return total - tidak_aktif - (0 if _tied(cfg) else V * d)


def summarize(config: dict) -> dict:
    """Ringkasan arsitektur dari config.json (tanpa mengunduh bobot).

    Return dict: family, model_type, n_layers, hidden_size, vocab_size, tied, mixer_counts, ffn_counts,
    extras_in_config (ngram/mtp/vision), components (atau None), total, stored_estimate, active,
    memory_bytes (fp32/bf16/fp8/fp4 + skala MXFP4) untuk total, dan notes.
    """
    t = _t(config)
    fam = detect_family(config)
    pat = layer_pattern(config)
    cnt = lambda xs: {k: xs.count(k) for k in sorted({x for x in xs if x})}  # noqa: E731
    out = {
        "family": fam, "model_type": t.get("model_type") or config.get("model_type"),
        "n_layers": t.get("num_hidden_layers", t.get("n_layer")), "hidden_size": t.get("hidden_size", t.get("n_embd")),
        "vocab_size": t.get("vocab_size"), "tied": _tied(config),
        "mixer_counts": cnt([m for m, _ in pat]), "ffn_counts": cnt([f for _, f in pat]),
        "extras_in_config": {
            "ngram_layers": t.get("ple_layer_ids") if t.get("ngram_size") else t.get("engram_layer_ids"),
            "mtp_layers": t.get("num_nextn_predict_layers") or t.get("mtp_num_hidden_layers") or 0,
            "vision": "vision_config" in config,
        },
        "components": None, "total": None, "stored_estimate": None, "active": None, "memory_bytes": None, "notes": [],
    }
    if fam == "lain":
        out["notes"].append("rumus tidak tersedia: dekomposisi dari header safetensors (lihat skrip bedah_*.py M20)")
        return out
    comps = count_params(config)
    extras = expected_extras(config)
    total = comps.pop("total")
    out.update(components=comps, total=total, extras=extras, stored_estimate=total + sum(extras.values()),
               active=active_params(config) if fam in ("moe", "gpt_oss", "mla") else None)
    out["memory_bytes"] = {"fp32": 4 * total, "bf16": 2 * total, "fp8": total, "mxfp4": int(total * 0.53125)}
    if fam == "mla" and comps.get("mtp"):
        out["notes"].append(f"model utama tanpa MTP: {total - comps['mtp']:,}")
    return out


def compare_with_hub(repo: str) -> dict:
    """Bandingkan hitungan dari config dengan safetensors.total API Hub (butuh jaringan)."""
    from huggingface_hub import model_info  # impor malas

    s = summarize(load_config(repo))
    mi = model_info(repo, expand=["safetensors"])
    api = mi.safetensors.total if mi.safetensors else None
    est = s["stored_estimate"]
    return {"repo": repo, "total": s["total"], "stored_estimate": est, "api_total": api,
            "selisih": None if (api is None or est is None) else api - est}


def _cli(argv: list[str]) -> int:
    if not argv:
        print("pakai: python -m llm_mini.inspect_config <id-repo | path config.json>")
        return 2
    s = summarize(load_config(argv[0]))
    print(f"{argv[0]}  family={s['family']}  model_type={s['model_type']}  L={s['n_layers']}  d={s['hidden_size']}  "
          f"V={s['vocab_size']}  tied={s['tied']}")
    print(f"  mixer {s['mixer_counts']}  ffn {s['ffn_counts']}")
    if s["components"]:
        for k, v in s["components"].items():
            print(f"  {k:24s} {v:>19,}")
        print(f"  {'= total parameter':24s} {s['total']:>19,}")
        for k, v in s["extras"].items():
            print(f"  + {k:46s} {v:>17,}")
        if s["extras"]:
            print(f"  {'= perkiraan tersimpan':24s} {s['stored_estimate']:>19,}")
        if s["active"]:
            print(f"  aktif per token (tanpa embedding masukan, tanpa MTP): {s['active']:,}")
    for n in s["notes"]:
        print("  catatan:", n)
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
