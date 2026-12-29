"""hitung_aktif.py — parameter total dan aktif model MoE dari config.json resmi, dicocokkan dengan safetensors.total.

Tingkat verifikasi: [dijalankan] (non-neural, aritmetika saja; < 1 detik).
Jalankan dari folder modul (modules/m19-mixture-of-experts/):
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\hitung_aktif.py                    # 17 model dari code/data/konfig_moe.json
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\hitung_aktif.py --online allenai/OLMoE-1B-7B-0924   # unduh config + metadata baru

Sumber data bawaan: code/data/konfig_moe.json = config.json dan metadata API Hugging Face yang diunduh riset M19
(24 Des 2026), disalin apa adanya. Rancangan: research/R19-mixture-of-experts.md §4.2 dan §11.

Rumus (penjelasan di halaman modul, bagian "Total vs aktif"):
    N_expert = 3·d·f                    (SwiGLU: gate d×f, up d×f, down f×d; + 2f + d bila expert ber-bias)
    N_total  = N_bersama + L_moe · E · N_expert
    N_aktif  = N_bersama + L_moe · k · N_expert
N_bersama = embedding, unembedding (bila tidak tied), attention, norm, layer dense, router, shared expert.
"Aktif tanpa embedding" mengurangi tabel embedding input (lookup, bukan perkalian matriks); konvensi OpenAI.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent / "data" / "konfig_moe.json"
OUT = Path(__file__).resolve().parent / "out"


def swiglu(d: int, f: int, bias: bool = False) -> int:
    """Parameter satu FFN SwiGLU: gate + up (d×f masing-masing) + down (f×d); bias gate_up 2f + down d."""
    return 3 * d * f + ((2 * f + d) if bias else 0)


def attn_gqa(c: dict, bias: bool = False, qk_norm: str | None = None, sinks: bool = False) -> int:
    """Attention multi-head/grouped-query: q (d→H·hd), k dan v (d→KV·hd), o (H·hd→d)."""
    d, H, KV = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    hd = c.get("head_dim") or d // H
    p = d * H * hd + 2 * d * KV * hd + H * hd * d
    if bias:                       # gpt-oss: bias q, k, v, o
        p += H * hd + 2 * KV * hd + d
    if qk_norm == "head":          # Qwen3: RMSNorm per head pada q dan k (bobot hd masing-masing)
        p += 2 * hd
    elif qk_norm == "full":        # OLMoE: norm atas seluruh proyeksi q dan k
        p += H * hd + KV * hd
    if sinks:                      # gpt-oss: satu logit sink per head
        p += H
    return p


def attn_mla(c: dict) -> int:
    """Multi-head latent attention (DeepSeek-V2/V3, Kimi K2): Q low-rank, KV laten + kunci RoPE bersama (M17)."""
    d, H = c["hidden_size"], c["num_attention_heads"]
    nope, rope, vd, kvr, qr = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"], c.get("q_lora_rank")
    qh = nope + rope
    p = (d * qr + qr + qr * H * qh) if qr else d * H * qh
    p += d * (kvr + rope) + kvr + kvr * H * (nope + vd) + H * vd * d
    return p


def flatten(cfg: dict) -> dict:
    """Model multimodal (Llama 4) menyimpan bagian teks di text_config."""
    if "text_config" in cfg:
        t = dict(cfg["text_config"])
        t.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
        return t
    return cfg


def count(cfg: dict) -> dict:
    c = flatten(cfg)
    mt = c.get("model_type", "")
    d, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    tie = c.get("tie_word_embeddings", False)
    emb, head = V * d, (0 if tie else V * d)
    # ---- attention per layer (sama untuk semua layer pada keluarga ini)
    if mt in ("deepseek_v2", "deepseek_v3", "kimi_k2"):
        attn = attn_mla(c)
    elif mt == "qwen2_moe":        # bias q, k, v tanpa bias o
        H, KV = c["num_attention_heads"], c["num_key_value_heads"]; hd = c.get("head_dim") or d // H
        attn = attn_gqa(c) + H * hd + 2 * KV * hd
    elif mt == "qwen3_moe":
        attn = attn_gqa(c, qk_norm="head")
    elif mt == "olmoe":
        attn = attn_gqa(c, qk_norm="full")
    elif mt == "gpt_oss":
        attn = attn_gqa(c, bias=True, sinks=True)
    elif mt == "glm4_moe":
        H, KV, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        attn = attn_gqa(c) + (H * hd + 2 * KV * hd if c.get("attention_bias") else 0) + (2 * hd if c.get("use_qk_norm") else 0)
    else:                          # mixtral, deepseek (MoE 16B), llama4_text, granitemoe
        attn = attn_gqa(c)
    norms = 2 * d                  # dua RMSNorm per blok
    # ---- FFN / MoE: nama field berbeda antar keluarga (num_local_experts | num_experts | n_routed_experts)
    E = c.get("n_routed_experts") or c.get("num_experts") or c.get("num_local_experts")
    k = c["num_experts_per_tok"]
    expert_bias = mt == "gpt_oss"
    if mt in ("mixtral", "granitemoe"):
        f = c["intermediate_size"]; n_sh, f_sh, gate = 0, 0, 0; router = d * E; dense_L, dense = 0, 0
    elif mt == "gpt_oss":
        f = c["intermediate_size"]; n_sh, f_sh, gate = 0, 0, 0; router = d * E + E; dense_L, dense = 0, 0   # router ber-bias
    elif mt in ("qwen3_moe", "olmoe"):
        f = c["moe_intermediate_size"] if mt == "qwen3_moe" else c["intermediate_size"]
        n_sh, f_sh, gate = 0, 0, 0; router = d * E
        dense_L = len(c.get("mlp_only_layers") or []); dense = swiglu(d, c["intermediate_size"])
    elif mt == "qwen2_moe":        # satu shared expert lebar shared_expert_intermediate_size + gerbang sigmoid d → 1
        f = c["moe_intermediate_size"]; n_sh, f_sh, gate = 1, c["shared_expert_intermediate_size"], d; router = d * E; dense_L, dense = 0, 0
    elif mt in ("deepseek", "deepseek_v2", "deepseek_v3", "kimi_k2", "glm4_moe"):
        f = c["moe_intermediate_size"]; n_sh, f_sh, gate = c["n_shared_experts"], c["moe_intermediate_size"], 0
        router = d * E + (E if c.get("topk_method") == "noaux_tc" else 0)    # + e_score_correction_bias (disimpan F32)
        dense_L = c.get("first_k_dense_replace", 0); dense = swiglu(d, c["intermediate_size"])
        if mt == "glm4_moe" and c.get("n_routed_experts"):
            router = d * E + E     # GLM-4.5 menyimpan bias koreksi walau config tidak menyebut topk_method (R19 §4.2)
    elif mt == "llama4_text":      # satu shared expert berukuran sama; MoE berselang (moe_layers)
        f = c["intermediate_size"]; n_sh, f_sh, gate = 1, c["intermediate_size"], 0; router = d * E
        moe_layers = c.get("moe_layers") or list(range(L))
        dense_L = L - len(moe_layers); dense = swiglu(d, c["intermediate_size_mlp"])
    else:
        raise SystemExit(f"model_type {mt} belum didukung skrip ini")
    n_expert = swiglu(d, f, expert_bias)
    # Shared expert DeepSeek: n_sh expert identik = satu SwiGLU selebar n_sh·f (jumlah parameternya sama)
    shared = swiglu(d, f_sh * n_sh) + gate if n_sh else 0
    L_moe = L - dense_L
    moe_t, moe_a = E * n_expert + shared + router, k * n_expert + shared + router
    body_t = dense_L * (norms + attn + dense) + L_moe * (norms + attn + moe_t)
    body_a = dense_L * (norms + attn + dense) + L_moe * (norms + attn + moe_a)
    total = emb + head + d + body_t                 # + norm akhir (d)
    aktif = emb + head + d + body_a
    bersama = total - L_moe * E * n_expert
    extra = 0
    if c.get("num_nextn_predict_layers") and mt in ("deepseek_v3", "glm4_moe"):
        # modul MTP: enorm + hnorm + eh_proj (2d×d) + satu layer MoE + norm head (+ embedding & head disimpan ulang)
        n = c["num_nextn_predict_layers"]
        extra = n * (2 * d + 2 * d * d + (norms + attn + moe_t) + d + 2 * V * d)
    return dict(model_type=mt, d=d, L=L, L_moe=L_moe, E=E, k=k, f=f, n_shared=n_sh, f_shared=f_sh, V=V, tied=tie,
                expert_bias=expert_bias, router_per_layer=router, shared_per_layer=shared, n_expert=n_expert,
                emb=emb, head=head, n_bersama=bersama, bersama_lain=bersama - emb - head - L_moe * (router + shared),
                total=total, mtp=extra, aktif_dgn_emb=aktif, aktif_tanpa_emb=aktif - emb,
                routed=L_moe * E * n_expert, porsi_expert=k / E)


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "kursus-genai/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def prefer_ipv4() -> None:
    """Di mesin pembuat kursus (25 Des 2026) koneksi IPv6 ke huggingface.co macet tanpa error; paksa alamat IPv4."""
    import socket
    orig = socket.getaddrinfo
    socket.getaddrinfo = lambda host, port, family=0, *a, **k: orig(host, port, socket.AF_INET, *a, **k)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--online":
        prefer_ipv4()
        models = []
        for repo in args[1:]:
            cfg = fetch_json(f"https://huggingface.co/{repo}/raw/main/config.json")
            api = fetch_json(f"https://huggingface.co/api/models/{repo}")
            models.append(dict(repo=repo, sha=api.get("sha"), config=cfg, safetensors=api.get("safetensors")))
        sumber = "unduhan baru huggingface.co"
    else:
        data = json.loads(DATA.read_text(encoding="utf-8"))
        models = [m for m in data["model"] if not args or m["repo"] in args]
        sumber = f"{DATA.name} (diunduh riset M19, {data['_tanggal_unduh']})"
    print(f"sumber config: {sumber}")
    print(f"{'model':40s} {'E':>4} {'k':>3} {'total hitung':>18} {'safetensors.total':>18} {'selisih':>8}  {'aktif +emb':>9} {'aktif -emb':>9}  {'k/E':>6} {'aktif/total':>11} {'routed':>7}")
    rows = []
    for m in models:
        mt = flatten(m["config"]).get("model_type", "")
        if mt not in ("mixtral", "qwen2_moe", "qwen3_moe", "olmoe", "deepseek", "deepseek_v2", "deepseek_v3", "kimi_k2",
                      "gpt_oss", "glm4_moe", "llama4_text", "granitemoe"):
            continue                                   # Kimi K3, DeepSeek-V4: hanya dipakai untuk cek dtype di bawah
        r = count(m["config"]); r["repo"] = m["repo"]
        st = (m.get("safetensors") or {}).get("total")
        r["safetensors_total"] = st
        r["selisih"] = None if st is None else r["total"] + r["mtp"] - st
        rows.append(r)
        name = m["repo"].split("/")[1]
        print(f"{name:40s} {r['E']:>4} {r['k']:>3} {r['total'] + r['mtp']:>18,} {st if st is None else format(st, ','):>18} {r['selisih']:>8,}  "
              f"{r['aktif_dgn_emb'] / 1e9:8.3f}B {r['aktif_tanpa_emb'] / 1e9:8.3f}B  {r['porsi_expert']:6.2%} {r['aktif_dgn_emb'] / r['total']:11.2%} {r['routed'] / r['total']:7.1%}")
    # Pemeriksaan dtype: metadata API memisahkan jumlah parameter per dtype; dtype paling "padat" = expert routed?
    print("\nCek dtype metadata (jumlah parameter ber-dtype kuantisasi vs L_moe·E·3·d_e·f):")
    for repo, dt, L_moe, E, de, f in [("openai/gpt-oss-120b", "U8", 36, 128, 2880, 2880), ("deepseek-ai/DeepSeek-V4-Pro", "I8", 62, 384, 7168, 3072),
                                      ("deepseek-ai/DeepSeek-V4-Flash", "I8", 44, 256, 4096, 2048), ("moonshotai/Kimi-K3", "U8", 92, 896, 3584, 3072)]:
        m = next((x for x in models if x["repo"] == repo), None)
        if not m or not m.get("safetensors"):
            continue
        got, exp, tot = m["safetensors"]["parameters"].get(dt), L_moe * E * 3 * de * f, m["safetensors"]["total"]
        print(f"  {repo.split('/')[1]:22s} {dt}={got:>17,}  {L_moe}·{E}·3·{de}·{f}={exp:>17,}  sama={got == exp}  porsi dari total={got / tot:.1%}")
    OUT.mkdir(exist_ok=True)
    nama = "hitung_aktif_online.json" if args and args[0] == "--online" else "hitung_aktif.json"   # mode online tidak menimpa data aset
    (OUT / nama).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n{len(rows)} model; selisih 0: {sum(1 for r in rows if r['selisih'] == 0)}; ditulis {OUT.name}/{nama}")


if __name__ == "__main__":
    main()
