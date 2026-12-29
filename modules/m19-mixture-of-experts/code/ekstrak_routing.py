"""ekstrak_routing.py — keputusan routing MoE per token dari model publik kecil HuggingFaceTB/nanowhale-100m (Apache-2.0).

Tingkat verifikasi: [dijalankan] — inferensi CPU saja (tanpa training), ±10–20 detik + memuat bobot ±441 MB, RAM ±1,5 GB.
Jalankan dari folder modul (modules/m19-mixture-of-experts/), bobot harus sudah ada di cache HF kursus:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\ekstrak_routing.py

Mengapa forward ditulis ulang: kelas native DeepseekV4ForCausalLM di transformers 5.27.1 tidak mereproduksi checkpoint ini
(loss 11,62; R17), dan trust_remote_code sengaja tidak dipakai. Forward di bawah ditulis dari pembacaan modeling_deepseek_v4.py
revisi 6a3bed5 (research/R19-mixture-of-experts.md §4.4); bobot dibaca dengan safetensors dari cache lokal. Cek wajib: loss teks
contoh harus ≈ 2,95 sebelum routing dipercaya.

Keluaran: code/out/routing_nanowhale.json (struktur sama dengan aset assets/models/nanowhale-artefak.js → routing), lalu
dibandingkan dengan aset itu: indeks expert tiap token, matriks kategori × expert, dan uji permutasi harus sama.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn.functional as F                       # noqa: E402
from safetensors.torch import load_file               # noqa: E402
from transformers import AutoTokenizer                # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SNAP = ROOT / ".work" / "cache" / "hf" / "hub" / "models--HuggingFaceTB--nanowhale-100m" / "snapshots" / "6a3bed5ff8f3ffa23238e146caa003191e6f3c0a"
CFG = json.loads((SNAP / "config.json").read_text(encoding="utf-8"))
W = load_file(str(SNAP / "model.safetensors"))
D, H, HD, R = CFG["hidden_size"], CFG["num_attention_heads"], CFG["head_dim"], CFG["qk_rope_head_dim"]
HC, EPS, HC_EPS, SK = CFG["hc_mult"], CFG["rms_norm_eps"], CFG["hc_eps"], CFG["hc_sinkhorn_iters"]
G, OR, E, K, SCALE = CFG["o_groups"], CFG["o_lora_rank"], CFG["n_routed_experts"], CFG["num_experts_per_tok"], CFG["routed_scaling_factor"]


# ------------------------------------------------------------------ forward tulis-ulang (dari modeling_deepseek_v4.py rev 6a3bed5)
def rms(x, w=None):
    x = x.float(); x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return x if w is None else w * x


def freqs(T):
    f = 1.0 / (CFG["rope_theta"] ** (torch.arange(0, R, 2, dtype=torch.float32) / R))
    a = torch.outer(torch.arange(T, dtype=torch.float32), f)
    return a.cos(), a.sin()


def rope(x, cos, sin, inverse=False):
    d = x.shape[-1] // 2; x1, x2 = x[..., :d], x[..., d:]
    if inverse:
        sin = -sin
    return torch.cat([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)


def sinkhorn(mixes, scale, base):
    pre = torch.sigmoid(mixes[..., :HC] * scale[0] + base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[..., HC:2 * HC] * scale[1] + base[HC:2 * HC])
    comb = mixes[..., 2 * HC:].reshape(*mixes.shape[:-1], HC, HC) * scale[2] + base[2 * HC:].reshape(HC, HC)
    comb = F.softmax(comb, dim=-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(SK - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


def hc_pre(x, p):                                     # hyper-connections: 4 aliran residual → 1 masukan sublayer
    xf = x.flatten(2).float()
    mixes = F.linear(xf, W[p + "_fn"]) * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    pre, post, comb = sinkhorn(mixes, W[p + "_scale"], W[p + "_base"])
    return (pre.unsqueeze(-1) * x).sum(2), post, comb


def hc_post(y, res, post, comb):
    return post.unsqueeze(-1) * y.unsqueeze(2) + torch.einsum("bsij,bsjd->bsid", comb, res)


def attn(x, l, cos, sin):                             # Q low-rank, satu KV head (K = V), RoPE di 32 dimensi terakhir
    p = f"model.layers.{l}.attn."
    B, T, _ = x.shape
    q = F.linear(rms(F.linear(x, W[p + "wq_a.weight"]), W[p + "q_norm.weight"]), W[p + "wq_b.weight"])
    q = rms(q.view(B, T, H, HD).transpose(1, 2))
    kv = rms(F.linear(x, W[p + "wkv.weight"]), W[p + "kv_norm.weight"]).unsqueeze(1)
    q = torch.cat([q[..., :-R], rope(q[..., -R:], cos, sin)], -1)
    kv = torch.cat([kv[..., :-R], rope(kv[..., -R:], cos, sin)], -1)
    mask = torch.triu(torch.full((T, T), float("-inf")), 1)
    kve = kv.expand(-1, H, -1, -1)
    o = F.scaled_dot_product_attention(q, kve, kve, attn_mask=mask, scale=HD ** -0.5)
    o = torch.cat([o[..., :-R], rope(o[..., -R:], cos, sin, inverse=True)], -1)
    o = o.transpose(1, 2).reshape(B, T, G, -1)
    o = torch.einsum("bsgd,grd->bsgr", o, W[p + "wo_a.weight"].view(G, OR, -1)).flatten(2)
    return F.linear(o, W[p + "wo_b.weight"])


def expert(x, p):                                     # SwiGLU: w2(silu(w1 x) · w3 x)
    return F.linear(F.silu(F.linear(x, W[p + "w1.weight"])) * F.linear(x, W[p + "w3.weight"]), W[p + "w2.weight"])


def moe(x, l, rec):
    p = f"model.layers.{l}.ffn."
    xf = x.reshape(-1, D)
    scores = F.softplus(F.linear(xf, W[p + "gate.weight"])).sqrt()       # skor sqrtsoftplus, satu per expert
    bias = W[p + "gate.bias"]
    idx = (scores + bias).topk(K, dim=-1).indices                         # bias hanya untuk MEMILIH
    w = scores.gather(1, idx); w = w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE   # bobot dari skor asli × 1,5
    y = torch.zeros_like(xf)
    for e in range(E):
        r, c = torch.where(idx == e)
        if len(r):
            y[r] += w[r, c].unsqueeze(-1) * expert(xf[r], p + f"experts.{e}.")
    y = y + expert(xf, p + "shared_expert.")                               # shared expert: selalu aktif, tanpa bobot
    if rec is not None:
        rec.append(dict(scores=scores.tolist(), bias=bias.tolist(), idx=idx.tolist(), w=w.tolist()))
    return y.view_as(x)


@torch.no_grad()
def forward(ids, rec=None):
    T = ids.shape[1]; cos, sin = freqs(T)
    h = W["model.embed_tokens.weight"][ids].unsqueeze(2).expand(-1, -1, HC, -1).contiguous()
    for l in range(CFG["num_hidden_layers"]):
        pfx = f"model.layers.{l}."
        res = h; y, post, comb = hc_pre(h, pfx + "hc_attn"); y = rms(y, W[pfx + "attn_norm.weight"])
        h = hc_post(attn(y, l, cos, sin), res, post, comb)
        res = h; y, post, comb = hc_pre(h, pfx + "hc_ffn"); y = rms(y, W[pfx + "ffn_norm.weight"])
        h = hc_post(moe(y, l, rec), res, post, comb)
    xf = h.flatten(2)
    mixes = F.linear(xf, W["model.hc_head_fn"]) * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    pre = torch.sigmoid(mixes * W["model.hc_head_scale"] + W["model.hc_head_base"]) + HC_EPS
    h = rms((pre.unsqueeze(-1) * h).sum(2), W["model.norm.weight"])
    return F.linear(h, W.get("lm_head.weight", W["model.embed_tokens.weight"]))


# ------------------------------------------------------------------ korpus uji (ditulis sendiri untuk kursus) dan kategori token
UJI = [("en", "The cat sat on the mat. In 2024, the price rose by 15%."),
       ("id", "Kucing itu duduk di atas tikar. Pada tahun 2024, harga naik 15%."),
       ("kode", "def tambah(a, b):\n    return a + b  # jumlah"),
       ("campur", "Jalankan pip install torch==2.16 lalu print(3 * 7) menghasilkan 21.")]
KORPUS = UJI + [
    ("en", "Water boils at 100 degrees Celsius at sea level, but the temperature drops on a high mountain."),
    ("en", "My grandmother keeps her old letters in a wooden box under the bed."),
    ("en", "The train to the city leaves at 7:45 every morning from platform 3."),
    ("en", "Scientists measured the height of 1,200 trees in the forest last summer."),
    ("en", "A good teacher listens to the students before giving an answer."),
    ("id", "Ibu kota Indonesia adalah Jakarta, dengan penduduk lebih dari 10 juta jiwa."),
    ("id", "Nenek menyimpan surat-surat lama di dalam kotak kayu di bawah tempat tidur."),
    ("id", "Kereta menuju kota berangkat pukul 07.45 setiap pagi dari peron 3."),
    ("id", "Para peneliti mengukur tinggi 1.200 pohon di hutan pada musim kemarau lalu."),
    ("id", "Guru yang baik mendengarkan murid sebelum memberikan jawaban."),
    ("kode", "for i in range(10):\n    if i % 2 == 0:\n        print(i)"),
    ("kode", "import numpy as np\nx = np.zeros((3, 4))\ny = x.sum(axis=0)"),
    ("kode", "class Kucing:\n    def __init__(self, nama):\n        self.nama = nama"),
    ("kode", "const total = items.map(x => x.price).reduce((a, b) => a + b, 0);"),
    ("angka", "12 + 30 = 42; 7 * 8 = 56; 100 / 4 = 25; 3.14 * 2 = 6.28"),
    ("angka", "Tanggal 17-08-1945, pukul 10:00, suhu 31,5 derajat, kelembapan 80%."),
]
NOUN = set(("cat mat price water degrees celsius sea level temperature mountain grandmother letters box bed train city morning platform "
            "scientists height trees forest summer teacher students answer kucing tikar tahun harga ibu kota indonesia jakarta penduduk "
            "juta jiwa nenek surat-surat surat kotak kayu tempat tidur kereta pukul pagi peron peneliti tinggi pohon hutan musim kemarau "
            "guru murid jawaban tanggal suhu derajat kelembapan").split())
CODE_KW = set("def return for in range if print import as class self const".split())


def kategori(piece, src):
    s = piece.strip()
    if s == "":
        return "spasi/indentasi"
    if re.fullmatch(r"[\d.,:]+", s) and any(ch.isdigit() for ch in s):
        return "angka"
    if all(unicodedata.category(ch).startswith(("P", "S")) for ch in s):
        return "tanda baca/simbol"
    w = s.lower()
    if src == "kode" or (w in CODE_KW and src == "campur"):
        return "kode"
    if w in NOUN:
        return "kata benda"
    if src == "id":
        return "kata Indonesia (lain)"
    if src == "en":
        return "kata Inggris (lain)"
    if src == "angka":
        return "kata Indonesia (lain)" if w.isalpha() else "tanda baca/simbol"
    return "kata campuran (lain)"


def run(tok, korpus):
    rows = []
    for src, text in korpus:
        enc = tok(text, return_offsets_mapping=True)
        rec = []
        forward(torch.tensor([enc["input_ids"]]), rec)
        toks = []
        for t, (a, b) in enumerate(enc["offset_mapping"]):
            piece = text[a:b]
            L, Rr = a, b                                     # kata utuh yang memuat token (untuk penanda kata benda)
            while L > 0 and (text[L - 1].isalnum() or text[L - 1] == "-"):
                L -= 1
            while Rr < len(text) and (text[Rr].isalnum() or text[Rr] == "-"):
                Rr += 1
            word = text[L:Rr] if piece.strip() and piece.strip()[0].isalnum() else piece
            toks.append([tok.convert_ids_to_tokens(enc["input_ids"][t]), piece, kategori(word, src)])
        rows.append(dict(src=src, text=text, tokens=toks, rec=rec))
    return rows


def stats(rows, cats):
    res = []
    for l in range(len(rows[0]["rec"])):
        M = np.zeros((len(cats), E))
        for r in rows:
            for ti, tk in enumerate(r["tokens"]):
                for e in r["rec"][l]["idx"][ti]:
                    M[cats.index(tk[2]), e] += 1
        P = M / M.sum(); pc, pe = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            mi = float(np.nansum(P * np.log(P / (pc * pe))))
        hc = float(-np.nansum(pc * np.log(pc)))
        res.append(dict(layer=l, matrix=M.astype(int).tolist(), beban=(M.sum(0) / M.sum()).round(4).tolist(), mi_nats=round(mi, 4), nmi=round(mi / hc, 4)))
    return res


def perm_test(rows, l, cats, n=200, seed=0):
    rng = random.Random(seed)
    pairs = [(tk[2], tuple(r["rec"][l]["idx"][i])) for r in rows for i, tk in enumerate(r["tokens"])]

    def mi(ps):
        M = np.zeros((len(cats), E))
        for c, ix in ps:
            for e in ix:
                M[cats.index(c), e] += 1
        P = M / M.sum(); pc, pe = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.nansum(P * np.log(P / (pc * pe))))
    obs = mi(pairs); labels = [c for c, _ in pairs]; routes = [ix for _, ix in pairs]; null = []
    for _ in range(n):
        rng.shuffle(labels); null.append(mi(list(zip(labels, routes))))
    return dict(layer=l, mi=round(obs, 4), null_mean=round(float(np.mean(null)), 4), null_p95=round(float(np.percentile(null, 95)), 4))


def pack(rows, full):
    out = []
    for r in rows:
        o = dict(src=r["src"], text=r["text"], tokens=r["tokens"], idx=[x["idx"] for x in r["rec"]], w=[np.round(x["w"], 4).tolist() for x in r["rec"]])
        if full:
            o["scores"] = [np.round(x["scores"], 4).tolist() for x in r["rec"]]
        out.append(o)
    return out


if __name__ == "__main__":
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(SNAP))
    teks = "The cat sat on the mat. The dog sat on the rug. The cat and the dog are friends, and they like to play in the garden every morning."
    ids = tok(teks, return_tensors="pt").input_ids
    loss = F.cross_entropy(forward(ids)[0, :-1], ids[0, 1:]).item()
    print(f"bobot: {sum(v.numel() for v in W.values()):,} parameter; loss teks contoh {loss:.4f} (T={ids.shape[1]}, ppl {math.exp(loss):.1f}); acuan R19 2,9495")
    assert loss < 4.0, "loss terlalu tinggi: forward tidak cocok dengan checkpoint, routing tidak boleh dipakai"
    for prompt in ["Water is made of", "def add(a, b):\n    return"]:
        x = tok(prompt, return_tensors="pt").input_ids
        for _ in range(12):
            x = torch.cat([x, forward(x)[0, -1].argmax().view(1, 1)], 1)
        print("greedy:", repr(tok.decode(x[0])))
    nyata = run(tok, KORPUS)
    cats = sorted({tk[2] for r in nyata for tk in r["tokens"]})
    st_nyata = stats(nyata, cats)
    perm = [perm_test(nyata, l, cats) for l in range(8)]
    # pembanding: arsitektur sama, bobot acak (seed 0) dengan skema init kode asli
    g = torch.Generator().manual_seed(0); orig = dict(W)
    for k, v in orig.items():
        if k.endswith("norm.weight") or k.endswith("_scale"):
            W[k] = torch.ones_like(v)
        elif k.endswith("gate.bias") or k.endswith("_base") or k.endswith("attn_sink"):
            W[k] = torch.zeros_like(v)
        elif k.endswith("_fn"):
            W[k] = torch.randn(v.shape, generator=g) * 0.01
        else:
            W[k] = torch.randn(v.shape, generator=g) * 0.02
    acak = run(tok, KORPUS)
    st_acak = stats(acak, cats)
    W.clear(); W.update(orig)
    cnt = {}
    for r in nyata:
        for tk in r["tokens"]:
            cnt[tk[2]] = cnt.get(tk[2], 0) + 1
    art = dict(model="HuggingFaceTB/nanowhale-100m", revisi="6a3bed5ff8f3ffa23238e146caa003191e6f3c0a", lisensi="apache-2.0", E=E, k=K, shared=1,
               scoring="sqrtsoftplus", routed_scaling_factor=SCALE, layers=8, bias_per_layer=[np.round(x["bias"], 4).tolist() for x in nyata[0]["rec"]],
               kalimat_uji=pack(nyata[:4], True), kalimat_uji_acak=pack(acak[:4], False), kategori=cats, statistik_nyata=st_nyata,
               statistik_acak=st_acak, uji_permutasi=perm, korpus=[[s, t] for s, t in KORPUS], token_per_kategori=cnt)
    (HERE / "out").mkdir(exist_ok=True)
    s = json.dumps(art, ensure_ascii=False, separators=(",", ":"))
    (HERE / "out" / "routing_nanowhale.json").write_text(s, encoding="utf-8")
    print(f"selesai {time.time() - t0:.1f} s; {sum(len(r['tokens']) for r in nyata)} token, {len(KORPUS)} kalimat; artefak {len(s.encode('utf-8')):,} byte")
    print("bias router per layer:", art["bias_per_layer"])
    for a, b, p in zip(st_nyata, st_acak, perm):
        print(f"layer {a['layer']}: beban {a['beban']}  NMI {a['nmi']:.3f} (MI {a['mi_nats']:.3f}; null p95 {p['null_p95']:.3f})  | bobot acak: beban {b['beban']} NMI {b['nmi']:.3f}")
    r0 = art["kalimat_uji"][0]
    for l, t in ((0, 0), (0, 1), (3, 1), (7, 2)):
        print(f"uji layer {l} token {r0['tokens'][t][0]!r}: idx {r0['idx'][l][t]} w {r0['w'][l][t]} skor {r0['scores'][l][t]}")
    # bandingkan dengan aset kursus nanowhale-artefak (dibuat orchestrator dari sidecar riset)
    aset_js = (ROOT / "assets" / "models" / "nanowhale-artefak.js").read_text(encoding="utf-8")
    aset = json.loads(aset_js[aset_js.index("= {") + 2: aset_js.rindex("};") + 1])["routing"]
    sama_idx = all(a["idx"] == b["idx"] for a, b in zip(art["kalimat_uji"] + art["kalimat_uji_acak"], aset["kalimat_uji"] + aset["kalimat_uji_acak"]))
    sama_m = all(a["matrix"] == b["matrix"] for a, b in zip(st_nyata + st_acak, aset["statistik_nyata"] + aset["statistik_acak"]))
    sama_p = all(a == b for a, b in zip(perm, aset["uji_permutasi"]))
    print(f"cocok dengan aset nanowhale-artefak: indeks expert {sama_idx}, matriks kategori {sama_m}, uji permutasi {sama_p}")
