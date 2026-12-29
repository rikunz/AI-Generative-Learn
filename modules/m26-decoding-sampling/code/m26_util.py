"""m26_util.py — pembantu bersama kode pendamping M26: unduh/muat stories260K, tokenizer tok512 (semantik llama2.c),
model GPT kursus (llm_mini) dan versi LlamaForCausalLM transformers (permutasi Q/K pasangan-bertetangga → rotate_half).

Bukan script mandiri. Dipakai oleh sampling_dari_nol.py, constrained_json.py, speculative_sim.py, determinisme.py,
hf_generate.py, test_generate.py. Bobot: karpathy/tinyllamas stories260K (lisensi MIT) dari cache Hugging Face
(.work/cache/hf); bila belum ada, diunduh (±1,06 MB + 6,2 KB).
"""
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                             # root kursus
if "HF_HOME" not in os.environ and (ROOT / ".work" / "cache" / "hf").exists():
    os.environ["HF_HOME"] = str(ROOT / ".work" / "cache" / "hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(ROOT / "project"))

import numpy as np  # noqa: E402

REPO = "karpathy/tinyllamas"
SIDE = ROOT / "research" / "data" / "R26-decoding-sampling.json"


def ambil(nama: str) -> str:
    """Path lokal berkas stories260K/<nama> dari cache HF (unduh bila belum ada)."""
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(REPO, f"stories260K/{nama}", local_files_only=True)
    except Exception:
        return hf_hub_download(REPO, f"stories260K/{nama}")


def muat_tok(path: str | None = None, V: int = 512):
    """tok512.bin → (vocab, scores)."""
    path = path or ambil("tok512.bin")
    vocab, scores = [], []
    with open(path, "rb") as f:
        f.read(4)                                                  # max_token_length
        for _ in range(V):
            s, n = struct.unpack("fi", f.read(8))
            vocab.append(f.read(n).decode("utf-8", "replace"))
            scores.append(s)
    return vocab, scores


def encode(text: str, vocab, scores, bos: bool = True) -> list[int]:
    """Encode persis llama2.c: BOS, spasi dummy, karakter atau byte (+3), lalu merge berskor tertinggi."""
    look = {s: i for i, s in enumerate(vocab)}
    toks = ([1] if bos else []) + ([look[" "]] if text else [])
    for ch in text:
        toks += [look[ch]] if ch in look else [b + 3 for b in ch.encode("utf-8")]
    while True:
        best = (-1e10, -1, -1)
        for i in range(len(toks) - 1):
            j = look.get(vocab[toks[i]] + vocab[toks[i + 1]], -1)
            if j != -1 and scores[j] > best[0]:
                best = (scores[j], j, i)
        if best[2] == -1:
            return toks
        toks[best[2]:best[2] + 2] = [best[1]]


def piece(vocab, prev: int, t: int) -> str:
    """Potongan teks satu token (aturan decode llama2.c: spasi awal dibuang sesudah BOS; <0xNN> → karakter)."""
    p = vocab[t]
    if prev == 1 and p.startswith(" "):
        p = p[1:]
    if p.startswith("<0x") and p.endswith(">") and len(p) == 6:
        p = chr(int(p[3:5], 16))
    return p


def decode(vocab, ids, prev: int = 1) -> str:
    out = []
    for t in ids:
        out.append(piece(vocab, prev, t))
        prev = t
    return "".join(out)


def muat_gpt():
    """Model 260K sebagai GPT kursus (llm_mini.model, preset llama, RoPE pasangan bertetangga)."""
    import torch
    torch.set_num_threads(4)
    from llm_mini.model import GPT
    return GPT.from_llama2c(ambil("stories260K.bin"))


def muat_hf():
    """Model 260K sebagai LlamaForCausalLM transformers. Q/K dipermutasi dari konvensi llama2.c (elemen 2i, 2i+1
    diputar bersama) ke rotate_half Hugging Face (paruh pertama dengan paruh kedua), per head."""
    import torch
    torch.set_num_threads(4)
    from transformers import LlamaConfig, LlamaForCausalLM
    raw = open(ambil("stories260K.bin"), "rb").read()
    dim, hid, L, H, KV, V, T = struct.unpack("7i", raw[:28])
    V = abs(V)
    f = np.frombuffer(raw[28:], dtype=np.float32)
    o = 0

    def take(*shape):
        nonlocal o
        n = int(np.prod(shape))
        a = f[o:o + n].reshape(shape)
        o += n
        return a

    hd, kvd = dim // H, dim * KV // H
    emb, ra, wq, wk, wv = take(V, dim), take(L, dim), take(L, dim, dim), take(L, kvd, dim), take(L, kvd, dim)
    wo, rf, w1, w2, w3, rfin = take(L, dim, dim), take(L, dim), take(L, hid, dim), take(L, dim, hid), take(L, hid, dim), take(dim)
    hc = LlamaConfig(vocab_size=V, hidden_size=dim, intermediate_size=hid, num_hidden_layers=L, num_attention_heads=H,
                     num_key_value_heads=KV, head_dim=hd, max_position_embeddings=T, rms_norm_eps=1e-5, tie_word_embeddings=True,
                     rope_parameters={"rope_theta": 10000.0, "rope_type": "default"}, bos_token_id=1, eos_token_id=1, pad_token_id=0)
    m = LlamaForCausalLM(hc).eval()

    def perm(w, nh):                                               # (nh·hd, d): pasangan (2i, 2i+1) → (i, i + hd/2)
        d1, d2 = w.shape
        return w.reshape(nh, d1 // nh // 2, 2, d2).transpose(0, 2, 1, 3).reshape(d1, d2)

    sd = {"model.embed_tokens.weight": emb, "model.norm.weight": rfin}
    for l in range(L):
        p = f"model.layers.{l}."
        sd.update({p + "self_attn.q_proj.weight": perm(wq[l], H), p + "self_attn.k_proj.weight": perm(wk[l], KV),
                   p + "self_attn.v_proj.weight": wv[l], p + "self_attn.o_proj.weight": wo[l], p + "mlp.gate_proj.weight": w1[l],
                   p + "mlp.down_proj.weight": w2[l], p + "mlp.up_proj.weight": w3[l], p + "input_layernorm.weight": ra[l],
                   p + "post_attention_layernorm.weight": rf[l]})
    m.load_state_dict({k: torch.tensor(np.ascontiguousarray(v)) for k, v in sd.items()}, strict=False)
    return m


def logit_akhir(model, ids):
    """Logit posisi terakhir (float64 numpy) dari GPT kursus atau model transformers."""
    import torch
    with torch.no_grad():
        out = model(torch.tensor([ids]))
    lg = out[0] if isinstance(out, tuple) else out.logits
    return lg[0, -1].double().numpy()
