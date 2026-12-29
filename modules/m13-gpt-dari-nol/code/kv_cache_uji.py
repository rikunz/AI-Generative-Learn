"""kv_cache_uji.py — generasi greedy dengan dan tanpa KV cache pada stories260K: token identik, logit sama sampai
pembulatan float32, hitungan skor attention Σt² vs Σt, memori cache, dan waktu terukur.

Tingkat verifikasi: [dijalankan] (inferensi CPU, ±20 detik; satu mesin, beban paralel). Modul: M13, bagian s-kv-cache.
Jalankan dari folder modules/m13-gpt-dari-nol/code/:
    python kv_cache_uji.py            # stories260K saja
    python kv_cache_uji.py --gpt2     # + GPT-2 124M (bobot 548 MB dari cache HF; puncak RAM ±1,1 GB)
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if "HF_HOME" not in os.environ and (ROOT / ".work" / "cache" / "hf").exists():
    os.environ["HF_HOME"] = str(ROOT / ".work" / "cache" / "hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(ROOT / "project"))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from llm_mini.model import GPT  # noqa: E402
from stories260k_torch import ambil, encode, muat_tok  # noqa: E402

torch.set_num_threads(4)


@torch.inference_mode()
def greedy(model, ids, n, cache):
    """Greedy n token. cache=False: forward penuh atas seluruh konteks tiap langkah. cache=True: prefill lalu 1 token."""
    idx, logs = torch.tensor([ids]), []
    if not cache:
        for _ in range(n):
            last = model(idx)[0][:, -1, :]                     # semua posisi dihitung ulang, ambil yang terakhir
            logs.append(last)
            idx = torch.cat([idx, last.argmax(-1, keepdim=True)], dim=1)
        return idx, logs
    kv = model.new_cache()
    last = model(idx, cache=kv)[0][:, -1, :]                   # prefill prompt sekaligus
    for i in range(n):
        logs.append(last)
        nxt = last.argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        if i < n - 1:
            last = model(nxt, cache=kv)[0][:, -1, :]           # decode: hanya token baru
    return idx, logs


def uji(model, ids, n):
    a, la = greedy(model, ids, n, cache=False)
    b, lb = greedy(model, ids, n, cache=True)
    return bool(torch.equal(a, b)), max(float((x - y).abs().max()) for x, y in zip(la, lb)), a


def main():
    m = GPT.from_llama2c(ambil("stories260K.pt"))
    vocab, scores = muat_tok(ambil("tok512.bin"))
    for p in ["Once upon a time", "Tom had a red ball", "Lily and Ben were"]:
        same, d, a = uji(m, encode(p, vocab, scores), 64)
        print(f"{p:18} identik {same}  max|dlogit| {d:.2e}")
    print("N    sum_t2     sum_t   rasio | proyeksi: token tanpa / dengan cache")
    for n in (64, 256, 512):
        t2, t1 = n * (n + 1) * (2 * n + 1) // 6, n * (n + 1) // 2
        print(f"{n:<4} {t2:<10} {t1:<7} {t2 / t1:6.1f} | {t1} / {n}")
    c = m.config
    per_tok = 2 * c.n_layer * c.n_kv_head * (c.n_embd // c.n_head) * 4
    print(f"memori KV stories260K: {per_tok} byte/token fp32 | konteks penuh {c.block_size}: {per_tok * c.block_size} byte")
    print("waktu dari BOS (Python, 4 thread):")
    for n in (64, 256, 511):
        t0 = time.perf_counter(); greedy(m, [1], n, cache=False); ta = time.perf_counter() - t0
        t0 = time.perf_counter(); greedy(m, [1], n, cache=True); tb = time.perf_counter() - t0
        print(f"  N={n:<3} tanpa cache {ta:6.3f} s | dengan cache {tb:6.3f} s | rasio {ta / tb:4.1f}x")
    if "--gpt2" in sys.argv:
        from transformers import AutoTokenizer
        del m
        g = GPT.from_hf_gpt2("openai-community/gpt2")
        tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
        same, d, a = uji(g, tok("Hello, my name is")["input_ids"], 24)
        print(f"KV cache GPT-2 (greedy 24 token): identik {same}, max|dlogit| {d:.2e}")
        print(repr(tok.decode(a[0].tolist())))


if __name__ == "__main__":
    main()
