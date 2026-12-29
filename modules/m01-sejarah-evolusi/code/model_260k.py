"""model_260k.py — menjalankan model stories260K (gaya Llama 2023 versi mini) dengan numpy murni.

[dijalankan] Inferensi CPU, bukan training. Memakai fungsi pemuat dan Runner dari korpus_260k.py
(semantik llama2.c run.c). Mencetak rincian parameter, token prompt, top-5 token berikutnya,
dan generasi greedy "96 langkah" (posisi prompt ikut dihitung, seperti run.c).

Pemakaian (dari folder code/):
  python model_260k.py ../../../assets/models/stories260k.js
"""
import base64, re, sys, time
import numpy as np
from korpus_260k import baca_model, baca_tokenizer, potongan, Runner


def encode(text, vocab, skor):
    """Encode persis run.c: BOS, spasi dummy, karakter (fallback byte), lalu merge berskor tertinggi berulang."""
    lookup = {s: i for i, s in enumerate(vocab)}
    toks = [1]
    if text: toks.append(lookup[' '])
    for ch in text:
        if ch in lookup: toks.append(lookup[ch])
        else: toks.extend(b + 3 for b in ch.encode('utf-8'))
    while True:
        best = (-1e10, -1, -1)
        for i in range(len(toks) - 1):
            j = lookup.get(vocab[toks[i]] + vocab[toks[i + 1]], -1)
            if j != -1 and skor[j] > best[0]: best = (skor[j], j, i)
        if best[2] == -1: break
        toks[best[2]:best[2] + 2] = [best[1]]
    return toks


def greedy(cfg, W, vocab, skor, prompt, langkah=96):
    toks = encode(prompt, vocab, skor)
    r, tok, pos, out = Runner(cfg, W), toks[0], 0, []
    while pos < langkah:                       # 'langkah' = total posisi termasuk prompt (run.c)
        logits = r.forward(tok, pos)
        nxt = toks[pos + 1] if pos < len(toks) - 1 else int(np.argmax(logits))
        pos += 1
        if nxt == 1: break                     # BOS = berhenti
        out.append(potongan(vocab, tok, nxt)); tok = nxt
    return toks, ''.join(out)


if __name__ == '__main__':
    js = open(sys.argv[1], encoding='utf-8').read()
    cfg, W = baca_model(base64.b64decode(re.search(r"bin: '([^']+)'", js).group(1)))
    vocab, skor = baca_tokenizer(base64.b64decode(re.search(r"tok: '([^']+)'", js).group(1)), cfg['vocab_size'])
    d, h, L, V = cfg['dim'], cfg['hidden_dim'], cfg['n_layers'], cfg['vocab_size']
    kv = cfg['kv_dim']
    per_lapis = d + d * d + 2 * kv * d + d * d + d + 3 * d * h
    print(f"dim {d} | hidden {h} | lapis {L} | head {cfg['n_heads']} | KV head {cfg['n_kv_heads']} | vocab {V}")
    print(f"embedding {V * d:,} + {L} x {per_lapis:,} per lapis + norm akhir {d} = {V * d + L * per_lapis + d:,}"
          f" (pemuat: {cfg['parameter_terlatih']:,})")
    t0 = time.time()
    toks = encode('Once upon a time', vocab, skor)
    r = Runner(cfg, W)
    for pos, t in enumerate(toks): logits = r.forward(t, pos)
    p = np.exp(logits - logits.max()); p /= p.sum()
    print('token "Once upon a time":', toks)
    print('top-5 berikutnya:', ', '.join(f'{vocab[i]!r} {p[i]:.4f}' for i in np.argsort(-p)[:5]))
    _, teks = greedy(cfg, W, vocab, skor, 'Once upon a time')
    print('greedy:', teks)
    print(f'waktu {time.time() - t0:.2f} detik (satu mesin, beban paralel)')
