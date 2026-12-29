"""korpus_260k.py — membangkitkan aset `korpus260k` dari model stories260K (karpathy/tinyllamas, MIT).

[dijalankan] Inferensi CPU numpy murni dengan semantik llama2.c run.c (RMSNorm eps 1e-5, RoPE pasangan
bertetangga, GQA, SwiGLU, classifier berbagi bobot). Bukan training: bobot hanya dibaca.

Resep (R01 §4.4): 300 cerita, tiap cerita mulai dari BOS, sampling suhu 1,0 dengan
numpy.random.default_rng(1948), maksimal 200 langkah, berhenti bila token berikutnya BOS.
Lalu teks dipecah menjadi kata dengan regex [a-z']+|[.,!?"] (huruf kecil), tiap cerita diapit
<s> … </s>, dan statistik n-gram dihitung.

Pemakaian (dari folder code/):
  python korpus_260k.py --dari-aset ../../../assets/models/stories260k.js
  python korpus_260k.py --model <folder berisi stories260K.bin dan tok512.bin>
  ... --aset ../../../assets/models/korpus260k.js   (tulis aset untuk lab)
  ... --teks korpus260k.txt                          (simpan korpus mentah)
"""
import argparse, base64, collections, hashlib, json, re, struct, sys, time
import numpy as np

SHA_ACUAN = 'e4e0e9649003cf41bac16a039585cd077963dbf799e33d74b4d4d05389579b71'   # R01 §4.4


# ---------------------------------------------------------------- muat model & tokenizer
def baca_model(buf):
    """Format llama2.c lama: header 7 × int32, lalu bobot float32 berurutan."""
    dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len = struct.unpack('7i', buf[:28])
    shared = vocab > 0                      # vocab positif = classifier berbagi bobot dengan embedding
    vocab = abs(vocab)
    data = np.frombuffer(buf[28:], dtype=np.float32)
    hs = dim // n_heads
    kv_dim = dim * n_kv // n_heads
    cfg = dict(dim=dim, hidden_dim=hidden, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv,
               vocab_size=vocab, seq_len=seq_len, head_size=hs, kv_dim=kv_dim)
    o = 0

    def ambil(*shape):
        nonlocal o
        n = int(np.prod(shape))
        a = data[o:o + n].reshape(shape)
        o += n
        return a

    W = {'emb': ambil(vocab, dim), 'rms_att': ambil(n_layers, dim),
         'wq': ambil(n_layers, dim, dim), 'wk': ambil(n_layers, kv_dim, dim), 'wv': ambil(n_layers, kv_dim, dim),
         'wo': ambil(n_layers, dim, dim), 'rms_ffn': ambil(n_layers, dim),
         'w1': ambil(n_layers, hidden, dim), 'w2': ambil(n_layers, dim, hidden), 'w3': ambil(n_layers, hidden, dim),
         'rms_final': ambil(dim)}
    cfg['parameter_terlatih'] = o            # sebelum tabel freq_cis warisan
    o += seq_len * hs // 2 * 2               # freq_cis_real + freq_cis_imag: tidak dipakai, RoPE dihitung ulang
    W['wcls'] = W['emb'] if shared else ambil(vocab, dim)
    return cfg, W


def baca_tokenizer(buf, vocab_size):
    vocab, skor = [], []
    o = 4                                    # int32 max_token_length dilewati
    for _ in range(vocab_size):
        s, n = struct.unpack('fi', buf[o:o + 8]); o += 8
        vocab.append(buf[o:o + n].decode('utf-8', 'replace')); o += n
        skor.append(s)
    return vocab, skor


def potongan(vocab, prev, tok):
    """Aturan decode run.c: spasi awal dibuang sesudah BOS; token <0xNN> menjadi byte mentah."""
    p = vocab[tok]
    if prev == 1 and p.startswith(' '):
        p = p[1:]
    if p.startswith('<0x') and p.endswith('>') and len(p) == 6:
        p = chr(int(p[3:5], 16))
    return p


# ---------------------------------------------------------------- forward satu token (KV cache)
class Runner:
    def __init__(self, cfg, W):
        self.c, self.W = cfg, W
        L, S, kd = cfg['n_layers'], cfg['seq_len'], cfg['kv_dim']
        self.kc = np.zeros((L, S, kd), np.float32)
        self.vc = np.zeros((L, S, kd), np.float32)
        hs = cfg['head_size']
        hd = (np.arange(0, cfg['dim'], 2) % hs).astype(np.float32)
        self.freq = (1.0 / np.power(np.float32(10000.0), hd / np.float32(hs))).astype(np.float32)

    @staticmethod
    def rms(x, w):
        return w * (x / np.sqrt(np.mean(x * x) + np.float32(1e-5)))

    def rope(self, v, pos):                  # pasangan (2i, 2i+1) diputar bersama
        n = v.shape[0] // 2
        ang = np.float32(pos) * self.freq[:n]
        c, s = np.cos(ang), np.sin(ang)
        v0, v1 = v[0::2].copy(), v[1::2].copy()
        out = np.empty_like(v)
        out[0::2] = v0 * c - v1 * s
        out[1::2] = v0 * s + v1 * c
        return out

    def forward(self, tok, pos):
        c, W = self.c, self.W
        x = W['emb'][tok].copy()
        H, hs, kvm = c['n_heads'], c['head_size'], c['n_heads'] // c['n_kv_heads']
        for l in range(c['n_layers']):
            xb = self.rms(x, W['rms_att'][l])
            q = self.rope(W['wq'][l] @ xb, pos)
            k = self.rope(W['wk'][l] @ xb, pos)
            v = W['wv'][l] @ xb
            self.kc[l, pos], self.vc[l, pos] = k, v
            out = np.empty(c['dim'], np.float32)
            for h in range(H):               # GQA: head h memakai KV head h // kvm
                g = h // kvm
                kh = self.kc[l, :pos + 1, g * hs:(g + 1) * hs]
                vh = self.vc[l, :pos + 1, g * hs:(g + 1) * hs]
                sc = kh @ q[h * hs:(h + 1) * hs] / np.sqrt(np.float32(hs))
                sc = np.exp(sc - sc.max()); sc /= sc.sum()
                out[h * hs:(h + 1) * hs] = sc @ vh
            x = x + W['wo'][l] @ out
            xb = self.rms(x, W['rms_ffn'][l])
            h1, h3 = W['w1'][l] @ xb, W['w3'][l] @ xb
            x = x + W['w2'][l] @ ((h1 / (1 + np.exp(-h1))) * h3)      # SwiGLU
        return W['wcls'] @ self.rms(x, W['rms_final'])


def bangkitkan_cerita(cfg, W, vocab, rng, maks_langkah=200, suhu=1.0):
    """Satu cerita dari BOS saja (prompt kosong), persis loop generate() run.c."""
    r = Runner(cfg, W)
    tok, pos, keping, n_tok = 1, 0, [], 0
    while pos < maks_langkah:
        logits = r.forward(tok, pos)
        p = np.exp((logits - logits.max()) / suhu); p /= p.sum()
        nxt = int(np.searchsorted(np.cumsum(p.astype(np.float64)), rng.random() * p.sum(dtype=np.float64)))
        nxt = min(nxt, len(p) - 1)
        pos += 1
        if nxt == 1:                         # BOS = akhir cerita
            break
        keping.append(potongan(vocab, tok, nxt)); n_tok += 1
        tok = nxt
    return ''.join(keping).strip(), n_tok


# ---------------------------------------------------------------- n-gram kata
def kata(teks):
    return re.findall(r"[a-z']+|[.,!?\"]", teks.lower())


def statistik_ngram(cerita):
    w = []
    for s in cerita:
        w += ['<s>'] + kata(s) + ['</s>']
    uni = collections.Counter(w)
    bi = collections.Counter(zip(w, w[1:]))
    tri = collections.Counter(zip(w, w[1:], w[2:]))
    return w, uni, bi, tri


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--model', help='folder berisi stories260K.bin dan tok512.bin')
    g.add_argument('--dari-aset', help='baca bobot dari assets/models/stories260k.js (base64)')
    ap.add_argument('--cerita', type=int, default=300)
    ap.add_argument('--seed', type=int, default=1948)
    ap.add_argument('--langkah', type=int, default=200)
    ap.add_argument('--aset', help='tulis assets/models/korpus260k.js')
    ap.add_argument('--teks', help='simpan korpus mentah (cerita dipisah baris kosong)')
    a = ap.parse_args()

    if a.model:
        mbuf = open(a.model + '/stories260K.bin', 'rb').read()
        tbuf = open(a.model + '/tok512.bin', 'rb').read()
    else:
        js = open(a.dari_aset, encoding='utf-8').read()
        mbuf = base64.b64decode(re.search(r"bin: '([^']+)'", js).group(1))
        tbuf = base64.b64decode(re.search(r"tok: '([^']+)'", js).group(1))
    sha_model = hashlib.sha256(mbuf).hexdigest()
    cfg, W = baca_model(mbuf)
    vocab, _ = baca_tokenizer(tbuf, cfg['vocab_size'])

    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    cerita, n_tok = [], 0
    for _ in range(a.cerita):
        s, n = bangkitkan_cerita(cfg, W, vocab, rng, a.langkah)
        cerita.append(s); n_tok += n
    detik = time.time() - t0
    korpus = '\n\n'.join(cerita)
    sha = hashlib.sha256(korpus.encode('utf-8')).hexdigest()

    w, uni, bi, tri = statistik_ngram(cerita)
    print(f'model sha256 {sha_model[:16]}… | parameter terlatih {cfg["parameter_terlatih"]:,}')
    print(f'cerita {len(cerita)} | token model {n_tok:,} | karakter {len(korpus):,} | {detik:.1f} detik')
    print(f'sha256 korpus {sha}')
    print('sama dengan acuan R01:', sha == SHA_ACUAN)
    print(f'kata {len(w):,} | unigram unik {len(uni):,} | bigram unik {len(bi):,} | trigram unik {len(tri):,}')
    for a2, b2 in [('once', 'upon'), ('named', 'lily')]:
        ctx = {c: n for (x, y, c), n in tri.items() if (x, y) == (a2, b2)}
        tot = sum(ctx.values())
        top = sorted(ctx.items(), key=lambda kv: (-kv[1], kv[0]))[:2]     # seri dipecah urutan leksikografis
        print(f'P(· | "{a2} {b2}") =', [(c, n, round(n / tot, 4)) for c, n in top], f'dari {tot}')
    print('cerita pertama:', cerita[0][:160].replace('\n', ' '), '…')

    if a.teks:
        open(a.teks, 'w', encoding='utf-8', newline='\n').write(korpus)
    if a.aset:
        meta = {'sumber': 'dibangkitkan dari karpathy/tinyllamas stories260K (MIT) oleh code/korpus_260k.py',
                'model_sha256': sha_model, 'cerita': len(cerita), 'seed': a.seed, 'suhu': 1.0,
                'maks_langkah': a.langkah, 'token_model': n_tok, 'karakter': len(korpus), 'sha256': sha,
                'kata': len(w), 'unigram_unik': len(uni), 'bigram_unik': len(bi), 'trigram_unik': len(tri),
                'tanggal': '2026-12-24', 'lisensi': 'MIT (mengikuti model; bukan teks TinyStories)'}
        isi = ('/* korpus260k — 300 cerita yang dibangkitkan model stories260K (karpathy/tinyllamas, MIT).\n'
               '   Dibuat oleh modules/m01-sejarah-evolusi/code/korpus_260k.py; rincian: korpus260k.NOTICE.md.\n'
               '   Dipakai kolom n-gram lab-tiga-generator (M01) dan M42. */\n'
               "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\n"
               "V.assets['korpus260k'] = { format: 'korpus-teks-v1', meta: "
               + json.dumps(meta, ensure_ascii=False) + ',\ncerita: '
               + json.dumps(cerita, ensure_ascii=False) + ' };\n})();\n')
        open(a.aset, 'w', encoding='utf-8', newline='\n').write(isi)
        print(f'aset ditulis: {a.aset} ({len(isi.encode("utf-8")) / 1024:.1f} kB)')


if __name__ == '__main__':
    main()
