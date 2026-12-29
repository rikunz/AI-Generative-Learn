"""ngram_korpus.py — n-gram kata dari aset korpus260k: hitungan, peluang bersyarat, dan generasi greedy.

[dijalankan] Pustaka standar saja; selesai < 1 detik. Logika sama persis dengan kolom n-gram Lab 1.2
(backoff sederhana: pakai konteks terpanjang yang pernah terlihat; seri dipecah urutan leksikografis).

Pemakaian (dari folder code/):
  python ngram_korpus.py ../../../assets/models/korpus260k.js
"""
import collections, json, re, sys


def muat_cerita(path):
    js = open(path, encoding='utf-8').read()
    return json.loads(re.search(r'cerita: (\[.*\]) \};', js, re.S).group(1))


def kata(teks):
    return re.findall(r"[a-z']+|[.,!?\"]", teks.lower())          # huruf kecil; tanda baca jadi token


def latih(cerita, n=3):
    """ctx[k][konteks k kata][kata berikut] = hitungan, untuk k = 0 … n-1."""
    w = []
    for s in cerita:
        w += ['<s>'] + kata(s) + ['</s>']                          # tiap cerita diapit <s> … </s>
    ctx = [collections.defaultdict(collections.Counter) for _ in range(n)]
    for i in range(len(w)):
        for k in range(n):
            if i - k < 0: break
            ctx[k][tuple(w[i - k:i])][w[i]] += 1
    return w, ctx


def distribusi(ctx, riwayat):
    """Backoff: konteks terpanjang yang pernah terlihat (trigram -> bigram -> unigram)."""
    for k in range(len(ctx) - 1, 0, -1):
        kunci = tuple(riwayat[-k:])
        if len(riwayat) >= k and kunci in ctx[k]:
            return k + 1, ctx[k][kunci]
    return 1, ctx[0][()]


def greedy(ctx, prompt, n_kata=30):
    ws = ['<s>'] + kata(prompt)
    for _ in range(n_kata):
        _, d = distribusi(ctx, ws)
        w = min(d, key=lambda x: (-d[x], x))                       # hitungan terbesar; seri -> leksikografis
        if w == '</s>': break
        ws.append(w)
    return ' '.join(ws[1:])


if __name__ == '__main__':
    cerita = muat_cerita(sys.argv[1])
    w, ctx = latih(cerita, 3)
    uni, bi = len(ctx[0][()]), len(set(zip(w, w[1:])))
    tri = len(set(zip(w, w[1:], w[2:])))
    print(f'cerita {len(cerita)} | kata {len(w):,} | unigram unik {uni:,} | bigram unik {bi:,} | trigram unik {tri:,}')
    print(f'trigram mungkin {uni ** 3:,} | terlihat {100 * tri / uni ** 3:.4f}%')
    for a, b in [('once', 'upon'), ('upon', 'a'), ('named', 'lily'), ('lily', 'was')]:
        orde, d = distribusi(ctx, [a, b])
        tot = sum(d.values())
        top = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        print(f'P(· | {a} {b}) [{orde}-gram, {tot} kemunculan]:', ', '.join(f'{x} {n}/{tot}={n / tot:.4f}' for x, n in top))
    for p in ['Once upon a time', 'Tom had a red ball']:
        print(f'greedy "{p}" -> {greedy(ctx, p)}')
