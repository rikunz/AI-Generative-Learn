"""BLEU dari nol (Papineni dkk. 2002) yang hasilnya sama dengan sacreBLEU 2.6.0 [dijalankan].

Isi:
- tok13a(line): tokenisasi mteval-v13a (salinan regex sacrebleu 2.6.0)
- stats(hyp, refs): panjang, panjang referensi terdekat, n-gram cocok (terpotong) dan total
- bleu_from_stats(...): brevity penalty, smoothing 'exp', effective order
- sentence_bleu / corpus_bleu: dua cara agregasi yang SENGAJA berbeda (lihat catatan di bawah)

Blok __main__ membandingkan dengan sacrebleu untuk 8 vektor uji dan korpus 20 kalimat aset
marian-align (terjemahan opus-mt-id-en vs referensi buatan sendiri).

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\bleu_dari_nol.py
"""
import math
import re
from collections import Counter

_RE = [  # urutan dan isi regex persis seperti tokenizer 13a sacrebleu 2.6.0
    (re.compile(r'([\{-\~\[-\` -\&\(-\+\:-\@\/])'), r' \1 '),   # tanda baca umum dipisah
    (re.compile(r'([^0-9])([\.,])'), r'\1 \2 '),                   # titik/koma sesudah non-digit
    (re.compile(r'([\.,])([^0-9])'), r' \1 \2'),                   # titik/koma sebelum non-digit
    (re.compile(r'([0-9])(-)'), r'\1 \2 '),                        # tanda minus sesudah digit
]


def tok13a(line):
    line = line.replace('<skipped>', '').replace('-\n', '').replace('\n', ' ')
    if '&' in line:
        line = line.replace('&quot;', '"').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    line = f' {line} '
    for rx, rep in _RE:
        line = rx.sub(rep, line)
    return line.split()


def ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def stats(hyp, refs, max_n=4):
    """Statistik cukup BLEU untuk satu kalimat."""
    h, R = tok13a(hyp), [tok13a(r) for r in refs]
    ref_len = min((abs(len(r) - len(h)), len(r)) for r in R)[1]   # referensi terdekat; seri -> lebih pendek
    correct, total = [], []
    for n in range(1, max_n + 1):
        hc, maxref = ngrams(h, n), Counter()
        for r in R:                                   # hitungan maksimum per n-gram di SATU referensi
            for g, c in ngrams(r, n).items():
                maxref[g] = max(maxref[g], c)
        correct.append(sum(min(c, maxref[g]) for g, c in hc.items()))   # presisi terpotong (clipping)
        total.append(max(len(h) - n + 1, 0))
    return len(h), ref_len, correct, total


def bleu_from_stats(sys_len, ref_len, correct, total, smooth="exp", effective_order=False):
    max_n = len(correct)
    bp = 1.0 if sys_len >= ref_len else (math.exp(1 - ref_len / sys_len) if sys_len > 0 else 0.0)
    if not any(correct):
        return 0.0, bp, [0.0] * max_n
    prec, k, eff = [0.0] * max_n, 1.0, max_n
    for n in range(1, max_n + 1):
        if total[n - 1] == 0:                         # kalimat lebih pendek dari n
            break
        if effective_order:
            eff = n
        if correct[n - 1] == 0:
            if smooth == "exp":                       # presisi nol diganti 100 / (2^k * total)
                k *= 2
                prec[n - 1] = 100.0 / (k * total[n - 1])
        else:
            prec[n - 1] = 100.0 * correct[n - 1] / total[n - 1]
    logs = [math.log(p) if p > 0 else -9999999999 for p in prec[:eff]]
    return bp * math.exp(sum(logs) / eff), bp, prec


def sentence_bleu(hyp, refs, max_n=4, smooth="exp", effective_order=True):
    s, r, c, t = stats(hyp, refs, max_n)
    return bleu_from_stats(s, r, c, t, smooth, effective_order)


def corpus_bleu(hyps, refs_per_hyp, max_n=4, smooth="exp", effective_order=False):
    """Korpus: JUMLAHKAN count, total, panjang kandidat, dan panjang referensi dulu, baru hitung skor."""
    S = Rl = 0
    C, T = [0] * max_n, [0] * max_n
    for h, refs in zip(hyps, refs_per_hyp):
        s, r, c, t = stats(h, refs, max_n)
        S, Rl = S + s, Rl + r
        C = [a + b for a, b in zip(C, c)]
        T = [a + b for a, b in zip(T, t)]
    return bleu_from_stats(S, Rl, C, T, smooth, effective_order)


VEKTOR_UJI = [
    ("BLEU-2 kucing", "The black cat sleeps in the kitchen.", ["The black cat is sleeping in the kitchen."], 2),
    ("BLEU-4 kucing", "The black cat sleeps in the kitchen.", ["The black cat is sleeping in the kitchen."], 4),
    ("sinonim Mom/Mother", "Mom cooked fried rice for us.", ["Mother cooked fried rice for us."], 4),
    ("identik", "They went to the beach yesterday.", ["They went to the beach yesterday."], 4),
    ("salah makna Dewi", "It was read by a goddess.", ["The book was read by Dewi."], 4),
    ("Papineni the x7", "the the the the the the the", ["the cat is on the mat", "there is a cat on the mat"], 4),
    ("urutan acak", "kitchen the in sleeps cat black The .", ["The black cat is sleeping in the kitchen."], 4),
    ("pendek benar", "The cat sleeps.", ["The black cat is sleeping in the kitchen."], 4),
    ("kuis 7 (BLEU-2)", "the cat sat on", ["the cat is on the mat"], 2),
]

# Korpus 20 kalimat aset marian-align: (referensi buatan sendiri, keluaran beam 6, keluaran greedy).
# Keluaran model disalin dari assets/models/marian-align.js (dibuat code/ekstrak_alignment.py).
KORPUS = [
    ("The black cat is sleeping in the kitchen.", "The black cat sleeps in the kitchen.", "The black cat sleeps in the kitchen."),
    ("Budi bought a new book at the market.", "Budi bought a new book at the market.", "Budi bought a new book at the market."),
    ("My house is near the school.", "My home is near school.", "My house is near school."),
    ("Sari is reading a red book.", "The sari is reading the red book.", "The sari is reading the red book."),
    ("The big dog chased the ball.", "The big dog's chasing the ball.", "The big dog is chasing the ball."),
    ("I do not like hot coffee.", "I don't like hot coffee.", "I don't like hot coffee."),
    ("They went to the beach yesterday.", "They went to the beach yesterday.", "They went to the beach yesterday."),
    ("The book was read by Dewi.", "It was read by a goddess.", "It was read by the Goddess."),
    ("Mother cooked fried rice for us.", "Mom cooked fried rice for us.", "Mom cooked fried rice for us."),
    ("Where is the nearest train station?", "Where's the nearest train station?", "Where's the nearest train station?"),
    ("My little brother likes playing football.", "My sister likes to play soccer.", "My sister likes to play soccer."),
    ("The door of the house is red.", "The door was red.", "The door was red."),
    ("Three goats are eating grass in the rice field.", "Three goats eating grass in the fields.", "Three goats eating grass in the fields."),
    ("It has been raining since the morning.", "It's been raining since morning.", "It's been raining since morning."),
    ("We study English every day.", "We learned English every day.", "We learned English every day."),
    ("Have you eaten yet?", "Have you eaten?", "Have you eaten?"),
    ("The red car belongs to my father.", "The red car belonged to my father.", "The red car belonged to my father."),
    ("Our new teacher is very friendly.", "Our new teacher is very friendly.", "Our new teacher is very friendly."),
    ("She wrote a long letter to her friend.", "He wrote a long letter to a friend.", "He wrote a long letter to a friend."),
    ("The little bird sings every morning.", "That little bird sings every morning.", "That little bird sings every morning."),
]

if __name__ == "__main__":
    import sacrebleu
    from sacrebleu.metrics import BLEU

    for nama, h, refs, n in VEKTOR_UJI:
        ours = sentence_bleu(h, refs, max_n=n)
        sb = BLEU(max_ngram_order=n, effective_order=True).sentence_score(h, refs)
        s, r, c, t = stats(h, refs, n)
        print(f"{nama:20s} ours={ours[0]:.4f} sacre={sb.score:.4f} BP={ours[1]:.4f} counts={c}/{t} len={s}/{r}")

    refs = [r for r, _, _ in KORPUS]
    for nama, kol in (("beam 6", 1), ("greedy", 2)):
        hyps = [row[kol] for row in KORPUS]
        ours = corpus_bleu(hyps, [[r] for r in refs])
        bleu = BLEU()
        res = bleu.corpus_score(hyps, [refs])          # references = daftar ALIRAN referensi
        same = sacrebleu.corpus_bleu(hyps, [refs]).score
        print(f"korpus {nama}: ours {ours[0]:.4f} | sacre {res.score:.4f} (corpus_bleu {same:.4f}) | {res}")
        if kol == 1:
            print("  signature:", bleu.get_signature())
            print("  chrF2:", sacrebleu.corpus_chrf(hyps, [refs]))
    rata = sum(sacrebleu.sentence_bleu(h, [r]).score for r, h, _ in KORPUS) / len(KORPUS)
    print(f"rata-rata sentence_bleu (beam 6) = {rata:.4f}  <- bukan BLEU korpus")
    print("per kalimat (beam 6):")
    for r, h, _ in KORPUS:
        print(f"  {sacrebleu.sentence_bleu(h, [r]).score:6.2f}  {h}  ||  {r}")
    print("tok13a:", tok13a("I don't like hot coffee, Mr. Budi's 3.5-km run."))
