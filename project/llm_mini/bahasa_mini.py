"""Bahasa Mini v1 — bahasa buatan kecil berbahasa Indonesia dengan distribusi yang diketahui persis.

Spesifikasi normatif: _swarm/FOUNDATION-SPEC.md §4 (parameter diadopsi dari riset R03 §3B dan
format percakapan dari R22 §7.3). Kembar JavaScript: TXT.mini di assets/js/lib/txt.js; korpus
dengan seed yang sama harus identik per token.

Ditulis orchestrator pada Fase 0B (24 Des 2026) dari implementasi acuan R03. Modul lain memakainya,
tidak mengubahnya; perubahan leksikon, templat, atau bobot menaikkan VERSION.

    from llm_mini.bahasa_mini import corpus, next_dist, encode
    kalimat = corpus(3, seed=1)              # [['budi', 'makan', 'roti', '.'], ...]
    next_dist(['budi', 'makan'])             # dict token -> peluang eksak
    entropy_rate()                           # {'nats': 1.071977..., 'bits': ...}
"""
from __future__ import annotations

import math
from functools import lru_cache

from .rng import Rng

VERSION = "v1"

NAMA_DUNIA = ["budi", "sari", "made", "ucok", "dewi", "agus"]
NAMA = NAMA_DUNIA + ["rina", "joko"]  # rina dan joko tanpa baris di tabel dunia (uji halusinasi M30)
HEWAN = ["kucing", "anjing", "ayam", "burung", "ikan", "kambing"]
BENDA = ["buku", "bola", "kursi", "meja", "pintu", "kunci", "sepeda", "payung"]
MAKANAN = ["nasi", "roti", "pisang", "sate", "ikan"]  # "ikan" sengaja bermakna ganda
TEMPAT = ["pasar", "sekolah", "dapur", "taman", "rumah", "sawah"]
SIFAT = ["besar", "kecil", "merah", "hitam", "putih", "tua", "baru"]
WARNA = ["merah", "hitam", "putih"]
ANGKA = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
VT = ["makan", "membaca", "membeli", "mengejar", "membuka", "melihat"]
VI = ["tidur", "lari", "duduk", "pergi"]
SUARA = {"kucing": "mengeong", "anjing": "menggonggong", "ayam": "berkokok", "burung": "berkicau", "kambing": "mengembik"}
FUNGSI = ["yang", "itu", "di", "ke", "dan", "sangat", "tidak", "dia", "lalu", "karena", "adalah", "berwarna",
          "tinggal", "hewan", "tambah", "sama", "dengan", "siapa", "apa", "mana"]

_words: list[str] = []
for _grp in (NAMA, HEWAN, BENDA, MAKANAN, TEMPAT, SIFAT, ANGKA, VT, VI, list(SUARA.values()), FUNGSI):
    for _w in _grp:
        if _w not in _words:
            _words.append(_w)
VOCAB = ["<s>", "</s>", ".", "?"] + _words          # 88 token
CHAT_TOKENS = ["<|user|>", "<|asisten|>", "<|akhir|>"]  # 88, 89, 90 (format percakapan v1)
VOCAB_CHAT = VOCAB + CHAT_TOKENS                    # 91 token
STOI = {t: i for i, t in enumerate(VOCAB_CHAT)}
BOS, EOS = 0, 1

OBJ = {"makan": MAKANAN, "membaca": ["buku"], "membeli": BENDA + MAKANAN, "mengejar": HEWAN + ["bola"],
       "membuka": ["pintu"], "melihat": HEWAN + BENDA + MAKANAN}
COCOK = {"buku": ["membaca", "melihat"], "pintu": ["membuka", "melihat"], "bola": ["mengejar", "melihat"]}
PP = {"pergi": (["ke"], [1.0]), "tidur": (["di", None], [0.6, 0.4]), "duduk": (["di", None], [0.6, 0.4]),
      "lari": (["di", "ke", None], [0.3, 0.3, 0.4])}
PAIRS = [(a, b) for a in range(10) for b in range(10) if a + b <= 9]  # 55 pasangan
TPL_W = [0.28, 0.17, 0.15, 0.15, 0.15, 0.10]
P_SIFAT, P_ITU, P_LOC = 0.3, 0.2, 0.3
WORLD_SEED = 1948
ENTROPY_RATE_NATS = 1.071977  # nilai eksak v1 (R03 §3B); diuji ulang oleh entropy_rate()


def make_world(seed: int = WORLD_SEED) -> dict:
    r = Rng(seed)
    return {n: {"hewan": HEWAN[r.int(0, 5)], "warna": WARNA[r.int(0, 2)], "tempat": TEMPAT[r.int(0, 5)]}
            for n in NAMA_DUNIA}


WORLD = make_world()


# ---- program generatif tunggal: dipakai sampler (acak) dan enumerator (semua jalur)
def _fn(ch, entries, allow_itu=True):
    t = [ch.choice(entries)]
    if ch.bern(P_SIFAT):
        t.append(ch.choice(SIFAT))
    if allow_itu and ch.bern(P_ITU):
        t.append("itu")
    return t


def _subj_nh(ch):
    e = ch.choice(NAMA + HEWAN)
    if e in NAMA:
        return [e]
    t = [e]
    if ch.bern(P_SIFAT):
        t.append(ch.choice(SIFAT))
    if ch.bern(P_ITU):
        t.append("itu")
    return t


def _t1(ch):
    v = ch.choice(VT)
    subj = _subj_nh(ch) if v == "mengejar" else [ch.choice(NAMA)]
    obj = _fn(ch, OBJ[v])
    loc = ["di", ch.choice(TEMPAT)] if ch.bern(P_LOC) else []
    return subj + [v] + obj + loc + ["."]


def _t2(ch):
    subj = _subj_nh(ch)
    v = ch.choice(VI)
    opts, ws = PP[v]
    prep = ch.choice(opts, ws)
    loc = [prep, ch.choice(TEMPAT)] if prep else []
    return subj + [v] + loc + ["."]


def _t3(ch):
    h = ch.choice(list(SUARA))
    v = ch.choice(["makan", "mengejar", "melihat"])
    return [h, "yang", v] + _fn(ch, OBJ[v], allow_itu=False) + ["itu", SUARA[h], "."]


def _t4(ch):
    n = ch.choice(NAMA)
    b = ch.choice(BENDA)
    v = ch.choice(COCOK.get(b, ["melihat"]))
    return [n, "membeli", b, ".", "dia", v, b, "itu", "."]


def _t5(ch):
    f = ch.choice([1, 2, 3])
    n = ch.choice(NAMA_DUNIA)
    w = WORLD[n]
    if f == 1:
        return ["hewan", n, "adalah", w["hewan"], "."]
    if f == 2:
        return [w["hewan"], n, "berwarna", w["warna"], "."]
    return [n, "tinggal", "di", w["tempat"], "."]


def _t6(ch):
    a, b = ch.choice(PAIRS)
    return [ANGKA[a], "tambah", ANGKA[b], "sama", "dengan", ANGKA[a + b], "."]


_TPL = [_t1, _t2, _t3, _t4, _t5, _t6]


def _sentence(ch):
    k = ch.choice(list(range(6)), TPL_W)
    ch.tpl = k + 1
    return _TPL[k](ch)


class _Sampler:
    """Satu uniform per pilihan: seragam = opts[floor(u*n)], berbobot = kumulatif (u < acc), Bernoulli = u < p."""

    def __init__(self, rng: Rng):
        self.r, self.tpl = rng, None

    def choice(self, opts, ws=None):
        u = self.r.uniform()
        if ws is None:
            return opts[math.floor(u * len(opts))]
        acc = 0.0
        for o, w in zip(opts, ws):
            acc += w
            if u < acc:
                return o
        return opts[-1]

    def bern(self, p):
        return self.r.uniform() < p


class _Replayer:
    def __init__(self, forced):
        self.f, self.trace, self.p, self.tpl = forced, [], 1.0, None

    def choice(self, opts, ws=None):
        i, n = len(self.trace), len(opts)
        k = self.f[i] if i < len(self.f) else 0
        self.p *= (1.0 / n) if ws is None else ws[k]
        self.trace.append((n, k))
        return opts[k]

    def bern(self, p):
        return self.choice([True, False], [p, 1 - p])


def sample(rng: Rng) -> list[str]:
    """Satu kalimat (tanpa <s> dan </s>) dari rng yang diberikan."""
    return _sentence(_Sampler(rng))


def corpus(n: int, seed: int) -> list[list[str]]:
    """n kalimat dengan satu Rng(seed) bersama; identik per token dengan TXT.mini.corpus(n, seed)."""
    r = Rng(seed)
    return [_sentence(_Sampler(r)) for _ in range(n)]


@lru_cache(maxsize=1)
def language() -> tuple[dict, tuple]:
    """Semua kalimat v1 → peluang (derivasi ganda karena "ikan" dijumlahkan), dan massa per templat."""
    lang, stack, tplmass = {}, [[]], [0.0] * 6
    while stack:
        forced = stack.pop()
        ch = _Replayer(forced)
        toks = tuple(_sentence(ch))
        for d in range(len(forced), len(ch.trace)):
            for alt in range(1, ch.trace[d][0]):
                stack.append([k for _, k in ch.trace[:d]] + [alt])
        if ch.p > 0:
            lang[toks] = lang.get(toks, 0.0) + ch.p
            tplmass[ch.tpl - 1] += ch.p
    return lang, tuple(tplmass)


@lru_cache(maxsize=1)
def _prefix_mass() -> dict:
    pref: dict = {}
    for toks, p in language()[0].items():
        seq = ("<s>",) + toks + ("</s>",)
        for k in range(1, len(seq) + 1):
            pref[seq[:k]] = pref.get(seq[:k], 0.0) + p
    return pref


def next_dist(prefix) -> dict:
    """Distribusi eksak token berikutnya sesudah prefix (list token, boleh diawali '<s>'); dict token -> peluang (>0)."""
    pre = tuple(prefix)
    if not pre or pre[0] != "<s>":
        pre = ("<s>",) + pre
    pref = _prefix_mass()
    base = pref.get(pre, 0.0)
    if base == 0:
        return {}
    out = {}
    for w in VOCAB:
        m = pref.get(pre + (w,), 0.0)
        if m > 0:
            out[w] = m / base
    return out


def logprob(tokens) -> float:
    """log P(tokens) sebagai deret kejadian token (tanpa <s>; sertakan '</s>' untuk kalimat lengkap). −inf bila mustahil."""
    pre, lp = ["<s>"], 0.0
    for t in tokens:
        p = next_dist(pre).get(t, 0.0)
        if p == 0:
            return float("-inf")
        lp += math.log(p)
        pre.append(t)
    return lp


def entropy_rate() -> dict:
    """Entropy rate eksak: −Σ p ln p / Σ p(|s|+1)  (token terprediksi per kalimat = |s| + </s>)."""
    lang = language()[0]
    h = -sum(p * math.log(p) for p in lang.values())
    n_tok = sum(p * (len(s) + 1) for s, p in lang.items())
    return {"nats": h / n_tok, "bits": h / n_tok / math.log(2), "sentence_nats": h, "tokens_per_sentence": n_tok,
            "sentences": len(lang), "version": VERSION}


def encode(tokens) -> list[int]:
    return [STOI[t] for t in tokens]


def decode(ids) -> list[str]:
    return [VOCAB_CHAT[i] for i in ids]


def stream(sentences) -> list[int]:
    """Format aliran training: kalimat disambung '… </s> … </s>' TANPA <s> di dalam aliran (FOUNDATION-SPEC §4)."""
    out: list[int] = []
    for s in sentences:
        out += encode(s) + [EOS]
    return out


# ---- format percakapan v1 (R22 §7.3)
_QA_JENIS = ["A", "B", "C", "D", "E", "F"]
_QA_W = [0.20, 0.15, 0.15, 0.15, 0.15, 0.20]
_QA_VERB = ["makan", "membaca", "membeli", "membuka", "melihat"]


def _tanya_jawab(ch):
    j = ch.choice(_QA_JENIS, _QA_W)
    if j == "A":
        n = ch.choice(NAMA)
        b = ch.choice(BENDA)
        return [n, "membeli", b, ".", "siapa", "yang", "membeli", b, "?"], [n, "."]
    if j in "BCD":
        n = ch.choice(NAMA_DUNIA)
        w = WORLD[n]
        if j == "B":
            return ["hewan", n, "apa", "?"], ["hewan", n, "adalah", w["hewan"], "."]
        if j == "C":
            return [n, "tinggal", "di", "mana", "?"], [n, "tinggal", "di", w["tempat"], "."]
        return [w["hewan"], n, "berwarna", "apa", "?"], [w["hewan"], n, "berwarna", w["warna"], "."]
    if j == "E":
        a, b = ch.choice(PAIRS)
        return [ANGKA[a], "tambah", ANGKA[b], "sama", "dengan", "apa", "?"], [ANGKA[a], "tambah", ANGKA[b], "sama", "dengan", ANGKA[a + b], "."]
    v = ch.choice(_QA_VERB)
    n = ch.choice(NAMA)
    o = ch.choice(OBJ[v])
    return [n, v, o, ".", n, v, "apa", "?"], [n, v, o, "."]


def qa(n: int, seed: int) -> list[list[tuple[list[str], list[str]]]]:
    """n percakapan; tiap percakapan 1 pasang (atau 2 bila u < 0,3) (pertanyaan, jawaban)."""
    r = Rng(seed)
    ch = _Sampler(r)
    out = []
    for _ in range(n):
        k = 2 if r.uniform() < 0.3 else 1
        out.append([_tanya_jawab(ch) for _ in range(k)])
    return out


def render_chat(conv) -> tuple[list[int], list[int]]:
    """(ids, mask): mask 1 pada kata jawaban dan <|akhir|>, 0 pada <|user|>, pertanyaan, <|asisten|>."""
    ids, mask = [], []
    for q, a in conv:
        part = ["<|user|>"] + q + ["<|asisten|>"]
        ids += encode(part)
        mask += [0] * len(part)
        ids += encode(a + ["<|akhir|>"])
        mask += [1] * (len(a) + 1)
    return ids, mask
