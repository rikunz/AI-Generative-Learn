r"""RAG mini atas korpus Arunika: chunking, indeks BM25/dense, susun prompt bersitasi, cek dukungan.

Pemilik: M29 RAG (modules/m29-rag/) · rancangan: research/R29-rag.md §7 dan §11.
Antarmuka publik dari stub orchestrator (Fase 0B, 24 Des 2026) dipertahankan persis karena dipakai M46:
``chunk_tetap``, ``chunk_struktur``, ``IndeksRAG(chunks, embed=None).cari(query, k, mode)``, ``susun_prompt``.
Tambahan M29 (spesifikasi modul: "pemeriksa dukungan sederhana" dan "generator tiruan yang mengutip chunk"):
``doc_plain``, ``jumlah_chunk``, ``token_indeks``, ``chunks_korpus``, ``cek_dukungan``, ``generator_tiruan``,
``jalankan``.

Tingkat verifikasi: [dijalankan] lewat project/tests/test_rag.py (generator tiruan, tanpa LLM dan tanpa jaringan).
Dependensi inti hanya pustaka standar + numpy (FOUNDATION-SPEC §3.4). BM25, cosine, dan RRF diambil dari
retrieval.py milik M28 (rumus tidak diduplikasi di sini). Catatan: BM25 kursus di retrieval.py adalah varian
Lucene dengan token TXT.words (huruf kecil, minimal 2 karakter), sedangkan lab M29 mengikuti resep pengukuran R29
(faktor k1+1 dan token satu huruf ikut dihitung). Skala skornya berbeda (Lucene = 0,4 x Robertson pada k1 1,5);
pada korpus Arunika chunk teratas kedua resep sama untuk 44/44 pertanyaan terjawab (modules/m29-rag/code/README.md).

Semua fungsi teks di bawah identik dengan versi JavaScript di modules/m29-rag/labs.js (R29 §7):
docPlain, tokBM25, chunkTetap, chunkStruktur, pemeriksa dukungan.
"""
from __future__ import annotations

import math
import re
from typing import Callable

# ---------------------------------------------------------------------------
# Teks dan token
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[0-9a-zà-ÿ]+")      # tokBM25 R29: huruf kecil, angka, huruf Latin-1; satu huruf ikut
_CITE_RE = re.compile(r"\s*\[([A-Z]\d\d-\d\d)\]")  # sitasi berbentuk [D09-00]
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")           # 20.000, 08.00, 2027
_SPLIT_RE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z])")  # batas kalimat: tanda akhir lalu huruf kapital
_ABSTAIN_RE = re.compile(r"tidak (ada|disebut) di dokumen|dokumen tidak menyebut", re.IGNORECASE)

# Kata fungsi yang dibuang dari "token isi". "tidak" sengaja TIDAK dibuang: negasi bermakna.
STOP = frozenset(
    "yang dan di ke dari untuk dengan pada adalah itu ini atau juga bila oleh dalam secara akan sebagai para setiap".split()
)


def _tok(s: str) -> list[str]:
    return _TOKEN_RE.findall(s.lower())


def _konten(s: str) -> list[str]:
    """Token isi: token BM25 tanpa kata fungsi (duplikat dipertahankan)."""
    return [t for t in _tok(s) if t not in STOP]


def _angka(s: str) -> set[str]:
    """Himpunan angka dengan titik/koma dibuang: '20.000' -> '20000', '16.00' -> '1600' (keterbatasan disengaja)."""
    return {n.replace(".", "").replace(",", "") for n in _NUM_RE.findall(s)}


def doc_plain(teks: str) -> str:
    """Teks dokumen tanpa tanda '#' di awal baris, baris tak kosong digabung dengan satu spasi (R29 docPlain)."""
    lines = [re.sub(r"^#+\s*", "", ln) for ln in teks.strip().split("\n")]
    return re.sub(r"\s+", " ", " ".join(ln for ln in lines if ln.strip())).strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def jumlah_chunk(D: int, c: int, o: int) -> int:
    """N = 1 + ceil((D - c)/(c - o)) untuk D > c, dan 1 untuk D <= c (satu dokumen, jendela geser)."""
    if c <= 0 or not 0 <= o < c:
        raise ValueError("syarat: c > 0 dan 0 <= o < c")
    return 1 if D <= c else 1 + math.ceil((D - c) / (c - o))


def token_indeks(D: int, c: int, o: int) -> int:
    """T = D + (N - 1)*o: total token yang di-embed/di-indeks (tumpang-tindih dihitung dua kali)."""
    return D if D <= c else D + (jumlah_chunk(D, c, o) - 1) * o


def chunk_tetap(teks: str, c: int, o: int) -> list[str]:
    """Jendela geser c kata dengan tumpang-tindih o kata atas doc_plain(teks); chunk terakhir boleh lebih pendek."""
    if c <= 0 or not 0 <= o < c:
        raise ValueError("syarat: c > 0 dan 0 <= o < c")
    w = doc_plain(teks).split()
    out: list[str] = []
    s = 0
    while True:
        out.append(" ".join(w[s:s + c]))
        if s + c >= len(w):
            break
        s += c - o
    return out


def _bagian(teks: str) -> tuple[str, list[tuple[str | None, list[str]]]]:
    """Pecah dokumen ber-heading: judul H1 dan daftar (judul bagian '## ', [paragraf])."""
    lines = teks.strip().split("\n")
    judul = re.sub(r"^#+\s*", "", lines[0]).strip()
    secs: list[tuple[str | None, list[str]]] = []
    head: str | None = None
    pars: list[str] = []
    for ln in lines[1:]:
        if ln.startswith("## "):
            if head is not None or pars:
                secs.append((head, pars))
            head, pars = ln[3:].strip(), []
        elif ln.strip():
            pars.append(ln.strip())
    secs.append((head, pars))
    return judul, secs


def _chunk_struktur_rinci(teks: str, c: int) -> tuple[str, list[tuple[str, str]]]:
    """Seperti chunk_struktur, tetapi mengembalikan (judul H1, [(judul bagian, isi)]) untuk metadata chunk."""
    judul, secs = _bagian(teks)
    out: list[tuple[str, str]] = []
    for head, pars in secs:
        hw = head.split() if head else []
        room = max(c - len(hw), 8)              # judul bagian ikut memakan jatah c kata
        cur: list[str] = []
        for p in pars:
            pw = p.split()
            if len(pw) > room:                   # paragraf terlalu panjang: pecah jendela tetap tanpa tumpang-tindih
                if cur:
                    out.append((" ".join(hw), " ".join(cur)))
                cur = []
                for s in range(0, len(pw), room):
                    out.append((" ".join(hw), " ".join(pw[s:s + room])))
                continue
            if len(cur) + len(pw) > room:        # paragraf utuh tidak muat: simpan chunk berjalan, mulai baru
                if cur:
                    out.append((" ".join(hw), " ".join(cur)))
                cur = []
            cur = cur + pw
        if cur:
            out.append((" ".join(hw), " ".join(cur)))
    return judul, out


def chunk_struktur(teks: str, c: int, judul: bool = False) -> list[str]:
    """Chunk mengikuti struktur: per bagian '## ', paragraf utuh dikemas selama muat dalam c kata.

    Setiap chunk = judul bagian + isi. judul=True menambahkan '<judul dokumen> | ' di depan (versi murah dari
    contextual retrieval). Pada korpus Arunika, c = 64 dan judul=True memberi 46 chunk acuan (R29 §3A).
    """
    h1, parts = _chunk_struktur_rinci(teks, c)
    out = [(f"{head} {isi}" if head else isi) for head, isi in parts]
    return [f"{h1} | {ch}" for ch in out] if judul else out


def chunks_korpus(dokumen: list[dict], c: int = 64, judul: bool = True) -> list[dict]:
    """Bangun daftar chunk berlabel dari dokumen {'id', 'tanggal', 'teks'}: id '<doc>-<nomor 2 digit>'.

    Field: id, doc, tanggal, judul (H1), bagian, isi (tanpa judul/bagian), text (teks yang di-indeks).
    """
    out: list[dict] = []
    for d in dokumen:
        h1, parts = _chunk_struktur_rinci(d["teks"], c)
        for i, (head, isi) in enumerate(parts):
            body = f"{head} {isi}" if head else isi
            out.append({
                "id": f"{d['id']}-{i:02d}", "doc": d["id"], "tanggal": d.get("tanggal"),
                "judul": h1, "bagian": head, "isi": isi,
                "text": f"{h1} | {body}" if judul else body,
            })
    return out


# ---------------------------------------------------------------------------
# Indeks: BM25 (retrieval.py, M28), dense (embed opsional), hybrid (RRF)
# ---------------------------------------------------------------------------
def _rrf_ids(res) -> list:
    """retrieval.rrf mengembalikan list; elemennya bisa id, (id, skor), atau {'id': ...}. Ambil id-nya saja."""
    ids = []
    for e in res:
        if isinstance(e, dict):
            ids.append(e.get("id"))
        elif isinstance(e, (tuple, list)):
            ids.append(e[0])
        else:
            ids.append(e)
    return ids


class IndeksRAG:
    """Indeks RAG mini atas daftar chunk berlabel.

    chunks: list dict minimal {'id', 'text'} (field lain seperti 'doc', 'tanggal' dibawa ke hasil).
    embed:  opsional, fungsi list[str] -> array (n, d) ber-norma 1. Tanpa embed hanya mode 'bm25' yang tersedia.
    """

    def __init__(self, chunks: list[dict], embed=None):
        from . import retrieval  # impor lambat: retrieval.py milik M28
        if not chunks:
            raise ValueError("chunks kosong")
        self._r = retrieval
        self.chunks = [dict(ch) for ch in chunks]
        self.ids = [ch["id"] for ch in self.chunks]
        self.bm25 = retrieval.BM25([ch["text"] for ch in self.chunks])
        self.embed: Callable | None = embed
        self.E = None
        if embed is not None:
            import numpy as np
            self.E = np.asarray(embed([ch["text"] for ch in self.chunks]), dtype=np.float32)

    def _urut_bm25(self, query: str) -> list[tuple[int, float]]:
        return [(int(i), float(s)) for i, s in self.bm25.search(query, k=len(self.chunks))]

    def _urut_dense(self, query: str) -> list[tuple[int, float]]:
        if self.E is None:
            raise ValueError("mode dense/hybrid butuh argumen embed saat membuat IndeksRAG")
        import numpy as np
        q = np.asarray(self.embed([query]), dtype=np.float32)
        idx, skor = self._r.cosine_search(q, self.E, k=len(self.chunks))
        return [(int(i), float(s)) for i, s in zip(idx[0], skor[0])]

    def cari(self, query: str, k: int = 3, mode: str = "bm25") -> list[dict]:
        """k chunk teratas: list dict chunk + 'skor' dan 'peringkat' (mulai 1). mode: 'bm25' | 'dense' | 'hybrid'."""
        if mode == "bm25":
            urut = self._urut_bm25(query)
        elif mode == "dense":
            urut = self._urut_dense(query)
        elif mode == "hybrid":
            a = [self.ids[i] for i, _ in self._urut_bm25(query)]
            b = [self.ids[i] for i, _ in self._urut_dense(query)]
            # rrf_scores (tambahan M28) membawa skor; rrf di antarmuka stub hanya mengembalikan urutan id
            fuse = getattr(self._r, "rrf_scores", None) or self._r.rrf
            res = fuse([a, b], k=60)
            skor = [e[1] if isinstance(e, (tuple, list)) and len(e) > 1 else (e.get("score") if isinstance(e, dict) else None)
                    for e in res]
            pos = {cid: n for n, cid in enumerate(self.ids)}
            urut = [(pos[cid], s) for cid, s in zip(_rrf_ids(res), skor)]
        else:
            raise ValueError("mode harus 'bm25', 'dense', atau 'hybrid'")
        return [dict(self.chunks[i], skor=s, peringkat=n + 1) for n, (i, s) in enumerate(urut[:k])]


# ---------------------------------------------------------------------------
# Prompt bersumber
# ---------------------------------------------------------------------------
INSTRUKSI = (
    "Jawab hanya berdasarkan sumber. Akhiri setiap kalimat dengan ID sumber dalam kurung siku.\n"
    "Bila sumber bertentangan, pakai sumber dengan tanggal terbaru dan sebutkan perubahannya.\n"
    'Bila jawabannya tidak ada di sumber, jawab: "Tidak ada di dokumen."'
)


def susun_prompt(pertanyaan: str, chunks: list[dict], tanggal: bool = True) -> str:
    """Template R29 §2.6: instruksi (sitasi, konflik versi, abstain) + sumber ber-ID stabil + pertanyaan.

    ID chunk dipakai apa adanya (bukan nomor urut di prompt) supaya sitasi bisa dicek ulang. tanggal=True
    menaruh tanggal dokumen di depan tiap sumber agar model bisa memilih versi terbaru.
    """
    baris = ["[instruksi] " + INSTRUKSI, "[sumber]"]
    for ch in chunks:
        tgl = f"({ch['tanggal']}) " if tanggal and ch.get("tanggal") else ""
        baris.append(f"[{ch['id']}] {tgl}{ch['text']}")
    baris.append("[pertanyaan] " + pertanyaan)
    return "\n".join(baris)


# ---------------------------------------------------------------------------
# Pemeriksa dukungan sederhana (R29 §7.4; identik dengan lab-cek-dukungan)
# ---------------------------------------------------------------------------
def pecah_kalimat(jawaban: str) -> list[str]:
    return [p for p in _SPLIT_RE.split(jawaban.strip()) if p]


def cek_dukungan(jawaban: str, chunks: dict[str, str], theta: float = 0.6, konteks: list[str] | None = None) -> list[dict]:
    """Label per kalimat: 'didukung' | 'angka tidak cocok' | 'tidak didukung' | 'sitasi tidak valid' | 'abstain'.

    chunks:  {id chunk: teks} yang boleh dirujuk; sitasi ke id di luar kamus ini -> 'sitasi tidak valid'.
    konteks: id chunk yang ada di prompt; dipakai untuk kalimat tanpa sitasi (default: semua kunci chunks).
             Sitasi valid yang menunjuk chunk di luar konteks tetap diperiksa, dengan di_konteks=False.
    Aturan: recall konten = fraksi token isi kalimat yang muncul di chunk; 'didukung' bila recall >= theta dan semua
    angka kalimat ada di chunk. Chunk terbaik dipilih menurut label (didukung lebih dulu), lalu recall tertinggi.
    Kalimat abstain ('tidak ada di dokumen', 'dokumen tidak menyebut') tidak diperiksa.
    """
    konteks = list(chunks) if konteks is None else list(konteks)
    hasil = []
    for kal in pecah_kalimat(jawaban):
        sitasi = _CITE_RE.findall(kal)
        bersih = _CITE_RE.sub("", kal).strip()
        row = {"kalimat": kal, "sitasi": sitasi, "chunk": None, "recall_konten": 0.0,
               "angka_kalimat": sorted(_angka(bersih)), "angka_cocok": False, "label": "tidak didukung",
               "di_konteks": all(cid in konteks for cid in sitasi)}  # False: sitasi menunjuk chunk di luar prompt
        if _ABSTAIN_RE.search(bersih):
            row.update(label="abstain")
            hasil.append(row)
            continue
        kandidat = sitasi or konteks
        valid = [cid for cid in kandidat if cid in chunks]
        if sitasi and not valid:
            row.update(label="sitasi tidak valid")
            hasil.append(row)
            continue
        kt = _konten(bersih)
        na = _angka(bersih)
        best = None
        for cid in valid:
            ct = set(_konten(chunks[cid]))
            rec = sum(t in ct for t in kt) / len(kt) if kt else 0.0
            ok = na <= _angka(chunks[cid])
            lab = "didukung" if (rec >= theta and ok) else ("angka tidak cocok" if not ok else "tidak didukung")
            cand = {"chunk": cid, "recall_konten": round(rec, 4), "angka_cocok": ok, "label": lab}
            if best is None or ((cand["label"] == "didukung"), cand["recall_konten"]) > ((best["label"] == "didukung"), best["recall_konten"]):
                best = cand
        if best:
            row.update(best)
        hasil.append(row)
    return hasil


# ---------------------------------------------------------------------------
# Generator tiruan (bukan LLM) dan pipeline lengkap
# ---------------------------------------------------------------------------
_TANYA = frozenset("apa apakah berapa bagaimana kapan siapa mengapa kenapa bisakah bolehkah saya".split())


def generator_tiruan(pertanyaan: str, chunks: list[dict], ambang: float = 0.5) -> str:
    """Bukan LLM: pilih kalimat chunk dengan tumpang-tindih token isi terbesar lalu tambahkan sitasi [ID].

    Bila tumpang-tindih (fraksi token isi pertanyaan yang muncul di kalimat) < ambang, jawab 'Tidak ada di dokumen.'.
    Deterministik (seri -> chunk dan kalimat yang lebih dulu), untuk smoke test pipeline tanpa model.
    """
    q = [t for t in _konten(pertanyaan) if t not in _TANYA]
    if not q:
        return "Tidak ada di dokumen."
    terbaik, skor = None, -1.0
    for ch in chunks:
        isi = ch.get("isi") or ch["text"].split(" | ", 1)[-1]
        for kal in pecah_kalimat(isi):
            ks = set(_konten(kal))
            s = sum(t in ks for t in q) / len(q)
            if s > skor:
                terbaik, skor = (kal, ch["id"]), s
    if terbaik is None or skor < ambang:
        return "Tidak ada di dokumen."
    kal, cid = terbaik
    return f"{kal.rstrip('.')} [{cid}]."


def jalankan(pertanyaan: str, indeks: IndeksRAG, k: int = 3, mode: str = "bm25") -> dict:
    """Pipeline ujung ke ujung: cari -> susun prompt -> generator tiruan -> cek dukungan."""
    konteks = indeks.cari(pertanyaan, k=k, mode=mode)
    prompt = susun_prompt(pertanyaan, konteks)
    jawaban = generator_tiruan(pertanyaan, konteks)
    peta = {ch["id"]: ch["text"] for ch in konteks}
    return {"konteks": [ch["id"] for ch in konteks], "prompt": prompt, "jawaban": jawaban,
            "cek": cek_dukungan(jawaban, peta, konteks=list(peta))}
