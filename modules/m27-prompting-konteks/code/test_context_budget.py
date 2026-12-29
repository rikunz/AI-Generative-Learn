r"""Uji project/llm_mini/context_budget.py (milik M27) dengan tokenizer proyek.  [dijalankan] — selesai < 1 menit di CPU.

Jalankan dari root proyek atau folder modul:
  .work/venv/Scripts/python.exe -I modules/m27-prompting-konteks/code/test_context_budget.py        (tanpa pytest)
  .work/venv/Scripts/python.exe -m pytest -q modules/m27-prompting-konteks/code/test_context_budget.py

Tokenizer: llm_mini.tokenizer.Tokenizer (M06) dilatih di tempat pada percakapan contoh (256 + 256 merge; hitungan
pasangan, bukan training neural). Sebagai pembanding, overhead ChatML juga diukur dengan tiktoken o200k_base.
Yang diuji:
  1. budget: jumlah komponen + cadangan keluaran = used; free = window - used; over saat jendela terlampaui;
  2. truncate_history: total <= batas, pesan pinned tidak pernah dibuang, urutan dipertahankan;
  3. compact: tidak berjalan di bawah trigger; di atasnya menyisakan pinned + 1 ringkasan + keep_last pesan;
  4. chatml_overhead: overhead template sungguhan lebih besar daripada angka praktis 4 token.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".work" / "cache" / "tiktoken"))

from llm_mini.context_budget import BudgetReport, Message, budget, chatml_overhead, compact, n_tokens, truncate_history  # noqa: E402
from llm_mini.tokenizer import Tokenizer  # noqa: E402


def percakapan():
    hist = [Message("user", "Nama saya Sari, anggaran total Rp12 juta, alergi kacang.", pinned=True)]
    for t in range(1, 21):
        hist += [Message("user", f"Pertanyaan ke-{t} tentang rencana perjalanan ke Yogyakarta bersama dua anak."),
                 Message("assistant", "Baik. " + "Ini rincian jadwal kereta, hotel dekat Malioboro, dan biaya perjalanan. " * 6)]
    return hist


_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        teks = "\n".join(m.content for m in percakapan()) + "\nKamu asisten perjalanan yang ringkas dan ramah."
        _TOK = Tokenizer()
        _TOK.train(teks, vocab_size=256 + 256)              # berhenti lebih awal bila pasangan habis
    return _TOK


SKEMA_TOOL = {"name": "cari_tiket", "description": "Cari tiket kereta antarkota.",
              "input_schema": {"type": "object", "properties": {"asal": {"type": "string"}, "tujuan": {"type": "string"}}}}


def cek_budget():
    tok, hist = tokenizer(), percakapan()
    rep = budget(tok, 8192, "Kamu asisten perjalanan yang ringkas dan ramah.", [SKEMA_TOOL], hist, [], reserve_think=0, reserve_output=512)
    assert isinstance(rep, BudgetReport)
    assert rep.used == sum(rep.parts.values()) + 512 and rep.free == 8192 - rep.used
    assert rep.parts["history"] == sum(n_tokens(tok, m.content) + 4 for m in hist)
    small = budget(tok, 1024, "x", [], hist, [], reserve_output=512)
    assert small.over and small.free < 0
    return rep


def cek_truncate():
    tok, hist = tokenizer(), percakapan()
    cut = truncate_history(tok, hist, 1000)
    assert sum(n_tokens(tok, m.content) + 4 for m in cut) <= 1000
    assert cut[0] is hist[0] and cut[0].pinned
    idx = [next(i for i, x in enumerate(hist) if x is m) for m in cut]   # identitas, bukan kesamaan isi
    assert idx == sorted(idx)
    return cut


def cek_compact():
    tok, hist = tokenizer(), percakapan()
    same = compact(tok, hist, lambda ms: "tidak dipakai", trigger=10**9)
    assert same == hist
    comp = compact(tok, hist, lambda ms: f"{len(ms)} pesan lama: pengguna merencanakan perjalanan ke Yogyakarta.", trigger=1000, keep_last=4)
    assert len(comp) == 1 + 1 + 4 and comp[0] is hist[0] and comp[1].content.startswith("<ringkasan>") and comp[1].pinned
    assert comp[-4:] == hist[-4:]
    return comp


def cek_chatml_overhead():
    oh = chatml_overhead(tokenizer())
    assert oh > 4
    return oh


# pytest: fungsi uji tidak mengembalikan nilai
def test_budget(): cek_budget()
def test_truncate(): cek_truncate()
def test_compact(): cek_compact()
def test_chatml_overhead(): cek_chatml_overhead()


if __name__ == "__main__":
    t0 = time.time()
    tok, hist = tokenizer(), percakapan()
    print(f"tokenizer proyek: {len(tok)} token (256 byte + {len(tok.merges)} merge), dilatih {time.time() - t0:.1f} s")
    rep = cek_budget()
    print("anggaran:", rep.parts, "terpakai", rep.used, "sisa", rep.free, "melebihi", rep.over)
    cut = cek_truncate()
    print("potong ke 1.000 token:", len(hist), "->", len(cut), "pesan; pesan pertama (pinned) tetap:", cut[0].content[:24] + "...")
    comp = cek_compact()
    tot = lambda ms: sum(n_tokens(tok, m.content) + 4 for m in ms)
    print("compact (trigger 1.000, keep_last 4):", len(hist), "->", len(comp), "pesan; token riwayat", tot(hist), "->", tot(comp))
    oh = cek_chatml_overhead()
    print(f"overhead ChatML per pesan, tokenizer proyek: {oh:.1f} token (angka praktis: 4)")
    try:
        import tiktoken
        print(f"overhead ChatML per pesan, tiktoken o200k_base: {chatml_overhead(tiktoken.get_encoding('o200k_base')):.1f} token")
    except Exception as e:  # tiktoken tidak wajib
        print("tiktoken tidak tersedia:", e)
    print(f"semua uji lolos dalam {time.time() - t0:.1f} s")
