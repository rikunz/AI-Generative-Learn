r"""Anggaran konteks: hitung token, potong riwayat, kompaksi.

Pemilik: M27 Context engineering · rancangan: research/R27-prompting-konteks.md §4.6 dan §11.
Antarmuka publik dari stub orchestrator (Fase 0B, 24 Des 2026); isi ditulis builder M27 (26 Des 2026). Nama dan signature
publik tidak diubah karena dipakai: M29, M32, M33. Fungsi tambahan: `BudgetReport` (nilai kembali `budget`) dan
`chatml_overhead` (mengukur overhead template chat sungguhan, pengganti angka praktis 4 token per pesan).
Tingkat verifikasi: [dijalankan] dengan tokenizer proyek (llm_mini.tokenizer, M06) di
modules/m27-prompting-konteks/code/test_context_budget.py. Dependensi: hanya pustaka standar.

Persamaan anggaran satu permintaan (halaman M27, bagian "Konteks sebagai anggaran"):
    S + T_tool + H + D + R_think + O <= W
`budget` menghitung setiap suku dengan tokenizer apa pun yang punya `encode(str) -> list[int]`: tokenizer proyek,
tiktoken, atau tokenizer Hugging Face (BOS/EOS tidak ikut dihitung).

Contoh:
    >>> from llm_mini.tokenizer import Tokenizer
    >>> from llm_mini.context_budget import Message, budget, truncate_history, compact
    >>> tok = Tokenizer(); tok.train("ibu membacakan cerita. ayah memainkan musik.", vocab_size=256 + 10)
    >>> rep = budget(tok, 512, "Kamu asisten.", [], [Message("user", "Halo")], [], reserve_output=64)
    >>> rep.over
    False
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Message:
    role: str              # "system" | "user" | "assistant" | "tool"
    content: str
    pinned: bool = False   # tidak boleh dipotong atau diringkas (mis. fakta penting, ringkasan sebelumnya)


@dataclass
class BudgetReport:
    """Hasil `budget`. parts: komponen -> token; used = jumlah parts + reserve_output; free boleh negatif."""
    window: int
    parts: dict = field(default_factory=dict)
    reserve_output: int = 0
    used: int = 0
    free: int = 0
    over: bool = False

    def __post_init__(self):
        self.used = sum(self.parts.values()) + self.reserve_output
        self.free = self.window - self.used
        self.over = self.free < 0


def _encode(tok, text: str) -> list[int]:
    """encode yang tahan perbedaan antarmuka tokenizer."""
    try:
        return tok.encode(text, add_special_tokens=False)    # Hugging Face: jangan hitung BOS/EOS
    except TypeError:
        pass
    try:
        return tok.encode(text)                              # tokenizer proyek (M06), tiktoken
    except ValueError:                                       # tiktoken menolak special token di teks: hitung sebagai teks
        return tok.encode(text, disallowed_special=())


def n_tokens(tok, text: str) -> int:
    """Jumlah token `text` menurut `tok` (0 untuk teks kosong)."""
    return len(_encode(tok, text)) if text else 0


def _msg_cost(tok, m: Message, overhead_per_message: int) -> int:
    return n_tokens(tok, m.content) + overhead_per_message


def budget(tok, window, system, tools, history, documents, reserve_think=0, reserve_output=1024, overhead_per_message=4):
    """BudgetReport: parts, used, free, over.

    tools: daftar definisi tool (str JSON atau dict, dict diserialisasi dengan json.dumps).
    history: list[Message]; tiap pesan ditambah overhead_per_message token template chat.
    reserve_think / reserve_output: cadangan thinking dan jawaban, ikut memakan jendela yang sama.
    """
    tool_txt = [t if isinstance(t, str) else json.dumps(t, ensure_ascii=False) for t in (tools or [])]
    parts = {
        "system": n_tokens(tok, system or ""),
        "tools": sum(n_tokens(tok, t) for t in tool_txt),
        "history": sum(_msg_cost(tok, m, overhead_per_message) for m in (history or [])),
        "documents": sum(n_tokens(tok, d) for d in (documents or [])),
        "thinking": int(reserve_think),
    }
    return BudgetReport(window=int(window), parts=parts, reserve_output=int(reserve_output))


def truncate_history(tok, history, max_tokens, overhead_per_message=4) -> list[Message]:
    """Buang pesan tertua (FIFO), kecuali yang pinned, sampai total token riwayat <= max_tokens.

    Urutan pesan dipertahankan. Bila pesan pinned saja sudah melebihi max_tokens, semua pesan tidak-pinned dibuang dan
    hasilnya tetap di atas batas (fungsi tidak memotong di dalam pesan). Catatan agent: memotong bisa memisahkan pasangan
    tool call dan hasil tool; harness sebaiknya membuang pasangan itu bersama-sama.
    """
    cost = [_msg_cost(tok, m, overhead_per_message) for m in history]
    keep = [True] * len(history)
    total = sum(cost)
    for i, m in enumerate(history):
        if total <= max_tokens:
            break
        if not m.pinned:
            keep[i] = False
            total -= cost[i]
    return [m for m, k in zip(history, keep) if k]


def compact(tok, history, summarize, trigger, keep_last=4, overhead_per_message=4) -> list[Message]:
    """Bila riwayat > trigger token: semua pesan lama kecuali keep_last terakhir (dan pesan pinned) diganti satu pesan
    ringkasan dari summarize(pesan_lama_tidak_pinned) -> str. Di bawah trigger, riwayat dikembalikan apa adanya.

    Ringkasan ditandai pinned=True agar compaction berikutnya tidak meringkas ulang ringkasan sebelumnya.
    Setiap compaction mengubah awalan prompt, jadi cache sesudah titik ini harus ditulis ulang.
    """
    total = sum(_msg_cost(tok, m, overhead_per_message) for m in history)
    if total <= trigger or len(history) <= keep_last:
        return list(history)
    old, recent = history[:-keep_last], history[-keep_last:]
    pinned = [m for m in old if m.pinned]
    to_sum = [m for m in old if not m.pinned]
    if not to_sum:
        return list(history)
    summary = Message("user", "<ringkasan>\n" + summarize(to_sum) + "\n</ringkasan>", pinned=True)
    return pinned + [summary] + list(recent)


def chatml_overhead(tok, samples=("Halo.", "Berapa ongkos kirim ke Medan?", "Baik, saya cek dulu.")) -> float:
    """Rata-rata token template per pesan pada format ChatML (replika template SmolLM2, llm_mini.chat_template, M22).

    Mengukur selisih token render dengan dan tanpa satu pesan, dikurangi token isi pesan. Hasilnya bergantung tokenizer:
    tokenizer yang punya <|im_start|> sebagai special token memberi overhead jauh lebih kecil daripada yang memecahnya.
    """
    from .chat_template import render_chatml
    base = [{"role": "system", "content": "x"}]
    diffs = []
    for i, txt in enumerate(samples):
        m = {"role": "user" if i % 2 == 0 else "assistant", "content": txt}
        diffs.append(n_tokens(tok, render_chatml(base + [m])) - n_tokens(tok, render_chatml(base)) - n_tokens(tok, txt))
    return sum(diffs) / len(diffs)
