r"""Hitung token teks yang sama dengan tiga tokenizer OpenAI publik (tiktoken), lalu sesuaikan harga per token.  [dijalankan]

Pemakaian (dari root proyek), ±5–10 detik (memuat tiga berkas BPE dari cache tiktoken):
    .work\venv\Scripts\python.exe -I modules\m45-ekonomi-model\code\token_banding.py

Teks ditulis sendiri untuk kursus (bebas lisensi). Riset R45 §2.3 mengukur paragraf lain yang lebih panjang dengan
enam tokenizer (termasuk Qwen3.5, Gemma 4, DeepSeek-V4); skrip ini contoh kecil yang bisa diulang pembaca.
Tokenizer model tertutup terbaru (Claude, GPT-6, Gemini) tidak tersedia publik, jadi tidak diukur di sini.
"""
from __future__ import annotations

import sys

import tiktoken

TEKS = {
    "id": ("Tim layanan pelanggan di Jakarta menerima dua juta tiket setiap bulan. Setiap tiket dibaca model bahasa, "
           "diberi label kategori, lalu diteruskan ke petugas yang tepat. Biaya satu tiket memang kecil, tetapi tagihan "
           "bulanan bergantung pada jumlah token masukan, token keluaran, dan token penalaran yang tidak terlihat."),
    "en": ("A customer service team in Jakarta receives two million tickets every month. Each ticket is read by a "
           "language model, labeled with a category, and forwarded to the right agent. The cost of one ticket is small, "
           "but the monthly bill depends on the number of input tokens, output tokens, and invisible reasoning tokens."),
    "angka": "Tagihan 2026-12: 2.000.000 tiket × 620 token = 1.240.000.000 token; 0,10 USD/1M masukan, 0,50 USD/1M keluaran.",
}
NAMA = ("r50k_base", "cl100k_base", "o200k_base")


def main() -> None:
    print("tiktoken", tiktoken.__version__, "| karakter:", {k: len(v) for k, v in TEKS.items()})
    hitung = {n: {k: len(tiktoken.get_encoding(n).encode(v)) for k, v in TEKS.items()} for n in NAMA}
    print(f"{'tokenizer':<12} {'id':>4} {'en':>4} {'angka':>6} {'id/en':>7} {'id vs o200k':>12}")
    for n in NAMA:
        h = hitung[n]
        print(f"{n:<12} {h['id']:>4} {h['en']:>4} {h['angka']:>6} {h['id'] / h['en']:>7.3f} {h['id'] / hitung['o200k_base']['id']:>12.3f}")
    # harga per "teks setara": tarif yang sama ($1/1M token) pada tokenizer yang memecah teks lebih banyak
    x = hitung["r50k_base"]["id"] / hitung["o200k_base"]["id"] - 1
    print(f"teks Indonesia: r50k butuh {100 * x:.1f}% token lebih banyak daripada o200k → "
          f"$1,00/1M token setara ${1 + x:.3f} per 1M 'token o200k'")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
