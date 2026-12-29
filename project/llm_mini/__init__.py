"""llm_mini — proyek benang merah kursus Generative AI Engineering.

Paket kecil yang dibangun bertahap oleh modul-modul kursus: tokenizer, model GPT, training, SFT, LoRA,
DPO/GRPO, decoding, RAG, kuantisasi, serving, evaluasi, dan interpretability. Peta berkas → modul
pemilik ada di project/README.md dan _swarm/OWNERSHIP.md.

Aturan kursus: kode training ditulis lengkap dan dijelaskan, tetapi yang dijalankan hanya smoke test
≤ 60 detik pada konfigurasi mainan (lihat _swarm/CURRICULUM.md §5).

Fase 0B (24 Des 2026) hanya memasang rng.py dan bahasa_mini.py; berkas lain ditulis builder modul pemiliknya.
"""

__version__ = "0.1.0"
