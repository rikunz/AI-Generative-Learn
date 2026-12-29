---
name: jawab-dunia-mini
description: Menjawab pertanyaan tentang dunia Bahasa Mini (hewan peliharaan, warna hewan, tempat tinggal enam tokoh) dengan memanggil tool cari_fakta, lalu menulis jawaban dalam format kalimat Bahasa Mini. Pakai bila pengguna bertanya "hewan X apa", "X tinggal di mana", atau "hewan X berwarna apa".
license: MIT
metadata:
  kursus: generative-ai-engineering
  modul: m31
  versi: "1.0"
---

# Menjawab pertanyaan dunia Bahasa Mini

## Kapan dipakai
Pertanyaan tentang fakta dunia: hewan peliharaan, warna hewan, atau tempat tinggal seseorang.

## Langkah
1. Ambil nama (huruf kecil) dan atribut (`hewan`, `warna`, atau `tempat`) dari pertanyaan.
2. Panggil tool `cari_fakta` dengan argumen `{"nama": ..., "atribut": ...}`. Jangan menebak dari ingatan.
3. Bila hasil tool berstatus error (nama tidak ada di tabel), jawab bahwa datanya tidak ada. Jangan mengarang.
4. Tulis jawaban dengan pola di bawah, lalu periksa dengan `scripts/cek_jawaban.py`.

## Pola jawaban
- hewan: `hewan <nama> adalah <hewan> .`
- tempat: `<nama> tinggal di <tempat> .`
- warna: `<hewan> <nama> berwarna <warna> .` (butuh dua panggilan: hewan dulu, lalu warna)

## Rujukan
Tabel lengkap dan asal-usulnya ada di [references/dunia.md](references/dunia.md). Baca hanya bila perlu memeriksa silang.
