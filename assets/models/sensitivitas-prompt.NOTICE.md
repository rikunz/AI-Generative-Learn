# sensitivitas-prompt — NOTICE

**Isi.** Rekaman hasil inferensi CPU (praterhitung) untuk `lab-sensitivitas-prompt` di `modules/m27-prompting-konteks/`:
121 varian prompt few-shot × 48 ulasan uji, per varian jumlah jawaban benar, proporsi prediksi "positif", massa peluang dua
label, dan string benar/salah per item. Juga teks 8 contoh demonstrasi, 48 ulasan uji, dan 5 templat format.

**Model.** `Qwen/Qwen2.5-0.5B` (base), revisi `060db6499f32faf8b98477b0a26969ef7d8b9987`, lisensi **Apache-2.0**
(https://huggingface.co/Qwen/Qwen2.5-0.5B). Bobot tidak dikirim bersama kursus; aset hanya berisi skor hasil inferensi.

**Data teks.** Ulasan dan contoh ditulis sendiri oleh agent riset M27 (24 Des 2026), tidak diambil dari sumber mana pun,
bebas dipakai kursus.

**Cara mengukur.** Skrip `modules/m27-prompting-konteks/code/sensitivitas_cpu.py` (draf asli riset:
`.work/scratch/riset-M27/code/sensitivitas_cpu.py`), torch 2.16.0+cpu, transformers 5.27.1, 4 thread, bobot bf16 dengan
hitungan fp32, deterministik (tanpa sampling). Skor = argmax log-peluang token pertama label (`Ġposit` untuk " positif",
`Ġneg` untuk " negatif") di posisi terakhir query. Variasi: 4 format × 24 urutan dari himpunan contoh yang sama {0, 1, 4, 5};
zero-shot berinstruksi 5 format; jumlah contoh k = 1, 2, 8 pada format F1 (seed 27). Diukur agent riset di mesin kursus
(i7-12700H, tanpa GPU) pada 24 Des 2026; 8 varian diukur ulang builder pada 25 Des 2026 dengan `--verify` dan identik
(lihat `modules/m27-prompting-konteks/code/README.md`).

**Cara membuat aset.** `python modules/m27-prompting-konteks/code/buat_aset.py` membaca bagian `sensitivitas_prompt` dari
`research/data/R27-prompting-konteks.json` dan menulis `assets/models/sensitivitas-prompt.js` (± 17 kB). Perubahan: varian
dikemas sebagai larik ringkas (urutan kolom di `kunci_varian`); nilai tidak diubah.

**Batas.** Satu model kecil (0,5B, base), satu tugas biner yang mudah, 48 item, deterministik. Hasil tidak boleh
digeneralisasi ke model frontier. Mengulang di mesin lain bisa berbeda di digit akhir karena urutan operasi floating point.
