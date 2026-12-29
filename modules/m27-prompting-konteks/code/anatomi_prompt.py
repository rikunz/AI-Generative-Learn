"""Menyusun satu prompt terstruktur (peran, tugas, dokumen bertag, contoh, pertanyaan) dan menghitung token tiap bagian.

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] (tiktoken 0.14.0, encoding o200k_base).
o200k_base dipakai sebagai tokenizer contoh karena terbuka dan tersedia offline; tokenizer Claude dan Gemini tidak
dipublikasikan, jadi jumlah token di vendor lain akan sedikit berbeda.

Jalankan:  python code/anatomi_prompt.py   (di Windows: set PYTHONIOENCODING=utf-8)
"""
import tiktoken

enc = tiktoken.get_encoding("o200k_base")

PERAN = "Kamu adalah asisten layanan pelanggan Toko Buku Nusantara. Jawab dalam Bahasa Indonesia yang sopan dan ringkas."
TUGAS = ("<instructions>\nJawab pertanyaan pelanggan HANYA berdasarkan dokumen kebijakan di bawah. "
         "Kutip kalimat kebijakan yang kamu pakai di dalam tag <kutipan> sebelum menjawab, karena jawaban "
         "akan diperiksa staf. Bila dokumen tidak memuat jawabannya, katakan bahwa kamu akan meneruskan ke staf.\n"
         "</instructions>")
DOKUMEN = ("<documents>\n<document index=\"1\">\n<source>kebijakan-pengembalian.md</source>\n<document_content>\n"
           "Barang dapat dikembalikan dalam 7 hari dengan struk. Buku yang sudah ditulisi tidak dapat dikembalikan. "
           "Ongkos kirim pengembalian ditanggung pembeli, kecuali barang rusak saat diterima.\n"
           "</document_content>\n</document>\n</documents>")
CONTOH = ("<examples>\n<example>\nPelanggan: Bolehkah saya menukar buku yang sampulnya sobek saat diterima?\n"
          "Asisten: <kutipan>Ongkos kirim pengembalian ditanggung pembeli, kecuali barang rusak saat diterima.</kutipan> "
          "Boleh, dan ongkos kirimnya kami tanggung.\n</example>\n</examples>")
PERTANYAAN = "Saya beli buku 10 hari lalu dan struknya masih ada. Bisa dikembalikan?"

bagian = {"peran": PERAN, "tugas": TUGAS, "dokumen": DOKUMEN, "contoh": CONTOH, "pertanyaan": PERTANYAAN}
# Urutan: bagian stabil di depan (peran, tugas, dokumen, contoh), bagian yang berubah tiap permintaan di akhir.
prompt = "\n\n".join(bagian.values())
for nama, teks in bagian.items():
    print(f"{nama:10s} {len(enc.encode(teks)):4d} token")
total = len(enc.encode(prompt))
print(f"{'total':10s} {total:4d} token (bagian digabung dengan baris kosong)")
stabil = len(enc.encode("\n\n".join([PERAN, TUGAS, DOKUMEN, CONTOH]) + "\n\n"))
print(f"awalan stabil {stabil} token = {100 * stabil / total:.1f}% prompt; hanya {total - stabil} token berubah per pertanyaan")
