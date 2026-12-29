# M10 — Self-Attention & Multi-Head Attention

```json
{
  "code": "M10",
  "slug": "self-attention",
  "title": "Self-Attention & Multi-Head Attention",
  "short": "Self-attention",
  "part": "p3",
  "level": "Menengah",
  "minutes": 195,
  "prereq": ["M07", "M09"],
  "wave": 2,
  "scope": "Scaled dot-product attention dari nol: Q, K, V, alasan pembagi akar d, causal mask, multi-head, cross-attention, kompleksitas, dan cara membaca peta attention dengan benar. Memakai bobot attention GPT-2 sungguhan.",
  "anchors": ["s-dari-rnn", "s-qkv", "s-skala", "s-mask", "s-multihead", "s-cross", "s-sifat", "s-sirkuit", "s-implementasi", "s-membaca-peta"],
  "labs": [
    { "id": "lab-qkv-kalkulator", "title": "Kalkulator Q, K, V", "kind": ["2D"] },
    { "id": "lab-attention-arcs-3d", "title": "Busur Attention GPT-2", "kind": ["3D", "aset nyata"] },
    { "id": "lab-akar-d", "title": "Mengapa Dibagi Akar d", "kind": ["2D", "simulasi"] },
    { "id": "lab-causal-mask", "title": "Causal Mask & Kebocoran Masa Depan", "kind": ["2D"] },
    { "id": "lab-multihead-subruang", "title": "Head Berbeda, Tugas Berbeda", "kind": ["2D"] },
    { "id": "lab-kompleksitas", "title": "Biaya Kuadratik Attention", "kind": ["2D", "kalkulator"] },
    { "id": "lab-attention-belajar", "title": "Attention Belajar Mencari", "kind": ["2D", "training live"] }
  ],
  "terms": ["Self-attention", "Query", "Key", "Value", "Scaled dot-product attention", "Attention weight", "Attention head", "Multi-head attention", "Causal mask", "Cross-attention", "Permutation equivariance", "QK circuit", "OV circuit", "Attention map"],
  "fns": ["torch.nn.functional.scaled_dot_product_attention", "torch.nn.MultiheadAttention", "torch.tril", "torch.Tensor.masked_fill", "bertviz.head_view", "torch.triu", "torch.Tensor.split", "torch.Tensor.contiguous", "torch.nn.attention.bias.causal_lower_right"],
  "assets": ["gpt2-attn"],
  "project": ["project/llm_mini/attention.py"],
  "videos": ["v-self-attention"]
}
```

**Pertanyaan pemandu.** Bagaimana setiap token "melihat" token lain, dan apa tepatnya yang dihitung?

Ini modul poros kursus. Targetnya: pembaca bisa menghitung satu langkah attention dengan tangan, menulisnya dalam sepuluh baris PyTorch, dan membaca peta attention model sungguhan tanpa menarik kesimpulan yang keliru.

## Tujuan belajar
1. Menjelaskan perpindahan dari attention encoder–decoder ke self-attention: setiap posisi menjadi query terhadap semua posisi.
2. Menghitung \(\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V\) dengan tangan dan menyebut shape setiap tensor, termasuk bentuk batch multi-head `(B, h, T, d_head)`.
3. Menurunkan alasan pembagi \(\sqrt{d_k}\) dari varians dot product dan menunjukkan akibatnya pada softmax dan gradien.
4. Menerapkan causal mask dan padding mask, dan menjelaskan apa yang salah bila mask terlupa.
5. Menjelaskan multi-head attention: pemecahan dimensi, proyeksi keluaran, jumlah parameter \(4d^2\) (+ bias) untuk bentuk klasik, dan contoh peran head yang terdokumentasi. Model modern tidak selalu klasik: \(h \cdot d_{\text{head}} \neq d\) dan KV head lebih sedikit (mis. Qwen3.5-0.8B 8×256 = 2.048 vs hidden 1.024); rinciannya di M17 dan M20.
6. Membedakan self-attention, cross-attention, attention dua arah (encoder), dan kausal (decoder).
7. Menyatakan sifat-sifatnya: ekuivarian terhadap permutasi, biaya \(O(T^2 d)\), panjang jalur \(O(1)\).
8. Menjelaskan attention sebagai operasi baca–tulis pada residual stream: sirkuit QK menentukan ke mana melihat, sirkuit OV menentukan apa yang disalin.
9. Mengimplementasikan attention dengan tiga cara yang hasilnya identik, lalu memakai `F.scaled_dot_product_attention`.
10. Membaca peta attention secara hati-hati.

## Outline
1. `s-dari-rnn` Dari attention di atas RNN ke self-attention. Apa yang hilang (rekurensi) dan apa yang didapat (paralel, jalur pendek).
2. `s-qkv` Query, key, value sebagai tiga proyeksi linear dari vektor yang sama. Skor, softmax, rata-rata berbobot. Contoh angka 3 token.
3. `s-skala` Pembagi \(\sqrt{d_k}\): varians, saturasi softmax, gradien.
4. `s-mask` Causal mask (segitiga bawah) dan padding mask; \(-\infty\) sebelum softmax; baris yang ter-mask penuh, yang hasilnya bergantung API (R10, torch 2.16 CPU: SDPA → 0, softmax manual → NaN, jalur cepat `nn.MultiheadAttention` → NaN), jadi halaman tidak boleh menulis "selalu NaN".
5. `s-multihead` Multi-head: bagi, hitung paralel, gabung, proyeksikan. Apa yang dikerjakan head berbeda.
6. `s-cross` Self vs cross-attention; encoder vs decoder.
7. `s-sifat` Ekuivarian permutasi, kompleksitas waktu dan memori, panjang jalur, perbandingan dengan RNN dan konvolusi (tabel dari paper asli).
8. `s-sirkuit` Sirkuit QK dan OV; attention memindahkan informasi antar posisi.
9. `s-implementasi` Dari loop ke matriks ke `F.scaled_dot_product_attention` ke `nn.MultiheadAttention`. Konvensi mask boolean vs float.
10. `s-membaca-peta` Cara membaca peta attention dan apa yang tidak boleh disimpulkan.

## Penurunan & hitungan wajib
- Bila komponen \(q\) dan \(k\) saling bebas dengan rata-rata 0 dan varians 1, maka \(\mathrm{Var}(q \cdot k) = d_k\); membagi dengan \(\sqrt{d_k}\) mengembalikan varians ke 1.
- Satu langkah attention lengkap untuk 3 token, \(d = 4\), dengan dan tanpa causal mask.
- Jumlah parameter multi-head attention dan bukti bahwa jumlahnya tidak bergantung pada jumlah head.
- Memori matriks attention untuk T = 1.024, 8.192, 131.072, 1.048.576 pada fp16.

## Lab interaktif wajib
- **`lab-qkv-kalkulator` Kalkulator Q, K, V** (2D). Matriks Q, K, V kecil yang bisa diedit (3–5 token, d = 4). Skor, skala, mask, softmax, dan keluaran ditampilkan sebagai langkah berurutan; tombol causal mask. *Yang harus disadari:* keluaran tiap token adalah campuran value token lain, dengan takaran yang ditentukan kecocokan query–key.
- **`lab-attention-arcs-3d` Busur Attention GPT-2** (3D, aset nyata). Kalimat nyata; token berjajar; busur berbobot dari layer dan head GPT-2 small yang dipilih (hasil inferensi CPU). Mode "dari token ini" dan "ke token ini"; galeri head dengan pola terkenal; tampilan 2D gaya BertViz sebagai alternatif. *Yang harus disadari:* head yang berbeda punya pola yang sangat berbeda, dan banyak di antaranya bersifat posisional.
- **`lab-akar-d` Mengapa Dibagi Akar d** (2D, simulasi). Slider \(d_k\) dari 4 sampai 1.024. Distribusi skor, entropy softmax, dan norma gradien dengan dan tanpa pembagi. *Yang harus disadari:* tanpa pembagi softmax menjadi hampir one-hot dan gradien hilang.
- **`lab-causal-mask` Causal Mask & Kebocoran Masa Depan** (2D). Matriks skor dan mask; hapus mask dan lihat model "menyontek" token berikutnya sehingga loss training turun palsu.
- **`lab-multihead-subruang` Head Berbeda, Tugas Berbeda** (2D). Attention dua head dengan bobot yang dirancang tangan pada tugas sintetis: satu head melihat token sebelumnya, satu head mencari token yang sama. Setiap angka bisa ditelusuri. *Yang harus disadari:* beberapa head memungkinkan beberapa jenis pencarian berjalan bersamaan.
- **`lab-kompleksitas` Biaya Kuadratik Attention** (2D, kalkulator). Slider T dan d: jumlah elemen matriks attention, memori, FLOPs, dibanding RNN.
- **`lab-attention-belajar` Attention Belajar Mencari** (2D, training live). Satu layer attention satu head dilatih di browser; peta attention terbentuk selama training. Tugas utama "ambil label dari kunci yang cocok" (konfigurasi A, R10). Tugas "temukan posisi yang cocok" (konfigurasi B) menjadi mode kejutan untuk `s-membaca-peta`: model mencapai akurasi 100% tanpa memperhatikan jawabannya (bobot ±0,0025). Bila mesin training Fase 0 belum mendukung, lab ini memakai rekaman run acuan yang diberi label.

## Gambar & diagram wajib
- G1 Self-attention sebagai pencarian lunak: satu query, banyak key, campuran value.
- G2 Diagram shape lengkap dari `(B, T, d)` sampai keluaran, termasuk pemecahan head.
- G3 Causal mask segitiga.
- G4 Multi-head: bagi, hitung, gabung.
- G5 Sirkuit QK dan OV.
- G6 Encoder, decoder, dan cross-attention berdampingan.
- G7 Tabel kompleksitas per layer, operasi sekuensial, dan panjang jalur maksimum.
- Video kandidat `v-self-attention`: satu langkah self-attention, angka demi angka (90–120 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`. Untuk `nn.MultiheadAttention` jelaskan `batch_first`, `need_weights`, `average_attn_weights`, arti mask boolean (True = tidak boleh dilihat), dan jebakan `is_causal`: tanpa `attn_mask`, petunjuk itu diabaikan diam-diam di jalur eval/`no_grad` dan memicu error saat training (R10). Jebakan ini lebih berbahaya daripada `batch_first`.
- Kode pendamping: `code/attention_dari_nol.py` (loop, matriks, dan SDPA harus identik dalam toleransi; dijalankan), `code/multihead.py` (modul sendiri yang keluarannya sama dengan `nn.MultiheadAttention` bila bobotnya disalin), `code/ekstrak_attention_gpt2.py` (inferensi CPU → JSON ringkas untuk lab).
- Proyek benang merah: `project/llm_mini/attention.py` (`CausalSelfAttention`), yang sejak awal menerima `n_kv_head`, `rope`, `cache`, dan `start_pos` (keputusan antarmuka FOUNDATION-SPEC §3.4), karena preset Llama di M13 membutuhkannya.

## Aset nyata & tool eksternal
- `gpt2-attn`: peta attention GPT-2 small (semua layer dan head) untuk 12–20 kalimat terkurasi, dikuantisasi 8-bit.
- Tool yang didemokan dan ditautkan: BertViz, Transformer Explainer, LLM Visualization. BertViz tidak bisa didemokan offline karena memuat pustaka dari cdnjs; halaman memakai tangkapan layar buatan sendiri plus tautan, sedangkan fungsi tampilannya digantikan lab `gpt2-attn`.

## Deliverable riset
1. Penurunan varians dan eksperimen saturasi softmax (angka untuk lab).
2. Semantik persis `F.scaled_dot_product_attention` dan `nn.MultiheadAttention` di versi terpasang: konvensi mask, `is_causal`, jalur cepat, perilaku baris ter-mask penuh. Vektor uji kesetaraan tiga implementasi.
3. Resep aset `gpt2-attn`: daftar kalimat, tokenisasi, kuantisasi, ukuran berkas; plus daftar head GPT-2 small yang perannya terdokumentasi di literatur (dengan sumber untuk tiap klaim). Jebakan yang wajib dicatat: pada `transformers` v5, `output_attentions=True` mengembalikan tuple kosong kecuali model dimuat dengan `attn_implementation="eager"` (temuan introspeksi S3 §1.3; cek ulang).
4. Bobot rancangan tangan untuk `lab-multihead-subruang`, dengan penjelasan mengapa ia bekerja.
5. Tabel kompleksitas dari Vaswani dkk. (2017) Tabel 1.
6. Status dan lisensi BertViz dan tool sejenis per Desember 2026.
7. Konfigurasi `lab-attention-belajar` yang konvergen di browser, atau rekaman run acuan.

## Paper & sumber kunci
- Vaswani dkk. (2017), *Attention Is All You Need*.
- Cheng, Dong & Lapata (2016) intra-attention; Lin dkk. (2017) self-attentive sentence embedding.
- Elhage dkk. (2021), *A Mathematical Framework for Transformer Circuits*.
- Clark dkk. (2019), *What Does BERT Look At?*; Voita dkk. (2019); Michel, Levy & Neubig (2019).
- Jain & Wallace (2019); Wiegreffe & Pinter (2019).
- Vig (2019) BertViz; Alammar, *The Illustrated Transformer*; 3Blue1Brown, video tentang attention di Transformer.

## Miskonsepsi wajib dibahas
- "Bobot attention menunjukkan token mana yang penting bagi jawaban."
- "Multi-head adalah beberapa salinan attention yang sama."
- "Self-attention sudah tahu urutan kata." Tanpa informasi posisi, ia tidak tahu.
- "Causal mask hanya dipakai saat inferensi."
- "Transformer hampir seluruhnya attention." Setidaknya dua pertiga parameter blok ada di FFN (GPT-2 66,63%; Qwen3-8B 78,3%; model 260K 72,7%).

## Batas cakupan
- Informasi posisi: M11. Blok lengkap, normalisasi, FFN: M12. FlashAttention, GQA, MLA, konteks panjang: M17.
- Metode interpretability: M41. Cross-attention pada model multimodal: M34.
