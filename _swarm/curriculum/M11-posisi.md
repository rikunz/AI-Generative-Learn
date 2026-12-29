# M11 — Informasi Posisi: Sinusoidal sampai RoPE

```json
{
  "code": "M11",
  "slug": "posisi",
  "title": "Informasi Posisi: Sinusoidal sampai RoPE",
  "short": "Informasi posisi & RoPE",
  "part": "p3",
  "level": "Menengah–lanjut",
  "minutes": 150,
  "prereq": ["M10"],
  "wave": 2,
  "scope": "Mengapa attention buta urutan dan bagaimana posisi disuntikkan: sinusoidal, embedding posisi terlatih, bias relatif, ALiBi, dan RoPE (diturunkan penuh), serta ekstrapolasi ke konteks yang lebih panjang dari data training.",
  "anchors": ["s-buta-urutan", "s-sinusoidal", "s-learned", "s-relatif", "s-rope", "s-ekstrapolasi", "s-posisi-nyata", "s-peta-skema"],
  "labs": [
    { "id": "lab-tanpa-posisi", "title": "Attention Tanpa Posisi", "kind": ["2D"] },
    { "id": "lab-sinusoidal", "title": "Gelombang Sinusoidal", "kind": ["2D"] },
    { "id": "lab-rope-3d", "title": "RoPE: Memutar Vektor", "kind": ["3D"] },
    { "id": "lab-peta-kemiripan", "title": "Peta Kemiripan Posisi", "kind": ["2D"] },
    { "id": "lab-gpt2-posisi-nyata", "title": "Embedding Posisi GPT-2 Sungguhan", "kind": ["3D", "aset nyata"] },
    { "id": "lab-ekstrapolasi", "title": "Melampaui Panjang Training", "kind": ["2D"] }
  ],
  "terms": ["Positional encoding", "Sinusoidal positional encoding", "Learned positional embedding", "Relative position bias", "RoPE", "ALiBi", "NoPE", "Position interpolation", "YaRN", "Length extrapolation"],
  "fns": ["torch.polar", "torch.view_as_complex", "torch.view_as_real", "transformers.PretrainedConfig", "safetensors.safe_open", "transformers.models.llama.modeling_llama.apply_rotary_pos_emb", "config.max_position_embeddings", "config.rope_parameters", "config.partial_rotary_factor", "config.no_rope_layers"],
  "assets": ["gpt2-wpe"],
  "project": ["project/llm_mini/rope.py"],
  "videos": ["v-rope"]
}
```

**Pertanyaan pemandu.** Attention tidak tahu urutan. Bagaimana model tahu kata mana yang lebih dulu?

## Tujuan belajar
1. Menunjukkan bahwa self-attention tanpa informasi posisi memperlakukan kalimat sebagai kantong kata.
2. Menulis rumus positional encoding sinusoidal dan menjelaskan frekuensi geometriknya serta sifat pergeserannya.
3. Menjelaskan embedding posisi terlatih (GPT-2, BERT) dan batas panjangnya.
4. Menjelaskan skema relatif: Shaw dkk., bias relatif T5, dan ALiBi.
5. **Menurunkan RoPE**: mencari fungsi sehingga dot product query dan key hanya bergantung pada selisih posisi, sampai ke rotasi pasangan dimensi; mengimplementasikannya dengan bilangan kompleks dan dengan sin/cos.
6. Menjelaskan mengapa model gagal di luar panjang training dan cara kerja position interpolation, penskalaan NTK-aware, dan YaRN.
7. Membaca skema posisi sebuah model dari berkas konfigurasinya.

## Outline
1. `s-buta-urutan` Ekuivarian permutasi: mengacak token mengacak keluaran dengan cara yang sama. Mengapa causal mask saja memberi sedikit informasi posisi (NoPE).
2. `s-sinusoidal` Sinusoidal: rumus, panjang gelombang dari \(2\pi\) sampai mendekati \(10000 \cdot 2\pi\) (kalimat pendekatan dari paper; nilai sebenarnya \(2\pi \cdot 10000^{(d-2)/d}\), untuk d = 512 sekitar 60.611), \(PE(pos + k)\) sebagai transformasi linear dari \(PE(pos)\).
3. `s-learned` Embedding posisi terlatih: tabel `wpe`, batas `max_position_embeddings`.
4. `s-relatif` Posisi relatif: Shaw dkk., bucket logaritmik T5, ALiBi.
5. `s-rope` RoPE: penurunan, matriks rotasi blok-diagonal, penerapan pada Q dan K di setiap layer, sifat (relatif, menjaga norma), dua konvensi pemasangan dimensi di implementasi populer.
6. `s-ekstrapolasi` Ekstrapolasi panjang: sudut yang belum pernah dilihat, position interpolation, NTK-aware, YaRN.
7. `s-posisi-nyata` Apa yang dipelajari model: struktur embedding posisi GPT-2 di PCA.
8. `s-peta-skema` Tabel model → skema posisi (dibaca dari konfigurasi). Praktik 2026 yang terlihat di konfigurasi model terbuka: nilai θ dari 1e4 sampai 1e9, YaRN dan LongRoPE, **NoPE pada sebagian layer** (mis. tiap layer ke-4; sumber: Yang dkk. 2025, arXiv 2501.18795, dikutip blog SmolLM3), dan **partial rotary** (hanya sebagian dimensi diputar). Gemma 4 memakai tipe `proportional` yang berbeda dari partial rotary standar: frekuensi dihitung atas seluruh head, lalu hanya 25% frekuensi tertinggi yang diputar (R11). Pratinjau posisi 2D/3D untuk gambar dan video (M34).

## Penurunan & hitungan wajib
- Bukti sifat pergeseran sinusoidal dengan identitas penjumlahan sudut.
- Penurunan RoPE untuk \(d = 2\): \(f(x, m) = x\,e^{i m\theta}\) sehingga \(\langle f(q,m), f(k,n)\rangle = \mathrm{Re}[q\,\bar{k}\,e^{i(m-n)\theta}]\); perluasan ke \(d\) dimensi dengan \(\theta_i = \text{base}^{-2i/d}\).
- Cek numerik: menggeser kedua posisi dengan jumlah yang sama tidak mengubah skor; norma vektor tetap.
- Fungsi bucket T5 dan rumus kemiringan ALiBi dengan contoh angka.

## Lab interaktif wajib
- **`lab-tanpa-posisi` Attention Tanpa Posisi** (2D). Acak urutan token: keluaran attention ikut teracak dan rata-ratanya tidak berubah. Aktifkan informasi posisi dan lihat perbedaannya. *Yang harus disadari:* "anjing menggigit orang" dan "orang menggigit anjing" tak terbedakan tanpa posisi.
- **`lab-sinusoidal` Gelombang Sinusoidal** (2D). Heatmap posisi × dimensi, kurva tiap dimensi, dan dot product antar posisi sebagai fungsi jarak.
- **`lab-rope-3d` RoPE: Memutar Vektor** (3D). Tiap pasangan dimensi digambar sebagai bidang; vektor query dan key diputar sebesar \(m\theta_i\) dan \(n\theta_i\). Sepanjang sumbu posisi, ujung vektor membentuk heliks dengan kecepatan putar berbeda per frekuensi. Readout dot product. *Yang harus disadari:* skor hanya bergantung pada selisih posisi, dan frekuensi berbeda mengukur jarak pada skala berbeda, seperti jarum jam, menit, dan detik.
- **`lab-peta-kemiripan` Peta Kemiripan Posisi** (2D). Pola skor yang murni berasal dari posisi untuk sinusoidal, embedding terlatih GPT-2, RoPE, dan ALiBi, termasuk di luar panjang training.
- **`lab-gpt2-posisi-nyata` Embedding Posisi GPT-2 Sungguhan** (3D, aset nyata). Proyeksi PCA 3D dari tabel posisi GPT-2 (1.024 posisi), diwarnai menurut posisi; cosine antar posisi. *Yang harus disadari:* model menemukan sendiri struktur halus dan periodik yang mirip rancangan sinusoidal.
- **`lab-ekstrapolasi` Melampaui Panjang Training** (2D). RoPE pada panjang 2× sampai 8× panjang training: sudut baru yang muncul per frekuensi, dan bagaimana position interpolation, NTK-aware, dan YaRN mengubah frekuensi efektif.

## Gambar & diagram wajib
- G1 Masalah kantong kata.
- G2 Tumpukan gelombang sinusoidal dengan frekuensi berbeda.
- G3 Pohon taksonomi: absolut / relatif / rotary, dan tempat penyuntikan (input, logit attention, Q/K).
- G4 Rotasi RoPE pada satu bidang 2D dan matriks blok-diagonal.
- G5 Matriks bias ALiBi.
- G6 Penskalaan frekuensi untuk ekstrapolasi.
- G7 Tabel model → skema posisi.
- Video kandidat `v-rope`: RoPE memutar vektor untuk menyandikan jarak (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`, ditambah kartu `kind: 'config'` untuk field `max_position_embeddings` dan `rope_parameters`. Di transformers 5.27.1, `rope_theta` dan `rope_scaling` digabung ke `config.rope_parameters` (`config.rope_theta` tidak ada lagi; `rope_scaling` hanya alias). Kartu `transformers.PretrainedConfig` menyebut bahwa nama kelasnya kini `PreTrainedConfig` dan `PretrainedConfig` adalah alias identik. Konvensi RoPE kode kursus: pasangan bertetangga gaya llama2.c (FOUNDATION-SPEC §3.4).
- Kode pendamping: `code/pe_sinusoidal.py` (dijalankan), `code/rope.py` (versi kompleks dan versi sin/cos harus identik; uji sifat relatif dan norma; dijalankan), `code/analisis_wpe_gpt2.py` (PCA tabel posisi GPT-2 di CPU).
- Proyek benang merah: `project/llm_mini/rope.py`.

## Aset nyata & tool eksternal
- `gpt2-wpe`: koordinat PCA 3D tabel posisi GPT-2 dan matriks cosine yang diperkecil.

## Deliverable riset
1. Penurunan RoPE lengkap mengikuti Su dkk. (2021) dengan vektor uji; perbandingan dua konvensi implementasi (pasangan berselang vs separuh-separuh) dan uji kesetaraannya.
2. Nilai `rope_theta`, `rope_scaling`, `partial_rotary_factor`, dan daftar layer tanpa posisi (`no_rope_layers` atau sejenisnya) minimal delapan model terbuka 2019–2026, dibaca dari `config.json` resmi (S2 §1 dan §3 sebagai petunjuk). `lab-rope-3d` memakai nilai θ nyata ini sebagai preset.
3. Rumus position interpolation, NTK-aware, dan YaRN dari sumber primer, dan model mana yang memakainya.
4. Fungsi bucket T5 dari source `transformers`; rumus kemiringan ALiBi dari paper.
5. Analisis tabel posisi GPT-2: varians yang dijelaskan tiga komponen utama, bentuk kurva, dan rujukan bila ada analisis terbit sebelumnya.
6. Vektor uji sinusoidal; tabel model → skema posisi dengan sumber.
7. Ringkasan bukti tentang NoPE dan generalisasi panjang.

## Paper & sumber kunci
- Vaswani dkk. (2017) bagian 3.5; Gehring dkk. (2017).
- Shaw, Uszkoreit & Vaswani (2018); Raffel dkk. (2020) T5.
- Su dkk. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
- Press, Smith & Lewis (2022) ALiBi.
- Chen dkk. (2023) position interpolation; Peng dkk. (2023) YaRN.
- Kazemnejad dkk. (2023) tentang posisi dan generalisasi panjang; Haviv dkk. (2022).

## Miskonsepsi wajib dibahas
- "Positional encoding ditambahkan sekali di awal lalu selesai." Pada RoPE, posisi disuntikkan di setiap layer.
- "RoPE menambahkan vektor posisi ke embedding." RoPE memutar query dan key.
- "Embedding posisi terlatih bisa dipakai untuk posisi yang lebih panjang."
- "Skema relatif selalu lebih baik."

## Batas cakupan
- KV cache: M17. Attention untuk konteks sejuta token: M18. Posisi untuk gambar dan video (M-RoPE): M34. Matematika attention: M10.
