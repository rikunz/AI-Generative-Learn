# M25 — Reasoning Models & Test-time Compute

```json
{
  "code": "M25",
  "slug": "reasoning",
  "title": "Reasoning Models & Test-time Compute",
  "short": "Reasoning & test-time compute",
  "part": "p5",
  "level": "Lanjut",
  "minutes": 165,
  "prereq": ["M22", "M24"],
  "wave": 4,
  "scope": "Dari chain-of-thought sebagai trik prompt ke reasoning sebagai kemampuan terlatih dan sumber daya yang bisa diatur: self-consistency dan pencarian, reasoning model hasil RL, kontrol effort, thinking yang dipertahankan dan terenkripsi, efisiensi token, faithfulness, dan penalaran laten.",
  "anchors": ["s-cot", "s-test-time-compute", "s-reasoning-terlatih", "s-kontrol-effort", "s-thinking-sebagai-state", "s-efisiensi-token", "s-faithfulness", "s-penalaran-laten", "s-biaya-reasoning"],
  "labs": [
    { "id": "lab-error-vs-effort", "title": "Error Turun, Biaya Naik", "kind": ["2D", "aset nyata"] },
    { "id": "lab-self-consistency", "title": "Suara Terbanyak", "kind": ["2D", "simulasi"] },
    { "id": "lab-pohon-penalaran-3d", "title": "Pohon Penalaran", "kind": ["3D", "simulasi"] },
    { "id": "lab-ekonomi-thinking", "title": "Ekonomi Token Thinking", "kind": ["2D", "kalkulator"] },
    { "id": "lab-scratchpad", "title": "Dengan dan Tanpa Coretan", "kind": ["2D", "aset nyata"] }
  ],
  "terms": ["Chain-of-thought", "Scratchpad", "Self-consistency", "Tree of thoughts", "Test-time compute", "Reasoning model", "Reasoning effort", "Token thinking", "Adaptive thinking", "Preserved thinking", "Persistent reasoning", "Faithfulness CoT", "Monitorability", "Penalaran laten"],
  "fns": ["openai.responses.reasoning", "anthropic.messages.thinking", "gemini.thinking_level", "xai.reasoning_effort", "deepseek.thinking", "qwen4.chat_template_kwargs", "gpt-oss.reasoning-level", "math.comb", "fractions.Fraction", "itertools.combinations", "functools.lru_cache", "random.Random"],
  "assets": ["reasoning-data", "scratchpad-kurva"],
  "project": [],
  "videos": []
}
```

**Pertanyaan pemandu.** Mengapa memberi model waktu "berpikir" membuatnya lebih benar, dan berapa harga waktu itu?

## Tujuan belajar
1. Menjelaskan mengapa menulis langkah antara membantu: komputasi serial lewat token, bukan hanya lewat kedalaman layer.
2. Menjelaskan test-time compute: menukar komputasi saat inferensi dengan ketepatan, lewat sampling berulang, pencarian, atau reasoning lebih panjang.
3. Menjelaskan perbedaan chain-of-thought lewat prompt dengan reasoning model yang dilatih (RL dengan reward terverifikasi).
4. Menjelaskan kontrol effort dan anggaran thinking di API, thinking yang selalu aktif, dan reasoning berdurasi panjang.
5. Menjelaskan thinking sebagai state percakapan: dipertahankan antar pemanggilan tool, terikat, atau terenkripsi; dan mengapa vendor melindunginya.
6. Menjelaskan efisiensi token sebagai target desain dan mengukurnya.
7. Menjelaskan persoalan faithfulness dan monitorability: apakah tulisan penalaran mencerminkan komputasi sebenarnya.
8. Menyebut gagasan penalaran laten dan model berulang-kedalaman, beserta kritiknya.
9. Menghitung biaya reasoning per tugas.

## Outline
1. `s-cot` Chain-of-thought dan scratchpad; mengapa berhasil; kapan tidak membantu.
2. `s-test-time-compute` Self-consistency, pencarian pohon, verifikasi; hukum hasil yang makin kecil.
3. `s-reasoning-terlatih` Reasoning model: dilatih dengan RL untuk memakai token thinking secara efektif; garis o1 → R1 → model 2026. DeepSeek-R1 dikutip dengan versinya: arXiv v2 (4 Jan 2026) mengganti AIME R1-Zero 71,0% (v1) menjadi 77,9% dan menambahkan biaya US$294 ribu.
4. `s-kontrol-effort` Level effort, thinking adaptif dan selalu aktif, reasoning persisten berjam-jam.
5. `s-thinking-sebagai-state` Thinking yang dipertahankan lintas tool call; terikat pada model dan percakapan; terenkripsi; alasan anti-distilasi.
6. `s-efisiensi-token` Thinking lebih ringkas sebagai target training; token per tugas sebagai metrik.
7. `s-faithfulness` Faithfulness dan monitorability chain-of-thought; apa yang diuji system card.
8. `s-penalaran-laten` Penalaran di ruang laten dan jaringan mungil berulang; klaim dan kritik.
9. `s-biaya-reasoning` Thinking ditagih sebagai keluaran; biaya per tugas; memilih effort.

## Penurunan & hitungan wajib
- Akurasi suara terbanyak dari n sampel independen berakurasi p (binomial), dan mengapa korelasi antar sampel merusaknya.
- Biaya per tugas = token masukan × harga + (token thinking + token jawaban) × harga keluaran, untuk beberapa level effort.
- Hitungan kedalaman: jumlah langkah serial yang tersedia tanpa dan dengan token thinking (argumen kualitatif yang rapi). Nuansa wajib (R25): penjumlahan secara teori bisa diparalelkan (carry-lookahead, kelas AC0), jadi kegagalan model kecil menunjukkan algoritma yang dipelajarinya, bukan kemustahilan; contoh masalah yang memang serial adalah komposisi permutasi (Li dkk. 2024, arXiv 2402.12875).

## Lab interaktif wajib
- **`lab-error-vs-effort` Error Turun, Biaya Naik** (2D, aset nyata). Titik data bersumber dan bertanggal: tingkat error terhadap waktu atau effort reasoning dari dokumen resmi, serta skor terhadap biaya run dari papan benchmark publik. Sumbu log. *Yang harus disadari:* tambahan reasoning memberi perbaikan yang makin kecil dengan biaya yang makin besar.
- **`lab-self-consistency` Suara Terbanyak** (2D, simulasi). Slider akurasi per sampel, jumlah sampel, dan korelasi error; grafik akurasi hasil voting dan biaya. *Yang harus disadari:* voting menolong bila kesalahan acak, tidak bila model salah secara konsisten.
- **`lab-pohon-penalaran-3d` Pohon Penalaran** (3D, simulasi). Teka-teki kecil dengan penilai eksak; jalur tunggal (chain-of-thought), beberapa jalur (self-consistency), dan pencarian pohon dengan pemangkasan digambar sebagai pohon 3D. Readout simpul yang dikunjungi dan tingkat keberhasilan. *Yang harus disadari:* pencarian membeli ketepatan dengan mengunjungi lebih banyak simpul.
- **`lab-ekonomi-thinking` Ekonomi Token Thinking** (2D, kalkulator). Masukan, thinking, dan jawaban dalam token × harga per tier (snapshot bertanggal); perbandingan level effort dan efek cache.
- **`lab-scratchpad` Dengan dan Tanpa Coretan** (2D, aset nyata). Penjumlahan banyak digit pada model lokal kecil dengan dan tanpa format coretan: akurasi terhadap jumlah digit (hasil inferensi CPU, praterhitung, dengan interval kepercayaan). Hasil jujur R25: coretan few-shot pada model base kecil **tidak** menolong (Qwen2.5-0.5B: 3/30 dan 0/30 dengan coretan vs 29/30, 26/30, 16/30 langsung untuk 2, 4, 6 digit); yang terbukti hanya sisi "jawaban satu langkah makin gagal saat jumlah digit naik". Kurva positif butuh model yang dilatih memakai coretan, jadi halaman menampilkan data apa adanya dan menjelaskan mengapa. *Yang harus disadari:* tugas yang butuh banyak langkah gagal bila dipaksa dijawab dalam satu langkah, dan coretan baru menolong bila model dilatih untuk memakainya.

## Gambar & diagram wajib
- G1 Komputasi lewat kedalaman vs lewat token.
- G2 Empat cara memakai test-time compute.
- G3 Reasoning model: training dan inferensi.
- G4 Thinking sebagai state dalam loop tool.
- G5 Kurva hasil yang makin kecil (bersumber).
- G6 Garis waktu reasoning 2022–2026.

## Kode & fungsi wajib
- Kartu `kind: 'api'` untuk parameter kontrol reasoning tiap vendor besar dan dua model terbuka, dengan nama dan nilai yang disalin dari dokumentasi resmi pada tanggal riset (jangan dari ingatan).
- Kode pendamping: `code/self_consistency_sim.py` (dijalankan), `code/pencarian_pohon.py` (teka-teki mainan dengan penilai eksak; dijalankan), `code/scratchpad_cpu.py` (inferensi CPU model kecil → sidecar; dijalankan), `code/biaya_reasoning.py`.

## Aset nyata & tool eksternal
- `reasoning-data`: titik data bersumber untuk `lab-error-vs-effort`. `scratchpad-kurva`: hasil pengukuran sendiri.

## Deliverable riset
1. Kontrol reasoning per vendor dan per model terbuka pada tanggal riset: nama parameter, nilai yang sah, default, perilaku thinking (selalu aktif atau tidak, dipertahankan, terenkripsi). Dari dokumentasi resmi; pramuka S1 §5 sebagai petunjuk.
2. Titik data error atau skor terhadap effort, waktu, atau biaya dari system card dan papan benchmark resmi, dengan tanggal dan kondisi (S1 §6 dan §7.2 sebagai petunjuk; dibuka ulang).
3. Sumber primer reasoning model terlatih (laporan model reasoning 2024–2026) dan apa yang benar-benar diungkap tentang trainingnya.
4. Literatur faithfulness dan monitorability, termasuk apa yang diuji system card terbaru.
5. Penalaran laten dan jaringan berulang-kedalaman: klaim dan kritik pihak independen (pramuka S2 §4), berdampingan.
6. Spesifikasi teka-teki dan penilai eksak untuk lab pencarian; vektor uji simulasi voting.
7. Pengukuran `lab-scratchpad`: model, lisensi, format prompt, jumlah percobaan, hasil dengan interval kepercayaan. Bila hasilnya tidak mendukung klaim, tulis apa adanya.
8. Buku dan kode acuan tentang membangun reasoning model dari nol (kandidat di S3 §2).

## Paper & sumber kunci
- Wei dkk. (2022), chain-of-thought; Nye dkk. (2021), scratchpad.
- Wang dkk. (2022), self-consistency; Yao dkk. (2023), tree of thoughts.
- DeepSeek-AI (2025), DeepSeek-R1.
- Lanham dkk. (2023) dan Turpin dkk. (2023) tentang faithfulness.
- Hao dkk. (2024), Coconut.
- Dokumentasi vendor tentang kontrol reasoning; system card model 2026 (dibuka ulang).
- Raschka (2026), buku reasoning model dari nol (cek edisi).

## Miskonsepsi wajib dibahas
- "Tulisan penalaran adalah rekaman persis cara model berpikir."
- "Reasoning lebih lama selalu lebih baik."
- "Reasoning model hanyalah prompt 'pikirkan langkah demi langkah' yang disembunyikan."
- "Thinking gratis karena tidak ditampilkan."

## Batas cakupan
- RL yang melatih reasoning: M24. Strategi decoding: M26. Agent dan tool: M31–M33. Evaluasi: M40. Interpretability atas penalaran: M41–M42. Harga: M45.
