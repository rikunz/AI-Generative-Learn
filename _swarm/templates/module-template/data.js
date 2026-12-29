/* =========================================================================
   TEMPLATE data.js — data modul: glosarium, kartu fungsi, kuis, video, referensi.
   Dipanggil SEKALI per halaman: VAI.registerModule('<id modul>', {...}).
   - Semua string boleh berisi HTML sederhana (<code>, <b>, <i>, \( KaTeX \)).
   - Escape backslash di string JS: tulis '\\(' untuk menghasilkan \( di HTML.
   - Istilah glosarium mengikuti meta.terms spesifikasi modul (unik lintas kursus); setiap <span data-g="…"> di halaman harus ada di sini.
   - id fungsi = nama lengkap (mis. 'torch.nn.Linear'); aliases untuk bentuk lain yang muncul di kode (mis. 'nn.Linear') agar auto-link berjalan.
   - Kartu fungsi hanya memuat signature yang sudah dicek dengan inspect.signature di venv kursus (tulis versinya di `version`).
   ========================================================================= */
VAI.registerModule('m04', {
  /* ---------------- glosarium: [{term, def, aka?}] ---------------- */
  glossary: [
    { term: 'Neuron', aka: ['unit'], def: 'Unit hitung terkecil: jumlah berbobot masukan ditambah bias, lalu dilewatkan ke fungsi aktivasi.' },
    { term: 'Fully connected layer', aka: ['dense layer', 'linear layer', 'nn.Linear'], def: 'Layer tempat setiap keluaran terhubung ke semua masukan: \\(\\mathbf{z} = W\\mathbf{x} + \\mathbf{b}\\). Di PyTorch: <code>nn.Linear</code>.' },
    { term: 'Logit', aka: ['skor mentah'], def: 'Skor sebelum softmax, satu per kelas atau token. Boleh negatif dan tidak harus berjumlah 1.' },
    { term: 'Softmax', aka: ['fungsi softmax'], def: 'Mengubah vektor logit menjadi distribusi peluang: \\(p_i = e^{z_i}/\\sum_k e^{z_k}\\).' },
  ],

  /* ---------------- kartu fungsi ----------------
     { id, name?, lib, sig, what, params:[[nama, 'tipe · default', arti]], returns, notes[], pitfalls[],
       example, aliases[], doc, version, deprecated?, kind?, lang? } */
  fns: [
    {
      id: 'torch.nn.Linear', lib: 'torch', kind: 'nn.Module', aliases: ['nn.Linear'],
      sig: 'torch.nn.Linear(in_features: int, out_features: int, bias: bool = True, device=None, dtype=None)',
      what: 'Fully connected layer: \\(y = xW^\\top + b\\) pada dimensi terakhir masukan.',
      params: [
        ['in_features', 'int', 'Ukuran dimensi terakhir masukan.'],
        ['out_features', 'int', 'Jumlah neuron (ukuran keluaran).'],
        ['bias', 'bool · True', 'Tambahkan vektor bias berukuran <code>out_features</code>.'],
      ],
      returns: 'Tensor dengan dimensi terakhir <code>out_features</code>; dimensi lain tidak berubah, jadi <code>(B, T, d)</code> → <code>(B, T, m)</code>.',
      notes: ['Bobot disimpan berbentuk <code>(out_features, in_features)</code>, kebalikan dari urutan argumen.'],
      pitfalls: ['Lupa bahwa jumlah parameter = <code>out·in + out</code>; bias ikut dihitung.'],
      example: 'layer = nn.Linear(4, 3)\nsum(p.numel() for p in layer.parameters())   # 15',
      doc: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html', version: 'torch 2.16.0 (inspect.signature)',
    },
    {
      id: 'torch.nn.functional.softmax', lib: 'torch', aliases: ['F.softmax'],
      sig: 'torch.nn.functional.softmax(input: Tensor, dim: int | None = None, _stacklevel: int = 3, dtype: int | None = None) -> Tensor',
      what: 'Softmax di sepanjang satu dimensi; hasilnya positif dan berjumlah 1 di dimensi itu.',
      params: [
        ['input', 'Tensor', 'Logit.'],
        ['dim', 'int | None', 'Dimensi yang dinormalisasi. Selalu isi secara eksplisit, biasanya <code>-1</code>.'],
        ['dtype', 'dtype | None', 'Ubah tipe masukan sebelum dihitung (berguna untuk float16).'],
      ],
      returns: 'Tensor peluang dengan bentuk sama seperti masukan.',
      pitfalls: ['Jangan dipakai sebelum <code>F.cross_entropy</code>: fungsi itu menerima logit.'],
      example: 'F.softmax(torch.tensor([2.0, 1.0, 0.0]), dim=-1)   # tensor([0.6652, 0.2447, 0.0900])',
      doc: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html', version: 'torch 2.16.0 (inspect.signature)',
    },
  ],

  /* ---------------- kuis: answer = indeks 0-based ---------------- */
  quiz: [
    { q: 'Berapa parameter <code>nn.Linear(768, 3072)</code> termasuk bias?', options: ['2.359.296', '2.362.368', '3.840', '2.360.064'], answer: 1, explain: '\\(768 \\cdot 3072 + 3072 = 2.362.368\\).' },
    { q: 'Semua logit ditambah 3. Apa yang terjadi pada hasil softmax?', options: ['Semua peluang naik', 'Tidak berubah', 'Peluang terbesar naik', 'Hasilnya tidak lagi berjumlah 1'], answer: 1, explain: 'Konstanta yang sama terbagi habis: \\(e^{z_i + c}/\\sum_k e^{z_k + c} = e^{z_i}/\\sum_k e^{z_k}\\).' },
    { q: 'Kenapa perlu aktivasi nonlinier di antara dua layer linear?', options: ['Agar training lebih cepat', 'Tanpa itu dua layer setara satu layer linear', 'Agar parameter berkurang', 'Supaya keluaran berjumlah 1'], answer: 1, explain: '\\(W_2(W_1x + b_1) + b_2 = (W_2W_1)x + (W_2b_1 + b_2)\\): tetap linear.' },
  ],

  /* ---------------- video: HANYA yang lolos tools/yt-verify.mjs (judul, kanal, durasi, embeddable) ----------------
     { id, title, channel, duration, lang, year, section, why, start?, embed? } */
  videos: [],

  /* ---------------- referensi ---------------- */
  refs: [
    { type: 'doc', title: 'torch.nn.Linear — dokumentasi', url: 'https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html', note: 'Bentuk bobot dan rumus resmi.' },
    { type: 'repo', title: 'karpathy/llama2.c', url: 'https://github.com/karpathy/llama2.c', note: 'Format bobot dan tokenizer model stories260K di lab.' },
  ],
});
