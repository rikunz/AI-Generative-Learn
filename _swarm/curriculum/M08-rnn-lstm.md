# M08 — Neural Language Model, RNN, LSTM & GRU

```json
{
  "code": "M08",
  "slug": "rnn-lstm",
  "title": "Neural Language Model, RNN, LSTM & GRU",
  "short": "RNN, LSTM & GRU",
  "part": "p2",
  "level": "Menengah",
  "minutes": 165,
  "prereq": ["M05", "M07"],
  "wave": 2,
  "scope": "Neural language model pertama (Bengio 2003), RNN dan backprop through time, mengapa gradien memudar, LSTM dan GRU gate demi gate, char-RNN, ELMo, dan batas model rekuren yang membuka jalan bagi attention.",
  "anchors": ["s-nplm", "s-rnn", "s-bptt", "s-gradien-memudar", "s-lstm", "s-gru", "s-char-rnn", "s-elmo", "s-batas-rnn"],
  "labs": [
    { "id": "lab-nplm", "title": "Neural LM Jendela Tetap", "kind": ["2D", "training live"] },
    { "id": "lab-rnn-unroll-3d", "title": "RNN Dibentangkan Sepanjang Waktu", "kind": ["3D"] },
    { "id": "lab-gradien-memudar", "title": "Gradien yang Memudar", "kind": ["2D", "simulasi"] },
    { "id": "lab-lstm-gate", "title": "Inspektur Gate LSTM", "kind": ["2D"] },
    { "id": "lab-char-rnn", "title": "char-RNN Menulis", "kind": ["2D", "training live"] },
    { "id": "lab-ketergantungan-panjang", "title": "Uji Ketergantungan Jarak Jauh", "kind": ["2D"] }
  ],
  "terms": ["Neural language model", "RNN", "Hidden state", "Unrolling", "BPTT", "Truncated BPTT", "LSTM", "Cell state", "Gate", "GRU", "Teacher forcing", "Bidirectional RNN", "ELMo", "Embedding kontekstual", "Long-range dependency", "char-RNN"],
  "fns": ["torch.nn.RNN", "torch.nn.LSTM", "torch.nn.GRU", "torch.nn.LSTMCell", "torch.nn.utils.rnn.pad_sequence", "torch.nn.utils.rnn.pack_padded_sequence", "torch.nn.utils.rnn.pad_packed_sequence"],
  "assets": ["teks-uu28-2014"],
  "project": [],
  "videos": ["v-lstm-gate"]
}
```

**Pertanyaan pemandu.** Bagaimana jaringan mengingat kata-kata sebelumnya, dan mengapa ingatannya memudar?

## Tujuan belajar
1. Menjelaskan neural language model jendela tetap: embedding + MLP + softmax, dan mengapa ia menggeneralisasi lebih baik daripada n-gram.
2. Menulis persamaan RNN, membentangkannya sepanjang waktu, dan menghitung jumlah parameternya.
3. Menurunkan backprop through time dan menunjukkan bahwa gradien melewati hasil kali Jacobian yang bisa mengecil atau meledak.
4. Menuliskan persamaan LSTM lengkap, menjelaskan peran tiap gate dan mengapa jalur cell state yang aditif menjaga gradien.
5. Menjelaskan GRU dan membandingkannya dengan LSTM dari sisi parameter dan perilaku.
6. Memakai `nn.LSTM` dengan benar: `batch_first`, bentuk keluaran `(output, (h_n, c_n))`, dan sekuens ber-padding.
7. Menjelaskan apa yang dipelajari neuron char-RNN, dan bagaimana ELMo menghasilkan embedding kontekstual.
8. Menyebut tiga batas model rekuren (serial, memori terbatas, jalur panjang) yang dijawab oleh attention.

## Outline
1. `s-nplm` Neural LM Bengio (2003): arsitektur, mengapa embedding membuat konteks yang belum pernah dilihat tetap bisa ditebak, batas jendela tetap.
2. `s-rnn` RNN Elman: hidden state, bobot yang dipakai ulang di setiap langkah, teacher forcing, language model RNN.
3. `s-bptt` Backprop through time dan versi terpotongnya.
4. `s-gradien-memudar` Hasil kali Jacobian, nilai singular, vanishing dan exploding gradient, gradient clipping.
5. `s-lstm` LSTM: cell state, gate forget/input/output, kandidat; jalur aditif.
6. `s-gru` GRU, RNN dua arah, RNN bertumpuk.
7. `s-char-rnn` char-RNN (Karpathy 2015): contoh keluaran dan neuron yang bisa ditafsirkan.
8. `s-elmo` ELMo: embedding kontekstual dari language model dua arah. Awal era pretraining.
9. `s-batas-rnn` Batas model rekuren, tabel banding dengan attention, dan catatan tentang riset RNN baru (ditautkan ke M21).

## Penurunan & hitungan wajib
- \(\partial h_T / \partial h_t = \prod_{k=t+1}^{T} \mathrm{diag}(1 - h_k^2)\, W_{hh}\) (konvensi kolom; hasil kali berurutan dengan faktor k = T paling kiri) dan akibatnya bila nilai singular terbesar di bawah atau di atas 1. Pascanu dkk. (2013) menulis "largest eigenvalue", padahal pembuktiannya memakai norma, yaitu nilai singular.
- Jumlah parameter RNN, LSTM, dan GRU untuk ukuran input dan hidden tertentu (rumus PyTorch, termasuk dua vektor bias).
- Turunan parsial \(\partial c_t / \partial c_{t-1} = \mathrm{diag}(f_t)\) pada LSTM tanpa peephole (dengan \(h_{t-1}\) tetap) dan artinya. Asumsi "gate tetap" baru dibutuhkan untuk Jacobian penuh yang ikut melewati \(h\); LSTM ber-peephole punya suku tambahan.
- Contoh hitung satu langkah LSTM dengan angka kecil.

## Lab interaktif wajib
- **`lab-nplm` Neural LM Jendela Tetap** (2D, training live). MLP language model dilatih di browser pada Bahasa Mini. Kontrol: panjang konteks, dimensi embedding. Menampilkan loss, perplexity dibanding lantai eksak dan dibanding n-gram, serta peta 2D embedding yang terbentuk. Narasi jujur (R08): pada Bahasa Mini 20.000 kalimat, NPLM tidak mengalahkan Kneser–Ney secara keseluruhan; keunggulannya ada pada konteks baru dan data sedikit. *Yang harus disadari:* model menebak konteks yang belum pernah muncul karena kata serupa punya vektor serupa.
- **`lab-rnn-unroll-3d` RNN Dibentangkan Sepanjang Waktu** (3D). RNN kecil digambar sebagai rantai sel di sepanjang sumbu waktu; hidden state tiap langkah berupa batang berwarna. Klik satu langkah untuk melihat hitungan \(h_t = \tanh(W_{hh}h_{t-1} + W_{xh}x_t + b)\). *Yang harus disadari:* matriks yang sama dipakai di setiap langkah, dan seluruh masa lalu harus muat di satu vektor.
- **`lab-gradien-memudar` Gradien yang Memudar** (2D, simulasi). Norma \(\partial h_T/\partial h_t\) terhadap jarak, dihitung sungguhan untuk RNN tanh dengan berbagai skala bobot dan untuk LSTM dengan berbagai bias forget gate. *Yang harus disadari:* pada RNN biasa pengaruh token lama turun eksponensial; pada LSTM bisa dijaga.
- **`lab-lstm-gate` Inspektur Gate LSTM** (2D). LSTM kecil dengan bobot yang dirancang tangan untuk tugas "ingat simbol pertama sampai tanda tutup". Masukkan sekuens; lihat nilai gate dan cell state per langkah. *Yang harus disadari:* forget gate dekat 1 menahan informasi; input gate memilih kapan menulis.
- **`lab-char-rnn` char-RNN Menulis** (2D, training live). GRU kecil tingkat karakter dilatih di browser pada teks Indonesia pendek (potongan aset `teks-uu28-2014`, milik M03); contoh keluaran tiap beberapa ratus iterasi; slider temperature; peta panas satu neuron di atas teks. *Yang harus disadari:* ejaan dan struktur kata muncul bertahap dari huruf acak.
- **`lab-ketergantungan-panjang` Uji Ketergantungan Jarak Jauh** (2D). Tugas kesesuaian subjek–suara hewan dengan jarak yang bisa diatur. Templat T3 Bahasa Mini v1 hanya memberi jarak 5 atau 6, jadi lab memakai tugas turunan "T3 diperpanjang" (j kata SIFAT tambahan pada objek; resep RNG di R08 §7.6) yang bukan bagian Bahasa Mini v1 dan diberi label demikian. Bila LSTM dihitung live, `NN.rnn` perlu sel LSTM (FOUNDATION-SPEC §3.2, prioritas 2). Akurasi n-gram, neural LM jendela tetap, RNN, dan LSTM dibandingkan (dihitung di browser; hasil yang praterhitung diberi label). *Yang harus disadari:* setiap generasi model memperpanjang jangkauan, tetapi tidak ada yang bebas dari batas.

## Gambar & diagram wajib
- G1 Arsitektur neural LM Bengio.
- G2 RNN terlipat dan terbentang.
- G3 Jalur gradien pada BPTT.
- G4 Sel LSTM dengan empat komponennya (digambar ulang, bukan disalin).
- G5 Sel GRU.
- G6 ELMo: dua language model dan penggabungan layer.
- G7 Komputasi serial RNN vs komputasi paralel attention pada sumbu waktu.
- Video kandidat `v-lstm-gate`: satu sekuens melewati gate LSTM langkah demi langkah (90 detik).

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns`.
- Kode pendamping: `code/nplm.py` (model dan loop; smoke test), `code/rnn_dari_nol.py` (sel RNN dan BPTT manual, dicek `gradcheck`, dijalankan), `code/char_rnn.py` (loop training lengkap; smoke test saja), `code/lstm_gate_inspect.py` (menjalankan LSTM berbobot rancangan dan mencetak gate).

## Deliverable riset
1. Persamaan persis seperti dokumentasi PyTorch (urutan gate i, f, g, o; dua bias; `proj_size`) dan rumus jumlah parameter, dicek dengan `sum(p.numel())`.
2. Eksperimen Jacobian: norma gradien terhadap jarak untuk konfigurasi lab, sebagai vektor uji.
3. Bobot LSTM rancangan tangan untuk tugas "ingat simbol pertama", dengan bukti bahwa ia bekerja untuk semua panjang yang diuji.
4. Konfigurasi model mainan (ukuran, learning rate, jumlah langkah) yang konvergen di browser dalam ≤ 20 detik untuk `lab-nplm` dan `lab-char-rnn`, diuji di Python dengan data dan RNG yang sama.
5. Temuan neuron char-RNN dari Karpathy (2015) dengan sumber.
6. Tabel perplexity historis (Penn Treebank / WikiText) dari n-gram Kneser–Ney sampai LSTM terbaik dan Transformer awal, hanya dari tabel paper, dengan kondisi tiap angka.
7. Ringkasan bersumber tentang riset RNN 2024–2026 (mis. xLSTM, RNN minimal) cukup dua paragraf; rinciannya milik M21.

## Paper & sumber kunci
- Bengio dkk. (2003), *A Neural Probabilistic Language Model*; Elman (1990).
- Hochreiter & Schmidhuber (1997); Gers, Schmidhuber & Cummins (2000) forget gate.
- Bengio, Simard & Frasconi (1994); Pascanu, Mikolov & Bengio (2013).
- Cho dkk. (2014) GRU; Mikolov dkk. (2010) RNNLM; Merity dkk. (2017) AWD-LSTM.
- Peters dkk. (2018) ELMo.
- Karpathy (2015), *The Unreasonable Effectiveness of Recurrent Neural Networks*; Olah (2015), *Understanding LSTM Networks*.

## Miskonsepsi wajib dibahas
- "LSTM menghapus masalah vanishing gradient." Ia menguranginya, tidak menghilangkannya.
- "Hidden state bisa menyimpan konteks sepanjang apa pun."
- "Teacher forcing dipakai saat membangkitkan teks."
- "RNN sudah tidak relevan." Idenya masih hidup di riset baru dan di model state-space.

## Batas cakupan
- Encoder–decoder dan attention: M09. Transformer: M10–M13. State-space model dan RNN generasi baru: M21.
