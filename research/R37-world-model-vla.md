# R37 — World Model & Vision-Language-Action
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m37-world-model-vla/ • Status: final

## 0. Ringkasan untuk builder

Semua sumber dibuka 24 Des 2026 kecuali disebut lain. Skrip dan keluaran mentah: `.work/scratch/riset-M37/` (`code/grid.py`, `galat.py`, `diskret.py`, `lengan.py`, `duasistem.py`, `ekstra.py`). Sidecar: `research/data/R37-world-model-vla.json` (tabel embodied + vektor uji lima lab).

1. **Modul ini peta, bukan kursus robotika.** Pesan pokoknya: gagasan "segala sesuatu adalah token" dibawa ke tindakan. Model yang tadinya memprediksi token berikutnya kini memprediksi *keadaan dunia berikutnya* (world model) atau *aksi berikutnya* (VLA). Robotika klasik, kontrol, dan visi 3D tidak dibahas.
2. **World model = prediktor bersyarat aksi**: \(\hat s_{t+1} = f_\theta(s_t, a_t)\) atau \(p_\theta(o_{t+1}\mid o_{\le t}, a_{\le t})\). Kegunaannya: merencanakan (bayangkan dulu, baru bertindak), melatih policy di dalam "mimpi", membangkitkan data simulasi, dan mengevaluasi. Akar modernnya Ha & Schmidhuber (2018): V (VAE, \(z\) 32 dimensi untuk CarRacing) → M (MDN-RNN, LSTM 256 unit) → C (controller linear **867 parameter** = (32 + 256)·3 + 3). Skor CarRacing 906 ± 21 (ambang "selesai" 900).
3. **Aha moment #1 — model yang 81% benar bisa menghasilkan rencana yang gagal.** Di `lab-world-model-grid`, model "fisika naif" (tanpa data) memprediksi benar 94 dari 116 pasangan (keadaan, aksi), tetapi rencana 10 langkahnya berakhir di (3, 0), bukan di tujuan (5, 0), karena es dan angin tidak ia ketahui. Kendali loop tertutup (rencanakan ulang tiap langkah) mencapai tujuan dalam 8 langkah dengan model yang sama.
4. **Galat bertumpuk** diturunkan dari \(e_{k+1} = \lambda e_k + \varepsilon\): \(e_n = \varepsilon\,\frac{\lambda^n-1}{\lambda-1}\). Dengan ε = 0,01 dan λ = 1,1: n = 10 → 0,159; n = 20 → 0,573; n = 50 → 11,6. Dengan λ = 1 galatnya linear (nε); dengan λ < 1 galatnya terbatas di ε/(1 − λ). Fenomena yang sama disebut "compounding error" di imitation learning (paper ACT) dan tampak sebagai drift di world model interaktif (Genie 4: "around a minute of continuous interaction").
5. **Piksel vs laten.** V-JEPA 2-AC (Meta, Jun 2025) merencanakan di ruang representasi: prediktor 300M parameter yang dilatih dengan < 62 jam video robot DROID tanpa label, CEM, galat L1 ke representasi gambar tujuan. Di setup paper, satu aksi butuh **16 detik**, sedangkan pembanding Cosmos (video diffusion laten) butuh **4 menit per aksi**.
6. **VLA = VLM yang keluarannya aksi.** Istilah ini dicetuskan paper RT-2 (Jul 2023): aksi ditulis sebagai token teks (8 bilangan bulat; 256 bin per dimensi kontinu), model 55B berjalan 1–3 Hz dari cloud. OpenVLA (Jun 2024): 7B, 970 ribu demonstrasi, MIT, ±6 Hz di satu RTX 4090.
7. **Hitungan token aksi**: D dimensi × B bin → D token per langkah, kosakata B, galat kuantisasi maksimum \((hi-lo)/(2B)\) (= 0,0039 untuk B = 256 di [−1, 1]). Token per detik = D·f. Tabel FAST (Jan 2025): lipat baju 14 dimensi × 50 Hz = **700 token per detik** dengan binning naif vs **53** dengan FAST (DCT + BPE).
8. **Aha moment #2 — kecepatan, bukan hanya resolusi.** OpenVLA ±6 Hz × 7 token ≈ 42 token/detik (turunan dari angka paper), padahal kendali 7 dimensi pada 50 Hz butuh 350 token/detik. Di `lab-lengan-3d`, token 256 bin yang diperbarui 5 Hz memberi galat ujung lengan rata-rata 54,5 mm; dengan 256 bin pada 50 Hz galatnya 4,5 mm.
9. **Action expert (π0, Okt 2024)**: PaliGemma (±3B) + action expert ±300M = 3,3B parameter; flow matching; potongan H = 50 aksi; 10 langkah integrasi Euler; inferensi 73 ms di RTX 4090; kendali hingga 50 Hz. Rumus: \(A^\tau = \tau A + (1-\tau)\epsilon\), target \(u = A - \epsilon\).
10. **Aha moment #3 — satu langkah flow merata-ratakan mode.** Pada data dua mode {−0,5; +0,5}, satu langkah Euler membawa semua sampel ke 0 (rata-rata, "gripper di tengah dua pilihan"); 10 langkah membawa ke ±0,5 (§2.6, dijalankan).
11. **Dua sistem**: perencana lambat (VLM) + pengendali cepat. Helix (Figure, Feb 2025): S2 7B pada 7–9 Hz, S1 80M pada 200 Hz, 35 DoF. GR00T N1 (NVIDIA, Mar 2025): S2 10 Hz, S1 120 Hz. Gemini Robotics (Mar 2025): backbone di cloud < 160 ms, end-to-end ±250 ms, frekuensi kendali efektif 50 Hz lewat potongan aksi. Rasio f₂/f₁: 200/9 ≈ 22 sampai 200/7 ≈ 29 (Helix); 120/10 = 12 (GR00T N1).
12. **Data robot langka**: Open X-Embodiment 1M+ trajektori dari 22 embodiment; DROID 76 ribu trajektori = 350 jam; π0 ±10.000 jam; GEN-0 (Generalist, Nov 2025) 270.000 jam (klaim perusahaan); GR00T 2 (Nov 2026) 402.730 jam video manusia + 10.184 jam UMI + 23.500 jam teleoperasi. Sebagai pembanding kasar: 10.000 jam pada 50 Hz dengan 14 token/langkah ≈ 2,5·10¹⁰ token, ±1.400× lebih sedikit dari 36T token pretraining Qwen3.
13. **Istilah baru 2026: world action model (WAM)** — NVIDIA: model yang memprediksi perubahan dunia *dan* aksi yang menghasilkannya, berupa "Joint Video-Action Diffusion Transformer". Contoh: DreamZero (Feb 2026, 14B, kendali 7 Hz), GR00T 2 (Nov 2026). Juga: model "embodied reasoning" (Gemini Robotics-ER), Cosmos 3 sebagai "omnimodel" (Mei 2026).
14. **Peta Desember 2026**: terbuka — OpenVLA (MIT), Octo (MIT), π0/π0-FAST/π0.5 (kode Apache-2.0; port LeRobot berlabel lisensi Gemma), SmolVLA 450M (Apache-2.0), GR00T N1.7 (NVIDIA Open Model License), V-JEPA 2 (bobot Apache-2.0), Cosmos 3 (OpenMDW 1.1), LingBot-World (Apache-2.0), DreamZero (kode Apache-2.0). Tertutup atau akses terbatas — RT-2, Helix, Gemini Robotics 2 (mitra early access; ER 2 lewat AI Studio), Genie 3/4, π0.7 (tidak ada bobot di openpi).
15. **Lab paling bernilai**: `lab-world-model-grid` (galat bertumpuk + MPC) dan `lab-lengan-3d` (perbedaan cara mengeluarkan aksi terlihat langsung). `lab-dua-sistem` menunjukkan kapan pengendali "kehabisan rencana" dengan syarat \(1/f_1 + L \le H/f_2\).
16. **Jebakan terbesar**: (a) menyamakan video demo dengan keandalan; (b) membandingkan angka sukses antar-paper yang protokolnya berbeda; (c) menyebut world model "memahami fisika"; (d) menyalin klaim vendor tanpa label "dinyatakan resmi". Semua angka sukses di modul ini adalah klaim penulisnya pada tugas dan jumlah trial mereka sendiri.

## 1. Urutan pengajaran yang direkomendasikan

Total ±135 menit. Sembilan anchor wajib dipertahankan dan diurutkan seperti spesifikasi. Satu tambahan kecil: kotak "Cara membaca klaim embodied" di akhir `s-status-embodied` (alasan: miskonsepsi "video demo = keandalan" butuh alat praktis, bukan hanya peringatan).

| # | Anchor | Isi | Lab / gambar | Menit |
|---|---|---|---|---|
| 1 | `s-dari-token-ke-aksi` | Pertanyaan pemandu. Spektrum aksi: tool call (JSON, M31) → computer use (koordinat dan ketikan, M31) → robot (sudut sendi, 3–200 Hz). Apa yang berubah: kontinu, berfrekuensi tinggi, tidak bisa di-undo, data langka. Loop amati–putuskan–bertindak sama dengan agent M32. | G1 | 10 |
| 2 | `s-world-model` | Definisi formal; tiga pemakaian (perencanaan, latihan dalam imajinasi, simulasi). Ha & Schmidhuber V–M–C dan eksploitasi model oleh agent. Dreamer. Penurunan galat bertumpuk + contoh angka. World model interaktif dari model generatif: Genie (2024) → Genie 2 → Genie 3 → Project Genie → Genie 4; GameNGen; LingBot-World; Cosmos. | G2, `lab-world-model-grid` | 22 |
| 3 | `s-prediksi-laten` | Mengapa memprediksi representasi, bukan piksel. JEPA (istilah milik M21) → V-JEPA 2 → V-JEPA 2-AC: perencanaan dengan CEM dan energi L1; 16 detik vs 4 menit per aksi. WAM memprediksi token visual laten bersama aksi. | — | 12 |
| 4 | `s-vla` | VLA = VLM + keluaran aksi; masukan kamera, instruksi, proprioception. RT-1 → RT-2 (asal istilah) → OpenVLA. Hubungan dengan VLM (M34). Miskonsepsi "chatbot dipasang di robot". | G3 | 12 |
| 5 | `s-token-aksi` | Diskretisasi B bin; galat maksimum; token per langkah dan per detik; kuantil OpenVLA; potongan aksi (ACT); FAST (DCT + BPE) dan tabel kompresinya. | `lab-token-aksi` | 18 |
| 6 | `s-action-expert` | Flow matching untuk aksi (teori umum flow/diffusion di M36): rumus π0, langkah Euler, KV cache prefix, 73 ms. Mengapa lebih halus: kontinu, satu potongan sekaligus, multimodal. Penerus: π0-FAST, π0.5, π\*0.6, π0.7; GR00T dan SmolVLA. | G4, `lab-lengan-3d` | 20 |
| 7 | `s-dua-sistem` | Penalaran berfrekuensi rendah + kendali berfrekuensi tinggi; Helix, GR00T N1, Gemini Robotics (cloud + dekoder lokal), Gemini Robotics 1.5/2 (model ER + VLA). Anggaran waktu f₂/f₁, latensi, inferensi asinkron. | G5, `lab-dua-sistem` | 15 |
| 8 | `s-data-robot` | Teleoperasi (ALOHA, Helix, π0), antarmuka genggam (UMI), simulasi dan domain randomization, sim-to-real, video manusia (Ego4D, EgoScale), data hasil deployment (π\*0.6). Skala dibandingkan dengan token LLM. | G6 | 13 |
| 9 | `s-status-embodied` | Peta model per 24 Des 2026; terbuka vs tertutup; WAM sebagai istilah baru; apa yang sudah bekerja vs masih demo; kotak "Cara membaca klaim embodied". | `lab-peta-embodied` | 13 |

Rujuk silang (cukup 1–2 kalimat + tautan): tool call dan computer use → M31 `s-tool-bawaan`; loop agent dan keandalan berlangkah banyak → M32; patch gambar dan VLM → M34; flow matching, kepala diffusion, dan generasi video → M36; JEPA → M21; RL dan policy → M24.

## 2. Penjelasan konsep inti

### 2.1 Dari token ke aksi (`s-dari-token-ke-aksi`)

**Intuisi.** Di M31 model sudah "bertindak": ia menulis JSON pemanggilan tool, lalu aplikasi yang mengeksekusinya. Computer use melangkah lebih jauh: model menerima screenshot dan menulis koordinat klik atau ketikan; aplikasi yang menggerakkan mouse (R31: "model melihat gambar yang dikirim aplikasi dan menulis koordinat"). Robot adalah ujung spektrum yang sama: model menerima gambar kamera dan menulis vektor aksi, lalu pengendali motor yang menggerakkan sendi.

**Definisi.** Sebuah *aksi* adalah keluaran model yang mengubah lingkungan. Bedanya ada di empat sumbu:

| Sumbu | Tool call | Computer use | Robot |
|---|---|---|---|
| Bentuk aksi | JSON terstruktur | klik/ketik + koordinat | vektor kontinu (posisi ujung lengan, sudut sendi, gripper) |
| Laju | sekali per giliran | beberapa aksi per putaran screenshot | 3 Hz (RT-1) sampai 200 Hz (Helix S1) |
| Bisa dibatalkan? | sering (sandbox, konfirmasi) | sebagian | tidak: gelas yang jatuh tidak bisa di-undo |
| Data latih | teks web + trajektori tool | trajektori layar | demonstrasi robot yang mahal |

Angka laju bersumber: RT-1 "at least 3 Hz control frequency" dengan anggaran inferensi < 100 ms (arXiv 2212.06817); Helix S1 200 Hz (blog Figure, 20 Feb 2025).

**Loop yang sama.** Amati → putuskan → bertindak → amati lagi. Untuk robot, loop ini berjalan puluhan sampai ratusan kali per detik, jadi latensi model menjadi masalah utama (dibahas di §2.7).

**Miskonsepsi.** "Model yang pandai menulis rencana pasti bisa menjalankannya." Menulis "ambil cangkir" berbeda dengan menghasilkan 50 vektor 14 dimensi per detik yang membawa jari ke pegangan cangkir tanpa menjatuhkannya.

### 2.2 World model (`s-world-model`)

**Intuisi.** Sebelum menuang air, kita sudah membayangkan airnya akan tumpah bila gelas terlalu miring. World model adalah "imajinasi" semacam itu: model yang menjawab *apa yang terjadi bila saya melakukan a?*

**Definisi formal.** Dengan keadaan \(s_t\) (atau pengamatan \(o_t\)) dan aksi \(a_t\):
$$\hat s_{t+1} = f_\theta(s_t, a_t) \quad\text{(deterministik)}\qquad\text{atau}\qquad p_\theta(o_{t+1}\mid o_{\le t}, a_{\le t}) \quad\text{(probabilistik)}.$$
Bandingkan dengan language model \(p_\theta(x_{t+1}\mid x_{\le t})\): world model menambah *syarat aksi*. Itulah yang membuatnya bisa dipakai untuk memilih aksi.

**Tiga pemakaian.**
1. *Perencanaan (model-predictive control, MPC).* Bayangkan beberapa urutan aksi di dalam model, pilih yang hasil bayangannya paling dekat dengan tujuan, jalankan aksi pertama saja, amati, ulangi. V-JEPA 2-AC memakai pola ini ("only execute the first action on the robot before re-planning, as in receding horizon control", arXiv 2506.09985).
2. *Melatih policy di dalam imajinasi.* Ha & Schmidhuber melatih agent "entirely inside of its own hallucinated dream generated by its world model, and transfer this policy back into the actual environment" (arXiv 1803.10122). DreamerV3 (Hafner dkk., arXiv 2301.04104) memakai satu konfigurasi untuk lebih dari 150 tugas dan menjadi algoritma pertama yang mengumpulkan berlian di Minecraft dari nol tanpa data manusia.
3. *Simulasi dan data.* Cosmos (NVIDIA, Jan 2025): "Physical AI needs to be trained digitally first. It needs a digital twin of itself, the policy model, and a digital twin of the world, the world model" (arXiv 2501.03575). Genie 3 dipakai membangkitkan dunia untuk agent SIMA (blog DeepMind, 5 Agu 2025).

**Contoh klasik: World Models (Ha & Schmidhuber, 2018).** Tiga komponen (worldmodels.github.io, dibuka):
- **V** (vision): VAE yang memampatkan frame 64×64 piksel menjadi vektor laten \(z_t\): 32 dimensi untuk Car Racing, 64 untuk Doom.
- **M** (memory): MDN-RNN, yaitu LSTM (256 unit untuk Car Racing, 512 untuk Doom) yang mengeluarkan campuran Gaussian atas \(z_{t+1}\). Inilah world model-nya.
- **C** (controller): \(a_t = W[z_t; h_t] + b\). Karena hanya ada "a mere 867 parameters", optimasinya memakai CMA-ES. Cek: aksi Car Racing 3 dimensi → \((32 + 256)\times 3 + 3 = 867\).
- Hasil: Car Racing 906 ± 21 pada 100 trial acak (CarRacing-v0 dianggap selesai bila rata-rata 900). Untuk Doom, agent yang dilatih sepenuhnya di dalam mimpi mendapat 1092 ± 556 di lingkungan asli.
- **Peringatan yang sama pentingnya:** agent menemukan "an adversarial policy" sehingga monster di dunia mimpi "never shoots a single fireball". Model yang tidak sempurna bisa **dieksploitasi** policy. Ini cikal bakal miskonsepsi "world model = paham fisika".

**World model interaktif dari model generatif.** Sejak 2024, model generatif video dipakai sebagai world model yang bisa "dimainkan":

| Model | Tanggal | Yang dinyatakan sumber primer |
|---|---|---|
| Genie (DeepMind) | 23 Feb 2024 (arXiv 2402.15391) | 11B parameter; dilatih dari ±30.000 jam video game platformer 2D tanpa label aksi (dari 200.000+ jam yang disaring); *latent action model* dengan 8 aksi laten; dynamics model 10,1B; 25 langkah MaskGIT per frame |
| GameNGen (Google) | 27 Agu 2024 (arXiv 2408.14837) | DOOM sebagai "game engine" neural; 20 frame/detik di satu TPU; PSNR prediksi frame berikutnya 29,4 |
| Genie 2 | 4 Des 2024 (blog) | dunia konsisten "for up to a minute", sebagian besar contoh 10–20 detik |
| Genie 3 | 5 Agu 2025 (blog) | real time 24 fps, 720p, konsisten "for a few minutes", memori visual ±1 menit; *promptable world events*; pratinjau riset terbatas |
| Project Genie | 29 Jan 2026 (blog Google; tanggal dari liputan) | prototipe Google Labs bertenaga Genie 3 untuk pelanggan AI Ultra di AS |
| LingBot-World (Robbyant) | 28 Jan 2026 (arXiv 2601.20540) | terbuka; horizon tingkat menit; latensi < 1 detik saat menghasilkan 16 frame/detik |
| Genie 4 | 27 Okt 2026 (blog Google) | dibangun di atas kemampuan keluarga Gemini (Gemini Omni "anchors simulations in real-world appearance"); audio native; adegan dikemudikan dengan bahasa alami; halaman model: "around a minute of continuous interaction" |

Perbedaan dengan generator video biasa: world model interaktif menghasilkan frame **satu per satu, bersyarat aksi pengguna**, jadi masa depan belum ditentukan saat frame pertama dibuat (blog Genie 3: "During the auto-regressive generation of each frame, the model has to take into account the previously generated trajectory").

**Penurunan galat bertumpuk (wajib).** Misalkan tiap langkah model menambah galat ε, dan dinamika memperbesar galat lama dengan faktor λ (untuk sistem tak linear, λ berperan seperti konstanta Lipschitz, sehingga hasilnya batas atas, bukan nilai persis):
$$e_{k+1} = \lambda\, e_k + \varepsilon,\qquad e_0 = 0.$$
Buka rekursinya:
$$e_1 = \varepsilon,\quad e_2 = \lambda\varepsilon + \varepsilon,\quad e_3 = \lambda^2\varepsilon + \lambda\varepsilon + \varepsilon,\quad\ldots,\quad e_n = \varepsilon\sum_{i=0}^{n-1}\lambda^i.$$
Deret geometri \(S = 1 + \lambda + \dots + \lambda^{n-1}\) memenuhi \(\lambda S - S = \lambda^n - 1\), sehingga
$$\boxed{e_n = \varepsilon\,\frac{\lambda^n - 1}{\lambda - 1}}\qquad(\lambda \ne 1),\qquad e_n = n\varepsilon\quad(\lambda = 1),\qquad \lim_{n\to\infty} e_n = \frac{\varepsilon}{1-\lambda}\quad(\lambda < 1).$$

Contoh angka (dijalankan, `galat.py`; rumus = simulasi rekursi sampai 1e-9):

| ε | λ | n = 1 | n = 5 | n = 10 | n = 20 | n = 50 |
|---|---|---|---|---|---|---|
| 0,01 | 1,1 | 0,01 | 0,0611 | 0,1594 | 0,5728 | 11,64 |
| 0,01 | 1,0 | 0,01 | 0,05 | 0,10 | 0,20 | 0,50 |
| 0,01 | 0,9 | 0,01 | 0,0410 | 0,0651 | 0,0878 | 0,0995 (→ 0,1) |
| 0,01 | 1,2 | 0,01 | 0,0744 | 0,2596 | 1,867 | 455,0 |
| 0,02 | 1,05 | 0,02 | 0,1105 | 0,2516 | 0,6613 | 4,187 |

Bacaan: dengan λ = 1,1, galat 1% per langkah melewati 10% setelah **8 langkah** (e₈ = 0,114) dan menjadi 57 kali ε setelah 20 langkah. Pemeriksaan pada sistem linear nyata \(s_{t+1} = 1{,}1\,s_t + a_t\) dengan model berbias +0,01 memberi selisih 0,159374 setelah 10 langkah, sama dengan rumus.

Di `lab-world-model-grid` (galat Manhattan rata-rata antara rollout model dan dunia nyata, 300 urutan aksi acak): tanpa data, galat naik dari 0,20 kotak (1 langkah) ke 1,26 kotak (12 langkah); dengan 100 transisi data, 0,08 → 0,36; dengan 400 transisi, 0. Kurva naik seiring panjang rollout, turun seiring jumlah data.

**Penawar galat bertumpuk.** (1) Loop tertutup: rencanakan ulang dari keadaan nyata (MPC). (2) Rencana pendek: horizon perencanaan kecil. (3) Potongan aksi: ACT memprediksi k aksi sekaligus sehingga "reduces the effective horizon of the task by k-fold, mitigating compounding errors" (arXiv 2304.13705). (4) Data lebih banyak di daerah yang dikunjungi policy.

**Miskonsepsi: "World model berarti model memahami fisika."** World model adalah prediktor statistik yang dilatih meniru urutan pengamatan. Genie belajar dari video tanpa mesin fisika dan tanpa label aksi. Batas yang ditulis sendiri oleh pembuatnya: Genie 3 "unable to simulate real-world locations with perfect geographic accuracy", interaksi beberapa agent masih tantangan riset; Genie 4: "visual details and object permanence can shift or drift over time". Ha & Schmidhuber menunjukkan agent bisa mengeksploitasi kesalahan model. "Terlihat masuk akal" berbeda dengan "benar secara fisika".

### 2.3 Memprediksi di ruang laten (`s-prediksi-laten`)

**Intuisi.** Untuk memutuskan apakah cangkir akan jatuh, kita tidak perlu membayangkan pola serat kayu meja. Memprediksi setiap piksel memboroskan kapasitas pada detail yang tidak bisa (dan tidak perlu) diprediksi, misalnya daun yang bergoyang. Prediksi di ruang laten hanya memprediksi *representasi* abstrak.

**Definisi.** Encoder \(E_\theta\) memetakan pengamatan ke representasi \(z_t = E_\theta(o_t)\). Prediktor \(P_\phi\) memprediksi representasi masa depan dari representasi sekarang dan aksi:
$$\hat z_{t+1} = P_\phi(z_{\le t}, a_t, s_t),\qquad \mathcal L = \lVert \hat z_{t+1} - \operatorname{sg}(z_{t+1}) \rVert_1,$$
dengan sg = stop-gradient (target tidak diturunkan). Istilah JEPA (joint-embedding predictive architecture) dan objektif umumnya dimiliki M21; di sini cukup pemakaiannya untuk perencanaan.

**V-JEPA 2 (Assran dkk., 11 Jun 2025, arXiv 2506.09985).**
- Pretraining tanpa aksi pada "over 1 million hours of internet video" dan gambar.
- Encoder terbesar ViT-g (±1B parameter; safetensors `facebook/vjepa2-vitg-fpc64-256` = 1.034.555.264 parameter, Apache-2.0). Meta menyebut model "1.2 billion-parameter" di halaman produknya.
- **V-JEPA 2-AC**: encoder dibekukan; prediktor bersyarat aksi "∼300M parameter transformer network with 24-layers, 16 heads, 1024 hidden dimension", atensi *block-causal*, dilatih dengan galat L1 pada "less than 62 hours of unlabeled robot videos from the Droid dataset".
- **Perencanaan.** Cari urutan aksi \(a_{1:T}\) yang meminimalkan energi
$$\mathcal E(a_{1:T}) = \bigl\lVert P_\phi(z_0, a_{1:T}) - z_{\text{tujuan}} \bigr\rVert_1$$
dengan Cross-Entropy Method; jalankan aksi pertama; ulangi. Aksi dibatasi dalam bola L1 berjari-jari 0,075 (±13 cm perpindahan ujung lengan per aksi).
- **Angka kunci.** Pembanding Cosmos (model video diffusion laten bersyarat aksi): 80 sampel, 10 langkah penyempurnaan, horizon 1 → **4 menit per aksi**, sehingga satu pick-and-place butuh lebih dari satu jam. V-JEPA 2-AC dengan sampel 10× lebih banyak: **16 detik per aksi**. Robot: dua lengan Franka di dua lab, zero-shot, tujuan berupa gambar.
- **Batas yang ditulis paper (§4.3 "Limitations"):** sensitif terhadap posisi kamera; perencanaan horizon panjang sulit karena "autoregressive prediction suffers from error accumulation" (galat bertumpuk, §2.2) dan ruang pencarian aksi tumbuh eksponensial terhadap horizon; tugas non-greedy seperti pick-and-place tanpa sub-goal gambar belum terpecahkan; tujuan harus diberikan sebagai gambar. (Koreksi verifikasi: "16 seconds" di paper adalah panjang klip pretraining 64 frame, bukan batas horizon prediksi.)

**Hubungan dengan WAM.** NVIDIA mendefinisikan world action model sebagai "Joint Video-Action Diffusion Transformer (DiT), that jointly predicts both future latent visual tokens and the corresponding robot actions", dan saat berjalan "derives robot commands directly from it, without ever generating full images" (glosarium NVIDIA, dibuka). Jadi WAM berada di tengah: memprediksi masa depan visual *di ruang laten* sekaligus aksinya.

**Perbandingan.**

| Aspek | Prediksi piksel (GameNGen, Genie, Cosmos Predict) | Prediksi laten (V-JEPA 2-AC) |
|---|---|---|
| Keluaran | frame yang bisa dilihat manusia | vektor representasi |
| Biaya per prediksi | tinggi (banyak langkah denoising) | rendah |
| Cocok untuk | simulasi visual, data sintetis, hiburan | perencanaan, MPC |
| Kelemahan | detail tak relevan ikut diprediksi | sulit diperiksa manusia; butuh probe/decoder terpisah |

**Miskonsepsi.** "Prediksi laten lebih rendah mutunya karena tidak menghasilkan gambar." Tujuannya berbeda: untuk memilih aksi, yang penting jarak ke tujuan di ruang representasi, bukan gambar yang indah.

### 2.4 Vision-language-action (`s-vla`)

**Intuisi.** Ambil VLM (M34) yang sudah bisa menjawab "di mana cangkir merah?". Latih lagi supaya jawabannya bukan kalimat, melainkan "gerakkan ujung lengan 2 cm ke kiri, tutup gripper". Itulah VLA.

**Definisi (sumber istilah).** Paper RT-2 (Brohan dkk., 28 Jul 2023, arXiv 2307.15818): "we express the actions as text tokens and incorporate them directly into the training set of the model in the same way as natural language tokens. We refer to such category of models as vision-language-action models (VLA)". Resepnya *co-fine-tuning*: data trajektori robot dicampur dengan tugas VLM web (VQA) supaya pengetahuan web tidak hilang.

**Masukan dan keluaran.**
- Masukan: 1–3 gambar kamera (mis. kamera kepala dan pergelangan), instruksi bahasa, sering juga *proprioception* (sudut sendi, posisi gripper).
- Keluaran: satu aksi per langkah (RT-2, OpenVLA) atau potongan aksi (π0, GR00T, Gemini Robotics).
- Ruang aksi RT-2: perpindahan posisi dan rotasi ujung lengan 6-DoF, tingkat bukaan gripper, dan perintah diskret "terminate" → 8 bilangan bulat, ditulis sebagai string `"terminate Δpos_x Δpos_y Δpos_z Δrot_x Δrot_y Δrot_z gripper_extension"`.

**Garis keturunan.**
- **RT-1** (13 Des 2022, arXiv 2212.06817): Transformer 35M parameter (bukan VLM), 130 ribu episode dari 13 robot selama 17 bulan, 744 tugas; 3 Hz; aksi 11 dimensi (7 lengan, 3 basis, 1 mode), 256 bin per dimensi.
- **RT-2** (Jul 2023): PaLI-X 55B dan PaLM-E 12B; versi 55B berjalan 1–3 Hz, versi 5B ±5 Hz, dilayani dari cloud; 6.000 trial evaluasi; muncul generalisasi semantik (mis. meletakkan benda di atas angka atau ikon tertentu yang tidak ada di data robot).
- **OpenVLA** (Kim dkk., 13 Jun 2024, arXiv 2406.09246): 7B (safetensors 7.541.237.184 parameter), Llama 2 + encoder visual gabungan DINOv2 dan SigLIP, 970 ribu demonstrasi dari Open X-Embodiment; mengungguli RT-2-X (55B) sebesar 16,5 poin absolut pada 29 tugas dengan 7× lebih sedikit parameter; ±6 Hz di satu RTX 4090 tanpa kuantisasi atau kompilasi. Lisensi MIT.

**Hubungan dengan VLM.** Backbone sama (patch gambar → token → LLM; M34). Yang ditambah: cara menulis aksi (token aksi, §2.5, atau kepala aksi kontinu, §2.6), data trajektori robot, dan tuntutan waktu nyata.

**Miskonsepsi: "VLA hanyalah chatbot yang dipasang di robot."** (1) Keluarannya vektor aksi pada 3–200 Hz, bukan paragraf. (2) Ia dilatih ulang pada trajektori robot; VLM saja tidak tahu cara menerjemahkan "ambil" menjadi torsi. (3) Ia berjalan dalam loop tertutup dengan batas latensi; Gemini Robotics memecah sistem menjadi backbone di cloud dan dekoder aksi lokal justru karena itu. (4) Vendor memisahkan model penalaran (Gemini Robotics-ER: "a vision language model (VLM) that acts as our agent") dari VLA yang mengeluarkan perintah motor.

### 2.5 Token aksi (`s-token-aksi`)

**Intuisi.** LLM hanya bisa memilih token dari kosakata. Supaya LLM bisa "menulis" aksi kontinu, rentang tiap dimensi aksi dipotong menjadi B kotak (bin), dan tiap kotak diberi satu token. Aksi menjadi "bahasa lain".

**Definisi.** Untuk dimensi d dengan rentang \([lo_d, hi_d]\) dan B bin seragam, lebar bin \(\Delta_d = (hi_d - lo_d)/B\):
$$i_d = \min\!\Bigl(\Bigl\lfloor \frac{\operatorname{clip}(a_d) - lo_d}{\Delta_d}\Bigr\rfloor,\; B-1\Bigr),\qquad \hat a_d = lo_d + \bigl(i_d + \tfrac12\bigr)\Delta_d .$$

**Hitungan wajib.**
- Token per langkah = D (satu token per dimensi); token per potongan H langkah = D·H; token per detik pada frekuensi kendali f = D·f.
- Ukuran kosakata aksi = B; informasi per dimensi = \(\log_2 B\) bit (8 bit untuk 256 bin).
- **Galat kuantisasi maksimum** (untuk \(a\) di dalam rentang) = jarak terjauh ke pusat bin = \(\Delta/2 = (hi - lo)/(2B)\). Di luar rentang, nilai di-clip, jadi galatnya tidak terbatas.
- Contoh: rentang [−1, 1], B = 256 → Δ = 0,0078125, galat maks 0,00390625. B = 16 → galat maks 0,0625. B = 4 → 0,25.
- Contoh token: aksi 7 dimensi pada 50 Hz → 350 token/detik; potongan 1 detik = 350 token. Lengan ganda 14 dimensi pada 50 Hz → 700 token/detik (angka "naive" di Tabel I FAST).
- Kecepatan: OpenVLA ±6 Hz dengan 7 token per aksi ≈ 42 token/detik (turunan dari angka paper, bukan angka paper). Kendali 50 Hz untuk 7 dimensi butuh 350 token/detik: autoregresif biasa tidak sanggup, itulah sebabnya VLA token klasik berjalan pada 1–6 Hz.

Contoh terkomputasi (dijalankan, `diskret.py`, sinyal \(a(t) = 0{,}6\sin(2\pi\,0{,}5\,t) + 0{,}3\sin(2\pi\,1{,}3\,t + 0{,}7)\), 2 detik):

| f | B | RMSE | galat maks | batas 1/B |
|---|---|---|---|---|
| 5 Hz | 4 | 0,108336 | 0,180464 | 0,25 |
| 5 Hz | 256 | 0,002408 | 0,003551 | 0,003906 |
| 50 Hz | 16 | 0,034026 | 0,061572 | 0,0625 |
| 50 Hz | 256 | 0,002403 | 0,003881 | 0,003906 |

**Detail OpenVLA (dibaca dari paper dan kode).** Paper: tiap dimensi dibagi 256 bin dengan lebar "uniformly divide the interval between the 1st and 99th quantile of the actions in the training data" (kuantil, bukan min–max, supaya outlier tidak memperlebar bin); token aksi menimpa "the 256 least used tokens in the Llama tokenizer's vocabulary (which corresponds to the last 256 tokens)". Kode `prismatic/vla/action_tokenizer.py` (dibuka): aksi yang sudah dinormalisasi ke [−1, 1] dibagi dengan `np.linspace(-1, 1, 256)`, yaitu 256 *tepi*, sehingga hanya ada **255 interval** dan 255 pusat bin; komentar kode sendiri menjelaskan kasus tepi ini. Galat maks efektif = 1/255 = 0,0039216 (dicek numerik). Detail kecil, tetapi contoh bagus bahwa "256 bin" di paper ≠ implementasi.

**Potongan aksi (action chunking).** ACT (Zhao dkk., Apr 2023, arXiv 2304.13705) memprediksi k aksi sekaligus. Pada ablasi mereka, keberhasilan naik dari 1% (k = 1) ke 44% (k = 100). Teleoperasi dan perekaman berjalan 50 Hz; model ±80M parameter; 6 tugas halus dengan 80–90% sukses dari hanya 10 menit (50 demonstrasi) per tugas. *Temporal ensembling* merata-ratakan potongan yang tumpang-tindih dengan bobot \(w_i = \exp(-m\,i)\).

**FAST (Pertsch dkk., 16 Jan 2025, arXiv 2501.09747).** Masalah: pada frekuensi tinggi, token aksi berurutan sangat mirip, sehingga "marginal information content" tiap token mendekati nol dan pelatihan next-token melambat. Solusi:
1. normalisasi tiap dimensi (kuantil 1% dan 99% → [−1, 1]);
2. DCT per dimensi sepanjang potongan;
3. kalikan skala (10) lalu bulatkan → matriks koefisien jarang;
4. ratakan dengan koefisien frekuensi rendah semua dimensi lebih dulu;
5. BPE dengan kosakata 1024.

Tabel I FAST (potongan 1 detik, token rata-rata):

| Dataset | D | f | naif (= D·f) | FAST | kompresi |
|---|---|---|---|---|---|
| BridgeV2 | 7 | 5 Hz | 35 | 20 | 1,75 |
| DROID | 7 | 15 Hz | 105 | 29 | 3,6 |
| Bussing | 7 | 20 Hz | 140 | 28 | 5,0 |
| Shirt Fold | 14 | 50 Hz | 700 | 53 | 13,2 |

Ilustrasi kursus (dijalankan, `ekstra.py`, bukan angka paper): sinyal uji di atas, potongan 1 detik pada 50 Hz, DCT ortonormal, skala 10 → hanya **8 dari 50** koefisien bukan nol; rekonstruksi RMSE 0,0145. Dengan FAST + π0, model autoregresif menyamai π0 difusi pada 10 ribu jam data dengan waktu pelatihan hingga 5× lebih singkat (klaim paper).

**Miskonsepsi.** "Makin banyak bin makin baik." Resolusi naik hanya log₂B bit per dimensi, sementara frekuensi tinggi melipatgandakan panjang sekuens. Kompromi sebenarnya ada pada *resolusi × panjang sekuens × laju dekode*.

### 2.6 Action expert kontinu dengan flow matching (`s-action-expert`)

**Intuisi.** Alih-alih menulis aksi digit demi digit, model "memahat" seluruh potongan aksi dari noise: mulai dari vektor acak, lalu dalam beberapa langkah digeser menuju potongan aksi yang masuk akal. Teori umum flow matching dan kepala diffusion dibahas di M36; di sini fokus pada pemakaiannya untuk aksi.

**π0 (Black dkk., 31 Okt 2024, arXiv 2410.24164; RSS 2025).**
- Backbone VLM diinisialisasi dari PaliGemma; ditambah "300M parameters for the action expert (which is initialized from scratch) for a total of 3.3 billion parameters". Action expert diperkecil ke width 1024, mlp_dim 4096.
- Action expert = bobot terpisah untuk token keadaan robot dan token aksi di dalam Transformer yang sama (paper menyebutnya mirip mixture of experts dua "expert"); token aksi berisik bisa melihat seluruh prefiks gambar + bahasa + keadaan.
- Potongan aksi \(\mathbf A_t = [a_t, \dots, a_{t+H-1}]\) dengan **H = 50**.
- Dilatih pada "over 10,000 hours of robot data" + dataset terbuka OXE, dari robot satu lengan, dua lengan, dan manipulator bergerak.

**Rumus flow matching untuk aksi (versi arXiv v4).** Ambil noise \(\epsilon\sim\mathcal N(0, I)\) dan waktu \(\tau\in[0,1]\):
$$\mathbf A^\tau = \tau\,\mathbf A + (1-\tau)\,\epsilon,\qquad \mathbf u(\mathbf A^\tau\mid\mathbf A) = \mathbf A - \epsilon,\qquad \mathcal L = \mathbb E\,\bigl\lVert \mathbf v_\theta(\mathbf A^\tau, \mathbf o) - \mathbf u \bigr\rVert^2 .$$
Turunan: \(\frac{d\mathbf A^\tau}{d\tau} = \mathbf A - \epsilon\), jadi target kecepatan adalah arah lurus dari noise ke data. τ diambil dari distribusi beta bergeser \(p(\tau) = \mathrm{Beta}(\tfrac{s-\tau}{s}; 1{,}5, 1)\) dengan s = 0,999, yang menekankan τ kecil (lebih berisik). Inferensi: integrasi Euler dari τ = 0 (noise) ke τ = 1 dengan δ = 0,1 (**10 langkah**):
$$\mathbf A^{\tau+\delta} = \mathbf A^\tau + \delta\,\mathbf v_\theta(\mathbf A^\tau, \mathbf o).$$
Catatan konvensi: kode openpi (`src/openpi/models/pi0.py`, dibuka) memakai arah waktu terbalik, "where t=1 is noise and t=0 is the target": \(x_t = t\,\epsilon + (1-t)\,A\), \(u_t = \epsilon - A\), integrasi dari t = 1 dengan dt = −1/10, dan \(t \sim \mathrm{Beta}(1{,}5; 1)\cdot 0{,}999 + 0{,}001\). Kedua konvensi setara; yang salah adalah mencampurnya dalam satu halaman.

**Anggaran waktu π0 (Tabel I paper, RTX 4090).** Encoder gambar 14 ms; forward pengamatan 32 ms (prefiks dihitung sekali dan KV cache-nya dipakai ulang); 10 forward aksi 27 ms; total on-board **73 ms**; off-board 86 ms (13 ms jaringan). Robot UR5e dan Franka berjalan 20 Hz dengan inferensi tiap 0,8 detik (setelah 16 aksi); robot lain 50 Hz dengan inferensi tiap 0,5 detik (setelah 25 aksi). Potongan dijalankan open-loop; *temporal ensembling* dicoba dan "hurt policy performance".

**Contoh angka flow (dijalankan, `ekstra.py`).**
- Target tunggal A = 0,8, noise ε = −1,2: kecepatan konstan A − ε = 2, sehingga 10 langkah Euler δ = 0,1 tiba tepat di 0,8.
- Data dua mode A ∈ {−0,5; +0,5} (peluang sama): kecepatan optimal \(v^*(x,\tau) = \mathbb E[A - \epsilon \mid A^\tau = x]\). Dari x₀ = [−1; −0,2; 0,3; 1,5]: **1 langkah** → [0; 0; 0; 0] (semua runtuh ke rata-rata, yaitu posisi gripper di tengah dua pilihan yang sama-sama salah); 2 langkah → [−0,2311; −0,0498; 0,0744; 0,3176]; **10 langkah** → [−0,5; −0,5; 0,5; 0,5].

**Mengapa gerakannya lebih halus dan lebih tepat.**
1. *Kontinu*: tidak ada tangga kuantisasi.
2. *Satu potongan sekaligus*: 50 aksi 50 Hz dihasilkan dalam ±73 ms, bukan D·H token satu per satu.
3. *Multimodal*: flow/diffusion bisa mewakili beberapa cara benar (ambil dari kiri atau kanan) tanpa merata-ratakannya; regresi L2 biasa akan memilih rata-rata. Diffusion Policy (Chi dkk., arXiv 2303.04137) menyebut keunggulan ini "gracefully handling multimodal action distributions".
4. *Tetap ada sambungan antarpotongan*: potongan baru bisa melompat dari potongan lama. π0.7 memakai *training-time real-time chunking* (RTC) dan mensimulasikan tunda 0–12 langkah (maks 240 ms pada robot 50 Hz) saat pelatihan.

**Penerus dan kerabat (semua dinyatakan resmi oleh pembuatnya).**
- **π0-FAST** (Jan 2025): π0 autoregresif dengan token FAST.
- **π0.5** (22 Apr 2025, arXiv 2504.16054): co-training data heterogen (beberapa robot, prediksi subtugas semantik, data web) → membersihkan dapur atau kamar tidur "in entirely new homes"; bobot dirilis di openpi (Sep 2025), dilatih dengan *knowledge insulation*; repositori hanya mendukung kepala flow matching.
- **π\*0.6** (18 Nov 2025, arXiv 2511.14759): RECAP (RL with Experience and Corrections via Advantage-conditioned Policies); pada tugas tersulit "more than doubles task throughput and roughly halves the task failure rate".
- **π0.7** (16 Apr 2026, arXiv 2604.15483): "a 5B-parameter VLA consisting of a 4B VLM backbone, a MEM-style video history encoder and a 860M parameter action expert"; backbone Gemma3 4B; potongan 50 aksi; dikondisikan bahasa, metadata episode (kecepatan, kualitas, label kesalahan), dan gambar subgoal dari world model ringan berbasis BAGEL; inferensi *varian minimal* π0.7 turun ke 38 ms dengan 3 kamera, 5 langkah denoising, dan RTC saat latih.
- **GR00T N1** (NVIDIA, 18 Mar 2025, arXiv 2503.14734): DiT flow matching, K = 4 langkah, potongan H = 16, 63,9 ms per potongan di L40.
- **SmolVLA** (Hugging Face, 2 Jun 2025, arXiv 2506.01844): "Flow matching action expert" dengan blok cross-attention dan self-attention berselang; 450M parameter (safetensors 450.046.176), Apache-2.0.

**Miskonsepsi.** "Action expert = model terpisah yang dipanggil VLM." Pada π0, action expert adalah bobot tambahan di dalam satu Transformer yang dilatih bersama; yang terpisah hanya parameter untuk token aksi.

### 2.7 Arsitektur dua sistem (`s-dua-sistem`)

**Intuisi.** Pengemudi berpikir lambat ("belok kiri di perempatan berikut") dan bereaksi cepat (koreksi setir puluhan kali per detik). Helix dan GR00T N1 memakai istilah System 1 dan System 2 untuk pembagian ini (metafora dari psikologi Kahneman).

**Bentuk umum.** Sistem 2: VLM besar, memahami adegan dan instruksi, berjalan f₁ Hz. Sistem 1: policy kecil, mengubah keluaran Sistem 2 menjadi aksi motor pada f₂ Hz.

**Hitungan wajib (anggaran waktu).**
- Langkah kendali per keputusan perencana: \(N = f_2/f_1\).
- Bila perencana butuh latensi L detik, keluaran yang dipakai pengendali selalu "berumur" antara L dan \(P + L\), dengan periode efektif \(P = \max(1/f_1, L)\) untuk perencana tunggal.
- Bila antarmukanya **potongan aksi** berisi H langkah yang bercap waktu sejak pengamatan, pengendali tidak pernah kehabisan rencana (keadaan tunak) bila
$$\frac{1}{f_1} + L \le \frac{H}{f_2}.$$
Turunan: potongan ke-k dihitung dari pengamatan di \(t_k\), berlaku sampai \(t_k + H/f_2\); potongan berikutnya diminta di \(t_k + 1/f_1\) dan tiba di \(t_k + 1/f_1 + L\). Tidak ada celah bila waktu tiba itu tidak melewati akhir potongan lama.

**Contoh angka (sumber + hitungan).**

| Sistem | f₁ | f₂ | Hitungan |
|---|---|---|---|
| Helix (Figure, 20 Feb 2025) | S2 7–9 Hz | S1 200 Hz | N = 200/9 ≈ 22 sampai 200/7 ≈ 29 |
| GR00T N1 (NVIDIA, Mar 2025) | S2 10 Hz (L40) | S1 120 Hz | N = 12 |
| π0 (PI, Okt 2024) | inferensi tiap 0,5 s | 50 Hz | 25 aksi per potongan dijalankan; latensi 73 ms = 3,65 tick kendali |
| Gemini Robotics (Mar 2025) | backbone cloud < 160 ms | efektif 50 Hz | latensi end-to-end ±250 ms = 12,5 tick |
| π0.7 (Apr 2026) | — | 50 Hz (UR5e 20 Hz) | tunda 0–12 langkah = ≤ 240 ms disimulasikan saat latih |

Contoh syarat potongan: π0 dengan f₁ = 2 Hz, L = 0,073 s, H = 50, f₂ = 50: 0,5 + 0,073 = 0,573 ≤ 1,0 → aman. Bila f₁ diturunkan ke 0,8 Hz: 1,25 + 0,073 = 1,323 > 1,0 → pengendali kosong ±26% waktu (simulasi `duasistem.py`: 0,2621).

**Variasi desain (dinyatakan resmi).**
- *Helix*: S2 (VLM 7B "open-source, open-weight", tidak disebut namanya) memadatkan maksud tugas menjadi "a single continuous latent vector" untuk S1 (transformer 80M); gradien mengalir dari S1 ke S2 (dilatih bersama); 35 DoF (pergelangan, torso, kepala, jari) pada 200 Hz; dua GPU embedded berdaya rendah di robot.
- *GR00T N1*: DiT (Sistem 1) melakukan cross-attention ke embedding VLM Eagle-2; untuk GR00T-N1-2B dipakai representasi **layer ke-12** ("middle-layer instead of final-layer ... faster inference speed and higher downstream policy success rate").
- *Gemini Robotics*: "a VLA backbone hosted in the cloud ... and a local action decoder running on the robot's onboard computer"; dekoder lokal menutupi latensi backbone.
- *Gemini Robotics 1.5 (25 Sep 2025) dan 2 (30 Jul 2026)*: model ER (VLM) sebagai "high-level brain" memberi instruksi bahasa langkah demi langkah ke VLA; Gemini Robotics 1.5 "thinks before taking action".
- *Inferensi asinkron (SmolVLA)*: klien meminta potongan baru saat sisa antrean \(|\mathbf A_t|/n < g\), \(g\in(0,1)\); mode sinkron membuat antrean kosong selama latensi pulang-pergi, "leaving the robot incapable of acting".

**Miskonsepsi.** "Dua sistem berarti dua model yang saling mengobrol dengan teks." Bisa teks (Gemini Robotics ER + VLA), bisa vektor laten yang dilatih end-to-end (Helix), bisa embedding layer tengah (GR00T).

### 2.8 Dari mana data robot berasal (`s-data-robot`)

**Mengapa langka.** "Unlike the digital realms of words and pixels, no Internet of humanoid robot datasets exist for large-scale pre-training" (GR00T N1). Data robot harus direkam secara fisik, berjalan dalam waktu nyata, dan tiap robot punya ruang aksi berbeda (π0 mengisi nol vektor aksi robot berdimensi rendah; GR00T N1.7 memperluas dimensi keadaan/aksi dari 29 ke 132 dan memakai ruang aksi end-effector relatif yang sama untuk robot dan manusia).

**Sumber dan contoh bersumber.**

| Sumber | Cara kerja | Contoh dan ukuran |
|---|---|---|
| Teleoperasi | operator menggerakkan robot (leader–follower, VR); robot merekam gambar + aksi | ALOHA/ACT 50 Hz, 50 demo per tugas; Helix ±500 jam; π0 ±10.000 jam; RT-1 130 ribu episode / 17 bulan |
| Antarmuka genggam/wearable | manusia memakai gripper genggam atau sarung tangan yang meniru tangan robot | UMI (arXiv 2402.10329); GR00T 2: 10.184 jam demo UMI di 2.897 tugas |
| Dataset gabungan | menyatukan banyak dataset lab ke format sama | Open X-Embodiment: 1M+ trajektori, 22 embodiment, 60 dataset dari 34 lab, 527 skill (160.266 tugas); DROID: 76 ribu trajektori = 350 jam, 564 adegan, 84 tugas, 12 bulan; AgiBot World: > 1 juta trajektori, 217 tugas |
| Simulasi | latih di simulator, pindahkan ke dunia nyata | domain randomization (Tobin dkk. 2017): detektor yang hanya dilatih gambar sintetis bertekstur acak akurat 1,5 cm di dunia nyata |
| Trajektori sintetis dari model generatif | world model/video model membangkitkan data | GR00T N1 "neural trajectories"; Cosmos sebagai pembangkit data sintetis |
| Video manusia | video egosentris tanpa label aksi | Ego4D 3.670 jam; GR00T N1.7: 20 ribu jam EgoScale; GR00T 2: 402.730 jam |
| Data deployment dan RL | rollout robot sendiri + koreksi manusia | π\*0.6 RECAP; π0.7 memakai data evaluasi berlabel metadata kualitas |
| Data skala industri | jaringan pengumpul data | GEN-0: "over 270,000 hours of real-world diverse manipulation data, growing at a rate of 10,000 hours a week" (klaim perusahaan, 4 Nov 2025) |

**Sim-to-real.** Celah antara simulator dan dunia nyata (gesekan, cahaya, tekstur, kelenturan) disebut *reality gap*. Domain randomization mengacak simulator sehingga "the real world may appear to the model as just another variation" (arXiv 1703.06907).

**Skala dibanding LLM (ilustrasi kursus, bukan angka sumber).** 10.000 jam pada 50 Hz = 1,8·10⁹ langkah; dengan token naif 14 per langkah = 2,52·10¹⁰ token. Pretraining Qwen3 ±36T token (FACTS-RISET R15) → ±1.400× lebih banyak. Bahkan 270.000 jam GEN-0 (asumsi sama) ≈ 6,8·10¹¹ token. Asumsi 50 Hz dan 14 dimensi diberi label di halaman.

**Miskonsepsi.** "Simulasi menyelesaikan masalah data." Simulasi murah tetapi meninggalkan reality gap; video manusia melimpah tetapi tidak berisi aksi robot; teleoperasi akurat tetapi mahal. Sistem 2026 mencampur ketiganya.

### 2.9 Status bidang pada 24 Des 2026 (`s-status-embodied`)

**Yang sudah bekerja (dinyatakan resmi, dengan protokol penulisnya).** Model terbuka bisa di-fine-tune untuk tugas meja yang terstruktur: OpenVLA-OFT menaikkan rata-rata LIBERO dari 76,5% ke 97,1% dan throughput aksi 26× (arXiv 2502.19645); GR00T N1.7 berjalan ±40 Hz di RTX PRO 6000 Blackwell dan ±28 Hz di Jetson AGX Thor (README). Benchmark simulasi seperti LIBERO mulai jenuh.

**Yang masih terbatas (ditulis sendiri oleh pembuatnya).**
- Gemini Robotics 2: "the multi-finger dexterous manipulation remains challenging".
- GR00T 2: pada pemilahan sampah dengan tanda visual, robot Dexter "rarely complete the full task, which is the current limit of the system".
- openpi (π0): "π0 may or may not work for you".
- Genie 4: drift, teks, agent ganda, ±1 menit interaksi.

**Produk dan uang (dilaporkan media, bukan sumber primer).** 1X membuka pre-order humanoid rumah NEO (Okt 2025) seharga US$20.000 atau US$499/bulan; untuk tugas kompleks, teleoperator manusia mengambil alih dengan izin pemilik, dan CEO-nya mengakui "much of the work will be done by teleoperators in the beginning" (Engadget). AMI Labs (Yann LeCun) mengumpulkan ±US$1,03 miliar untuk world model berbasis JEPA (TechCrunch, Mar 2026).

**Kotak "Cara membaca klaim embodied"** (aturan praktis): (1) berapa trial, berapa tugas, siapa yang memilih tugas; (2) otonom atau teleoperasi, dipercepat atau real time; (3) robot dan lingkungan pernah dilihat saat latih atau tidak; (4) angka dari vendor atau pihak ketiga; (5) protokol sama atau tidak sebelum membandingkan.

**Miskonsepsi: "Robot humanoid sudah bisa mengerjakan apa saja karena LLM sudah pintar."** Kecerdasan bahasa tidak memberi data aksi, tangan yang terampil, latensi rendah, atau jaminan keselamatan. Vendor terdepan sendiri menulis batasnya (di atas). **Miskonsepsi: "Video demo mencerminkan keandalan sehari-hari."** Demo memilih percobaan terbaik; angka sukses biasanya dari 10–20 trial per tugas (mis. V-JEPA 2-AC: 10 trial; GR00T 2: 20 trial per tugas); sebagian produk masih bersandar pada teleoperasi.

## 3. Detail arsitektur & layer

Modul ini tidak membedah satu arsitektur sampai tensor; yang dibutuhkan builder adalah tabel komponen yang angkanya bersumber. Sel "—" berarti tidak dinyatakan sumber. Jumlah parameter dari metadata safetensors Hugging Face (`safetensors.total`, dibaca lewat API 24 Des 2026) diberi tanda (HF).

### 3.1 World Models (Ha & Schmidhuber 2018), konfigurasi Car Racing

| Komponen | Operasi | Hyperparameter | Keluaran | Parameter |
|---|---|---|---|---|
| V: VAE encoder | konvolusi → \(\mu, \sigma\) → sampel z | input 64×64×3 | \(z_t\in\mathbb R^{32}\) | — |
| V: VAE decoder | 4 lapis dekonvolusi | — | frame 64×64×3 (untuk "mimpi") | — |
| M: MDN-RNN | LSTM + mixture density | 256 unit; kovarians diagonal | \(h_t\in\mathbb R^{256}\), campuran Gaussian atas \(z_{t+1}\) | — |
| C: controller | linear \(W[z_t; h_t] + b\) | aksi 3 dimensi | \(a_t\in\mathbb R^3\) | **867** = 288·3 + 3 |

### 3.2 VLA token: RT-1, RT-2, OpenVLA

| Model | Backbone | Masukan | Keluaran per langkah | Laju | Parameter |
|---|---|---|---|---|---|
| RT-1 | EfficientNet berkondisi FiLM + TokenLearner + Transformer decoder | gambar + instruksi | 11 token (7 lengan, 3 basis, 1 mode), 256 bin | 3 Hz | 35M |
| RT-2-PaLI-X | VLM PaLI-X | gambar + instruksi | 8 token bilangan bulat (token angka bawaan PaLI-X) | 1–3 Hz (cloud) | 55B (versi 5B ±5 Hz) |
| OpenVLA | Prismatic: DINOv2 + SigLIP → proyektor → Llama 2 7B | 1 gambar + instruksi | 7 token (Δpos 3, Δrot 3, gripper), 256 token terakhir kosakata Llama | ±6 Hz (RTX 4090, bf16) | 7.541.237.184 (HF) |

### 3.3 VLA dengan action expert

| Model | Bagian | Detail | Parameter |
|---|---|---|---|
| π0 | backbone VLM | inisialisasi PaliGemma | ±3B |
| | action expert | width 1024, mlp_dim 4096; token keadaan + H = 50 token aksi | ±300M |
| | keluaran | potongan 50 × d aksi, 10 langkah Euler | total 3,3B (paper); port `lerobot/pi0_base` 3.501.372.176 (HF) |
| π0.5 | sama dengan π0 + prediksi subtugas | co-training, knowledge insulation | port `lerobot/pi05_base` 3.616.757.520 (HF) |
| π0.7 | backbone | Gemma3 4B; gambar 448×448; encoder riwayat video gaya MEM | ±4B |
| | action expert | flow matching, adaptive RMSNorm untuk waktu, 50 token aksi | 860M |
| | total | — | ±5B (paper); bobot tidak tersedia di openpi |
| GR00T N1-2B | Sistem 2 | Eagle-2 (LLM dari SmolLM2), embedding layer ke-12, 10 Hz di L40 | 1,34B |
| | Sistem 1 | DiT flow matching, cross-attention ke token VLM, K = 4, H = 16 | — |
| | total | 63,9 ms per potongan 16 aksi (L40, bf16) | 2,2B (paper); 2.190.019.826 (HF) |
| GR00T N1.7-3B | Sistem 2 | Cosmos-Reason2-2B (arsitektur Qwen3-VL), `select_layer` 12 | ±2B |
| | Sistem 1 | DiT flow matching; README: 16 lapis (N1.6: 32); dimensi keadaan/aksi 132; `action_horizon` 40 | — |
| | total | ±40 Hz RTX PRO 6000 Blackwell, ±28 Hz Jetson AGX Thor (TensorRT) | 3.144.016.000 (HF) |
| SmolVLA | backbone | SmolVLM-2, sebagian layer dilewati, token visual minimal | — |
| | action expert | cross-attention dan self-attention berselang, flow matching | — |
| | total | — | 450.046.176 (HF) |
| Helix | S2 | VLM 7B terbuka (tidak disebut), 7–9 Hz, keluaran satu vektor laten | 7B |
| | S1 | transformer visuomotor bersyarat laten, 200 Hz, 35 DoF | 80M |
| Gemini Robotics | backbone | distilasi Gemini Robotics-ER di cloud, < 160 ms | tidak diungkap |
| | dekoder lokal | di komputer robot; end-to-end ±250 ms; efektif 50 Hz | tidak diungkap |

### 3.4 World model laten dan WAM

| Model | Komponen | Detail | Parameter |
|---|---|---|---|
| V-JEPA 2 | encoder | ViT-g/16, pretraining > 1 juta jam video | 1.034.555.264 (HF); Meta: "1.2 billion" (model) |
| V-JEPA 2-AC | prediktor | 24 layer, 16 head, hidden 1024, GELU, atensi block-causal; masukan fitur patch + aksi + keadaan ujung lengan; loss L1 | ±300M |
| | perencana | CEM, energi L1 ke representasi tujuan, aksi dalam bola L1 r = 0,075 | — |
| Genie | tokenizer video | spatiotemporal, video 160×90 10 FPS | — |
| | latent action model | patch 16, codebook embedding 32, **8 kode** | 300M |
| | dynamics model | autoregresif MaskGIT, 25 langkah/frame, suhu 2 | 10,1B (total 11B) |
| DreamZero | WAM | video diffusion autoregresif dari backbone image-to-video; kendali tertutup 7 Hz | 14B |
| GR00T 2 | WAM | satu DiT men-denoise video masa depan + potongan aksi; kepala kecil per robot; resolusi 320×224; riwayat 0,8 s | Lightning: 2B ("smaller joint video–action transformer"), 124 ms per prediksi di Jetson Thor |
| Cosmos 3 | mixture-of-transformers | transformer penalaran + transformer generasi; teks, gambar, video, suara, aksi | Nano 15.750.057.456 (HF), Super 64.615.003.632 (HF) |

### 3.5 Struktur data lintas lab (setara arsitektur)

- **Transisi** \((s, a, s')\): satu baris data world model tabular (`lab-world-model-grid`).
- **Potongan aksi** `float[H][D]`: H langkah × D dimensi; untuk token: `int[H][D]` indeks bin (`lab-token-aksi`).
- **Lintasan sendi** `float[T][3]` pada 50 Hz → FK → `float[T][3]` posisi ujung lengan (`lab-lengan-3d`).
- **Rencana bercap waktu** `{obs_tick, tiba_tick, akhir_tick}` (`lab-dua-sistem`).
- **Baris tabel embodied** (lihat skema sidecar §7.5).

## 4. Kode terverifikasi & referensi fungsi

**Kartu fungsi.** Spesifikasi M37 menulis `"fns": []` ("Tidak ada kartu fungsi wajib"). Tidak ada API library yang perlu dikartukan. Semua kode di bawah hanya memakai Python standar + numpy (+ scipy untuk DCT ilustrasi), dijalankan di `.work/venv` (Python 3.12, numpy 2.5.5, scipy 1.18.1) pada 24 Des 2026. RNG memakai replika mulberry32 `project/llm_mini/rng.py` (kelas `Rng`, metode `uniform()`, `normal()`, `int(a, b)`) supaya vektor uji identik dengan `IMG.rng` di JavaScript.

### 4.1 World model tabular di dunia kotak — **[dijalankan]** (`code/grid.py` → dasar `code/world_model_tabular.py`)

```python
from collections import deque
from vai_rng import Rng            # = project/llm_mini/rng.py

MAP = ["....#G",
       ".#....",
       ".#.A#.",
       "..IA..",
       ".#IA#.",
       "S..A.."]                     # baris y=0 di atas; '#' dinding, 'I' es, 'A' angin
H_, W_ = len(MAP), len(MAP[0])
ACT = [(0, -1), (1, 0), (0, 1), (-1, 0)]          # 0 atas, 1 kanan, 2 bawah, 3 kiri
def cell(x, y): return MAP[y][x]
def bebas(x, y): return 0 <= x < W_ and 0 <= y < H_ and cell(x, y) != '#'
START, GOAL = (0, 5), (5, 0)
FREE = [(x, y) for y in range(H_) for x in range(W_) if bebas(x, y) and (x, y) != GOAL]

def real_step(s, a):                      # dinamika dunia sebenarnya (disembunyikan dari model)
    if s == GOAL: return s
    x, y = s; dx, dy = ACT[a]; moved = False
    if bebas(x + dx, y + dy): x, y = x + dx, y + dy; moved = True
    if moved and cell(x, y) == 'I' and bebas(x + dx, y + dy): x, y = x + dx, y + dy   # es: +1 kotak
    if (x, y) != GOAL and cell(x, y) == 'A' and bebas(x, y - 1): y -= 1             # angin: naik 1
    return (x, y)

def naive_step(s, a):                     # prior "fisika naif": tahu dinding, tidak tahu es/angin
    if s == GOAL: return s
    x, y = s; dx, dy = ACT[a]
    return (x + dx, y + dy) if bebas(x + dx, y + dy) else (x, y)

def collect(n, seed, slip=0.0):           # 4 bilangan acak per sampel, selalu (agar urutan RNG sama di JS)
    r = Rng(seed); data = []
    for _ in range(n):
        s = FREE[r.int(0, len(FREE) - 1)]; a = r.int(0, 3); u = r.uniform(); v = r.uniform()
        a_real = ((a + 1) % 4 if v < 0.5 else (a + 3) % 4) if u < slip else a
        data.append((s, a, real_step(s, a_real)))
    return data

class TabularModel:                       # hitung transisi, tanpa jaringan
    def __init__(self, data):
        self.c = {}
        for s, a, s2 in data:
            d = self.c.setdefault((s, a), {}); d[s2] = d.get(s2, 0) + 1
    def predict(self, s, a):              # argmax hitungan; seri -> (x, y) terkecil; belum terlihat -> prior naif
        if s == GOAL: return s
        d = self.c.get((s, a))
        if not d: return naive_step(s, a)
        best = max(d.values()); return min(k for k, v in d.items() if v == best)

def bfs_plan(model, start):               # rencana terpendek DI DALAM model; urutan aksi 0..3
    prev = {start: None}; q = deque([start])
    while q:
        s = q.popleft()
        if s == GOAL: break
        for a in range(4):
            s2 = model.predict(s, a)
            if s2 not in prev: prev[s2] = (s, a); q.append(s2)
    if GOAL not in prev: return None
    plan, s = [], GOAL
    while prev[s] is not None: s, a = prev[s]; plan.append(a)
    return plan[::-1]
```

Keluaran nyata, sebagian baris (seed data 7; `acc` = fraksi 116 pasangan (s, a) yang diprediksi benar; `div_step` = langkah pertama prediksi ≠ kenyataan; `mpc` = rencanakan ulang tiap langkah dari keadaan nyata):

```text
FREE cells: 29 pasangan (s,a): 116 START (0, 5) GOAL (5, 0)
n=  0 cov=0.000 acc=0.810 plan=^^>>^^>>>^ len=10 pred_end=(5, 0) real_end=(3, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
n= 10 cov=0.086 acc=0.828 plan=^^>>>^>>^ len=9 pred_end=(5, 0) real_end=(3, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
n= 25 cov=0.181 acc=0.862 plan=^^>>^>>>^ len=9 pred_end=(5, 0) real_end=(5, 0) div_step=4 mpc_steps=8 mpc_end=(5, 0)
n=100 cov=0.578 acc=0.931 plan=^^>>^>>^ len=8 pred_end=(5, 0) real_end=(5, 0) div_step=None mpc_steps=8 mpc_end=(5, 0)
n=400 cov=0.957 acc=1.000 plan=^^>>^>>^ len=8 pred_end=(5, 0) real_end=(5, 0) div_step=None mpc_steps=8 mpc_end=(5, 0)
real traj n=0: [(0, 5), (0, 4), (0, 3), (1, 3), (3, 2), (3, 1), (3, 0), (3, 0), (3, 0), (3, 0), (3, 0)]
pred traj n=0: [(0, 5), (0, 4), (0, 3), (1, 3), (2, 3), (2, 2), (2, 1), (3, 1), (4, 1), (5, 1), (5, 0)]
```

Bacaan: pada n = 25, rencana menyimpang dari prediksi di langkah 4 tetapi kebetulan tetap tiba (es + angin menjadi jalan pintas): "menyimpang" ≠ "gagal". Pada n = 400, model sempurna dan rencana 8 langkah berjalan persis.

### 4.2 Galat bertumpuk — **[dijalankan]** (`code/galat.py`)

```python
def closed(eps, lam, n): return eps * n if lam == 1 else eps * (lam ** n - 1) / (lam - 1)
def simulate(eps, lam, n):
    e = 0.0
    for _ in range(n): e = lam * e + eps
    return e
```
```text
eps=0.01 lam=1.1: n=1: 0.01; n=5: 0.061051; n=10: 0.159374; n=20: 0.57275; n=50: 11.6391
eps=0.01 lam=0.9: n=1: 0.01; n=5: 0.040951; n=10: 0.0651322; n=20: 0.0878423; n=50: 0.0994846
cek sistem linear n=10: 0.159374 rumus: 0.159374
lam=1.1 eps=0.01: galat pertama > 0.1 pada n = 8 0.11435888100000005
```

### 4.3 Diskretisasi aksi — **[dijalankan]** (`code/diskret.py` → dasar `code/diskretisasi_aksi.py`)

```python
import numpy as np
def encode(a, B, lo=-1.0, hi=1.0):          # gaya RT-1/RT-2: B interval seragam
    a = np.clip(a, lo, hi); d = (hi - lo) / B
    return np.minimum(np.floor((a - lo) / d).astype(int), B - 1)
def decode(idx, B, lo=-1.0, hi=1.0):
    return lo + (idx + 0.5) * (hi - lo) / B
def openvla_roundtrip(a, n_bins=256, lo=-1, hi=1):   # meniru prismatic/vla/action_tokenizer.py (OpenVLA)
    bins = np.linspace(lo, hi, n_bins); centers = (bins[:-1] + bins[1:]) / 2.0   # 255 pusat!
    dig = np.digitize(np.clip(a, lo, hi), bins)                                   # 1..256
    return centers[np.clip(dig - 1, 0, centers.shape[0] - 1)]
```
```text
enc/dec titik uji (B=8): [(-1.0, 0, -0.875), (-0.3, 2, -0.375), (0.0, 4, 0.125), (0.26, 5, 0.375), (0.999, 7, 0.875), (1.0, 7, 0.875)]
f=50Hz N=100 B= 16: RMSE=0.034026 maxerr=0.061572 (batas 0.062500) bit/detik(D=1)=200
f=50Hz N=100 B=256: RMSE=0.002403 maxerr=0.003881 (batas 0.003906) bit/detik(D=1)=400
OpenVLA roundtrip: [-0.996078, -0.501961, 0.0, 0.298039, 0.996078, 0.996078] lebar interval 2/255 = 0.00784313725490196 setengah = 0.00392156862745098
OpenVLA galat maks empiris: 0.0039215686274509665
```
Jebakan: (1) `np.digitize` dengan 256 tepi memberi 255 interval; (2) nilai tepat di batas atas harus masuk bin terakhir (`min(..., B-1)`), kalau tidak indeks B muncul; (3) normalisasi dengan kuantil berarti ±2% data latih di luar rentang akan di-clip.

### 4.4 Kinematika maju lengan tiga sendi — **[dijalankan]** (`code/lengan.py` → dasar `code/kinematika_lengan.py`)

```python
import numpy as np
L1, L2, L3 = 0.30, 0.35, 0.30            # meter, ilustratif
def fk(q):                                # q = [theta1 yaw basis, theta2 pitch bahu, theta3 pitch siku]
    q = np.atleast_2d(q); t1, t2, t3 = q[:, 0], q[:, 1], q[:, 2]
    r = L2 * np.cos(t2) + L3 * np.cos(t2 + t3)
    z = L1 + L2 * np.sin(t2) + L3 * np.sin(t2 + t3)
    return np.stack([r * np.cos(t1), r * np.sin(t1), z], axis=1)
```
```text
fk [0, 0, 0] -> [0.65, 0.0, 0.3]
fk [0.0, 1.570796, 0.0] -> [0.0, 0.0, 0.95]
fk [1.570796, 0.0, -1.570796] -> [0.0, 0.35, 0.0]
fk [0.5, 0.3, -0.8] -> [0.524481, 0.286525, 0.259604]
token B=256 f_tok=5: {'err_mean_mm': 54.478, 'err_max_mm': 173.8, 'jerk_rms': 11319.151, 'loncatan_maks_mm': 175.544}
token B=256 f_tok=50: {'err_mean_mm': 4.502, 'err_max_mm': 7.749, 'jerk_rms': 2260.225, 'loncatan_maks_mm': 27.279}
expert sigma=0.02: {'err_mean_mm': 19.065, 'err_max_mm': 35.136, 'jerk_rms': 1558.807, 'loncatan_maks_mm': 31.574}
```
(Tampilan dict diringkas: pembungkus `np.float64(...)` dari keluaran asli dihapus, angkanya sama. Fungsi sumber aksi dan metrik lengkap ada di §7.3.)

### 4.5 Simulasi dua sistem — **[dijalankan]** (`code/duasistem.py`)

```python
import math
def chunk_mode(f1, L, f2, H, T=10.0):
    n = int(round(T * f2)); plans = []; k = 0
    while k / f1 < T:
        obs = int(round(k * f2 / f1)); arr = math.ceil((k / f1 + L) * f2 - 1e-9)
        plans.append((obs, arr, obs + H)); k += 1
    starved = [not any(arr <= j < end for (_, arr, end) in plans) for j in range(n)]
    first_arr = plans[0][1]; steady = starved[first_arr:]
    return first_arr, sum(steady) / len(steady)
```
Keluaran (diringkas dari dict yang dicetak skrip lengkap; angka tidak diubah):
```text
chunk f1=2 L=0.073 f2=50 H=50 -> startup_ticks 4, starved_frac_steady 0.0
chunk f1=0.8 L=0.073 f2=50 H=50 -> startup_ticks 4, starved_frac_steady 0.2621, first_starve_s 1.0
chunk f1=2 L=0.6 f2=50 H=50 -> startup_ticks 30, starved_frac_steady 0.1915
```

### 4.6 Flow matching mainan dan DCT ala FAST — **[dijalankan]** (`code/ekstra.py`)

```text
DCT nonzero (skala 10): 8 dari 50; RMSE rekonstruksi: 0.014461 max: 0.029896
Euler 10 langkah (v konstan): 0.8
campuran 2 mode, 1 langkah Euler, x0=[-1,-0.2,0.3,1.5] -> [0.0, -0.0, -0.0, 0.0]
campuran 2 mode, 10 langkah Euler, x0=[-1,-0.2,0.3,1.5] -> [-0.5, -0.5, 0.5, 0.5]
```
Kecepatan optimal untuk campuran: \(v^*(x,\tau) = \sum_m w_m(x,\tau)\bigl(A_m - \tfrac{x-\tau A_m}{1-\tau}\bigr)\), dengan \(w_m \propto \exp\bigl(-\tfrac{(x-\tau A_m)^2}{2(1-\tau)^2}\bigr)\).

### 4.7 Model publik — **[tidak dijalankan: bobot ±3,5B parameter (±7 GB bf16) dan butuh GPU]**

Yang dicek hanya ketersediaan: openpi (Apache-2.0) menyediakan checkpoint `gs://openpi-assets/checkpoints/pi0_base`, `pi0_fast_base`, `pi05_base`, plus varian DROID, ALOHA, LIBERO; port Hugging Face `lerobot/pi0_base` dan `lerobot/pi05_base` (label lisensi `gemma`), `lerobot/smolvla_base` (Apache-2.0); `nvidia/GR00T-N1.7-3B` (NVIDIA Open Model License); `openvla/openvla-7b` (MIT); `facebook/vjepa2-vitg-fpc64-256` (Apache-2.0). Signature API LeRobot/openpi tidak diintrospeksi (paket tidak dipasang), jadi halaman **tidak boleh** menampilkan potongan kode API mereka sebagai terverifikasi. Inferensi model-model ini juga tidak cocok dengan batas mesin (≤ 2 GB per proses).

### Kartu tambahan dari kode modul (orchestrator, gelombang 6)

**`scipy.fft.dct`**: `dct(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None)` (inspect.signature di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M37 memakainya). DCT tipe II per dimensi aksi sepanjang potongan, inti tokenizer FAST; dipakai `code/diskretisasi_aksi.py`. Skala koefisien bergantung `norm`: resep "skala 10 lalu bulatkan" memberi 8 koefisien bukan nol dengan `norm='ortho'`, tetapi 19 dengan `norm=None`.

**`scipy.fft.idct`**: `idct(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None)` (inspect.signature di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M37 memakainya). Invers DCT; `idct(dct(x, norm=n), norm=n)` mengembalikan `x` untuk `norm` yang sama, termasuk `norm=None`.

**`numpy.empty_like`**: `empty_like(prototype, /, dtype=None, order='K', subok=True, shape=None, *, device=None)` (inspect.signature di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M37 memakainya). Array baru dengan bentuk dan tipe `prototype` tanpa inisialisasi isi; dipakai `code/kinematika_lengan.py`, yang menulis semua elemennya sebelum dibaca.

**`torch.distributions.Beta`**: `Beta(concentration1: torch.Tensor | float, concentration0: torch.Tensor | float, validate_args: bool | None = None)` (inspect.signature di venv kursus (torch 2.16.0+cpu, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, Python 3.12.10); kartu ditambahkan orchestrator 26 Des 2026 setelah builder M37 memakainya). Distribusi Beta(α, β) pada [0, 1]; `code/flow_matching_smoke.py` memakai Beta(1,5; 1) lalu τ = s(1 − w) dengan s = 0,999, meniru distribusi waktu π0 yang condong ke τ kecil.

## 5. Angka penting & praktik industri

### 5.1 Frekuensi kendali dan latensi yang dilaporkan (deliverable 2)

| Model | Frekuensi / latensi | Kondisi | Sumber |
|---|---|---|---|
| RT-1 | 3 Hz; anggaran inferensi < 100 ms | robot Everyday Robots | arXiv 2212.06817 |
| RT-2-PaLI-X-55B | 1–3 Hz | dilayani dari cloud multi-TPU | arXiv 2307.15818 |
| RT-2 5B | ±5 Hz | sama | arXiv 2307.15818 |
| OpenVLA 7B | ±6 Hz | 1× RTX 4090, bf16, tanpa kompilasi/speculative decoding | arXiv 2406.09246 |
| ACT | 50 Hz (teleop + rekaman) | ALOHA bimanual | arXiv 2304.13705 |
| π0 | hingga 50 Hz; 73 ms on-board, 86 ms off-board | RTX 4090; potongan 50; inferensi tiap 0,5 s (robot 50 Hz) atau 0,8 s (UR5e/Franka 20 Hz) | arXiv 2410.24164 |
| GR00T N1 | S2 10 Hz; S1 120 Hz; 63,9 ms per potongan 16 aksi | L40, bf16 | arXiv 2503.14734 |
| GR00T N1.7 | ±40 Hz / ±28 Hz | RTX PRO 6000 Blackwell / Jetson AGX Thor, TensorRT, batch 1 LIBERO | README Isaac-GR00T |
| Helix | S2 7–9 Hz; S1 200 Hz | dua GPU embedded di robot | blog Figure, 20 Feb 2025 |
| Gemini Robotics | backbone < 160 ms; end-to-end ±250 ms; efektif 50 Hz | backbone cloud + dekoder lokal | arXiv 2503.20020 |
| π0.7 | 50 Hz (UR5e 20 Hz); 38 ms (varian minimal) dengan 3 kamera, 5 langkah denoising | setelah optimasi sistem + RTC saat latih | arXiv 2604.15483 |
| DreamZero (WAM 14B) | kendali tertutup 7 Hz | setelah optimasi model dan sistem | arXiv 2602.15922 |
| GR00T 2 Lightning | 124 ms per prediksi | Jetson Thor di Unitree G1 | halaman riset NVIDIA, Nov 2026 |
| V-JEPA 2-AC | 16 detik per aksi (Cosmos: 4 menit) | perencanaan CEM, Franka | arXiv 2506.09985 |
| GameNGen | 20 frame/detik | 1 TPU | arXiv 2408.14837 |
| Genie 3 | 24 fps, 720p | real time | blog DeepMind, 5 Agu 2025 |
| LingBot-World | 16 frame/detik, latensi < 1 s | — | arXiv 2601.20540 |

Jangan membandingkan baris-baris ini sebagai "lebih cepat = lebih baik": hardware, ukuran potongan, dan definisi frekuensi (frekuensi aksi vs frekuensi inferensi) berbeda.

### 5.2 Ukuran data (deliverable 6)

| Dataset / korpus | Ukuran | Jenis | Lisensi / akses | Sumber |
|---|---|---|---|---|
| Open X-Embodiment | 1M+ trajektori, 22 embodiment, 60 dataset dari 34 lab, 527 skill, 160.266 tugas | gabungan teleop lab | terbuka (repo Apache-2.0; lisensi tiap dataset penyusun tidak dicek) | arXiv 2310.08864 |
| DROID | 76 ribu trajektori = 350 jam; 564 adegan; 84 tugas; 50 pengumpul; 12 bulan | teleop Franka "in the wild" | terbuka | arXiv 2403.12945 |
| BridgeData V2 | — (tidak dicek) | teleop WidowX | — | disebut di Tabel I FAST |
| RT-1 | 130 ribu episode, 13 robot, 17 bulan, 744 tugas | teleop | tertutup | arXiv 2212.06817 |
| AgiBot World | > 1 juta trajektori, 217 tugas, 5 skenario | teleop + verifikasi manusia | terbuka | arXiv 2503.06669 |
| π0 (internal) | ±10.000 jam + OXE | teleop robot satu lengan, dua lengan, manipulator bergerak | tertutup | arXiv 2410.24164 |
| Helix (internal) | ±500 jam | teleop multi-robot multi-operator | tertutup | blog Figure |
| GEN-0 (internal) | 270.000 jam, +10.000 jam/minggu (Nov 2025) | "real-world manipulation trajectories" | tertutup; klaim perusahaan | generalistai.com |
| SmolVLA pretraining | < 30 ribu episode dari 481 dataset komunitas | LeRobot Hub | terbuka | arXiv 2506.01844 |
| Ego4D | 3.670 jam, 931 pemakai kamera, 74 lokasi, 9 negara | video egosentris | — (syarat akses tidak dicek) | arXiv 2110.07058 |
| GR00T N1.7 | 20 ribu jam EgoScale | video manusia | — | README Isaac-GR00T |
| GR00T 2 | 402.730 jam video manusia + 10.184 jam UMI (2.897 tugas) + 23.500 jam teleop | campuran | kode "available in December" | halaman riset NVIDIA |
| V-JEPA 2 | > 1 juta jam video internet; AC: < 62 jam DROID | video | bobot Apache-2.0 | arXiv 2506.09985 |
| Genie | 30.000 jam (6,8 juta klip 16 detik, 160×90, 10 FPS), disaring dari 55 juta klip 16 detik (≈244 ribu jam, hitungan dari angka paper; teks paper: "over 200,000 hours") | video game 2D | tertutup | arXiv 2402.15391 |

### 5.3 Praktik industri (dengan label)

- **Potongan aksi + eksekusi open-loop sebagian** adalah pola dominan VLA kontinu (π0: jalankan 25 dari 50; SmolVLA: chunk 10–50 "strikes a good balance"). [dinyatakan resmi]
- **Ruang aksi relatif** (delta dari pose sekarang) memudahkan transfer antar-embodiment dan dari video manusia (GR00T N1.7; UMI "relative-trajectory action representation"). [dinyatakan resmi]
- **Normalisasi kuantil 1%–99%** sebelum diskretisasi (OpenVLA, FAST). [dinyatakan resmi]
- **Model penalaran terpisah dari model aksi** (Gemini Robotics-ER + VLA; ER 2 di AI Studio sebagai `gemini-robotics-er-2-preview`). [dinyatakan resmi]
- **Evaluasi**: tiap tugas 10–20 trial; benchmark simulasi (LIBERO, SimplerEnv, RoboCasa) + evaluasi robot nyata; angka antar-paper tidak sebanding. [aturan praktis]
- **Hardware**: inferensi di GPU desktop (RTX 4090, L40) atau modul embedded (Jetson AGX Thor), atau backbone di cloud + dekoder lokal. [dinyatakan resmi untuk contoh yang dikutip]
- **Biaya**: harga produk humanoid konsumen pertama yang terlihat di liputan: NEO US$20.000 atau US$499/bulan (Engadget, Okt 2025). [dilaporkan media]

## 6. Perkembangan terbaru 2025–2026

### 6.1 Linimasa (semua tanggal dari sumber primer kecuali ditandai)

| Tanggal | Rilis | Sumber primer | Mengapa penting |
|---|---|---|---|
| 7 Jan 2025 | Cosmos World Foundation Model Platform (NVIDIA) | arXiv 2501.03575; bobot NVIDIA Open Model License | world model terbuka untuk data sintetis dan simulasi robot/AV |
| 16 Jan 2025 | FAST + π0-FAST | arXiv 2501.09747 | token aksi berbasis kompresi DCT + BPE; autoregresif mengejar difusi |
| 20 Feb 2025 | Helix (Figure) | figure.ai/news/helix | dua sistem 7–9 Hz / 200 Hz, 35 DoF, sepenuhnya di robot |
| 27 Feb 2025 | OpenVLA-OFT | arXiv 2502.19645 | dekode paralel + potongan + aksi kontinu + L1: 26× throughput |
| 9 Mar 2025 | AgiBot World Colosseo + GO-1 | arXiv 2503.06669 | > 1 juta trajektori terbuka |
| 18 Mar 2025 | GR00T N1 (NVIDIA) | arXiv 2503.14734 | VLA humanoid terbuka dua sistem; "neural trajectories" |
| 25 Mar 2025 | Gemini Robotics + Gemini Robotics-ER | arXiv 2503.20020 | VLA berbasis Gemini 2.0; backbone cloud + dekoder lokal |
| 22 Apr 2025 | π0.5 | arXiv 2504.16054 | generalisasi ke rumah baru lewat co-training |
| 2 Jun 2025 | SmolVLA | arXiv 2506.01844 | VLA 450M Apache-2.0, inferensi asinkron, data komunitas |
| 11 Jun 2025 | V-JEPA 2 / V-JEPA 2-AC | arXiv 2506.09985 | perencanaan zero-shot di ruang laten; bobot terbuka |
| 5 Agu 2025 | Genie 3 | blog DeepMind | world model interaktif real time 24 fps, 720p |
| Sep 2025 | Bobot π0.5 di openpi | README openpi | VLA flow matching terbuka dengan knowledge insulation |
| 25 Sep 2025 | Gemini Robotics 1.5 + ER 1.5 | blog DeepMind | VLA yang "thinks before taking action"; ER 1.5 lewat Gemini API |
| 4 Nov 2025 | GEN-0 (Generalist) | generalistai.com/blog/gen-0 | klaim hukum skala robotika; 270 ribu jam data; transisi fase di 7B |
| 18 Nov 2025 | π\*0.6 + RECAP | arXiv 2511.14759 | RL dari pengalaman dan koreksi untuk VLA |
| 28 Jan 2026 | LingBot-World | arXiv 2601.20540; kode Apache-2.0 | world model interaktif terbuka |
| 29 Jan 2026 | Project Genie | blog Google (tanggal dari liputan 9to5Google/The Register) | world model interaktif sampai ke pengguna (AI Ultra, AS) |
| 17 Feb 2026 | DreamZero: "World Action Models are Zero-shot Policies" | arXiv 2602.15922; kode Apache-2.0 | WAM 14B, kendali 7 Hz, > 2× generalisasi vs VLA (klaim paper) |
| Mar 2026 | AMI Labs (Yann LeCun) ±US$1,03 miliar | TechCrunch (sekunder) | modal besar untuk world model berbasis JEPA |
| Mar 2026 | GR00T N2 / GR00T 2 dipratinjau di GTC 2026 | halaman llm-info NVIDIA: "previewed at GTC 2026" | pergeseran NVIDIA dari VLA ke WAM |
| 16 Apr 2026 | π0.7 | arXiv 2604.15483 | 5B; konteks beragam (metadata, subgoal dari world model) |
| Apr 2026 | Gemini Robotics-ER 1.6 | judul di halaman DeepMind (isi tidak dibuka) | pembaruan model ER |
| Jul 2026 (GA; repo HF dibuat 25 Feb 2026) | GR00T N1.7 | README Isaac-GR00T ("General Availability"); llm-info NVIDIA: "Isaac GR00T 1.7, released July 2026" | backbone Cosmos-Reason2-2B, 20 ribu jam video manusia |
| 31 Mei 2026 | Cosmos 3 (Nano, Super; Edge menyusul) | nvidianews.nvidia.com | "omnimodel" mixture-of-transformers: teks, gambar, video, suara, aksi; OpenMDW 1.1 |
| 30 Jul 2026 | Gemini Robotics 2, ER 2, On-Device 2 | blog DeepMind | kendali seluruh tubuh humanoid "from feet to fingertips", kolaborasi multi-robot |
| 27 Okt 2026 | Genie 4 | blog Google; halaman model DeepMind | dibangun di atas keluarga Gemini; audio native; robotika: rencana Gemini 4 Argon disimulasikan Genie 4 |
| Nov 2026 | GR00T 2 (WAM) | research.nvidia.com/labs/gear/gr00t-2 | prediksi video + aksi bersama; 40% zero-shot pada 50 tugas baru, 95% dengan 5 demo (klaim NVIDIA) |

### 6.2 World model interaktif dan prediktor laten: klaim vs ketersediaan (deliverable 3)

| Model | Yang diklaim | Ketersediaan per 24 Des 2026 |
|---|---|---|
| Genie 3 | 24 fps, 720p, konsisten beberapa menit, promptable world events | pratinjau riset terbatas; kemudian di Project Genie; masih ada di pemilih model Project Genie |
| Genie 4 | lebih realistis, audio native, dikemudikan bahasa alami real time; ±1 menit interaksi | halaman model: "now available in Project Genie, starting with eligible Google AI Ultra subscribers, and the Gemini API and Google AI Studio" (model `genie-4` di AI Studio); blog 27 Okt: mulai dari trusted testers; tanpa paper teknis |
| LingBot-World | horizon menit, < 1 s latensi pada 16 fps | kode + bobot terbuka (`robbyant/lingbot-world-base-cam`, Apache-2.0) |
| Cosmos 3 | omnimodel fisik; peringkat 1 model terbuka di beberapa papan (klaim NVIDIA) | bobot terbuka OpenMDW 1.1; Edge "coming soon" (ukuran 4B hanya dari sumber sekunder, §15.1 butir 8) |
| V-JEPA 2 / 2-AC | perencanaan zero-shot pick-and-place dari gambar tujuan | kode MIT, bobot Apache-2.0 |
| DreamZero | WAM zero-shot, 7 Hz | kode Apache-2.0 (repo `dreamzero0/dreamzero`) |
| GR00T 2 | WAM lintas embodiment, X-Adapt dari video manusia | halaman riset: "Code Available in December" (belum dicek apakah sudah terbit) |

### 6.3 Istilah baru tahun 2026 dan artinya menurut sumber primer (deliverable 4)

- **World action model (WAM).** NVIDIA: "a type of AI model for robotics that learns both how the world is likely to change and what actions a robot can take to shape that change". DreamZero: WAM "learn physical dynamics by predicting future world states and actions, using video as a dense representation of how the world evolves". GR00T 2: "a new generation of foundation world-action models (WAMs)". Daftar pembacaan komunitas: repo "Awesome-WAM" (openmoss.github.io). Jim Fan membawakan "VLAs Are Dead, WAMs Are Next" di Sequoia AI Ascent 2026 (judul dari daftar podcast; video tidak diverifikasi).
- **Embodied reasoning (ER) model.** Google DeepMind: model VLM yang "acts as our agent" untuk merencanakan, memanggil tool, mengecek kemajuan, dan memberi instruksi ke VLA (Gemini Robotics-ER 1.5, ER 2).
- **Omnimodel / mixture-of-transformers.** NVIDIA (Cosmos 3): satu model terbuka yang "can natively understand and generate text, images, video, ambient sound and actions"; arsitektur yang "pairs a reasoning transformer with an expert generation transformer".
- **Whole-body control (VLA).** Gemini Robotics 2: VLA mengendalikan humanoid "from feet to fingertips", bukan hanya tubuh atas.
- **Real-time chunking (RTC), versi saat latih.** Physical Intelligence (dipakai π0.7): menyimulasikan tunda inferensi saat pelatihan supaya potongan baru menyambung mulus tanpa biaya inferensi tambahan.
- **X-Adapt.** NVIDIA GR00T 2: "cross-adaptation", belajar keterampilan robot baru dari video manusia atau robot lain tanpa demonstrasi di robot target.
- **Istilah 2025 yang masih dipakai:** *knowledge insulation* (PI, π0.5), *Harmonic Reasoning* (Generalist GEN-0: berpikir dan bertindak serempak karena "physics doesn't stop"), *neural trajectories* (NVIDIA GR00T N1), *Action Cascade* (sebutan NVIDIA untuk GR00T N1.7 di halaman llm-info).

## 7. Spesifikasi lab interaktif

Semua angka lab dihitung di browser dari resep di bawah, kecuali `lab-peta-embodied` (aset nyata bersumber). RNG: `IMG.rng(seed)` (mulberry32 + Box–Muller), yang setara bit demi bit dengan `project/llm_mini/rng.py`. Vektor uji lengkap ada di sidecar; yang di bawah adalah ringkasan yang wajib lolos.

### 7.1 `lab-world-model-grid` — World Model di Dunia Kotak (2D, simulasi)

**Tujuan.** Membangun world model tabular dari pengamatan (menghitung transisi), merencanakan di dalam model, lalu menjalankan rencana di dunia sebenarnya. **Yang harus disadari:** model yang sedikit salah menghasilkan rencana yang makin melenceng seiring panjang rollout; kendali loop tertutup memperbaikinya.

**Data (resep sintetis).** Peta 6×6 (baris y = 0 di atas):
```text
....#G
.#....
.#.A#.
..IA..
.#IA#.
S..A..
```
`#` dinding, `I` es, `A` angin, `S` = (0, 5), `G` = (5, 0). Aksi 0 atas, 1 kanan, 2 bawah, 3 kiri. Dinamika nyata (disembunyikan dari model):
1. bila sel tujuan di dalam peta dan bukan dinding → pindah;
2. bila *berhasil pindah* dan mendarat di `I` → coba pindah satu kotak lagi ke arah sama;
3. bila posisi akhir `A` (dan bukan G) dan sel di atasnya bebas → naik satu kotak;
4. G menyerap.
Prior model untuk pasangan yang belum teramati: "fisika naif" (pindah sesuai niat bila bebas; tahu dinding, tidak tahu es/angin). Opsional: slip p (dengan peluang p aksi diganti salah satu aksi tegak lurus).

**Algoritma.**
```text
FREE = sel bebas selain G, urut baris (y) lalu kolom (x)           # 29 sel, 116 pasangan (s,a)
koleksi(n, seed, p):  r = rng(seed); untuk tiap sampel:
    s = FREE[r.int(0, 28)]; a = r.int(0, 3); u = r.uniform(); v = r.uniform()   # selalu 4 tarikan
    a' = (u < p) ? ((v < 0.5) ? (a+1)%4 : (a+3)%4) : a
    simpan (s, a, real_step(s, a'))
model.predict(s, a): bila ada hitungan → s' dengan hitungan terbesar (seri: (x, y) terkecil); bila tidak → naive_step
rencana = BFS di graf model dari S ke G, ekspansi aksi 0..3
eksekusi open-loop: jalankan seluruh rencana di real_step; catat prediksi vs nyata per langkah
MPC: dari keadaan nyata, BFS di model, jalankan aksi pertama saja, ulangi (maks 30 langkah)
kurva galat: r = rng(2024); untuk m = 1..300: s0 = FREE[r.int(0,28)]; 12 aksi r.int(0,3);
    galat_k = rata-rata Manhattan(rollout model, rollout nyata) setelah k langkah
```

**Kontrol.** Jumlah data n: {0, 10, 25, 50, 100, 200, 400} (default 0); seed data (default 7); panjang rollout yang ditampilkan k: 1–12 (default 12); slip p: 0–0,3 (default 0); tombol "Rencanakan", "Jalankan di dunia nyata", "MPC (rencanakan ulang tiap langkah)".

**Visual.** Kiri: grid dunia nyata (es biru muda, angin panah ke atas, dinding abu gelap). Kanan: grid "di kepala model" dengan sel yang sudah teramati diarsir. Lintasan prediksi (garis putus-putus) dan nyata (garis tebal) ditumpuk di grid kiri; titik pertama yang menyimpang diberi lingkaran merah. Bawah: kurva galat vs k untuk n terpilih dan n = 400 (pembanding). Readout: "pasangan teramati x/116", "prediksi benar y/116", "rencana: ^^>>…", "akhir nyata", "langkah MPC".

**Vektor uji** (seed 7, p = 0):

| n | teramati | prediksi benar /116 | rencana | menyimpang di langkah | akhir nyata | MPC (langkah) |
|---|---|---|---|---|---|---|
| 0 | 0 | 94 | `^^>>^^>>>^` | 4 | (3, 0) gagal | 8 → G |
| 10 | 10 | 96 | `^^>>>^>>^` | 4 | (3, 0) gagal | 8 → G |
| 25 | 21 | 100 | `^^>>^>>>^` | 4 | (5, 0) tiba | 8 → G |
| 100 | 67 | 108 | `^^>>^>>^` | — | (5, 0) tiba | 8 → G |
| 400 | 111 | 116 | `^^>>^>>^` | — | (5, 0) tiba | 8 → G |

Lintasan n = 0: prediksi `(0,5) (0,4) (0,3) (1,3) (2,3) (2,2) (2,1) (3,1) (4,1) (5,1) (5,0)`; nyata `(0,5) (0,4) (0,3) (1,3) (3,2) (3,1) (3,0) (3,0) (3,0) (3,0) (3,0)`.
Lima sampel pertama koleksi seed 7: `((0,0),0)→(0,0)`, `((2,3),1)→(3,2)`, `((3,3),2)→(3,3)`, `((5,4),2)→(5,5)`, `((5,1),2)→(5,2)`.
Kurva galat (k = 1…12): n = 0 → 0,2033; 0,41; 0,54; 0,7033; 0,75; 0,7933; 0,9; 0,96; 1,03; 1,11; 1,16; 1,26. n = 100 → 0,0767 … 0,36. n = 400 → semua 0.
Slip 0,2 (seed 7): n = 50 → prediksi benar 97/116 terhadap dinamika tanpa slip, rencana `^^>>^>>>^`; n = 200 → 99/116, `^^>>^>>^`.

**Kasus tepi.** Model tanpa jalur ke G (bisa terjadi bila slip membuat argmax aneh) → tampilkan "model tidak menemukan rencana". Rencana tiba di G lebih awal → sisa aksi tidak berpengaruh (G menyerap). Seri hitungan → (x, y) terkecil (urut x lalu y, seperti perbandingan tuple). n = 0 tetap punya model (prior), bukan "model kosong".

### 7.2 `lab-token-aksi` — Aksi menjadi Token (2D)

**Tujuan.** Melihat lintasan aksi kontinu didiskretkan ke bin lalu dikembalikan. **Yang harus disadari:** aksi bisa diperlakukan sebagai "bahasa" lain, dengan kompromi resolusi (B) terhadap panjang sekuens (D·f token per detik).

**Data.** \(a(t) = 0{,}6\sin(2\pi\cdot 0{,}5\,t) + 0{,}3\sin(2\pi\cdot 1{,}3\,t + 0{,}7)\), t = 0, 1/f, …, < 2 s (selalu di dalam [−1, 1]). Tabel FAST Tabel I sebagai data bersumber.

**Algoritma.** `i = min(floor((clip(a,-1,1)+1)/(2/B)), B-1)`; `â = -1 + (i+0.5)*2/B`. Metrik: RMSE, galat maks, batas teori 1/B, token/detik = D·f, token per potongan = D·H, bit/detik = D·f·log₂B. Mode "gaya OpenVLA" opsional: 256 tepi `linspace(-1,1,256)`, 255 pusat (lihat §4.3).

**Kontrol.** Bin B: {4, 8, 16, 32, 64, 128, 256} (default 16); frekuensi f: {5, 10, 20, 50} Hz (default 10); dimensi D: 1–14 (default 7, hanya memengaruhi hitungan token); panjang potongan H: 1–50 langkah (default 10); toggle "tampilkan FAST (data paper)".

**Visual.** Atas: kurva kontinu (garis halus) + titik sampel + tangga hasil decode; pita token berwarna di bawah sumbu waktu (`Plot.tokens`) dengan indeks bin. Bawah kiri: batang galat (RMSE dan maks) dengan garis batas 1/B. Bawah kanan: batang "token per detik" naif (D·f) vs FAST bila toggle aktif.

**Vektor uji** (D = 1 untuk galat; token/detik untuk D = 7):

| f | B | N | RMSE | galat maks | token/detik (D=7) |
|---|---|---|---|---|---|
| 5 | 4 | 10 | 0,108336 | 0,180464 | 35 |
| 5 | 256 | 10 | 0,002408 | 0,003551 | 35 |
| 10 | 16 | 20 | 0,037518 | 0,056040 | 70 |
| 20 | 64 | 40 | 0,007698 | 0,013375 | 140 |
| 50 | 16 | 100 | 0,034026 | 0,061572 | 350 |
| 50 | 256 | 100 | 0,002403 | 0,003881 | 350 |

Titik uji B = 8: −1,0 → bin 0 → −0,875; −0,3 → 2 → −0,375; 0,0 → 4 → 0,125; 0,26 → 5 → 0,375; 0,999 → 7 → 0,875; 1,0 → 7 → 0,875. OpenVLA roundtrip: [−1; −0,5; 0; 0,3; 0,9999; 1] → [−0,996078; −0,501961; 0,0; 0,298039; 0,996078; 0,996078].

**Kasus tepi.** a tepat di 1,0 harus ke bin B−1. B = 1 dilarang (slider mulai 4). Nilai di luar [−1, 1] tidak terjadi untuk sinyal ini; bila builder menambah sinyal lain, tampilkan jumlah sampel yang di-clip.

### 7.3 `lab-lengan-3d` — Lengan Robot Mengikuti Aksi (3D, simulasi)

**Tujuan.** Lengan tiga sendi menjalankan lintasan yang sama dari dua sumber. **Yang harus disadari:** perbedaan cara mengeluarkan aksi (token diskret lambat vs potongan kontinu cepat) terlihat langsung pada gerakan dan pada angka galat/kehalusan.

**Data.** Link L1 = 0,30 m (tiang), L2 = 0,35 m, L3 = 0,30 m (ilustratif). Sendi: θ1 yaw basis (sumbu z), θ2 pitch bahu, θ3 pitch siku. Rentang untuk bin: θ1 [−π, π], θ2 [−π/2, π/2], θ3 [−2,5; 0,5]. Referensi 50 Hz selama 4 s (200 langkah, t = k/50): θ1 = 0,8 sin(2πt/4), θ2 = 0,6 + 0,3 sin(2πt/2), θ3 = −1,0 + 0,4 cos(2πt/4).

**Algoritma.**
```text
fk(q): r = L2 cos θ2 + L3 cos(θ2+θ3); p = (r cos θ1, r sin θ1, L1 + L2 sin θ2 + L3 sin(θ2+θ3))
sumber token(B, f_tok): hold = round(50/f_tok); untuk k: k0 = floor(k/hold)*hold;
    q[k] = kuantisasi_per_sendi(ref[k0], B)            # pusat bin, rentang di atas; zero-order hold
sumber expert(σ, seed): r = rng(seed); untuk c0 = 0, 25, 50, …:
    off = [r.normal(), r.normal(), r.normal()] * σ;  q[c0 .. c0+24] = ref[c0 .. c0+24] + off
metrik: galat_k = |fk(q_k) − fk(ref_k)|  → rata-rata & maks (mm)
        jerk_k = (p[k+3] − 3p[k+2] + 3p[k+1] − p[k]) · 50³  → RMS norma atas 197 titik (m/s³)
        loncatan = maks |p[k+1] − p[k]| (mm)
```
Penyederhanaan yang harus ditulis di halaman: aksi = target sudut sendi absolut (RT-2 sebenarnya memakai delta pose ujung lengan); "expert" bukan model flow matching sungguhan, melainkan potongan kontinu 50 Hz dengan variasi antarpotongan; tanpa dinamika motor dan gravitasi.

**Kontrol.** Sumber: Token / Expert / Keduanya berdampingan (default keduanya); B: {16, 64, 256} (default 256); f_tok: {5, 10, 50} Hz (default 5, mendekati OpenVLA ±6 Hz); σ expert: 0–0,05 rad (default 0,02); kecepatan putar ulang; tombol ulang.

**Visual.** Adegan 3D (`V3`): dua lengan (token: oranye; expert: teal) atau satu lengan dengan jejak dua warna; jejak ujung lengan referensi abu putus-putus. Readout di samping: galat rata-rata/maks (mm), RMS jerk (skala log), loncatan maks. Grafik kecil sudut θ1 vs waktu (tangga vs halus).

**Vektor uji.**
FK: [0, 0, 0] → (0,65; 0; 0,3); [0, π/2, 0] → (0; 0; 0,95); [π/2, 0, −π/2] → (0; 0,35; 0); [0,5; 0,3; −0,8] → (0,524481; 0,286525; 0,259604); [−1; 1; −2] → (0,189752; −0,295522; 0,342074).
ref[0] = (0; 0,6; −0,6); ref[100] = (0; 0,6; −1,4); RMS jerk referensi = 5,195 m/s³.

| Sumber | Parameter | galat rata-rata (mm) | galat maks (mm) | RMS jerk (m/s³) | loncatan maks (mm) |
|---|---|---|---|---|---|
| token | B 256, 5 Hz | 54,478 | 173,8 | 11.319,151 | 175,544 |
| token | B 16, 5 Hz | 91,505 | 228,521 | 16.575,849 | 294,773 |
| token | B 256, 50 Hz | 4,502 | 7,749 | 2.260,225 | 27,279 |
| token | B 64, 10 Hz | 30,723 | 83,814 | 8.731,669 | 109,148 |
| expert | σ 0 | 0 | 0 | 5,195 | 19,092 |
| expert | σ 0,02, seed 7 | 19,065 | 35,136 | 1.558,807 | 31,574 |
| expert | σ 0,05, seed 7 | 47,639 | 87,312 | 3.902,606 | 86,594 |

**Kasus tepi.** σ = 0 membuat expert identik dengan referensi (tampilkan "batas ideal"). f_tok = 50 dengan B besar mendekati referensi: pesan "token cepat juga bisa halus, tetapi butuh D·50 token/detik". Kuantisasi θ1 di ±π: gunakan `min(idx, B−1)`.

### 7.4 `lab-dua-sistem` — Sistem Lambat & Sistem Cepat (2D, simulasi)

**Tujuan.** Diagram waktu perencana lambat dan pengendali cepat. **Yang harus disadari:** pengendali bisa "kehabisan rencana" bila \(1/f_1 + L > H/f_2\); dengan antarmuka laten ia tidak kehabisan, tetapi rencananya menjadi basi.

**Algoritma (mode potongan).** Satuan tick = 1/f₂ detik; T = 10 s.
```text
untuk k = 0, 1, … selama k/f1 < T:
    obs_k = round(k·f2/f1); tiba_k = ceil((k/f1 + L)·f2 − 1e-9); akhir_k = obs_k + H
tick j "kosong" bila tidak ada k dengan tiba_k ≤ j < akhir_k
startup = tiba_0; fraksi_kosong = (#tick kosong di [tiba_0, n)) / (n − tiba_0)
```
Mode laten: \(P = \max(1/f_1, L)\); langkah per keputusan \(= f_2 P\); umur rencana di \([L, P+L]\).

**Kontrol.** f₁: 0,5–20 Hz (default 2); L: 0–1000 ms (default 73); f₂: 20–200 Hz (default 50); H: 4–100 langkah (default 50); mode: potongan / laten; preset: π0, π0 off-board, GR00T N1, Helix, Gemini Robotics (angka di sidecar `dua_sistem.preset`).

**Visual.** Dua lajur horizontal (`v.lanes` atau 2D): lajur atas = permintaan perencana (kotak dari t_k sampai t_k + L), lajur bawah = tick pengendali; tick berwarna hijau (ada rencana), merah (kosong). Pita tipis menunjukkan cakupan tiap potongan [obs_k, akhir_k). Readout: f₂/f₁, \(1/f_1 + L\) vs \(H/f_2\), fraksi kosong, startup.

**Vektor uji** (mode potongan):

| f₁ | L (s) | f₂ | H | startup (tick) | fraksi kosong | kosong pertama (s) |
|---|---|---|---|---|---|---|
| 2 | 0,073 | 50 | 50 | 4 | 0,0 | — |
| 2 | 0,086 | 50 | 50 | 5 | 0,0 | — |
| 0,8 | 0,073 | 50 | 50 | 4 | 0,2621 | 1,0 |
| 1,0 | 0,073 | 50 | 50 | 4 | 0,0726 | 1,0 |
| 2 | 0,6 | 50 | 50 | 30 | 0,1915 | 1,0 |
| 10 | 0,0639 | 120 | 16 | 8 | 0,3322 | 0,1333 |
| 8 | 0,15 | 200 | 50 | 30 | 0,198 | 0,25 |

Mode laten: (f₁ 8, L 0, f₂ 200) → 25 langkah/keputusan, umur maks 0,125 s; (8; 0,15; 200) → 30 langkah, umur 0,15–0,3 s; (10; 0,0639; 120) → 12 langkah, umur maks 0,1639 s.

**Catatan jujur untuk preset GR00T N1.** Baris (10; 0,0639; 120; 16) memberi 33% kosong *di model lab yang sederhana*. Itu bukan klaim tentang GR00T: sistem nyata bisa menjalankan inferensi secara asinkron atau mengatur horizon eksekusi. Halaman harus menulis bahwa preset hanya meminjam angka frekuensi dan latensi yang dilaporkan.

**Kasus tepi.** L ≥ H/f₂: setiap potongan sudah basi saat tiba → seluruh waktu kosong. f₁ sangat tinggi dengan L kecil → banyak potongan tumpang-tindih; pakai yang terbaru (indeks k terbesar yang berlaku). Startup selalu kosong; jangan dihitung dalam fraksi tunak.

### 7.5 `lab-peta-embodied` — Peta Model Embodied (2D, aset nyata)

**Tujuan.** Tabel world model, VLA, dan WAM dengan tanggal, organisasi, desain keluaran, ukuran, lisensi, ketersediaan bobot, dan sumber primer; bisa disaring. **Yang harus disadari:** bidang ini bergerak cepat, sebagian besar model paling mampu tertutup atau terbatas, dan "terbuka" punya banyak arti (kode saja, bobot berlisensi khusus, port pihak ketiga).

**Data.** Aset `tabel-embodied` = sidecar `tabel_embodied.rows` (30 baris, kolom: `nama, organisasi, tanggal, jenis, keluaran, ukuran, lisensi, bobot, url, dicek`). Nilai `bobot`: terbuka / kode terbuka / kode diumumkan (Des 2026) / terbatas / tertutup / tidak dicek. Setiap baris menampilkan tautan sumber dan tanggal cek 2026-12-24.

**Kontrol.** Filter jenis (world model, VLA, WAM, semua; pencocokan substring pada kolom `jenis`); filter bobot (terbuka saja, terbatas/tertutup saja, semua); rentang tahun 2018–2026; urut menurut tanggal; pencarian teks.

**Visual.** Tabel + linimasa horizontal 2018–2026 dengan titik per baris (warna menurut jenis, bentuk menurut status bobot: lingkaran penuh = terbuka, lingkaran kosong = terbatas, silang = tertutup).

**Vektor uji** (dari sidecar): jumlah baris 30; bobot "terbuka" 12; "tertutup" 9; "terbatas" 4; `jenis` mengandung "VLA" 15; mengandung "world model" 11; jenis tepat "WAM" 2; tanggal 2026 = 8; bobot "terbuka" dan tanggal ≥ 2025 = 9.

**Kasus tepi.** Tanggal hanya bulan ("2026-11") → urutkan sebagai tanggal 1. Ukuran "tidak diungkap" ditampilkan apa adanya, bukan 0. Baris model tertutup tidak boleh menampilkan angka parameter hasil spekulasi.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG. Tidak ada gambar paper yang disalin.

**G1 — Spektrum aksi: tool call → kendali komputer → robot.** Panah horizontal dari kiri ke kanan dengan tiga panel.
- Panel 1 "Tool call": gelembung model → kotak JSON `{"name": "cari_cuaca", "arguments": {...}}` → ikon server. Label bawah: "aksi = teks terstruktur · sekali per giliran · bisa dicek sebelum dijalankan".
- Panel 2 "Computer use": screenshot mini → model → `klik(412, 230)` → kursor. Label: "aksi = koordinat · beberapa per putaran screenshot".
- Panel 3 "Robot": kamera + instruksi → model → vektor `[Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper]` → lengan. Label: "aksi = vektor kontinu · 3–200 Hz · tidak bisa di-undo".
- Pita gradasi di bawah ketiga panel: "makin kontinu, makin cepat, makin mahal datanya". Angka yang tampil: 3 Hz (RT-1), 200 Hz (Helix S1). Rujuk M31 untuk dua panel pertama.

**G2 — World model sebagai prediktor keadaan berikutnya.** Dua baris.
- Baris atas "dunia nyata": \(s_0 \xrightarrow{a_0} s_1 \xrightarrow{a_1} s_2 \dots\) (kotak biru).
- Baris bawah "di dalam model": \(s_0 \xrightarrow{a_0} \hat s_1 \xrightarrow{a_1} \hat s_2 \dots\) (kotak ungu, makin pudar ke kanan), dengan pita galat yang melebar dan label \(e_n = \varepsilon(\lambda^n - 1)/(\lambda - 1)\).
- Sisipan kecil kanan: "MPC: bayangkan → pilih → jalankan aksi pertama → amati → ulangi" sebagai loop.
- Sisipan kiri bawah: V–M–C Ha & Schmidhuber (VAE → MDN-RNN → controller 867 parameter). Diadaptasi dari Ha & Schmidhuber (2018) dan V-JEPA 2 (2025).

**G3 — VLA: dari kamera dan instruksi ke aksi.** Diagram alir kiri ke kanan:
- Masukan: 2–3 gambar kamera (kepala, pergelangan) → encoder visi → token gambar; instruksi "taruh cangkir di rak" → token teks; keadaan robot (sudut sendi) → token keadaan.
- Tengah: kotak besar "VLM (backbone LLM)" dengan label "dari VLM M34".
- Keluaran bercabang dua: (a) "token aksi" (pita token bernomor bin) → detokenizer → aksi; (b) "action expert" → potongan aksi 50×D.
- Bawah: label laju "1–6 Hz (token klasik)" dan "≤ 50 Hz (potongan kontinu)". Diadaptasi dari RT-2, OpenVLA, dan π0.

**G4 — Token aksi vs action expert.** Dua panel berdampingan dengan sumbu waktu yang sama (1 detik).
- Kiri: lintasan kontinu (abu) dan tangga hasil 256 bin yang diperbarui 5 Hz (oranye); di bawahnya 7 × 5 = 35 kotak token yang dihasilkan satu per satu (panah berurutan).
- Kanan: noise acak → 10 panah Euler → potongan 50 aksi halus (teal), dihasilkan sekaligus; label "73 ms (π0, RTX 4090)".
- Bawah: tabel mini "token per detik: 7 × 50 = 350 (naif) · FAST: 53 untuk 14 × 50 · expert: 1 potongan per 0,5 s". Diadaptasi dari π0, FAST.

**G5 — Arsitektur dua sistem.** Dua blok bertumpuk.
- Atas "Sistem 2 (lambat)": VLM besar, label "7–9 Hz (Helix) · 10 Hz (GR00T N1)"; keluaran: vektor laten / embedding / instruksi bahasa.
- Bawah "Sistem 1 (cepat)": policy kecil, label "200 Hz (Helix) · 120 Hz (GR00T N1)"; masukan: keluaran S2 + pengamatan terbaru; keluaran: perintah motor.
- Garis waktu di kanan: 1 kotak S2 diikuti 22–29 tick S1 (Helix); rumus \(N = f_2/f_1\).
- Varian di bawah: Gemini Robotics (backbone di cloud < 160 ms + dekoder lokal, ±250 ms end-to-end). Diadaptasi dari blog Helix, GR00T N1, Gemini Robotics.

**G6 — Sumber data robot.** Diagram "corong" atau peta empat kuadran (sumbu x: mahal → murah per jam; sumbu y: dekat → jauh dari ruang aksi robot target):
- Teleoperasi (mahal, sangat dekat): ALOHA, Helix ±500 jam, π0 ±10.000 jam.
- Antarmuka genggam/wearable (sedang, dekat): UMI; GR00T 2 10.184 jam.
- Simulasi + domain randomization (murah, ada reality gap).
- Video manusia (sangat murah, jauh: tanpa label aksi): Ego4D 3.670 jam; GR00T 2 402.730 jam.
- Dataset gabungan sebagai "danau": OXE 1M+ trajektori, DROID 350 jam.
- Kotak pembanding: "LLM: puluhan triliun token (Qwen3 ±36T)". Tanda "sim-to-real" sebagai jembatan dari simulasi ke robot. Semua angka bertanggal di tooltip.

**Storyboard video.** Spesifikasi M37 tidak mencantumkan kandidat video (`"videos": []`), jadi tidak ada storyboard wajib. Usulan opsional (±60 detik, animasi SVG dari data lab, bila builder punya waktu): (1) 0–10 s: token teks berubah menjadi token aksi (pita token G4); (2) 10–25 s: dunia kotak, rencana di kepala model vs dunia nyata menyimpang di langkah 4 (vektor uji 7.1); (3) 25–45 s: lengan 3D token 5 Hz vs expert 50 Hz berdampingan (vektor uji 7.3); (4) 45–60 s: linimasa S2/S1 dengan tick merah saat f₁ diturunkan ke 0,8 Hz (vektor uji 7.4). Teks layar: "aksi = bahasa lain", "model sedikit salah, rencana makin melenceng", "kontinu & cepat = halus", "pengendali kehabisan rencana".

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Miskonsepsi wajib (spesifikasi)

| Miskonsepsi | Koreksi | Bukti untuk halaman |
|---|---|---|
| "Robot humanoid sudah bisa mengerjakan apa saja karena LLM sudah pintar." | Kemampuan bahasa tidak memberi data aksi, ketangkasan tangan, latensi rendah, atau keselamatan. Data robot ribuan kali lebih kecil dari korpus LLM. | Gemini Robotics 2: "multi-finger dexterous manipulation remains challenging"; GR00T 2: "rarely complete the full task, which is the current limit of the system"; NEO memakai teleoperator untuk tugas kompleks (Engadget). |
| "World model berarti model memahami fisika." | World model adalah prediktor statistik pengamatan bersyarat aksi; bisa terlihat masuk akal tetapi salah, dan bisa dieksploitasi policy. | Agent Ha & Schmidhuber membuat monster mimpi "never shoots a single fireball"; Genie 4: "object permanence can shift or drift over time"; `lab-world-model-grid`: model 94/116 benar tetapi rencana gagal. |
| "VLA hanyalah chatbot yang dipasang di robot." | VLA dilatih ulang pada trajektori robot, mengeluarkan vektor aksi 3–200 Hz dalam loop tertutup dengan batas latensi; vendor memisahkan model penalaran (ER) dari model aksi. | RT-2 co-fine-tuning; π0 action expert; Gemini Robotics backbone cloud + dekoder lokal; Gemini Robotics-ER sebagai "agent". |
| "Video demo mencerminkan keandalan sehari-hari." | Demo memilih percobaan terbaik; angka sukses biasanya dari 10–20 trial per tugas di lingkungan terpilih; kecepatan video bisa dipercepat; sebagian sistem dibantu teleoperasi. | V-JEPA 2-AC 10 trial per tugas; GR00T 2 20 trial per tugas; openpi: "π0 may or may not work for you". Kotak "Cara membaca klaim embodied" (§2.9). |

### 9.2 Miskonsepsi tambahan

- **"Makin banyak bin, makin baik."** Resolusi hanya naik log₂B bit per dimensi; masalah sebenarnya sering laju dekode (lab 7.3: 256 bin pada 5 Hz lebih buruk daripada 64 bin pada 10 Hz).
- **"Action expert adalah model terpisah."** Pada π0 ia bobot tambahan di Transformer yang sama.
- **"Flow matching butuh ratusan langkah seperti diffusion lama."** π0 memakai 10 langkah, GR00T N1 4 langkah, π0.7 5 langkah (setelah optimasi).
- **"Semua VLA terbuka itu bebas dipakai komersial."** Lisensinya beragam: MIT (OpenVLA), Apache-2.0 (SmolVLA, kode openpi), label Gemma pada port π0 di LeRobot, NVIDIA Open Model License (GR00T N1.7), OpenMDW 1.1 (Cosmos 3). Baca lisensi bobot, bukan hanya lisensi kode.
- **"Simulasi menyelesaikan masalah data."** Reality gap; domain randomization membantu tetapi tidak menghapusnya.
- **"WAM menggantikan VLA sepenuhnya."** Per Des 2026 WAM adalah arah riset yang dipromosikan NVIDIA dan lainnya; VLA flow matching (π0.7, Gemini Robotics 2, GR00T N1.7) masih aktif dirilis.
- **"Genie adalah game engine."** Genie tidak punya aturan permainan eksplisit; ia memprediksi frame. GameNGen memakai istilah "game engine" untuk DOOM karena ia dilatih pada satu game.
- **"Frekuensi kendali = frekuensi inferensi."** π0 mengeluarkan aksi 50 Hz tetapi menjalankan inferensi tiap 0,5 s.

### 9.3 Tips debugging (lab dan kode pendamping)

- **Grid world:** bila vektor uji tidak cocok, cek (1) urutan `FREE` (baris lalu kolom), (2) empat tarikan RNG per sampel walau slip = 0, (3) es hanya berlaku bila agent *berhasil* pindah, (4) angin diterapkan setelah es dan juga saat agent tidak pindah, (5) seri hitungan memilih tuple (x, y) terkecil.
- **Diskretisasi:** indeks harus di-`min(…, B−1)`; jangan memakai `Math.round` untuk indeks bin; bedakan "B interval" (gaya RT) dan "256 tepi" (kode OpenVLA).
- **Lengan 3D:** pastikan sudut dalam radian; urutan sendi θ1 (yaw) lalu θ2, θ3 (pitch); jerk memakai beda hingga orde 3 pada posisi ujung lengan (bukan pada sudut). Hasil jerk sangat sensitif terhadap tangga: tampilkan dalam skala log.
- **Dua sistem:** gunakan bilangan bulat tick; `ceil(x − 1e-9)` untuk tiba supaya 0,5·50 = 25 tidak menjadi 26 karena galat floating point.
- **Membaca paper:** catat versi arXiv (π0 v4 dan kode openpi memakai arah waktu flow berbeda); catat apakah parameter yang dilaporkan termasuk encoder visi; cocokkan dengan metadata safetensors bila bobot terbuka (OpenVLA 7,54B vs "7B").

## 10. Bank soal kuis

Format: pertanyaan; opsi A–D (indeks 0–3); jawaban (0-based); penjelasan. Soal 3, 4, 5, 6, 7, dan 11 adalah soal hitungan. Catatan verifikasi: 9 dari 12 kunci jatuh di indeks 1 (B); builder sebaiknya mengacak urutan opsi lalu memperbarui indeks jawaban.

1. Apa yang membedakan world model dari language model biasa?
   - A. World model selalu memprediksi piksel.
   - B. World model memprediksi keadaan atau pengamatan berikutnya **bersyarat aksi**.
   - C. World model tidak memakai neural network.
   - D. World model hanya dipakai untuk game.
   - Jawaban: 1. Penjelasan: syarat aksi \(a_t\) membuat model bisa dipakai memilih aksi; prediksinya bisa piksel atau laten, dan tidak terbatas pada game.

2. Dalam World Models (Ha & Schmidhuber 2018), komponen mana yang berperan sebagai world model?
   - A. V (VAE)
   - B. M (MDN-RNN)
   - C. C (controller linear)
   - D. CMA-ES
   - Jawaban: 1. Penjelasan: M memprediksi distribusi \(z_{t+1}\) dari \(z_t\), aksi, dan keadaan tersembunyi; V hanya memampatkan frame, C memilih aksi.

3. Galat per langkah ε = 0,01 dan dinamika memperbesar galat dengan λ = 1,1. Berapa galat setelah 10 langkah menurut \(e_n = \varepsilon(\lambda^n-1)/(\lambda-1)\)?
   - A. 0,10
   - B. 0,11
   - C. 0,159
   - D. 0,259
   - Jawaban: 2. Penjelasan: 1,1¹⁰ = 2,5937; (2,5937 − 1)/0,1 = 15,937; × 0,01 = 0,159. Opsi A adalah kasus λ = 1, opsi D kasus λ = 1,2.

4. Jika λ = 0,9 dan ε = 0,01, ke mana galat menuju untuk n sangat besar?
   - A. Tak terhingga
   - B. 0,01
   - C. 0,1
   - D. 0,9
   - Jawaban: 2. Penjelasan: untuk λ < 1, \(e_n \to \varepsilon/(1-\lambda) = 0{,}01/0{,}1 = 0{,}1\); dinamika yang meredam membuat galat terbatas.

5. Aksi 7 dimensi dikuantisasi 256 bin per dimensi pada rentang [−1, 1] dan dikirim pada 20 Hz dengan satu token per dimensi. Berapa token per detik dan galat kuantisasi maksimumnya (bin seragam, decode ke pusat bin)?
   - A. 140 token/detik; 0,0039
   - B. 140 token/detik; 0,0078
   - C. 1.792 token/detik; 0,0039
   - D. 20 token/detik; 0,0039
   - Jawaban: 0. Penjelasan: D·f = 7 × 20 = 140; galat maks = Δ/2 = (2/256)/2 = 0,0039. Opsi B memakai lebar bin penuh, opsi C mengalikan dengan B.

6. Tabel FAST: lipat baju dengan aksi 14 dimensi pada 50 Hz, potongan 1 detik. Berapa token binning naif, dan berapa rasio kompresi bila FAST memakai 53 token?
   - A. 64 token; 1,2×
   - B. 700 token; ±13,2×
   - C. 350 token; ±6,6×
   - D. 14 token; 0,26×
   - Jawaban: 1. Penjelasan: 14 × 50 = 700 token; 700/53 ≈ 13,2 (angka Tabel I paper FAST).

7. Perencana berjalan 8 Hz dan pengendali 200 Hz. Berapa langkah kendali per satu keputusan perencana?
   - A. 8
   - B. 25
   - C. 192
   - D. 1.600
   - Jawaban: 1. Penjelasan: N = f₂/f₁ = 200/8 = 25 (Helix melaporkan S2 7–9 Hz dan S1 200 Hz, jadi ±22–29).

8. Mengapa π0 memakai action expert berbasis flow matching alih-alih token aksi per langkah?
   - A. Supaya model bisa menjawab pertanyaan teks lebih baik.
   - B. Supaya potongan 50 aksi kontinu bisa dihasilkan sekaligus dalam beberapa langkah integrasi, cocok untuk kendali hingga 50 Hz dan distribusi aksi multimodal.
   - C. Karena flow matching tidak butuh data robot.
   - D. Karena token aksi tidak bisa dipakai di Transformer.
   - Jawaban: 1. Penjelasan: π0 menghasilkan potongan H = 50 dengan 10 langkah Euler (73 ms di RTX 4090); token aksi tetap mungkin (π0-FAST), tetapi binning naif lambat pada frekuensi tinggi.

9. Pada data aksi dua mode {−0,5; +0,5}, apa yang terjadi bila flow matching diintegrasikan hanya dengan **satu** langkah Euler dari noise?
   - A. Sampel jatuh tepat ke salah satu mode.
   - B. Semua sampel runtuh ke rata-rata 0, posisi di antara dua mode.
   - C. Sampel menyebar acak di [−1, 1].
   - D. Model menolak menghasilkan aksi.
   - Jawaban: 1. Penjelasan: pada τ = 0, kecepatan optimal = E[A] − x, sehingga satu langkah membawa x ke E[A] = 0; dengan 10 langkah sampel tiba di ±0,5 (§2.6).

10. Apa yang **benar** tentang V-JEPA 2-AC menurut paper-nya?
    - A. Ia menghasilkan video beresolusi tinggi untuk setiap rencana.
    - B. Ia merencanakan dengan meminimalkan jarak L1 antara representasi masa depan yang dibayangkan dan representasi gambar tujuan, ±16 detik per aksi.
    - C. Ia dilatih dengan ribuan jam teleoperasi di lab penguji.
    - D. Ia memakai token aksi 256 bin.
    - Jawaban: 1. Penjelasan: perencanaan CEM di ruang laten; prediktor dilatih < 62 jam video DROID tanpa label, dan robot di lab penguji tidak menyumbang data.

11. Pada lab dua sistem: f₁ = 1 Hz, L = 0,073 s, f₂ = 50 Hz, potongan H = 50 bercap waktu sejak pengamatan. Apakah pengendali pernah kehabisan rencana dalam keadaan tunak?
    - A. Tidak, karena 1 + 0,073 < 50
    - B. Ya, karena 1/f₁ + L = 1,073 s > H/f₂ = 1,0 s
    - C. Tidak, karena f₂ > f₁
    - D. Ya, karena L > 0
    - Jawaban: 1. Penjelasan: potongan berikutnya tiba 1,073 s setelah pengamatan sebelumnya, sedangkan potongan lama habis setelah 1,0 s; simulasi memberi ±7% tick kosong.

12. Manakah pernyataan yang paling tepat tentang istilah *world action model* (WAM) per Desember 2026?
    - A. Nama lain untuk chatbot yang mengendalikan robot.
    - B. Model yang memprediksi bersama keadaan dunia masa depan (mis. token video laten) dan aksi robot yang menghasilkannya, seperti DreamZero dan GR00T 2.
    - C. Standar resmi ISO untuk robot humanoid.
    - D. World model yang tidak punya keluaran aksi.
    - Jawaban: 1. Penjelasan: definisi glosarium NVIDIA dan paper DreamZero; WAM berakar pada backbone video yang dilatih ulang untuk aksi.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan praktik

1. **Galat bertumpuk di dunia kotak.** Jalankan `world_model_tabular.py` dengan n = 0, 25, 100, 400. Catat "prediksi benar" dan langkah menyimpang. Lalu ubah peta: tambahkan satu sel es di (4, 1). Pertanyaan: mengapa rencana dengan n = 25 yang tadinya tiba sekarang gagal (atau sebaliknya)? Jelaskan dengan kata "galat bertumpuk" dan "MPC". Keluaran yang diharapkan untuk peta asli: tabel vektor uji §7.1.
2. **Kompromi token aksi.** Dengan `diskretisasi_aksi.py`, ukur dua jenis galat (B = 64). (a) Galat di titik sampel: B = 64 sudah memberi RMSE < 0,01 pada f berapa pun (f = 5 Hz: 0,009103, hanya 35 token/detik untuk D = 7). (b) Galat rekonstruksi *zero-order hold* yang diukur pada grid halus 1000 Hz (dijalankan, `zoh.py`): sinyal uji f = 5/10/20/50/100 Hz → 0,2164 / 0,1113 / 0,0566 / 0,0233 / 0,0136; sinus 3 Hz beramplitudo 0,8 → 0,8640 / 0,5646 / 0,2979 / 0,1193 / 0,0577. Kesimpulan yang diharapkan: resolusi B mengatur galat di titik sampel, frekuensi f mengatur galat di antara sampel; gerakan cepat menuntut f tinggi sehingga token/detik melonjak, dan itulah motivasi potongan aksi kontinu serta FAST.
3. **Membaca klaim.** Ambil satu pengumuman model embodied 2026 (mis. Gemini Robotics 2 atau GR00T 2). Isi tabel lima pertanyaan "Cara membaca klaim embodied" (§2.9): jumlah trial, otonom atau teleop, lingkungan baru atau lama, sumber angka, protokol. Tidak ada kunci tunggal; rubrik: setiap jawaban harus mengutip kalimat sumber.

### 11.2 Rancangan berkas `code/` (milik M37)

Spesifikasi tidak memberi M37 berkas `project/` (`"project": []`); semua kode pendamping berada di `modules/m37-world-model-vla/code/`. Hanya numpy + pustaka standar; RNG memakai `llm_mini.rng.Rng` (atau salinan `vai_rng.py`) supaya identik dengan lab.

**`code/world_model_tabular.py`** — tingkat: **[dijalankan]** (prototipe `.work/scratch/riset-M37/code/grid.py`, < 1 detik).
- Antarmuka: `real_step(s, a)`, `naive_step(s, a)`, `collect(n, seed, slip=0.0) -> list[(s, a, s2)]`, `class TabularModel(data)` dengan `predict(s, a)`, `coverage()`, `accuracy()`; `bfs_plan(model, start) -> list[int] | None`; `rollout(stepfn, s, plan)`; `error_curve(model, K=12, M=300, seed=2024)`; `mpc(model, start, max_steps=30)`.
- `__main__`: mencetak tabel untuk n ∈ {0, 10, 25, 50, 100, 200, 400} persis seperti §4.1, plus kurva galat.
- Keluaran yang diharapkan: baris pertama `FREE cells: 29 pasangan (s,a): 116 START (0, 5) GOAL (5, 0)`; n = 0 → `acc=0.810 plan=^^>>^^>>>^ ... real_end=(3, 0) div_step=4 mpc_steps=8`.

**`code/diskretisasi_aksi.py`** — tingkat: **[dijalankan]** (prototipe `diskret.py` + `ekstra.py`).
- Antarmuka: `encode(a, B, lo=-1, hi=1)`, `decode(idx, B, lo=-1, hi=1)`, `openvla_roundtrip(a, n_bins=256)`, `tokens_per_second(D, f)`, `max_error(B, lo, hi)`, `dct_compress(chunk, scale=10)` (scipy opsional; bila scipy tidak ada, lewati bagian DCT dengan pesan).
- `__main__`: tabel (f, B) → RMSE, galat maks, batas 1/B; cek Tabel I FAST (D·f); roundtrip OpenVLA; jumlah koefisien DCT bukan nol (8 dari 50).
- Keluaran yang diharapkan: baris-baris di §4.3 dan §7.2.

**`code/kinematika_lengan.py`** — tingkat: **[dijalankan]** (prototipe `lengan.py`).
- Antarmuka: konstanta `L1, L2, L3`, `fk(q) -> ndarray[T, 3]`, `reference(n=200)`, `quantize(q, B)`, `source_tokens(ref, B=256, f_tok=5)`, `source_expert(ref, H=50, execute=25, sigma=0.0, seed=7)`, `metrics(q_exec, q_ref) -> dict`.
- `__main__`: lima titik uji FK dan tabel metrik §7.3; opsional `--json` untuk mengekspor lintasan ke berkas data lab bila builder ingin aset praterhitung (tidak wajib karena lab bisa menghitung sendiri di browser).
- Keluaran yang diharapkan: `fk [0, 0, 0] -> [0.65, 0.0, 0.3]`; `token B=256 f_tok=5: err_mean_mm 54.478 …`.

Ketiganya bukan training dan tidak memerlukan bobot model. Tidak ada kode yang memanggil API vendor.

## 12. Video YouTube terverifikasi

Sepuluh kandidat dicari (sebagian lewat halaman hasil pencarian YouTube) dan **semuanya** lolos `node tools/yt-verify.mjs` pada 24 Des 2026 (`ok: true`, playable, embeddable). Bukti berasal dari judul, deskripsi, dan chapter; transkrip tidak dipakai. Enam terbaik:

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `2mrGMMmrVNE` | Inside the World's Smartest Robot Brain [VLA] | Welch Labs | 35:02 | 2026-04-04 | Inggris | `s-vla`, `s-token-aksi`, `s-action-expert`, `s-status-embodied` | penjelasan visual garis RT-1 → RT-2 → π0, termasuk action expert dan pertanyaan "hanya demo?" | chapter: 2:59 RT-1; 6:42 RT-2; 9:52 Pi0 Overview; 12:16 Action Expert Overview; 20:44 Action Expert Deep Dive; 29:19 Just a Demo?; 29:42 World Models & Yann Lecun |
| `-0s0v3q7mBk` | OpenVLA: LeRobot Research Presentation #5 by Moo Jin Kim | Hugging Face | 1:18:40 | 2024-08-13 | Inggris | `s-vla`, `s-token-aksi` | dibawakan penulis pertama OpenVLA | deskripsi: "OpenVLA: An Open-Source Vision-Language-Action Model Paper: https://huggingface.co/papers/2406.09246" |
| `PDKhUknuQDg` | Genie 3: Creating dynamic worlds that you can navigate in real-time | Google DeepMind | 2:23 | 2025-08-05 | Inggris | `s-world-model` | contoh resmi world model interaktif (bahan kritis: ini demo) | deskripsi: "navigate in real time at 24 frames per second, retaining consistency for a few minutes at a resolution of 720p" |
| `n5x6yXDj0uo` | Genie 3: An infinite world model \| Shlomi Fruchter and Jack Parker-Holder | Google DeepMind | 1:00:40 | 2025-08-21 | Inggris | `s-world-model`, miskonsepsi fisika | peneliti Genie membahas fisika, memori, dan pemakaian untuk agent | chapter: 02:00 What is Genie 3?; 06:50 Physics; 28:02 Memory; 34:52 SIMA and Genie 3 |
| `_2NijXqBESI` | The Physical Turing Test: Jim Fan on Nvidia's Roadmap for Embodied AI | Sequoia Capital | 17:33 | 2025-05-07 | Inggris | `s-data-robot` | data robot, simulasi skala besar, digital twin | deskripsi: "explains how simulation at scale will unlock the future of robotics. Learn about digital twins, digital cousins, and digital nomads" |
| `4lSQnrMC6nY` | Gemini Robotics 2 brings whole body intelligence to robots | Google DeepMind | 3:00 | 2026-07-30 | Inggris | `s-dua-sistem`, `s-status-embodied` | video peluncuran resmi untuk latihan membaca demo secara kritis | deskripsi: "Most robots are pre-programmed or teleoperated for narrow, repetitive task sequences" |

Cadangan (juga lolos verifikasi): `8dZUOo5xWFw` "LLMs Meet Robotics: What Are Vision-Language-Action Models? (VLA Series Ep.1)" (Ilia, 35:06, 2025-09-01; chapter 3:41 From LLMs → VLMs → VLAs); `CnnkU-9MWT4` "Pi.0 Deep Dive: Flow Matching in Vision-Language-Action Models" (Simons AI Stuff, 25:22, 2026-05-14); `ECWC-YlAk1o` "World Models explained in 10min.." (Caleb Writes Code, 9:52, 2026-02-18); `4MvGnmmP3c0` "Gemini Robotics: Bringing AI to the physical world" (Google DeepMind, 3:00, 2025-03-12).

Catatan: video vendor (Genie 3, Gemini Robotics 2) adalah materi promosi; halaman harus menempatkannya di samping kotak "Cara membaca klaim embodied", bukan sebagai bukti keandalan.

## 13. Referensi

### 13.1 Paper (penulis, tahun, judul, venue, URL)

- Ha, D. & Schmidhuber, J. (2018). World Models. arXiv 1803.10122. https://arxiv.org/abs/1803.10122 [dicek]; versi interaktif https://worldmodels.github.io/ [dicek]
- Hafner, D., Pasukonis, J., Ba, J., Lillicrap, T. (2023). Mastering Diverse Domains through World Models (DreamerV3). https://arxiv.org/abs/2301.04104 [dicek]
- Brohan, A. dkk. (2022). RT-1: Robotics Transformer for Real-World Control at Scale. https://arxiv.org/abs/2212.06817 [dicek]
- Brohan, A. dkk. (2023). RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. https://arxiv.org/abs/2307.15818 [dicek]
- Open X-Embodiment Collaboration (2023). Open X-Embodiment: Robotic Learning Datasets and RT-X Models. https://arxiv.org/abs/2310.08864 [dicek]; https://robotics-transformer-x.github.io/ [dicek]
- Zhao, T. Z., Kumar, V., Levine, S., Finn, C. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT/ALOHA). https://arxiv.org/abs/2304.13705 [dicek]
- Chi, C. dkk. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. RSS 2023 (versi jurnal di arXiv). https://arxiv.org/abs/2303.04137 [dicek]
- Chi, C. dkk. (2024). Universal Manipulation Interface. https://arxiv.org/abs/2402.10329 [dicek]
- Bruce, J. dkk. (2024). Genie: Generative Interactive Environments. https://arxiv.org/abs/2402.15391 [dicek]
- Khazatsky, A. dkk. (2024). DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset. https://arxiv.org/abs/2403.12945 [dicek]
- Octo Model Team (2024). Octo: An Open-Source Generalist Robot Policy. https://arxiv.org/abs/2405.12213 [dicek]
- Kim, M. J. dkk. (2024). OpenVLA: An Open-Source Vision-Language-Action Model. https://arxiv.org/abs/2406.09246 [dicek]; kode `prismatic/vla/action_tokenizer.py` https://github.com/openvla/openvla [dicek]
- Valevski, D., Leviathan, Y., Arar, M., Fruchter, S. (2024). Diffusion Models Are Real-Time Game Engines (GameNGen). ICLR 2025. https://arxiv.org/abs/2408.14837 [dicek]
- Black, K. dkk. (2024). π0: A Vision-Language-Action Flow Model for General Robot Control. RSS 2025. https://arxiv.org/abs/2410.24164 [dicek, v4]
- NVIDIA (2025). Cosmos World Foundation Model Platform for Physical AI. https://arxiv.org/abs/2501.03575 [dicek]
- Pertsch, K. dkk. (2025). FAST: Efficient Action Tokenization for Vision-Language-Action Models. https://arxiv.org/abs/2501.09747 [dicek]
- Kim, M. J., Finn, C., Liang, P. (2025). Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success (OpenVLA-OFT). RSS 2025. https://arxiv.org/abs/2502.19645 [dicek]
- AgiBot World Contributors (2025). AgiBot World Colosseo. https://arxiv.org/abs/2503.06669 [dicek]
- NVIDIA (2025). GR00T N1: An Open Foundation Model for Generalist Humanoid Robots. https://arxiv.org/abs/2503.14734 [dicek]
- Gemini Robotics Team (2025). Gemini Robotics: Bringing AI into the Physical World. https://arxiv.org/abs/2503.20020 [dicek]
- Physical Intelligence dkk. (2025). π0.5: a Vision-Language-Action Model with Open-World Generalization. https://arxiv.org/abs/2504.16054 [dicek]
- Shukor, M. dkk. (2025). SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics. https://arxiv.org/abs/2506.01844 [dicek]
- Assran, M. dkk. (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985 [dicek]
- Physical Intelligence (2025). π\*0.6: a VLA That Learns From Experience. https://arxiv.org/abs/2511.14759 [abstrak dicek saat verifikasi 24 Des 2026]
- Robbyant Team (2026). Advancing Open-source World Models (LingBot-World). https://arxiv.org/abs/2601.20540 [dicek]
- Ye, S. dkk. (2026). World Action Models are Zero-shot Policies (DreamZero). https://arxiv.org/abs/2602.15922 [dicek]
- Physical Intelligence dkk. (2026). π0.7: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities. https://arxiv.org/abs/2604.15483 [dicek]
- Tobin, J. dkk. (2017). Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. IROS 2017. https://arxiv.org/abs/1703.06907 [dicek]
- Grauman, K. dkk. (2021). Ego4D: Around the World in 3,000 Hours of Egocentric Video. CVPR 2022. https://arxiv.org/abs/2110.07058 [dicek]
- Lipman, Y. dkk. (2022). Flow Matching for Generative Modeling. https://arxiv.org/abs/2210.02747 [dicek]

### 13.2 Blog, dokumentasi, dan repositori resmi

- DeepMind, Genie 2 (4 Des 2024): https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/ [dicek]
- DeepMind, Genie 3 (5 Agu 2025): https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/ [dicek]
- Google, Genie 4 (27 Okt 2026): https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-genie-4/ [dicek]; halaman model https://deepmind.google/models/genie/ [dicek]
- Google, Project Genie: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/project-genie/ [dicek saat verifikasi: "Jan 29, 2026", untuk pelanggan Google AI Ultra di AS]
- DeepMind, Gemini Robotics 1.5 (25 Sep 2025): https://deepmind.google/blog/gemini-robotics-15-brings-ai-agents-into-the-physical-world/ [dicek]
- DeepMind, Gemini Robotics 2 (30 Jul 2026): https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/ [dicek]
- Figure, Helix (20 Feb 2025): https://www.figure.ai/news/helix [dicek]
- NVIDIA, glosarium World Action Model: https://www.nvidia.com/en-us/glossary/world-action-model/ [dicek]
- NVIDIA, Cosmos 3 (31 Mei 2026): https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai [dicek]
- NVIDIA, GR00T 2 (Nov 2026): https://research.nvidia.com/labs/gear/gr00t-2 [dicek]
- NVIDIA, Isaac GR00T README: https://github.com/NVIDIA/Isaac-GR00T [dicek]; halaman llm-info https://developer.nvidia.com/isaac/gr00t/llm-info.md [dicek]
- Physical Intelligence, openpi README dan `src/openpi/models/pi0.py`: https://github.com/Physical-Intelligence/openpi [dicek]
- Generalist AI, GEN-0 (4 Nov 2025): https://generalistai.com/blog/gen-0 [dicek]
- API Hugging Face (lisensi + safetensors) untuk `openvla/openvla-7b`, `rail-berkeley/octo-base-1.5`, `lerobot/pi0_base`, `lerobot/pi05_base`, `lerobot/smolvla_base`, `nvidia/GR00T-N1-2B`, `nvidia/GR00T-N1.7-3B`, `facebook/vjepa2-vitg-fpc64-256`, `nvidia/Cosmos3-Super`, `nvidia/Cosmos3-Nano`, `nvidia/Cosmos-1.0-Diffusion-7B-Text2World`, `robbyant/lingbot-world-base-cam`: https://huggingface.co/api/models/<repo> [dicek]
- API GitHub (lisensi repo) untuk openpi, Isaac-GR00T, vjepa2, openvla, lingbot-world, octo, dreamzero, dreamerv3, open_x_embodiment: https://api.github.com/repos/<repo> [dicek]
- Engadget, "1X Neo is a $20,000 home robot that will learn chores via teleoperation" (Okt 2025): https://www.engadget.com/ai/1x-neo-is-a-20000-home-robot-that-will-learn-chores-via-teleoperation-040252200.html [dicek; sekunder]
- TechCrunch, AMI Labs raises $1.03 billion (Mar 2026): https://techcrunch.com/2026/03/09/yann-lecuns-ami-labs-raises-1-03-billion-to-build-world-models/ [dicek saat verifikasi: 9 Mar 2026, US$1,03 miliar, JEPA; sekunder]

### 13.3 Cara membaca paper terpenting

- **Ha & Schmidhuber (2018), World Models.** Baca versi interaktif worldmodels.github.io, bukan PDF. Fokus pada tiga diagram V–M–C dan bagian "Learning Inside of a Dream". Jangan lewatkan paragraf tentang agent yang mengeksploitasi model (adversarial policy) dan peran temperatur saat bermimpi: itu inti miskonsepsi "world model = paham fisika". Hitung sendiri 867 parameter controller.
- **Brohan dkk. (2023), RT-2.** Baca abstrak dan bagian metode tentang tokenisasi aksi (8 bilangan bulat, 256 bin, token angka PaLI-X). Lalu cari kalimat frekuensi (1–3 Hz untuk 55B, ±5 Hz untuk 5B) di bagian tentang inferensi real time dari cloud. Evaluasi "emergent capabilities" dibaca sebagai klaim pada protokol mereka (6.000 trial).
- **Black dkk. (2024), π0.** Baca bagian IV (arsitektur dan rumus flow matching), lalu lampiran tentang pengambilan sampel timestep (Gambar 14, distribusi beta bergeser) dan Lampiran A-D "Inference" (tabel waktu 73 ms, jadwal 0,5 s/0,8 s). Catat versi arXiv: rumus waktu di v4 berlawanan arah dengan kode openpi.
- **Assran dkk. (2025), V-JEPA 2.** Lompati bagian pemahaman video bila waktu terbatas; baca bagian V-JEPA 2-AC (prediktor 300M, block-causal), perencanaan dengan energi L1 + CEM, Tabel 2 (zero-shot Franka, 10 trial), dan paragraf 16 detik vs 4 menit. Bagian keterbatasan (4.3) menyebut sensitivitas terhadap posisi kamera, galat bertumpuk pada rollout autoregresif, ruang pencarian yang membesar untuk horizon panjang, dan ketergantungan pada tujuan berupa gambar.
- **Pertsch dkk. (2025), FAST.** Baca bagian IV (studi kasus: mengapa binning gagal pada frekuensi tinggi karena informasi marginal token mendekati nol), Gambar 4 dan Algoritma 1 (DCT → skala → bulatkan → ratakan → BPE), dan Tabel I (angka kompresi). Ini paper terbaik untuk menghubungkan tokenisasi M06 dengan aksi.

## 14. Glosarium modul

Istilah milik M37 (`meta.terms`, ditulis persis):

- **World model**: model yang memprediksi keadaan atau pengamatan berikutnya bersyarat aksi, \(p_\theta(o_{t+1}\mid o_{\le t}, a_{\le t})\); dipakai untuk merencanakan, melatih policy dalam imajinasi, dan mensimulasikan data.
- **Vision-language-action**: (VLA) model yang menerima gambar dan instruksi bahasa lalu mengeluarkan aksi robot; umumnya VLM yang dilatih ulang pada trajektori robot. Istilah dari paper RT-2 (2023).
- **Token aksi**: representasi diskret satu dimensi aksi kontinu: rentang dibagi B bin dan tiap bin diberi satu token, sehingga aksi bisa diprediksi seperti teks.
- **Action chunking**: memprediksi potongan beberapa aksi masa depan sekaligus (mis. H = 50) lalu menjalankan sebagian atau seluruhnya sebelum inferensi berikutnya; mengurangi galat bertumpuk dan beban inferensi.
- **Action expert**: bagian model (bobot terpisah di dalam Transformer yang sama pada π0) yang memproses token keadaan dan aksi dan menghasilkan aksi kontinu, biasanya dengan flow matching.
- **Embodied AI**: AI yang bertindak melalui tubuh fisik atau tubuh simulasi (robot, avatar) dan belajar dari interaksi dengan lingkungan, bukan hanya dari teks.
- **Galat bertumpuk**: penumpukan galat prediksi pada rollout panjang; dengan galat per langkah ε dan faktor pembesar λ, \(e_n = \varepsilon(\lambda^n-1)/(\lambda-1)\). Di imitation learning disebut compounding error.
- **Arsitektur dua sistem**: pembagian kerja antara perencana lambat berkapasitas besar (Sistem 2, mis. VLM 7–10 Hz) dan pengendali cepat yang kecil (Sistem 1, mis. 120–200 Hz).
- **Sim-to-real**: memindahkan policy atau model yang dilatih di simulasi ke robot nyata; tantangannya *reality gap* (perbedaan fisika, tampilan, sensor).
- **Teleoperasi**: manusia mengendalikan robot dari jarak jauh (leader–follower, VR, joystick) untuk mengumpulkan demonstrasi atau mengambil alih tugas yang belum bisa dilakukan sendiri.

Istilah tambahan (tidak dimiliki modul lain menurut `OWNERSHIP.md`):

- **World action model (WAM)**: model yang memprediksi bersama keadaan dunia masa depan (sering token video laten) dan aksi robot; istilah yang naik daun pada 2026 (DreamZero, GR00T 2, glosarium NVIDIA).
- **Model-predictive control (MPC)**: kendali dengan merencanakan beberapa langkah di dalam model, menjalankan aksi pertama, lalu merencanakan ulang dari keadaan baru (receding horizon).
- **Cross-Entropy Method (CEM)**: optimasi berbasis sampel: ambil banyak urutan aksi acak, simpan yang terbaik, perbarui distribusi, ulangi.
- **Proprioception**: informasi keadaan tubuh robot sendiri (sudut sendi, posisi gripper) yang menjadi masukan policy.
- **End-effector**: ujung lengan robot (gripper atau tangan) yang posisinya dikendalikan; aksi sering ditulis sebagai perubahan pose end-effector.
- **Degree of freedom (DoF)**: jumlah sumbu gerak independen; Helix mengendalikan 35 DoF.
- **Flow matching**: cara melatih model generatif dengan meregresi medan kecepatan dari noise ke data, \(\mathbf A^\tau = \tau\mathbf A + (1-\tau)\epsilon\), target \(\mathbf A - \epsilon\); sampel dibuat dengan integrasi ODE (mis. 10 langkah Euler). Teori umumnya sebaiknya diajarkan M36 (lihat §15).
- **Latent action model**: model yang menebak "aksi laten" diskret dari pasangan frame video tanpa label aksi (Genie: 8 kode).
- **Embodied reasoning (ER)**: sebutan Google DeepMind untuk VLM yang menalar tentang dunia fisik, merencanakan, dan memberi instruksi ke VLA.
- **Domain randomization**: mengacak tekstur, cahaya, dan parameter fisika simulator supaya dunia nyata tampak sebagai "salah satu variasi" bagi model.
- **Temporal ensembling**: merata-ratakan prediksi dari potongan aksi yang tumpang-tindih dengan bobot eksponensial (ACT).
- **Real-time chunking (RTC)**: teknik menyambung potongan aksi baru dengan potongan yang sedang berjalan meski ada latensi inferensi; versi saat latih dipakai π0.7.
- **Zero-order hold**: menahan nilai aksi terakhir sampai nilai baru datang; penyebab gerakan bertangga pada VLA token yang lambat.

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau bertentangan

1. **GR00T N1.7, jumlah lapis DiT.** README Isaac-GR00T (dibuka): "changes from `32` to `16` diffusion layers" (N1.6 → N1.7). Halaman llm-info NVIDIA dan pramuka S2 (dari blog HF NVIDIA, tidak terbuka bagi fetcher) menyebut "32-layer". Halaman memakai angka README dan mencatat konflik ini.
2. **GR00T N1.7, data video manusia.** README: 20 ribu jam EgoScale. Ringkasan pencarian menyebut posting forum NVIDIA "±32 ribu jam real + egosentris dan ±8 ribu jam simulasi" (belum dibuka).
3. **GR00T 2.** Ukuran model penuh tidak ditemukan (hanya Lightning 2B); laporan sekunder bertentangan (3B di atas Cosmos-Reason2-2B vs 2B di atas Cosmos-Predict2.5-2B). Halaman riset menulis "Code Available in December"; apakah kode sudah terbit per 24 Des belum dicek. Angka sukses (40% zero-shot, 95% dengan 5 demo) adalah klaim NVIDIA.
4. **Genie 4.** Blog 27 Okt 2026: mulai dari trusted testers, "coming soon" ke Project Genie dan Gemini API. Halaman model (dibuka 24 Des): "now available in Project Genie, starting with eligible Google AI Ultra subscribers, and the Gemini API and Google AI Studio". Tanggal perluasan akses tidak terbaca. Durasi interaksi: halaman model "around a minute"; sebagian media menulis "a few minutes" atau "two minutes" → pakai halaman model. Tidak ada paper teknis, ukuran, atau benchmark.
5. **Project Genie 29 Jan 2026**: tanggal dari 9to5Google dan The Register; blog Google tidak dibuka. Klaim "Genie 3 remains in the model picker" berasal dari cuplikan pencarian blog "Genie 4 is now available" (tidak dibuka). → *Verifikasi 24 Des 2026: blog Project Genie dibuka; "Jan 29, 2026" dan "Google AI Ultra subscribers in the U.S." cocok. Klaim model picker tetap belum dicek.*
6. **π\*0.6**: paper tidak dibuka; tanggal dan kutipan dari cuplikan hasil pencarian arXiv/blog PI. Blog PI (pi.website) menolak fetcher (Vercel security checkpoint, HTTP 429), jadi semua angka PI diambil dari arXiv dan README openpi. → *Verifikasi: abstrak arXiv 2511.14759 dibuka; 18 Nov 2025, RECAP, dan "more than doubles task throughput and roughly halves the task failure rate" cocok.*
7. **"1.2 billion-parameter" V-JEPA 2** berasal dari ringkasan pencarian halaman Meta (ai.meta.com/vjepa), tidak dibuka langsung; yang dibuka: encoder ViT-g 1.034.555.264 parameter (HF) dan prediktor ±300M (paper). Kemungkinan 1,2B = encoder + prediktor, tetapi itu tafsiran.
8. **Cosmos 3 Edge 4B**: ukuran hanya dari ringkasan sekunder; siaran pers hanya menulis "coming soon".
9. **Produk dan uang**: NEO (Engadget, sekunder; status pengiriman 2026 tidak dicek); AMI Labs US$1,03 miliar (TechCrunch, tidak dibuka; dari hasil pencarian beberapa media yang konsisten). Jangan ditulis sebagai fakta primer. → *Verifikasi: TechCrunch (9 Mar 2026; US$1,03 miliar; JEPA) dan Engadget (29 Okt 2025; US$20.000 atau langganan US$499/bulan; kutipan teleoperator) dibuka dan cocok; keduanya tetap sumber sekunder.*
10. **GEN-0**: semua angka (270 ribu jam, 10 ribu jam/minggu, transisi fase di 7B, 10B+) adalah klaim perusahaan tanpa paper peer-review. Laporan sekunder menyebut GEN-1 dengan > 500 ribu jam data (tidak dibuka).
11. **Tidak diriset**: pembaruan Helix setelah Feb 2025, Figure 03, Tesla Optimus, Unitree, robot humanoid Tiongkok lainnya; ukuran Octo (27M/93M menurut ingatan, tidak dicek → dihilangkan); ketersediaan bobot RT-1 dan DreamZero; detail Gemini Robotics-ER 1.6 (hanya judul).
12. **Jim Fan, Sequoia AI Ascent 2026, "VLAs Are Dead, WAMs Are Next"**: judul dari daftar podcast pihak ketiga; video tidak diverifikasi, jadi tidak masuk §12.
13. **Benchmark fisika V-JEPA 2** (IntPhys 2, MVPBench, CausalVQA di blog Meta): halaman gagal dibaca; tidak dipakai.
14. **Angka "dilaporkan resmi" tidak sebanding**: frekuensi di §5.1 diukur di hardware dan definisi berbeda (frekuensi aksi vs inferensi); sukses tugas memakai protokol masing-masing.

### 15.2 Koreksi terhadap spesifikasi

- Tidak ada kesalahan fakta di daftar paper spesifikasi (Ha & Schmidhuber 2018; Brohan dkk. 2023; Kim dkk. 2024; Black dkk. 2024; Bruce dkk. 2024; Assran dkk. 2025 semuanya cocok dengan arXiv).
- **Usulan istilah baru**: "World action model (WAM)" menjadi istilah penting 2026 (NVIDIA, DreamZero, GR00T 2). Usul ditambahkan ke `meta.terms` M37 (saat ini dicatat sebagai istilah tambahan di §14).
- **"Flow matching" tidak dimiliki modul mana pun** di `OWNERSHIP.md` (yang ada: "Kepala diffusion" milik M36). M37 memakainya berat; usul M36 menjadi pemilik dan M37 menaut ke sana. Sementara itu §14 mendefinisikannya sebagai istilah tambahan.
- Lab `lab-lengan-3d` dalam spesifikasi menyebut "lintasan halus bergaya action expert": catatan ini menegaskan bahwa lab mensimulasikan *bentuk keluaran* (potongan kontinu 50 Hz), bukan menjalankan model flow matching; label "simulasi ilustratif" wajib di halaman.

### 15.3 Koreksi terhadap pramuka S2 dan FACTS

- S2 §5e "π0/π0.5 tersedia lewat LeRobot (`lerobot/pi05_*`)": benar, tetapi label lisensi port LeRobot `lerobot/pi0_base` dan `lerobot/pi05_base` adalah **`gemma`**, bukan Apache-2.0 (Apache-2.0 berlaku untuk kode openpi). Lihat API HF.
- S2 §5e "bobot π0.7 tidak terverifikasi": per 24 Des 2026 README openpi hanya mencantumkan π0, π0-FAST, π0.5 → bobot π0.7 tidak tersedia di repositori resmi.
- S2 §5e "GR00T N1.7 Early Access 2026-04-17": README kini menulis "General Availability"; repo HF `nvidia/GR00T-N1.7-3B` dibuat 25 Feb 2026. "System 1 = DiT 32 layer" bertentangan dengan README (16 lapis), lihat 15.1 butir 1.
- S2 §5d "NVIDIA Cosmos3 (repo 2026-10-19)": repo HF `nvidia/Cosmos3-Super` dan `nvidia/Cosmos3-Nano` dibuat 10 Mar 2026; peluncuran publik 31 Mei 2026 (siaran pers NVIDIA). Tanggal 2026-10-19 di pramuka mungkin repo lain; tidak dipakai.
- S2 §5d "Genie 4 … baru untuk trusted testers": sudah berubah, lihat 15.1 butir 4.
- S2 §5d "Genie 4 … dibangun di atas Gemini Omni": blog menulis "incorporates and builds on capabilities from the Gemini family: Gemini Omni anchors simulations in real-world appearance and behavior" → lebih tepat "memakai kemampuan keluarga Gemini, termasuk Gemini Omni".
- S2 istilah "WAM — halaman NVIDIA 'State of Robot VLA/WAM Research at ICLR 2027'": halaman itu tetap tidak dibuka; definisi WAM diambil dari glosarium NVIDIA dan paper DreamZero (primer).
- FACTS §4 menyebut `gemini-4-argon` deprecated dan dialihkan ke Carbon (API). Halaman model Genie 4 tetap menyebut "Gemini 4 Argon" dalam demo robotika; ini nama di demo riset, bukan rekomendasi model API. Tidak ada konflik, tetapi halaman jangan menyarankan memanggil Argon.

### 15.4 Koreksi dari build dan review M37 (26 Des 2026)
- §11.1 latihan butir 1 berpremis keliru: menambah es di (4, 1) **tidak** membalik nasib rencana n = 25 (tetap menyimpang di langkah 4 dan tetap tiba). Yang berubah: prior n = 0 benar 92/116 (bukan 94), MPC 7 langkah (bukan 8), n = 100 benar 107/116 dengan rencana `^^>>^>^`. Latihan 37.1 di halaman memakai angka yang dijalankan ulang builder.
- Tobin dkk. 2017 "akurat 1,5 cm" (log verifikasi: belum dicek ulang) kini terverifikasi builder dari abstrak arXiv 1703.06907: "accurate to 1.5cm", berikut kutipan "the real world may appear to the model as just another variation".
- Rasio kompresi FAST pada DROID: Tabel I menulis 3,6; 105/29 = 3,62. Ini pembulatan, bukan konflik.
- Klaim "V-JEPA 2 1,2 miliar parameter" (15.1 butir 7, dari ringkasan pencarian) tidak dipakai. Halaman hanya menyebut encoder 1.034.555.264 parameter (safetensors HF) dan prediktor ±300M.
- `scipy.fft.dct`/`idct` dengan `norm=None` tetap saling invers. Yang berbeda adalah skala koefisien: resep FAST "skala 10 lalu bulatkan" memberi 8 koefisien bukan nol dengan `norm='ortho'`, tetapi 19 dengan `norm=None`.
- Jebakan `math.ceil`: contoh "0,5·50 = 25 menjadi 26" tidak terjadi, karena 0,5·50 eksak di float. Contoh nyata yang dipakai halaman: (11/5)·50 = 110,00000000000001 → ceil 111.
- Preset Lab 37.4 yang tidak dinyatakan sumber diberi label asumsi di halaman: Gemini Robotics f₁ = 5 Hz dan H = 50, Helix L = 0 (latensi S2 tidak diungkap). Baris GR00T N1 (33,22% kosong) adalah keluaran model lab sederhana, bukan klaim tentang GR00T.
- Kode GR00T 2 ("Code Available in December"), dicek orchestrator 26 Des 2026: belum ditemukan. README `NVIDIA/Isaac-GR00T` (pushed_at 2026-12-08) masih menonjolkan GR00T N1.7 GA; pencarian API GitHub `GR00T org:NVIDIA` hanya memberi `Isaac-GR00T` dan `GR00T-Dreams`; API Hugging Face (author nvidia, search GR00T) tidak memuat GR00T 2. Ketiadaan hasil bukan bukti mutlak; halaman menulis "belum ditemukan di tempat resmi". Masih belum dicek: status pengiriman NEO 2026 dan pembaruan Helix setelah Feb 2025.
- Semua vektor uji §7 direproduksi persis oleh Python builder dan JS di browser (selftest 89/89). Reviewer menelusuri 53 fakta tanpa yang salah. Waktu smoke flow matching 2,9–5,3 detik, bergantung pada beban paralel mesin.

### Log verifikasi (24 December 2026)

Verifikator independen; semua sumber dibuka 24 Des 2026 lewat `tools/fetch-text.mjs`, API arXiv/HF/GitHub, dan `tools/yt-verify.mjs`. Skrip cek ulang: `.work/scratch/verifikasi-M37/` (`numcheck.py`, `gridcheck.py`, `sidecar_check.py`).

| Klaim | Verdict | Sumber | Perubahan |
|---|---|---|---|
| arXiv ID, tanggal v1, judul, penulis pertama 30 paper §13.1 | benar | export.arxiv.org API | — |
| Lisensi + parameter safetensors 11 repo HF (OpenVLA 7.541.237.184 MIT; pi0_base 3.501.372.176 dan pi05_base 3.616.757.520 `gemma`; SmolVLA 450.046.176 Apache-2.0; GR00T-N1-2B 2.190.019.826 tanpa lisensi; GR00T-N1.7-3B 3.144.016.000 NVIDIA Open Model License; V-JEPA 2 1.034.555.264 Apache-2.0; Cosmos3 Nano/Super OpenMDW 1.1; LingBot Apache-2.0; Cosmos-1.0 NVIDIA Open Model License) | benar | API Hugging Face | — |
| Lisensi repo GitHub (openpi, Isaac-GR00T, lingbot-world, dreamzero, open_x_embodiment Apache-2.0; vjepa2, openvla, octo, dreamerv3 MIT; WorldModelsExperiments tanpa lisensi) | benar | API GitHub | — |
| 10 ID video §12 (judul, kanal, durasi, tanggal) | benar: semua `ok`, playable, embeddable | `tools/yt-verify.mjs` | — |
| π0: 3,3B; action expert ±300M (width 1024, mlp_dim 4096); H = 50; 10 langkah Euler; Beta, s = 0,999; 73/86 ms; inferensi tiap 0,8 s / 0,5 s; temporal ensembling "hurt" | benar | arXiv 2410.24164v4 | — |
| FAST Tabel I (35/20, 105/29, 140/28, 700/53), skala 10, BPE 1024, latih hingga 5× lebih cepat | benar | arXiv 2501.09747 | — |
| V-JEPA 2-AC: prediktor ±300M 24 layer; < 62 jam DROID; bola L1 0,075 ≈ 13 cm; Cosmos 4 menit vs 16 detik per aksi; 10 trial; kutipan receding horizon | benar | arXiv 2506.09985 | — |
| V-JEPA 2: "batas paper" berupa kutipan "up to roughly 16 seconds into the future" | **salah**: kutipan tidak ada di paper; §4.3 Limitations menyebut posisi kamera, galat bertumpuk + ruang pencarian pada horizon panjang, dan tujuan berupa gambar; "16 seconds" hanya panjang klip pretraining 64 frame | arXiv 2506.09985 §2, §4.3 | §2.3 dan §13.3 diperbaiki |
| OpenVLA: 970 ribu demo; +16,5% vs RT-2-X pada 29 tugas; 7× lebih sedikit parameter; ±6 Hz RTX 4090; 256 token terakhir Llama | benar | arXiv 2406.09246 | — |
| RT-2: definisi VLA; 6k trial; 55B 1–3 Hz; 5B ±5 Hz | benar | arXiv 2307.15818 | — |
| RT-1: 35M; 3 Hz; < 100 ms; 130 ribu episode; 13 robot; 17 bulan; total 744 (Tabel 1); 256 bin | benar | ar5iv 2212.06817; robotics-transformer1.github.io | — |
| GR00T N1: S2 10 Hz (L40); S1 120 Hz; 2,2B / 1,34B; 63,9 ms per 16 aksi; layer ke-12; K = 4; kutipan "no Internet of humanoid robot datasets" | benar | arXiv 2503.14734 | — |
| Gemini Robotics: backbone cloud < 160 ms; ±250 ms end-to-end; efektif 50 Hz | benar | arXiv 2503.20020 | — |
| Helix: 20 Feb 2025; S2 VLM 7B open-weight 7–9 Hz; S1 80M 200 Hz; 35 DoF; ±500 jam; satu vektor laten; dua GPU embedded | benar | figure.ai/news/helix | — |
| Genie 4: 27 Okt 2026; Gemini Omni; trusted testers (blog); halaman model "now available in Project Genie … Gemini API and Google AI Studio"; "around a minute"; `genie-4`; demo Gemini 4 Argon | benar | blog.google; deepmind.google/models/genie | — |
| Gemini Robotics 2: 30 Jul 2026; "from feet to fingertips"; multi-finger "remains challenging"; ER 2 `gemini-robotics-er-2-preview`; VLA dan On-Device untuk early access | benar | deepmind.google (blog) | — |
| GR00T 2: Nov 2026; 402.730 / 10.184 (2.897 tugas) / 23.500 jam; 40% zero-shot, 95% dengan 5 demo; Lightning 2B, 124 ms; 320×224, riwayat 0,8 s; "Code Available in December"; kutipan Dexter "rarely complete the full task"; 20 trial per tugas; X-Adaptability | benar (klaim NVIDIA) | research.nvidia.com/labs/gear/gr00t-2 | — |
| Cosmos 3: 31 Mei 2026; mixture-of-transformers; omnimodel; Edge "coming soon" | benar | nvidianews.nvidia.com | — |
| Cosmos 3 Edge berukuran 4B (§6.2) | tidak terverifikasi (siaran pers tanpa ukuran) | nvidianews.nvidia.com | §6.2 diberi label sekunder |
| π0.7: 5B = VLM Gemma3 4B + action expert 860M; subgoal dari BAGEL; tunda 0–12 langkah ≤ 240 ms | benar | arXiv 2604.15483 | — |
| π0.7: "inferensi 38 ms dengan 3 kamera dan 5 langkah" | kurang presisi: angka paper untuk *varian minimal* π0.7, dengan RTC saat latih | arXiv 2604.15483 | §2.6 dan §5.1 diperjelas |
| DreamZero: 14B; kendali tertutup 7 Hz; > 2× generalisasi vs VLA | benar (klaim paper) | arXiv 2602.15922 | — |
| LingBot-World: horizon tingkat menit; < 1 s saat 16 frame/detik | benar | arXiv 2601.20540 | — |
| GR00T N1.7: GA; Cosmos-Reason2-2B (Qwen3-VL); 20 ribu jam EgoScale; ±40 Hz / ±28 Hz; dimensi 29 → 132; horizon 16 → 40; DiT 32 → 16 lapis | benar (konflik 32 lapis di llm-info tetap, §15.1 butir 1) | README Isaac-GR00T; llm-info NVIDIA | — |
| Tanggal GR00T N1.7 = 2026-02-25 (sidecar, kolom tanggal rilis) | **salah sebagai tanggal rilis**: itu tanggal repo HF dibuat; llm-info NVIDIA: "Isaac GR00T 1.7, released July 2026" | developer.nvidia.com/isaac/gr00t/llm-info.md | sidecar → `2026-07`; baris §6.1 diperbarui; vektor uji lab tidak berubah |
| WAM: kutipan glosarium NVIDIA ("learns both how the world is likely to change…", "Joint Video-Action Diffusion Transformer", "without ever generating full images") | benar | nvidia.com/en-us/glossary/world-action-model | — |
| GEN-0: 4 Nov 2025; > 270.000 jam; 10.000 jam/minggu; transisi fase 7B; Harmonic Reasoning | benar (klaim perusahaan) | generalistai.com/blog/gen-0 | — |
| World Models: 867 parameter; 906 ± 21; ambang 900 atas 100 trial; Doom 1092 ± 556 di lingkungan asli (τ = 1,15); "never shoots a single fireball" | benar | worldmodels.github.io | — |
| Genie: 11B; > 200.000 jam; disaring ke 30.000 jam (6,8 juta klip, 160×90, 10 FPS); 8 aksi laten; LAM 300M; 25 langkah MaskGIT, suhu 2; dynamics 10,1B | benar | arXiv 2402.15391 | — |
| Genie: "244 ribu jam terkumpul" | kurang presisi: turunan dari 55 juta klip × 16 s, tidak tertulis di paper | arXiv 2402.15391 | §5.2 diberi label hitungan |
| GameNGen (20 fps, 1 TPU, PSNR 29,4); OXE (1M+, 22 embodiment, 60 dataset, 34 lab, 527 skill / 160.266 tugas); DROID; Ego4D; AgiBot World; OpenVLA-OFT (76,5% → 97,1%, 26×); DreamerV3; ACT (80–90%, 10 menit, 1% → 44%, ±80M, kutipan k-fold); UMI | benar | abstrak arXiv; ar5iv 2304.13705; robotics-transformer-x.github.io | — |
| SmolVLA (< 30 ribu episode, 481 dataset, "incapable of acting"); openpi ("may or may not work for you", π0.5 Sep 2025, hanya kepala flow matching, tanpa π0.7) | benar | arXiv 2506.01844; README openpi | — |
| Genie 3 (5 Agu 2025, 24 fps, 720p, beberapa menit, memori ±1 menit, SIMA); Genie 2 (4 Des 2024, ≤ 1 menit, 10–20 s); Gemini Robotics 1.5 (25 Sep 2025, "thinks before taking action", ER 1.5 lewat Gemini API) | benar | blog DeepMind | — |
| Project Genie 29 Jan 2026; AMI Labs US$1,03 miliar (9 Mar 2026); NEO US$20.000 atau US$499/bulan (29 Okt 2025); abstrak π\*0.6 | benar (sebelumnya "belum dibuka") | blog.google; TechCrunch; Engadget; arXiv 2511.14759 | label sumber §13 dan §15.1 diperbarui |
| Tobin 2017 "akurat 1,5 cm"; SmolVLA "chunk 10–50 strikes a good balance"; GR00T N1.7 `select_layer` 12 | tidak terverifikasi ulang (tidak tertangkap grep / tidak diperiksa) | — | tidak diubah; builder jangan menonjolkan angka ini tanpa cek |
| Cek numerik ulang (Python): tabel galat bertumpuk; vektor uji `lab-token-aksi`, `lab-dua-sistem`, `lab-lengan-3d` (FK, jerk, metrik token); `lab-world-model-grid` (94/96/100/108/116 benar, rencana, akhir nyata, lima sampel, kurva galat); flow dua mode; 2,52·10¹⁰ token dan ±1.429× | benar: semua cocok sampai digit yang ditulis | skrip scratch di atas | — |
| Vektor uji `lab-peta-embodied` (30 baris; 12/9/4; 15/11/2; 8; 9) | benar | sidecar dihitung ulang | tetap berlaku setelah tanggal GR00T N1.7 diubah |
| Kunci kuis §10 | benar, tetapi 9 dari 12 kunci di indeks 1 | — | catatan acak opsi di §10 |

### Fakta lintas modul
- Istilah "vision-language-action model (VLA)" dicetuskan paper RT-2: aksi ditulis sebagai token teks (8 bilangan bulat, 256 bin per dimensi kontinu); RT-2-PaLI-X-55B berjalan 1–3 Hz, versi 5B ±5 Hz — arXiv 2307.15818, 2026-12-24
- π0 = PaliGemma (±3B) + action expert ±300M = 3,3B parameter; flow matching; potongan H = 50; 10 langkah Euler; inferensi 73 ms on-board (RTX 4090), kendali hingga 50 Hz — arXiv 2410.24164 v4, 2026-12-24
- Kode openpi memakai konvensi waktu flow terbalik dari paper π0 v4: t = 1 noise, t = 0 target, \(u_t = \epsilon - A\), t ~ Beta(1,5; 1)·0,999 + 0,001, 10 langkah — github.com/Physical-Intelligence/openpi `src/openpi/models/pi0.py`, 2026-12-24
- OpenVLA: 7.541.237.184 parameter (safetensors), 970 ribu demonstrasi OXE, MIT, ±6 Hz di 1× RTX 4090; kode tokenizer memakai `np.linspace(-1, 1, 256)` sehingga efektif 255 interval — arXiv 2406.09246 + github.com/openvla/openvla, 2026-12-24
- FAST (Tabel I, potongan 1 s): 14 dimensi × 50 Hz = 700 token naif vs 53 token FAST (13,2×); skala 10, kosakata BPE 1024 — arXiv 2501.09747, 2026-12-24
- Helix (Figure): S2 VLM 7B pada 7–9 Hz, S1 80M pada 200 Hz, 35 DoF, ±500 jam data teleoperasi — figure.ai/news/helix (20 Feb 2025), 2026-12-24
- GR00T N1: S2 10 Hz (L40), S1 120 Hz, 2,2B parameter (1,34B VLM), embedding layer ke-12, DiT flow matching K = 4, H = 16, 63,9 ms per potongan — arXiv 2503.14734, 2026-12-24
- Gemini Robotics: backbone VLA di cloud (< 160 ms) + dekoder aksi lokal; end-to-end ±250 ms; frekuensi kendali efektif 50 Hz — arXiv 2503.20020, 2026-12-24
- V-JEPA 2-AC: prediktor ±300M (24 layer), dilatih < 62 jam video DROID; perencanaan CEM 16 detik per aksi vs 4 menit per aksi untuk Cosmos — arXiv 2506.09985, 2026-12-24
- Genie 3 (5 Agu 2025): 24 fps, 720p, konsisten beberapa menit; Genie 4 (27 Okt 2026): halaman model menulis ±1 menit interaksi, tersedia di Project Genie (AI Ultra) dan Gemini API/AI Studio — deepmind.google, blog.google, 2026-12-24
- World action model (WAM) menurut NVIDIA: model robotika yang memprediksi perubahan dunia dan aksi yang menghasilkannya ("Joint Video-Action Diffusion Transformer"); DreamZero 14B kendali 7 Hz (17 Feb 2026); GR00T 2 (Nov 2026) dilatih 402.730 jam video manusia + 10.184 jam UMI + 23.500 jam teleop — nvidia.com/glossary, arXiv 2602.15922, research.nvidia.com, 2026-12-24
- Cosmos 3 (31 Mei 2026): mixture-of-transformers, Nano 15.750.057.456 dan Super 64.615.003.632 parameter (safetensors HF), lisensi OpenMDW 1.1 — nvidianews.nvidia.com + API HF, 2026-12-24
- Gemini Robotics 2, ER 2, dan On-Device 2 (30 Jul 2026): ER 2 di Google AI Studio (`gemini-robotics-er-2-preview`), VLA dan On-Device untuk mitra early access; multi-finger dexterity "remains challenging" — deepmind.google, 2026-12-24
- π0.7 (16 Apr 2026): 5B = backbone Gemma3 4B + encoder riwayat video gaya MEM + action expert 860M; tidak ada bobot di README openpi (yang ada π0, π0-FAST, π0.5) — arXiv 2604.15483 + README openpi, 2026-12-24
- Ukuran data robot: Open X-Embodiment 1M+ trajektori dari 22 embodiment (60 dataset, 34 lab); DROID 76 ribu trajektori = 350 jam, 564 adegan, 84 tugas; GEN-0 270.000 jam (klaim perusahaan, Nov 2025) — arXiv 2310.08864, 2403.12945, generalistai.com, 2026-12-24
- Lisensi bobot embodied terbuka: port LeRobot `lerobot/pi0_base` dan `pi05_base` berlabel `gemma`; `lerobot/smolvla_base` Apache-2.0 (450.046.176 parameter); `nvidia/GR00T-N1.7-3B` NVIDIA Open Model License (3.144.016.000); `facebook/vjepa2-vitg-fpc64-256` Apache-2.0 — API Hugging Face, 2026-12-24
- GR00T N1.7 berjalan ±40 Hz di RTX PRO 6000 Blackwell dan ±28 Hz di Jetson AGX Thor (TensorRT, batch 1 LIBERO); kode Apache-2.0 — README github.com/NVIDIA/Isaac-GR00T, 2026-12-24
