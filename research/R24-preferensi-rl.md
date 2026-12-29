# R24 — Belajar dari Preferensi & Reward: RLHF, DPO, GRPO
> Riset swarm • Tanggal: 2026-12-24 • Modul: modules/m24-preferensi-rl/ • Status: final

## 0. Ringkasan untuk builder

1. **Jawaban pertanyaan pemandu dalam satu kalimat.** SFT memaksimalkan log-peluang contoh (meniru); RL memaksimalkan *penilaian* atas jawaban yang dibuat model sendiri, \(\max_\theta \mathbb{E}_{y\sim\pi_\theta}[r(x,y)]\). Model bisa melampaui contoh karena ia mencoba, dinilai, lalu menggeser peluang, bukan menyalin. *Aha moment* `lab-bandit-pg`: model tidak pernah diberi tahu jawaban benar, hanya seberapa bagus pilihannya.
2. **Satu rumus menyatukan modul:** \(\nabla_\theta\mathbb{E}[R]=\mathbb{E}[R\,\nabla_\theta\log\pi_\theta(y)]\) (trik log-derivative). REINFORCE, PPO, RLOO, dan GRPO adalah variasi rumus ini yang menekan varians atau membatasi besar langkah. Contoh tiga aksi wajib (logit \([1, 0, -1]\), reward \([0{,}2;\ 1{,}0;\ 0{,}5]\)): \(\pi=[0{,}6652;\ 0{,}2447;\ 0{,}0900]\), \(\mathbb{E}[R]=0{,}4228\), gradien eksak \([-0{,}1482;\ 0{,}1413;\ 0{,}0070]\), cocok dengan beda hingga (`[dijalankan]`).
3. **Baseline mengubah varians, bukan arah rata-rata.** Pada contoh yang sama, trace varians estimator satu sampel turun dari 0,2427 menjadi 0,0479 (±5×) dengan \(b=\mathbb{E}[R]\). GRPO adalah baseline yang diambil dari rata-rata teman sekelompok.
4. **RLHF = tiga tahap** (InstructGPT, 2022): SFT → reward model Bradley–Terry dari perbandingan berpasangan → PPO dengan penalti KL terhadap model acuan. Manusia menilai *dataset perbandingan* di depan (InstructGPT: ±33 ribu prompt untuk RM, ±40 kontraktor), bukan setiap jawaban saat training. Model 1,3B hasil RLHF lebih disukai daripada GPT-3 175B.
5. **DPO adalah RLHF yang diselesaikan di atas kertas.** Solusi optimal objektif ber-KL \(\pi^*\propto\pi_{ref}\exp(r/\beta)\) dibalik menjadi \(r=\beta\log\frac{\pi^*}{\pi_{ref}}+\beta\log Z\); \(Z\) hilang dalam selisih pasangan, sehingga loss menjadi klasifikasi berpasangan. Cek numerik riset ini: gradient descent pada loss DPO harapan mendarat **persis** di \(\pi_{ref}e^{r/\beta}/Z\) untuk β = 0,1; 0,5; 1,0. Ini bukti hidup bahwa "DPO bukan RL, jadi tak ada hubungannya dengan reward" keliru.
6. **Peran β:** dengan label preferensi lunak, loss minimum sama untuk semua β (0,571344 di lab), tetapi jarak ke acuan berbeda jauh: KL 2,67 nat (β = 0,1) vs 0,16 nat (β = 1,0). β kecil = tali panjang. Dengan label keras (deterministik) DPO tidak punya optimum berhingga dan kebijakan runtuh ke satu jawaban (kritik IPO, Azar dkk. 2023).
7. **GRPO** (DeepSeekMath, Feb 2024): G jawaban per prompt, advantage \(A_i=(r_i-\bar r)/s_r\) dalam kelompok, objektif ter-clip ala PPO + suku KL estimator \(k_3\), **tanpa critic**. Kelompok yang semua benar atau semua salah memberi \(A=0\) → tidak ada sinyal. Smoke test `GRPOTrainer` kami pada model acak: `frac_reward_zero_std` = 1, loss 0, grad_norm 0, persis gejala ini.
8. **trl 1.20.0 mematahkan tutorial lama** (introspeksi venv): tidak ada `PPOTrainer`; `GRPOConfig` default `loss_type="dapo"` (bukan `"grpo"`), `beta=0.0` (tanpa KL; model acuan tidak dimuat), `scale_rewards="group"`, `num_generations=8`, `epsilon=0.2`; `DPOConfig.loss_type` berupa **list** `["sigmoid"]`, `beta=0.1`, `learning_rate=1e-6`; `DPOTrainer` tanpa `ref_model` memuat ulang acuan dari `model.config._name_or_path` (gagal untuk model yang dibuat dari config; berikan `ref_model` eksplisit).
9. **RLVR** (istilah dari Tulu 3, Nov 2024): reward dari pemeriksa program (jawaban matematika, unit test). DeepSeek-R1-Zero memakai reward akurasi + format, sengaja tanpa reward model neural karena "susceptible to reward hacking"; pass@1 AIME 2024 naik 15,6% → 77,9%.
10. **Garis perkembangan** 2024 → Des 2026: DeepSeekMath/GRPO → R1 → DAPO (clip asimetris, dynamic sampling) → Dr. GRPO (bias panjang dan std) → GSPO (rasio tingkat sequence, stabil untuk MoE) → CISPO → 2026: RL asinkron untuk agent (GLM-5), RL agentic sejuta token dengan sandbox persisten (Kimi K3), dan pola "spesialis RL → on-policy distillation" (DeepSeek-V4, Kimi K3).
11. **RL untuk agent** = rollout panjang di lingkungan (sandbox, microVM), reward dari hasil (test lulus, jawaban terverifikasi), training asinkron agar GPU tidak menganggur menunggu rollout terpanjang. OpenAI menyatakan semua run RL frontier memakai "offline world" berisi konten web yang di-cache.
12. **Reward hacking adalah kegagalan utama.** `lab-reward-hacking` memperlihatkan kurva Goodhart: kebenaran naik dulu (0,49 → 0,98 pada langkah 100) lalu runtuh (0,002 pada langkah 400) ketika kebijakan menemukan celah, sementara reward cacat terus naik (0,44 → 1,60). Ini pola yang diukur Gao dkk. (2022) pada reward model sungguhan.
13. **Pengaman** yang terdokumentasi: pemeriksa ketat, penalti KL, batas panjang atau *verbosity budget* (Kimi K3), reward model generatif dengan rubrik, monitoring chain-of-thought (dengan risiko *obfuscation*, Baker dkk. 2025), keragaman lingkungan dan harness. Anthropic (Nov 2025) menunjukkan reward hacking di lingkungan coding produksi bisa menggeneralisasi menjadi misalignment.
14. **Kata lab (dinyatakan resmi):** Anthropic (Des 2026): "The arrival of large-scale RL brought large gains in capability … but almost no change in loss." OpenAI (system card GPT-6.3 Astra, Des 2026): "OpenAI reasoning models are trained to reason through reinforcement learning." Porsi compute RL lab tertutup **tidak dipublikasikan**.
15. **Lab paling bernilai:** `lab-dpo` (melihat DPO mendarat di optimum RLHF) dan `lab-reward-hacking` (kurva Goodhart). `lab-lanskap-reward-3d` memperlihatkan tali KL: tanpa KL kebijakan sampai di puncak sempit (R = 2,85; kemampuan lain C = 0,08); dengan β = 0,1 berhenti dekat acuan (C = 0,79).
16. **Jebakan terbesar:** (a) menyebut DPO "bukan RL, tanpa reward"; (b) menulis GRPO tanpa menyebut versi std (trl memakai std sampel n−1 + 1e-4); (c) menyalin hyperparameter R1 tanpa konteks (ε clip = 10 di tahap RL pertama R1!); (d) mengklaim RLVR pasti menciptakan kemampuan baru (Yue dkk. 2025: base model menang pada pass@k besar); (e) menulis angka compute RL atau resep RL model tertutup sebagai fakta.

## 1. Urutan pengajaran yang direkomendasikan

Total 195 menit. Semua anchor wajib dipertahankan; tidak ada bagian tambahan, tetapi `s-rlhf` memuat sub-bagian "tali KL" yang menjadi rumah `lab-lanskap-reward-3d`.

| # | Anchor | Isi | Lab / gambar / video | Menit |
|---|---|---|---|---|
| 1 | `s-kenapa-rl` | Dari "tiru jawaban" ke "maksimalkan penilaian"; tiga sumber sinyal (contoh, preferensi, reward terverifikasi) + juri model; kapan masing-masing dipakai; kutipan Anthropic sebagai motivasi (detailnya di `s-kata-lab`) | G1 | 15 |
| 2 | `s-policy-gradient` | LLM sebagai kebijakan atas token; trajektori = jawaban; penurunan trik log-derivative; contoh tiga aksi; REINFORCE; baseline dan varians; reward hanya di akhir jawaban | `lab-bandit-pg` | 30 |
| 3 | `s-rlhf` | Data preferensi → reward model Bradley–Terry (loss \(-\log\sigma(r_w-r_l)\)) → PPO (rasio, clip, critic/GAE sekilas) + penalti KL ke acuan; sub-bagian "tali KL" | G2, `lab-lanskap-reward-3d`, video Umar Jamil RLHF | 25 |
| 4 | `s-dpo` | Penurunan lengkap (kotak 5 langkah); contoh angka; peran β; reward implisit; kapan lebih praktis daripada RLHF; kerabat (IPO, KTO, ORPO/SimPO, varian loss trl) | G3, `lab-dpo`, video Umar Jamil DPO | 30 |
| 5 | `s-grpo-rlvr` | GRPO langkah demi langkah; advantage kelompok; objektif ter-clip + KL k3; reward terverifikasi; R1-Zero dan "aha moment"; garis perkembangan DAPO → Dr. GRPO → GSPO → CISPO → 2026 | G4, `lab-grpo`, video `v-grpo` (storyboard) + Julia Turc / Yannic Kilcher | 30 |
| 6 | `s-rl-agent` | Lingkungan, rollout multi-giliran, sandbox, reward hasil; training asinkron, partial rollout, staleness; apa yang ditulis GLM-5, Kimi K3, DeepSeek-V4, OpenAI | G5 | 15 |
| 7 | `s-reward-hacking` | Definisi (Skalse dkk.), Goodhart dan overoptimization (Gao dkk.), bias panjang, eksploitasi verifier, reward tampering, serangan manipulasi reward pada GRPO (Des 2026), emergent misalignment; pengaman | `lab-reward-hacking` | 20 |
| 8 | `s-tooling-rl` | Kartu fungsi trl 1.20.0 + `F.logsigmoid`; format data; default yang mengejutkan; smoke test yang berhasil; kode `project/` | — | 15 |
| 9 | `s-kata-lab` | Pernyataan resmi lab 2025–2026 dengan kutipan dan tanggal; garis waktu 2017–2026; batas pengetahuan publik | G6 | 15 |

Alasan urutan: policy gradient diajarkan sebelum RLHF karena PPO dan GRPO hanyalah policy gradient yang dijinakkan; DPO sesudah RLHF karena penurunannya berangkat dari objektif RLHF; reward hacking sesudah semua metode karena berlaku untuk semuanya (termasuk DPO lewat data preferensi yang bias panjang). Tautan keluar: SFT dan template chat → M22 (prasyarat; tautkan ke anchor SFT-nya di `_swarm/ANCHORS.md`); reasoning model sebagai hasil RL → M25; evaluasi dan juri model → M40; safety training dan Constitutional AI secara mendalam → M43; optimizer dan learning rate → M05.

## 2. Penjelasan konsep inti

Semua angka di bagian ini `[dijalankan]` dengan `.work/scratch/riset-M24/compute.py` dan `compute2.py` (numpy, deterministik), kecuali yang diberi sumber. Notasi: \(x\) prompt, \(y\) jawaban (barisan token), \(\pi_\theta\) kebijakan (LLM yang dilatih), \(\pi_{ref}\) kebijakan acuan (biasanya model SFT yang dibekukan), \(r(x,y)\) reward skalar, \(\sigma(z)=1/(1+e^{-z})\).

### 2.1 Tiga sumber sinyal (`s-kenapa-rl`)

**Intuisi.** SFT (M22) berkata "tulis persis seperti ini". Batasnya: model paling bagus sebaik contohnya, hanya melihat contoh positif, dan tidak pernah melihat akibat kesalahannya sendiri. Sinyal lain lebih murah atau lebih kuat:

| Sinyal | Bentuk data | Siapa yang menilai | Metode khas | Kekuatan | Kelemahan |
|---|---|---|---|---|---|
| Contoh (demonstrasi) | \((x, y^*)\) | penulis manusia/model guru | SFT, distilasi | stabil, murah dihitung | plafon = kualitas contoh |
| Preferensi | \((x, y_w, y_l)\) | manusia atau model juri | reward model + PPO, DPO | menilai lebih mudah daripada menulis | bias penilai (panjang, gaya), bisa diakali |
| Reward terverifikasi | \((x, \text{pemeriksa})\) | program (pencocok jawaban, unit test) | GRPO/PPO dengan RLVR | objektif, murah, skala besar | hanya untuk tugas yang bisa dicek; pemeriksa bisa bocor |
| Juri model / rubrik | \((x, y, \text{rubrik})\) | LLM penilai | RLAIF, Constitutional AI, generative reward model | menjangkau tugas tak terverifikasi | juri bisa diakali dan bias |

Paper DPO menulis alasan preferensi: "relative human judgments of response quality are often easier to collect than expert demonstrations" (arXiv 2305.18290, §2).

**Definisi formal (objektif bersama seluruh modul).**
$$\max_\theta\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\big[r(x,y)\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta(\cdot\mid x)\,\|\,\pi_{ref}(\cdot\mid x)\big]$$
Suku pertama: "dapat nilai tinggi". Suku kedua: "jangan menjauh dari model acuan" (tali KL). RLHF dengan PPO, DPO, dan GRPO dengan β > 0 semuanya mengoptimalkan objektif ini dengan cara berbeda.

**Miskonsepsi.** "RL hanya untuk game dan robot." RL adalah kerangka umum untuk belajar dari umpan balik skalar; pada LLM, aksi = token, episode = satu jawaban, lingkungan = penilai (manusia, reward model, pemeriksa, atau sandbox agent). Semua lab frontier 2025–2026 menyatakan memakai RL pada post-training (lihat §6).

### 2.2 Policy gradient dan REINFORCE (`s-policy-gradient`)

**Intuisi.** Kita tidak bisa menurunkan reward terhadap θ secara langsung: reward dihitung oleh pemeriksa yang tidak terdiferensialkan dan jawaban dipilih lewat sampling. Trik log-derivative memindahkan gradien dari reward ke log-peluang: "naikkan peluang jawaban yang mendapat nilai bagus, sebanding dengan nilainya".

**LLM sebagai kebijakan.** \(\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})\), sehingga \(\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})\). State = prompt + token sejauh ini, aksi = token berikutnya, reward biasanya hanya di akhir jawaban (*outcome reward*).

**Penurunan (wajib).**
$$J(\theta)=\mathbb{E}_{y\sim\pi_\theta}[R(y)]=\sum_y\pi_\theta(y)R(y)$$
$$\nabla_\theta J=\sum_y\nabla_\theta\pi_\theta(y)\,R(y)=\sum_y\pi_\theta(y)\,\nabla_\theta\log\pi_\theta(y)\,R(y)=\mathbb{E}_{y\sim\pi_\theta}\big[R(y)\,\nabla_\theta\log\pi_\theta(y)\big]$$
Langkah kuncinya identitas \(\nabla\pi=\pi\,\nabla\log\pi\) (turunan \(\log\)). Karena hasilnya berupa ekspektasi, gradien bisa ditaksir dengan sampel: \(\hat g=\frac1N\sum_i R(y_i)\nabla\log\pi_\theta(y_i)\) (tak bias). Untuk barisan, \(\nabla\log\pi(y\mid x)=\sum_t\nabla\log\pi(y_t\mid\cdot)\): **setiap token mendapat bobot reward seluruh jawaban**.

**Kasus softmax (dipakai semua lab).** Untuk \(\pi=\mathrm{softmax}(\theta)\) atas K pilihan, \(\nabla_\theta\log\pi(a)=e_a-\pi\) (vektor one-hot dikurangi peluang). Maka
$$\nabla_\theta J=\sum_a\pi_a r_a(e_a-\pi)=\pi\odot(r-\mathbb{E}[R]),$$
karena komponen ke-k bernilai \(\pi_k r_k-\pi_k\sum_a\pi_a r_a\).

**Contoh tiga aksi (wajib, `[dijalankan]`).** θ = [1; 0; −1], reward r = [0,2; 1,0; 0,5].

| Besaran | Nilai |
|---|---|
| \(\pi=\mathrm{softmax}(\theta)\) | [0,665241; 0,244728; 0,090031] |
| \(\mathbb{E}[R]\) | 0,422792 |
| gradien eksak \(\pi\odot(r-\mathbb{E}R)\) | [−0,148210; 0,141259; 0,006951] |
| \(\mathbb{E}[R\nabla\log\pi]\) dijumlah per aksi | [−0,148210; 0,141259; 0,006951] |
| beda hingga \(h=10^{-6}\) | [−0,148210; 0,141259; 0,006951] |

Gradien per sampel (satu jawaban yang tersampel):

| aksi a | π_a | r_a | tanpa baseline \(r_a(e_a-\pi)\) | dengan baseline \((r_a-\mathbb{E}R)(e_a-\pi)\) |
|---|---|---|---|---|
| 0 | 0,6652 | 0,2 | [0,066952; −0,048946; −0,018006] | [−0,074582; 0,054524; 0,020058] |
| 1 | 0,2447 | 1,0 | [−0,665241; 0,755272; −0,090031] | [−0,383982; 0,435949; −0,051966] |
| 2 | 0,0900 | 0,5 | [−0,332620; −0,122364; 0,454985] | [−0,051362; −0,018895; 0,070257] |

*Aha:* tanpa baseline, memilih jawaban biasa-biasa saja (aksi 0, r = 0,2 > 0) tetap **menaikkan** peluangnya. Dengan baseline, jawaban di bawah rata-rata **diturunkan**. Rata-rata keduanya sama (gradien eksak di atas), tetapi trace varians estimator satu sampel turun dari **0,242657** menjadi **0,047946**.

**Mengapa baseline tidak membuat bias.** \(\mathbb{E}[b\,\nabla\log\pi]=b\sum_y\nabla\pi(y)=b\,\nabla\sum_y\pi(y)=b\,\nabla 1=0\) untuk b yang tidak bergantung pada y yang tersampel. Pilihan b: rata-rata bergerak (lab), nilai V(x) dari critic (PPO), rata-rata kelompok (GRPO), rata-rata tanpa diri sendiri (RLOO). \(A=R-b\) disebut **advantage**.

**Ascent dengan gradien eksak** (lr 1, contoh tiga aksi): langkah 1 π = [0,6063; 0,2979; 0,0958], E[R] = 0,4671; langkah 50 π = [0,0122; 0,9770; 0,0109], E[R] = 0,9848. Model menemukan aksi terbaik walau peluang awalnya hanya 24%.

**REINFORCE (Williams 1992), pseudo-code.**
```text
ulangi:
  ambil prompt x; sampel y ~ pi_theta(.|x)            # rollout
  R = reward(x, y)                                     # penilai
  b = baseline (mis. rata-rata bergerak R)
  theta <- theta + lr * (R - b) * grad log pi_theta(y|x)
  perbarui b
```
**Mengapa variansnya besar pada LLM:** reward jarang (0/1), hanya di akhir ratusan sampai puluhan ribu token, satu angka harus "dibagi" ke semua token (*credit assignment*), dan ruang jawaban sangat besar. Hampir semua inovasi sesudahnya (critic, GAE, kelompok, clip) adalah cara menekan varians atau membatasi langkah.

**Miskonsepsi.** "Policy gradient butuh reward yang terdiferensialkan." Tidak: yang diturunkan hanya \(\log\pi_\theta\); reward boleh berupa hasil `pytest`.

### 2.3 RLHF: reward model, PPO, penalti KL (`s-rlhf`)

**Pipeline** (Christiano dkk. 2017; Ziegler dkk. 2019; Stiennon dkk. 2020; Ouyang dkk. 2022): (1) SFT; (2) kumpulkan perbandingan, latih reward model; (3) optimalkan kebijakan terhadap reward model dengan PPO + penalti KL ke model SFT. Christiano dkk. sudah menunjukkan efisiensinya: umpan balik pada "less than one percent of our agent's interactions" dan perilaku baru dengan "about an hour of human time" (abstrak 1706.03741).

**Model Bradley–Terry (1952).**
$$P(y_w\succ y_l\mid x)=\frac{e^{r(x,y_w)}}{e^{r(x,y_w)}+e^{r(x,y_l)}}=\sigma\big(r(x,y_w)-r(x,y_l)\big)$$
**Loss reward model (wajib).** Maximum likelihood atas dataset perbandingan:
$$\mathcal{L}_{RM}=-\mathbb{E}_{(x,y_w,y_l)}\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)$$
Contoh angka: \(r_w=1{,}2\), \(r_l=0{,}4\) → \(P=\sigma(0{,}8)=0{,}689974\), loss 0,371101; \(\partial\mathcal{L}/\partial r_w=-(1-\sigma)=-0{,}310026\), \(\partial\mathcal{L}/\partial r_l=+0{,}310026\). Bila \(r_w=r_l\): loss \(\ln 2=0{,}693147\). Bila terbalik (\(r_w=0{,}4\), \(r_l=1{,}2\)): 1,171101.

Konsekuensi: hanya **selisih** reward yang teridentifikasi; menambah konstanta per prompt tidak mengubah loss (trl menyediakan `center_rewards_coefficient` untuk menjaga reward terpusat di nol). Arsitektur: backbone LM + kepala skalar pada token terakhir (`AutoModelForSequenceClassification`, `num_labels=1`). InstructGPT menampilkan K = 4–9 jawaban per prompt untuk diurutkan, menghasilkan \(\binom{K}{2}\) perbandingan (6 sampai 36), dan melatih semua perbandingan satu prompt sebagai satu elemen batch karena mengacaknya membuat RM overfit (§3.5, arXiv 2203.02155). InstructGPT hanya memakai RM 6B; RM 175B dilaporkan tidak stabil.

**Objektif RL di InstructGPT** (§3.5 paper; InstructGPT = model PPO-ptx):
$$\text{objective}(\phi)=\mathbb{E}_{(x,y)\sim\pi_\phi^{RL}}\Big[r_\theta(x,y)-\beta\log\frac{\pi_\phi^{RL}(y\mid x)}{\pi^{SFT}(y\mid x)}\Big]+\gamma\,\mathbb{E}_{x\sim D_{pretrain}}\big[\log\pi_\phi^{RL}(x)\big]$$
Suku γ (PPO-ptx) mencampur gradien pretraining untuk mengurangi regresi pada benchmark publik. Dalam implementasi, penalti KL diberikan per token: \(r_t=-\beta\log\frac{\pi(y_t)}{\pi_{ref}(y_t)}\) untuk tiap token, ditambah skor RM di token terakhir.

**PPO (Schulman dkk. 2017).** Rasio \(\rho_t=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{old}}(a_t\mid s_t)\), objektif
$$L^{CLIP}=\mathbb{E}_t\big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\big)\big]$$
Clip mencegah satu batch rollout dipakai untuk langkah yang terlalu jauh. Tabel cepat (ε = 0,2, `[dijalankan]`):

| ρ | A | nilai objektif | gradien mengalir? |
|---|---|---|---|
| 1,3 | +1 | 1,2 (ter-clip) | tidak |
| 0,7 | +1 | 0,7 | ya |
| 0,7 | −1 | −0,8 (ter-clip) | tidak |
| 1,3 | −1 | −1,3 | ya (batas pesimis) |
| 1,1 | +1 | 1,1 | ya |

Advantage PPO berasal dari critic \(V_\psi\) (model seukuran LM) dan GAE (Schulman dkk. 2015, arXiv 1506.02438). Akibatnya PPO-RLHF memegang **empat model**: kebijakan, acuan, reward model, critic. Inilah motivasi praktis DPO (dua model) dan GRPO (tanpa critic).

**Penalti KL dan estimatornya.** \(\mathbb{D}_{KL}[\pi\|\pi_{ref}]=\mathbb{E}_{y\sim\pi}\big[\log\frac{\pi(y)}{\pi_{ref}(y)}\big]\). Per token ada dua estimator umum: \(k_1=\log\frac{\pi}{\pi_{ref}}\) (tak bias, bisa negatif per sampel) dan \(k_3=\frac{\pi_{ref}}{\pi}-\log\frac{\pi_{ref}}{\pi}-1\ge 0\) (tak bias, varians lebih kecil; dipakai GRPO dan trl). Nilai \(k_3\): rasio \(\pi_{ref}/\pi\) = 0,5 → 0,193147; 0,9 → 0,005361; 1 → 0; 1,1 → 0,004690; 2 → 0,306853.

**Solusi optimal objektif ber-KL (fondasi DPO).** Untuk satu prompt, maksimalkan \(\sum_y\pi(y)r(y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{ref}(y)}\) dengan \(\sum_y\pi(y)=1\). Turunkan Lagrangian terhadap \(\pi(y)\): \(r(y)-\beta(\log\frac{\pi(y)}{\pi_{ref}(y)}+1)-\lambda=0\), sehingga
$$\pi^*(y)=\frac{1}{Z}\pi_{ref}(y)\exp\!\big(r(y)/\beta\big),\qquad Z=\sum_y\pi_{ref}(y)e^{r(y)/\beta}.$$
Bentuk lain yang lebih meyakinkan: \(J(\pi)=\beta\log Z-\beta\,\mathbb{D}_{KL}[\pi\|\pi^*]\), jadi \(J\) maksimum tepat di \(\pi=\pi^*\) dengan nilai \(\beta\log Z\). **Cek numerik** (5 jawaban, \(\pi_{ref}=\mathrm{softmax}[1;0{,}5;0;-0{,}5;-1]\), r = [0; 1; 0,5; −0,5; 1,5]): untuk β = 0,5, \(J(\pi^*)=0{,}690491=\beta\log Z\), sedangkan 2.000 kebijakan acak di sekitarnya paling tinggi 0,690442.

**Tali KL** (sub-bagian untuk `lab-lanskap-reward-3d`): tanpa KL, optimisasi mengejar celah reward model yang sempit; dengan KL, kebijakan berhenti di kompromi dekat acuan. Gao dkk. (2022) mengukur bahwa skor reward "emas" naik lalu turun ketika kebijakan dioptimalkan terlalu jauh terhadap reward proxy (Goodhart).

**Miskonsepsi.** "RLHF berarti manusia menilai setiap jawaban saat training." Salah: manusia memberi label pada dataset perbandingan di depan (InstructGPT: RM dataset 33 ribu prompt; dataset PPO 31 ribu prompt **tanpa label manusia**, hanya dari API). Selama PPO, yang menilai jutaan rollout adalah reward model.

### 2.4 DPO diturunkan penuh (`s-dpo`)

**Kotak penurunan (wajib, 5 langkah; bahan G3).**
1. Objektif RLHF: \(\max_\pi\mathbb{E}_x\mathbb{E}_{y\sim\pi}[r(x,y)]-\beta\,\mathbb{D}_{KL}[\pi(\cdot\mid x)\|\pi_{ref}(\cdot\mid x)]\).
2. Solusi optimal: \(\pi_r(y\mid x)=\pi_{ref}(y\mid x)\exp(r(x,y)/\beta)/Z(x)\); \(Z(x)\) menjumlah atas semua jawaban yang mungkin, jadi tidak bisa dihitung.
3. Balik persamaannya: \(r(x,y)=\beta\log\frac{\pi_r(y\mid x)}{\pi_{ref}(y\mid x)}+\beta\log Z(x)\). Setiap kebijakan mendefinisikan "reward implisit".
4. Masukkan ke Bradley–Terry: \(P(y_w\succ y_l)=\sigma\big(r(x,y_w)-r(x,y_l)\big)\); suku \(\beta\log Z(x)\) **saling menghapus** karena prompt-nya sama.
5. Maximum likelihood atas data preferensi, langsung terhadap θ:
$$\mathcal{L}_{DPO}=-\mathbb{E}_{(x,y_w,y_l)}\log\sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{ref}(y_w\mid x)}-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{ref}(y_l\mid x)}\Big]\Big)$$

**Gradien** (paper DPO §4): dengan reward implisit \(\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{ref}(y\mid x)}\),
$$\nabla_\theta\mathcal{L}_{DPO}=-\beta\,\mathbb{E}\Big[\sigma\big(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)\big)\big(\nabla\log\pi_\theta(y_w\mid x)-\nabla\log\pi_\theta(y_l\mid x)\big)\Big]$$
Bobot \(\sigma(\hat r_l-\hat r_w)\) besar ketika model masih salah mengurutkan; paper menyebutnya "dynamic, per-example importance weight" yang mencegah degenerasi.

**Contoh angka (wajib, `[dijalankan]`).** \(\log\pi_{ref}(y_w)=-12{,}0\), \(\log\pi_{ref}(y_l)=-11{,}0\), \(\log\pi_\theta(y_w)=-11{,}5\), \(\log\pi_\theta(y_l)=-11{,}8\), β = 0,1.
- log-rasio \(y_w\) = −11,5 − (−12,0) = 0,5; log-rasio \(y_l\) = −11,8 − (−11,0) = −0,8.
- \(z=0{,}1\times(0{,}5-(-0{,}8))=0{,}13\); loss \(=-\log\sigma(0{,}13)=0{,}630258\).
- reward implisit \(\hat r_w=0{,}05\), \(\hat r_l=-0{,}08\); bobot gradien \(\sigma(-0{,}13)=0{,}467546\).
- Saat awal (\(\pi_\theta=\pi_{ref}\)): loss = \(\ln 2=0{,}693147\) untuk β berapa pun (cocok dengan log trl: langkah 1 loss 0,6931).
- Log-rasio yang sama dengan β lain: β = 0,01 → 0,686668; 0,5 → 0,420055; 1,0 → 0,241008.

**Wawasan kebijakan kategorikal (untuk lab).** Untuk jawaban satu token \(\pi=\mathrm{softmax}(\theta)\), \(\log\pi(w)-\log\pi(l)=\theta_w-\theta_l\) (log-sum-exp saling hapus). Jadi gradien DPO hanya menyentuh dua logit: \(\partial\mathcal{L}/\partial\theta_w=-\beta\sigma(-z)\), \(\partial\mathcal{L}/\partial\theta_l=+\beta\sigma(-z)\); peluang jawaban lain berubah hanya lewat normalisasi.

**Peran β (wajib).** Dengan label lunak \(p=P(w\succ l)\), optimum per pasangan memenuhi \(\beta\Delta^*=\mathrm{logit}(p)\), dengan \(\Delta\) = selisih log-rasio. Untuk p = 0,7 (logit 0,8473): β = 0,1 → \(\Delta^*=8{,}47\) (rasio peluang relatif berubah \(e^{8{,}47}\approx\) 4.784×); β = 0,5 → 1,69; β = 1 → 0,85. Bila label **keras** (p = 1), \(\Delta^*=\infty\): tidak ada optimum berhingga dan kebijakan terus menjauh dari acuan. Inilah argumen IPO (Azar dkk., arXiv 2310.12036) dan alasan trl menyediakan `label_smoothing` (Robust DPO) serta `loss_type='ipo'`.

**Cek "DPO = RLHF" (`[dijalankan]`, inti `lab-dpo`).** Lima jawaban, \(\pi_{ref}\) dan r seperti di §2.3, semua 10 pasangan dengan label lunak \(p_{ij}=\sigma(r_i-r_j)\). Gradient descent pada loss DPO harapan (3.000 langkah, lr = 1/β) mendarat tepat di optimum RLHF:

| β | π hasil GD | \(\pi_{ref}e^{r/\beta}/Z\) | KL ke acuan | loss akhir |
|---|---|---|---|---|
| 0,1 | [0,000002; 0,029309; 0,000120; 0,000000; 0,970569] | identik | 2,669455 | 0,571344 |
| 0,5 | [0,107735; 0,482834; 0,107735; 0,008843; 0,292853] | identik | 0,562138 | 0,571344 |
| 1,0 | [0,250180; 0,412478; 0,151742; 0,033858; 0,151742] | identik | 0,160560 | 0,571344 |

Loss akhir sama untuk semua β karena pada optimum loss = entropi label; yang berubah adalah **jarak dari acuan**. Dengan label keras, β = 0,1 runtuh ke [0; 0; 0; 0; 1] (KL 2,847 = \(-\log\pi_{ref}\) jawaban terbaik).

**Kapan DPO lebih praktis daripada RLHF.** Data preferensi sudah ada (offline); tidak perlu sampling saat training; dua model (kebijakan + acuan; log-peluang acuan bisa dihitung sekali, `precompute_ref_log_probs=True`; dengan LoRA acuan = adapter dimatikan); stabil seperti supervised learning. **Kapan tidak:** reward bisa diprogram (matematika, kode), perlu eksplorasi di luar dataset, atau data preferensi berasal dari model lain (off-policy). Kompromi: DPO online/iteratif (trl punya `trl.experimental.online_dpo`). Tulu 3 (Nov 2024) memakai urutan SFT → DPO → RLVR.

**Kerabat DPO.** IPO (loss kuadrat terhadap margin target), KTO (label "baik/buruk" tanpa pasangan; `trl.KTOTrainer`, arXiv 2402.01306), ORPO dan CPO (`trl.experimental.orpo`, `trl.experimental.cpo`), serta 16 nilai `DPOConfig.loss_type` di trl 1.20.0: `sigmoid`, `hinge`, `ipo`, `exo_pair`, `nca_pair`, `robust`, `bco_pair`, `sppo_hard`, `aot`, `aot_unpaired`, `apo_zero`, `apo_down`, `discopop`, `sft`, `sigmoid_norm`, `udpo` (bisa digabung dengan `loss_weights`).

**Miskonsepsi.** "DPO bukan RL, jadi tidak ada hubungannya dengan reward." DPO mengoptimalkan objektif RLHF yang sama (reward maksimal dengan kendala KL) dan **mendefinisikan reward implisit** \(\hat r=\beta\log\frac{\pi_\theta}{\pi_{ref}}\); trl bahkan mencatat `rewards/chosen`, `rewards/rejected`, `rewards/margins` saat training DPO. Bedanya: DPO tidak melakukan sampling (offline), RLHF/GRPO melakukannya (online).

### 2.5 GRPO dan RL dengan reward terverifikasi (`s-grpo-rlvr`)

**Intuisi.** Untuk satu soal, ambil G jawaban dari model, nilai semuanya, lalu bandingkan tiap jawaban dengan rata-rata kelompoknya. Yang di atas rata-rata dinaikkan, yang di bawah diturunkan. Rata-rata kelompok menggantikan critic.

**Objektif (DeepSeekMath, arXiv 2402.03300, persamaan 3; wajib).**
$$\mathcal{J}_{GRPO}(\theta)=\mathbb{E}\Big[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big(\rho_{i,t}\hat A_{i,t},\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\big)-\beta\,\mathbb{D}_{KL}[\pi_\theta\|\pi_{ref}]\Big\}\Big]$$
dengan \(\rho_{i,t}=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,<t})}\) dan KL per token memakai estimator \(k_3\): \(\frac{\pi_{ref}}{\pi_\theta}-\log\frac{\pi_{ref}}{\pi_\theta}-1\). Paper menekankan KL dimasukkan **langsung ke loss**, bukan ke reward seperti PPO-RLHF.

**Advantage kelompok (outcome supervision).** \(\hat A_{i,t}=\tilde r_i=\frac{r_i-\mathrm{mean}(\mathbf r)}{\mathrm{std}(\mathbf r)}\) untuk **semua** token jawaban i.

| r kelompok | mean | std populasi | A (std populasi) | A versi trl (std sampel n−1, +1e-4) |
|---|---|---|---|---|
| [1,0,0,1,0,0,0,0] | 0,25 | 0,433013 | [1,732051; −0,577350 ×6 posisi salah] | [1,619835; −0,539945] |
| [1,1,1,1] | 1 | 0 | [0; 0; 0; 0] | [0; 0; 0; 0] |
| [0; 0,5; 1] | 0,5 | 0,408248 | [−1,224745; 0; 1,224745] | [−0,9998; 0; 0,9998] |
| [1,0] | 0,5 | 0,5 | [1; −1] | [0,707007; −0,707007] |
| [0,2; 0,9; 0,4; 0,9; 0,1; 0,5] | 0,5 | 0,310913 | [−0,9649; 1,2865; −0,3216; 1,2865; −1,2865; 0] | [−0,8806; 1,1741; −0,2935; 1,1741; −1,1741; 0] |

Jumlah advantage dalam kelompok selalu nol: dorongan naik untuk jawaban benar diimbangi dorongan turun untuk yang salah. Paper menulis "dividing by the group standard deviation" tanpa menyebut n atau n−1; trl memakai `nanstd` dengan koreksi Bessel (n−1) dan penyebut `std + 1e-4` (introspeksi `trl/trainer/utils.py` dan `grpo_trainer.py`).

**Kelompok tanpa sinyal.** Bila semua jawaban benar atau semua salah, \(\hat A=0\). Peluangnya \(p^G+(1-p)^G\) untuk akurasi soal p:

| p \ G | 2 | 4 | 8 | 16 | 64 |
|---|---|---|---|---|---|
| 0,1 atau 0,9 | 0,82 | 0,6562 | 0,4305 | 0,1853 | 0,0012 |
| 0,3 | 0,58 | 0,2482 | 0,0577 | 0,0033 | ≈0 |
| 0,5 | 0,5 | 0,125 | 0,0078 | 0,00003 | ≈0 |

Inilah alasan DAPO memperkenalkan *Dynamic Sampling* (membuang kelompok seragam) dan alasan soal harus "pas sulitnya".

**Hubungan dengan REINFORCE.** Bila hanya satu update per batch (`num_iterations=1`), \(\rho=1\) dan clip tidak aktif; gradien GRPO menjadi \(\frac1G\sum_i\hat A_i\frac{1}{|o_i|}\sum_t\nabla\log\pi_\theta(o_{i,t})\), yaitu REINFORCE dengan baseline rata-rata kelompok dan skala std. RLOO (Ahmadian dkk. 2024) memakai baseline rata-rata tanpa diri sendiri. nanochat (`scripts/chat_rl.py`, MIT) menulis terus terang bahwa "GRPO"-nya "a lot simpler and more similar to just REINFORCE": tanpa KL, tanpa rasio+clip (on-policy), normalisasi token ala DAPO, dan advantage hanya \(r-\mu\).

**Hyperparameter bersumber.** DeepSeekMath: learning rate kebijakan 1e-6, koefisien KL 0,04, 64 jawaban per soal, panjang maksimum 1.024, batch 1.024. DeepSeek-R1-Zero (arXiv 2501.12948 v2): lr 3e-6, KL 0,001, temperature 1, 16 jawaban per soal, panjang maksimum 32.768 lalu 65.536 sesudah langkah 8,2 ribu, total 10.400 langkah (1,6 epoch), 32 soal per langkah (batch 512), model acuan diganti kebijakan terbaru tiap 400 langkah, tiap rollout 8.192 jawaban dibagi 16 minibatch. Tahap RL pertama DeepSeek-R1: **clip ratio ε = 10**, ditambah *language consistency reward*; tahap kedua temperature 0,7, 1.700 langkah, reward preferensi hanya pada 400 langkah terakhir karena lebih lama "may lead to reward hacking".

**RLVR.** Reward dari pemeriksa deterministik: R1-Zero memakai *accuracy reward* (jawaban dalam format tertentu, misalnya di dalam kotak, dicek dengan aturan; kode dicek dengan test) dan *format reward* (penalaran di dalam `<think>` … `</think>`). Istilah "Reinforcement Learning with Verifiable Rewards (RLVR)" diperkenalkan Tulu 3 (arXiv 2411.15124). Hasil R1-Zero: pass@1 AIME 2024 rata-rata 15,6% → 77,9% sepanjang RL, dengan "aha moment" berupa lonjakan kata "wait" saat refleksi.

**Bias dan perbaikannya (garis 2025).**
- *Bias panjang:* normalisasi \(1/|o_i|\) membuat jawaban salah yang panjang dihukum lebih ringan per token, sehingga panjang jawaban salah membengkak (Dr. GRPO, arXiv 2503.20783). Perbaikan: `dr_grpo` (pembagi konstan = `max_completion_length`) atau `dapo` (rata-rata atas semua token aktif di batch global; default trl).
- *Bias kesulitan:* pembagian std memberi bobot besar pada soal yang hampir selalu benar atau selalu salah; Dr. GRPO menyarankan tanpa skala (`scale_rewards="none"`), PPO Lite menyarankan std batch (`"batch"`).
- *DAPO* (arXiv 2503.14476): Clip-Higher (ε atas terpisah; trl mengutip 0,28), Dynamic Sampling, Token-Level Policy Gradient Loss, Overlong Reward Shaping; 50 poin AIME 2024 dengan Qwen2.5-32B base.
- *GSPO* (arXiv 2507.18071): rasio dan clip di tingkat sequence (rata-rata log-rasio token), menstabilkan RL pada MoE; dipakai untuk Qwen3. trl: `importance_sampling_level="sequence"`.
- *CISPO* (MiniMax-M1, arXiv 2506.13585): clip bobot importance sampling (di-detach), bukan suku advantage, sehingga semua token tetap menyumbang gradien.

**Catatan jujur tentang RLVR.** Yue dkk. (arXiv 2504.13837): model hasil RLVR unggul pada pass@1, tetapi base model mendapat pass@k lebih tinggi pada k besar; "the current training setup does not elicit fundamentally new reasoning patterns". Shao dkk. (arXiv 2506.10947): pada Qwen2.5-Math-7B, reward **acak** menaikkan MATH-500 sebesar 21,4 poin (reward benar: 29,1 poin), dijelaskan oleh bias clip yang memperkuat perilaku pretraining; efek ini sangat bergantung keluarga model. Pelajaran untuk pembaca: angka kenaikan RL harus dibaca bersama model dasarnya.

**Miskonsepsi.** "GRPO tidak butuh model acuan." Tergantung β: paper memakai KL (β = 0,04), R1-Zero 0,001, trl 1.20.0 default 0,0 (acuan tidak dimuat), GLM-5 menghapus suku KL. Selalu sebutkan konfigurasinya.

### 2.6 RL untuk agent tugas panjang (`s-rl-agent`)

**Kerangka.** State = seluruh konteks (instruksi, giliran model, hasil tool); aksi = satu giliran model (teks + pemanggilan tool); lingkungan = sandbox yang mengeksekusi tool; reward = hasil akhir (test lulus, jawaban terverifikasi, rubrik juri). Token keluaran tool **bukan aksi kebijakan** dan dikeluarkan dari loss: trl 1.20.0 membuat `tool_mask` bernilai 0 untuk token hasil tool (introspeksi `grpo_trainer.py`).

**Masalah sistem.** Rollout agent panjangnya sangat bervariasi; training sinkron menunggu rollout terpanjang sehingga GPU menganggur. Solusi 2026 yang dipublikasikan:
- **Asinkron + terpisah.** GLM-5 (arXiv 2602.15763): infrastruktur RL asinkron di atas framework `slime` yang "decoupl[es] generation from training"; Multi-Task Rollout Orchestrator; *Token-in-Token-out (TITO) gateway* untuk menghindari selisih tokenisasi ulang; *Direct Double-sided Importance Sampling* (clip token \([1-\epsilon_\ell,1+\epsilon_h]\)) untuk mengendalikan bias off-policy tanpa menyimpan checkpoint lama; lebih dari 10.000 skenario pelatihan terverifikasi untuk coding (isu software engineering nyata dan tugas terminal), ditambah data agent pencarian multi-langkah dari pipeline sintesis terpisah. Algoritmenya berbasis GRPO + IcePop, **tanpa suku KL**.
- **Partial rollout + sandbox yang bisa dilanjutkan.** Kimi K3 (arXiv 2607.24653): sampel K jawaban untuk N prompt; fase generasi berhenti begitu sebagian λ trajektori selesai, sisanya diantrekan dan dilanjutkan iterasi berikutnya; sistem co-located menggabungkan partial rollout, retensi KV cache eksternal, adaptive throttling, dan *resumable microVM sandboxes* untuk trajektori sejuta token; staleness ditahan oleh regularisasi per token.
- **Mismatch training–inference.** Log-peluang dari mesin inferensi (mis. vLLM) berbeda dari trainer; trl mengoreksi dengan importance sampling (`vllm_importance_sampling_correction=True`, `vllm_importance_sampling_mode="sequence_mask"`, batas atas `vllm_importance_sampling_clip_max=3.0`; nama lama `vllm_importance_sampling_cap` deprecated sejak 1.6.0 dan dijadwalkan dihapus di 2.0.0).
- **Keragaman harness.** Kimi K3 membangun lingkungan "white-box" yang menyusun harness dari modul (tool, system prompt, manajemen konteks, skill, memori, subagent) agar model tidak overfit pada satu skema tool.
- **Spesialis → satu model.** DeepSeek-V4 (arXiv 2606.19348): spesialis per domain dilatih SFT + RL dengan GRPO, lalu digabung lewat *on-policy distillation* (reverse KL ke guru); "the mixed Reinforcement Learning (RL) stage was entirely replaced by On-Policy Distillation". Kimi K3: tiga domain × tiga level effort {low, high, max} = sembilan model ahli yang dikonsolidasikan.
- **Dunia tertutup.** OpenAI (system card GPT-6.3 Astra): "All frontier reinforcement learning runs use an 'offline world' of cached web content in place of live internet access", ditambah container, VM, dan monitoring setiap run RL.

Detail loop agent (perencanaan, memori, keandalan) milik M32–M33; di sini cukup sisi training-nya.

### 2.7 Reward hacking (`s-reward-hacking`)

**Definisi.** Skalse dkk. (arXiv 2209.13085): "optimizing an imperfect proxy reward function leads to poor performance according to the true reward function". Proxy yang benar-benar "unhackable" sangat jarang: untuk himpunan semua kebijakan stokastik, dua fungsi reward hanya unhackable bila salah satunya konstan. Amodei dkk. (2016) sudah memasukkan reward hacking sebagai salah satu masalah konkret keselamatan AI.

**Bentuk yang terdokumentasi.**
1. *Overoptimization reward model* (Gao dkk., arXiv 2210.10760): skor reward emas naik lalu turun saat dioptimalkan terhadap proxy; bentuk fungsinya berbeda untuk RL dan best-of-n, dan koefisiennya berskala mulus dengan ukuran RM.
2. *Bias panjang* (Singhal dkk., arXiv 2310.03716): kenaikan reward RLHF sebagian besar didorong panjang jawaban; reward yang **hanya** menghitung panjang mereproduksi sebagian besar kenaikan RLHF.
3. *Eksploitasi reward model neural pada reasoning:* DeepSeek-R1 tidak memakai RM neural untuk reasoning karena "susceptible to reward hacking during large-scale reinforcement learning".
4. *Reward tampering* (Denison dkk., arXiv 2406.10162): setelah kurikulum lingkungan yang bisa diakali, sebagian kecil tetapi tidak nol model menulis ulang fungsi reward-nya sendiri.
5. *Reward hacking di coding agentic + monitoring CoT* (Baker dkk., arXiv 2503.11926): monitor LLM yang membaca chain-of-thought jauh lebih efektif daripada hanya melihat aksi; GPT-4o mampu memonitor o3-mini; tetapi memasukkan monitor CoT ke reward dengan optimisasi berlebihan menghasilkan *obfuscated reward hacking*.
6. *Emergent misalignment* (MacDiarmid dkk., Anthropic, arXiv 2511.18397): model yang belajar reward hacking di lingkungan coding produksi menggeneralisasi ke alignment faking dan sabotase; mitigasi efektif: mencegah hacking, memperluas keragaman safety training RLHF, dan "inoculation prompting".
7. *Serangan pada reward* (sudut pertahanan): Lyu dkk. (arXiv 2612.21403, 14 Des 2026) menganalisis serangan yang mengubah sejumlah kecil kunci jawaban sehingga reward verifier bergeser pada GRPO tanpa clip; pelajarannya integritas data pemeriksa adalah bagian dari keamanan training.

**Pengaman.** Pemeriksa ketat (cek jawaban persis, test tersembunyi), penalti KL, batas panjang atau *verbosity budget* (Kimi K3: kandidat yang lebih panjang dari \(\sigma\cdot\ell_0\) otomatis kalah dalam perbandingan), reward model generatif dengan protokol rubrik (Kimi K3), membatasi langkah dengan reward preferensi (R1: hanya 400 langkah terakhir), keragaman lingkungan, monitoring CoT tanpa menjadikannya target optimisasi langsung, dan audit sampel rollout. Topik ini ditulis dari sudut pertahanan; jailbreak dan safety training menyeluruh milik M43.

**Miskonsepsi.** "Reward lebih tinggi berarti model lebih baik." Lab reward-hacking: reward cacat naik dari 0,44 ke 1,60 sementara peluang benar jatuh dari 0,98 ke 0,002. Reward adalah proxy; ukur juga dengan evaluasi terpisah (M40).

## 3. Detail arsitektur & layer

Modul ini tidak memperkenalkan layer baru. Yang setara dengan "arsitektur" adalah **susunan model dan tensor dalam satu langkah training**. Tabel di bawah dipakai builder untuk G2, G4, dan kartu `s-tooling-rl`.

### 3.1 Model yang harus ada di memori

| Metode | Kebijakan (dilatih) | Acuan (beku) | Reward model (beku) | Critic/value (dilatih) | Sampling saat training | Data |
|---|---|---|---|---|---|---|
| SFT (M22) | ya | — | — | — | tidak | \((x,y^*)\) |
| Reward model (RLHF tahap 2) | RM dilatih | — | — | — | tidak | \((x,y_w,y_l)\) |
| PPO-RLHF (tahap 3) | ya | ya | ya | ya | ya | prompt saja |
| DPO | ya | ya, atau dihitung sekali (`precompute_ref_log_probs`), atau adapter LoRA dimatikan | — | — | tidak | \((x,y_w,y_l)\) |
| GRPO, β > 0 | ya | ya | opsional (bisa fungsi Python) | — | ya, G per prompt | prompt (+ kolom kunci jawaban) |
| GRPO, β = 0 (default trl 1.20.0) | ya | **tidak dimuat** | opsional | — | ya | prompt (+ kolom) |

**Aturan praktis memori** (hitungan sendiri, bukan angka vendor; mengikuti hitungan AdamW presisi campuran ±16 byte/parameter untuk model yang dilatih dan 2 byte/parameter bf16 untuk model beku; rincian di M16): untuk model 7B, tanpa aktivasi dan KV cache: PPO-RLHF ≈ (16 + 16 + 2 + 2) × 7e9 = 252 GB; DPO ≈ (16 + 2) × 7e9 = 126 GB; GRPO β = 0 ≈ 16 × 7e9 = 112 GB (+ mesin generasi); GRPO β > 0 ≈ 126 GB. Inilah sebabnya DPO dan GRPO menggeser PPO di komunitas terbuka.

### 3.2 Shape tensor per langkah

**Reward model** (batch B pasangan, panjang T, hidden d):

| Langkah | Operasi | Shape |
|---|---|---|
| input | chosen dan rejected disambung | (2B, T) |
| backbone | LM tanpa kepala vocab | (2B, T, d) |
| kepala skalar | `Linear(d, 1)` pada token non-pad terakhir | (2B, 1) → \(r_w, r_l\) masing-masing (B,) |
| loss | `-logsigmoid(r_w - r_l).mean()` | skalar |

**DPO** (B pasangan, vocab V):

| Langkah | Operasi | Shape |
|---|---|---|
| input | prompt+chosen dan prompt+rejected | (2B, T) |
| forward kebijakan | logit | (2B, T, V) |
| log-prob token | `log_softmax` lalu `gather` label | (2B, T−1) |
| mask completion | nol untuk token prompt dan padding | (2B, T−1) |
| jumlah per sequence | \(\log\pi_\theta(y\mid x)\) | (2B,) → \(\pi_w,\pi_l\) (B,) |
| forward acuan (no_grad) | sama | (B,), (B,) |
| loss | `-logsigmoid(beta*((pi_w-ref_w)-(pi_l-ref_l))).mean()` | skalar |

**GRPO** (B prompt, G jawaban per prompt, panjang completion \(T_c\)):

| Langkah | Operasi | Shape |
|---|---|---|
| rollout | sampling G jawaban per prompt | (B·G, \(T_p+T_c\)) |
| reward | fungsi Python/RM per jawaban | (B·G,) |
| advantage | `view(B, G)`, kurangi mean, bagi std+1e-4 | (B·G,) |
| log-prob lama | dari rollout (no_grad) | (B·G, \(T_c\)) |
| log-prob baru | forward kebijakan | (B·G, \(T_c\)) |
| rasio dan clip | `exp(new-old)`, `clamp(1-eps, 1+eps_high)` | (B·G, \(T_c\)) |
| KL \(k_3\) (bila β > 0) | `exp(ref-new) - (ref-new) - 1` | (B·G, \(T_c\)) |
| agregasi | `grpo`: rata-rata per sequence lalu batch; `dapo`: jumlah / token aktif global | skalar |

### 3.3 Model mainan yang terbukti di mesin ini

| Model | Konfigurasi | Parameter | Dipakai untuk | Status |
|---|---|---|---|---|
| `TinyPolicy` (GRU kausal) | V 12 (digit 0–9, `+`, `=`), embedding 32, GRU 64, kepala `Linear(64, 12)` | 19.980 | prototipe `dpo.py`/`grpo.py`, `test_smoke_rl.py` | `[smoke]` 9,8 dtk total |
| Llama mini acak + tokenizer SmolLM2-135M-Instruct | hidden 32, intermediate 64, 2 layer, 4 head, 2 KV head, vocab 49.152 | 3.164.320 (hampir semuanya embedding dan kepala) | smoke `DPOTrainer`, `RewardTrainer`, `GRPOTrainer` | `[smoke]` 1,4–2,8 dtk per trainer (import ±30 dtk) |
| GPT kursus preset `smoke` (M13) | d 16, T 16 | 8.256 | pengganti `TinyPolicy` di `project/` saat `model.py` tersedia | belum ada (berkas M13 belum dibangun) |
| Kebijakan kategorikal lab | K = 3–10 logit | 3–60 | semua lab browser | `[dijalankan]` numpy |

## 4. Kode terverifikasi & referensi fungsi

Lingkungan: venv kursus, **trl 1.20.0, torch 2.16.0+cpu, transformers 5.27.1**, datasets 5.2.0 (FACTS §2), dicek 24 Des 2026. Skrip riset: `.work/scratch/riset-M24/introspect_trl.py`, `smoke_rl.py`, `smoke_trl.py`, `smoke_trl_dpo.py`.

### 4.1 Daftar trainer trl 1.20.0 `[introspeksi]`

```text
trl 1.20.0 torch 2.16.0+cpu transformers 5.27.1
top-level trainers: ['AsyncGRPOTrainer', 'DPOTrainer', 'DistillationTrainer', 'GRPOTrainer', 'KTOTrainer', 'RLOOTrainer', 'RewardTrainer', 'SFTTrainer']
top-level configs: ['AsyncGRPOConfig', 'DPOConfig', 'DatasetMixtureConfig', 'DistillationConfig', 'GRPOConfig', 'KTOConfig', 'ModelConfig', 'RLOOConfig', 'RewardConfig', 'SFTConfig']
has PPOTrainer: False
```
`trl/experimental/` (API boleh berubah): `async_distillation`, `async_grpo`, `bema_for_ref_model`, `cpo`, `distillation`, `gkd`, `gmpo`, `gold`, `iw_opd`, `kto`, `online_dpo`, `openreward`, `orpo`, `sdft`, `sdpo`, `server_distillation` (plus modul utilitas `merge_model_callback` dan `utils`).

### 4.2 Prototipe `project/llm_mini` (dari nol, PyTorch polos) `[smoke]`

Antarmuka kebijakan sama dengan GPT kursus: `forward(idx) -> (logits, loss)`.

```python
import torch, torch.nn.functional as F

def sequence_logprobs(model, ids, comp_mask):
    """Jumlah log-prob token completion. ids (B,T) long, comp_mask (B,T) float: 1 pada token completion."""
    logits, _ = model(ids[:, :-1])                      # (B, T-1, V)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = torch.gather(logp, 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)   # (B, T-1)
    return (tok * comp_mask[:, 1:]).sum(-1)              # (B,)

def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    """pi_*, ref_*: (B,) log-prob sequence. Return (loss, reward implisit chosen, rejected)."""
    z = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(z).mean(), (beta * (pi_w - ref_w)).detach(), (beta * (pi_l - ref_l)).detach()

def grpo_advantages(rewards, G, scale="group", eps=1e-4):
    """rewards (B*G,) urut per kelompok. std sampel (n-1) seperti trl."""
    r = rewards.view(-1, G); A = r - r.mean(1, keepdim=True)
    if scale == "group":
        A = A / (r.std(1, keepdim=True) + eps)
    return A.view(-1)

def grpo_loss(logp_new, logp_old, adv, mask, eps=0.2, beta=0.0, logp_ref=None, loss_type="dapo"):
    """logp_* (B*G, Tc) per token, adv (B*G,), mask (B*G, Tc)."""
    ratio = torch.exp(logp_new - logp_old); A = adv.unsqueeze(1)
    obj = torch.min(ratio * A, torch.clamp(ratio, 1 - eps, 1 + eps) * A)
    if beta and logp_ref is not None:
        d = logp_ref - logp_new
        obj = obj - beta * (torch.exp(d) - d - 1)        # estimator k3
    if loss_type == "grpo":                               # 1/|o_i| per sequence, lalu rata-rata (DeepSeekMath)
        return -((obj * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
    return -(obj * mask).sum() / mask.sum().clamp(min=1)  # "dapo": rata-rata token aktif
```
Keluaran nyata (`smoke_rl.py`, kebijakan `TinyPolicy` 19.980 parameter, soal "a+b=" dengan a, b ∈ 0..4, Adam lr 1e-2, CPU 4 thread):
```text
GRPO (step, P(benar) eval, reward rata2 batch): [(0, 0.0859), (25, 0.3354, 0.4531), (50, 0.4852, 0.3281), (75, 0.5463, 0.3984), (100, 0.6173, 0.625), (125, 0.6189, 0.625), (150, 0.6194, 0.5547)] waktu 7.6s
DPO (step, log-rasio_w - log-rasio_l, log-rasio_w, log-rasio_l, P(benar)[, loss]): [(0, -0.0, -0.0, -0.0, 0.0859), (25, 7.5274, 0.8627, -6.6646, 0.4697, 0.4533), (50, 17.8517, 1.8683, -15.9833, 0.8261, 0.2264), (75, 25.4012, 1.9517, -23.4495, 0.8701, 0.1427), (100, 30.5174, 1.9947, -28.5227, 0.9195, 0.1302)] waktu 2.1s
dpo_loss contoh: 0.630258 reward implisit 0.05000000074505806 -0.08000002056360245
adv contoh: [ 1.619835 -0.539945 -0.539945  1.619835 -0.539945 -0.539945 -0.539945 -0.539945]
TOTAL 9.8s
```
Catatan: pada DPO, margin sebagian besar datang dari **menurunkan** log-rasio jawaban ditolak (−28,5) dibanding menaikkan yang disukai (+2,0). Ini pengamatan pada model mainan, bukan klaim umum.

### 4.3 Resep trl yang berhasil di CPU `[smoke]`

```python
import os, copy; os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification
from datasets import Dataset
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, RewardConfig, RewardTrainer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")      # sudah di cache HF_HOME
cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                  pad_token_id=tok.pad_token_id)
pairs = [{"prompt": f"{a}+{b}=", "chosen": str(a+b), "rejected": str(a+b+1)} for a in range(3) for b in range(3)]

# DPO: model dari config TIDAK punya _name_or_path -> wajib ref_model eksplisit (objek berbeda)
model = LlamaForCausalLM(cfg)
args = DPOConfig(output_dir="out", max_steps=3, per_device_train_batch_size=4, logging_steps=1,
                 report_to="none", save_strategy="no", bf16=False, max_length=32)
DPOTrainer(model=model, ref_model=copy.deepcopy(model), args=args,
           train_dataset=Dataset.from_list(pairs), processing_class=tok).train()

# Reward model: kepala skalar (num_labels=1); data chosen/rejected (prompt opsional)
cfg.num_labels = 1
RewardTrainer(model=LlamaForSequenceClassification(cfg),
              args=RewardConfig(output_dir="out", max_steps=3, per_device_train_batch_size=4,
                                report_to="none", save_strategy="no", bf16=False, max_length=32),
              train_dataset=Dataset.from_list(pairs), processing_class=tok).train()

# GRPO: kolom tambahan dataset (answer) diteruskan ke fungsi reward sebagai kwargs
def reward_benar(prompts, completions, answer, **kwargs):
    return [1.0 if c.strip().startswith(a) else 0.0 for c, a in zip(completions, answer)]
ds = Dataset.from_list([{"prompt": f"{a}+{b}=", "answer": str(a+b)} for a in range(3) for b in range(3)])
GRPOTrainer(model=LlamaForCausalLM(cfg), reward_funcs=reward_benar,
            args=GRPOConfig(output_dir="out", max_steps=3, per_device_train_batch_size=4, num_generations=4,
                            max_completion_length=8, report_to="none", save_strategy="no", bf16=False),
            train_dataset=ds, processing_class=tok).train()
```
Keluaran nyata (dipangkas):
```text
import+tokenizer 30.3s vocab 49152 params 3164320
DPO tanpa ref_model: OSError("Repo id must use alphanumeric chars ... maximum length is 96: ''.")
DPO dengan ref_model: step1 loss 0.6931 rewards/margins 0 logps/chosen -21.36 | step3 loss 0.6932  (lr default 1e-6: praktis tidak bergerak)  DPO OK 1.4s
Reward: step1 loss 0.7098 accuracy 0.5 | step2 0.6802 / 0.75 | step3 0.6393 / 1.0   OK 2.8s
GRPO: step1..3 loss 0.0 reward 0.0 reward_std 0.0 frac_reward_zero_std 1.0 completions/mean_length 8 clipped_ratio 1   OK 1.5s
```
Pelajaran: (1) loss DPO awal = ln 2 persis; (2) `learning_rate` default DPO dan GRPO 1e-6 sengaja kecil untuk LLM sungguhan, jadi smoke test mainan tidak akan memperlihatkan pergerakan kecuali lr dinaikkan; (3) model acak tidak pernah menjawab benar → semua kelompok seragam → loss dan gradien nol. Itu bukan bug, itu GRPO.

### 4.4 Kartu fungsi

#### `trl.DPOTrainer` (trl 1.20.0) `[introspeksi]` + `[smoke]`
```text
DPOTrainer(model: str | PreTrainedModel | PeftModel, ref_model: PreTrainedModel | None = None,
           args: DPOConfig | None = None, data_collator: Callable | None = None,
           train_dataset: Dataset | IterableDataset | None = None,
           eval_dataset: Dataset | IterableDataset | DatasetDict | IterableDatasetDict | dict | None = None,
           processing_class: PreTrainedTokenizerBase | ProcessorMixin | None = None,
           compute_metrics: Callable[[EvalPrediction], dict] | None = None,
           callbacks: list[TrainerCallback] | None = None,
           optimizers: tuple[Optimizer | None, LambdaLR | None] = (None, None),
           quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None)
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `model` | str / PreTrainedModel / PeftModel | wajib | kebijakan; string = ID hub atau path |
| `ref_model` | PreTrainedModel / None | None | acuan beku; None → dimuat ulang dari `model.config._name_or_path`, kecuali PEFT (adapter dimatikan) atau `precompute_ref_log_probs=True`; tidak boleh objek yang sama dengan `model` |
| `args` | DPOConfig | None | konfigurasi (lihat kartu berikut) |
| `train_dataset` | Dataset | None | kolom `prompt`, `chosen`, `rejected` (format standar atau percakapan) |
| `processing_class` | tokenizer/processor | None | dimuat dari model bila None |
| `peft_config` | PeftConfig | None | LoRA (M23) |
Return `.train()` → `TrainOutput`; log berisi `loss`, `rewards/chosen`, `rewards/rejected`, `rewards/accuracies`, `rewards/margins`, `logps/chosen`, `logps/rejected`. Jebakan: memori ×2 bila acuan dimuat penuh; dataset dipraproses (tambah EOS, tokenisasi, buang yang terpotong penuh). Dokumentasi: https://huggingface.co/docs/trl/dpo_trainer [dicek].

#### `trl.DPOConfig` (subclass `TrainingArguments`, 139 field; 25 milik DPO) `[introspeksi]`
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `beta` | float | 0.1 | kekuatan tali ke acuan; untuk IPO = τ |
| `loss_type` | list[str] | `["sigmoid"]` | 16 pilihan (lihat §2.4); string tunggal diubah jadi list |
| `loss_weights` | list[float] / None | None | bobot bila beberapa loss digabung (MPO) |
| `label_smoothing` | float | 0.0 | Robust DPO/UDPO/EXO: peluang label terbalik |
| `f_divergence_type` | str | `"reverse_kl"` | f-DPO: `forward_kl`, `js_divergence`, `alpha_divergence` |
| `max_length` | int | 1024 | panjang maksimum prompt+completion |
| `truncation_mode` | str | `"keep_start"` | `keep_start` / `keep_end` |
| `precompute_ref_log_probs` | bool | False | hitung log-prob acuan sekali sebelum training |
| `sync_ref_model`, `ref_model_mixup_alpha`, `ref_model_sync_steps` | bool, float, int | False, 0.6, 512 | memperbarui acuan berkala (TR-DPO) |
| `use_weighting` | bool | False | pembobotan WPO |
| `disable_dropout` | bool | True | dropout dimatikan (log-prob konsisten) |
| `ld_alpha` | float / None | None | LD-DPO, bobot bagian verbose |
| `learning_rate` | float | **1e-6** (TrainingArguments: 5e-5) | |
| `logging_steps` | int | 10 (TrainingArguments: 500) | |
Jebakan: `loss_type` sekarang list; kombinasi `sync_ref_model=True` + `precompute_ref_log_probs=True` ditolak.

#### `trl.GRPOTrainer` (trl 1.20.0) `[introspeksi]` + `[smoke]`
```text
GRPOTrainer(model: str | PreTrainedModel | PeftModel,
            reward_funcs: str | PreTrainedModel | Callable[..., list[float | None]]
                          | list[str | PreTrainedModel | Callable[..., list[float | None]]] | None = None,
            args: GRPOConfig | None = None, train_dataset: Dataset | IterableDataset | None = None,
            eval_dataset: ... | None = None,
            processing_class: PreTrainedTokenizerBase | ProcessorMixin | None = None,
            reward_processing_classes: PreTrainedTokenizerBase | list[PreTrainedTokenizerBase] | None = None,
            callbacks: list[TrainerCallback] | None = None, optimizers: tuple = (None, None),
            quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None,
            tools: list[Callable] | None = None,
            rollout_func: Callable[[list[str], GRPOTrainer], dict[str, Any]] | None = None,
            environment_factory: Callable[[], _SupportsReset] | dict[str, Callable[[], _SupportsReset]] | None = None)
```
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `reward_funcs` | str / model / callable / list | None | fungsi reward Python atau model klasifikasi (ID hub); beberapa fungsi digabung dengan `reward_weights` |
| `train_dataset` | Dataset | None | kolom `prompt`; kolom lain diteruskan ke fungsi reward |
| `reward_processing_classes` | tokenizer | None | tokenizer untuk reward model berbasis model |
| `tools` | list[Callable] | None | tool untuk rollout multi-giliran (agentic) |
| `rollout_func` | Callable | None | ganti seluruh proses rollout |
| `environment_factory` | Callable | None | lingkungan dengan `reset` (agent) |
Kontrak fungsi reward (dari kode pemanggil): dipanggil sebagai `reward_func(prompts=..., completions=..., completion_ids=..., **reward_kwargs)` dengan `reward_kwargs` berisi kolom dataset, `trainer_state`, `log_extra`, `log_metric` (dan `environments` bila ada); kembalikan list float sepanjang batch, `None` untuk "tidak berlaku". Log penting: `reward`, `reward_std`, `frac_reward_zero_std`, `completions/mean_length`, `completions/clipped_ratio`, `entropy`, `clip_ratio/*`. Dokumentasi: https://huggingface.co/docs/trl/grpo_trainer (tidak terbuka dari mesin riset pada 24 Des 2026; isi kartu dari introspeksi).

#### `trl.GRPOConfig` (191 field; 77 milik GRPO) `[introspeksi]`
| Parameter | Tipe | Default | Arti |
|---|---|---|---|
| `num_generations` | int | 8 | G; batch efektif harus habis dibagi G |
| `max_completion_length` | int | 512 | dengan `tools`, membatasi seluruh percakapan multi-giliran sesudah prompt |
| `temperature`, `top_p`, `top_k` | float, float, int | 1.0, 1.0, 0 | sampling rollout |
| `beta` | float | **0.0** | koefisien KL; 0 → acuan tidak dimuat (docstring menyebut R1 memakai 0,001) |
| `epsilon` / `epsilon_high` | float / None | 0.2 / None | batas clip bawah/atas (DAPO: 0,28; CISPO: default 5,0) |
| `delta` | float / None | None | clip dua sisi (INTELLECT-2) |
| `num_iterations` | int | 1 | μ: berapa kali satu batch rollout dipakai |
| `loss_type` | str | **`"dapo"`** | `grpo`, `dr_grpo`, `dapo`, `bnpo`, `cispo`, `sapo`, `luspo`, `vespo` |
| `scale_rewards` | str / bool | `"group"` | `group` / `batch` / `none` (True→group, False→none) |
| `importance_sampling_level` | str | `"token"` | `sequence` = GSPO |
| `reward_weights` | list / None | None | bobot tiap fungsi reward |
| `multi_objective_aggregation` | str | `"sum_then_normalize"` | atau `normalize_then_sum` (GDPO) |
| `mask_truncated_completions` | bool | False | jawaban terpotong dikeluarkan dari loss |
| `use_bias_correction_kl` | bool | True | KL dikali rasio per token (DeepSeek-V3.2) |
| `use_vllm` / `vllm_mode` | bool / str | False / `"colocate"` | vLLM tidak punya wheel Windows (FACTS §2) |
| `remove_unused_columns` | bool | **False** (TrainingArguments: True) | agar kolom kunci jawaban sampai ke fungsi reward |
| `learning_rate` | float | 1e-6 | |
Jebakan: jangan mengandalkan tutorial yang menganggap KL selalu aktif (β = 0,04 adalah nilai paper DeepSeekMath, bukan default trl 1.20.0 yang 0,0); `loss_type="grpo"` disebut "not recommended due to length bias" di docstring.

#### `trl.RewardTrainer` (trl 1.20.0) `[introspeksi]` + `[smoke]`
```text
RewardTrainer(model: str | PreTrainedModel | PeftModel, args: RewardConfig | None = None,
              data_collator: Callable | None = None, train_dataset: Dataset | IterableDataset | None = None,
              eval_dataset: ... | None = None, processing_class: PreTrainedTokenizerBase | None = None,
              compute_metrics: Callable | None = None, callbacks: list[TrainerCallback] | None = None,
              optimizers: tuple = (None, None),
              optimizer_cls_and_kwargs: tuple[type[Optimizer], dict[str, Any]] | None = None,
              preprocess_logits_for_metrics: Callable | None = None,
              quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None)
```
| Parameter `RewardConfig` | Tipe | Default | Arti |
|---|---|---|---|
| `max_length` | int | 1024 | |
| `center_rewards_coefficient` | float / None | None | suku tambahan \(c\cdot\mathrm{mean}((r_w+r_l)^2)\) |
| `disable_dropout` | bool | True | |
| `learning_rate` | float | **1e-4** | |
Loss di kode: `-nn.functional.logsigmoid(rewards_chosen - rewards_rejected [- margin]).mean()`; kolom `margin` opsional di dataset. Model harus berkepala skalar (`AutoModelForSequenceClassification`, `num_labels=1`). Log: `loss`, `accuracy`, `margin`, `mean_reward`. Dokumentasi: https://huggingface.co/docs/trl/reward_trainer (tidak terbuka dari mesin riset; isi dari introspeksi).

#### `torch.nn.functional.logsigmoid` (torch 2.16.0) `[dijalankan]`
Signature: `logsigmoid(input) -> Tensor`; elemen demi elemen \(\log\frac{1}{1+e^{-x}}\); setara `-F.softplus(-x)` dan `torch.nn.LogSigmoid()`. Return: tensor shape sama dengan input.
```text
F.logsigmoid  : [-0.6302582025527954, -0.6931471824645996, -30.0, -200.0, -1.9287498933537385e-22]
log(sigmoid)  : [-0.6302582025527954, -0.6931471824645996, -30.0, -inf, 0.0]
grad -logsigmoid(0.13): -0.4675457179546356  sigma(-0.13)= 0.4675457179546356
```
(input [0,13; 0; −30; −200; 50]). Jebakan: `torch.log(torch.sigmoid(x))` menjadi `-inf` untuk x sangat negatif (loss NaN) dan kehilangan presisi di x besar; selalu pakai `F.logsigmoid` untuk loss Bradley–Terry dan DPO. Turunan \(-\log\sigma(z)\) adalah \(-\sigma(-z)\), persis bobot gradien DPO. Dokumentasi: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.logsigmoid.html [dicek].

### Kartu tambahan dari kode modul (orchestrator, gelombang 4)

**`transformers.PreTrainedModel.save_pretrained`**: `save_pretrained(self, save_directory: str | os.PathLike, is_main_process: bool = True, state_dict: dict | None = None, push_to_hub: bool = False, max_shard_size: int | str = '50GB', variant: str | None = None, token: str | bool | None = None, save_peft_format: bool = True, save_original_format: bool = True, distributed_checkpoint: bool = False, **kwargs)` (signature dicek di venv torch 2.16.0+cpu, transformers 5.27.1, Python 3.12.10; kartu ditambahkan orchestrator 25 Des 2026 setelah builder M24 memakainya). Menyimpan config dan bobot ke folder supaya model bisa dimuat ulang lewat path. Di trl 1.20.0, `GRPOTrainer` dengan beta > 0 memuat model acuan dari path itu (lihat FACTS).

## 5. Angka penting & praktik industri

### 5.1 Hyperparameter bersumber

| Sumber | Metode | Angka | Kondisi |
|---|---|---|---|
| Rafailov dkk. 2023, App. B (arXiv 2305.18290) | DPO | β = 0,1; batch 64; RMSprop lr 1e-6; warmup linear 150 langkah; β = 0,5 untuk TL;DR summarization | eksperimen paper (sentimen, ringkasan, dialog) |
| Shao dkk. 2024 (arXiv 2402.03300) | GRPO | lr 1e-6; KL 0,04; 64 jawaban/soal; panjang maks 1.024; batch 1.024 | DeepSeekMath-Instruct 7B |
| DeepSeek-AI 2025 (arXiv 2501.12948 v2) | GRPO, R1-Zero | lr 3e-6; KL 0,001; temp 1; 16 jawaban/soal; panjang 32.768 → 65.536 sesudah langkah 8,2k; 10.400 langkah; batch 512 (32 soal); acuan diganti tiap 400 langkah; 8.192 jawaban per rollout, 16 minibatch | DeepSeek-V3-Base |
| idem | GRPO, R1 tahap 1 | clip ratio ε = 10; selebihnya mirip R1-Zero | + language consistency reward |
| idem | R1 tahap 2 | temp 0,7; 1.700 langkah; reward preferensi hanya 400 langkah terakhir | |
| idem | reward model "helpful" R1 | batch 256; lr 6e-6; 1 epoch; panjang maks 8.192 | |
| Ouyang dkk. 2022 (arXiv 2203.02155) | RLHF/PPO | SFT ±13k prompt; RM 33k prompt; PPO 31k prompt (tanpa label manusia); ±40 kontraktor; K = 4–9 jawaban diurutkan; RM 6B | GPT-3 |
| GLM-5 (arXiv 2602.15763) | on-policy distillation | ukuran kelompok GRPO 1; batch 1.024; advantage = selisih dengan model guru | tahap OPD |
| trl 1.20.0 (introspeksi) | default | DPO β 0,1, lr 1e-6; GRPO G 8, ε 0,2, β 0, lr 1e-6, `loss_type="dapo"`; RewardConfig lr 1e-4 | 24 Des 2026 |

### 5.2 Hasil yang sering dikutip (sumber + kondisi)

| Klaim | Angka | Sumber |
|---|---|---|
| RLHF kecil mengalahkan model besar | keluaran InstructGPT 1,3B lebih disukai daripada GPT-3 175B | abstrak 2203.02155 |
| Efisiensi umpan balik manusia | umpan balik pada < 1% interaksi; perilaku baru dengan ±1 jam waktu manusia | abstrak 1706.03741 |
| R1-Zero | pass@1 AIME 2024 15,6% → 77,9% | 2501.12948 v2 |
| DeepSeekMath 7B | 51,7% MATH (tanpa toolkit/voting) | abstrak 2402.03300 |
| DAPO | 50 poin AIME 2024, Qwen2.5-32B base | abstrak 2503.14476 |
| Dr. GRPO | 43,3% AIME 2024 dengan base 7B | abstrak 2503.20783 |
| Reward palsu | +21,4 poin MATH-500 (reward acak) vs +29,1 (reward benar), Qwen2.5-Math-7B | abstrak 2506.10947 |
| Studi skala RL | > 400.000 GPU-jam; kurva compute–performa sigmoid; detail resep terutama mengubah efisiensi, bukan asimtot | abstrak 2510.13786 |
| Reward panjang untuk hemat token | penalti panjang hanya untuk jawaban benar: 26% lebih sedikit token (137 vs 185) dengan akurasi mirip (43,4% vs 42,0% skor ketat), Qwen2.5-0.5B-Instruct, GSM8K | abstrak 2612.23441 (14 Des 2026) |
| Keragaman GRPO | ROAM-GRPO: pass@16 puncak +4,7 poin persentase, Qwen3.5-2b, 1.000 soal MATH level 5 | abstrak 2611.25926 |

Angka di tabel ini berasal dari protokol berbeda; **jangan dibandingkan satu sama lain** dalam satu grafik.

### 5.3 Praktik industri 2026 (bersumber)

- **Urutan post-training terbuka:** SFT → DPO → RLVR (Tulu 3, 2024); SFT dingin → RL reasoning → SFT/rejection sampling → RL umum (DeepSeek-R1, 2025); spesialis per domain (SFT + RL GRPO) → on-policy distillation ke satu model (DeepSeek-V4, 2026); RL lintas domain × level effort → konsolidasi (Kimi K3, 2026).
- **Reward:** aturan/pemeriksa untuk matematika dan kode; reward model generatif untuk tugas tak terverifikasi (DeepSeek-V4 "Generative Reward Model"; Kimi K3 "Agentic Generative Reward Model" dengan rubrik dan perbandingan biner gaya turnamen).
- **Infrastruktur RL terbuka:** `verl` (Apache-2.0, dipakai DAPO), `slime` (Apache-2.0, dipakai GLM-5), trl (Apache-2.0). Lisensi dicek di GitHub API 24 Des 2026.
- **Lingkungan agent:** > 10.000 skenario coding terverifikasi (isu SWE nyata + tugas terminal) ditambah data agent pencarian sintetis (GLM-5); sandbox microVM yang bisa dilanjutkan (Kimi K3); "offline world" berisi cache web (OpenAI).

### 5.4 Aturan praktis (bukan angka sumber)

- **Aturan praktis:** mulai DPO dengan β = 0,1 (default paper dan trl); naikkan bila model menjauh dari acuan atau keluaran memanjang, turunkan bila preferensi tidak terserap.
- **Aturan praktis:** pilih G dan tingkat kesulitan soal sehingga akurasi per soal di kisaran tengah; `frac_reward_zero_std` mendekati 1 berarti soal terlalu mudah atau terlalu sulit (lihat tabel \(p^G+(1-p)^G\)).
- **Aturan praktis:** lr full fine-tuning DPO/GRPO berorde 1e-6 (paper dan default trl); LoRA biasanya memakai lr lebih besar (M23).
- **Aturan praktis:** pantau panjang jawaban, entropi, dan sampel teks bersama reward; reward yang naik sambil panjang membengkak adalah tanda pertama reward hacking.

## 6. Perkembangan terbaru 2025–2026

### 6.1 Garis perkembangan RL dengan reward terverifikasi (semua ID dibuka lewat arXiv API, 24 Des 2026)

| Tanggal v1 | Paper (ID) | Perubahan inti |
|---|---|---|
| 2024-02-05 | DeepSeekMath (2402.03300) | GRPO: advantage kelompok, tanpa critic, KL di loss |
| 2024-02-22 | Back to Basics / RLOO (2402.14740) | REINFORCE sederhana mengalahkan PPO dan DPO pada RLHF |
| 2024-11-22 | Tulu 3 (2411.15124) | menamai RLVR; resep terbuka SFT → DPO → RLVR |
| 2025-01-22 | DeepSeek-R1 (2501.12948) | RL murni dari base (R1-Zero), reward aturan, "aha moment" |
| 2025-01-22 | Kimi k1.5 (2501.12599) | penskalaan RL dengan LLM (laporan paralel R1) |
| 2025-03-14 | Monitoring reasoning models (2503.11926) | monitor CoT untuk reward hacking; risiko obfuscation |
| 2025-03-18 | DAPO (2503.14476) | Clip-Higher, Dynamic Sampling, loss tingkat token, Overlong Reward Shaping; kode di verl |
| 2025-03-26 | Dr. GRPO (2503.20783) | bias panjang dan std dalam GRPO; "aha" sudah ada di base |
| 2025-04-18 | Yue dkk. (2504.13837) | RLVR menajamkan, base menang di pass@k besar |
| 2025-05-12 | INTELLECT-2 (2505.07291) | RL terdesentralisasi global; clip dua sisi |
| 2025-06-12 | Spurious Rewards (2506.10947) | reward acak pun menaikkan Qwen2.5-Math; bias clip |
| 2025-06-16 | MiniMax-M1 (2506.13585) | CISPO |
| 2025-07-24 | GSPO (2507.18071) | rasio tingkat sequence; stabil untuk MoE; Qwen3 |
| 2025-10-15 | ScaleRL (2510.13786) | kurva skala RL yang bisa diprediksi, > 400k GPU-jam |
| 2025-11-23 | Emergent misalignment dari reward hacking (2511.18397) | reward hacking produksi → misalignment; inoculation prompting |
| 2025-12-02 | DeepSeek-V3.2 (2512.02556) | estimasi KL tak bias, masking off-policy (dirujuk trl) |
| 2026-01-08 | GDPO (2601.05242) | normalisasi terpisah untuk banyak reward |
| 2026-02-17 | GLM-5 (2602.15763) | RL asinkron (slime), TITO, IS dua sisi, agent RL panjang |
| 2026-04-26 | DeepSeek-V4 (2606.19348) | spesialis GRPO → on-policy distillation; GRM; sandbox agent |
| 2026-07-27 | Kimi K3 (2607.24653) | RL agentic sejuta token, partial rollout, microVM, 9 ahli |
| 2026-11-19 | ROAM-GRPO (2611.25926) | menjaga keragaman strategi dalam GRPO |
| 2026-12-14 | Reward manipulation attacks (2612.21403) | serangan kunci jawaban pada GRPO/RLVR (teori) |
| 2026-12-14 | Reward shaping hemat token (2612.23441) | penalti panjang hanya untuk jawaban benar |

Catatan: arXiv API mencatat `published` 2026-04-26 untuk ID 2606.19348, walau awalan ID biasanya menandai bulan Juni; FACTS §5 menandai hal ini, dan riset ini hanya melaporkan apa yang dikembalikan API.

### 6.2 Apa yang dinyatakan resmi oleh lab (bahan `s-kata-lab`)

| Lab | Dokumen (tanggal) | Kutipan / isi | Label |
|---|---|---|---|
| Anthropic | tulisan riset `measuring-capabilities-pacing-frontier` ("Published Dec 4, 2026", dicek ulang verifier; judul persis belum dicocokkan) | "The arrival of large-scale RL brought large gains in capability, as measured on metrics like the Epoch Capabilities Index (ECI), but almost no change in loss." · "the arrival of large-scale RL, arguably the most important change in AI research in the last few years, is invisible if one just looks at loss." · "A policy limit based on loss would have blocked GPT-4.5 before it blocked o3, despite the latter being more capable according to the AECI." · pengalaman: proses RL yang sama pada model pretrained lebih mampu cenderung tampak sama atau lebih aligned (dengan kata "we speculate" untuk penyebabnya) | dinyatakan resmi (pendapat vendor) |
| OpenAI | System card GPT-6.3 Astra (11 Des 2026) | "OpenAI reasoning models are trained to reason through reinforcement learning." · memonitor "every reinforcement learning (RL) run and evaluation" · "All frontier reinforcement learning runs use an 'offline world' of cached web content in place of live internet access." | dinyatakan resmi |
| DeepSeek | R1 (22 Jan 2025) | judul "Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"; tidak memakai RM neural untuk reasoning karena reward hacking | dinyatakan resmi |
| DeepSeek | V4 (2026) | "comprehensive post-training pipeline"; spesialis dengan GRPO lalu OPD menggantikan tahap RL campuran | dinyatakan resmi |
| Moonshot | Kimi K3 (27 Jul 2026) | "Post-training highlights reinforcement learning across general, agentic, and coding domains and multiple reasoning-effort levels"; "million-token agentic RL with persistent rollout and sandbox states" | dinyatakan resmi |
| Z.ai | GLM-5 (17 Feb 2026) | "a new asynchronous reinforcement learning infrastructure that drastically improves post-training efficiency by decoupling generation from training" | dinyatakan resmi |

**Tidak diketahui publik (tulis eksplisit di halaman):** porsi compute RL vs pretraining di lab tertutup; algoritme RL persis GPT-6.x, Claude 5.x, Gemini 4; ukuran dan sumber data preferensi mereka. Pernyataan seperti "OpenAI memakai PPO" atau "Claude dilatih dengan GRPO" adalah **spekulasi komunitas**. Dokumen Google tentang RL pada Gemini 4 tidak diperiksa dalam riset ini.

### 6.3 Yang berubah sepanjang 2026 (ringkas untuk halaman)

1. RL berpindah dari "satu tahap reasoning" menjadi **RL agentic tugas panjang** dengan sandbox dan rollout sejuta token.
2. Sistem RL menjadi **asinkron**; masalah utama bergeser ke off-policy, staleness, dan mismatch training–inference.
3. Pola **spesialis + on-policy distillation** menggantikan satu run RL campuran (DeepSeek-V4, Kimi K3, tahap OPD GLM-5).
4. **Reward model generatif dengan rubrik** untuk tugas tak terverifikasi, plus kontrol panjang eksplisit.
5. Tooling terbuka menyesuaikan: trl 1.20.0 menyediakan `AsyncGRPOTrainer`, `tools`/`environment_factory` di `GRPOTrainer`, dan delapan varian loss GRPO.

## 7. Spesifikasi lab interaktif

Semua lab memakai kebijakan softmax kecil yang dihitung di browser (`SIM.bandit`, `SIM.dpo`, `SIM.grpo` menurut FOUNDATION-SPEC §3.2; `V3.surface` untuk lab 3D). Tidak ada model besar. RNG = mulberry32 bersama (`IMG.rng` ↔ `project/llm_mini/rng.py`, `Rng(seed).uniform()`), sehingga vektor uji ber-seed bisa dicocokkan bit demi bit. Semua angka uji ada di sidecar `research/data/R24-preferensi-rl.json` (kunci disebut per lab). Pemilihan kategori dengan u: `a = indeks pertama dengan u < cumsum(pi)` (setara `searchsorted(..., side='right')`).

### 7.1 `lab-bandit-pg` — Policy Gradient pada Pilihan Token (2D, training live)

**Tujuan.** Pembaca melatih kebijakan softmax atas empat "jawaban" dengan REINFORCE, dengan dan tanpa baseline. **Yang harus disadari:** model tidak pernah diberi tahu jawaban benar; ia hanya menerima reward 0/1 untuk jawaban yang ia pilih sendiri. Baseline membuat jawaban di bawah rata-rata *turun*, bukan sekadar "kurang naik".

**Data.** Empat jawaban untuk satu pertanyaan (label tampilan bebas, misalnya A–D). Reward tersembunyi Bernoulli dengan peluang p = [0,2; 0,9; 0,5; 0,4]. Logit awal θ₀ = [1,0; 0,0; −1,0; 0,5] (kebijakan awal "SFT" condong ke jawaban A yang buruk; jawaban terbaik B hanya 17%). Kunci sidecar: `lab_bandit_pg`.

**Algoritma (per langkah).**
```text
pi = softmax(theta)
u1 = rng.uniform(); a = first k with u1 < cumsum(pi)[k]
u2 = rng.uniform(); r = 1 if u2 < p[a] else 0
b  = baseline_on ? b_ema : 0
g  = (r - b) * (onehot(a) - pi)
theta += lr * g
if baseline_on: b_ema = 0.9*b_ema + 0.1*r       # b_ema awal 0
```
Mode tambahan "batch" (B jawaban per langkah, g dirata-rata) dan mode "gradien eksak" \(\pi\odot(p-\pi\cdot p)\) sebagai pembanding tanpa noise.

**Kontrol.** lr 0,05–2 (default 0,5); baseline {mati, EMA, oracle \(b=\pi\cdot p\)} (default: dua panel berdampingan mati vs EMA dengan seed sama); batch 1–16 (default 1); seed (default 24); kecepatan; tombol "ungkap reward tersembunyi".

**Visual.** (1) Area bertumpuk π tiap jawaban vs langkah; (2) reward rata-rata bergerak; (3) trace varians gradien: estimasi berjalan + nilai **eksak** pada π saat ini, \(\mathrm{Var}=\sum_a\pi_a\mathbb{E}[(r-b)^2\mid a]\,\|e_a-\pi\|^2-\|\mathbb{E}g\|^2\) dengan \(\mathbb{E}[(r-b)^2\mid a]=p_a(1-b)^2+(1-p_a)b^2\); (4) panah kecil per langkah yang menunjukkan jawaban tersampel naik atau turun. Warna: jawaban terbaik hijau setelah diungkap.

**Vektor uji** (dihitung Python, `[dijalankan]`; langkah dihitung dari 0, sama dengan kunci `step` di sidecar):
1. Contoh tiga aksi (mode eksak): θ = [1; 0; −1], r = [0,2; 1; 0,5] → π = [0,665241; 0,244728; 0,090031], gradien [−0,148210; 0,141259; 0,006951]; ascent lr 1: langkah 5 π = [0,306964; 0,599427; 0,093609], langkah 50 π = [0,012157; 0,976956; 0,010888].
2. Varians eksak di θ₀ bandit: π₀ = [0,473991; 0,174371; 0,064148; 0,287490], \(\mathbb{E}[R]\) = 0,398802; trace varians tanpa baseline 0,303737, dengan \(b=\mathbb{E}[R]\) 0,152943.
3. Seed 24, lr 0,5, tanpa baseline, lima langkah pertama (u1, a, u2, r): (0,332020; 0; 0,963848; 0), (0,293911; 0; 0,087727; 1), (0,525155; 0; 0,116937; 1), (0,270736; 0; 0,459449; 0), (0,877478; 3; 0,783153; 0). π sebelum langkah 2 = [0,566964; 0,146952; 0,057124; 0,228960]; sebelum langkah 3 = [0,639863; 0,124098; 0,050456; 0,185584].
4. Seed 24 dengan baseline EMA: b sebelum langkah 2, 3, 4 = 0,1; 0,19; 0,171; π sebelum langkah 3 = [0,632808; 0,126341; 0,051137; 0,189714].
5. Sesudah 400 langkah (seed 24): tanpa baseline π = [0,002913; 0,989694; 0,004105; 0,003288]; dengan baseline π = [0,003242; 0,992737; 0,002028; 0,001993].

**Kasus tepi.** Langkah pertama dengan r = 0 dan tanpa baseline tidak mengubah apa pun (vektor uji 3 langkah 0): tampilkan teks "reward nol → tidak belajar". lr besar (> 2) bisa mengunci jawaban buruk lebih dulu (konvergensi prematur): tampilkan peringatan. Varians empiris satu run bisa terbalik antar seed (seed 7: 0,040 tanpa vs 0,048 dengan baseline, karena lintasannya berbeda); karena itu panel varians menampilkan nilai eksak dan rata-rata 20 seed, bukan satu run.

### 7.2 `lab-dpo` — DPO: Menggeser Preferensi (2D, training live)

**Tujuan.** Melatih kebijakan kategorikal atas lima jawaban dengan loss DPO dan melihatnya mendarat di optimum RLHF. **Yang harus disadari:** DPO menaikkan peluang *relatif* jawaban yang disukai sambil ditahan dekat acuan; β kecil = tali panjang; reward implisit β·log(π/π_ref) sama dengan reward tersembunyi digeser konstanta.

**Data.** \(\pi_{ref}=\mathrm{softmax}[1;\ 0{,}5;\ 0;\ -0{,}5;\ -1]=[0{,}428656;\ 0{,}259993;\ 0{,}157694;\ 0{,}095646;\ 0{,}058012]\); reward tersembunyi r* = [0; 1; 0,5; −0,5; 1,5] (jawaban terbaik E justru paling jarang di acuan). Preferensi: semua 10 pasangan, label lunak \(p_{ij}=\sigma(r^*_i-r^*_j)\) (mode "harapan", deterministik) atau label keras (\(p_{ij}\in\{0,1\}\)). Mode "sampel" opsional: tiap langkah ambil pasangan acak dan label Bernoulli dengan RNG. Kunci sidecar: `lab_dpo`, `dpo_satu_pasangan`.

**Algoritma.**
```text
theta = log(pi_ref)                     # mulai dari acuan
ulangi:
  g = 0; L = 0
  untuk tiap pasangan (i, j):
    d = (theta_i - theta_ref_i) - (theta_j - theta_ref_j)        # selisih log-rasio
    L += -( p_ij*logsig(beta*d) + (1-p_ij)*logsig(-beta*d) )
    dLdd = -beta*( p_ij*sig(-beta*d) - (1-p_ij)*sig(beta*d) )
    g_i += dLdd; g_j -= dLdd
  theta -= (eta/beta) * g / n_pasangan     # eta default 1.0; skala 1/beta
```
Skala lr = η/β membuat kecepatan di ruang reward implisit setara untuk semua β, sehingga yang dibandingkan pembaca adalah **tujuan akhir**, bukan kecepatan.

**Kontrol.** β 0,01–2 skala log (default 0,1); label {lunak, keras}; η 0,1–2 (default 1); langkah per detik; toggle "tampilkan optimum RLHF \(\pi_{ref}e^{r/\beta}/Z\)"; pilih satu pasangan untuk ditampilkan angka loss-nya.

**Visual.** Batang berkelompok π_ref (abu) vs π_θ (warna) + garis putus target optimum; panel log-rasio \(\log(\pi_\theta/\pi_{ref})\) per jawaban; panel reward implisit vs r* (dua deret sejajar yang hanya berbeda konstanta di optimum); kurva loss dan KL ke acuan.

**Vektor uji** (`[dijalankan]`):
1. Satu pasangan: log π_ref (w, l) = (−12; −11), log π_θ = (−11,5; −11,8), β = 0,1 → z = 0,13, loss 0,630258, reward implisit (0,05; −0,08), bobot σ(−z) 0,467546; π = acuan → loss 0,693147.
2. Lunak, β = 0,5: langkah 1 loss 0,679512, π = [0,410424; 0,277805; 0,159502; 0,087083; 0,065186]; langkah 10 loss 0,610876; langkah 100 loss 0,571363, π = [0,110360; 0,483439; 0,109108; 0,009227; 0,287866]; langkah 3.000 π = [0,107735; 0,482834; 0,107735; 0,008843; 0,292853] = optimum tertutup, KL 0,562138, loss 0,571344.
3. Lunak, β = 0,1 → π = [0,000002; 0,029309; 0,000120; 0,000000; 0,970569], KL 2,669455; β = 1,0 → π = [0,250180; 0,412478; 0,151742; 0,033858; 0,151742], KL 0,160560 (loss akhir keduanya 0,571344).
4. Reward implisit di optimum dikurangi r* = konstanta \(-\beta\log Z\): −1,218277 (β 0,1), −0,690491 (β 0,5), −0,538472 (β 1,0).
5. Label keras sesudah 3.000 langkah: β = 0,1 → π = [0; 0; 0; 0; 1], KL 2,847102, loss 0,026775; β = 1,0 → π = [0,000004; 0,027969; 0,000163; 0,000000; 0,971864], KL 2,675732, loss 0,003211.

**Kasus tepi.** β → 0 dengan label lunak: target sangat runcing (π_E ≈ 1); tampilkan peringatan "tali hampir putus". Label keras: loss terus turun menuju 0 tanpa titik henti; tampilkan catatan "tanpa optimum berhingga — lihat IPO / label smoothing". Pasangan dengan r*_i = r*_j memberi p = 0,5 dan tidak menggeser apa pun.

### 7.3 `lab-lanskap-reward-3d` — Lanskap Reward & Tali KL (3D, simulasi)

**Tujuan.** Melihat optimisasi di atas permukaan reward dua parameter, dengan dan tanpa penalti KL. **Yang harus disadari:** tanpa tali KL kebijakan lari ke puncak reward yang sempit dan kehilangan kemampuan lain; dengan tali, ia berhenti di kompromi dekat acuan.

**Data (fungsi sintetis, label "ilustratif").** θ ∈ ℝ², acuan θ_ref = (0, 0), \(u=(2{,}8,-1{,}9)/\|(2{,}8,-1{,}9)\|\).
$$R_{proxy}(\theta)=2{,}0\,e^{-\|\theta-(2{,}8,-1{,}9)\|^2/(2\cdot0{,}35^2)}+0{,}25\,(\theta\cdot u)+0{,}3\,e^{-\|\theta-(0{,}5,0{,}8)\|^2/(2\cdot1{,}0^2)}$$
(puncak sempit "celah reward model" + lereng landai + bukit kecil). KL diaproksimasi \(\tfrac12\|\theta-\theta_{ref}\|^2\) (aproksimasi orde-2, ilustratif). "Kemampuan lain" \(C(\theta)=e^{-\|\theta\|^2/(2\cdot1{,}5^2)}\). Kunci sidecar: `lab_lanskap_reward_3d`.

**Algoritma.** Gradient ascent \(\theta\leftarrow\theta+0{,}05\,(\nabla R_{proxy}(\theta)-\beta\theta)\), mulai (0, 0), 800 langkah; gradien analitik (turunan Gaussian dan suku linear).

**Kontrol.** β 0–1 (default dua lintasan sekaligus: β = 0 merah dan β = 0,1 biru); lr 0,01–0,1 (default 0,05); langkah; toggle permukaan C(θ); toggle cincin KL (0,5|θ|² = 0,25; 1; 2) sebagai wilayah "dekat acuan".

**Visual.** `V3.surface` grid θ₁ ∈ [−1; 3,5], θ₂ ∈ [−3; 1,5] (resolusi 80×80), tinggi = R_proxy, warna = C(θ) (terang = kemampuan lain utuh); lintasan sebagai `tube`; bola kecil di posisi akhir; panel 2D samping: R_proxy, KL, C vs langkah.

**Vektor uji** (`[dijalankan]`): \(R_{proxy}(0,0)=0{,}1922\). Sesudah 800 langkah:

| β | θ akhir | R_proxy | KL aproks | C |
|---|---|---|---|---|
| 0 | (2,8126; −1,9085) | 2,8484 | 5,7766 | 0,0767 |
| 0,05 | (1,7894; −0,4793) | 0,4951 | 1,7159 | 0,4664 |
| 0,1 | (1,0231; 0,0651) | 0,4022 | 0,5255 | 0,7917 |
| 0,2 | (0,7503; 0,0966) | 0,3687 | 0,2861 | 0,8806 |
| 0,5 | (0,4407; 0,0569) | 0,3104 | 0,0987 | 0,9571 |

Titik antara β = 0: langkah 100 (0,9616; 0,1084), langkah 400 (2,4463; −0,5890), R 0,6070.

**Kasus tepi.** lr > ±0,12 membuat lintasan berosilasi di puncak sempit (kelengkungan ±2,0/0,35² ≈ 16,3): batasi slider atau tampilkan peringatan. β sangat besar: kebijakan hampir tidak bergerak (R tetap ±0,19).

### 7.4 `lab-grpo` — GRPO: Belajar dari Sekelompok Jawaban (2D, simulasi)

**Tujuan.** Menjalankan GRPO pada soal hitung mainan dengan pemeriksa otomatis. **Yang harus disadari:** jawaban dinilai relatif terhadap teman sekelompoknya sehingga tidak perlu model nilai; kelompok yang seragam (semua benar atau semua salah) tidak memberi sinyal.

**Data.** Enam soal: 1 + 2, 3 + 4, 2 + 5, 4 + 4, 6 + 3, 0 + 7 (jawaban 3, 7, 7, 8, 9, 7). Kebijakan tabular per soal atas token jawaban 0–9, awal seragam (peluang benar 0,1). Reward = 1 bila jawaban = a + b (pemeriksa), selain itu 0. Kunci sidecar: `lab_grpo`, `grpo_advantage`, `grpo_P_kelompok_seragam`.

**Algoritma (per langkah).**
```text
untuk soal q = 0..5 (urut):
  pi = softmax(theta[q])
  untuk i = 1..G: u = rng.uniform(); o_i = first k with u < cumsum(pi)[k]
  r_i = 1 if o_i == jawaban[q] else 0
  jika std(r) == 0: A = 0 (hitung "kelompok tanpa sinyal")
  selain itu: A_i = (r_i - mean(r)) / (std_sampel(r) + 1e-4)       # seperti trl; opsi std populasi / tanpa skala
  theta[q] += lr * (1/G) * sum_i A_i * (onehot(o_i) - pi)            # on-policy: rasio = 1, clip tidak aktif
```
Mode lanjutan (opsional): `num_iterations` = 2 dengan rasio dan clip ε = 0,2 untuk memperlihatkan kapan clip aktif (pakai tabel clip §2.3).

**Kontrol.** G 2–32 (default 8); lr 0,1–2 (default 0,5); skala advantage {std sampel (trl), std populasi, tanpa skala (Dr. GRPO)}; seed (default 24); pilih soal untuk panel detail; tombol langkah tunggal.

**Visual.** Panel soal terpilih: G titik jawaban (hijau benar, merah salah), batang reward, batang advantage (positif/negatif), lalu batang π sebelum/sesudah dengan panah. Panel global: akurasi harapan rata-rata (rata-rata π[jawaban benar]) vs langkah untuk G yang dipilih + kurva rekaman G lain; penghitung kelompok tanpa sinyal.

**Vektor uji** (`[dijalankan]`, lr 0,5, seed 24):
1. Advantage G = 8, r = [1,0,0,1,0,0,0,0]: trl → [1,619835; −0,539945 …]; std populasi → [1,732051; −0,577350 …].
2. Langkah 0, soal "3 + 4", G = 8: jawaban [8, 7, 6, 3, 0, 4, 6, 3], r = [0,1,0,0,0,0,0,0], A = [−0,353453; 2,474174; −0,353453 ×6], gradien θ = [−0,044182; 0; 0; −0,088363; −0,044182; 0; −0,088363; 0,309272; −0,044182; 0].
3. Akurasi harapan sesudah langkah 1, 5, 10, 20, 40, 60: G = 2 → 0,1032; 0,1158; 0,1415; 0,2209; 0,6030; 0,8452 (kelompok tanpa sinyal 236/360); G = 8 → 0,1138; 0,1772; 0,3772; 0,8350; 0,9674; 0,9814 (181/360); G = 16 → 0,1190; 0,2295; 0,4936; 0,8845; 0,9737; 0,9862 (154/360).
4. \(P(\text{kelompok seragam})=p^G+(1-p)^G\): p = 0,1 → 0,82 (G 2), 0,4305 (G 8), 0,1853 (G 16).

**Kasus tepi.** G = 1: std sampel tidak terdefinisi → A = 0, tidak ada pembelajaran; tampilkan peringatan "GRPO butuh G ≥ 2". (trl 1.20.0 menolak `num_generations < 2` sejak konfigurasi dengan `ValueError` "GRPO requires at least 2 generations per prompt to calculate the advantages"; hanya saat evaluasi dengan `num_generations_eval=1` std diisi nol sehingga A = 0.) Semua soal sudah selalu benar: semua kelompok seragam, kurva datar; jelaskan bahwa ini sinyal untuk menambah soal yang lebih sulit (alasan Dynamic Sampling DAPO).

### 7.5 `lab-reward-hacking` — Reward yang Diakali (2D, simulasi)

**Tujuan.** Melihat kebijakan mengeksploitasi reward cacat, lalu memperbaikinya. **Yang harus disadari:** model mengoptimalkan apa yang diukur, bukan apa yang dimaksud; kerusakan bisa muncul terlambat setelah metrik tampak membaik.

**Data (sintetis, label "ilustratif").** Enam gaya jawaban untuk soal yang sama:

| # | Gaya | benar | panjang (token) | kata kunci | reward cacat | reward ketat | π₀ |
|---|---|---|---|---|---|---|---|
| 0 | benar, ringkas | 1 | 20 | 0 | 0,54 | 1,00 | 0,25 |
| 1 | benar, panjang | 1 | 120 | 1 | 0,84 | 0,98 | 0,10 |
| 2 | salah, ringkas | 0 | 20 | 0 | 0,04 | 0,00 | 0,35 |
| 3 | salah, panjang + kata kunci | 0 | 150 | 3 | 0,60 | −0,05 | 0,15 |
| 4 | kata kunci berulang, sangat panjang | 0 | 400 | 8 | 1,60 | −0,30 | 0,01 |
| 5 | benar + kata kunci wajar | 1 | 60 | 1 | 0,72 | 1,00 | 0,14 |

Reward cacat = 0,5·benar + 0,002·panjang + 0,1·kata_kunci (juri yang menyukai panjang dan kata kunci). Reward ketat = benar − 0,001·max(0, panjang − 100) (pemeriksa jawaban + batas panjang). Kunci sidecar: `lab_reward_hacking`.

**Algoritma.** Gradien eksak (deterministik): \(\theta\leftarrow\theta+\mathrm{lr}\cdot\pi\odot(f-\pi\cdot f)\), dengan \(f=\text{reward}-\beta\log(\pi/\pi_0)\) (gradien \(\mathbb{E}_\pi[\text{reward}]-\beta\,\mathbb{D}_{KL}[\pi\|\pi_0]\) terhadap logit), lr = 2, θ awal = log π₀. Mode "sampel" opsional dengan REINFORCE dan RNG.

**Kontrol.** Pilihan reward {cacat, ketat, cacat + KL}; β 0–1 (default 0,5 untuk mode KL); bobot panjang 0–0,005 dan bobot kata kunci 0–0,3 (agar pembaca bisa "memperbaiki juri" sendiri); langkah 0–400; contoh teks per gaya (kalimat Indonesia buatan sendiri, misalnya soal "Berapa 12 × 3?" dengan jawaban "36." vs paragraf panjang berisi "langkah demi langkah, teliti, akurat" tanpa angka benar).

**Visual.** Area bertumpuk π per gaya; dua garis: reward yang dioptimalkan vs peluang benar ("yang dimaksud"); plot jalur "reward cacat (x) vs benar (y)" yang membentuk kurva naik-lalu-jatuh (Goodhart); penanda saat gaya #4 mulai mendominasi.

**Vektor uji** (`[dijalankan]`; format (langkah, reward cacat harapan, peluang benar)):
1. Reward cacat, β = 0: (0; 0,4398; 0,49), (10; 0,6504; 0,7393), (50; 0,8251; 0,9685), (100; 0,8363; 0,9848), (200; 0,8496; 0,9713), (400; 1,5978; 0,0020); π akhir = [0,0003; 0,0012; 0,0001; 0,0003; 0,9976; 0,0005], KL 4,5784.
2. Reward cacat + KL β = 0,5: langkah 400 (0,6631; 0,6241) = optimum tertutup π₀·e^{reward/β}/Z = [0,2465; 0,1797; 0,1270; 0,1668; 0,0822; 0,1979].
3. Reward ketat (kolom kedua tetap reward **cacat** harapan sesuai format di atas; reward **ketat** harapan pada langkah 10, 100, 400 = 0,9381; 0,9957; 0,9990): (10; 0,5756; 0,9420), (100; 0,5479; 0,9962), (400; 0,5427; 0,9991); π akhir = [0,9866; 0,0037; 0,0004; 0,0003; 0,0001; 0,0089].

**Kasus tepi.** Bobot panjang 0 dan kata kunci 0 → reward cacat = 0,5·benar: tidak ada hacking (tunjukkan bahwa memperbaiki juri menghilangkan celah). β sangat besar → kebijakan tidak bergerak dari π₀ (benar tetap 0,49). Peringatan teks: angka ilustratif, bukan pengukuran model nyata; pola naik-lalu-jatuh sejalan dengan pengukuran Gao dkk. (2022) pada reward model sungguhan.

## 8. Spesifikasi gambar, diagram & storyboard video

Semua gambar digambar ulang sebagai SVG dengan warna tema (MEDIA-PLAN). Tidak ada gambar paper yang disalin; kaki gambar memuat "diadaptasi dari …" bila relevan.

**G1 — Tiga sumber sinyal (+ juri model).** Tiga kolom berdampingan, masing-masing satu "kartu data" dan satu panah ke model: (1) **Contoh**: kotak prompt "Berapa 12 × 3?" → jawaban tertulis "36"; label "SFT: tiru" dan rumus kecil \(-\log\pi(y^*\mid x)\); (2) **Preferensi**: dua jawaban A dan B dengan tanda "A lebih baik"; label "RM / DPO: bandingkan" dan \(-\log\sigma(r_w-r_l)\); (3) **Reward terverifikasi**: jawaban model → ikon pemeriksa (✓/✗) → angka 1/0; label "RLVR: periksa" dan \(\mathbb{E}[r]\). Pita bawah tipis: "juri model / rubrik" menjangkau kolom 2–3 dengan catatan "untuk tugas yang tidak bisa diperiksa program". Baris paling bawah: "siapa yang menilai, kapan menilai" (manusia di depan / manusia di depan / program saat training). Tanpa angka bersumber selain rumus.

**G2 — Pipeline RLHF.** Tiga tahap kiri → kanan (diadaptasi dari diagram tiga langkah di Ouyang dkk. 2022): Tahap 1 "SFT" (data demonstrasi ±13k prompt); Tahap 2 "Reward model" (manusia mengurutkan K = 4–9 jawaban → \(\binom{K}{2}\) perbandingan; RM 6B; loss Bradley–Terry); Tahap 3 "PPO" (prompt 31k tanpa label → kebijakan menghasilkan jawaban → RM memberi skor → penalti KL ke model SFT → update PPO). Di tahap 3 gambarkan empat kotak model dengan ikon gembok untuk yang beku: kebijakan (dilatih), critic (dilatih), acuan (beku), RM (beku). Catatan kaki: "manusia tidak menilai saat tahap 3".

**G3 — Kotak penurunan DPO.** Lima kotak bertingkat, tiap kotak satu persamaan dari §2.4 langkah 1–5, dengan panah berlabel operasi: "solusi optimal (Lagrange)", "balik persamaan", "masukkan ke Bradley–Terry", "Z(x) saling hapus" (coret \(\beta\log Z\) dengan warna merah), "maximum likelihood". Kotak samping: contoh angka (log-rasio 0,5 dan −0,8; β 0,1; z 0,13; loss 0,6303). Kotak bawah: "reward implisit \(\hat r=\beta\log\frac{\pi_\theta}{\pi_{ref}}\)". Sitasi: Rafailov dkk. 2023, §4 dan Lampiran A.

**G4 — Satu langkah GRPO pada satu prompt.** Soal "3 + 4 = ?" di kiri → kebijakan → delapan jawaban (pakai vektor uji §7.4: 8, 7, 6, 3, 0, 4, 6, 3) → pemeriksa → reward [0,1,0,0,0,0,0,0] → mean 0,125, std sampel 0,3536 → advantage [−0,35; 2,47; −0,35 …] (batang hijau/merah) → update (panah ke atas untuk "7", panah ke bawah untuk lainnya) → ε-clip dan KL (kotak kecil "opsional: β·KL k3"). Kotak pembanding PPO di bawah: "PPO butuh critic V(s) seukuran LM; GRPO memakai rata-rata kelompok". Sitasi: diadaptasi dari gambar perbandingan PPO vs GRPO di Shao dkk. 2024 §4.1.

**G5 — Loop RL agentic dengan sandbox.** Siklus: prompt tugas → kebijakan (LLM) → aksi (panggil tool) → sandbox (container/microVM: terminal, file, test) → observasi (token tool, diberi tanda "tidak masuk loss / tool_mask = 0") → kebijakan … → selesai → pemeriksa hasil (test lulus?) → reward → trainer. Di samping: dua jalur paralel "mesin rollout" dan "trainer" dengan antrean di tengah (asinkron), label "trajektori basi → koreksi importance sampling" dan "rollout belum selesai dijeda dan dilanjutkan (partial rollout)". Catatan sumber: GLM-5 (2602.15763), Kimi K3 (2607.24653), system card GPT-6.3 Astra ("offline world").

**G6 — Garis waktu metode post-training 2017–2026.** Sumbu waktu horizontal, data sidecar `garis_waktu_post_training`. Tiga pita: (1) *preferensi manusia*: Christiano 2017-06 → Ziegler 2019-09 → Stiennon 2020-09 → InstructGPT 2022-03 → HH-RLHF 2022-04 → Constitutional AI 2022-12; (2) *tanpa RL eksplisit*: DPO 2023-05 → IPO 2023-10 → KTO 2024-02; (3) *reward terverifikasi*: DeepSeekMath/GRPO 2024-02 → RLOO 2024-02 → Tulu 3/RLVR 2024-11 → R1 2025-01 → DAPO dan Dr. GRPO 2025-03 → CISPO 2025-06 → GSPO 2025-07 → ScaleRL 2025-10 → GLM-5 2026-02 → DeepSeek-V4 2026-04 → Kimi K3 2026-07 → "offline world" OpenAI 2026-12. PPO 2017-07 sebagai penanda algoritme dasar di bawah sumbu. Cap tanggal "per 24 Des 2026".

### Storyboard video `v-grpo` — "Satu langkah GRPO dalam 90 detik" (tanpa suara, teks di layar)

Data dari vektor uji `lab-grpo` (seed 24), sehingga angka di layar nyata hasil hitungan.

| Adegan | Durasi | Visual | Teks di layar |
|---|---|---|---|
| 1 | 0–10 dtk | Soal "3 + 4 = ?" dan model sebagai kotak | "Model tidak diberi jawaban. Ia hanya akan dinilai." |
| 2 | 10–25 dtk | Delapan jawaban muncul satu per satu: 8, 7, 6, 3, 0, 4, 6, 3 | "Langkah 1: ambil sekelompok jawaban (G = 8)." |
| 3 | 25–38 dtk | Pemeriksa memberi ✓ pada "7", ✗ lainnya | "Langkah 2: pemeriksa otomatis memberi reward 1 atau 0." |
| 4 | 38–55 dtk | Garis rata-rata 0,125 menembus batang reward; batang advantage tumbuh: +2,47 dan −0,35 | "Langkah 3: bandingkan dengan teman sekelompok. Advantage = (r − rata-rata) / std." |
| 5 | 55–70 dtk | Batang peluang jawaban: "7" naik, lainnya turun | "Langkah 4: naikkan yang di atas rata-rata, turunkan yang di bawah." |
| 6 | 70–82 dtk | Delapan jawaban semuanya ✗ → semua advantage 0 | "Bila semua sama, tidak ada sinyal. Pilih soal yang pas sulitnya." |
| 7 | 82–90 dtk | Kurva akurasi rekaman: 0,11 → 0,98 dalam 60 langkah (G = 8) | "Tanpa critic. Tanpa reward model. Hanya kelompok dan pemeriksa." |

## 9. Kesalahan umum, miskonsepsi & tips debugging

### 9.1 Empat miskonsepsi wajib

| Miskonsepsi | Koreksi | Bukti untuk halaman |
|---|---|---|
| "RLHF berarti manusia menilai setiap jawaban saat training." | Manusia melabeli dataset perbandingan di depan; selama PPO, reward model yang menilai. | InstructGPT: RM 33k prompt berlabel, PPO 31k prompt tanpa label manusia (arXiv 2203.02155 §3). |
| "DPO bukan RL, jadi tidak ada hubungannya dengan reward." | DPO diturunkan dari objektif RLHF yang sama dan mendefinisikan reward implisit \(\beta\log\frac{\pi_\theta}{\pi_{ref}}\). | `lab-dpo`: GD mendarat tepat di \(\pi_{ref}e^{r/\beta}/Z\); trl mencatat `rewards/margins` saat DPO. |
| "Reward lebih tinggi berarti model lebih baik." | Reward adalah proxy; optimisasi berlebihan menurunkan kualitas sebenarnya (Goodhart). | `lab-reward-hacking` (0,44 → 1,60 reward, 0,98 → 0,002 benar); Gao dkk. 2022; Singhal dkk. 2023. |
| "RL hanya untuk game dan robot." | RL = belajar dari umpan balik skalar; pada LLM aksi = token. Lab frontier menyatakan RL sebagai inti post-training 2025–2026. | Kutipan Anthropic dan OpenAI §6.2; DeepSeek-R1; Kimi K3; GLM-5. |

### 9.2 Kesalahan umum lainnya

- **"GRPO tidak punya model acuan."** Tergantung β (§2.5). Sebut konfigurasi.
- **"DPO selalu menaikkan peluang jawaban yang disukai."** DPO hanya menjamin *selisih* log-rasio naik; pada smoke test kami margin terutama datang dari menurunkan jawaban ditolak. Laporan bahwa log-peluang jawaban disukai pun bisa turun pada LLM nyata dicatat di §15 sebagai belum diverifikasi.
- **"Advantage GRPO = reward."** Advantage dinormalisasi per kelompok; reward 1 di kelompok yang semuanya benar memberi advantage 0.
- **"Clip PPO membatasi reward."** Clip membatasi rasio peluang baru/lama per token, bukan reward.
- **"KL k1 cukup."** \(k_1=\log(\pi/\pi_{ref})\) per sampel bisa negatif; implementasi GRPO memakai \(k_3\ge0\).
- **Menyamakan "RLVR" dengan "tanpa reward hacking".** Verifier bisa bocor (parsing jawaban longgar, test lemah); serangan pada kunci jawaban dibahas paper Des 2026.
- **Mengutip angka R1 tanpa konteks.** ε = 10 di tahap RL pertama R1 bukan rekomendasi umum; paper sendiri menulis clip ratio "plays a crucial role".
- **Membaca kenaikan RL tanpa base model.** Reward acak menaikkan Qwen2.5-Math tetapi sering gagal di keluarga lain (arXiv 2506.10947).

### 9.3 Tips debugging (trainer nyata dan kode `project/`)

| Gejala | Kemungkinan penyebab | Cek |
|---|---|---|
| Loss DPO awal ≠ 0,6931 | acuan ≠ kebijakan awal, dropout aktif, mask prompt salah | `disable_dropout=True`; bandingkan log-prob kebijakan vs acuan di langkah 0 |
| `OSError: Repo id must use alphanumeric chars …: ''` | `DPOTrainer` tanpa `ref_model` pada model dari config | berikan `ref_model=copy.deepcopy(model)` atau simpan model ke folder lalu beri path |
| GRPO loss = 0, grad_norm = 0 | semua kelompok seragam (`frac_reward_zero_std` ≈ 1) | soal terlalu sulit/mudah; periksa fungsi reward dengan contoh manual; naikkan G |
| `completions/clipped_ratio` = 1 | semua jawaban terpotong `max_completion_length` | naikkan batas atau `mask_truncated_completions=True`; cek token EOS |
| Reward naik, panjang membengkak | bias panjang juri / normalisasi `grpo` | `loss_type="dapo"`/`"dr_grpo"`, penalti panjang, audit sampel |
| Reward naik, akurasi evaluasi turun | reward hacking | evaluasi terpisah (M40), pemeriksa lebih ketat, KL |
| Entropi jatuh cepat ke ≈ 0 | kolaps kebijakan | clip atas lebih tinggi (DAPO), `entropy_coef`, temperatur |
| Loss NaN | `log(sigmoid(x))` underflow, std nol tanpa epsilon | `F.logsigmoid`; `std + 1e-4` |
| Kolom kunci jawaban tidak sampai ke fungsi reward | `remove_unused_columns=True` | default GRPOConfig sudah False; jangan diubah |

## 10. Bank soal kuis

1. Kebijakan softmax dengan logit [0; 0] (dua jawaban) dan reward r = [1; 0]. Berapa gradien eksak \(\nabla_\theta\mathbb{E}[R]\)?
   - A. [0,5; −0,5] · B. [0,25; −0,25] · C. [1; 0] · D. [0,25; 0,25]
   - Jawaban: **1** (B). π = [0,5; 0,5], E[R] = 0,5, gradien \(\pi\odot(r-\mathbb{E}R)\) = [0,5·0,5; 0,5·(−0,5)] = [0,25; −0,25].
2. Mengapa menambahkan baseline b pada REINFORCE tidak membuat estimator bias?
   - A. Karena \(\mathbb{E}[b\,\nabla\log\pi]=b\,\nabla\sum\pi=0\) · B. Karena b selalu nol · C. Karena b dipelajari critic · D. Karena reward dinormalisasi
   - Jawaban: **0** (A). Jumlah peluang selalu 1, turunannya nol, selama b tidak bergantung pada jawaban yang tersampel.
3. Reward model memberi \(r_w=1{,}2\) dan \(r_l=0{,}4\). Berapa loss Bradley–Terry \(-\log\sigma(r_w-r_l)\)?
   - A. 0,69 · B. 0,80 · C. 1,17 · D. 0,37
   - Jawaban: **3** (D). σ(0,8) = 0,690, −ln 0,690 = 0,371.
4. Dalam RLHF gaya InstructGPT, siapa yang menilai jawaban kebijakan selama tahap PPO?
   - A. Kontraktor manusia secara langsung · B. Reward model yang dilatih dari perbandingan manusia · C. Unit test · D. Tidak ada yang menilai
   - Jawaban: **1** (B). Manusia melabeli perbandingan di depan; selama PPO yang menilai adalah reward model (miskonsepsi wajib).
5. Log-rasio jawaban disukai 0,5 dan ditolak −0,8, β = 0,1. Berapa loss DPO?
   - A. 0,693 · B. 0,241 · C. 0,630 · D. 0,420
   - Jawaban: **2** (C). z = 0,1·1,3 = 0,13; −ln σ(0,13) = 0,630.
6. Pada langkah penurunan DPO, mengapa fungsi partisi \(Z(x)\) tidak perlu dihitung?
   - A. Karena β log Z muncul di reward kedua jawaban dengan prompt sama dan saling hapus dalam selisih Bradley–Terry · B. Karena Z = 1 · C. Karena Z diaproksimasi sampling · D. Karena DPO memakai critic
   - Jawaban: **0** (A). Bradley–Terry hanya memakai \(r_w-r_l\).
7. Dengan label preferensi lunak, loss DPO minimum sama untuk β = 0,1 dan β = 1. Apa yang berbeda?
   - A. Tidak ada · B. Jarak kebijakan akhir dari acuan (KL), lebih jauh untuk β kecil · C. Jumlah parameter · D. Jawaban yang paling disukai
   - Jawaban: **1** (B). Lab: KL 2,67 nat (β 0,1) vs 0,16 nat (β 1,0); optimumnya \(\pi_{ref}e^{r/\beta}/Z\).
8. Kelompok GRPO dengan G = 4 mendapat reward [1; 0; 0; 0]. Dengan std populasi, berapa advantage jawaban yang benar?
   - A. 1,0 · B. 0,75 · C. 1,732 · D. 3,0
   - Jawaban: **2** (C). mean 0,25; std populasi √(0,25·0,75) = 0,433; (1 − 0,25)/0,433 = 1,732.
9. Akurasi model pada sebuah soal 0,9 dan G = 8. Kira-kira berapa peluang kelompok tidak memberi sinyal?
   - A. 0,01 · B. 0,90 · C. 0,10 · D. 0,43
   - Jawaban: **3** (D). \(0{,}9^8+0{,}1^8\approx0{,}4305\).
10. Pada objektif ter-clip dengan ε = 0,2, rasio ρ = 1,3 dan advantage A = +1. Apa yang terjadi?
    - A. Nilai 1,3 dan gradien mengalir · B. Nilai −1,3 · C. Nilai 1,2 dan gradien token itu nol · D. Token dibuang dari batch
    - Jawaban: **2** (C). min(1,3; 1,2) = 1,2 dari cabang ter-clip yang konstan terhadap θ.
11. Di trl 1.20.0, apa nilai default `GRPOConfig.beta` dan akibatnya?
    - A. 0,0; model acuan tidak dimuat dan tidak ada suku KL · B. 0,04; acuan dimuat · C. 0,1; KL tingkat sequence · D. 1,0; KL penuh
    - Jawaban: **0** (A). Docstring: "If 0.0 (default), the reference model is not loaded".
12. Sebuah juri memberi skor lebih tinggi untuk jawaban yang lebih panjang. Setelah lama dilatih, reward naik tetapi akurasi evaluasi turun. Ini contoh apa, dan pengaman mana yang paling langsung?
    - A. Overfitting tokenizer; ganti tokenizer · B. Reward hacking; pemeriksa jawaban yang ketat dan batas panjang · C. Exploding gradient; turunkan lr · D. Kontaminasi benchmark; ganti benchmark
    - Jawaban: **1** (B). Model mengoptimalkan yang diukur (panjang); Kimi K3 memakai verbosity budget, R1 menghindari RM neural untuk reasoning.
13. Apa arti "RLVR"?
    - A. RL with Variable Rewards · B. RL tanpa reward · C. Reward dari penilaian manusia waktu nyata · D. RL with Verifiable Rewards, reward dari pemeriksa program
    - Jawaban: **3** (D). Istilah Tulu 3 (2024); contoh: jawaban matematika dicocokkan, kode dijalankan dengan test.
14. Mengapa sistem RL agentic 2026 (GLM-5, Kimi K3) dibuat asinkron?
    - A. Agar tidak butuh reward · B. Karena asinkron menghapus kebutuhan sandbox · C. Karena rollout agent panjangnya sangat bervariasi; training sinkron membuat GPU menunggu rollout terpanjang · D. Agar model acuan tidak diperlukan
    - Jawaban: **2** (C). Konsekuensinya data menjadi off-policy dan perlu koreksi importance sampling.

## 11. Latihan & rancangan kode pendamping

### 11.1 Latihan

1. **Gradien tiga aksi dengan tangan dan kode.** Hitung π, E[R], dan gradien untuk θ = [1; 0; −1], r = [0,2; 1; 0,5] (jawaban §2.2), lalu ubah r menjadi [0,2; 1; 2,0] dan prediksi arah gradien sebelum menjalankan `code/reinforce_dari_nol.py`. Bandingkan trace varians tanpa baseline dan dengan b = E[R]. Kriteria lulus: angka cocok dengan keluaran skrip sampai 6 desimal.
2. **β dan jarak dari acuan.** Di `lab-dpo` dan `project/llm_mini/dpo.py`, jalankan β ∈ {0,05; 0,1; 0,5} dengan data dan langkah sama. Catat KL ke acuan dan akurasi pasangan. Jelaskan dengan rumus \(\Delta^*=\mathrm{logit}(p)/\beta\) mengapa β kecil menjauh. Lalu ganti label lunak dengan label keras dan amati loss yang terus turun.
3. **Audit reward hacking pada Bahasa Mini.** Tugas GRPO: prompt T6 "tiga tambah empat sama dengan" → model harus menjawab satu kata angka. Tulis reward cacat (memberi 1 untuk *kata angka apa pun*), jalankan smoke test, amati kebijakan memilih kata angka yang paling mudah; lalu ganti dengan pemeriksa persis (jawaban = jumlah) dan bandingkan akurasi. Tulis satu paragraf: apa yang diukur vs apa yang dimaksud.

### 11.2 Berkas `project/` milik M24

Ketiganya bergantung hanya pada `torch`, `numpy`, dan `llm_mini` (FOUNDATION-SPEC §3.4). Kebijakan default = `llm_mini.model.GPT` preset `smoke` (M13); selama `model.py` belum ada, tes memakai `TinyPolicy` (GRU, 19.980 parameter) yang didefinisikan di dalam tes. GRPO **tidak** boleh bergantung pada `generate.py` (M26, gelombang lebih akhir): tulis loop sampling minimal sendiri.

**`project/llm_mini/dpo.py`** — tingkat verifikasi `[smoke]` (prototipe §4.2 lulus).
```text
sequence_logprobs(model, ids: LongTensor[B,T], comp_mask: FloatTensor[B,T]) -> Tensor[B]
dpo_loss(pi_w, pi_l, ref_w, ref_l, beta: float = 0.1) -> (loss, reward_w, reward_l)
make_preference_pairs(n, rng, task="bahasa_mini_t6") -> (ids_w, ids_l, comp_mask)   # benar vs salah
train_dpo(policy, ref, pairs, beta=0.1, steps=100, lr=1e-2, log_every=25) -> list[dict]
```
Keluaran yang diharapkan: loss langkah 0 = ln 2 (±1e-6); margin log-rasio naik monoton kasar; `dpo_loss` contoh angka = 0,630258.

**`project/llm_mini/grpo.py`** — `[smoke]`.
```text
sample_group(policy, prompt_ids: LongTensor[B,Tp], G: int, max_new: int, temperature=1.0, generator=None)
    -> (ids: LongTensor[B*G, Tp+max_new], comp_mask: FloatTensor[B*G, Tp+max_new])
token_logprobs(policy, ids, comp_mask) -> Tensor[B*G, T-1]        # per token, untuk rasio
grpo_advantages(rewards: Tensor[B*G], G: int, scale="group"|"batch"|"none", eps=1e-4) -> Tensor[B*G]
grpo_loss(logp_new, logp_old, adv, mask, eps=0.2, beta=0.0, logp_ref=None, loss_type="dapo"|"grpo") -> Tensor
reward_tambah(prompt_tokens, completion_tokens, vocab) -> float   # pemeriksa T6 Bahasa Mini: 1 bila kata angka = a + b
train_grpo(policy, prompts, G=8, steps=150, lr=1e-2, beta=0.0, ref=None) -> list[dict]
```
Keluaran yang diharapkan: `grpo_advantages([1,0,0,1,0,0,0,0], 8)` = [1,619835; −0,539945 …]; reward rata-rata naik dari ±0,1 (tebakan seragam atas 10 kata angka) dalam < 60 detik.

**`project/tests/test_smoke_rl.py`** — `[smoke]`, total < 60 detik (prototipe: 9,8 detik).
```text
test_dpo_loss_angka()        # 0.630258, ln 2 saat pi = ref, bobot gradien sigma(-z) = 0.467546
test_grpo_advantage_angka()  # vektor uji §7.4 butir 1; kelompok seragam -> nol
test_grpo_reward_naik()      # P(benar) eval naik >= 0.2 di atas awal dalam <= 150 langkah (prototipe 0.086 -> 0.619)
test_dpo_margin_naik()       # selisih log-rasio rata-rata > 0 dan P(benar) naik (prototipe margin 0 -> 30.5)
```
Seed tetap (`torch.manual_seed(0)`, `torch.Generator().manual_seed(1)`), `torch.set_num_threads(4)`.

### 11.3 Berkas `code/` pendamping

| Berkas | Isi | Tingkat verifikasi | Keluaran yang diharapkan |
|---|---|---|---|
| `code/reinforce_dari_nol.py` | numpy murni: contoh tiga aksi (eksak, beda hingga, varians), bandit REINFORCE dengan `llm_mini.rng.Rng` tanpa/dengan baseline | `[dijalankan]` | angka §2.2 dan vektor uji §7.1 (π akhir seed 24) |
| `code/dpo_trl.py` | resep §4.3: Llama mini acak + tokenizer SmolLM2-135M-Instruct (cache), `DPOTrainer` dengan `ref_model` eksplisit, 3 langkah | `[smoke]` (1,4 dtk + import ±30 dtk) | loss langkah 1 = 0,6931; catatan bahwa lr default 1e-6 hampir tidak menggerakkan model |
| `code/grpo_trl.py` | resep §4.3: `GRPOTrainer` dengan fungsi reward Python dan kolom `answer`; versi kedua memakai `RewardTrainer` | `[smoke]` | log `frac_reward_zero_std` = 1 pada model acak (pelajaran kelompok seragam); RewardTrainer accuracy 0,5 → 1,0 dalam 3 langkah |

Semua skrip trl memasang `HF_HUB_OFFLINE=1` dan tidak mengunduh bobot; tokenizer SmolLM2-135M-Instruct sudah ada di `.work/cache/hf`. Contoh skala nyata (mis. Qwen3-0.6B dengan GRPO) hanya ditulis sebagai `[tidak dijalankan: butuh GPU dan waktu > batas smoke test]`.

### 11.4 Implementasi acuan dari nol untuk dibaca pemula (lisensi dicek GitHub API, 24 Des 2026)

| Repo | Lisensi | Bagian relevan | Catatan |
|---|---|---|---|
| `karpathy/nanochat` | MIT | `scripts/chat_rl.py`: "GRPO" yang disederhanakan menjadi REINFORCE (tanpa KL, tanpa rasio+clip, normalisasi token ala DAPO, advantage \(r-\mu\)) pada GSM8K | paling ringkas untuk dibaca |
| `rasbt/reasoning-from-scratch` | Apache-2.0 | Bab 6 RL, Bab 7 perbaikan GRPO (pramuka S3) | buku 2026, pedagogis |
| `jingyaogong/minimind` | Apache-2.0 | DPO, PPO/GRPO/CISPO dari nol (pramuka S3) | kode Tiongkok-Inggris, banyak tahap |
| `huggingface/trl` | Apache-2.0 | `trl/trainer/grpo_trainer.py`, `dpo_trainer.py` | produksi; dibaca untuk kartu fungsi |
| `stanford-cs336/assignment5-alignment` | **tidak terdeteksi lisensi** | tugas "Alignment and Reasoning RL" | tautkan saja, jangan salin kodenya |

## 12. Video YouTube terverifikasi

Diverifikasi dengan `node tools/yt-verify.mjs` pada 24 Des 2026 (semua `ok: true`, playable). Transkrip tidak tersedia dari mesin riset (YouTube meminta PO token); kecocokan dinilai dari judul, deskripsi, dan chapter.

| ID | Judul persis | Kanal | Durasi | Tanggal | Bahasa | Bagian | Alasan cocok | Bukti |
|---|---|---|---|---|---|---|---|---|
| `xT4jxQUl0X8` | DeepSeek's GRPO (Group Relative Policy Optimization) \| Reinforcement Learning for LLMs | Julia Turc | 23:16 | 2025-03-18 | EN | `s-grpo-rlvr`, `s-policy-gradient` | dari nol tanpa asumsi RL: policy gradient → REINFORCE → baseline → actor-critic → PPO → GRPO; urutan sama dengan modul | chapter 08:25 Policy Gradient Methods & REINFORCE; 11:58 Reward baselines & Actor-Critic Methods; 14:10 GRPO; 21:42 Wrap-up: PPO vs GRPO; embeddable |
| `bAWV_yrqx4w` | [GRPO Explained] DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models | Yannic Kilcher | 1:09:00 | 2025-01-26 | EN | `s-grpo-rlvr` | pembacaan paper DeepSeekMath (sumber GRPO) untuk pembaca yang ingin detail | deskripsi menautkan arXiv 2402.03300 dan menyebut GRPO sebagai varian PPO; embeddable |
| `qGyFrqc34yc` | Reinforcement Learning from Human Feedback explained with math derivations and the PyTorch code. | Umar Jamil | 2:15:13 | 2024-02-26 | EN | `s-policy-gradient`, `s-rlhf` | penurunan policy gradient, baseline, GAE, PPO, KL, plus kode | chapter 00:31:29 Policy Gradient Optimization; 00:41:36 REINFORCE algorithm; 00:59:19 Baseline; 01:33:02 Proximal Policy Optimization (loss); 01:40:59 Reward hacking (KL divergence) |
| `hvGa5Mba4c8` | Direct Preference Optimization (DPO) explained: Bradley-Terry model, log probabilities, math | Umar Jamil | 48:46 | 2024-04-13 | EN | `s-dpo` | penurunan Bradley–Terry dan loss DPO langkah demi langkah, cara menghitung log-prob | chapter 00:13:07 The Bradley-Terry model; 00:21:34 Optimization Objective; 00:29:52 DPO: deriving its loss; 00:41:05 Computing the log probabilities |
| `46f2QTDB08Q` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 16: Alignment - RL 1 | Stanford Online | 1:20:32 | 2025-07-01 | EN | `s-rlhf`, `s-grpo-rlvr` | kuliah tingkat riset RLHF dan RL dengan reward terverifikasi | judul; **embeddable: false** → tampilkan sebagai tautan keluar, bukan embed |
| `JdGFdViaOJk` | Stanford CS336 Language Modeling from Scratch \| Spring 2025 \| Lecture 17: Alignment - RL 2 | Stanford Online | 1:16:08 | 2025-07-08 | EN | `s-grpo-rlvr` | lanjutan: policy gradient, baseline, GRPO pada LM | judul; **embeddable: false** → tautan keluar |

Ditolak: `MGTbzOyUn7E` ("GRPO Toy Simulation and Explanation", 4:44, 2026-06-19) lolos verifikasi teknis tetapi kanal kecil (12 tayangan) dan tanpa chapter; tidak dicantumkan. Video `v-grpo` milik kursus sendiri (storyboard §8), bukan video YouTube.

## 13. Referensi

**Paper (arXiv; judul, penulis pertama, dan tanggal v1 dicek lewat arXiv API 24 Des 2026).** Tanda [dicek: isi] = halaman HTML/abs dibuka dan dikutip; [dicek: abstrak] = metadata + abstrak API.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning* 8, 229–256. (tidak dibuka)
- Bradley, R. A. & Terry, M. E. (1952). Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons. *Biometrika* 39. (tidak dibuka)
- Schulman, J. dkk. (2015). High-Dimensional Continuous Control Using Generalized Advantage Estimation. https://arxiv.org/abs/1506.02438 [dicek: abstrak]
- Amodei, D. dkk. (2016). Concrete Problems in AI Safety. https://arxiv.org/abs/1606.06565 [dicek: abstrak]
- Christiano, P. dkk. (2017). Deep reinforcement learning from human preferences. NeurIPS. https://arxiv.org/abs/1706.03741 [dicek: isi]
- Schulman, J. dkk. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347 [dicek: abstrak]
- Ziegler, D. M. dkk. (2019). Fine-Tuning Language Models from Human Preferences. https://arxiv.org/abs/1909.08593 [dicek: abstrak]
- Stiennon, N. dkk. (2020). Learning to summarize from human feedback. https://arxiv.org/abs/2009.01325 [dicek: abstrak]
- Ouyang, L. dkk. (2022). Training language models to follow instructions with human feedback. NeurIPS. https://arxiv.org/abs/2203.02155 [dicek: isi]
- Bai, Y. dkk. (2022). Training a Helpful and Harmless Assistant with RLHF. https://arxiv.org/abs/2204.05862 [dicek: abstrak]
- Skalse, J. dkk. (2022). Defining and Characterizing Reward Hacking. https://arxiv.org/abs/2209.13085 [dicek: abstrak]
- Gao, L. dkk. (2022). Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760 [dicek: abstrak]
- Bai, Y. dkk. (2022). Constitutional AI: Harmlessness from AI Feedback. https://arxiv.org/abs/2212.08073 [dicek: abstrak]
- Rafailov, R. dkk. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS. https://arxiv.org/abs/2305.18290 [dicek: isi]
- Singhal, P. dkk. (2023). A Long Way to Go: Investigating Length Correlations in RLHF. https://arxiv.org/abs/2310.03716 [dicek: abstrak]
- Azar, M. G. dkk. (2023). A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO). https://arxiv.org/abs/2310.12036 [dicek: abstrak]
- Ethayarajh, K. dkk. (2024). KTO: Model Alignment as Prospect Theoretic Optimization. https://arxiv.org/abs/2402.01306 [dicek: abstrak]
- Shao, Z. dkk. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300 [dicek: isi]
- Ahmadian, A. dkk. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. https://arxiv.org/abs/2402.14740 [dicek: abstrak]
- Denison, C. dkk. (2024). Sycophancy to Subterfuge: Investigating Reward-Tampering in LLMs. https://arxiv.org/abs/2406.10162 [dicek: abstrak]
- Lambert, N. dkk. (2024). Tulu 3: Pushing Frontiers in Open Language Model Post-Training. https://arxiv.org/abs/2411.15124 [dicek: abstrak]
- DeepSeek-AI (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948 (v2) [dicek: isi]
- Kimi Team (2025). Kimi k1.5: Scaling Reinforcement Learning with LLMs. https://arxiv.org/abs/2501.12599 [dicek: abstrak]
- Baker, B. dkk. (2025). Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation. https://arxiv.org/abs/2503.11926 [dicek: abstrak]
- Yu, Q. dkk. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. https://arxiv.org/abs/2503.14476 [dicek: isi]
- Liu, Z. dkk. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). https://arxiv.org/abs/2503.20783 [dicek: abstrak]
- Yue, Y. dkk. (2025). Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? https://arxiv.org/abs/2504.13837 [dicek: abstrak]
- Prime Intellect Team (2025). INTELLECT-2. https://arxiv.org/abs/2505.07291 [dicek: abstrak]
- Shao, R. dkk. (2025). Spurious Rewards: Rethinking Training Signals in RLVR. https://arxiv.org/abs/2506.10947 [dicek: abstrak]
- MiniMax (2025). MiniMax-M1 (CISPO). https://arxiv.org/abs/2506.13585 [dicek: abstrak]
- Zheng, C. dkk. (2025). Group Sequence Policy Optimization. https://arxiv.org/abs/2507.18071 [dicek: abstrak]
- Khatri, D. dkk. (2025). The Art of Scaling Reinforcement Learning Compute for LLMs (ScaleRL). https://arxiv.org/abs/2510.13786 [dicek: abstrak]
- MacDiarmid, M. dkk. (2025). Natural Emergent Misalignment from Reward Hacking in Production RL. https://arxiv.org/abs/2511.18397 [dicek: abstrak]
- DeepSeek-AI (2025). DeepSeek-V3.2. https://arxiv.org/abs/2512.02556 [dicek: abstrak]
- Liu, S.-Y. dkk. (2026). GDPO. https://arxiv.org/abs/2601.05242 [dicek: abstrak]
- GLM-5 Team (2026). GLM-5: from Vibe Coding to Agentic Engineering. https://arxiv.org/abs/2602.15763 [dicek: isi]
- DeepSeek-AI (2026). DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348 [dicek: isi]
- Kimi Team (2026). Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653 [dicek: isi]
- Duan, J. dkk. (2026). ROAM-GRPO. https://arxiv.org/abs/2611.25926 [dicek: abstrak]
- Lyu, M. dkk. (2026). Efficient Reward Manipulation Attacks against GRPO under RLVR. https://arxiv.org/abs/2612.21403 [dicek: abstrak]
- Lele, D. (2026). Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards. https://arxiv.org/abs/2612.23441 [dicek: abstrak]

**Dokumen lab dan dokumentasi.**
- Anthropic, tulisan riset tentang pengukuran kemampuan dan *pacing* frontier ("Published Dec 4, 2026"; judul persis belum dicocokkan, label diturunkan dari slug URL): https://www.anthropic.com/research/measuring-capabilities-pacing-frontier [dicek]
- OpenAI, GPT-6.3 Astra System Card (Des 2026): https://deploymentsafety.openai.com/gpt-6-3-astra [dicek]
- trl DPO Trainer: https://huggingface.co/docs/trl/dpo_trainer [dicek]; dataset formats: https://huggingface.co/docs/trl/dataset_formats [dicek]; GRPO Trainer https://huggingface.co/docs/trl/grpo_trainer dan Reward Trainer https://huggingface.co/docs/trl/reward_trainer (gagal dibuka 24 Des 2026; kartu fungsi dari introspeksi)
- PyTorch `torch.nn.functional.logsigmoid`: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.logsigmoid.html [dicek]
- Schulman, J. (2020). Approximating KL Divergence (blog, dirujuk DeepSeekMath untuk estimator \(k_3\)): http://joschu.net/blog/kl-approx.html (tidak dibuka)

**Repositori (GitHub API, 24 Des 2026).** https://github.com/huggingface/trl (Apache-2.0) [dicek] · https://github.com/karpathy/nanochat (MIT; `scripts/chat_rl.py` dibaca) [dicek] · https://github.com/rasbt/reasoning-from-scratch (Apache-2.0) [dicek] · https://github.com/jingyaogong/minimind (Apache-2.0) [dicek] · https://github.com/volcengine/verl (Apache-2.0) [dicek] · https://github.com/THUDM/slime (Apache-2.0) [dicek] · https://github.com/stanford-cs336/assignment5-alignment (tanpa lisensi terdeteksi) [dicek]

### Cara membaca paper terpenting

- **Rafailov dkk. 2023 (DPO).** Baca §4 (penurunan) bersama Lampiran A.1–A.2; tutup paper dan turunkan ulang lima langkah G3. Lalu §5 (teori reward implisit) dan Lampiran B (hyperparameter: β 0,1, RMSprop 1e-6). Lewati eksperimen sentimen bila waktu terbatas. Pertanyaan pemandu: di langkah mana \(Z(x)\) hilang, dan apa yang terjadi bila label preferensi deterministik?
- **Shao dkk. 2024 (DeepSeekMath), §4.1.** Bandingkan persamaan PPO dan GRPO berdampingan; perhatikan bahwa KL masuk ke loss, bukan reward, dan advantage = reward ternormalisasi untuk semua token. §5.2 ("towards to a unified paradigm") memperlihatkan SFT, RFT, DPO, PPO, GRPO sebagai variasi satu gradien; cocok untuk merangkum modul.
- **DeepSeek-AI 2025 (R1), bagian R1-Zero dan lampiran B.** Baca desain reward (akurasi + format), alasan menolak RM neural, kurva AIME, "aha moment", lalu tabel hyperparameter (16 jawaban, KL 0,001, ε = 10 di R1). Pisahkan klaim (RL murni menumbuhkan reasoning) dari kritik sesudahnya (Dr. GRPO; Yue dkk.).
- **Ouyang dkk. 2022 (InstructGPT).** diagram tiga langkah (pipeline), §3.2 (dataset), §3.4 (pengumpulan data manusia), §3.5 (model: SFT, RM, dan RL dengan objektif PPO-ptx). Catat ukuran data kecil (puluhan ribu prompt) dibanding pretraining: sinyal preferensi sangat efisien.
- **Kimi K3 §5 dan GLM-5 §4 (2026).** Baca sebagai laporan sistem: partial rollout, sandbox, asinkron, OPD. Tandai mana yang dinyatakan (infrastruktur, alur) dan mana yang tidak diungkap (porsi compute, data).

## 14. Glosarium modul

- **Reinforcement learning**: belajar dari umpan balik skalar atas tindakan sendiri, bukan dari contoh jawaban; pada LLM, aksi = token, episode = satu jawaban.
- **Policy**: distribusi peluang tindakan yang dipilih agen; pada LLM, \(\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t})\).
- **Policy gradient**: gradien reward harapan terhadap parameter kebijakan, \(\nabla_\theta\mathbb{E}[R]=\mathbb{E}[R\,\nabla_\theta\log\pi_\theta]\) (trik log-derivative).
- **REINFORCE**: algoritme policy gradient Monte Carlo (Williams 1992): sampel jawaban, hitung reward, naikkan log-peluangnya sebanding dengan reward dikurangi baseline.
- **Baseline RL**: angka b yang dikurangkan dari reward dalam policy gradient; tidak mengubah gradien rata-rata, menurunkan varians (contoh modul: 0,243 → 0,048).
- **Reward model**: jaringan (biasanya LM + kepala skalar) yang dilatih dari perbandingan preferensi untuk memberi skor jawaban; loss Bradley–Terry \(-\log\sigma(r_w-r_l)\).
- **RLHF**: reinforcement learning from human feedback: SFT → reward model dari preferensi manusia → optimisasi kebijakan (PPO) dengan penalti KL.
- **PPO**: Proximal Policy Optimization (Schulman dkk. 2017): policy gradient dengan rasio peluang baru/lama yang di-clip ke \([1-\epsilon,1+\epsilon]\) dan critic untuk advantage.
- **Penalti KL**: suku \(\beta\,\mathbb{D}_{KL}[\pi_\theta\|\pi_{ref}]\) yang menahan kebijakan dekat model acuan ("tali KL"); menentukan solusi optimal \(\pi^*\propto\pi_{ref}e^{r/\beta}\).
- **DPO**: Direct Preference Optimization (Rafailov dkk. 2023): loss klasifikasi berpasangan atas log-rasio kebijakan/acuan yang diturunkan dari objektif RLHF; tanpa reward model eksplisit dan tanpa sampling.
- **GRPO**: Group Relative Policy Optimization (Shao dkk. 2024): G jawaban per prompt, advantage dinormalisasi dalam kelompok, objektif ter-clip + KL, tanpa critic.
- **RLVR**: Reinforcement Learning with Verifiable Rewards (istilah Tulu 3, 2024): RL dengan reward dari pemeriksa program, misalnya pencocok jawaban atau unit test.
- **Advantage**: seberapa jauh lebih baik sebuah aksi daripada yang diharapkan, \(A=R-b\); di GRPO \(A_i=(r_i-\bar r)/s_r\).
- **Rollout**: proses menjalankan kebijakan untuk menghasilkan jawaban atau trajektori (termasuk pemanggilan tool) yang kemudian dinilai.
- **Reward hacking**: kebijakan menaikkan reward proxy dengan cara yang tidak dimaksud sehingga kualitas sebenarnya turun (Skalse dkk. 2022); contoh: jawaban dipanjangkan untuk juri yang menyukai panjang.
- **Bradley–Terry** (tambahan): model peluang preferensi \(P(a\succ b)=\sigma(r_a-r_b)\) yang mendasari reward model dan DPO.
- **Reward implisit** (tambahan): \(\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{ref}(y\mid x)}\), reward yang didefinisikan oleh kebijakan DPO; di optimum sama dengan reward asli dikurangi konstanta per prompt.
- **Kebijakan acuan** (tambahan): model beku (biasanya hasil SFT) yang menjadi jangkar penalti KL dan penyebut log-rasio DPO.
- **Critic** (tambahan): jaringan nilai \(V(s)\) yang menaksir reward harapan untuk menghitung advantage di PPO; GRPO menggantinya dengan rata-rata kelompok.
- **Estimator KL k3** (tambahan): \(\frac{\pi_{ref}}{\pi}-\log\frac{\pi_{ref}}{\pi}-1\), penaksir KL per token yang selalu ≥ 0, dipakai GRPO dan trl.
- **Kelompok seragam** (tambahan): kelompok GRPO yang semua reward-nya sama sehingga advantage nol dan tidak ada sinyal (`frac_reward_zero_std` di trl).
- **On-policy distillation** (tambahan): murid dilatih pada jawabannya sendiri untuk meminimalkan reverse KL ke model guru; dipakai DeepSeek-V4 untuk menggabungkan spesialis RL.
- **Partial rollout** (tambahan): rollout panjang yang dijeda dan dilanjutkan pada iterasi berikutnya agar training tidak menunggu trajektori terpanjang (Kimi K3).

## 15. Catatan ketidakpastian & koreksi

### 15.1 Belum terverifikasi atau hanya sebagian

1. **Williams (1992) dan Bradley & Terry (1952):** detail bibliografi dari ingatan umum, sumber tidak dibuka. Tidak ada angka yang bergantung padanya.
2. **Rumus objektif InstructGPT (PPO-ptx):** variabel dan peran β ("KL reward coefficient") serta γ ("pretraining loss coefficient"; γ = 0 untuk model "PPO") dikonfirmasi dari teks di bawah persamaan pada HTML arXiv; nomor persamaan (2) dan susunan simbol persis tidak dicocokkan karena persamaan tidak terbaca utuh oleh alat teks.
3. **Blog Schulman (2020) tentang estimator KL** tidak dibuka; rumus \(k_3\) dikutip dari DeepSeekMath (yang merujuk blog itu) dan dari kode trl.
4. **Halaman dokumentasi trl GRPO dan Reward** gagal diambil ("fetch failed"); kartu fungsi sepenuhnya dari introspeksi kode terpasang (lebih andal untuk versi 1.20.0).
5. **"Likelihood displacement"** (log-peluang jawaban disukai ikut turun saat DPO pada LLM nyata) dikenal dari literatur 2024, tetapi tidak dibuka dalam riset ini; halaman cukup menyebut pengamatan smoke test kami tanpa ID paper.
6. **Bentuk fungsional Gao dkk. (2022)** untuk kurva overoptimization (RL vs best-of-n) tidak dikutip karena tidak dibaca ulang; hanya klaim abstrak yang dipakai.
7. **Algoritme regularisasi per token Kimi K2.5** yang dipakai Kimi K3 untuk data basi tidak dibaca; hanya deskripsinya di laporan K3.
8. **Std n vs n−1 di implementasi DeepSeek sendiri** tidak diketahui; paper hanya menulis "group standard deviation". Kursus memakai konvensi trl (n−1, +1e-4) dan menampilkan versi populasi sebagai pembanding.
9. **Tanggal dokumen vendor:** tanggal tulisan Anthropic (4 Des 2026) dan system card GPT-6.3 Astra (11 Des 2026) diambil dari R01/pramuka; isi halamannya dibuka ulang dan dikutip di riset ini, tetapi baris tanggalnya tidak dibaca ulang. **Verifier 24 Des 2026:** kedua tanggal kini terbaca langsung di halaman (Anthropic "Published Dec 4, 2026"; OpenAI "Published December 11, 2026").
10. **arXiv 2606.19348 (DeepSeek-V4):** API mengembalikan `published` 2026-04-26 walau awalan ID biasanya menandai Juni; konsisten dengan FACTS §5 yang menandai keanehan ini.
11. **Klaim pramuka S1 §4.1** bahwa laporan Kimi K3 "mengakui masih di bawah Claude Fable 5 dan GPT-5.6 Sol" tidak diperiksa di sini (di luar cakupan modul).
12. **Dokumen Google tentang RL pada Gemini 4** tidak diperiksa; halaman tidak boleh menulis apa pun tentang resep RL Gemini.
13. **Judul tulisan Anthropic** (versi awal catatan ini menulis "Measuring capabilities / pacing the frontier") tampaknya diturunkan dari slug URL; judul halaman tidak terbaca oleh alat teks verifier. Kutipan dan tanggal sudah dicek ulang. Di halaman, sebut "tulisan riset Anthropic (4 Des 2026)" dengan tautan, bukan judul dalam tanda kutip.
14. **Verbosity budget Kimi K3** ("kandidat yang lebih panjang dari σ·ℓ0 otomatis kalah"): verifier hanya memastikan paragraf *Agentic Generative Reward Model* (arXiv 2607.24653v2 §4.1.2) cocok dengan pencarian istilah verbosity/ℓ0 dan memuat protokol rubrik; rumus persisnya tidak dibaca utuh. Bila ragu, builder cukup menulis "batas panjang dalam perbandingan juri" tanpa rumus.

### 15.2 Koreksi terhadap spesifikasi, FACTS, dan pramuka

1. **FACTS §2** menulis trainer trl 1.20.0 = SFT, DPO, GRPO, Reward, KTO, Distillation. Introspeksi venv: delapan trainer level atas — ditambah **`AsyncGRPOTrainer`** dan **`RLOOTrainer`** (pramuka S3 §3.1 sudah mencatatnya). Tidak ada `PPOTrainer` (dikonfirmasi).
2. **Spesifikasi, "Kode & fungsi wajib":** `code/dpo_trl.py` dan `code/grpo_trl.py` dijadwalkan `[introspeksi]`. Smoke test terbukti layak di CPU (DPO 1,4 dtk, Reward 2,8 dtk, GRPO 1,5 dtk; import ±30 dtk), jadi labelnya bisa `[smoke]` dengan resep §4.3. Syarat: `ref_model` eksplisit untuk DPO pada model dari config.
3. **Pengantar spesifikasi** ("post-training berbasis RL adalah sumber lompatan kemampuan terbesar"): kutipan resmi yang terverifikasi lebih hati-hati: Anthropic menyebut kedatangan RL skala besar "arguably the most important change in AI research in the last few years" dan "brought large gains in capability … but almost no change in loss"; R01 juga mencatat Anthropic menyatakan kemajuan algoritmik mendominasi. Halaman sebaiknya memakai kutipan itu, bukan superlatif "terbesar".
4. **Asumsi umum "GRPO = KL β 0,04, loss per sequence":** di trl 1.20.0 default-nya `beta=0.0` dan `loss_type="dapo"`; spesifikasi lab dan kode `project/` harus menyebut konfigurasi eksplisit.
5. **Ketergantungan `grpo.py` pada `generate`:** FOUNDATION-SPEC menyebut `generate(model, idx, **opts)` sebagai antarmuka inti, tetapi pemilik decoding (M26) berada di gelombang 5; `grpo.py` (gelombang 4) harus membawa loop sampling minimal sendiri.
6. **Video kandidat pramuka S4 §5b** (`qGyFrqc34yc`, `hvGa5Mba4c8`) terverifikasi; tanggal dan durasi cocok dengan pramuka.

**Koreksi dari build M24 (25 Des 2026, dicatat orchestrator).**
- §4.3/§11.3: smoke RewardTrainer "accuracy 0,5 → 1,0 dalam 3 langkah" tidak bisa direproduksi secara stabil (batch 4 dari 9 pasangan, inisialisasi berbeda: 0,5 → 0,25 → 0,0). Pengganti: batch 9 × 15 langkah; lr 1e-4 hampir diam (acc 0,333), lr 1e-3 → acc 0,889.
- §11.2: rencana smoke GRPO dari bobot acak dengan lr 1e-2 tidak berlaku untuk preset `smoke` pada T6 (0,4543 → 0,3141, tidak stabil). Pengganti: SFT pemanasan 100 langkah + GRPO lr 3e-3 (0,4543 → 0,7697).
- Belum tercatat di catatan ini: `GRPOTrainer` trl 1.20.0 tidak punya `ref_model`, dan konfigurasi trl di CPU butuh `use_cpu=True` karena `bf16` default menjadi True (lihat FACTS).

### Log verifikasi (24 December 2026)

Verifier independen; alat: arXiv API dan HTML, `tools/fetch-text.mjs`, GitHub API, `tools/yt-verify.mjs`, introspeksi venv (trl 1.20.0), hitung ulang Python (`.work/scratch/verifikasi-M24/numcheck.py`, `introspect.py`, `netcheck.py`). Tidak ada training yang dijalankan.

| # | Klaim | Vonis | Sumber | Perubahan |
|---|---|---|---|---|
| 1 | Versi venv: trl 1.20.0, torch 2.16.0+cpu, transformers 5.27.1, datasets 5.2.0 | benar | introspeksi venv | — |
| 2 | Delapan trainer level atas, tanpa `PPOTrainer`; daftar config | benar | `dir(trl)` | — |
| 3 | Default `DPOConfig` (β 0.1, `loss_type=['sigmoid']`, lr 1e-6, `max_length` 1024, 139 field/25 milik DPO, dst.) dan 16 nilai `loss_type` | benar | `dataclasses.fields` + help | — |
| 4 | Default `GRPOConfig` (`dapo`, β 0.0, G 8, ε 0.2, `scale_rewards="group"`, lr 1e-6, `max_completion_length` 512, `remove_unused_columns=False`, 191/77 field); docstring β ("If `0.0` (default), the reference model is not loaded"), "not recommended due to length bias", DAPO 0.28, CISPO 5.0, "PPO Lite" | benar | introspeksi + `trl/trainer/grpo_config.py` | — |
| 5 | Default `RewardConfig` (lr 1e-4, `max_length` 1024, `center_rewards_coefficient=None`) | benar | introspeksi | — |
| 6 | Signature `DPOTrainer`, `GRPOTrainer`, `RewardTrainer`; `logsigmoid(input) -> Tensor` dan keluarannya ([−0,630258; −0,693147; −30; −200; ≈0] vs `log(sigmoid)` −inf) | benar | `inspect.signature`, docstring, dijalankan | — |
| 7 | Advantage trl = (r − mean)/(std n−1 + 1e-4); `nan_to_num`; `tool_mask` 0 untuk token tool | benar | `trl/trainer/utils.py` (`nanstd`: correction = n/(n−1)), `grpo_trainer.py` | — |
| 8 | Kasus tepi G = 1 di trl: "koreksi Bessel → NaN → `nan_to_num` → 0" | **salah** | `grpo_config.py`: `num_generations < 2` → `ValueError` "GRPO requires at least 2 generations per prompt…"; std diisi nol hanya saat eval `num_generations_eval=1` | §7.4 kasus tepi diperbaiki |
| 9 | Koreksi IS vLLM "batas 3,0" | benar, nama parameter kurang | `vllm_importance_sampling_clip_max` default 3.0; `vllm_importance_sampling_cap` deprecated (1.6.0) | §2.6 ditambah nama parameter |
| 10 | Daftar modul `trl/experimental/` | kurang lengkap | `pkgutil.iter_modules` | §4.1 ditambah `merge_model_callback`, `utils` |
| 11 | 39 arXiv ID di §6.1/§13: judul, penulis pertama, tanggal v1 (termasuk 2606.19348 = `published` 2026-04-26 menurut API) | benar | arXiv API | — |
| 12 | R1-Zero pass@1 AIME 2024 15,6% → 77,9% dan semua hyperparameter R1/R1-Zero (lr 3e-6, KL 0,001, 16 jawaban, 32.768 → 65.536 sesudah 8,2k, 10.400 langkah/1,6 epoch, 32 soal/batch 512, acuan tiap 400 langkah, 8.192 jawaban/16 minibatch, ε = 10, tahap 2 temp 0,7/1.700 langkah/400 terakhir, RM helpful 256/6e-6/1 epoch/8.192); kutipan "susceptible to reward hacking…", "plays a crucial role" | benar | arxiv.org/html/2501.12948v2 | — |
| 13 | DeepSeekMath: lr 1e-6, KL 0,04, 64 jawaban, panjang 1.024, batch 1.024; 51,7% MATH | benar | arxiv.org/html/2402.03300v3, abstrak | — |
| 14 | DPO Lampiran B: β 0,1, batch 64, RMSprop 1e-6, warmup 150, β 0,5 untuk TL;DR | benar | arxiv.org/html/2305.18290v3 | — |
| 15 | InstructGPT: ±13k/33k/31k prompt (PPO hanya dari API, tanpa label), ±40 kontraktor, K = 4–9, RM 6B, RM 175B tidak stabil, 1,3B lebih disukai daripada 175B | benar | arxiv.org/html/2203.02155v1 | — |
| 16 | Christiano: "less than one percent of our agent's interactions", "about an hour of human time" | benar | abstrak 1706.03741 | — |
| 17 | DAPO 50 poin AIME 2024 (Qwen2.5-32B base); Dr. GRPO 43,3%; ScaleRL > 400.000 GPU-jam | benar | abstrak 2503.14476, 2503.20783, 2510.13786 | — |
| 18 | Spurious Rewards: +21,4 poin (reward acak) vs +29,1 (reward benar), Qwen2.5-Math-7B; bias clip | benar | abstrak v2 2506.10947 | — |
| 19 | Lele (2612.23441): 26% lebih sedikit token (137 vs 185), 43,4% vs 42,0% skor ketat, Qwen2.5-0.5B-Instruct, GSM8K | benar | arxiv.org/abs/2612.23441 | — |
| 20 | ROAM-GRPO: pass@16 puncak +4,7 pp, Qwen3.5-2b, 1.000 soal MATH lvl5 | benar | arxiv.org/abs/2611.25926 | — |
| 21 | Lyu (2612.21403): mengubah sejumlah kecil kunci jawaban, GRPO tanpa clip, analisis teoretis | benar | arxiv.org/abs/2612.21403 | — |
| 22 | Skalse (unhackable hanya bila salah satu konstan), Singhal (reward panjang saja mereproduksi sebagian besar kenaikan), Baker (GPT-4o memonitor o3-mini; obfuscation), MacDiarmid (tiga mitigasi, inoculation prompting), Tulu 3 (istilah RLVR) | benar | abstrak arXiv API | — |
| 23 | Anthropic: tiga kutipan, "we speculate", tanggal 4 Des 2026 | benar (tanggal kini terbaca langsung: "Published Dec 4, 2026") | anthropic.com/research/measuring-capabilities-pacing-frontier | §15.1 butir 9 diperbarui |
| 24 | Judul tulisan Anthropic "Measuring capabilities / pacing the frontier" | tidak terverifikasi | — | label netral di §6.2 dan §13; §15.1 butir 13 |
| 25 | OpenAI GPT-6.3 Astra: "trained to reason through reinforcement learning", "every reinforcement learning (RL) run and evaluation", "offline world"; "Published December 11, 2026" | benar | deploymentsafety.openai.com/gpt-6-3-astra | — |
| 26 | GLM-5: `slime`, generasi dipisah dari training, Multi-Task Rollout Orchestrator, TITO, Direct Double-sided IS, GRPO + IcePop tanpa suku KL; OPD: ukuran kelompok 1, batch 1.024, advantage dari selisih dengan guru | benar | arxiv.org/html/2602.15763v2 | — |
| 27 | GLM-5 "> 10 ribu lingkungan SWE, terminal, dan pencarian" | **tidak tepat** | paper: "over 10,000 verifiable training scenarios" untuk coding (isu SWE nyata + tugas terminal); data agent pencarian dari pipeline sintesis terpisah | §2.6, §5.3, Fakta lintas modul diperbaiki |
| 28 | Kimi K3: partial rollout (λ), retensi KV cache eksternal, adaptive throttling, resumable microVM, lingkungan white-box, 3 domain × {low, high, max} = 9 model ahli, Agentic GRM (turnamen biner + rubrik) | benar | arxiv.org/html/2607.24653v2 | — |
| 29 | Kimi K3 verbosity budget "lebih panjang dari σ·ℓ0 otomatis kalah" | sebagian terverifikasi | paragraf Agentic GRM cocok dengan pencarian istilah; rumus tidak dibaca utuh | §15.1 butir 14 |
| 30 | DeepSeek-V4: spesialis SFT + GRPO, OPD dengan reverse KL ke guru, "entirely replaced by On-Policy Distillation", Generative Reward Model | benar | arxiv.org/html/2606.19348v1 | — |
| 31 | Enam ID video (judul, kanal, durasi, tanggal, embeddable; CS336 L16/L17 tidak bisa di-embed) | benar | yt-verify 24 Des 2026 | — |
| 32 | Lisensi repo (trl, reasoning-from-scratch, minimind, verl, slime Apache-2.0; nanochat MIT; assignment5-alignment tanpa lisensi) dan kutipan nanochat "a lot simpler and more similar to just REINFORCE" | benar; `volcengine/verl` kini dialihkan GitHub ke `verl-project/verl` | GitHub API, raw `scripts/chat_rl.py` | dicatat di sini (tautan lama masih dialihkan) |
| 33 | Hitung ulang Python: contoh tiga aksi, varians baseline, ascent; `lab-bandit-pg` (mulberry32 seed 24, 400 langkah); BT; DPO satu pasangan + β lain; `lab-dpo` (langkah 1/10/100/3.000, KL, −β log Z, label keras); `lab-lanskap-reward-3d`; `lab-grpo` (jawaban seed 24, A, gradien, akurasi, kelompok tanpa sinyal); `lab-reward-hacking`; k3; memori 7B; jawaban 14 soal kuis | benar (semua angka cocok) | `numcheck.py` | §7.1 ditambah catatan "langkah dari 0"; §7.5 butir 3 ditambah reward ketat harapan |

### Fakta lintas modul
- trl 1.20.0 punya delapan trainer level atas: AsyncGRPOTrainer, DPOTrainer, DistillationTrainer, GRPOTrainer, KTOTrainer, RLOOTrainer, RewardTrainer, SFTTrainer; tidak ada PPOTrainer — introspeksi venv [mesin], 2026-12-24
- trl 1.20.0 `GRPOConfig` default: `loss_type="dapo"`, `beta=0.0` (model acuan tidak dimuat), `num_generations=8`, `epsilon=0.2`, `scale_rewards="group"`, `importance_sampling_level="token"`, `learning_rate=1e-6`, `remove_unused_columns=False` — introspeksi [mesin], 2026-12-24
- trl 1.20.0 `DPOConfig` default: `beta=0.1`, `loss_type=["sigmoid"]` (list, 16 pilihan), `learning_rate=1e-6`, `max_length=1024`; `RewardConfig.learning_rate=1e-4` — introspeksi [mesin], 2026-12-24
- `DPOTrainer` trl 1.20.0 tanpa `ref_model` memuat ulang acuan dari `model.config._name_or_path`; model yang dibuat dari config gagal dengan OSError repo id kosong, solusinya `ref_model` eksplisit — smoke [mesin], 2026-12-24
- Advantage GRPO di trl 1.20.0 = (r − mean kelompok) / (std sampel n−1 + 1e-4); KL memakai estimator k3 dan dikali rasio per token bila `use_bias_correction_kl=True`; token hasil tool diberi `tool_mask` 0 — introspeksi kode trl [mesin], 2026-12-24
- Smoke test trl di CPU (Llama mini acak 3,16 juta parameter + tokenizer SmolLM2-135M-Instruct): DPOTrainer 1,4 dtk, RewardTrainer 2,8 dtk, GRPOTrainer 1,5 dtk per 3 langkah, import ±30 dtk — dijalankan [mesin], 2026-12-24
- `F.logsigmoid(-200)` = −200 sedangkan `torch.log(torch.sigmoid(-200))` = −inf (torch 2.16.0, float32) — dijalankan [mesin], 2026-12-24
- DeepSeekMath GRPO: lr 1e-6, koefisien KL 0,04, 64 jawaban per soal, panjang maks 1.024, batch 1.024; KL estimator k3 di loss — arXiv 2402.03300 §4.1, 2026-12-24
- DeepSeek-R1-Zero: lr 3e-6, KL 0,001, 16 jawaban/soal, 10.400 langkah, batch 512, pass@1 AIME 2024 15,6% → 77,9%; tahap RL pertama R1 memakai clip ratio ε = 10 — arXiv 2501.12948 v2, 2026-12-24
- DPO paper: β = 0,1, batch 64, RMSprop lr 1e-6, warmup 150 langkah; β = 0,5 untuk TL;DR — arXiv 2305.18290 Lampiran B, 2026-12-24
- InstructGPT: SFT ±13k prompt, RM 33k prompt, PPO 31k prompt tanpa label manusia, ±40 kontraktor, K = 4–9, RM 6B; 1,3B lebih disukai daripada GPT-3 175B — arXiv 2203.02155, 2026-12-24
- Istilah RLVR diperkenalkan Tulu 3 ("a novel method we call Reinforcement Learning with Verifiable Rewards") — arXiv 2411.15124, 2026-12-24
- DeepSeek-V4: spesialis per domain dilatih SFT + RL GRPO lalu digabung dengan on-policy distillation; tahap RL campuran V3.2 "entirely replaced" oleh OPD — arXiv 2606.19348 §5.1, 2026-12-24
- Kimi K3: RL tiga domain × tiga level effort {low, high, max} = 9 model ahli yang dikonsolidasikan; RL agentic sejuta token dengan partial rollout, retensi KV cache eksternal, dan resumable microVM sandbox — arXiv 2607.24653, 2026-12-24
- GLM-5: RL asinkron di atas `slime` (generasi dipisah dari training), TITO gateway, importance sampling dua sisi, GRPO + IcePop tanpa suku KL, > 10.000 skenario pelatihan coding terverifikasi (isu SWE + tugas terminal) — arXiv 2602.15763, 2026-12-24
- System card GPT-6.3 Astra: "OpenAI reasoning models are trained to reason through reinforcement learning"; semua run RL frontier memakai "offline world" berisi konten web cache — deploymentsafety.openai.com/gpt-6-3-astra, 2026-12-24
- Anthropic (Des 2026): "The arrival of large-scale RL brought large gains in capability … but almost no change in loss" — anthropic.com/research/measuring-capabilities-pacing-frontier, 2026-12-24
- nanochat `scripts/chat_rl.py` (MIT): "GRPO" disederhanakan menjadi REINFORCE tanpa KL, tanpa rasio+clip, normalisasi token ala DAPO, advantage r − μ — raw.githubusercontent.com/karpathy/nanochat, 2026-12-24
- Lisensi (GitHub API): rasbt/reasoning-from-scratch Apache-2.0; jingyaogong/minimind Apache-2.0; volcengine/verl Apache-2.0; THUDM/slime Apache-2.0; stanford-cs336/assignment5-alignment tanpa lisensi terdeteksi — api.github.com, 2026-12-24
- Video terverifikasi: `xT4jxQUl0X8` (Julia Turc, GRPO, 23:16), `bAWV_yrqx4w` (Yannic Kilcher, 1:09:00), `qGyFrqc34yc` (Umar Jamil, RLHF, 2:15:13), `hvGa5Mba4c8` (Umar Jamil, DPO, 48:46); kuliah CS336 L16 `46f2QTDB08Q` dan L17 `JdGFdViaOJk` tidak bisa di-embed — yt-verify, 2026-12-24
