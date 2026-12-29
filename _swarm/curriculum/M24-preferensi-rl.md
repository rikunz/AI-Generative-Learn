# M24 — Belajar dari Preferensi & Reward: RLHF, DPO, GRPO

```json
{
  "code": "M24",
  "slug": "preferensi-rl",
  "title": "Belajar dari Preferensi & Reward: RLHF, DPO, GRPO",
  "short": "RLHF, DPO & GRPO",
  "part": "p5",
  "level": "Lanjut",
  "minutes": 195,
  "prereq": ["M22"],
  "wave": 4,
  "scope": "Post-training di luar meniru contoh: policy gradient dari nol, RLHF dengan reward model, DPO diturunkan penuh, GRPO dan RL dengan reward terverifikasi, RL untuk agent tugas panjang, reward hacking, dan apa yang dinyatakan lab tentang peran RL pada model 2026.",
  "anchors": ["s-kenapa-rl", "s-policy-gradient", "s-rlhf", "s-dpo", "s-grpo-rlvr", "s-rl-agent", "s-reward-hacking", "s-tooling-rl", "s-kata-lab"],
  "labs": [
    { "id": "lab-bandit-pg", "title": "Policy Gradient pada Pilihan Token", "kind": ["2D", "training live"] },
    { "id": "lab-dpo", "title": "DPO: Menggeser Preferensi", "kind": ["2D", "training live"] },
    { "id": "lab-lanskap-reward-3d", "title": "Lanskap Reward & Tali KL", "kind": ["3D", "simulasi"] },
    { "id": "lab-grpo", "title": "GRPO: Belajar dari Sekelompok Jawaban", "kind": ["2D", "simulasi"] },
    { "id": "lab-reward-hacking", "title": "Reward yang Diakali", "kind": ["2D", "simulasi"] }
  ],
  "terms": ["Reinforcement learning", "Policy", "Policy gradient", "REINFORCE", "Baseline RL", "Reward model", "RLHF", "PPO", "Penalti KL", "DPO", "GRPO", "RLVR", "Advantage", "Rollout", "Reward hacking", "Reward implisit", "Kebijakan acuan", "Critic", "Estimator KL k3", "Kelompok seragam", "On-policy distillation", "Partial rollout"],
  "fns": ["trl.DPOTrainer", "trl.DPOConfig", "trl.GRPOTrainer", "trl.GRPOConfig", "trl.RewardTrainer", "trl.RewardConfig", "transformers.LlamaForSequenceClassification", "transformers.PreTrainedModel.save_pretrained", "torch.Tensor.std", "torch.clamp", "torch.exp", "torch.min", "copy.deepcopy"],
  "assets": [],
  "project": ["project/llm_mini/dpo.py", "project/llm_mini/grpo.py", "project/tests/test_smoke_rl.py"],
  "videos": ["v-grpo"]
}
```

**Pertanyaan pemandu.** Meniru contoh hanya membuat model sebaik contohnya. Bagaimana model dilatih untuk menjadi lebih baik daripada data yang ditirunya?

Dokumen resmi beberapa lab pada 2026 menempatkan post-training berbasis RL sebagai salah satu perubahan terpenting, dengan kenaikan kemampuan besar yang hampir tidak terlihat di loss pretraining. Halaman mengutip kalimat persisnya (R24, misalnya Anthropic: "arguably the most important change in AI research in the last few years"; "large gains in capability … but almost no change in loss"), bukan merangkumnya sebagai "sumber lompatan terbesar"; R01 juga mencatat bahwa Anthropic menyebut kemajuan algoritmik secara umum yang dominan. Karena itu modul ini termasuk yang terpenting untuk menjawab "mengapa model sekarang kuat".

## Tujuan belajar
1. Menjelaskan batas supervised fine-tuning dan apa yang ditawarkan sinyal preferensi dan reward.
2. Menurunkan policy gradient (trik log-derivative), menjelaskan baseline dan varians.
3. Menjelaskan RLHF: data preferensi → reward model → optimisasi kebijakan dengan penalti KL terhadap model acuan.
4. Menurunkan DPO dari objektif RLHF sampai loss klasifikasi berpasangan, dan menjelaskan peran β.
5. Menjelaskan GRPO: sekelompok jawaban per prompt, advantage ternormalisasi dalam kelompok, tanpa critic; dan RL dengan reward terverifikasi.
6. Menjelaskan RL untuk agent: rollout panjang, sandbox, training asinkron.
7. Mengenali reward hacking dan cara menguranginya.
8. Membaca kode trainer dari library terpasang dan menjalankan smoke test implementasi sendiri.

## Outline
1. `s-kenapa-rl` Dari "tiru jawaban" ke "maksimalkan penilaian"; preferensi manusia, verifikasi otomatis, dan juri model.
2. `s-policy-gradient` LLM sebagai kebijakan atas token; REINFORCE; baseline; mengapa variansnya besar.
3. `s-rlhf` RLHF: reward model dari perbandingan berpasangan (Bradley–Terry), PPO, penalti KL.
4. `s-dpo` DPO: penurunan lengkap; kapan lebih praktis daripada RLHF; kerabatnya.
5. `s-grpo-rlvr` GRPO dan reward terverifikasi; garis perkembangan dari model matematika ke reasoning model.
6. `s-rl-agent` RL untuk tugas agentic panjang: lingkungan, rollout, sandbox, asinkron.
7. `s-reward-hacking` Reward hacking, eksploitasi verifier, serangan pada reward; pengaman.
8. `s-tooling-rl` Trainer di library terpasang dan apa yang dibutuhkannya.
9. `s-kata-lab` Apa yang dinyatakan resmi oleh lab tentang RL pada model 2025–2026.

## Penurunan & hitungan wajib
- \(\nabla_\theta \mathbb{E}[R] = \mathbb{E}[R\,\nabla_\theta \log \pi_\theta]\) dengan contoh tiga aksi.
- Loss reward model berpasangan: \(-\log \sigma(r(x, y_w) - r(x, y_l))\).
- DPO: dari solusi optimal RLHF \(\pi^* \propto \pi_{ref}\exp(r/\beta)\) ke \(\mathcal{L} = -\log\sigma\!\big(\beta[\log\tfrac{\pi_\theta(y_w)}{\pi_{ref}(y_w)} - \log\tfrac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}]\big)\); contoh angka.
- GRPO: advantage \(A_i = (r_i - \bar r)/s_r\) dalam satu kelompok; objektif ter-clip dengan suku KL. Konfigurasi selalu ditulis eksplisit: default trl 1.20.0 adalah `beta=0.0` (tanpa KL) dan `loss_type='dapo'`, bukan "KL 0,04, loss per sekuens" seperti di banyak tutorial (R24).

## Lab interaktif wajib
- **`lab-bandit-pg` Policy Gradient pada Pilihan Token** (2D, training live). Kebijakan softmax atas beberapa "jawaban" dengan reward tersembunyi; dilatih di browser dengan REINFORCE, dengan dan tanpa baseline. Grafik probabilitas tiap jawaban dan varians gradien. *Yang harus disadari:* model tidak diberi tahu jawaban benar; ia hanya diberi tahu seberapa bagus pilihannya.
- **`lab-dpo` DPO: Menggeser Preferensi** (2D, training live). Kebijakan acuan dan kebijakan terlatih atas beberapa jawaban; pasangan lebih disukai/kurang disukai; slider β. Terlihat bagaimana rasio terhadap acuan bergeser dan apa yang terjadi bila β terlalu kecil. *Yang harus disadari:* DPO menaikkan peluang relatif jawaban yang disukai sambil menahan model tetap dekat acuan.
- **`lab-lanskap-reward-3d` Lanskap Reward & Tali KL** (3D, simulasi). Permukaan reward di atas dua parameter kebijakan, dengan wilayah "dekat acuan"; lintasan optimisasi dengan dan tanpa penalti KL. *Yang harus disadari:* tanpa tali KL kebijakan lari ke puncak reward yang sempit dan kehilangan kemampuan lain.
- **`lab-grpo` GRPO: Belajar dari Sekelompok Jawaban** (2D, simulasi). Soal hitung mainan dengan pemeriksa otomatis; sekelompok jawaban disampel; advantage dinormalisasi dalam kelompok; update. Slider ukuran kelompok. *Yang harus disadari:* jawaban dinilai relatif terhadap teman sekelompoknya, sehingga tidak perlu model nilai terpisah.
- **`lab-reward-hacking` Reward yang Diakali** (2D, simulasi). Reward cacat (misalnya menghargai panjang atau kata kunci); kebijakan belajar mengeksploitasinya; perbaiki dengan pemeriksa yang lebih ketat dan lihat bedanya. *Yang harus disadari:* model mengoptimalkan apa yang diukur, bukan apa yang dimaksud.

## Gambar & diagram wajib
- G1 Tiga sumber sinyal: contoh, preferensi, reward terverifikasi.
- G2 Pipeline RLHF.
- G3 Kotak penurunan DPO.
- G4 Satu langkah GRPO pada satu prompt.
- G5 Loop RL agentic dengan sandbox.
- G6 Garis waktu metode post-training 2017–2026.
- Video kandidat `v-grpo`: satu langkah GRPO dalam 90 detik.

## Kode & fungsi wajib
- Kartu fungsi: `meta.fns` (signature dari introspeksi versi `trl` terpasang: 8 trainer di level atas termasuk `AsyncGRPOTrainer` dan `RLOOTrainer`, tanpa trainer PPO).
- Proyek benang merah (pemilik): `project/llm_mini/dpo.py` (loss DPO + loop), `project/llm_mini/grpo.py` (sampling kelompok dengan loop sampling minimal sendiri karena `generate` milik M26 dibangun sesudahnya, FOUNDATION-SPEC §3.4; reward terverifikasi untuk tugas mainan; update), `project/tests/test_smoke_rl.py` (kebijakan mini: reward rata-rata naik dalam < 60 detik; DPO menaikkan log-rasio pasangan yang disukai).
- Kode pendamping: `code/reinforce_dari_nol.py` (dijalankan), `code/dpo_trl.py` dan `code/grpo_trl.py` (`[smoke]`: R24 menjalankan tiap trainer 3 langkah dalam 1,4–2,8 detik di CPU dengan resep di R24 §4.3; DPO butuh `ref_model` eksplisit).

## Deliverable riset
1. Penurunan lengkap policy gradient, loss reward model, DPO, dan objektif GRPO dari paper asli, masing-masing dengan cek numerik.
2. Garis perkembangan RL dengan reward terverifikasi dari 2024 sampai tanggal riset: paper, tanggal, perubahan inti (pramuka S1 §5 sebagai titik awal; setiap ID dibuka).
3. RL untuk agent pada laporan teknis model terbuka 2026: apa yang benar-benar ditulis tentang infrastruktur dan algoritmenya.
4. Pernyataan resmi lab tentang peran RL (S1 §4.1), dengan kutipan dan tanggal.
5. Signature trainer `trl` versi terpasang dan kebutuhan datanya.
6. Kasus reward hacking terdokumentasi dan literatur serangan pada reward.
7. Konfigurasi semua lab training live dan simulasi, dengan vektor uji; konfigurasi smoke test.
8. Implementasi acuan dari-nol yang layak dibaca pemula (kandidat di S3 §2), dengan lisensi.

## Paper & sumber kunci
- Williams (1992), REINFORCE; Schulman dkk. (2017), PPO.
- Christiano dkk. (2017), preferensi manusia; Ouyang dkk. (2022), InstructGPT.
- Rafailov dkk. (2023), DPO.
- Shao dkk. (2024), DeepSeekMath (GRPO); DeepSeek-AI (2025), DeepSeek-R1.
- Bai dkk. (2022), Constitutional AI.
- Paper lanjutan GRPO 2025–2026 (ID di pramuka S1 §5).
- Stanford CS336, tugas alignment dan reasoning RL.
- Video kandidat (S4 §5b): *RLHF* dan *DPO* (Umar Jamil).

## Miskonsepsi wajib dibahas
- "RLHF berarti manusia menilai setiap jawaban saat training."
- "DPO bukan RL, jadi tidak ada hubungannya dengan reward." Ia diturunkan dari objektif yang sama.
- "Reward lebih tinggi berarti model lebih baik."
- "RL hanya untuk game dan robot."

## Batas cakupan
- SFT: M22. Reasoning model sebagai hasil RL: M25. Evaluasi: M40. Alignment dan safety training: M43. Dasar optimisasi: M05.
