# S4 — Tool visual, explainer, aset lab & sumber belajar pembanding (state Desember 2026)
> Catatan pramuka untuk perencanaan • Tanggal: 2026-12-24 • Status: parsial (ditutup; §4, §6–§8 dialihkan)

Legenda keyakinan: **S** = sumber primer dibuka langsung (repo/API/halaman resmi) pada 2026-12-24 • **R** = hanya sumber sekunder (hasil pencarian/ringkasan). Semua tanggal "aktivitas terakhir" = `pushed_at` GitHub API atau `lastModified` Hugging Face API saat diakses 2026-12-24, kecuali disebut lain.

## 1. Viewer & tool untuk melihat isi model

**Cara verifikasi.** Lisensi = teks file `LICENSE` di branch default (raw.githubusercontent.com) + metadata PyPI; rilis = `releases.atom` GitHub + tanggal upload PyPI; aktivitas = `commits.atom`. GitHub REST API kena rate-limit (403) untuk hampir semua repo, jadi flag `archived` **tidak** terverifikasi kecuali Netron & torchinfo (keduanya `archived:false`). Kolom "menampilkan apa" untuk tool lama (pra-2025) berasal dari pengetahuan dokumentasi proyek, bukan dibaca ulang hari ini — builder modul wajib membuka README sebelum menulis tutorial.

### 1a. Struktur & bobot (jawaban untuk "layer ini isinya apa?")
| Tool | Menampilkan apa | Input | Lisensi | Rilis terakhir • commit terakhir | Offline | URL | K |
|---|---|---|---|---|---|---|---|
| **Netron** | Graph arsitektur per operator, shape tensor, atribut node; klik node → statistik/nilai weight | File model (ONNX, safetensors, TFLite, Keras, PyTorch, GGUF dll. — lihat README) | MIT | v9.4.1 (2026-12-18) • 2026-12-23 ("Add MLIR support") | Ya: app desktop, `pip install netron`, atau netron.app (jalan di browser) | https://github.com/lutzroeder/netron | S |
| **Model Explorer** (Google AI Edge) | Graph hierarkis yang bisa di-collapse untuk model besar, overlay data per node | TFLite/TF/JAX/PyTorch ExportedProgram | Apache-2.0 | `ai-edge-model-explorer` v0.2.0 (2026-12-09) • 2026-12-11 | Ya (server lokal) | https://github.com/google-ai-edge/model-explorer | S |
| **torchinfo** | Tabel teks: layer, output shape, jumlah parameter, mult-adds | `nn.Module` + ukuran input | MIT | v1.8.0 (2023-05-14, belum ada rilis baru) • 2026-11-26 (hanya maintenance CI) | Ya | https://github.com/TylerYep/torchinfo | S |
| **torchview** | Graph forward-pass (Graphviz) dengan kedalaman modul bersarang | `nn.Module` + input | MIT | PyPI v0.2.7 (2025-04-22) • 2026-02-26 | Ya (butuh Graphviz) | https://github.com/mert-kurttutan/torchview | S |
| **TorchLens** | Ekstrak SEMUA aktivasi antara + graph komputasi model PyTorch apa pun | `nn.Module` + input | Apache-2.0 (file LICENSE) | v3.0.3 (2026-11-09) • 2026-12-23 | Ya | https://github.com/johnmarktaylor91/torchlens | S |
| **Treescope** (+ Penzai) | Pretty-printer HTML interaktif untuk pytree/tensor: **matriks bobot N-dimensi jadi heatmap bersisi** langsung di notebook; Penzai = model JAX sebagai struktur data yang bisa dibedah | Objek Python/array (NumPy, PyTorch, JAX) | Apache-2.0 | Treescope v0.1.11 (2026-11-10); Penzai v0.2.5 (2025-04-08), commit terakhir 2025-06-22 → Penzai melambat | Ya (output HTML mandiri) | https://github.com/google-deepmind/treescope • https://github.com/google-deepmind/penzai | S |
| **TensorBoard** | Graph tab, histogram/distribusi bobot & gradien per step, scalar, **Embedding Projector** (PCA/t-SNE/UMAP 3D) | Event log; TSV vektor+metadata untuk projector | Apache-2.0 | v2.22.0 (2026-12-03) • 2026-12-16 | Ya (server lokal). Projector mandiri: projector.tensorflow.org (repo standalone terakhir di-commit 2019-05-28) | https://github.com/tensorflow/tensorboard | S |
| **Weights & Biases** | Kurva eksperimen, histogram gradien/parameter (`wandb.watch`), tabel, trace LLM (Weave) | Log dari training script | Klien MIT; layanan = SaaS | v0.32.0 (2026-12-18) | Sebagian (`WANDB_MODE=offline`; dashboard butuh akun/cloud atau server sendiri) | https://github.com/wandb/wandb | S |

### 1b. Attention & atribusi
| Tool | Menampilkan apa | Input | Lisensi | Rilis • commit terakhir | Offline | URL | K |
|---|---|---|---|---|---|---|---|
| **BertViz** | Head view, model view (semua layer×head), neuron view (query·key) | Model HF + teks, di notebook | Apache-2.0 | v1.4.1 (2025-06-01) • 2026-01-08 | Notebook lokal (pemuatan aset JS belum dicek) | https://github.com/jessevig/bertviz | S |
| **CircuitsVis** | Komponen React/Python: pola attention, pewarnaan token, logit | Tensor aktivasi | MIT | v1.43.3 (2024-12-18) • 2026-04-30 (maintenance) | Notebook | https://github.com/TransformerLensOrg/CircuitsVis | S |
| **AttentionViz** | Embedding gabungan query–key seluruh head (riset, demo) | Model yang sudah diproses | MIT | tanpa rilis • 2024-05-05 (**mati**) | — | https://github.com/catherinesyeh/attention-viz | S |
| **inspectus** (labml) | Heatmap attention & token di notebook | Tensor attention | MIT | v0.2.0 (2024-10-19) (**tidak aktif**) | Notebook | https://github.com/labmlai/inspectus | S |
| **Captum** | Atribusi: Integrated Gradients, saliency, layer/neuron attribution, atribusi LLM berbasis perturbasi | Model PyTorch | BSD-3-Clause | v0.9.0 (2026-04-18) • 2026-12-10 | Ya | https://github.com/pytorch/captum | S |
| **Inseq** | Atribusi fitur untuk model generatif (saliency, IG, attention, contrastive, context attribution) | Model HF + prompt | Apache-2.0 | v0.7.1 (2026-03-06) • 2026-11-30 | Ya | https://github.com/inseq-team/inseq | S |
| **LIT** (Learning Interpretability Tool) | UI web: salience, attention, projector embedding, counterfactual, sequence salience untuk LLM | Wrapper model + dataset | Apache-2.0 | v1.3.1 (2024-12-20, rilis terakhir) • 2026-12-18 (repo masih di-merge) | Ya (server lokal) | https://github.com/PAIR-code/lit | S |
| **Ecco** | Aktivasi neuron (NMF), ranking token per layer | Model HF | BSD-3-Clause | v0.1.2 (2022-01-09) • 2024-08-15 (**tidak dipelihara**) | Notebook | https://github.com/jalammar/ecco | S |
| **LLM Transparency Tool** (Meta) | Graph aliran informasi antar token/layer | Model HF | **CC-BY-NC 4.0** (non-komersial) | tanpa rilis • 2024-12-03 (**mati**) | Server lokal | https://github.com/facebookresearch/llm-transparency-tool | S |

### 1c. Mechanistic interpretability (aktivasi → fitur → sirkuit)
| Tool | Menampilkan apa | Input | Lisensi | Rilis • commit terakhir | Offline | URL | K |
|---|---|---|---|---|---|---|---|
| **TransformerLens** | Hook ke semua aktivasi (residual stream, pola attention, neuron MLP), cache, activation patching | Model yang didukung + prompt | MIT | **v4.5.0** (2026-12-07) • 2026-12-15 | Ya setelah bobot diunduh | https://github.com/TransformerLensOrg/TransformerLens | S |
| **nnsight / NDIF** | Tracing & intervensi pada model PyTorch apa pun; eksekusi jarak jauh di model besar yang di-host NDIF | Model HF; API key untuk remote | MIT | v0.8.4 (2026-11-23) | Lokal: ya; NDIF: butuh internet | https://github.com/ndif-team/nnsight | S |
| **nnterp** | Antarmuka seragam di atas nnsight (logit lens, patching siap pakai) | Model HF | MIT | v2.0.0 (2026-11-18) | Ya | https://github.com/Butanium/nnterp | S |
| **pyvene** (Stanford) | Intervensi kausal terdeklarasi (termasuk LoRA sebagai intervensi) | Model PyTorch | Apache-2.0 | v0.1.8 (2025-05-26) • 2026-03-06 | Ya | https://github.com/stanfordnlp/pyvene | S |
| **tuned-lens** | Logit lens terlatih: prediksi per layer | Model + lens terlatih | MIT | v0.2.0 (2023-07-18) • 2025-08-07 | Ya | https://github.com/AlignmentResearch/tuned-lens | S |
| **SAELens** | Melatih & memuat sparse autoencoder; registry SAE publik | Model + SAE | MIT | **v6.59.1** (2026-12-22) | Ya setelah unduh | https://github.com/jbloomAus/SAELens | S |
| **SAEDashboard** (penerus sae_vis) | Dashboard fitur: contoh aktivasi teratas, histogram, logit yang didorong | SAE + korpus aktivasi | MIT (Decode Research) | v1.7.0 (2026-12-22) | Ya (HTML statis) | https://github.com/jbloomAus/SAEDashboard | S |
| **dictionary_learning** | Pustaka pelatihan SAE (banyak varian: JumpReLU, TopK, …) | Aktivasi | MIT | v0.1.0 (2025-02-12) • 2026-11-21 | Ya | https://github.com/saprmarks/dictionary_learning | S |
| **Neuronpedia** | Platform: dashboard fitur, pencarian, steering, **viewer attribution graph**, API & ekspor data | Browser; atau self-host | Apache-2.0 (file LICENSE di HEAD) | v2.27.10 (2026-12-23) — rilis hampir harian | Situs: butuh internet; self-host mungkin tapi berat | https://github.com/hijohnnylin/neuronpedia • https://www.neuronpedia.org | S |
| **circuit-tracer** (Anthropic Fellows / safety-research) | Menghitung **attribution graph** berbasis transcoder + server visualisasi lokal; intervensi pada fitur | Model open-weight + transcoder | MIT-style (file LICENSE; © 2024 Hanna & Piotrowski) | **v0.5.5** (2026-11-25) | Ya, tapi model besar butuh GPU | https://github.com/safety-research/circuit-tracer | S |
| **attribution-graphs-frontend** (Anthropic) | Kode frontend viewer graph dari paper "Biology of an LLM" | JSON graph | MIT | tanpa rilis • 2025-03-27 (snapshot, tidak dikembangkan) | Ya (statis) | https://github.com/anthropics/attribution-graphs-frontend | S |
| **Gemma Scope / Gemma Scope 2** | Bobot SAE/transcoder untuk Gemma 2 (2024) dan Gemma 3 270M–27B (repo dibuat 2025-12-12/15) | — (aset, lihat §3) | CC-BY-4.0 | lihat §3 | Unduh | https://huggingface.co/google/gemma-scope-2 | S |
| **OpenAI Transformer Debugger** | UI investigasi sirkuit GPT-2 small: neuron, head, latent SAE + penjelasan otomatis | GPT-2 small + autoencoder OpenAI | MIT | tanpa rilis • 2026-04-15 (hanya pin dependensi) | Server lokal | https://github.com/openai/transformer-debugger | S |
| **openai/sparse_autoencoder** | SAE GPT-2 small + viewer fitur | — | MIT | tanpa rilis • 2024-06-30 (**beku**) | Ya | https://github.com/openai/sparse_autoencoder | S |
| **Transluce Observatory** | Deskripsi neuron otomatis + UI "Monitor" untuk mengamati/menyetir | Model open-weight | MIT | tanpa rilis • 2026-03-16 | Server lokal | https://github.com/TransluceAI/observatory | S |

### 1d. Peta ruang embedding
| Tool | Menampilkan apa | Lisensi | Rilis | Offline | URL | K |
|---|---|---|---|---|---|---|
| **Embedding Atlas** (Apple) | Scatter jutaan titik + cluster label otomatis, pencarian, cross-filter; widget notebook & komponen web | MIT | v0.28.0 (2026-12-17) | Ya | https://github.com/apple/embedding-atlas | S |
| **Latent Scope** | Pipeline embed → UMAP → cluster → label untuk eksplorasi dataset | MIT | v1.0.0 (2026-07-12) | Ya | https://github.com/enjalot/latent-scope | S |
| **WizMap** | Peta embedding skala besar dengan ringkasan multi-resolusi | MIT | v0.1.6 (2025-07-14) | Ya | https://github.com/poloclub/wizmap | S |

### 1e. Jawaban langsung atas tiga pertanyaan pemilik kursus
| Pertanyaan | Tool yang benar-benar menjawab | Yang harus kita bangun sendiri (tidak ada tool-nya) |
|---|---|---|
| "Bagaimana melihat **fully connected layer**?" | Netron (node `Gemm`/`MatMul` + tensor bobot), torchinfo (shape & jumlah parameter), Treescope (heatmap `W`), TensorBoard histogram (distribusi bobot per step), TorchLens (aktivasi), Captum layer attribution, TransformerLens (`blocks.L.mlp.hook_post`), SAE/transcoder (fitur di dalam MLP) | Animasi 2D/3D "W·x+b lalu aktivasi" dengan neuron yang bisa diklik pada MLP **asli** berukuran kecil; tidak ada viewer publik yang menghubungkan angka bobot → geometri → fungsi |
| "Bagaimana melihat **attention layer**?" | BertViz (head/model/neuron view), CircuitsVis, LIT, TransformerLens (`hook_pattern`), Inseq; explainer: Transformer Explainer, LLM Visualization | Dekomposisi QK vs OV per head pada model nyata, dan attention **lintas checkpoint training**; pola RoPE/GQA/sliding-window (semua viewer lama berasumsi GPT-2/BERT) |
| "Bagaimana melihat **seluruh LLM**?" | Netron / Model Explorer (graph statis), torchview, LLM Visualization (3D, GPT-2 kelas nano→XL), Neuronpedia + circuit-tracer (gambar kausal: attribution graph), LIT, Transformer Debugger | Viewer 3D untuk arsitektur **modern** (RMSNorm, RoPE, GQA, SwiGLU, MoE router, KV-cache) — belum ada; semua explainer 3D berhenti di GPT-2 |

### 1f. Yang baru muncul 2025–2026 (di luar daftar yang diminta)
| Tool | Apa | Lisensi | Status | URL | K |
|---|---|---|---|---|---|
| **interp-engine** (Decode Research, tim Neuronpedia) | Mesin interpretability yang menjalankan seluruh produksi Neuronpedia (Jacobian Lens, NLA, circuit tracing, aktivasi, steering). Situsnya punya "Model Viz + Points" (peta titik hook per arsitektur, mis. `?arch=DeepseekV4ForCausalLM`), "GPU Sizer", "Compare" | Apache-2.0 | Diumumkan 2026-08-31 sebagai v1; rilis v1.20.4 (2026-12-22) | https://github.com/decoderesearch/interp-engine • https://www.interp-engine.org | S |
| **Jacobian Lens** (`jlens`, Anthropic) | Lensa linear: vektor residual stream di layer mana pun diangkut ke basis layer akhir dengan rata-rata Jacobian lalu di-decode ke token; viewer interaktif layer × posisi; contoh memakai Qwen | Apache-2.0 | Satu commit (2026-07-02); README: "Reference implementation. Not maintained"; versi hosted di Neuronpedia | https://github.com/anthropics/jacobian-lens | S |
| **Natural Language Autoencoders (NLA)**, **Assistant Axis** | Fitur baru di navigasi Neuronpedia (NLA: Mei 2026 pada Llama-3.3-70B; Assistant Axis: Jan 2026) | — | Hosted | https://www.neuronpedia.org | S (ada), isi belum dibaca |
| **Qwen-Scope** | SAE resmi vendor untuk Qwen3 / Qwen3.5 (TopK), tag arXiv 2605.11887 | kustom `qwen` | 2026-04-27 | https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100 | S |
| **mishax** (Google DeepMind) | Mengekspos aktivasi internal Gemma 3; dipakai membuat Gemma Scope 2 | Apache-2.0 | commit 2026-10-30 | https://github.com/google-deepmind/mishax | S |
| **openai/circuit-sparsity** | Model transformer berbobot jarang agar sirkuit lebih terbaca (deskripsi dari nama/konfigurasi; README belum terbuka) | Apache-2.0 | 2025-12-11 | https://huggingface.co/openai/circuit-sparsity | S/R |

Tren yang terlihat: (a) viewer bergeser dari "pola attention" (BertViz, 2019) ke "fitur & sirkuit" (SAE → transcoder → attribution graph → Jacobian lens); (b) vendor model merilis SAE resmi (Google, Alibaba); (c) tooling memusat ke Neuronpedia/Decode Research — SAELens, SAEDashboard, interp-engine, Neuronpedia semuanya rilis pada 22–23 Des 2026. Catatan untuk §1e: klaim "belum ada viewer arsitektur modern" berlaku untuk explainer 3D pedagogis; halaman Model Viz interp-engine belum dibuka isinya dan harus dicek builder.

## 2. Explainer interaktif yang sudah ada

| Explainer | URL | Lisensi → boleh apa | Yang membuatnya efektif | Yang ditinggalkan (celah kita) | K |
|---|---|---|---|---|---|
| **LLM Visualization** (B. Bycroft) | https://bbycroft.net/llm • repo `bbycroft/llm-viz` | **MIT sejak 2026-08-10** (commit "add MIT license", © 2023–2026) → kode boleh dipakai ulang dengan atribusi | Walkthrough 3D setiap operasi tensor sampai perkalian matriks tunggal pada nano-GPT; skala GPT-2/GPT-3 terlihat | Hanya inference; arsitektur era GPT-2 (posisi absolut, LayerNorm, GELU); tanpa training, BPE, KV-cache, RoPE, MoE | S |
| **Transformer Explainer** (Polo Club) | https://poloclub.github.io/transformer-explainer/ | MIT; commit terakhir 2026-06-06; paper CHI 2026 (R) | GPT-2 **hidup di browser**, prompt bebas, slider temperature/top-k/top-p | Hanya GPT-2; tanpa training, residual stream, logit lens, komponen modern | S |
| **AnimatedLLM** (Kasner & Dušek) | https://animatedllm.github.io • arXiv 2601.04213 | MIT; rilis awal 2025-12-13; commit 2026-10-12 | Animasi langkah-demi-langkah dari **trace pra-hitung** model terbuka; sepenuhnya di browser; ganti bahasa antarmuka (tombol `L`) | Prompt terkurasi saja; tanpa interpretability; tanpa bedah komponen modern | S |
| **The Illustrated Transformer / GPT-2 / Word2vec / BERT** (J. Alammar) | https://jalammar.github.io/illustrated-transformer/ | **CC BY-NC-SA 4.0** → tautkan; adaptasi gambar hanya non-komersial + share-alike | Diagram statis bertahap, satu konsep per gambar | Statis; encoder–decoder 2017; tak ada materi pasca-2020 | S |
| **3Blue1Brown** Deep Learning bab 1–7 | playlist `PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi` (10 video) | FAQ: cuplikan/still boleh dengan kriteria; unggah penuh ke platform lain perlu izin; kode `3b1b/videos` CC BY-NC-SA 4.0 → **embed iframe YouTube saja** | Animasi geometri: embedding sebagai arah, attention sebagai pergeseran vektor, MLP sebagai penyimpan fakta | Tak interaktif; berhenti di GPT-3; tanpa training LLM, RAG, agent | S |
| **Distill** (mis. "Attention and Augmented RNNs", 2016) | https://distill.pub | CC-BY (artikel 2016: CC-BY 2.0; cek tiap artikel), sumber di GitHub → boleh diadaptasi dengan atribusi; jurnal **hiatus sejak 2021** | Diagram reaktif yang menyatu dengan prosa | Tidak ada topik era LLM | S |
| **TensorFlow Playground** | https://playground.tensorflow.org • `tensorflow/playground` | Apache-2.0; commit terakhir 2022-06-06 (beku, masih jalan) | Melatih MLP mungil langsung, batas keputusan dan peta per-neuron terlihat | Hanya klasifikasi 2-D; tanpa teks; backprop tidak diperlihatkan | S |
| **Tiktokenizer** | https://tiktokenizer.vercel.app • `dqbd/tiktokenizer` | MIT; commit 2025-04-24 | Token berwarna + ID untuk banyak encoding | Tidak memperlihatkan **pelatihan** BPE; tanpa perbandingan bahasa | S |
| **Embedding Projector** | https://projector.tensorflow.org | Apache-2.0 (bagian TensorBoard) | PCA/t-SNE/UMAP 3D, tetangga terdekat | Tanpa aritmetika analogi, tanpa vektor Indonesia, tanpa embedding kontekstual | S |
| **PAIR AI Explorables** | https://pair.withgoogle.com/explorables/ • `PAIR-code/ai-explorables` | Kode Apache-2.0; commit 2026-03-06 | Esai interaktif pendek per konsep | Daftar judul belum dibuka hari ini | S (lisensi) |
| **Esai interaktif Anthropic** ("On the Biology of a Large Language Model", 2025; "Verbalizable Representations…", 2026) | https://transformer-circuits.pub | Tautkan saja; frontend graph MIT | Attribution graph yang bisa dijelajahi di dalam paper | Butuh latar mech-interp; tidak mengajar dari nol | S (URL dari README terkait) |
| **Kuliah CS336 2026 "executable lecture"** | https://cs336.stanford.edu/lectures/?trace=lecture_01 | Tautkan | Kuliah berupa trace program Python yang bisa dilangkahi | Bukan visual; butuh latar kuat | S |
| **Google ML Crash Course — modul LLM, versi Indonesia** | https://developers.google.com/machine-learning/crash-course/llm/transformers?hl=id | Tautkan | Teks pengantar **berbahasa Indonesia** | Dangkal; tanpa lab | R |
| **Visual Guide** M. Grootendorst (MoE, kuantisasi, Mamba, reasoning) | video MoE terverifikasi `sOPDGQjFcuM` | Lisensi belum dicek → tautkan | Ratusan diagram statis yang konsisten | Statis | R |

**Celah yang harus diisi lab kita** (tidak ada explainer yang melakukannya): (1) tumpukan modern — RoPE, RMSNorm, SwiGLU, GQA, KV-cache, MoE router, MLA; (2) **dinamika training** pada LM nyata (lintas checkpoint, bukan hanya hasil akhir); (3) jembatan explainer → interpretability pada model mungil yang sama (logit lens, patching, fitur SAE); (4) decoding di luar slider (beam, min-p, constrained/structured output); (5) topik pasca-2023: test-time compute, pipeline RAG, loop tool-calling, galat kuantisasi, geometri update LoRA; (6) **pelatihan tokenizer** langkah-demi-langkah; (7) contoh dan antarmuka berbahasa Indonesia.

## 3. Model & data publik kecil untuk lab di browser

Sumber semua baris (kecuali disebut): `https://huggingface.co/api/models/<repo>?blobs=true` + `https://huggingface.co/<repo>/raw/main/config.json`, diakses 2026-12-24. "Param" = `safetensors.total` dari API (bisa memuat buffer mask; lihat catatan). Ukuran = ukuran blob di repo.

### 3a. Checkpoint LLM mungil
| Repo ID | Arsitektur (config) | Param | File kunci → ukuran | Lisensi | K |
|---|---|---|---|---|---|
| `karpathy/tinyllamas` → **stories260K** | Llama-2 style (llama2.c): dim 64, 5 layer, 8 head, **4 KV head (GQA)**, ctx 512, vocab **512** (tokenizer khusus), val loss 1,297 | 260K | `stories260K/stories260K.bin` **1,06 MB**; `tok512.bin` 6,2 kB | **MIT** | S |
| idem → stories15M / 42M / 110M | dim 288/512/768; layer 6/8/12; head 6/8/12; ctx 256/1024/1024; vocab 32000 | 15M/42M/110M | `stories15M.bin` 60,82 MB; `stories42M.bin` 167,02 MB; `stories110M.bin` 438,38 MB | MIT | S (+README llama2.c) |
| `Xenova/llama2.c-stories15M` | ONNX untuk transformers.js; hidden 288, 6L, 6H, MLP 768 | 15.191.712 | `onnx/model_fp16.onnx` 30,54 MB; `model_q4f16.onnx` 21,96 MB; `decoder_model_merged_quantized.onnx` 16,06 MB | **tidak dinyatakan** di card (turunan MIT) | S |
| `roneneldan/TinyStories-1M / 3M / 8M / 28M / 33M`, `-1Layer-21M` | GPT-Neo; vocab 50257; hidden 64/128/256/512/768/1024; layer 8/8/8/8/4/1; window 256 | — (tak ada metadata) | `pytorch_model.bin` 48,58 / 66,71 / 112,41 / 241,55 / 290,85 / 268,82 MB | **TIDAK ADA field lisensi** di metadata repo | S |
| `openai-community/gpt2` | 12L, 12H, 768d, vocab 50257, ctx 1024 | 137.022.720 (= 124.439.808 bobot + buffer mask 12×1024²) | `model.safetensors` 548,11 MB; `Xenova/gpt2`: `decoder_model_merged_quantized.onnx` 128,32 MB | MIT (konversi Xenova: tak dinyatakan) | S |
| `distilbert/distilgpt2` | 6L, 12H, 768d | 88.204.032 (81,9 M bobot + buffer) | `model.safetensors` 352,82 MB | Apache-2.0 | S |
| `EleutherAI/pythia-14m` | GPT-NeoX: 6L, 4H, 128d, MLP 512, vocab 50304, ctx 2048 | 14.067.712 | `model.safetensors` 28,14 MB (fp16) | Apache-2.0 | S |
| `EleutherAI/pythia-70m` (+`-deduped`) | 6L, 8H, 512d, MLP 2048 | 70.426.672 (+ buffer) | `model.safetensors` 166,03 MB; **154 checkpoint training sebagai branch** (`step0`, `step1…512`, `step1000…143000`) | Apache-2.0 | S (README) |
| `HuggingFaceTB/SmolLM2-135M` (+`-Instruct`) | Llama: 30L, 9H, **3 KV head**, 576d, MLP 1536, vocab 49152, ctx 8192, RoPE θ=1e5, tied emb | 134.515.008 | `model.safetensors` 269,06 MB; Instruct: `onnx/model_q4f16.onnx` 117,69 MB, `model_quantized.onnx` 137,15 MB | Apache-2.0 | S |
| `HuggingFaceTB/SmolLM2-360M` | 32L, 15H, 5 KV, 960d, MLP 2560 | 361.821.120 | 723,67 MB | Apache-2.0 | S |
| `Qwen/Qwen3-0.6B` | 28L, 16H, 8 KV, 1024d, MLP 3072, vocab 151.936, ctx 40.960 | 751.632.384 | 1,50 GB; `onnx-community/Qwen3-0.6B-ONNX`: `model_q4f16.onnx` 569,79 MB | Apache-2.0 | S |
| `Qwen/Qwen2.5-0.5B-Instruct` | 24L, 14H, 2 KV, 896d, MLP 4864 | 494.032.768 | 988,10 MB | Apache-2.0 | S |
| `Qwen/Qwen3.5-0.8B` (dibuat 2026-02-28) — Qwen terkecil terbaru | **multimodal** (image-text-to-text); teks: 24L, 8H, 2 KV, 1024d, MLP 3584, vocab 248.320, ctx 262.144 | 873.438.784 | 1,75 GB; `onnx-community/Qwen3.5-0.8B-Text-ONNX`: `model_q4f16.onnx_data` 469,33 MB | Apache-2.0 | S |
| `google/gemma-3-270m` (+`-it`) | 18L, 4H, 1 KV, 640d, MLP 2048, vocab 262.144, ctx 32.768, sliding window 512 (config dari mirror ONNX) | 268.098.176 | 536,22 MB; `onnx-community/gemma-3-270m-it-ONNX`: `model_q4f16.onnx_data` 272,63 MB | **Gemma Terms of Use**; repo asli *gated* | S |
| `google/gemma-4-E2B` (+`-it`; repo 2026-03-02) — Gemma 4 terkecil | any-to-any; teks: 35L, 8H, 1 KV, 1536d, MLP 6144, vocab 262.144, ctx 131.072 | 5.123.178.051 | 10,25 GB (mirror ONNX total 47,67 GB) | **Apache-2.0**, tidak gated | S |
| `ibm-granite/granite-4.0-350m` | 28L, 16H, 4 KV, 1024d, MLP 2048, vocab 100.352 | 352.379.904 | 704,79 MB | Apache-2.0 | S |
| `LiquidAI/LFM2-350M` | 16 blok, 1024d, vocab 65.536 | 354.483.968 | 708,98 MB | `other: lfm1.0` (kustom) | S |
| **`HuggingFaceTB/nanowhale-100m`** (2026-04-24) | **Miniatur arsitektur DeepSeek-V4**: hidden 320, 8L, 8H (1 KV), **MLA** (q_lora_rank 160), **MoE 4 expert + 1 shared, top-2**, Hyper-Connections, MTP; vocab 129.280; ctx 2048 | 110.369.621 (41M embedding + 69M lain) | `model.safetensors` 441,51 MB (fp32) | Apache-2.0 | S (card) |
| `openai/circuit-sparsity` (2025-12-11) | `circuitgpt`: 8L, d_model 2048, vocab 2048 — model berbobot jarang untuk interpretability | 419.124.736 | 1,68 GB | Apache-2.0 | S (README belum terbuka) |
| `karpathy/nanochat-d32` | checkpoint nanochat | — | `model_000650.pt` 7,25 GB — bukan untuk browser | MIT | S |

Catatan: (1) Tidak ada Gemma 4 sub-1B; kelas "270M" tetap Gemma 3 (lisensi lama). (2) `pythia-14m` punya `createdAt` 2026-02-24 (repo dibuat ulang) — cek ketersediaan branch checkpoint sebelum mengandalkannya. (3) Ukuran file TinyStories-1M (48,6 MB) jauh di atas "1M" karena embedding 50257×64 dan buffer mask 2048² per layer (perhitungan kami, bukan pernyataan repo). (4) `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints` (Apache-2.0) ada, tetapi branch `main` hanya berisi README — tata letaknya belum terverifikasi.

### 3b. Model embedding kecil
| Repo ID | Arsitektur | Param | File → ukuran | Lisensi | K |
|---|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` (Inggris) | BERT 6L, 12H, 384d, vocab 30522 | 22.713.728 | 90,87 MB; `Xenova/all-MiniLM-L6-v2`: `onnx/model_quantized.onnx` **22,97 MB** | Apache-2.0 (keduanya) | S |
| `intfloat/multilingual-e5-small` | BERT 12L, 384d, vocab 250.037 | 117.654.272 | 470,64 MB; `Xenova/…`: `model_quantized.onnx` 118,31 MB | MIT (mirror Xenova tak menyatakan) | S |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 12L, 384d | 117.654.272 | 470,64 MB | Apache-2.0 | S |
| `BAAI/bge-small-en-v1.5` | 12L, 384d | 33.360.512 | 133,47 MB | MIT | S |
| `ibm-granite/granite-embedding-97m-multilingual-r2` (2026-04-20) | ModernBERT 12L, 384d, vocab 180.000, ctx 32.768 | 97.441.152 | 194,89 MB; `onnx/model_quint8_avx2.onnx` 98,25 MB | Apache-2.0 | S |
| `google/embeddinggemma-300m` | Gemma3TextModel 24L, 768d, ctx 2048 | 302.863.104 | 1,21 GB; mirror ONNX `model_q4f16.onnx_data` 175,41 MB | Gemma Terms; gated | S |
| `google/embeddinggemma-2` (2026-09-14) | **multimodal** (teks+vision+audio); teks 24L, 512d | 744.371.512 | 1,49 GB; ONNX teks fp16 542,09 MB | **Apache-2.0** | S |
| `Qwen/Qwen3-Embedding-0.6B` | Qwen3 28L, 1024d | 595.776.512 | 1,19 GB | Apache-2.0 | S |
| `minishlab/potion-base-8M` | **static embedding** (model2vec): tabel lookup + rata-rata | 7.559.168 | **30,24 MB** | MIT | S |
| `minishlab/potion-multilingual-128M` | static, multibahasa | 128.090.368 | 512,36 MB | MIT | S |
| `LazarusNLP/all-indo-e5-small-v4` (Indonesia) | BERT 12L, 384d | 117.653.760 | 470,64 MB | **tidak dinyatakan** | S |
| `indobenchmark/indobert-base-p1` | BERT-base, vocab 50.000 | — | 497,81 MB | MIT | S |

### 3c. Word vector klasik
| Aset | Fakta | Lisensi | K |
|---|---|---|---|
| **GloVe** (Stanford) | `glove.6B.zip` 862,18 MB (mirror `stanfordnlp/glove`); `fse/glove-wiki-gigaword-50` = 80,00 MB `.npy`; ada vektor baru **2024** (Dolma 220B token; Wikipedia+Gigaword 11,9B token; vocab 1,2M) | Vektor: **PDDL** (public domain); kode Apache-2.0 | S — https://github.com/stanfordnlp/GloVe |
| **word2vec GoogleNews-300** | `fse/word2vec-google-news-300`: `.npy` 3,60 GB | Card mirror: apache-2.0; halaman asli Google Code tidak terbaca | R |
| **fastText `cc.id.300`** (Indonesia) | CBOW position-weights, dim 300, n-gram karakter 5, window 5, 10 negatif; `cc.id.300.vec.gz` = 1.227.018.698 byte; `facebook/fasttext-id-vectors` `model.bin` 7,24 GB | **CC BY-SA 3.0** | S — https://fasttext.cc/docs/en/crawl-vectors.html |

### 3d. SAE & dataset fitur
| Aset | Fakta | Lisensi | K |
|---|---|---|---|
| `jbloom/GPT2-Small-SAEs-Reformatted` | 1 SAE per hook (`blocks.0…11.hook_resid_pre`, `blocks.11.hook_resid_post`); tiap `sae_weights.safetensors` 151,10 MB; total 1,97 GB | MIT | S |
| `google/gemma-scope-*` (Gemma 2) | `gemma-scope-2b-pt-res`: 321 file, 657 GB; juga `-att`, `-mlp`, `-transcoders`, 9b, 27b | CC-BY-4.0 | S |
| `google/gemma-scope-2-{270m,1b,4b,12b,27b}-{pt,it}` (Gemma 3; 2025-12) | `-270m-pt`: 1.552 file, **1.768,55 GB** (file terbesar `examples.safetensors` 21,55 GB) → wajib unduh selektif | CC-BY-4.0 | S |
| **Qwen-Scope** `Qwen/SAE-Res-Qwen3.5-*`, `…Qwen3-30B-A3B…` (2026-04-27) | TopK SAE (k=100), mis. d_sae 65.536 × d_model 4096, layer 0–31, format `.pt` | `other: qwen` (kustom) | S (card) |
| Ekspor Neuronpedia | Indeks S3 publik: https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/index.html?prefix=v1/ | Lisensi data **tidak dinyatakan** di README/halaman privasi | S (keberadaan) |

### 3e. Dataset & teks untuk demo kecil
| Aset | Fakta | Lisensi | K |
|---|---|---|---|
| `roneneldan/TinyStories` | `TinyStories-train.txt` 1,92 GB; `-valid.txt` 19,45 MB; V2-GPT4 train 2,23 GB / valid 22,50 MB | **CDLA-Sharing-1.0** | S |
| Teks negara Indonesia (UUD 1945, peraturan, pidato kenegaraan, putusan) | Pasal 42 UU 28/2014: tidak ada hak cipta atas peraturan perundang-undangan, pidato kenegaraan/pejabat, putusan pengadilan | Domain publik | S — id.wikisource.org (teks UU) |
| Wikipedia bahasa Indonesia (`wikimedia/wikipedia`, dump 20231101) | — | CC BY-SA 3.0 + GFDL (card) | S |
| Tatoeba (kalimat pendek multi-bahasa) | — | CC BY 2.0 FR; sebagian CC0 | S — https://tatoeba.org/en/downloads |
| `indonlp/NusaX-senti` | 10 bahasa daerah + Indonesia + Inggris, paralel | CC BY-SA 4.0 | S |
| `indonlp/cendol_collection_v1/v2`, `nusaparagraph_*`, `nusatranslation_*` | instruksi & teks bahasa daerah | Apache-2.0 (tag) | S |
| `aisingapore/SEA-PILE-v2` | korpus pretraining SEA | ODC-BY | S |

### 3f. Boleh menyebarkan artefak turunan di dalam kursus?
| Lisensi sumber | Irisan bobot ~1 MB / peta attention / aktivasi / embedding hasil PCA | Atribusi minimum |
|---|---|---|
| MIT, BSD, Apache-2.0 (tinyllamas, GPT-2, distilgpt2, Pythia, SmolLM2, Qwen, Gemma 4, Granite, nanowhale, MiniLM, e5, bge, potion, SAE GPT-2) | **Ya** | Nama model + pemegang hak cipta + teks lisensi di `LICENSES/`; Apache: catat perubahan |
| PDDL (GloVe) | **Ya**, tanpa syarat | Sitasi paper (etika, bukan kewajiban) |
| CC-BY-4.0 (Gemma Scope 1 & 2) | **Ya** | Kredit + tautan lisensi + nyatakan perubahan |
| CC BY-SA 3.0 / 4.0 (fastText `cc.id.300`, Wikipedia, NusaX) | **Ya, tetapi file artefaknya ikut BY-SA** — taruh di folder data terpisah dengan lisensinya sendiri | Kredit + lisensi sama |
| CDLA-Sharing-1.0 (teks TinyStories) | Cuplikan teks = "Publish Data" → harus tetap CDLA-Sharing. Model/statistik hasil olahan = "Results" (§1.11) → bebas selama tidak memuat lebih dari porsi *de minimis* data | Sertakan teks perjanjian bila menyebar data |
| Gemma Terms of Use (Gemma 3 270M/1B, EmbeddingGemma-300m, Sahabat-AI berbasis Gemma) | Boleh dengan syarat §3.1: teruskan pembatasan penggunaan + file `NOTICE`. "Outputs" bukan Model Derivatives, tetapi irisan bobot jelas turunan → **hindari untuk artefak yang dikirim** | Notice wajib |
| Tanpa lisensi (TinyStories-*M, sebagian mirror Xenova/onnx-community, all-indo-e5) | **Jangan disebar**; hanya tautkan / unduh saat runtime | — |
| Kustom (`lfm1.0`, `qwen` untuk Qwen-Scope) dan NC (CC BY-NC-SA: IndoCulture, IndoMMLU versi README) | Jangan dikirim tanpa telaah hukum; NC gugur bila kursus dijual | — |

Tafsir CDLA & Gemma di atas adalah bacaan pramuka atas teks lisensi (cdla.dev/sharing-1-0, ai.google.dev/gemma/terms), bukan nasihat hukum.

### 3g. Runtime JS (fakta registry npm, 2026-12-24)
`@huggingface/transformers` 4.3.2 (2026-10-27, Apache-2.0) • `onnxruntime-web` 1.31.1 (2026-10-26, MIT) • `@mlc-ai/web-llm` 0.2.89 (2026-11-17, Apache-2.0) • `three` 0.188.0 (2026-12-21, MIT) • `umap-js` 1.4.0 (2024-06-05, MIT) • `@tensorflow/tfjs` 4.22.0 (2024-10-21 — **tidak ada rilis sejak itu**). Peringatan (belum diuji hari ini): halaman `file://` umumnya tidak bisa `fetch()` file lokal maupun memuat ES module/wasm lintas file; artefak sebaiknya dikemas sebagai `<script>` klasik yang mengisi variabel global.

## 4. Kurikulum & buku pembanding
_Tidak dilengkapi: pramuka dihentikan atas permintaan user (24 Des 2026). Isinya dialihkan menjadi deliverable riset M00 (butir 6: kurikulum pembanding dan matriks cakupan); lihat spesifikasi modul tersebut di `_swarm/curriculum/`._

## 5. Kanal & seri video per topik

Semua ID di bawah lolos `yt-verify.mjs` pada 2026-12-24 (`ok=true`, playable). Format: `ID` judul (durasi, tanggal terbit). **Tiga video tidak bisa di-embed** (`embeddable=false`): `XfpMkf4rD6E`, `9vM4p9NN0Ts`, `nU2a2lm6vDE` → hanya tautan keluar. Playlist diverifikasi dari judul halaman playlist YouTube.

### 5a. Playlist (S)
| Seri | Playlist | Area |
|---|---|---|
| 3Blue1Brown — "Neural networks" (10 video) | https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi | Fondasi, transformer, attention |
| Andrej Karpathy — "Neural Networks: Zero to Hero" | https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ | Backprop → GPT → tokenizer |
| Stanford CS336 "Language Modeling from Scratch", 2025 (17 video) | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ | Arsitektur, sistem, scaling, data, evaluasi, alignment |
| Stanford CS224N, Spring 2024 (23 video) | https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D | Word vector → transformer → pretraining |
| Stanford CS25 "Transformers United" | https://www.youtube.com/playlist?list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM | Seminar tamu, frontier |
| MIT 6.S191 "Introduction to Deep Learning" (90 video) | https://www.youtube.com/playlist?list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI | Fondasi DL |
| Sebastian Raschka — "Build a Large Language Model (From Scratch)" | https://www.youtube.com/playlist?list=PLTKMiZHVd_2IIEsoJrWACkIxLRdfMlw11 | GPT dari nol, fine-tuning |
| StatQuest — "Neural Networks / Deep Learning" | https://www.youtube.com/playlist?list=PLblh5JKOoLUIxGDQs4LFFD--41Vzf-ME1 | Fondasi, RNN/LSTM, attention |
| Stanford CME295 "Transformers & LLMs", Autumn 2026 | tautan video per kuliah di https://cme295.stanford.edu/syllabus/ | LLM, RL/reasoning, agent, evaluasi, diffusion LLM |
| UC Berkeley CS294/194-196 "Agentic AI", Fall 2025 | rekaman per kuliah di https://rdi.berkeley.edu/agentic-ai/f25 | Agent |

### 5b. Video terverifikasi per area
- **Orientasi & sejarah (M00–M01):** `OFS90-FX6pg` The 35 Year History of ChatGPT — Art of the Problem (26:55, 2023-11-27) · `UZDiGooFs54` The moment we stopped understanding AI [AlexNet] — Welch Labs (17:38, 2024-07-01) · `LPZh9BOjkQs` Large Language Models explained briefly — 3Blue1Brown (7:58, 2024-11-20) · `zjkBMFhNj_g` [1hr Talk] Intro to Large Language Models — Karpathy (59:48, 2023-11-22) · `7xTGNNLPyMI` Deep Dive into LLMs like ChatGPT — Karpathy (3:31:23, 2025-02-05) · `EWvNQjAaOHw` How I use LLMs — Karpathy (2:11:12, 2025-02-27) · `bZQun8Y4L2A` State of GPT — Microsoft Developer (42:40, 2023-05-25) · `rURRYI66E54` AI Language Models & Transformers — Computerphile (20:39, 2019-06-26) · `XfpMkf4rD6E` Stanford CS25 V2: Introduction to Transformers w/ Karpathy (1:11:40, 2023-05-19).
- **Neuron, MLP, backprop (M04–M05):** `aircAruvnKk` But what is a neural network? (18:40, 2017-10-05) · `IHZwWFHWa-w` Gradient descent, how neural networks learn (20:33, 2017-10-16) · `Ilg3gGewQ5U` Backpropagation, intuitively (12:47, 2017-11-03) — ketiganya 3Blue1Brown · `VMj-3S1tku0` building micrograd — Karpathy (2:25:52, 2022-08-16).
- **N-gram LM & tokenisasi (M03, M06):** `PaCmpygFfXo` building makemore — Karpathy (1:57:45, 2022-09-07) · `zduSFxRajkE` Let's build the GPT Tokenizer — Karpathy (2:13:34, 2024-02-20) · `SQ3fZ1sAqXI` CS336 2025 Lecture 1: Overview and Tokenization — Stanford Online (1:18:59, 2025-04-24).
- **Embedding (M07):** `viZrOnJclY0` Word Embedding and Word2Vec — StatQuest (16:11, 2023-03-12).
- **RNN, seq2seq, attention (M08–M10):** `YCzL96nL7j0` LSTM (20:45, 2022-11-06) · `L8HKweZIOmg` Seq2seq Encoder-Decoder (16:50, 2023-05-07) · `PSs6nxngL6k` Attention for Neural Networks (15:50, 2023-06-04) — StatQuest · `OxCpWwDCDFQ` The Attention Mechanism in LLMs (21:01, 2023-07-25) · `UPtG_38Oq8o` The math behind Attention: Keys, Queries, Values (36:16, 2023-08-31) · `qaWMOYf4ri8` What are Transformer Models (44:25, 2023-11-02) — Luis Serrano Academy · `eMlx5fFNoYc` Attention in transformers, step-by-step — 3Blue1Brown (26:09, 2024-04-07).
- **Transformer internals (M10–M13):** `wjZofJX0v4M` Transformers, the tech behind LLMs (27:14, 2024-04-01) · `9-Jl0dxWQs8` How might LLMs store facts (22:42, 2024-08-31) — 3Blue1Brown · `KJtZARuO3JY` Visualizing transformers and attention — Grant Sanderson (57:44, 2024-11-20) · `bCz4OMemCcA` Attention is all you need — model explanation (58:04, 2023-05-28) · `ISNdQcPhsts` Coding a Transformer from scratch (2:59:24, 2023-05-25) — Umar Jamil · `zxQyTK8quyY` Transformer Neural Networks (36:15, 2023-07-23) · `bQ5BoolX9Ag` Decoder-Only Transformers (36:44, 2023-08-27) — StatQuest · `-QH8fRhqFHM` The Narrated Transformer Language Model — Jay Alammar (29:29, 2020-10-26) · `iDulhoQ2pro` Attention Is All You Need — Yannic Kilcher (27:06, 2017-11-28) · `kCc8FmEb1nY` Let's build GPT — Karpathy (1:56:20, 2023-01-17).
- **Posisi & komponen modern (M11, M17, M19):** `1biZfFLPRSY` Positional embeddings in transformers — AI Coffee Break (9:39, 2021-07-12) · `o29P0Kpobz0` Rotary Positional Embeddings (11:17, 2023-08-08) · `80bIUggRJf4` The KV Cache (8:33, 2023-07-21) — Efficient NLP · `Mn_9W1nCFLo` LLaMA explained: KV-Cache, RoPE, RMSNorm, GQA, SwiGLU (1:10:54, 2023-08-24) · `oM4VmoabDAI` Coding LLaMA 2 from scratch (3:04:11, 2023-09-02) — Umar Jamil · `0VLAoVGf_74` How DeepSeek Rewrote the Transformer [MLA] — Welch Labs (18:09, 2025-03-05) · `8Q_tqwpTpVU` Mamba and S4 Explained — Umar Jamil (1:14:29, 2024-01-06).
- **MoE (M18):** `UiX8K-xBUpE` Mistral / Mixtral Explained: Sliding Window Attention, Sparse MoE — Umar Jamil (1:26:21, 2023-12-26) · `sOPDGQjFcuM` A Visual Guide to Mixture of Experts — Maarten Grootendorst (19:44, 2024-11-18).
- **Pretraining & training skala besar (M14–M16):** `l8pRSuU81PU` Let's reproduce GPT-2 (124M) — Karpathy (4:01:26, 2024-06-09) · `9vM4p9NN0Ts` Stanford CS229: Building Large Language Models (1:44:31, 2024-08-27) · `kPGTx4wcm_w` Developing an LLM: Building, Training, Finetuning — Raschka (58:45, 2024-06-06) · `toUSzwR0EV8` Distributed Data Parallel with PyTorch — Umar Jamil (1:12:53, 2023-12-18) · `90mGPxR2GgY` BERT explained — Umar Jamil (54:51, 2023-10-25).
- **Fine-tuning & preference (M20–M22):** `PXWYUTMt-AU` LoRA (26:54, 2023-07-25) · `qGyFrqc34yc` RLHF dengan derivasi + kode (2:15:13, 2024-02-26) · `hvGa5Mba4c8` DPO (48:46, 2024-04-13) — semuanya Umar Jamil.
- **RAG & agent (M27, M30):** `rhZgXNdhWDY` RAG Explained: Embedding, Sentence BERT, Vector DB (HNSW) — Umar Jamil (49:24, 2023-11-26) · `nU2a2lm6vDE` Stanford CME295 Autumn 2026 Lecture 6 — AI Agents (1:40:43, 2026-11-13).
- **Multimodal (M31, M33):** `vAmKB7iPkWw` Coding a Multimodal (Vision) Language Model from scratch (5:46:05, 2024-08-07) · `ZBKpAp_6TGI` Coding Stable Diffusion from scratch (5:03:31, 2023-09-26) — Umar Jamil · `iv-5mZ_9CPY` But how do AI images and videos actually work? — 3Blue1Brown/Welch Labs (37:20, 2025-07-25).
- **Kuantisasi (M34):** `0VdNflU08yA` Quantization explained with PyTorch — Umar Jamil (50:54, 2023-12-11).
- **Interpretability (M37–M38):** `UGO_Ehywuxc` The Dark Matter of AI [Mechanistic Interpretability] — Welch Labs (24:09, 2024-12-23) · `KV5gbOmHbjU` A Walkthrough of A Mathematical Framework for Transformer Circuits — Neel Nanda (2:50:13, 2022-10-13) · `Bj9BD2D3DzA` Tracing the thoughts of a large language model — Anthropic (2:55, 2025-03-27).
- **Safety (M39):** `9eXV64O2Xp8` Alignment faking in large language models — Anthropic (1:30:19, 2024-12-18).

### 5c. Temuan tentang cakupan
- **Belum ada video terverifikasi** untuk: evaluasi LLM (M36), inference engine/serving (M35), tool use/MCP (M29), halusinasi (M28), audio/omni (M32), reasoning model (M23), data (M15). Sumber terdekat: playlist CS336 2025 dan CME295 2026 — research agent modul harus mencari dan memverifikasi sendiri.
- **Bahasa Indonesia:** dua pencarian tidak menemukan satu pun seri video berbahasa Indonesia yang membedah transformer/LLM secara teknis. Yang ada hanya teks: Google ML Crash Course modul LLM (`?hl=id`) dan versi Indonesia kursus Google Cloud di Coursera ("Transformer Models and BERT Model", "Attention Mechanism") — keduanya R. Artinya kursus ini mengisi kekosongan nyata; jangan menjanjikan "video pendamping berbahasa Indonesia" tanpa memproduksinya sendiri.
- Hampir semua video kuat berasal dari 2022–2025; untuk topik 2026 (Gemma 4, Qwen3.5/4, DeepSeek V4, Jacobian lens, diffusion LLM) andalkan paper, model card, dan slide CME295 2026.

## 6. Sumber Indonesia & Asia Tenggara
_Tidak dilengkapi: pramuka dihentikan atas permintaan user (24 Des 2026). Isinya dialihkan menjadi deliverable riset M01 (model regional), M15 (data), M40 (benchmark), M43 (regulasi); lihat spesifikasi modul tersebut di `_swarm/curriculum/`._

## 7. Implikasi untuk kurikulum
_Tidak dilengkapi: pramuka dihentikan atas permintaan user (24 Des 2026). Isinya dialihkan menjadi deliverable riset semua modul (implikasi §1–§3 dan §5 sudah diterapkan perencana ke spesifikasi dan ke `_swarm/MEDIA-PLAN.md` §7–§8); lihat spesifikasi modul tersebut di `_swarm/curriculum/`._

## 8. Belum terverifikasi & sumber yang bertentangan
_Tidak dilengkapi: pramuka dihentikan atas permintaan user (24 Des 2026). Isinya dialihkan menjadi deliverable riset modul pemakai tiap aset; lihat spesifikasi modul tersebut di `_swarm/curriculum/`._

Yang sudah ditandai R atau "belum dicek" di bagian 1–3 dan 5 tetap berlaku sebagai "belum terverifikasi".
