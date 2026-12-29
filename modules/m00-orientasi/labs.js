/* =========================================================================
   M00 · Orientasi, Peta Jalan & Setup — lab interaktif + VAI.m00.selftest
   Sumber data: research/data/R00-orientasi.json (graf konsep, katalog tool viewer, tabel nama model,
   matriks setup, vektor uji), diperbarui builder dengan fakta yang dicek ulang 24 Des 2026
   (makna "E" Gemma 4, konteks dari config.json, resolusi uv --dry-run --python-platform).
   Pengurai nama dan kalkulator memori adalah port dari code/urai_nama_model.py dan code/muat_di_mesinku.py.
   ========================================================================= */
(function () {
  'use strict';

  /* ---------------------------------------------------------------- data (dibangkitkan dari sidecar R00) */
  const NODES = [
    ["llm", "LLM & siklus hidupnya", "M00", "p1", "Model yang memprediksi token berikutnya, dibangun lewat data, pretraining, post-training, lalu disajikan."],
    ["sejarah", "Sejarah 1948-2026", "M01", "p1", "Dari eksperimen Shannon ke model frontier: data, compute, algoritma, dan post-training mendorong lompatan."],
    ["vektor", "Vektor & dot product", "M02", "p1", "Daftar angka dengan arah; dot product mengukur keselarasan dua vektor."],
    ["matriks", "Matriks & transformasi", "M02", "p1", "Matriks memetakan vektor ke vektor; perkalian matriks adalah operasi utama LLM."],
    ["probabilitas", "Probabilitas bersyarat", "M03", "p1", "Peluang token berikutnya diberi konteks; chain rule menyusun peluang kalimat."],
    ["entropi", "Entropy & perplexity", "M03", "p1", "Cross-entropy dan perplexity mengukur seberapa terkejut model oleh teks."],
    ["softmax", "Softmax & temperature", "M03", "p1", "Mengubah skor bebas menjadi distribusi peluang; temperature mengatur ketajamannya."],
    ["ngram", "Language model n-gram", "M03", "p1", "Memprediksi token dari frekuensi n-1 token sebelumnya; baseline klasik."],
    ["neuron", "Neuron & fully connected layer", "M04", "p1", "y = Wx + b lalu aktivasi; hampir semua parameter LLM berada di matriks seperti W."],
    ["mlp", "MLP", "M04", "p1", "Tumpukan layer linear dan aktivasi yang bisa mendekati fungsi rumit."],
    ["backprop", "Backpropagation & autograd", "M05", "p1", "Chain rule pada graf komputasi menghitung gradien semua bobot."],
    ["optimizer", "Optimizer (SGD-AdamW)", "M05", "p1", "Aturan memperbarui bobot dari gradien; learning rate dan schedule."],
    ["token", "Tokenisasi BPE", "M06", "p2", "Teks dipecah menjadi subword ber-ID; menentukan biaya dan panjang konteks."],
    ["embedding", "Word embedding", "M07", "p2", "Setiap token dipetakan ke vektor; kedekatan vektor mencerminkan kemiripan makna."],
    ["rnn", "RNN, LSTM & GRU", "M08", "p2", "Memproses urutan langkah demi langkah dengan state tersembunyi."],
    ["seq2seq", "Seq2seq", "M09", "p2", "Encoder meringkas kalimat, decoder menghasilkan kalimat lain."],
    ["attention-awal", "Attention pertama", "M09", "p2", "Decoder menimbang seluruh keadaan encoder alih-alih satu vektor ringkasan."],
    ["self-attention", "Self-attention & multi-head", "M10", "p3", "Setiap token mencampur informasi dari token lain lewat Q, K, V."],
    ["posisi", "Posisi & RoPE", "M11", "p3", "Menyuntikkan urutan ke attention yang aslinya buta urutan."],
    ["residual", "Residual stream & normalisasi", "M12", "p3", "Jalur utama informasi yang ditambah tiap sublayer, dijaga skalanya oleh RMSNorm/LayerNorm."],
    ["ffn", "FFN / SwiGLU", "M12", "p3", "MLP per token di dalam blok; menyimpan banyak pengetahuan."],
    ["blok", "Blok Transformer", "M12", "p3", "Norm, attention, residual, norm, FFN, residual; diulang L kali."],
    ["gpt", "GPT dari nol", "M13", "p3", "Tumpukan blok decoder-only, training next-token, dan sampling."],
    ["pretraining", "Paradigma pretraining", "M14", "p4", "Causal, masked, denoising; mengapa decoder-only menang."],
    ["data", "Data untuk LLM", "M15", "p4", "Kurasi, deduplikasi, filter kualitas, data sintetis, lisensi."],
    ["skala", "Training skala & scaling laws", "M16", "p4", "Memori, presisi, paralelisme, FLOPs, dan hukum skala."],
    ["kv-cache", "KV cache, GQA, MLA, FlashAttention", "M17", "p4", "Teknik membuat attention penuh terjangkau saat inferensi dan training."],
    ["attention-jarang", "Attention sejuta token", "M18", "p4", "Sparse, linear, dan compressed attention untuk konteks 1 juta token."],
    ["moe", "Mixture of Experts", "M19", "p4", "Router memilih sebagian expert per token: parameter total besar, parameter aktif kecil."],
    ["bedah-config", "Bedah config.json", "M20", "p4", "Membaca konfigurasi resmi dan menghitung parameter sampai cocok."],
    ["arsitektur-alternatif", "SSM, diffusion LM & loop", "M21", "p4", "Alternatif Transformer autoregresif dan statusnya."],
    ["sft", "Instruction tuning & chat", "M22", "p5", "Base model menjadi asisten lewat contoh percakapan dan template chat."],
    ["lora", "LoRA & PEFT", "M23", "p5", "Melatih adapter low-rank kecil alih-alih semua bobot."],
    ["preferensi-rl", "RLHF, DPO & GRPO", "M24", "p5", "Belajar dari preferensi dan reward terverifikasi."],
    ["reasoning", "Reasoning & test-time compute", "M25", "p5", "Model dilatih berpikir panjang; effort sebagai sumber daya."],
    ["decoding", "Decoding & structured output", "M26", "p6", "Dari logit ke teks: greedy, top-p, constrained decoding."],
    ["konteks", "Prompting & context engineering", "M27", "p6", "Mengisi context window dengan benar dan hemat."],
    ["embedding-kalimat", "Embedding modern & vector search", "M28", "p6", "Vektor kalimat/dokumen dan pencarian tetangga terdekat."],
    ["rag", "RAG", "M29", "p6", "Mengambil dokumen relevan lalu menjawab dengan sitasi."],
    ["halusinasi", "Halusinasi & kalibrasi", "M30", "p6", "Mengapa model mengarang dan cara menekannya."],
    ["tool-use", "Tool use & MCP", "M31", "p6", "Model memanggil fungsi dan layanan lewat skema terstruktur."],
    ["agent", "Agent", "M32", "p6", "Loop amati-pikir-bertindak dengan memori dan tool."],
    ["harness", "Harness engineering", "M33", "p6", "Orkestrasi, sandbox, checkpoint untuk tugas berjam-jam."],
    ["vlm", "Vision-language model", "M34", "p7", "Gambar menjadi token yang masuk ke LLM."],
    ["audio-omni", "Audio & model omni", "M35", "p7", "Suara menjadi token; percakapan real-time."],
    ["generasi-multimodal", "Generasi gambar & video", "M36", "p7", "LLM menghasilkan gambar/video lewat token atau kepala diffusion."],
    ["world-model", "World model & VLA", "M37", "p7", "Memprediksi keadaan dunia dan aksi robot."],
    ["kuantisasi", "Kuantisasi & distilasi", "M38", "p8", "Bobot berpresisi rendah dan model kecil yang muat di perangkat."],
    ["serving", "Inference & serving", "M39", "p8", "Batching, KV cache berhalaman, latensi, biaya."],
    ["evaluasi", "Evaluasi", "M40", "p9", "Benchmark, statistik, juri model, evaluasi sendiri."],
    ["interpretability", "Interpretability: lens, patching, SAE", "M41", "p9", "Membuka isi model: residual stream, sirkuit, fitur."],
    ["safety", "Safety & regulasi", "M43", "p9", "Risiko, pengaman berlapis, regulasi."],
    ["frontier", "Bedah model frontier & ekonomi", "M44", "p9", "Mengapa model terdepan kuat, dan berapa biayanya."],
  ];
  const EDGES = "llm>sejarah vektor>matriks vektor>softmax probabilitas>softmax probabilitas>entropi probabilitas>ngram entropi>ngram matriks>neuron neuron>mlp mlp>backprop backprop>optimizer ngram>token token>embedding vektor>embedding optimizer>embedding embedding>rnn backprop>rnn rnn>seq2seq seq2seq>attention-awal softmax>attention-awal attention-awal>self-attention matriks>self-attention self-attention>posisi self-attention>blok posisi>blok residual>blok ffn>blok mlp>ffn optimizer>residual blok>gpt token>gpt entropi>gpt gpt>pretraining pretraining>data token>data data>skala gpt>skala gpt>kv-cache kv-cache>attention-jarang skala>moe ffn>moe attention-jarang>bedah-config moe>bedah-config attention-jarang>arsitektur-alternatif rnn>arsitektur-alternatif pretraining>sft sft>lora sft>preferensi-rl preferensi-rl>reasoning gpt>decoding softmax>decoding sft>konteks decoding>konteks embedding>embedding-kalimat pretraining>embedding-kalimat konteks>rag embedding-kalimat>rag rag>halusinasi decoding>halusinasi konteks>tool-use decoding>tool-use tool-use>agent reasoning>agent agent>harness konteks>harness self-attention>vlm pretraining>vlm sft>vlm vlm>audio-omni vlm>generasi-multimodal decoding>generasi-multimodal vlm>world-model decoding>world-model gpt>kuantisasi kv-cache>kuantisasi kuantisasi>serving kv-cache>serving decoding>serving entropi>evaluasi sft>evaluasi decoding>evaluasi blok>interpretability gpt>interpretability preferensi-rl>safety halusinasi>safety agent>safety moe>frontier bedah-config>frontier reasoning>frontier evaluasi>frontier serving>frontier".split(" ").map((s) => s.split(">"));
  const TOOLS = [
    { id: "netron", nama: "Netron", tampil: "graf operator model, shape tensor, atribut node; klik node untuk melihat nilai bobot", masukan: "berkas model (ONNX, safetensors, PyTorch, TFLite, dll.; GGUF eksperimental menurut README)", lisensi: "MIT", rilis: "9.4.1", tglRilis: "2026-12-18", aktivitas: "2026-12-23", status: "aktif", offline: "ya: aplikasi desktop atau `pip install netron` (server lokal); versi web netron.app memproses berkas di browser", offlinePenuh: true, url: "https://github.com/lutzroeder/netron", modul: ["M04","M20"], q: ["fc","graf"] },
    { id: "model-explorer", nama: "Model Explorer (Google AI Edge)", tampil: "graf hierarkis yang bisa dilipat untuk model besar, overlay data per node", masukan: "TFLite, TF, JAX, PyTorch ExportedProgram", lisensi: "Apache-2.0", rilis: "0.2.0", tglRilis: "2026-12-09", aktivitas: "2026-12-11", status: "aktif", offline: "ya (server lokal)", offlinePenuh: true, url: "https://github.com/google-ai-edge/model-explorer", modul: ["M04","M20"], q: ["fc","graf"] },
    { id: "torchinfo", nama: "torchinfo", tampil: "tabel teks: layer, shape keluaran, jumlah parameter, mult-adds", masukan: "nn.Module + ukuran input", lisensi: "MIT", rilis: "1.8.0", tglRilis: "2023-05-14", aktivitas: "2026-11-26", status: "terawat", offline: "ya", offlinePenuh: true, url: "https://github.com/TylerYep/torchinfo", modul: ["M04","M12"], q: ["fc","graf"] },
    { id: "torchview", nama: "torchview", tampil: "graf forward pass (Graphviz) dengan kedalaman modul bersarang", masukan: "nn.Module + input", lisensi: "MIT", rilis: "0.2.7", tglRilis: "2025-04-22", aktivitas: "2026-02-26", status: "terawat", offline: "ya (butuh Graphviz terpasang)", offlinePenuh: true, url: "https://github.com/mert-kurttutan/torchview", modul: ["M04","M12"], q: ["graf"] },
    { id: "torchlens", nama: "TorchLens", tampil: "mengekstrak semua aktivasi antara + graf komputasi model PyTorch apa pun", masukan: "nn.Module + input", lisensi: "Apache-2.0", rilis: "3.0.3", tglRilis: "2026-11-09", aktivitas: "2026-12-23", status: "aktif", offline: "ya", offlinePenuh: true, url: "https://github.com/johnmarktaylor91/torchlens", modul: ["M04","M41"], q: ["aktivasi","fc"] },
    { id: "treescope", nama: "Treescope", tampil: "pretty-printer HTML interaktif; tensor/matriks bobot ditampilkan sebagai heatmap di notebook", masukan: "objek Python, array NumPy/PyTorch/JAX", lisensi: "Apache-2.0", rilis: "0.1.11", tglRilis: "2026-11-10", aktivitas: "2026-11-10", status: "aktif", offline: "ya (HTML mandiri)", offlinePenuh: true, url: "https://github.com/google-deepmind/treescope", modul: ["M04"], q: ["fc"] },
    { id: "tensorboard", nama: "TensorBoard", tampil: "kurva scalar, histogram bobot dan gradien per langkah, graf, Embedding Projector", masukan: "event log; TSV vektor + metadata", lisensi: "Apache-2.0", rilis: "2.22.0", tglRilis: "2026-12-03", aktivitas: "2026-12-16", status: "aktif", offline: "ya (server lokal)", offlinePenuh: true, url: "https://github.com/tensorflow/tensorboard", modul: ["M05","M07","M16"], q: ["fc","embedding"] },
    { id: "bertviz", nama: "BertViz", tampil: "head view, model view (semua layer x head), neuron view", masukan: "model Hugging Face + teks, di notebook", lisensi: "Apache-2.0", rilis: "1.4.1", tglRilis: "2025-06-01", aktivitas: "2026-01-08", status: "terawat", offline: "notebook lokal", offlinePenuh: true, url: "https://github.com/jessevig/bertviz", modul: ["M10"], q: ["attention"] },
    { id: "circuitsvis", nama: "CircuitsVis", tampil: "komponen visual pola attention, pewarnaan token, logit", masukan: "tensor aktivasi", lisensi: "MIT", rilis: "1.43.3", tglRilis: "2024-12-18", aktivitas: "2026-04-30", status: "terawat", offline: "notebook lokal", offlinePenuh: true, url: "https://github.com/TransformerLensOrg/CircuitsVis", modul: ["M10","M41"], q: ["attention"] },
    { id: "captum", nama: "Captum", tampil: "atribusi: Integrated Gradients, saliency, atribusi layer/neuron, atribusi LLM berbasis perturbasi", masukan: "model PyTorch", lisensi: "BSD-3-Clause", rilis: "0.9.0", tglRilis: "2026-04-17", aktivitas: "2026-12-10", status: "aktif", offline: "ya", offlinePenuh: true, url: "https://github.com/pytorch/captum", modul: ["M41"], q: ["atribusi"] },
    { id: "inseq", nama: "Inseq", tampil: "atribusi fitur untuk model generatif (saliency, IG, attention, contrastive)", masukan: "model Hugging Face + prompt", lisensi: "Apache-2.0", rilis: "0.7.1", tglRilis: "2026-03-06", aktivitas: "2026-11-30", status: "aktif", offline: "ya", offlinePenuh: true, url: "https://github.com/inseq-team/inseq", modul: ["M41"], q: ["atribusi","attention"] },
    { id: "lit", nama: "LIT (Learning Interpretability Tool)", tampil: "UI web: salience, attention, projector embedding, counterfactual", masukan: "wrapper model + dataset", lisensi: "Apache-2.0", rilis: "1.3.1", tglRilis: "2024-12-20", aktivitas: "2026-12-18", status: "terawat", offline: "ya (server lokal)", offlinePenuh: true, url: "https://github.com/PAIR-code/lit", modul: ["M41"], q: ["atribusi","embedding","attention"] },
    { id: "transformerlens", nama: "TransformerLens", tampil: "hook ke semua aktivasi (residual stream, pola attention, neuron MLP), cache, activation patching", masukan: "model yang didukung + prompt", lisensi: "MIT", rilis: "4.5.0", tglRilis: "2026-12-06", aktivitas: "2026-12-15", status: "aktif", offline: "ya setelah bobot diunduh", offlinePenuh: true, url: "https://github.com/TransformerLensOrg/TransformerLens", modul: ["M41"], q: ["aktivasi","attention","fitur"] },
    { id: "nnsight", nama: "nnsight", tampil: "tracing dan intervensi pada model PyTorch apa pun; eksekusi jarak jauh lewat NDIF", masukan: "model Hugging Face; API key untuk eksekusi jarak jauh", lisensi: "MIT", rilis: "0.8.4", tglRilis: "2026-11-23", aktivitas: "2026-11-23", status: "aktif", offline: "lokal ya; NDIF butuh internet", offlinePenuh: true, url: "https://github.com/ndif-team/nnsight", modul: ["M41"], q: ["aktivasi"] },
    { id: "saelens", nama: "SAELens", tampil: "melatih dan memuat sparse autoencoder; registry SAE publik", masukan: "model + SAE", lisensi: "MIT", rilis: "6.59.1", tglRilis: "2026-12-22", aktivitas: "2026-12-22", status: "aktif", offline: "ya setelah unduh", offlinePenuh: true, url: "https://github.com/decoderesearch/SAELens", modul: ["M42"], q: ["fitur"] },
    { id: "neuronpedia", nama: "Neuronpedia", tampil: "platform: dasbor fitur, pencarian, steering, penampil attribution graph, API", masukan: "browser (atau self-host)", lisensi: "Apache-2.0", rilis: "1.2.1 (PyPI; rilis GitHub v2.27.14)", tglRilis: "2026-08-08", aktivitas: "2026-12-24", status: "aktif", offline: "situs butuh internet; self-host mungkin tetapi berat", offlinePenuh: false, url: "https://github.com/hijohnnylin/neuronpedia", modul: ["M42"], q: ["fitur"] },
    { id: "circuit-tracer", nama: "circuit-tracer", tampil: "menghitung attribution graph berbasis transcoder + server visualisasi lokal; intervensi fitur", masukan: "model open-weight + transcoder", lisensi: "MIT", rilis: "0.5.5", tglRilis: "2026-11-25", aktivitas: "2026-11-25", status: "aktif", offline: "ya; model besar butuh GPU", offlinePenuh: true, url: "https://github.com/decoderesearch/circuit-tracer", modul: ["M42"], q: ["fitur"] },
    { id: "embedding-atlas", nama: "Embedding Atlas (Apple)", tampil: "scatter jutaan titik + label klaster otomatis, pencarian, cross-filter; widget notebook", masukan: "tabel embedding / teks", lisensi: "MIT", rilis: "0.28.0", tglRilis: "2026-12-17", aktivitas: "2026-12-16", status: "aktif", offline: "ya", offlinePenuh: true, url: "https://github.com/apple/embedding-atlas", modul: ["M07","M28"], q: ["embedding"] },
  ];
  const TERBUKA = [
    { org: "DeepSeek", repo: "deepseek-ai/DeepSeek-V4-Pro-0813", total: "1,6T", aktif: "49B", hf: 1650.5, arsitektur: "MoE", konteks: "1M", lisensi: "MIT", dibuat: "2026-08-13", url: "https://arxiv.org/abs/2606.19348" },
    { org: "DeepSeek", repo: "deepseek-ai/DeepSeek-V4-Flash-0731", total: "284B", aktif: "13B", hf: 304.2, arsitektur: "MoE", konteks: "1M", lisensi: "MIT", dibuat: "2026-07-31", url: "https://arxiv.org/abs/2606.19348" },
    { org: "DeepSeek", repo: "deepseek-ai/DeepSeek-V4.1-Flash-1214", total: "tidak disebut di nama/card yang dibaca", aktif: "-", hf: 763.2, arsitektur: "MoE (belum dicek ulang)", konteks: "-", lisensi: "MIT (tag HF)", dibuat: "2026-12-12", url: "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214" },
    { org: "Moonshot AI", repo: "moonshotai/Kimi-K3.1-Pro", total: "2,8T (laporan K3)", aktif: "104B (laporan K3)", hf: 2780.1, arsitektur: "MoE, visi native", konteks: "1M (laporan K3)", lisensi: "lisensi khusus kimi-k3.1-pro", dibuat: "2026-11-02", url: "https://arxiv.org/abs/2607.24653" },
    { org: "Alibaba Qwen", repo: "Qwen/Qwen4-35B-A3B", total: "35B (nama)", aktif: "3B (nama)", hf: 56.8, arsitektur: "MoE + hibrida linear attention & sparse attention", konteks: "1.048.576 (max_position_embeddings di config)", lisensi: "Apache-2.0", dibuat: "2026-12-03", url: "https://huggingface.co/Qwen/Qwen4-35B-A3B" },
    { org: "Alibaba Qwen", repo: "Qwen/Qwen3.8-2.4T-A95B", total: "2,4T (nama)", aktif: "95B (nama)", hf: 2446.2, arsitektur: "MoE", konteks: "262.144 (max_position_embeddings di config)", lisensi: "lisensi khusus qwen3.8-max", dibuat: "2026-08-08", url: "https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B" },
    { org: "Alibaba Qwen", repo: "Qwen/Qwen3.8-27B", total: "27B (nama)", aktif: "dense", hf: 27.8, arsitektur: "dense", konteks: "-", lisensi: "Apache-2.0", dibuat: "2026-08-05", url: "https://huggingface.co/Qwen/Qwen3.8-27B" },
    { org: "Z.ai", repo: "zai-org/GLM-5.4", total: "-", aktif: "-", hf: 754, arsitektur: "MoE (belum dicek ulang)", konteks: "-", lisensi: "other (lisensi sendiri)", dibuat: "2026-12-01", url: "https://huggingface.co/zai-org/GLM-5.4" },
    { org: "Google", repo: "google/gemma-4-31B-it", total: "31B", aktif: "dense", hf: 31.3, arsitektur: "dense", konteks: "262.144 (max_position_embeddings di config)", lisensi: "Apache-2.0", dibuat: "2026-03-11", url: "https://huggingface.co/google/gemma-4-31B-it" },
    { org: "Google", repo: "google/gemma-4-26B-A4B-it", total: "26B", aktif: "4B", hf: 25.8, arsitektur: "MoE", konteks: "-", lisensi: "Apache-2.0", dibuat: "2026-03-11", url: "https://huggingface.co/google/gemma-4-26B-A4B-it" },
    { org: "Google", repo: "google/gemma-4-E4B-it", total: "4,5B efektif (8B dengan embedding)", aktif: "-", hf: 8, arsitektur: "dense, audio native", konteks: "-", lisensi: "Apache-2.0", dibuat: "2026-03-02", url: "https://huggingface.co/google/gemma-4-E4B-it" },
    { org: "OpenAI", repo: "openai/gpt-oss-120b", total: "117B", aktif: "5,1B", hf: 116.8, arsitektur: "MoE", konteks: "131.072 (max_position_embeddings di config)", lisensi: "Apache-2.0", dibuat: "2025-08-04", url: "https://huggingface.co/openai/gpt-oss-120b" },
    { org: "OpenAI", repo: "openai/gpt-oss-20b", total: "21B", aktif: "3,6B", hf: 20.9, arsitektur: "MoE", konteks: "-", lisensi: "Apache-2.0", dibuat: "2025-08-04", url: "https://huggingface.co/openai/gpt-oss-20b" },
    { org: "Mistral", repo: "mistralai/Mistral-Large-4-1T-A52B", total: "1T", aktif: "49B per token (52B termasuk embedding dan layer keluaran)", hf: null, arsitektur: "MoE multimodal", konteks: "1.048.576 (max_position_embeddings di config)", lisensi: "other (lisensi Mistral sendiri; nama persisnya belum dicek ulang)", dibuat: "2026-09-30", url: "https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B" },
    { org: "Meta", repo: "meta-llama/Llama-4-Maverick-17B-128E", total: "tidak di nama (HF: 401,6B)", aktif: "17B (nama)", hf: 401.6, arsitektur: "MoE, 128 expert (nama)", konteks: "-", lisensi: "lisensi Meta sendiri (tag HF: other); gerbang persetujuan manual", dibuat: "2025-04-02", url: "https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E" },
  ];

  /* ---------------------------------------------------------------- pembantu umum */
  const CUR = window.VAI_CURRICULUM || { modules: [], tracks: [], parts: [] };
  const MODS = new Map(CUR.modules.map((m) => [m.code, m]));
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 });
  const nfd = (v, d) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];
  const tgl = (iso) => { const m = /(\d{4})-(\d{2})-(\d{2})/.exec(String(iso || '')); return m ? `${+m[3]} ${MON[+m[2] - 1]} ${m[1]}` : (iso || '—'); };
  const modHref = (code, anchor) => { const m = MODS.get(code); return m ? `../${m.folder}/index.html${anchor ? '#' + anchor : ''}` : null; };
  const modA = (code, anchor) => { const h = modHref(code, anchor); return h ? `<a href="${h}">${code}</a>` : esc(code); };
  const segVal = (seg) => (seg ? seg.dataset.value || (seg.querySelector('button.on') || {}).dataset?.value : null);
  const setSeg = (seg, val) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === val; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = val; };
  const css = (n) => VAI.css(n);
  const trackShort = (t) => (t ? t.title.split(/[:(]/)[0].trim() : '');

  /* =====================================================================
     HERO — 47 modul dalam 9 bagian; jalur belajar menyala bergantian (dihitung dari curriculum.js)
     ===================================================================== */
  VAI.lab('hero-peta', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('aria-label', 'Peta 47 modul: tiap kotak satu modul, kolom = bagian kursus; modul jalur yang aktif menyala');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const tracks = CUR.tracks, parts = CUR.parts;
    let k = tracks.findIndex((t) => t.id === 'inti'); if (k < 0) k = 0;
    let w = 300, h = 300, vis = false, timer = 0;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.width = w + 'px'; cv.style.height = h + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const rr = (x, y, ww, hh, r) => { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + ww, y, x + ww, y + hh, r); ctx.arcTo(x + ww, y + hh, x, y + hh, r); ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + ww, y, r); ctx.closePath(); };
    const draw = () => {
      const t = tracks[k]; if (!t) return;
      const on = new Set(t.modules), ink = css('--ink'), ink2 = css('--ink-2'), mut = css('--muted'), acc = css('--accent'), line = css('--line-2'), p3 = css('--panel-3'), mono = css('--font-mono') || 'monospace', ui = css('--font-ui') || 'system-ui';
      const mins = t.modules.reduce((s, id) => s + ((CUR.modules.find((m) => m.id === id) || {}).minutes || 0), 0);
      ctx.clearRect(0, 0, w, h);
      const pad = 14, narrow = w < 380;
      ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
      ctx.fillStyle = mut; ctx.font = `600 11px ${ui}`; ctx.fillText('JALUR BELAJAR · klik untuk berganti', pad, pad + 10);
      ctx.fillStyle = acc; ctx.font = `750 ${narrow ? 16 : 19}px ${ui}`; ctx.fillText(trackShort(t), pad, pad + 34);
      ctx.fillStyle = ink2; ctx.font = `600 ${narrow ? 12 : 13}px ${mono}`;
      ctx.fillText(`${t.modules.length} modul · ${nf(mins, 0)} menit ≈ ${nf(mins / 60, 1)} jam`, pad, pad + 54);
      const top = pad + 72, bottom = h - 34, cols = parts.length, colW = (w - 2 * pad) / cols, rows = 8;
      const sq = Math.max(10, Math.min(colW - 6, (bottom - top) / rows - 5)), gap = Math.max(3, Math.min(6, ((bottom - top) - rows * sq) / rows));
      parts.forEach((p, i) => {
        const mods = CUR.modules.filter((m) => m.part === p.id), x = pad + i * colW + (colW - sq) / 2;
        mods.forEach((m, j) => {
          const y = top + j * (sq + gap), lit = on.has(m.id);
          rr(x, y, sq, sq, 4); ctx.fillStyle = lit ? acc : p3; ctx.globalAlpha = lit ? 0.9 : 0.85; ctx.fill(); ctx.globalAlpha = 1;
          if (!lit) { ctx.strokeStyle = line; ctx.lineWidth = 1; rr(x + 0.5, y + 0.5, sq - 1, sq - 1, 4); ctx.stroke(); }
          if (sq >= 17) { ctx.fillStyle = lit ? css('--on-accent') : mut; ctx.font = `700 ${Math.min(12, sq * 0.44)}px ${mono}`; ctx.textAlign = 'center'; ctx.fillText(m.code.slice(1), x + sq / 2, y + sq / 2 + 4); ctx.textAlign = 'left'; }
        });
        ctx.fillStyle = mut; ctx.font = `700 ${narrow ? 10 : 11.5}px ${mono}`; ctx.textAlign = 'center'; ctx.fillText(p.n, pad + i * colW + colW / 2, h - 14); ctx.textAlign = 'left';
      });
      ctx.fillStyle = ink; ctx.globalAlpha = 0.0; ctx.globalAlpha = 1;
    };
    const next = () => { k = (k + 1) % tracks.length; draw(); };
    const loop = () => { clearTimeout(timer); if (!vis || reduce) return; timer = setTimeout(() => { next(); loop(); }, 2800); };
    size(); draw();
    cv.addEventListener('click', () => { next(); loop(); });
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; if (vis) loop(); else clearTimeout(timer); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     GAMBAR 0.3 — penanda "kamu di sini" dan sakelar angka GPT-2 (figur interaktif, bukan lab)
     ===================================================================== */
  VAI.lab('fig-anatomi', (el) => {
    const seg = el.querySelector('[data-c=sorot]'), g2 = el.querySelector('[data-c=gpt2]');
    const apply = () => {
      const ids = new Set(String(segVal(seg) || '').split(/\s+/).filter(Boolean));
      el.classList.toggle('focus', ids.size > 0);
      el.querySelectorAll('[data-seg]').forEach((g) => g.classList.toggle('on', ids.has(g.dataset.seg)));
      el.classList.toggle('show-gpt2', !!(g2 && g2.checked));
    };
    seg.addEventListener('change', apply);
    if (g2) g2.addEventListener('change', apply);
    apply();
  });

  /* =====================================================================
     LAB 1 — Peta Konsep Kursus (3D): graf prasyarat 53 konsep, jalur, leluhur
     ===================================================================== */
  const GRAF = (() => {
    const nodes = NODES.map(([id, label, modul, kelompok, ringkasan]) => ({ id, label, modul, kelompok, ringkasan }));
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const out = new Map(nodes.map((n) => [n.id, []])), inn = new Map(nodes.map((n) => [n.id, []]));
    EDGES.forEach(([a, b]) => { out.get(a).push(b); inn.get(b).push(a); });
    const deg = new Map(nodes.map((n) => [n.id, inn.get(n.id).length])), depth = new Map(nodes.map((n) => [n.id, 0]));
    const q = nodes.filter((n) => deg.get(n.id) === 0).map((n) => n.id), order = [];
    while (q.length) {           // urutan topologis Kahn; kedalaman = jalur terpanjang dari akar
      const u = q.shift(); order.push(u);
      for (const v of out.get(u)) { depth.set(v, Math.max(depth.get(v), depth.get(u) + 1)); deg.set(v, deg.get(v) - 1); if (deg.get(v) === 0) q.push(v); }
    }
    const walk = (x, nb) => { const s = new Set(), st = [x]; while (st.length) for (const p of nb.get(st.pop())) if (!s.has(p)) { s.add(p); st.push(p); } return s; };
    const trackNodes = (tid) => {
      const t = CUR.tracks.find((tr) => tr.id === tid), mods = new Set((t ? t.modules : []).map((m) => m.toUpperCase()));
      return new Set(nodes.filter((n) => tid === 'full' || mods.has(n.modul)).map((n) => n.id));
    };
    return { nodes, byId, out, inn, depth, order, dag: order.length === nodes.length, anc: (x) => walk(x, inn), desc: (x) => walk(x, out), trackNodes };
  })();
  const PART_COLOR = { p1: '--cyan', p2: '--yellow', p3: '--violet', p4: '--accent', p5: '--green', p6: '--orange', p7: '--red', p8: '--muted', p9: '--ink-2' };
  const mulberry32 = (a) => () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const layoutGraf = () => {
    const rnd = mulberry32(0), R = 4.4, DY = 0.46, buckets = new Map(), pos = new Map();
    GRAF.nodes.forEach((n) => { const key = n.kelompok + '|' + GRAF.depth.get(n.id); if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push(n.id); });
    GRAF.nodes.forEach((n) => {
      const gi = +n.kelompok.slice(1) - 1, a = (2 * Math.PI * gi) / 9, b = buckets.get(n.kelompok + '|' + GRAF.depth.get(n.id));
      const off = (b.indexOf(n.id) - (b.length - 1) / 2) * 1.0, jx = (rnd() - 0.5) * 0.2, jz = (rnd() - 0.5) * 0.2;
      pos.set(n.id, [R * Math.cos(a) - Math.sin(a) * off + jx, GRAF.depth.get(n.id) * DY, R * Math.sin(a) + Math.cos(a) * off + jz]);
    });
    return pos;
  };
  const partName = (pid) => { const p = CUR.parts.find((x) => x.id === pid); return p ? `Bagian ${p.n}` : pid; };

  VAI.lab('lab-peta-konsep-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const MILESTONE = new Set(['vektor', 'token', 'self-attention', 'gpt', 'moe', 'sft', 'rag', 'agent', 'vlm', 'serving', 'frontier']);
    let track = 'full', sel = 'rag', mode = 'leluhur';
    const v = V3.create(host, { height: 480, grid: { size: 10, div: 10, y: -0.4 }, camera: [9, 6, 9], help: 'Seret: putar · Scroll: zoom · Klik simpul: ringkasan' });
    const pos = layoutGraf(), meshes = new Map(), labels = new Map(), lines = [];
    if (v) {
      GRAF.nodes.forEach((n) => {
        const p = pos.get(n.id);
        const m = v.sphere({ r: 0.15, pos: p, color: PART_COLOR[n.kelompok], tip: `<b>${esc(n.label)}</b>${n.modul} · ${partName(n.kelompok)} · kedalaman ${GRAF.depth.get(n.id)}`, onClick: () => select(n.id) });
        m.material.transparent = true;
        meshes.set(n.id, m);
        labels.set(n.id, v.label(n.label, [p[0], p[1] + 0.3, p[2]], { cls: 'small' }));
      });
      EDGES.forEach(([a, b]) => lines.push({ a, b, obj: v.line([pos.get(a), pos.get(b)], { color: '--muted', opacity: 0.5 }) }));
      v.fit(null, 0.8, [0.82, 0.3, 0.52]);
    } else {
      const fb = r('fallback'); fb.style.display = '';
      fb.innerHTML = '<p class="small muted">Daftar teks pengganti graf 3D: konsep per bagian dan prasyarat langsungnya.</p>' + CUR.parts.map((p) => `<h5>Bagian ${p.n} · ${esc(p.title)}</h5><ul>${GRAF.nodes.filter((n) => n.kelompok === p.id).map((n) => `<li>${esc(n.label)} (${n.modul})${GRAF.inn.get(n.id).length ? ' ← ' + GRAF.inn.get(n.id).map((x) => esc(GRAF.byId.get(x).label)).join(', ') : ''}</li>`).join('')}</ul>`).join('');
    }
    const chipList = (ids) => (ids.length ? `<div class="m00-nodes">${ids.map((x) => `<button type="button" data-node="${x}">${esc(GRAF.byId.get(x).label)}</button>`).join('')}</div>` : '<p class="small muted" style="margin:2px 0">tidak ada</p>');
    const apply = () => {
      const lit = mode === 'leluhur' ? new Set([...GRAF.anc(sel), sel]) : GRAF.trackNodes(track);
      const litEdges = EDGES.filter(([a, b]) => lit.has(a) && lit.has(b)).length;
      if (v) {
        const wide = host.clientWidth >= 560, accent = css('--accent');
        meshes.forEach((m, id) => { const on = lit.has(id); m.material.opacity = on ? 1 : 0.22; m.material.depthWrite = on; m.scale.setScalar(id === sel ? 1.9 : 1); });
        lines.forEach((L) => { const on = lit.has(L.a) && lit.has(L.b); L.obj.material.opacity = on ? 0.85 : 0.05; L.obj.material.color.copy(v.col(on && mode === 'leluhur' ? '--accent' : '--muted')); });
        labels.forEach((lb, id) => { lb.visible = id === sel || (wide && lit.has(id) && MILESTONE.has(id)); lb.el.style.borderColor = id === sel ? accent : ''; lb.el.style.fontWeight = id === sel ? '700' : ''; });
      }
      const n = GRAF.byId.get(sel), an = GRAF.anc(sel), de = GRAF.desc(sel);
      const extra = { interpretability: ' (juga M42)', frontier: ' (juga M45 dan M46)', llm: ' (modul ini)' }[sel] || '';
      r('info').innerHTML = `<h4>${esc(n.label)}</h4><p class="small muted" style="margin:0 0 6px">${modA(n.modul)}${extra} · ${partName(n.kelompok)} · kedalaman ${GRAF.depth.get(sel)}</p><p style="margin:0 0 8px">${esc(n.ringkasan)}</p><p class="small" style="margin:0"><b>Prasyarat langsung</b></p>${chipList(GRAF.inn.get(sel))}<p class="small" style="margin:6px 0 0"><b>Lanjutan langsung</b></p>${chipList(GRAF.out.get(sel))}<p class="small" style="margin:8px 0 0">Berdiri di atas <b>${an.size}</b> dari ${GRAF.nodes.length - 1} konsep lain; <b>${de.size}</b> konsep bertumpu padanya.</p>`;
      const tr = CUR.tracks.find((t) => t.id === track), mins = tr ? tr.modules.reduce((s, id) => s + ((CUR.modules.find((m) => m.id === id) || {}).minutes || 0), 0) : 0;
      let dmax = 0; lit.forEach((id) => { dmax = Math.max(dmax, GRAF.depth.get(id)); });
      r('out').innerHTML = stat(`${lit.size}/${GRAF.nodes.length}`, mode === 'leluhur' ? 'simpul menyala (leluhur + terpilih)' : 'simpul menyala di jalur', 'acc') + stat(`${litEdges}/${EDGES.length}`, 'garis menyala') + stat(an.size, `leluhur "${n.label.split(/[ (]/)[0]}"`, 'cyan') + (tr ? stat(`${tr.modules.length} · ${nf(mins / 60, 1)} jam`, `modul jalur ${trackShort(tr)}`) : '') + stat(dmax, 'kedalaman maks yang menyala');
      c('leluhur').textContent = mode === 'leluhur' ? 'Tampilkan jalur saja' : 'Tampilkan leluhur simpul terpilih';
    };
    const select = (id) => { if (!GRAF.byId.has(id)) return; sel = id; apply(); };
    r('info').addEventListener('click', (e) => { const b = e.target.closest('[data-node]'); if (b) select(b.dataset.node); });
    c('jalur').addEventListener('change', () => { track = c('jalur').value; mode = 'jalur'; apply(); });
    c('leluhur').addEventListener('click', () => { mode = mode === 'leluhur' ? 'jalur' : 'leluhur'; apply(); });
    c('home').addEventListener('click', () => { if (v) v.reset(); });
    c('cari').addEventListener('input', VAI.debounce(() => {
      const qv = c('cari').value.trim().toLowerCase(); if (!qv) return;
      const hit = GRAF.nodes.find((n) => n.id === qv) || GRAF.nodes.find((n) => n.id.startsWith(qv) || n.label.toLowerCase().startsWith(qv)) || GRAF.nodes.find((n) => n.id.includes(qv) || n.label.toLowerCase().includes(qv));
      if (hit) select(hit.id);
    }, 200));
    window.addEventListener('vai:theme', () => setTimeout(apply, 0));
    if (v) new ResizeObserver(VAI.debounce(apply, 120)).observe(host);
    apply();
  });

  /* =====================================================================
     LAB 2 — Ingin Melihat Apa? Peta Tool Viewer (2D)
     ===================================================================== */
  const QS = [
    { id: 'fc', label: 'Isi fully connected layer (matriks bobot W, bias b)', short: 'FC', wide: 'FC layer', modul: [['M04', 's-melihat-layer']] },
    { id: 'attention', label: 'Pola attention per head', short: 'attn', wide: 'attention', modul: [['M10', 's-membaca-peta']] },
    { id: 'aktivasi', label: 'Aktivasi tiap layer', short: 'aktiv', wide: 'aktivasi', modul: [['M04', 's-melihat-layer'], ['M41', 's-tool-interp']] },
    { id: 'fitur', label: 'Fitur dan sirkuit (SAE, attribution graph)', short: 'fitur', wide: 'fitur', modul: [['M42', 's-tool-fitur']] },
    { id: 'embedding', label: 'Ruang embedding', short: 'emb', wide: 'embedding', modul: [['M07', 's-visualisasi'], ['M28', 's-model-embedding']] },
    { id: 'graf', label: 'Graf seluruh model (arsitektur)', short: 'graf', wide: 'graf', modul: [['M04', 's-melihat-layer'], ['M20', 's-objek-bedah']] },
    { id: 'atribusi', label: 'Atribusi: token masukan mana yang mendorong keluaran', short: 'atrib', wide: 'atribusi', modul: [['M41', 's-tool-interp']] },
  ];
  const ROW_ORDER = ['netron', 'model-explorer', 'torchinfo', 'torchview', 'treescope', 'tensorboard', 'bertviz', 'circuitsvis', 'captum', 'inseq', 'lit', 'torchlens', 'transformerlens', 'nnsight', 'saelens', 'neuronpedia', 'circuit-tracer', 'embedding-atlas'];
  const GAPS = [
    ['hubungan angka bobot → geometri → fungsi pada satu fully connected layer', [['M04', 'lab-fc-anatomi']]],
    ['dekomposisi QK/OV dan pola attention modern (RoPE, GQA, jendela geser) pada model nyata', [['M10', 's-membaca-peta'], ['M17', 'lab-gqa-3d']]],
    ['penampil 3D arsitektur modern: RMSNorm, RoPE, GQA, SwiGLU, router MoE, KV cache', [['M12', 'lab-menara-llm-3d'], ['M19', 'lab-router-3d'], ['M20', 'lab-penampil-config-3d']]],
    ['dinamika training lintas checkpoint pada language model nyata', [['M16', 'lab-menonton-belajar']]],
    ['jembatan explainer → interpretability pada model kecil yang sama', [['M13', 's-telusur'], ['M41', 's-logit-lens'], ['M42', 's-tool-fitur']]],
  ];
  const modNum = (code) => +String(code).slice(1);
  const shortName = (nama) => nama.replace(/\s*\(.*\)\s*$/, '');
  const filterTools = (q, o = {}) => {
    let res = TOOLS.filter((t) => t.q.includes(q));
    if (o.offline) res = res.filter((t) => t.offlinePenuh);
    if (o.aktif) res = res.filter((t) => t.status === 'aktif');
    return res.sort((a, b) => (a.status === 'aktif' ? 0 : 1) - (b.status === 'aktif' ? 0 : 1) || Math.min(...a.modul.map(modNum)) - Math.min(...b.modul.map(modNum)) || a.nama.localeCompare(b.nama, 'id'));
  };
  const statusBadge = (s) => (s === 'aktif' ? '<span class="badge green">aktif</span>' : s === 'terawat' ? '<span class="badge yellow">terawat · rilis jarang</span>' : '<span class="badge dashed">tidak aktif</span>');

  VAI.lab('lab-peta-tool-viewer', (el) => {
    const { c, r } = kit(el); let st = null;
    r('gap').innerHTML = `<h5>Celah: yang tidak ditunjukkan satu pun dari 18 tool</h5><ol>${GAPS.map(([t, ms]) => `<li>${esc(t)} (${ms.map(([m, a]) => modA(m, a)).join(', ')})</li>`).join('')}</ol>`;
    const H = (narrow) => (narrow ? 36 : 32) + ROW_ORDER.length * 19 + (narrow ? 66 : 34);
    const plot = Plot.mount(r('grid'), ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 520, lw = narrow ? 98 : 140, top = narrow ? 36 : 32, rh = 19, cols = QS.length + 1, cw = (w - lw - 6) / cols;
      const gx = lw + QS.length * cw;
      ctx.save(); ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.07; ctx.fillRect(gx, top - 4, cw, ROW_ORDER.length * rh + 4); ctx.globalAlpha = 0.22; ctx.strokeStyle = theme.accent; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.rect(gx, top - 4, cw, ROW_ORDER.length * rh + 4); ctx.clip();
      for (let d = -ROW_ORDER.length * rh; d < cw + ROW_ORDER.length * rh; d += 9) { ctx.moveTo(gx + d, top - 4); ctx.lineTo(gx + d + ROW_ORDER.length * rh, top - 4 + ROW_ORDER.length * rh); }
      ctx.stroke(); ctx.restore();
      QS.forEach((q, j) => {
        const x0 = lw + j * cw;
        if (q.id === st.q) { ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.14; ctx.fillRect(x0, 2, cw, top - 2 + ROW_ORDER.length * rh); ctx.globalAlpha = 1; }
        Plot.text(ctx, narrow ? q.short : q.wide, x0 + cw / 2, top - 12, { theme, align: 'center', size: narrow ? 10.5 : 11.5, weight: q.id === st.q ? 750 : 500, color: q.id === st.q ? theme.ink : theme.ink2 });
      });
      Plot.text(ctx, 'celah', gx + cw / 2, top - 12, { theme, align: 'center', size: narrow ? 10.5 : 11.5, weight: 700, color: theme.accent });
      ROW_ORDER.forEach((id, i) => {
        const t = TOOLS.find((x) => x.id === id), y = top + i * rh, keep = st.keep.has(id), hit = st.hit.has(id);
        if (i % 2 === 0) { ctx.fillStyle = theme.panel2; ctx.globalAlpha = 0.6; ctx.fillRect(0, y, gx, rh); ctx.globalAlpha = 1; }
        ctx.globalAlpha = keep ? 1 : 0.3;
        Plot.text(ctx, Plot.fitText(ctx, [shortName(t.nama), shortName(t.nama).slice(0, 12) + '…'], lw - 10, { theme, size: 11.5 }), lw - 8, y + rh / 2 + 4, { theme, align: 'right', size: 11.5, weight: hit ? 700 : 500, color: hit ? theme.ink : theme.ink2 });
        QS.forEach((q, j) => { if (t.q.includes(q.id)) Plot.dot(ctx, lw + j * cw + cw / 2, y + rh / 2, hit && q.id === st.q ? 6 : 4.5, t.status === 'aktif' ? theme.green : theme.yellow, hit && q.id === st.q ? theme.ink : null); });
        ctx.globalAlpha = 1;
      });
      const ly = top + ROW_ORDER.length * rh + 20;
      Plot.legendWrap(ctx, [{ label: 'aktif', color: theme.green, mark: 'dot' }, { label: 'terawat, rilis jarang', color: theme.yellow, mark: 'dot' }, { label: 'celah = bobot → geometri → fungsi (tak ada tool)', color: theme.accent }], 4, ly, w - 8, theme);
    }, { height: H(false) });
    const compute = () => {
      const q = segVal(c('q')) || 'fc', o = { offline: c('offline').checked, aktif: c('aktif').checked };
      const res = filterTools(q, o), qd = QS.find((x) => x.id === q);
      st = { q, hit: new Set(res.map((t) => t.id)), keep: new Set(TOOLS.filter((t) => (!o.offline || t.offlinePenuh) && (!o.aktif || t.status === 'aktif')).map((t) => t.id)) };
      plot.setHeight(H(plot.w < 520));
      r('cards').innerHTML = res.length ? res.map((t) => `<div class="m00-tool"><h5>${esc(shortName(t.nama))} ${statusBadge(t.status)}</h5><p>${esc(t.tampil)}</p><div class="meta"><span class="badge">${esc(t.lisensi)}</span><span class="badge ${t.offlinePenuh ? 'cyan' : 'dashed'}">${t.offlinePenuh ? 'bisa offline' : 'butuh internet'}</span>${t.modul.map((m) => `<span class="badge">${modA(m)}</span>`).join('')}</div><p class="small">Masukan: ${esc(t.masukan)}<br>Offline: ${esc(t.offline)}<br>Rilis terakhir ${esc(t.rilis)} (${tgl(t.tglRilis)}) · aktivitas ${tgl(t.aktivitas)}</p><a class="small" href="${esc(t.url)}" target="_blank" rel="noopener">repositori ↗</a></div>`).join('') : '<p class="muted">Tidak ada tool yang memenuhi; longgarkan filter.</p>';
      r('ajar').innerHTML = `<h4>${esc(qd.label)}</h4><p class="small" style="margin:0">Diajarkan di ${qd.modul.map(([m, a]) => modA(m, a)).join(', ')}. Matriks menyorot kolom pertanyaan ini; baris redup tersaring oleh sakelar.</p>`;
      const lis = {}; res.forEach((t) => { lis[t.lisensi] = (lis[t.lisensi] || 0) + 1; });
      r('out').innerHTML = stat(res.length, 'tool menjawab', 'acc') + stat(`${res.filter((t) => t.status === 'aktif').length} / ${res.filter((t) => t.status !== 'aktif').length}`, 'aktif / terawat') + stat(Object.entries(lis).map(([k, n]) => `${k.replace('-Clause', '')} ${n}`).join(' · ') || '–', 'lisensi') + stat('0 dari 18', 'menjawab "bobot → geometri → fungsi"', 'bad');
      plot.redraw();
    };
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     LAB 3 — Pembaca Nama Model (2D): pengurai berbasis aturan + tabel bersumber
     ===================================================================== */
  const TIERS = {
    astra: ['OpenAI', 'flagship'], sol: ['OpenAI', 'menengah'], terra: ['OpenAI', 'cepat'], luna: ['OpenAI', 'terhemat'],
    mythos: ['Anthropic', 'flagship terbatas'], fable: ['Anthropic', 'flagship umum'], opus: ['Anthropic', 'besar'], sonnet: ['Anthropic', 'menengah'], haiku: ['Anthropic', 'kecil'],
    carbon: ['Google', 'flagship'], neon: ['Google', 'frontier cepat'], helium: ['Google', 'volume tinggi'], hydrogen: ['Google', 'volume tinggi (digantikan Helium)'],
    pro: [null, 'besar'], flash: [null, 'cepat/murah'], max: [null, 'terbesar'], large: [null, 'besar'], small: [null, 'kecil'], mini: [null, 'kecil'], nano: [null, 'sangat kecil'], maverick: [null, 'besar'], scout: [null, 'kecil'],
  };
  const FAMS = [['gpt-oss', 'OpenAI', true], ['gpt', 'OpenAI', false], ['claude', 'Anthropic', false], ['gemini', 'Google', false], ['gemma', 'Google', true], ['deepseek', 'DeepSeek', true], ['qwen', 'Alibaba Qwen', true], ['kimi', 'Moonshot AI', true], ['glm', 'Z.ai', true], ['mistral', 'Mistral', true], ['llama', 'Meta', true], ['minimax', 'MiniMax', true]];
  const VARIAN = ['it', 'instruct', 'base', 'chat', 'thinking', 'fp8', 'gguf'];
  /** Port persis parse() di code/urai_nama_model.py, plus peran per token untuk chip. */
  const analyzeName = (name) => {
    const raw = String(name == null ? '' : name).trim(), low = raw.toLowerCase().replace(/_/g, '-').replace(/ /g, '-');
    const r = { masukan: raw, vendor: null, keluarga: null, generasi: null, tier: null, posisi_tier: null, total: null, aktif: null, efektif: null, expert: null, varian: null, snapshot: null, open_weight: null };
    const fam = FAMS.find(([f]) => low.startsWith(f));
    if (!fam) return { r, chips: raw.split(/[-_\s]+/).filter(Boolean).map((t) => ({ t, role: 'tak dikenal', rule: 'keluarga tidak ada di daftar' })) };
    r.keluarga = fam[0]; r.vendor = fam[1]; r.open_weight = fam[2];
    const rawToks = raw.slice(fam[0].length).replace(/^[-_\s]+/, '').split(/[-_\s]+/).filter(Boolean), toks = rawToks.map((t) => t.toLowerCase()), role = toks.map(() => null);
    if (fam[0] === 'claude' && toks.length >= 2) {
      const nums = toks.map((t, i) => (/^\d+$/.test(t) ? i : -1)).filter((i) => i >= 0);
      if (nums.length) { r.generasi = nums.slice(0, 2).map((i) => toks[i]).join('.'); nums.slice(0, 2).forEach((i) => { role[i] = ['generasi', 'claude: angka a-b di ID = generasi a.b']; }); }
      else { const m = /^(\d+(?:\.\d+)?)/.exec(toks[toks.length - 1]); if (m) { r.generasi = m[1]; role[toks.length - 1] = ['generasi', 'claude: angka di akhir = generasi']; } }
    }
    toks.forEach((t, i) => {
      if (TIERS[t] && !r.tier) { r.tier = t[0].toUpperCase() + t.slice(1); r.posisi_tier = TIERS[t][1]; role[i] = ['tier', 'kamus kata tier']; }
      else if (/^a(\d+(\.\d+)?)b$/.test(t)) { r.aktif = t.slice(1, -1).toUpperCase() + 'B'; role[i] = ['aktif', '/^a(\\d+)b$/ → parameter aktif']; }
      else if (/^e(\d+(\.\d+)?)b$/.test(t)) { r.efektif = t.slice(1, -1) + 'B'; role[i] = ['efektif', '/^e(\\d+)b$/ → efektif, bukan total']; }
      else if (/^(\d+(\.\d+)?)([bt])$/.test(t)) {
        const val = t.slice(0, -1) + t.slice(-1).toUpperCase();
        if (fam[0] === 'llama') { r.aktif = val; role[i] = ['aktif', 'konvensi Llama 4: angka = aktif']; } else { r.total = val; role[i] = ['total', '/^(\\d+)[bt]$/ → total']; }
      }
      else if (/^(\d+)e$/.test(t)) { r.expert = parseInt(t, 10); role[i] = ['expert', '/^(\\d+)e$/ → jumlah expert']; }
      else if (VARIAN.includes(t)) { r.varian = t; role[i] = ['varian', 'kamus varian (it, instruct, …)']; }
      else if (/^\d{4}$/.test(t) && fam[0] === 'deepseek') { r.snapshot = 'MMDD=' + t; role[i] = ['snapshot', 'deepseek: 4 angka = snapshot MMDD']; }
      else if (/^(v|k)?\d+(\.\d+)?$/.test(t) && r.generasi === null) { r.generasi = /^[vk]/.test(t) ? t.toUpperCase() : t; role[i] = ['generasi', '/^(v|k)?\\d+(\\.\\d+)?$/ → generasi']; }
    });
    const pola = { qwen: /^qwen(\d+(?:\.\d+)?)/, gpt: /^gpt-?(\d+(?:\.\d+)?)/, gemma: /^gemma-?(\d+)/ };
    if (pola[fam[0]] && r.generasi === null) { const m = pola[fam[0]].exec(low); r.generasi = m ? m[1] : null; }
    if (fam[0] === 'deepseek' && r.generasi === null) { const m = /v(\d+(?:\.\d+)?)/.exec(low); r.generasi = m ? 'V' + m[1] : null; }
    if (fam[0] === 'gpt-oss' && toks.length) { const m = /^(\d+)b$/.exec(toks[0]); r.total = m ? m[1] + 'B (dibulatkan di nama)' : null; if (m) role[0] = ['total', 'gpt-oss: ukuran dibulatkan di nama']; }
    if (fam[0] === 'gemini' && r.generasi === null && r.tier) r.generasi = '(tidak ada di ID; lihat tabel: lineup Gemini 4)';
    const chips = [{ t: raw.slice(0, fam[0].length), role: 'keluarga', rule: 'awalan terpanjang di daftar keluarga' }].concat(rawToks.map((t, i) => ({ t, role: role[i] ? role[i][0] : 'tak terbaca', rule: role[i] ? role[i][1] : 'tidak cocok aturan mana pun' })));
    return { r, chips };
  };
  const TUTUP = [
    { vendor: 'OpenAI', nama: 'GPT-6.3 Astra', id: 'gpt-6.3-astra', tier: 'Astra', posisi: 'flagship', rilis: '2026-12-11', konteks: '1.050.000 token', output: '128.000 token', cutoff: '18 Mei 2026', harga: '8 / 40', url: 'https://developers.openai.com/api/docs/models/gpt-6.3-astra' },
    { vendor: 'OpenAI', nama: 'GPT-6.2 Sol', id: 'gpt-6.2-sol', tier: 'Sol', posisi: 'menengah: keseimbangan kecerdasan dan biaya', rilis: '2026-11-17', konteks: '1.050.000 token', output: '128.000 token', cutoff: '1 Jun 2026', harga: '2 / 10', url: 'https://developers.openai.com/api/docs/models/gpt-6.2-sol' },
    { vendor: 'OpenAI', nama: 'GPT-6.1 Terra', id: 'gpt-6.1-terra', tier: 'Terra', posisi: 'cepat dan efisien', rilis: '2026-10-26', konteks: '1.050.000 token', output: '128.000 token', cutoff: '1 Jun 2026', harga: '1 / 5', url: 'https://developers.openai.com/api/docs/models/gpt-6.1-terra' },
    { vendor: 'OpenAI', nama: 'GPT-6 Luna', id: 'gpt-6-luna', tier: 'Luna', posisi: 'terhemat: "our most efficient model for focused, high-volume tasks"', rilis: '2026-09-22', konteks: '1.050.000 token', output: '128.000 token', cutoff: '18 Mei 2026', harga: '0,10 / 0,50', url: 'https://developers.openai.com/api/docs/models/gpt-6-luna' },
    { vendor: 'Anthropic', nama: 'Claude Fable 5.2', id: 'claude-fable-5-2', tier: 'Fable', posisi: 'flagship umum', rilis: '2026-11-09', konteks: '1M token', output: '128K token', cutoff: 'Jun 2026', harga: '8 / 40', url: 'https://platform.claude.com/docs/en/models/overview' },
    { vendor: 'Anthropic', nama: 'Claude Mythos 5.2', id: 'claude-mythos-5-2', tier: 'Mythos', posisi: 'kemampuan sama dengan Fable 5.2, khusus organisasi terverifikasi', rilis: '2026-11-09', konteks: 'sama dengan Fable 5.2', output: 'sama dengan Fable 5.2', cutoff: '—', harga: '8 / 40 (akses terbatas)', url: 'https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2' },
    { vendor: 'Anthropic', nama: 'Claude Opus 5.6', id: 'claude-opus-5-6', tier: 'Opus', posisi: 'besar (agentic coding jangka panjang)', rilis: '2026-12-21', konteks: '1M token', output: '128K token', cutoff: 'Okt 2026', harga: '4 / 20', url: 'https://platform.claude.com/docs/en/models/overview' },
    { vendor: 'Anthropic', nama: 'Claude Sonnet 5.6', id: 'claude-sonnet-5-6', tier: 'Sonnet', posisi: 'menengah (kecepatan + kecerdasan)', rilis: '2026-12-21', konteks: '1M token', output: '128K token', cutoff: 'Okt 2026', harga: '2 / 10', url: 'https://platform.claude.com/docs/en/models/overview' },
    { vendor: 'Anthropic', nama: 'Claude Haiku 5.5', id: 'claude-haiku-5-5', tier: 'Haiku', posisi: 'kecil (klasifikasi, ekstraksi, routing)', rilis: '2026-10-07', konteks: '1M token', output: '128K token', cutoff: 'Jun 2026', harga: 'mulai 0,10 / 0,50', url: 'https://platform.claude.com/docs/en/models/overview' },
    { vendor: 'Google', nama: 'Gemini Carbon', id: 'gemini-4-carbon', tier: 'Carbon', posisi: 'flagship (penalaran terkuat)', rilis: '2026-11-10 (GA)', konteks: '1M token', output: 'belum dicek ulang', cutoff: 'Mar 2026 (model card)', harga: '4 / 20', url: 'https://ai.google.dev/gemini-api/docs/models' },
    { vendor: 'Google', nama: 'Gemini Neon', id: 'gemini-4-neon', tier: 'Neon', posisi: 'frontier cepat', rilis: '2026-11-18 (GA)', konteks: 'belum dicek ulang', output: 'belum dicek ulang', cutoff: '—', harga: '3 / 15', url: 'https://ai.google.dev/gemini-api/docs/models' },
    { vendor: 'Google', nama: 'Gemini Helium', id: 'gemini-helium', tier: 'Helium', posisi: 'volume tinggi; penerus gemini-4-hydrogen', rilis: '2026-12-18 (GA)', konteks: 'belum dicek ulang', output: 'belum dicek ulang', cutoff: '—', harga: '1,50 / 7,50', url: 'https://ai.google.dev/gemini-api/docs/models' },
  ];
  const LADDER = {
    OpenAI: { urut: ['Astra', 'Sol', 'Terra', 'Luna'], catatan: 'Lineup 24 Des 2026. Di generasi 5.6, GPT-5.6 Sol masih berlabel "flagship"; tier hanya bermakna relatif.' },
    Anthropic: { urut: ['Fable', 'Opus', 'Sonnet', 'Haiku'], catatan: 'Mythos 5.2 berkemampuan sama dengan Fable 5.2 untuk organisasi terverifikasi. Anthropic menyarankan Opus 5.6 sebagai titik awal.' },
    Google: { urut: ['Carbon', 'Neon', 'Helium'], catatan: 'gemini-helium menggantikan gemini-4-hydrogen; gemini-4-argon deprecated dan dialihkan ke Carbon.' },
  };
  const NAMES = ['GPT-6 Luna', 'gpt-6.3-astra', 'claude-opus-5-6', 'Claude Haiku 5.5', 'gemini-4-carbon', 'gemini-helium', 'DeepSeek-V4-Pro-0813', 'DeepSeek-V4.1-Flash-1214', 'Qwen4-35B-A3B', 'Qwen3.8-2.4T-A95B', 'Mistral-Large-4-1T-A52B', 'gemma-4-26B-A4B-it', 'gemma-4-E4B-it', 'gpt-oss-120b', 'Llama-4-Maverick-17B-128E', 'Kimi-K3.1-Pro', 'GLM-5.4', 'Phi-4'];
  const normName = (s) => String(s || '').trim().toLowerCase().replace(/[_ ]+/g, '-');
  /** Cari baris tabel: id/repo persis, lalu (Claude) titik → tanda hubung, lalu keluarga + tier. */
  const lookupName = (name, r) => {
    const s = normName(name);
    let row = TUTUP.find((x) => x.id === s) || (r.keluarga === 'claude' ? TUTUP.find((x) => x.id === s.replace(/\./g, '-')) : null);
    if (row) return { jenis: 'tertutup', row };
    const open = TERBUKA.find((x) => x.repo.toLowerCase().endsWith('/' + s) || x.repo.toLowerCase() === s);
    if (open) return { jenis: 'terbuka', row: open };
    if (r.keluarga && !r.open_weight && r.tier) { row = TUTUP.find((x) => x.tier === r.tier && (!r.generasi || /lineup/.test(r.generasi) || x.nama.includes(r.generasi))); if (row) return { jenis: 'tertutup', row, perkiraan: true }; }
    return null;
  };
  const sizeB = (s) => { const m = /^(\d+(?:\.\d+)?)([BT])/.exec(String(s || '')); return m ? parseFloat(m[1]) * (m[2] === 'T' ? 1000 : 1) : null; };
  /** Peringatan bila |param_HF − total_nama| / total_nama > 0,15 (aturan R00 §7.3). */
  const nameVsFile = (r, row) => { const t = sizeB(r.total); if (!row || row.hf == null || t == null) return null; return (row.hf - t) / t; };
  const ROLE_COLOR = { keluarga: '--cyan', generasi: '--violet', tier: '--accent', total: '--green', aktif: '--green', efektif: '--green', expert: '--yellow', varian: '--muted', snapshot: '--yellow', 'tak terbaca': '--red', 'tak dikenal': '--red' };

  VAI.lab('lab-pembaca-nama-model', (el) => {
    const { c, r } = kit(el); let st = null;
    c('contoh').innerHTML = '<option value="">— pilih contoh —</option>' + NAMES.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
    const plot = Plot.mount(r('chips'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const rules = c('aturan').checked, padX = 14, gap = 10, chipH = 36, lineH = chipH + (rules ? 46 : 28), maxW = w - 20;
      Plot.text(ctx, 'nama dibaca sebagai:', 10, 18, { theme, size: 12, weight: 650, color: theme.ink2 });
      let x = 10, y = 30; const out = [];
      st.chips.forEach((ch) => {
        ctx.font = `650 17px ${theme.mono}`; const tw = ctx.measureText(ch.t).width;
        ctx.font = `500 11px ${theme.font}`; const lw2 = ctx.measureText(ch.role).width;
        let rw = 0; if (rules) { ctx.font = `500 10.5px ${theme.mono}`; rw = Math.min(maxW, ctx.measureText(ch.rule).width); }
        const cw = Math.min(maxW, Math.max(tw + 2 * padX, lw2 + 8, rules ? rw + 8 : 0));
        if (x + cw > maxW + 10 && x > 10) { x = 10; y += lineH; }
        out.push({ ch, x, y, cw }); x += cw + gap;
      });
      const need = y + lineH + 6; if (Math.abs(need - h) > 2) { requestAnimationFrame(() => plot.setHeight(need)); }
      out.forEach(({ ch, x: cx, y: cy, cw }) => {
        const col = VAI.css(ROLE_COLOR[ch.role] || '--muted'), dashed = ['aktif', 'efektif', 'tak terbaca', 'tak dikenal'].includes(ch.role);
        Plot.rrect(ctx, cx, cy, cw, chipH, 7); ctx.fillStyle = col; ctx.globalAlpha = 0.16; ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = col; ctx.lineWidth = 1.6; if (dashed) ctx.setLineDash([5, 3]); Plot.rrect(ctx, cx + 0.5, cy + 0.5, cw - 1, chipH - 1, 7); ctx.stroke(); ctx.setLineDash([]);
        Plot.text(ctx, ch.t, cx + cw / 2, cy + 24, { theme, align: 'center', size: 17, weight: 650, mono: true, color: theme.ink });
        Plot.text(ctx, ch.role, cx + cw / 2, cy + chipH + 16, { theme, align: 'center', size: 11.5, weight: 650, color: col });
        if (rules) Plot.text(ctx, Plot.fitText(ctx, [ch.rule, ch.rule.slice(0, 28) + '…'], cw, { theme, size: 10.5, mono: true }), cx + cw / 2, cy + chipH + 33, { theme, align: 'center', size: 10.5, mono: true, color: theme.muted });
      });
    }, { height: 110 });
    const row2 = (k, v, cls) => `<tr><td>${k}</td><td${cls ? ` class="${cls}"` : ''}>${v}</td></tr>`;
    const compute = () => {
      const name = c('nama').value, { r: p, chips } = analyzeName(name), hit = p.keluarga ? lookupName(name, p) : null;
      st = { chips };
      plot.redraw();
      let html = '', ukuran = '', cek = null;
      if (!p.keluarga) {
        html = `<h4>Tidak ada di tabel</h4><p class="small" style="margin:0">Keluarga "${esc(name)}" tidak termasuk 12 keluarga yang dikenal pengurai. Lab tidak menebak vendor, ukuran, atau tier; cari model card resminya.</p>`;
        ukuran = 'tidak diketahui';
      } else if (hit && hit.jenis === 'tertutup') {
        const x = hit.row;
        html = `<h4>${esc(x.nama)} <span class="badge">model tertutup</span>${hit.perkiraan ? ' <span class="badge yellow">dicocokkan lewat tier</span>' : ''}</h4><table class="m00-facts">${row2('Vendor · ID API', `${esc(x.vendor)} · <code>${esc(x.id)}</code>`)}${row2('Tier · posisi', `${esc(x.tier)} · ${esc(x.posisi)}`)}${row2('Rilis', tgl(x.rilis) + (/GA/.test(x.rilis) ? ' (GA)' : ''))}${row2('Konteks · output maks', `${esc(x.konteks)} · ${esc(x.output)}`)}${row2('Knowledge cutoff', esc(x.cutoff))}${row2('Harga (USD / 1 jt token)', esc(x.harga) + ' (input / output)')}${row2('Parameter total · aktif', 'tidak dipublikasikan vendor', 'na')}${row2('Arsitektur', 'tidak dipublikasikan vendor', 'na')}</table><p class="small muted" style="margin:6px 0 0">Sumber: <a href="${esc(x.url)}" target="_blank" rel="noopener">dokumentasi resmi ${esc(x.vendor)}</a> · dibaca 24 Des 2026.</p>`;
        ukuran = 'tidak dipublikasikan';
      } else if (hit && hit.jenis === 'terbuka') {
        const x = hit.row; cek = nameVsFile(p, x);
        const warn = cek != null && Math.abs(cek) > 0.15 ? `<div class="m00-warn"><b>Angka nama ≠ angka berkas:</b> nama menyebut ${esc(p.total)}, metadata safetensors ${nf(x.hf, 1)} miliar (selisih ${nf(Math.abs(cek) * 100, 0)}%). Baca model card untuk tahu sebabnya.</div>` : '';
        html = `<h4>${esc(x.repo)} <span class="badge cyan">open-weight</span></h4><table class="m00-facts">${row2('Organisasi', esc(x.org))}${row2('Total resmi · aktif', `${esc(x.total)} · ${esc(x.aktif)}`)}${row2('Metadata HF', x.hf == null ? '<span class="na">tidak tersedia di API</span>' : nf(x.hf, 1) + ' miliar parameter')}${row2('Arsitektur', esc(x.arsitektur))}${row2('Konteks', esc(x.konteks))}${row2('Lisensi', esc(x.lisensi))}${row2('Repo dibuat', tgl(x.dibuat))}</table>${warn}<p class="small muted" style="margin:6px 0 0">Sumber: <a href="${esc(x.url)}" target="_blank" rel="noopener">${esc(x.url.replace(/^https:\/\//, ''))}</a> + huggingface.co/api/models · dibaca 24 Des 2026.</p>`;
        ukuran = p.total || p.aktif || p.efektif ? [p.total && `total ${p.total.replace(' (dibulatkan di nama)', '')}`, p.aktif && `aktif ${p.aktif}`, p.efektif && `efektif ${p.efektif}`].filter(Boolean).join(' · ') : (x.hf != null ? `HF ${nf(x.hf, 1)} miliar` : '—');
      } else {
        html = `<h4>${esc(name)}</h4><p class="small" style="margin:0">Keluarga dikenal (${esc(p.vendor)}), tetapi nama ini tidak ada di tabel bersumber modul. Bagian nama tetap diurai; fakta resminya cari di ${p.open_weight ? 'model card Hugging Face' : 'halaman model vendor'}.</p>`;
        ukuran = p.open_weight ? (p.total ? `total ${p.total}` : '—') : 'tidak dipublikasikan';
      }
      r('fakta').innerHTML = html;
      const lad = p.keluarga && !p.open_weight ? LADDER[p.vendor] : null;
      r('tangga').innerHTML = lad ? `<h4>Tangga tier ${esc(p.vendor)}</h4><div class="m00-ladder">${lad.urut.map((t, i) => `${i ? '<span class="gt">›</span>' : ''}<span class="rung${p.tier === t ? ' on' : ''}">${t}</span>`).join('')}</div><p class="small muted" style="margin:8px 0 0">${esc(lad.catatan)}</p>` : p.keluarga ? `<h4>Model terbuka</h4><p class="small" style="margin:0">Kata tier di model terbuka (Pro, Flash, Max, Large, Maverick) tidak baku antarvendor: DeepSeek-V4.1-Flash-1214 berukuran 763,2 miliar parameter menurut metadatanya.</p>` : '<h4>Tangga tier</h4><p class="small muted" style="margin:0">Tidak ada: keluarga tidak dikenal.</p>';
      r('out').innerHTML = stat(p.keluarga ? `${esc(p.vendor)} · ${esc(p.keluarga)}` : '—', 'vendor · keluarga', 'acc') + stat(p.generasi ? esc(p.generasi.startsWith('(') ? 'tak ada di ID' : p.generasi) : '—', 'generasi') + stat(p.tier ? `${esc(p.tier)} · ${esc(p.posisi_tier)}` : '—', 'tier · posisi', 'cyan') + stat(esc(ukuran || '—'), 'ukuran') + (cek != null ? stat(Math.abs(cek) > 0.15 ? `selisih ${nf(Math.abs(cek) * 100, 0)}%` : `cocok (${nf(Math.abs(cek) * 100, 0)}%)`, 'angka nama vs berkas', Math.abs(cek) > 0.15 ? 'bad' : 'good') : '');
    };
    c('contoh').addEventListener('change', () => { if (c('contoh').value) { c('nama').value = c('contoh').value; compute(); } });
    c('nama').addEventListener('input', VAI.debounce(() => { c('contoh').value = ''; compute(); }, 150));
    c('aturan').addEventListener('change', () => plot.redraw());
    compute();
  });

  /* =====================================================================
     LAB 4 — Muat di Mesinku? (2D, kalkulator; aturan praktis)
     ===================================================================== */
  const BITS = { fp32: 32, bf16: 16, fp16: 16, int8: 8, '4-bit': 4 };
  /** Port persis mem() di code/muat_di_mesinku.py. Byte dibagi 1e9 (GB) dan 2^30 (GiB). */
  const mem = ({ P, prec = 'bf16', L = 0, nkv = 0, dh = 0, T = 0, B = 1, kv_prec = 'bf16', overhead = 0, ram_gb = 16 }) => {
    if (Math.min(P, L, nkv, dh, T, B, overhead, ram_gb) < 0) throw new Error('masukan negatif');
    const w = (P * BITS[prec]) / 8, kv = (2 * L * nkv * dh * T * B * BITS[kv_prec]) / 8, tot = (w + kv) * (1 + overhead), rasio = tot / (ram_gb * 1e9);
    return { bobot_GB: w / 1e9, kv_GB: kv / 1e9, cadangan_GB: (tot - w - kv) / 1e9, total_GB: tot / 1e9, total_GiB: tot / 2 ** 30, rasio, putusan: rasio < 0.8 ? 'muat' : rasio <= 1 ? 'mepet' : 'tidak muat' };
  };
  const RAM_STOPS = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024];
  const PRESETS = {
    gpt2: { N: 124439808, prec: 'fp32', L: 12, kv: 12, dh: 64, t: 10, kvp: 'fp32', kvOk: true },
    m260k: { N: 260032, prec: 'fp32', L: 5, kv: 4, dh: 8, t: 9, kvp: 'fp32', kvOk: true },
    d8b: { N: 8e9, prec: 'bf16', L: 32, kv: 8, dh: 128, t: 13, kvp: 'bf16', kvOk: true },
    oss20: { N: 21e9, aktif: 3.6e9, prec: '4-bit', kvOk: false },
    oss120: { N: 117e9, aktif: 5.1e9, prec: '4-bit', kvOk: false },
    dsv4: { N: 1.6e12, aktif: 49e9, prec: 'bf16', kvOk: false },
  };
  const fmtN = (N) => (N >= 1e12 ? `${nf(N / 1e12, 2)} triliun` : N >= 1e9 ? `${nf(N / 1e9, 1)} miliar` : N >= 1e6 ? `${nf(N / 1e6, 1)} juta` : nf(N, 0));
  const fmtGB = (g) => (g >= 1000 ? nf(g, 0) : g >= 100 ? nf(g, 1) : g >= 1 ? nf(g, 2) : nf(g, 3)) + ' GB';

  VAI.lab('lab-muat-di-mesinku', (el) => {
    const { c, r } = kit(el); let st = null, N = 8e9, kvOk = true, aktif = null;
    const tOf = () => { const k = +c('t').value; return k === 0 ? 0 : 2 ** k; };
    const plot = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!st) return;
      const m = st.m, cap = st.ram, lx = 10, rx = w - 12, y0 = 46, bh = 34, scale = Math.max(m.total_GB, cap) * 1.1, X = (g) => lx + ((rx - lx) * g) / scale;
      Plot.text(ctx, w < 520 ? 'kebutuhan memori vs kapasitas' : `memori yang dibutuhkan vs kapasitas ${nf(cap, 0)} GB`, lx, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const segs = [[m.bobot_GB, theme.green, 'bobot'], [m.kv_GB, theme.violet, 'KV cache'], [m.cadangan_GB, theme.muted, 'cadangan']];
      let x = lx;
      segs.forEach(([g, col]) => { if (g <= 0) return; const ww = Math.max(1.5, X(g) - lx); ctx.fillStyle = col; ctx.globalAlpha = col === theme.muted ? 0.45 : 0.85; ctx.fillRect(x, y0, ww, bh); ctx.globalAlpha = 1; x += ww; });
      const cx = X(cap), tx = X(cap * 0.8);
      ctx.strokeStyle = theme.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cx, y0 - 12); ctx.lineTo(cx, y0 + bh + 10); ctx.stroke();
      ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.yellow; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(tx, y0 - 6); ctx.lineTo(tx, y0 + bh + 6); ctx.stroke(); ctx.setLineDash([]);
      const capTxt = `kapasitas ${nf(cap, 0)} GB`, capW = ctx.measureText(capTxt).width + 40;
      Plot.text(ctx, capTxt, Math.min(cx, w - 8), y0 - 16, { theme, size: 11, weight: 650, align: cx > w - capW ? 'right' : 'center', color: theme.ink });
      Plot.text(ctx, `total ${fmtGB(m.total_GB)} · ${st.verdict}`, lx, y0 + bh + 22, { theme, size: 12.5, weight: 700, color: st.verdict === 'muat' ? theme.green : st.verdict === 'mepet' ? theme.yellow : theme.red });
      Plot.legendWrap(ctx, [{ label: 'bobot', color: theme.green }, { label: 'KV cache', color: theme.violet }, { label: 'cadangan', color: theme.muted }, { label: 'ambang 80%', color: theme.yellow }], lx, y0 + bh + 42, w - 20, theme);
    }, { height: 150 });
    const plot2 = Plot.mount(r('prec'), ({ ctx, w, theme }) => {
      if (!st) return;
      Plot.text(ctx, w < 520 ? 'empat presisi bobot (KV + cadangan tetap)' : 'model yang sama pada empat presisi bobot (KV dan cadangan tetap)', 10, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const items = st.byPrec.map((b) => ({ label: b.prec, value: b.m.total_GB, color: b.m.putusan === 'muat' ? theme.green : b.m.putusan === 'mepet' ? theme.yellow : theme.red }));
      const a = { x0: 0, x1: w - 4, y0: 28, y1: 28 + 4 * 28 }, mx = Math.max(st.ram, ...items.map((i) => i.value)) * 1.15;
      Plot.hbars(ctx, a, items, { max: mx, labelW: 58, rowH: 22, gap: 6, fmt: (v) => fmtGB(v), theme, highlight: st.byPrec.findIndex((b) => b.prec === st.prec) });
      const lw = 58, valW = 64, bw = Math.max(10, a.x1 - a.x0 - lw - valW), cx = a.x0 + lw + (bw * st.ram) / mx;
      ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(cx, a.y0 - 2); ctx.lineTo(cx, a.y0 + 4 * 28); ctx.stroke(); ctx.setLineDash([]);
    }, { height: 152 });
    const apply = (p) => {
      if (!p) return;
      N = p.N; aktif = p.aktif || null; kvOk = p.kvOk;
      setSeg(c('prec'), p.prec);
      if (p.kvOk) { c('l').value = p.L; c('kv').value = p.kv; c('dh').value = String(p.dh); c('t').value = p.t; c('kvp').value = p.kvp; }
      c('n').value = Math.min(12.3, Math.max(5, Math.round(Math.log10(p.N) / 0.05) * 0.05)).toFixed(2);
      VAI.refreshControls(el);
    };
    const compute = () => {
      const prec = segVal(c('prec')) || 'bf16', T = kvOk ? tOf() : 0, ram = RAM_STOPS[+c('ram').value], L = +c('l').value, nkv = +c('kv').value, dh = +c('dh').value, B = +c('b').value, kvp = c('kvp').value, ov = +c('c').value / 100;
      const args = { P: N, prec, L: kvOk ? L : 0, nkv: kvOk ? nkv : 0, dh: kvOk ? dh : 0, T, B: kvOk ? B : 1, kv_prec: kvp, overhead: ov, ram_gb: ram };
      const m = mem(args);
      st = { m, ram, prec, verdict: m.putusan, byPrec: ['fp32', 'bf16', 'int8', '4-bit'].map((pp) => ({ prec: pp, m: mem(Object.assign({}, args, { prec: pp })) })) };
      r('nval').textContent = fmtN(N); r('tval').textContent = kvOk ? nf(T, 0) : '—'; r('rval').textContent = `${nf(ram, 0)} GB`;
      r('lval').textContent = L; r('kval').textContent = nkv; r('bval').textContent = B; r('cval').textContent = `${nf(ov * 100, 0)}%`;
      c('t').closest('.ctrl').style.display = kvOk ? '' : 'none';
      ['l', 'kv', 'dh', 'b', 'kvp'].forEach((k) => { c(k).closest('.ctrl').style.display = kvOk ? '' : 'none'; });
      const per = kvOk ? 2 * L * nkv * dh * (BITS[kvp] / 8) : 0;
      r('catatan').innerHTML = kvOk ? `<p class="small" style="margin:0">KV per token: 2 × ${L} × ${nkv} × ${dh} × ${BITS[kvp] / 8} byte = <b>${nf(per, 0)} byte</b>; × ${nf(T, 0)} token × B ${B} = ${fmtGB(m.kv_GB)}.</p>` : `<p class="small" style="margin:0">KV cache tidak dihitung untuk preset ini: attention-nya tidak mengikuti rumus sederhana (gpt-oss memakai jendela 128 token di separuh layernya menurut model card; DeepSeek-V4 memakai attention terkompresi). Konfigurasinya dibaca di <a href="../m17-efisiensi-attention/index.html#s-kv-cache-memori">M17</a> dan <a href="../m20-bedah-model-terbuka/index.html#s-baca-config">M20</a>.</p>`;
      const cls = m.putusan === 'muat' ? 'good' : m.putusan === 'mepet' ? 'acc' : 'bad';
      r('out').innerHTML = stat(fmtGB(m.bobot_GB), `bobot (${prec}, ${nf(BITS[prec] / 8, 1)} byte/param)`) + stat(kvOk ? fmtGB(m.kv_GB) : 'tidak dihitung', 'KV cache') + stat(fmtGB(m.total_GB), `total · ${nf(m.total_GiB, m.total_GiB >= 100 ? 1 : 3)} GiB`, 'cyan') + stat(nfd(m.rasio, 3), `rasio terhadap ${nf(ram, 0)} GB`) + stat(m.putusan, 'putusan (aturan praktis)', cls) + (aktif ? stat(`${nf((2 * aktif) / 1e9, 1)} GFLOP`, `compute/token = 2 × ${fmtN(aktif)} aktif (dense setara total: ${nf((2 * N) / 1e9, 0)} GFLOP)`, 'acc') : '');
      plot.redraw(); plot2.redraw();
    };
    c('preset').addEventListener('change', () => { const p = PRESETS[c('preset').value]; if (p) apply(p); else { kvOk = true; aktif = null; } compute(); });
    c('n').addEventListener('input', () => { N = +(10 ** +c('n').value).toPrecision(3); c('preset').value = 'kustom'; kvOk = true; aktif = null; compute(); });
    el.addEventListener('change', (e) => { if (e.target === c('preset')) return; compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target !== c('n')) compute(); }, 16));
    apply(PRESETS.d8b); compute();
  });

  /* =====================================================================
     LAB 5 — Penyusun Perintah Setup (2D)
     ===================================================================== */
  const AKT = { powershell: '.\\.venv\\Scripts\\Activate.ps1', cmd: '.venv\\Scripts\\activate.bat', gitbash: 'source .venv/Scripts/activate' };
  const IDX = { cpu: 'https://download.pytorch.org/whl/cpu', cuda: 'https://download.pytorch.org/whl/cu132', 'intel-xpu': 'https://download.pytorch.org/whl/xpu' };
  const W_AKT = 'Aktifkan venv di shell ini; sesudahnya "python" dan "pip" menunjuk ke venv.';
  const SETUP = [
    { os: 'windows', acc: 'cpu', mgr: 'uv', status: 'penuh', torch: '2.16.0 (CPU, PyPI)', paket: [10, 'paket torch (42 bersama transformers dkk.)'],
      cmd: [['uv venv .venv --python 3.12', 'Buat venv Python 3.12 di folder .venv.'], ['uv pip install --python .venv torch transformers huggingface_hub psutil', 'Pasang paket ke venv tanpa aktivasi. Wheel torch Windows di PyPI sudah build CPU (132,2 MB), jadi tidak perlu indeks khusus.'], ['.venv\\Scripts\\python.exe project\\check_env.py', 'Verifikasi: harus mencetak "OK: pemeriksaan inti lolos." dan keluar 0.']],
      note: 'Mesin pembuat: uv 0.8.17, Python 3.12.10, torch 2.16.0+cpu; check_env.py keluar 0 (venv kursus dipasang dari tools/requirements-venv.txt).' },
    { os: 'windows', acc: 'cpu', mgr: 'pip', status: 'resolusi', torch: '2.16.0 (CPU, PyPI)', paket: [10, 'paket torch (resolusi untuk Windows)'],
      cmd: [['py -3.12 -m venv .venv', 'Buat venv standar lewat peluncur py; venv ini sudah berisi pip.'], ['{AKT}', W_AKT], ['python -m pip install torch transformers huggingface_hub psutil', 'Pasang dari PyPI; di Windows wheel torch-nya build CPU.'], ['python project\\check_env.py', 'Verifikasi lingkungan.']],
      note: '"py -3.12 -m venv" diuji di mesin pembuat (venv berisi pip 25.0.1); pemasangan pip tidak dijalankan, tetapi resolusi uv untuk Windows memilih wheel torch yang sama.' },
    { os: 'windows', acc: 'cuda', mgr: 'pip', status: 'resolusi', torch: '2.16.0+cu132', paket: [10, 'paket (tanpa paket nvidia-* terpisah)'],
      cmd: [['py -3.12 -m venv .venv', 'Buat venv standar.'], ['{AKT}', W_AKT], ['python -m pip install torch --index-url https://download.pytorch.org/whl/cu132', 'Ambil torch build CUDA 13.2 dari indeks PyTorch; indeks cu132 dan cu135 memuat torch 2.16.0 win_amd64, cu130 tidak.'], ['python -m pip install transformers huggingface_hub psutil', 'Paket lain dari PyPI.'], ['python project\\check_env.py', 'Verifikasi; baris akselerator harus menyebut CUDA.']],
      note: 'Tidak dijalankan di mesin pembuat (tanpa GPU NVIDIA); resolusi uv memilih torch 2.16.0+cu132.' },
    { os: 'windows', acc: 'intel-xpu', mgr: 'pip', status: 'resolusi', torch: '2.16.0+xpu', paket: [30, 'paket (termasuk runtime Intel)'],
      cmd: [['py -3.12 -m venv .venv', 'Buat venv standar.'], ['{AKT}', W_AKT], ['python -m pip install torch --index-url https://download.pytorch.org/whl/xpu', 'Ambil torch build XPU (GPU Intel) dari indeks PyTorch.'], ['python -m pip install transformers huggingface_hub psutil', 'Paket lain dari PyPI.'], ['python project\\check_env.py', 'Verifikasi; baris akselerator harus menyebut XPU.']],
      note: 'Tidak dijalankan di mesin pembuat; resolusi uv memilih torch 2.16.0+xpu. Dukungan hanya untuk GPU Intel tertentu; cek dokumentasi resmi.' },
    { os: 'linux', acc: 'cpu', mgr: 'pip', status: 'resolusi', torch: '2.16.0+cpu', paket: [10, 'paket (29 bila indeks CPU dilupakan)'], jebakan: true,
      cmd: [['python3 -m venv .venv', 'Buat venv; pastikan python3 adalah 3.12 (cek python3 --version).'], ['source .venv/bin/activate', W_AKT], ['pip install torch --index-url https://download.pytorch.org/whl/cpu', 'Wajib di Linux tanpa GPU: tanpa indeks ini pip mengambil wheel CUDA 547,2 MB plus 19 paket GPU.'], ['pip install transformers huggingface_hub psutil', 'Paket lain dari PyPI.'], ['python project/check_env.py', 'Verifikasi lingkungan.']],
      note: 'Tidak dijalankan di mesin pembuat; resolusi uv untuk Linux memilih torch 2.16.0+cpu (10 paket).' },
    { os: 'linux', acc: 'cpu', mgr: 'uv', status: 'resolusi', torch: '2.16.0+cpu', paket: [10, 'paket (29 bila tanpa --torch-backend)'], jebakan: true,
      cmd: [['uv venv .venv --python 3.12', 'Buat venv Python 3.12.'], ['uv pip install --python .venv torch --torch-backend=cpu', 'uv memilih indeks CPU PyTorch otomatis; opsi ini hanya ada di antarmuka uv pip.'], ['uv pip install --python .venv transformers huggingface_hub psutil', 'Paket lain dari PyPI.'], ['.venv/bin/python project/check_env.py', 'Verifikasi lingkungan.']],
      note: 'Tidak dijalankan di mesin pembuat; resolusi uv memilih torch 2.16.0+cpu.' },
    { os: 'linux', acc: 'cuda', mgr: 'uv', status: 'resolusi', torch: '2.16.0+cu132', paket: [29, 'paket (19 di antaranya paket GPU)'],
      cmd: [['uv venv .venv --python 3.12', 'Buat venv Python 3.12.'], ['uv pip install --python .venv torch --default-index https://download.pytorch.org/whl/cu132', 'Indeks CUDA 13.2 eksplisit. (Wheel Linux biasa di PyPI juga build CUDA 13.2.)'], ['uv pip install --python .venv transformers huggingface_hub psutil', 'Paket lain dari PyPI.'], ['.venv/bin/python project/check_env.py', 'Verifikasi; baris akselerator harus menyebut CUDA.']],
      note: 'Tidak dijalankan di mesin pembuat. --torch-backend=auto memilih indeks dari driver yang terdeteksi, tetapi uv 0.8.17 hanya mengenal sampai cu129, dan resolusi cu129 jatuh ke torch 2.13.0+cu129. Perbarui uv (PyPI: 0.14.0) bila ingin memakai auto.' },
    { os: 'linux', acc: 'rocm', mgr: 'pip', status: 'tanpa', torch: '—', paket: ['—', 'paket'], cmd: [],
      note: 'Nama indeks ROCm untuk torch 2.16.0 tidak ditemukan pada rocm7.0 maupun rocm7.2 (dicek riset 24 Des 2026). Lab tidak mengarang perintah; buka pemilih resmi di pytorch.org/get-started/locally.' },
    { os: 'macos', acc: 'mps', mgr: 'uv', status: 'resolusi', torch: '2.16.0 (macOS 14+) / 2.11.0 (macOS 13)', paket: [10, 'paket'],
      cmd: [['uv venv .venv --python 3.12', 'Buat venv Python 3.12.'], ['uv pip install --python .venv torch transformers huggingface_hub psutil', 'Wheel macOS arm64 (125,0 MB) sudah mendukung MPS; tidak perlu indeks khusus.'], ['.venv/bin/python project/check_env.py', 'Verifikasi; cek juga torch.backends.mps.is_available().']],
      note: 'Tidak dijalankan di mesin pembuat. Wheel torch 2.16.0 bertag macosx_14_0_arm64: butuh macOS 14 ke atas; pada target macOS 13 resolusi uv memilih torch 2.11.0. Cek dengan torch.backends.mps.is_available().' },
    { os: 'macos', acc: 'cpu', mgr: 'pip', status: 'resolusi', torch: '2.16.0 (Apple Silicon, macOS 14+)', paket: [10, 'paket'],
      cmd: [['python3 -m venv .venv', 'Buat venv; pastikan python3 adalah 3.12.'], ['source .venv/bin/activate', W_AKT], ['pip install torch transformers huggingface_hub psutil', 'Pasang dari PyPI.'], ['python project/check_env.py', 'Verifikasi lingkungan.']],
      note: 'Tidak dijalankan di mesin pembuat. Mac Intel tidak mendapat wheel torch 2.16.0 (resolusi uv gagal untuk x86_64-apple-darwin).' },
  ];
  /** Susun perintah: baris matriks bila ada, selain itu peringatan atau templat (algoritma R00 §7.5). */
  const buildSetup = (os, acc, mgr, shell = 'powershell') => {
    const row = SETUP.find((x) => x.os === os && x.acc === acc && x.mgr === mgr);
    const fill = (cmds) => cmds.map(([cmd, why]) => [cmd === '{AKT}' ? AKT[shell] || AKT.powershell : cmd, why]);
    if (row) return { status: row.status, cmd: fill(row.cmd), note: row.note, torch: row.torch, paket: row.paket, jebakan: !!row.jebakan };
    if (os === 'macos' && ['cuda', 'rocm', 'intel-xpu'].includes(acc)) return { status: 'tidak-didukung', cmd: [], note: 'Akselerator ini tidak didukung di macOS. Di Mac Apple Silicon pakai MPS (torch.backends.mps.is_available()).', torch: '—', paket: ['—', 'paket'] };
    if (acc === 'mps') return { status: 'tidak-didukung', cmd: [], note: 'MPS hanya ada di Mac dengan Apple Silicon.', torch: '—', paket: ['—', 'paket'] };
    if (acc === 'rocm') return { status: 'tanpa', cmd: [], note: 'Perintah ROCm untuk torch 2.16.0 tidak dicek riset (indeks rocm7.0/rocm7.2 tidak memuatnya). Lab tidak mengarang perintah; buka pemilih resmi di pytorch.org/get-started/locally.', torch: '—', paket: ['—', 'paket'] };
    const L = [];
    if (mgr === 'uv') L.push(['uv venv .venv --python 3.12', 'Buat venv Python 3.12.']);
    else if (os === 'windows') { L.push(['py -3.12 -m venv .venv', 'Buat venv standar lewat peluncur py.']); L.push([AKT[shell] || AKT.powershell, W_AKT]); }
    else { L.push(['python3 -m venv .venv', 'Buat venv; pastikan python3 adalah 3.12.']); L.push(['source .venv/bin/activate', W_AKT]); }
    const idx = acc === 'cpu' ? (os === 'linux' ? IDX.cpu : null) : IDX[acc] || null;
    const pipC = mgr === 'uv' ? 'uv pip install --python .venv' : os === 'windows' ? 'python -m pip install' : 'pip install';
    const tor = mgr === 'uv' ? (idx ? (acc === 'cpu' ? `${pipC} torch --torch-backend=cpu` : `${pipC} torch --default-index ${idx}`) : `${pipC} torch`) : `${pipC} torch${idx ? ' --index-url ' + idx : ''}`;
    L.push([tor, idx ? `Ambil torch dari indeks PyTorch untuk ${acc === 'cpu' ? 'CPU' : acc === 'cuda' ? 'CUDA 13.2' : 'GPU Intel'}; indeks ini memuat torch 2.16.0 (dicek riset).` : 'Wheel PyPI untuk platform ini sudah cocok; tidak perlu indeks khusus.']);
    L.push([`${pipC} transformers huggingface_hub psutil`, 'Paket lain dari PyPI.']);
    L.push([mgr === 'uv' ? (os === 'windows' ? '.venv\\Scripts\\python.exe project\\check_env.py' : '.venv/bin/python project/check_env.py') : os === 'windows' ? 'python project\\check_env.py' : 'python project/check_env.py', 'Verifikasi lingkungan.']);
    return { status: 'templat', cmd: L, note: 'Disusun dari templat: indeks yang dipakai sudah dicek memuat torch 2.16.0, tetapi rangkaian perintah ini tidak dijalankan di mesin pembuat.', torch: acc === 'cuda' ? '2.16.0+cu132' : acc === 'intel-xpu' ? '2.16.0+xpu' : acc === 'cpu' && os === 'linux' ? '2.16.0+cpu' : '2.16.0', paket: ['—', 'paket (tidak diuji)'] };
  };
  const STATUS_TXT = { penuh: ['green', 'dipasang penuh di mesin pembuat (24 Des 2026)'], resolusi: ['cyan', 'resolusi dependensi diuji (uv --dry-run --python-platform); instalasi tidak dijalankan di mesin pembuat'], templat: ['yellow', 'disusun dari templat; tidak dijalankan di mesin pembuat'], 'tidak-didukung': ['red', 'tidak didukung'], tanpa: ['red', 'tanpa perintah: tidak mengarang'] };

  VAI.lab('lab-perintah-setup', (el) => {
    const { c, r } = kit(el); let cur = null, sel = null;
    const plot = Plot.mount(r('wheel'), ({ ctx, w, theme }) => {
      if (!sel) return;
      Plot.text(ctx, w < 520 ? 'ukuran wheel torch 2.16.0 di PyPI' : 'pip install torch dari PyPI (torch 2.16.0, cp312): ukuran wheel', 8, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const lin = sel.os === 'linux', bad = lin && sel.acc === 'cpu';
      const items = [
        { label: 'Windows', value: 132.2, note: '· CPU', color: sel.os === 'windows' ? theme.accent : theme.cyan },
        { label: 'Linux', value: 547.2, note: bad ? '· CUDA + 19 paket GPU: dihindari dengan indeks CPU' : '· CUDA 13.2 + 19 paket GPU', color: lin ? (bad ? theme.red : theme.accent) : theme.cyan },
        { label: 'macOS arm', value: 125.0, note: '· CPU + MPS, macOS 14+', color: sel.os === 'macos' ? theme.accent : theme.cyan },
      ];
      const nar = w < 520;
      Plot.hbars(ctx, { x0: 0, x1: nar ? w - 4 : w - 230, y0: 28, y1: 28 + 3 * 30 }, items.map((it) => ({ label: it.label, value: it.value, color: it.color, note: nar ? '' : it.note })), { max: 600, labelW: 80, rowH: 24, gap: 6, fmt: (v) => `${nfd(v, 1)} MB`, theme, highlight: ['windows', 'linux', 'macos'].indexOf(sel.os) });
      if (nar) Plot.text(ctx, sel.os + ': ' + items[['windows', 'linux', 'macos'].indexOf(sel.os)].note.replace('· ', ''), 8, 28 + 3 * 30 + 12, { theme, size: 11, color: bad ? theme.red : theme.muted });
    }, { height: 140 });
    const compute = () => {
      sel = { os: segVal(c('os')), acc: segVal(c('acc')), mgr: segVal(c('mgr')), shell: c('shell').value };
      const res = buildSetup(sel.os, sel.acc, sel.mgr, sel.shell); cur = res;
      const needShell = sel.os === 'windows' && sel.mgr === 'pip' && res.cmd.length;
      r('shellwrap').style.display = needShell ? '' : 'none';
      const [col, txt] = STATUS_TXT[res.status] || ['', res.status];
      r('badge').innerHTML = `<span class="badge ${col}" style="white-space:normal;line-height:1.4">${esc(txt)}</span>`;
      r('cmd').innerHTML = res.cmd.map(([cmd, why]) => `<li><code class="cmd">${esc(cmd)}</code><span class="why">${esc(why)}</span></li>`).join('');
      r('cmd').style.display = res.cmd.length ? '' : 'none';
      r('warn').innerHTML = `<div class="${res.cmd.length ? 'info-panel' : 'm00-warn'}" style="margin-top:10px;min-height:0"><p class="small" style="margin:0">${esc(res.note)}</p></div>`;
      c('salin').style.display = res.cmd.length ? '' : 'none';
      r('out').innerHTML = stat(esc(res.torch), 'torch yang terpasang', 'acc') + stat(esc(res.paket[0]), esc(res.paket[1]) + (res.status === 'penuh' || res.status === 'resolusi' ? ' · resolusi uv' : '')) + stat(res.cmd.length, 'baris perintah', 'cyan') + (res.jebakan ? stat('29 paket', 'tanpa indeks CPU (19 paket GPU)', 'bad') : '');
      plot.redraw();
    };
    c('salin').addEventListener('click', () => { if (cur && cur.cmd.length) VAI.copy(cur.cmd.map(([x]) => x).join('\n')); });
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     SELFTEST — vektor uji riset R00 §7 (sidecar vektor_uji) dan matriks setup
     ===================================================================== */
  (VAI.m00 = VAI.m00 || {}).selftest = () => {
    const out = [];
    const row = (lab, name, got, exp, tol) => { const pass = typeof exp === 'number' && typeof got === 'number' ? Math.abs(got - exp) <= (tol || 0) : got === exp; out.push({ lab, name, got, exp, tol: tol || 0, pass }); };
    const sameSet = (a, b) => { const A = [...a].sort().join(','), B = [...b].sort().join(','); return A === B ? 'sama' : A; };
    // Lab 1: graf konsep
    const G = 'lab-peta-konsep-3d';
    row(G, 'jumlah simpul', GRAF.nodes.length, 53); row(G, 'jumlah garis', EDGES.length, 91); row(G, 'graf asiklik (DAG)', GRAF.dag ? 1 : 0, 1);
    let dmax = 0; GRAF.depth.forEach((d) => { dmax = Math.max(dmax, d); }); row(G, 'kedalaman maksimum', dmax, 19);
    Object.entries({ vektor: 0, token: 3, 'self-attention': 10, gpt: 13, moe: 17, rag: 17, agent: 18, frontier: 19 }).forEach(([k, d]) => row(G, `kedalaman ${k}`, GRAF.depth.get(k), d));
    const ancRag = ['attention-awal', 'backprop', 'blok', 'decoding', 'embedding', 'embedding-kalimat', 'entropi', 'ffn', 'gpt', 'konteks', 'matriks', 'mlp', 'neuron', 'ngram', 'optimizer', 'posisi', 'pretraining', 'probabilitas', 'residual', 'rnn', 'self-attention', 'seq2seq', 'sft', 'softmax', 'token', 'vektor'];
    row(G, 'leluhur rag = 26 simpul', GRAF.anc('rag').size, 26); row(G, 'himpunan leluhur rag', sameSet(GRAF.anc('rag'), ancRag), 'sama');
    row(G, 'jalur Inti menyalakan 28', GRAF.trackNodes('inti').size, 28); row(G, 'jalur Infra menyalakan 19', GRAF.trackNodes('infra').size, 19); row(G, 'jalur Full menyalakan 53', GRAF.trackNodes('full').size, 53);
    row(G, 'simpul jalur Application Engineer', sameSet(GRAF.trackNodes('aplikasi'), ['llm', 'sejarah', 'token', 'embedding', 'self-attention', 'gpt', 'pretraining', 'sft', 'lora', 'decoding', 'konteks', 'embedding-kalimat', 'rag', 'halusinasi', 'tool-use', 'agent', 'harness', 'serving', 'evaluasi', 'safety']), 'sama');
    // Lab 2: peta tool viewer
    const T2 = 'lab-peta-tool-viewer', ids = (q, o) => filterTools(q, o).map((t) => t.id);
    row(T2, 'fc → 6 tool', sameSet(ids('fc'), ['netron', 'model-explorer', 'torchinfo', 'torchlens', 'treescope', 'tensorboard']), 'sama');
    row(T2, 'attention → 5 tool', ids('attention').length, 5); row(T2, 'attention + aktif → inseq, transformerlens', sameSet(ids('attention', { aktif: true }), ['inseq', 'transformerlens']), 'sama');
    row(T2, 'fitur → 4 tool', ids('fitur').length, 4); row(T2, 'fitur + offline → 3 tool', sameSet(ids('fitur', { offline: true }), ['transformerlens', 'saelens', 'circuit-tracer']), 'sama');
    row(T2, 'embedding → 3 tool', sameSet(ids('embedding'), ['tensorboard', 'lit', 'embedding-atlas']), 'sama');
    row(T2, 'graf → 4 tool', sameSet(ids('graf'), ['netron', 'model-explorer', 'torchinfo', 'torchview']), 'sama');
    row(T2, 'aktivasi → 3 tool', sameSet(ids('aktivasi'), ['torchlens', 'transformerlens', 'nnsight']), 'sama');
    row(T2, 'atribusi → 3 tool', sameSet(ids('atribusi'), ['captum', 'inseq', 'lit']), 'sama');
    row(T2, 'semua pertanyaan + dua filter ≥ 2 tool', Math.min(...QS.map((q) => ids(q.id, { offline: true, aktif: true }).length)), 2);
    row(T2, '13 aktif, 5 terawat', TOOLS.filter((t) => t.status === 'aktif').length * 100 + TOOLS.filter((t) => t.status === 'terawat').length, 1305);
    // Lab 3: pembaca nama model (18 vektor sidecar)
    const T3 = 'lab-pembaca-nama-model';
    const VU = [
      ['GPT-6 Luna', 'gpt', '6', 'Luna', null, null, null, null, null, null], ['gpt-6.3-astra', 'gpt', '6.3', 'Astra', null, null, null, null, null, null],
      ['claude-opus-5-6', 'claude', '5.6', 'Opus', null, null, null, null, null, null], ['Claude Haiku 5.5', 'claude', '5.5', 'Haiku', null, null, null, null, null, null],
      ['gemini-4-carbon', 'gemini', '4', 'Carbon', null, null, null, null, null, null], ['gemini-helium', 'gemini', '(tidak ada di ID; lihat tabel: lineup Gemini 4)', 'Helium', null, null, null, null, null, null],
      ['DeepSeek-V4-Pro-0813', 'deepseek', 'V4', 'Pro', null, null, null, null, null, 'MMDD=0813'], ['DeepSeek-V4.1-Flash-1214', 'deepseek', 'V4.1', 'Flash', null, null, null, null, null, 'MMDD=1214'],
      ['Qwen4-35B-A3B', 'qwen', '4', null, '35B', '3B', null, null, null, null], ['Qwen3.8-2.4T-A95B', 'qwen', '3.8', null, '2.4T', '95B', null, null, null, null],
      ['Mistral-Large-4-1T-A52B', 'mistral', '4', 'Large', '1T', '52B', null, null, null, null], ['gemma-4-26B-A4B-it', 'gemma', '4', null, '26B', '4B', null, null, 'it', null],
      ['gemma-4-E4B-it', 'gemma', '4', null, null, null, '4B', null, 'it', null], ['gpt-oss-120b', 'gpt-oss', null, null, '120B (dibulatkan di nama)', null, null, null, null, null],
      ['Llama-4-Maverick-17B-128E', 'llama', '4', 'Maverick', null, '17B', null, 128, null, null], ['Kimi-K3.1-Pro', 'kimi', 'K3.1', 'Pro', null, null, null, null, null, null],
      ['GLM-5.4', 'glm', '5.4', null, null, null, null, null, null, null], ['Phi-4', null, null, null, null, null, null, null, null, null],
    ];
    const F = ['keluarga', 'generasi', 'tier', 'total', 'aktif', 'efektif', 'expert', 'varian', 'snapshot'];
    VU.forEach(([nm, ...exp]) => { const p = analyzeName(nm).r, bad = F.filter((f, i) => p[f] !== exp[i]); row(T3, `urai "${nm}"`, bad.length ? 'beda: ' + bad.join(',') : 'cocok', 'cocok'); });
    row(T3, 'Claude Haiku 5.5 = claude-haiku-5-5', analyzeName('claude-haiku-5-5').r.generasi === analyzeName('Claude Haiku 5.5').r.generasi ? 'sama' : 'beda', 'sama');
    const lq = lookupName('Qwen4-35B-A3B', analyzeName('Qwen4-35B-A3B').r); row(T3, 'Qwen4-35B-A3B: selisih nama vs berkas 62%', Math.round(nameVsFile(analyzeName('Qwen4-35B-A3B').r, lq.row) * 100), 62);
    const ll = lookupName('GPT-6 Luna', analyzeName('GPT-6 Luna').r); row(T3, 'GPT-6 Luna → tabel: rilis 2026-09-22', ll && ll.row.rilis, '2026-09-22'); row(T3, 'GPT-6 Luna → harga 0,10 / 0,50', ll && ll.row.harga, '0,10 / 0,50');
    row(T3, 'Claude Haiku 5.5 → baris claude-haiku-5-5', (lookupName('Claude Haiku 5.5', analyzeName('Claude Haiku 5.5').r) || { row: {} }).row.id, 'claude-haiku-5-5');
    // Lab 4: muat di mesinku (7 vektor sidecar; cadangan eksplisit)
    const T4 = 'lab-muat-di-mesinku';
    [[{ P: 124439808, prec: 'fp32', ram_gb: 16, overhead: 0 }, 0.498, 0, 0.498, 0.464, 0.031, 'muat'],
      [{ P: 124439808, prec: 'fp32', L: 12, nkv: 12, dh: 64, T: 1024, kv_prec: 'fp32', ram_gb: 16, overhead: 0 }, 0.498, 0.075, 0.573, 0.534, 0.036, 'muat'],
      [{ P: 8e9, prec: 'bf16', L: 32, nkv: 8, dh: 128, T: 8192, kv_prec: 'bf16', ram_gb: 16, overhead: 0 }, 16, 1.074, 17.074, 15.901, 1.067, 'tidak muat'],
      [{ P: 8e9, prec: '4-bit', L: 32, nkv: 8, dh: 128, T: 8192, kv_prec: 'bf16', overhead: 0.1, ram_gb: 16 }, 4, 1.074, 5.581, 5.198, 0.349, 'muat'],
      [{ P: 117e9, prec: '4-bit', ram_gb: 16, overhead: 0 }, 58.5, 0, 58.5, 54.482, 3.656, 'tidak muat'],
      [{ P: 117e9, prec: '4-bit', ram_gb: 80, overhead: 0 }, 58.5, 0, 58.5, 54.482, 0.731, 'muat'],
      [{ P: 1.6e12, prec: 'bf16', ram_gb: 16, overhead: 0 }, 3200, 0, 3200, 2980.232, 200, 'tidak muat']].forEach(([a, wg, kv, tot, gib, ra, pu], i) => {
      const m = mem(a);
      row(T4, `kasus ${i + 1}: total GB`, +m.total_GB.toFixed(3), tot, 5e-4); row(T4, `kasus ${i + 1}: total GiB`, +m.total_GiB.toFixed(3), gib, 5e-4);
      row(T4, `kasus ${i + 1}: bobot / KV GB`, +(m.bobot_GB + m.kv_GB / 1000).toFixed(6), +(wg + kv / 1000).toFixed(6), 1e-3); row(T4, `kasus ${i + 1}: rasio + putusan`, `${m.rasio.toFixed(3)} ${m.putusan}`, `${ra.toFixed(3)} ${pu}`);
    });
    // Lab 5: perintah setup (6 vektor riset)
    const T5 = 'lab-perintah-setup', S = (o, a, m) => buildSetup(o, a, m, 'powershell'), J = (x) => x.cmd.map((c) => c[0]).join(' | ');
    row(T5, '(windows, cpu, uv) → 3 perintah persis', J(S('windows', 'cpu', 'uv')), 'uv venv .venv --python 3.12 | uv pip install --python .venv torch transformers huggingface_hub psutil | .venv\\Scripts\\python.exe project\\check_env.py');
    row(T5, '(windows, cpu, uv) → status dipasang penuh', S('windows', 'cpu', 'uv').status, 'penuh');
    row(T5, '(linux, cpu, pip) → indeks whl/cpu, bukan "penuh"', J(S('linux', 'cpu', 'pip')).includes('pip install torch --index-url https://download.pytorch.org/whl/cpu') && S('linux', 'cpu', 'pip').status !== 'penuh' ? 'ya' : 'tidak', 'ya');
    row(T5, '(windows, cuda, pip) → indeks cu132', J(S('windows', 'cuda', 'pip')).includes('--index-url https://download.pytorch.org/whl/cu132') ? 'ya' : 'tidak', 'ya');
    row(T5, '(macos, mps, uv) → tanpa indeks + catatan MPS', !/index|torch-backend/.test(J(S('macos', 'mps', 'uv'))) && S('macos', 'mps', 'uv').note.includes('torch.backends.mps.is_available()') ? 'ya' : 'tidak', 'ya');
    row(T5, '(macos, cuda, pip) → tidak didukung, tanpa perintah', `${S('macos', 'cuda', 'pip').status}/${S('macos', 'cuda', 'pip').cmd.length}`, 'tidak-didukung/0');
    row(T5, '(linux, rocm, pip) → tanpa perintah karangan', `${S('linux', 'rocm', 'pip').status}/${S('linux', 'rocm', 'pip').cmd.length}`, 'tanpa/0');
    return out;
  };
})();
