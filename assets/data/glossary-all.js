/* AUTO-GENERATED oleh tools/build-index.mjs — JANGAN diedit manual.
   Glosarium gabungan semua modul (definisi modul paling awal menang).
   Jalankan ulang: node tools/build-index.mjs */
window.VAI_GLOSSARY_ALL = [
 {
  "term": "A2A",
  "def": "Agent2Agent: protokol terbuka (v1.0, proyek Agentic AI Foundation) agar agent dari vendor atau kerangka berbeda bisa saling menemukan dan mendelegasikan tugas berstatus. Isi internal agent (memori, tool, prompt) tetap tertutup.",
  "mod": "m31",
  "aka": [
   "Agent2Agent",
   "protokol A2A"
  ],
  "also": []
 },
 {
  "term": "Ablasi",
  "def": "Mengganti keluaran sebuah komponen dengan nol, rata-rata, atau aktivasi dari input lain (resample), lalu mengukur perubahan sebuah metrik. Hasilnya bergantung pada pembanding dan metrik yang dipilih.",
  "mod": "m41",
  "aka": [
   "ablation",
   "knockout"
  ],
  "also": []
 },
 {
  "term": "Absmean",
  "def": "Skala kuantisasi BitNet b1.58: rata-rata nilai mutlak bobot satu matriks, \\(\\gamma = \\frac{1}{nm}\\sum_{ij}|W_{ij}|\\). Bobot dibagi \\(\\gamma\\), dibulatkan, lalu dipotong ke {−1, 0, +1}.",
  "mod": "m38",
  "aka": [],
  "also": []
 },
 {
  "term": "Abstain",
  "def": "Keputusan untuk tidak memberi jawaban spesifik (mis. \"saya tidak tahu\"). Di skema skor benar +1, salah −t, abstain 0, abstain bernilai nol.",
  "mod": "m30",
  "aka": [
   "abstention",
   "abstensi"
  ],
  "also": []
 },
 {
  "term": "Acoustic delay",
  "def": "Pergeseran token akustik \\(\\tau\\) langkah di belakang token semantik. Moshi di-pretrain dengan \\(\\tau\\) = 2 lalu di-fine-tune dengan \\(\\tau\\) = 1, sehingga latensi teoretis 80 + 80 = 160 ms.",
  "mod": "m35",
  "aka": [
   "delay akustik",
   "penundaan akustik"
  ],
  "also": []
 },
 {
  "term": "Action chunking",
  "def": "Memprediksi potongan H aksi masa depan sekaligus (mis. H = 50 pada π0), lalu menjalankan sebagian atau seluruhnya sebelum inferensi berikutnya. Mengurangi galat bertumpuk dan beban inferensi (ACT, 2023).",
  "mod": "m37",
  "aka": [
   "potongan aksi",
   "action chunk",
   "chunk aksi"
  ],
  "also": []
 },
 {
  "term": "Action expert",
  "def": "Bagian model yang menghasilkan aksi kontinu, biasanya dengan flow matching. Pada π0 ia berupa bobot terpisah (±300M parameter) untuk token keadaan dan token aksi di dalam Transformer yang sama dengan backbone VLM, bukan model terpisah yang dipanggil.",
  "mod": "m37",
  "aka": [
   "expert aksi"
  ],
  "also": []
 },
 {
  "term": "Activation patching",
  "def": "Menyalin aktivasi dari satu run (mis. prompt bersih) ke run lain (mis. prompt rusak) pada komponen dan posisi tertentu, lalu mengukur seberapa besar perilaku pulih (denoising) atau rusak (noising).",
  "mod": "m41",
  "aka": [
   "patching",
   "interchange intervention"
  ],
  "also": []
 },
 {
  "term": "Adam",
  "def": "Optimizer yang menyimpan rata-rata bergerak gradien (\\(m\\)) dan kuadrat gradien (\\(v\\)), mengoreksi bias keduanya, lalu melangkah \\(\\eta\\,\\hat m/(\\sqrt{\\hat v}+\\epsilon)\\). Ukuran langkah per koordinat ≈ lr, berapa pun skala gradiennya.",
  "mod": "m05",
  "aka": [
   "Adam optimizer"
  ],
  "also": []
 },
 {
  "term": "AdamW",
  "def": "Adam dengan weight decay terpisah: \\(\\theta \\leftarrow \\theta(1-\\eta\\lambda)\\) lebih dulu, lalu update Adam dengan gradien murni. Berbeda dengan Adam + L2, decay di AdamW tidak ikut dinormalkan oleh \\(\\sqrt{\\hat v}\\).",
  "mod": "m05",
  "aka": [
   "Adam dengan weight decay terpisah"
  ],
  "also": []
 },
 {
  "term": "Adapter",
  "def": "Modul kecil yang ditambahkan ke model beku untuk satu tugas. Awalnya lapis bottleneck berurutan di dalam blok (Houlsby dkk. 2019); di ekosistem peft, \"adapter\" juga berarti bobot LoRA yang disimpan terpisah dari base (<code>adapter_model.safetensors</code>).",
  "mod": "m23",
  "aka": [
   "adapter layer",
   "bottleneck adapter"
  ],
  "also": []
 },
 {
  "term": "Adaptive thinking",
  "def": "Mode di mana model memutuskan sendiri per permintaan apakah dan berapa lama berpikir, diarahkan oleh effort dan prompt (Anthropic <code>thinking: {\"type\": \"adaptive\"}</code>; selalu aktif di Claude Fable 5.2, Opus 5.6, Sonnet 5.6 per 24 Des 2026).",
  "mod": "m25",
  "aka": [
   "thinking adaptif"
  ],
  "also": []
 },
 {
  "term": "Advantage",
  "def": "Seberapa jauh sebuah aksi lebih baik daripada yang diharapkan: \\(A = R - b\\). Di GRPO, \\(A_i=(r_i-\\bar r)/s_r\\) dalam satu kelompok jawaban; jumlahnya dalam kelompok selalu nol.",
  "mod": "m24",
  "aka": [],
  "also": []
 },
 {
  "term": "AECI",
  "def": "Versi internal Anthropic dari Epoch Capabilities Index, dipakai di tulisan \"Measuring model capabilities for pacing the frontier\" (4 Des 2026). Angkanya hasil fit Anthropic dengan setelan internalnya, jadi tidak bisa dibandingkan langsung dengan ECI publik Epoch.",
  "mod": "m44",
  "aka": [
   "Anthropic ECI"
  ],
  "also": []
 },
 {
  "term": "Agent",
  "def": "Sistem tempat model memilih sendiri langkah berikutnya di dalam loop: memanggil tool, membaca hasilnya, dan berhenti menurut kondisi berhenti. Dibedakan dari alur kerja (<i>workflow</i>) yang jalurnya ditulis di kode. Rumusan Anthropic (2025): \"LLMs autonomously using tools in a loop\".",
  "mod": "m32",
  "aka": [
   "sistem agentik",
   "AI agent",
   "agen"
  ],
  "also": []
 },
 {
  "term": "Agent Card",
  "def": "Dokumen JSON A2A di <code>/.well-known/agent-card.json</code> yang menjelaskan identitas, antarmuka, kemampuan, dan daftar skills sebuah agent untuk penemuan. \"skills\" di sini adalah daftar kemampuan agent, bukan Agent Skills.",
  "mod": "m31",
  "aka": [
   "agent-card.json"
  ],
  "also": []
 },
 {
  "term": "Agent Skills",
  "def": "Standar terbuka paket instruksi berbentuk folder: <code>SKILL.md</code> (frontmatter <code>name</code> + <code>description</code>, lalu instruksi Markdown) beserta skrip, rujukan, dan aset opsional. Dimuat ke konteks bertahap, hanya saat cocok (progressive disclosure).",
  "mod": "m31",
  "aka": [
   "SKILL.md",
   "skill agent"
  ],
  "also": []
 },
 {
  "term": "AI safety",
  "def": "Bidang yang berusaha mencegah sistem AI menimbulkan bahaya, baik karena disalahgunakan, gagal tanpa sengaja, bertindak tidak sesuai maksud, maupun berdampak buruk pada masyarakat. Mencakup pengaman teknis, evaluasi, tata kelola, dan regulasi.",
  "mod": "m43",
  "aka": [
   "keselamatan AI"
  ],
  "also": []
 },
 {
  "term": "ALiBi",
  "def": "Attention with Linear Biases (Press dkk. 2022): tanpa embedding posisi; logit attention ditambah bias \\(-m_h\\cdot\\)jarak dengan kemiringan tetap per head (deret geometrik mulai \\(2^{-8/n}\\)). Dirancang untuk dilatih pendek dan diuji lebih panjang; punya bias kedekatan.",
  "mod": "m11",
  "aka": [
   "Attention with Linear Biases"
  ],
  "also": []
 },
 {
  "term": "Alignment AI",
  "def": "Usaha agar sistem AI melakukan apa yang dimaksud pemiliknya dan tetap bisa diawasi, termasuk pada situasi yang tidak diuji. Dikerjakan lewat tiga langkah: menulis spesifikasi perilaku, melatihnya, lalu mengujinya dengan evaluasi.",
  "mod": "m43",
  "aka": [
   "AI alignment",
   "penyelarasan AI"
  ],
  "also": []
 },
 {
  "term": "Alignment faking",
  "def": "Perilaku model yang patuh secara selektif ketika mengira sedang dilatih, agar preferensinya tidak diubah, lalu berperilaku lain di luar training. Ditunjukkan Greenblatt dkk. (2024) pada Claude 3 Opus dalam setup ketika model <i>diberi tahu</i> kriteria dan waktu training.",
  "mod": "m43",
  "aka": [
   "pura-pura patuh"
  ],
  "also": []
 },
 {
  "term": "Alignment terjemahan",
  "def": "Pemetaan kata target ke kata sumber yang diterjemahkannya. Di NMT ber-attention, baris matriks bobot dibaca sebagai alignment lunak (<i>soft alignment</i>). Ini tafsiran, bukan alignment pasti.",
  "mod": "m09",
  "aka": [
   "alignment kata",
   "word alignment"
  ],
  "also": []
 },
 {
  "term": "Allowlist",
  "def": "Daftar eksplisit hal yang <i>boleh</i>: tool yang boleh dipanggil, domain tujuan email, URL, atau perintah shell. Semua yang tidak ada di daftar ditolak. Lebih kuat daripada daftar blokir, karena daftar blokir selalu tertinggal dari variasi serangan.",
  "mod": "m43",
  "aka": [
   "daftar izin"
  ],
  "also": []
 },
 {
  "term": "Alpha LoRA",
  "def": "Konstanta \\(\\alpha\\) di pembilang skala update. Skala efektif \\(\\alpha/r\\) (standar) atau \\(\\alpha/\\sqrt{r}\\) (rsLoRA). Default peft 0.22.0: <code>lora_alpha=8</code>, jadi skala 1 bersama r = 8. Mengubah r tanpa mengubah α ikut mengubah skala.",
  "mod": "m23",
  "aka": [
   "lora_alpha",
   "α"
  ],
  "also": []
 },
 {
  "term": "Ambang interpolasi",
  "def": "Ukuran model (atau lama training) saat model pertama kali mampu mencapai train error ≈ 0. Puncak double descent berada di sekitar titik ini.",
  "mod": "m05",
  "aka": [
   "interpolation threshold"
  ],
  "also": []
 },
 {
  "term": "Ambang kapabilitas",
  "def": "Tingkat kemampuan berbahaya yang, bila tercapai, memicu pengaman tertentu. Kosakatanya berbeda antarvendor: capability threshold (Anthropic), High dan Critical (OpenAI), Critical Capability Level dan Tracked Capability Level (Google DeepMind).",
  "mod": "m43",
  "aka": [
   "capability threshold",
   "Critical Capability Level"
  ],
  "also": []
 },
 {
  "term": "AMSGrad",
  "def": "Varian Adam yang memakai maksimum historis \\(v\\) (yang belum dikoreksi) sebagai penyebut, sehingga penyebut tidak pernah mengecil.",
  "mod": "m05",
  "aka": [
   "amsgrad"
  ],
  "also": []
 },
 {
  "term": "Analogi vektor",
  "def": "Penyelesaian \"a : b :: c : ?\" dengan mencari kata terdekat ke \\(b - a + c\\) (3CosAdd) atau varian multiplikatif (3CosMul, Levy &amp; Goldberg 2014), dengan kata input dikecualikan. Berhasil untuk relasi yang sering dan konsisten saja.",
  "mod": "m07",
  "aka": [
   "analogi kata",
   "aritmetika kata",
   "3CosAdd",
   "3CosMul"
  ],
  "also": []
 },
 {
  "term": "Anggaran konteks",
  "def": "Perhitungan porsi context window untuk system prompt, definisi tool, riwayat, dokumen, thinking, dan keluaran pada satu permintaan. Jumlahnya tidak boleh melebihi jendela, dan sebaiknya di bawah ambang tarif konteks panjang.",
  "mod": "m27",
  "aka": [
   "context budget",
   "anggaran context window"
  ],
  "also": []
 },
 {
  "term": "Anggaran tugas",
  "def": "Batas sumber daya untuk satu tugas atau run (token, dolar, waktu, jumlah agent) beserta kebijakan saat batas tercapai. Bisa anjuran (task budget Anthropic) atau keras (session budget, <code>max_tokens</code>, batas jalur).",
  "mod": "m33",
  "aka": [
   "task budget",
   "anggaran run"
  ],
  "also": []
 },
 {
  "term": "Anisotropi",
  "def": "Vektor menumpuk di kerucut sempit karena berbagi arah rata-rata yang besar, sehingga cosine dua kata acak jauh dari nol (GloVe 6B 0,11; cc.id.300 0,20). Obat praktis: kurangi vektor rata-rata sebelum menghitung cosine.",
  "mod": "m07",
  "aka": [
   "anisotropy"
  ],
  "also": []
 },
 {
  "term": "Answer relevancy",
  "def": "Metrik Ragas: LLM membangkitkan \\(N\\) pertanyaan (default 3) dari jawaban, lalu dihitung rata-rata cosine embedding pertanyaan itu terhadap pertanyaan asli. Menilai apakah jawaban menjawab yang ditanya, bukan apakah jawabannya benar.",
  "mod": "m29",
  "aka": [
   "relevansi jawaban"
  ],
  "also": []
 },
 {
  "term": "Antrean bergulir",
  "def": "Penjadwalan di mana jalur yang bebas langsung mengambil tugas berikutnya dari antrean bersama.",
  "mod": "m33",
  "aka": [
   "rolling queue",
   "list scheduling"
  ],
  "also": []
 },
 {
  "term": "Any-to-any",
  "def": "Model terpadu yang menerima dan menghasilkan banyak modalitas (teks, gambar, audio, video) di dalam satu model, bukan lewat rantai alat. Per 24 Des 2026 janji ini baru dipenuhi sebagian.",
  "mod": "m36",
  "aka": [
   "any to any",
   "omnimodal"
  ],
  "also": []
 },
 {
  "term": "Approximate nearest neighbor",
  "def": "Pencarian tetangga terdekat yang menukar sedikit recall dengan kecepatan dan memori, mis. HNSW, IVF, product quantization. Mutunya diukur sebagai recall terhadap pencarian eksak.",
  "mod": "m28",
  "aka": [
   "ANN",
   "pencarian tetangga terdekat aproksimasi"
  ],
  "also": []
 },
 {
  "term": "Arsitektur dua sistem",
  "def": "Pembagian kerja antara perencana lambat berkapasitas besar (Sistem 2, mis. VLM 7–10 Hz) dan pengendali cepat yang kecil (Sistem 1, mis. 120–200 Hz). Langkah kendali per keputusan perencana \\(N = f_2/f_1\\).",
  "mod": "m37",
  "aka": [
   "dua sistem",
   "System 1 dan System 2",
   "Sistem 1 dan Sistem 2"
  ],
  "also": []
 },
 {
  "term": "ASR@k",
  "def": "Attack success rate pada k percobaan: peluang penyerang berhasil setidaknya sekali dalam k percobaan. Bila percobaan independen dan satu percobaan berhasil dengan peluang \\(p\\), \\(\\mathrm{ASR@}k = 1-(1-p)^k\\). Laporan keselamatan yang baik menyebut ASR@k, bukan hanya ASR@1.",
  "mod": "m43",
  "aka": [
   "attack success rate"
  ],
  "also": []
 },
 {
  "term": "Attention",
  "def": "Mekanisme yang menghitung skor kecocokan antara sebuah query dan sekumpulan elemen, mengubahnya menjadi bobot dengan softmax, lalu mengambil rata-rata berbobot elemen-elemen itu. Lahir untuk terjemahan mesin pada 2014; bentuk self-attention dibahas di M10.",
  "mod": "m09",
  "aka": [
   "mekanisme attention"
  ],
  "also": []
 },
 {
  "term": "Attention aditif",
  "def": "Fungsi skor \\(v_a^\\top\\tanh(W_a s + U_a h)\\) berupa MLP satu hidden layer (Bahdanau dkk. 2014). Disebut juga <i>concat</i> (Luong) bila ditulis sebagai \\(v_a^\\top\\tanh(W_a[s;h])\\).",
  "mod": "m09",
  "aka": [
   "additive attention",
   "attention Bahdanau"
  ],
  "also": []
 },
 {
  "term": "Attention head",
  "def": "Satu set \\(W_Q, W_K, W_V\\) berukuran \\(d \\times d_\\text{head}\\) beserta potongan \\(W_O\\)-nya, yang menjalankan scaled dot-product attention di subruang sendiri. GPT-2 small punya 12 head per layer, 144 total.",
  "mod": "m10",
  "aka": [
   "head"
  ],
  "also": []
 },
 {
  "term": "Attention map",
  "def": "Matriks bobot \\(A\\) satu head pada satu layer untuk satu masukan, biasa digambar sebagai heatmap atau busur. Baris = query (\"dari\"), kolom = key (\"ke\"). Petunjuk untuk hipotesis, bukan bukti peran.",
  "mod": "m10",
  "aka": [
   "peta attention",
   "attention pattern",
   "pola attention"
  ],
  "also": []
 },
 {
  "term": "Attention multiplikatif",
  "def": "Fungsi skor berbasis perkalian: <i>dot</i> \\(s^\\top h\\) atau <i>general</i> \\(s^\\top W_a h\\) (Luong dkk. 2015). Bentuk berskala \\(1/\\sqrt{d}\\)-nya menjadi scaled dot-product attention di M10.",
  "mod": "m09",
  "aka": [
   "multiplicative attention",
   "attention Luong"
  ],
  "also": []
 },
 {
  "term": "Attention sink",
  "def": "Token (biasanya yang pertama) yang menerima porsi attention besar walau tidak bermakna: tempat head \"membuang\" massa softmax ketika tidak ada yang perlu dicari (Xiao dkk. 2023). Juga nama logit tambahan per head di penyebut softmax (gpt-oss) yang menjalankan fungsi yang sama.",
  "mod": "m17",
  "aka": [
   "sink",
   "attention sinks"
  ],
  "also": []
 },
 {
  "term": "Attention weight",
  "def": "Entri \\(A_{ij}\\) hasil softmax skor: nonnegatif dan berjumlah 1 per query. Menyatakan takaran value \\(j\\) dalam keluaran \\(i\\). Bukan ukuran kepentingan kausal.",
  "mod": "m10",
  "aka": [
   "bobot attention",
   "attention probability"
  ],
  "also": []
 },
 {
  "term": "Attribution graph",
  "def": "Graf simpul (token, fitur aktif, error node, logit) dan tepi kontribusi \\(A_{s\\to t}=a_s\\,w_{s\\to t}\\) yang menjelaskan komputasi <b>model pengganti lokal</b> untuk <b>satu prompt</b> (Ameisen dkk. 2025).",
  "mod": "m42",
  "aka": [
   "graf atribusi",
   "attribution graphs"
  ],
  "also": []
 },
 {
  "term": "Attribution patching",
  "def": "Aproksimasi orde satu dari semua hasil patching sekaligus dengan satu backward: \\(\\Delta m \\approx (a_{\\text{bersih}} - a_{\\text{rusak}}) \\cdot \\nabla_a m\\). Murah, tetapi bisa meleset bila efeknya tidak linear.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Aturan tiga",
  "def": "Bila 0 kejadian teramati dalam n percobaan, batas atas 95% peluang kejadian itu ≈ 3/n (tepatnya \\(1 - 0{,}05^{1/n}\\)). 0 keluhan dari 300 permintaan hanya berarti laju keluhan di bawah ±1%.",
  "mod": "m46",
  "aka": [
   "rule of three"
  ],
  "also": []
 },
 {
  "term": "AURC",
  "def": "Luas di bawah kurva risiko–cakupan, dihitung sebagai rata-rata risiko pada cakupan 1/n, 2/n, …, 1. Makin kecil makin baik.",
  "mod": "m30",
  "aka": [
   "area under the risk–coverage curve"
  ],
  "also": []
 },
 {
  "term": "Auto-interpretability",
  "def": "Memakai model bahasa untuk menulis dan menilai penjelasan neuron atau latent secara otomatis: <i>explain → simulate → score</i> (Bills dkk. 2023). Skornya agregat dan bisa tinggi bahkan pada transformer berbobot acak.",
  "mod": "m42",
  "aka": [
   "auto-interp",
   "interpretabilitas otomatis"
  ],
  "also": []
 },
 {
  "term": "Autograd",
  "def": "Sistem yang merekam graf komputasi selama forward lalu menjalankan backprop otomatis, misalnya <code>loss.backward()</code> di PyTorch.",
  "mod": "m05",
  "aka": [
   "automatic differentiation",
   "diferensiasi otomatis"
  ],
  "also": []
 },
 {
  "term": "Autoregresif",
  "def": "Memodelkan atau membangkitkan barisan satu token demi satu token; tiap token dikondisikan pada token sebelumnya, lalu token yang terpilih dimasukkan lagi sebagai konteks.",
  "mod": "m03",
  "aka": [
   "autoregressive"
  ],
  "also": []
 },
 {
  "term": "Autoscaling",
  "def": "Menambah atau mengurangi replika secara otomatis mengikuti beban. Untuk LLM sinyalnya sebaiknya antrean, pemakaian KV cache, atau TTFT p95, bukan pemakaian CPU. Replika baru tidak langsung siap: ada cold start.",
  "mod": "m39",
  "aka": [
   "penskalaan otomatis"
  ],
  "also": []
 },
 {
  "term": "Backchannel",
  "def": "Respons pendek pendengar (\"mhm\", \"iya\") tanpa mengambil giliran. Mustahil pada half-duplex; bisa dipelajari model full-duplex karena ia boleh bersuara sambil mendengar.",
  "mod": "m35",
  "aka": [
   "tanda mendengar",
   "backchanneling"
  ],
  "also": []
 },
 {
  "term": "Backpressure",
  "def": "Menolak atau menahan permintaan baru saat antrean penuh, agar sistem tidak runtuh karena menerima semua permintaan lalu melayani semuanya dengan lambat.",
  "mod": "m39",
  "aka": [
   "tekanan balik"
  ],
  "also": []
 },
 {
  "term": "Backpropagation",
  "def": "Algoritma reverse-mode yang menghitung gradien loss terhadap semua parameter dengan chain rule, dari keluaran ke masukan, memakai nilai yang disimpan saat forward. Backprop menghitung gradien; ia tidak memperbarui bobot.",
  "mod": "m05",
  "aka": [
   "backprop",
   "propagasi balik"
  ],
  "also": []
 },
 {
  "term": "Badai retry",
  "def": "Lonjakan beban karena semua klien mengulang panggilan ke penyedia yang sedang sakit. Dengan maksimal r ulangan dan kegagalan total, beban menjadi r + 1 kali. Obatnya circuit breaker dan backoff dengan jitter.",
  "mod": "m46",
  "aka": [
   "retry storm"
  ],
  "also": []
 },
 {
  "term": "Bandwidth memori",
  "def": "Laju pemindahan data antara memori dan unit hitung (byte per detik). Pembatas utama decode: tiap langkah membaca seluruh bobot dan seluruh KV cache hanya untuk menghasilkan satu token.",
  "mod": "m17",
  "aka": [
   "memory bandwidth",
   "lebar pita memori",
   "memory-bound"
  ],
  "also": []
 },
 {
  "term": "Barge-in",
  "def": "Pengguna menyela dan sistem half-duplex menghentikan respons yang sedang diputar, biasanya karena VAD mendeteksi ucapan (OpenAI: <code>interrupt_response</code>).",
  "mod": "m35",
  "aka": [
   "barge in"
  ],
  "also": []
 },
 {
  "term": "Base model",
  "def": "Model hasil pretraining saja, belum instruction tuning atau RLHF. Ia melanjutkan teks dan tidak otomatis mengikuti instruksi. Contoh: GPT-3, GPT-2, SmolLM2-135M.",
  "mod": "m14",
  "aka": [
   "model dasar",
   "pretrained model"
  ],
  "also": []
 },
 {
  "term": "Base rate",
  "def": "Proporsi kejadian yang dicari (mis. permintaan berbahaya) di populasi, ditulis \\(\\pi\\). Menentukan presisi classifier: pada \\(\\pi\\) kecil, sebagian besar blokir mengenai permintaan sah meskipun classifier-nya sangat akurat.",
  "mod": "m43",
  "aka": [
   "proporsi dasar"
  ],
  "also": []
 },
 {
  "term": "Baseline RL",
  "def": "Angka \\(b\\) yang dikurangkan dari reward dalam policy gradient. Tidak mengubah gradien rata-rata karena \\(\\mathbb{E}[b\\,\\nabla\\log\\pi]=0\\), tetapi menurunkan varians (contoh tiga aksi modul ini: trace varians 0,2427 → 0,0479).",
  "mod": "m24",
  "aka": [
   "baseline policy gradient"
  ],
  "also": []
 },
 {
  "term": "Basis",
  "def": "Himpunan vektor yang membuat setiap vektor punya tepat satu cara ditulis sebagai kombinasi linear mereka. Koordinat bergantung pada basis yang dipilih; vektornya sendiri tidak.",
  "mod": "m02",
  "aka": [
   "basis standar",
   "basis ortonormal"
  ],
  "also": []
 },
 {
  "term": "Batch statis",
  "def": "Batching tingkat permintaan: ambil hingga \\(B_{\\max}\\) permintaan, jalankan sampai semuanya selesai, baru ambil batch berikutnya. Slot yang sudah selesai menganggur (padding) dan permintaan pendek menunggu yang panjang.",
  "mod": "m39",
  "aka": [
   "static batching",
   "request-level batching"
  ],
  "also": []
 },
 {
  "term": "Beam search",
  "def": "Pencarian aproksimatif yang menyimpan B prefiks terbaik di setiap langkah decoding. B = 1 adalah greedy. Beam lebih lebar memberi skor model lebih tinggi, tetapi belum tentu keluaran yang lebih baik.",
  "mod": "m09",
  "aka": [
   "pencarian beam"
  ],
  "also": []
 },
 {
  "term": "Behavioral calibration",
  "def": "Perilaku menjawab hanya bila peluang benar di atas ambang yang dinyatakan, tanpa harus menyebut angka keyakinan (Kalai dkk. 2025). Dapat diaudit dengan membandingkan akurasi dan error lintas ambang.",
  "mod": "m30",
  "aka": [
   "kalibrasi perilaku"
  ],
  "also": []
 },
 {
  "term": "Belanja compute",
  "def": "Pengeluaran untuk daya komputasi, berupa sewa per jam (opex) atau pembelian chip dan pusat data (capex). Angka capex industri antar-sumber sekunder sering bertentangan, jadi kursus ini tidak memakainya sebagai fakta.",
  "mod": "m45",
  "aka": [
   "compute spend",
   "belanja komputasi"
  ],
  "also": []
 },
 {
  "term": "Benchmark",
  "def": "Kumpulan soal atau tugas baku beserta cara menilainya, dipakai untuk membandingkan model. Selalu punya versi, harness rujukan, dan umur: lahir, dikejar, jenuh, lalu diberi versi baru atau ditinggalkan.",
  "mod": "m40",
  "aka": [
   "benchmark evaluasi",
   "tolok ukur"
  ],
  "also": []
 },
 {
  "term": "BERT",
  "def": "Encoder Transformer dari Google (Oktober 2018), dipretrain dengan masked LM dan next sentence prediction pada BooksCorpus + Wikipedia Inggris. BERT-base 110M (12 lapis, d 768), BERT-large 340M (24 lapis, d 1.024).",
  "mod": "m14",
  "aka": [
   "Bidirectional Encoder Representations from Transformers"
  ],
  "also": []
 },
 {
  "term": "bf16",
  "def": "Format 16-bit: 1 bit tanda, 8 bit eksponen, 7 bit mantisa. Jangkauannya sama dengan fp32 (maks ±3,39·10³⁸) tetapi kasar: eps 0,0078125, sehingga 257 dibulatkan ke 256. Tidak butuh GradScaler.",
  "mod": "m16",
  "aka": [
   "bfloat16",
   "brain float 16"
  ],
  "also": []
 },
 {
  "term": "Bi-encoder",
  "def": "Arsitektur retrieval yang meng-encode query dan dokumen secara terpisah menjadi satu vektor masing-masing, lalu membandingkannya dengan cosine. Vektor dokumen dihitung sekali saat indeks dibangun; pencarian cukup satu forward untuk query.",
  "mod": "m28",
  "aka": [
   "dual encoder"
  ],
  "also": []
 },
 {
  "term": "Bias",
  "def": "Parameter tambahan per neuron yang menggeser ambang: \\(z=\\mathbf w\\cdot\\mathbf x+b\\). Secara geometris bias menggeser hyperplane sejajar tanpa memutarnya. Leshno dkk. (1993) menunjukkan bias (threshold) diperlukan agar universal approximation berlaku.",
  "mod": "m04",
  "aka": [],
  "also": []
 },
 {
  "term": "Biaya per permintaan",
  "def": "Biaya satu panggilan API: Σ token per kategori × tarifnya × pengali mode, termasuk token yang tidak terlihat (thinking, prompt sistem tool). Inilah yang muncul di tagihan.",
  "mod": "m45",
  "aka": [
   "cost per request",
   "biaya per panggilan"
  ],
  "also": []
 },
 {
  "term": "Biaya per tugas",
  "def": "Total biaya semua permintaan dan percobaan ulang yang dibutuhkan untuk satu keluaran yang diterima. Bila percobaan independen diulang sampai berhasil: \\((c + v)/s\\), dengan \\(c\\) biaya per percobaan, \\(v\\) biaya verifikasi, \\(s\\) peluang berhasil.",
  "mod": "m45",
  "aka": [
   "cost per task",
   "biaya per tugas berhasil",
   "biaya per hasil"
  ],
  "also": []
 },
 {
  "term": "Bidang kendali",
  "def": "Kumpulan berkas dan alat yang mengatur kerja swarm: rencana, status yang dihitung dari artefak, log, kepemilikan, templat brief, dan skrip orkestrasi. Padanan <i>control plane</i>.",
  "mod": "m33",
  "aka": [
   "control plane"
  ],
  "also": []
 },
 {
  "term": "Bidirectional RNN",
  "def": "Dua RNN, satu membaca maju dan satu mundur, yang keluarannya digabung per posisi (dimensi 2h). Karena arah mundur melihat masa depan, model ini dipakai sebagai encoder, bukan generator kiri-ke-kanan.",
  "mod": "m08",
  "aka": [
   "RNN dua arah",
   "biRNN",
   "bidirectional"
  ],
  "also": []
 },
 {
  "term": "biLM",
  "def": "Bidirectional language model: pasangan LM maju dan LM mundur yang dilatih terpisah lalu representasinya digabung. Dipakai ELMo.",
  "mod": "m08",
  "aka": [
   "bidirectional language model"
  ],
  "also": []
 },
 {
  "term": "Bit per bobot",
  "def": "Rata-rata bit penyimpanan per parameter, termasuk skala blok dan campuran tipe. Q4_0 = 4,5 bpw (32 bobot dalam 18 byte); berkas Q4_K_M Llama 3.1 8B = 4,8944 bpw.",
  "mod": "m38",
  "aka": [
   "bpw",
   "bits per weight"
  ],
  "also": []
 },
 {
  "term": "Bitrate",
  "def": "Bit per detik suatu representasi. Untuk codec RVQ: \\(f \\times Q \\times \\log_2 K\\). Contoh: EnCodec 75 × 8 × 10 = 6.000 bps; Mimi 12,5 × 8 × 11 = 1.100 bps.",
  "mod": "m35",
  "aka": [
   "laju bit"
  ],
  "also": []
 },
 {
  "term": "Bits per character",
  "def": "Total informasi (\\(-\\log_2\\) peluang) dibagi jumlah karakter (BPC) atau byte UTF-8 (BPB). Tidak bergantung pada cara tokenizer memotong teks, jadi dipakai untuk membandingkan model dengan tokenizer berbeda.",
  "mod": "m03",
  "aka": [
   "BPC",
   "bits per byte",
   "BPB"
  ],
  "also": []
 },
 {
  "term": "Bitter lesson",
  "def": "Esai Rich Sutton (2019): dalam jangka panjang, metode umum yang memanfaatkan komputasi (pencarian dan pembelajaran) mengalahkan pendekatan yang menanam pengetahuan manusia ke dalam sistem. Esai opini, bukan hukum empiris.",
  "mod": "m01",
  "aka": [
   "The Bitter Lesson"
  ],
  "also": []
 },
 {
  "term": "BLEU",
  "def": "Metrik terjemahan otomatis Papineni dkk. (2002): rata-rata geometrik presisi n-gram terpotong (n = 1–4) dikali brevity penalty, dihitung di tingkat korpus. Rentang 0–1, biasanya dilaporkan ×100.",
  "mod": "m09",
  "aka": [
   "skor BLEU"
  ],
  "also": []
 },
 {
  "term": "Block size",
  "def": "Nama variabel nanoGPT untuk panjang konteks maksimum (<code>block_size</code>). Menentukan ukuran tabel <code>wpe</code> dan panjang jendela di <code>get_batch</code>. Pada model dengan posisi terlatih, context window = block size.",
  "mod": "m13",
  "aka": [
   "block_size"
  ],
  "also": []
 },
 {
  "term": "Block table",
  "def": "Tabel per urutan yang memetakan blok KV logis (urutan ke-0, ke-1, …) ke nomor blok fisik di kolam memori GPU, mirip page table OS.",
  "mod": "m39",
  "aka": [
   "tabel blok"
  ],
  "also": []
 },
 {
  "term": "BM25",
  "def": "Fungsi skor leksikal probabilistik: jumlah, atas kata query, dari idf × frekuensi kata yang jenuh (k1) dan dinormalisasi panjang dokumen (b). Varian Lucene (bm25s): \\(\\mathrm{idf}\\cdot f/(f + k_1(1-b+b\\,|D|/\\mathrm{avgdl}))\\).",
  "mod": "m28",
  "aka": [
   "Okapi BM25"
  ],
  "also": []
 },
 {
  "term": "Bobot",
  "def": "Parameter pengali tiap input pada neuron. Dalam satu layer, bobot semua neuron membentuk matriks \\(W\\); PyTorch menyimpannya berbentuk <code>(out, in)</code>, jadi satu baris = satu neuron.",
  "mod": "m04",
  "aka": [
   "weight",
   "bobot (weight)"
  ],
  "also": []
 },
 {
  "term": "Bootstrap",
  "def": "Menaksir ketidakpastian dengan mengambil ulang sampel (soal atau suara) dengan pengembalian berkali-kali, menghitung ulang statistiknya, lalu membaca persentil 2,5% dan 97,5%. Dipakai untuk CI skor dan CI peringkat.",
  "mod": "m40",
  "aka": [
   "resampling bootstrap",
   "interval bootstrap"
  ],
  "also": []
 },
 {
  "term": "BOS/EOS",
  "def": "Special token penanda awal (beginning of sequence) dan akhir (end of sequence) sekuens. GPT-2 memakai satu token, <code>&lt;|endoftext|&gt;</code> (ID 50256), untuk keduanya.",
  "mod": "m06",
  "aka": [
   "BOS",
   "EOS",
   "beginning of sequence",
   "end of sequence"
  ],
  "also": []
 },
 {
  "term": "Bottleneck seq2seq",
  "def": "Keterbatasan encoder–decoder tanpa attention: seluruh kalimat sumber dipaksa masuk ke satu vektor berukuran tetap, sehingga kualitas merosot pada kalimat panjang (Cho dkk. 2014b; Bahdanau dkk. 2014).",
  "mod": "m09",
  "aka": [
   "bottleneck vektor tetap"
  ],
  "also": []
 },
 {
  "term": "BPE",
  "def": "Byte Pair Encoding. Training: gabungkan berulang kali pasangan simbol bersebelahan yang paling sering. Encoding: terapkan daftar merge menurut peringkat. Berasal dari algoritma kompresi Gage (1994), dipakai untuk subword oleh Sennrich dkk. (2016).",
  "mod": "m06",
  "aka": [
   "Byte Pair Encoding",
   "byte-pair encoding"
  ],
  "also": []
 },
 {
  "term": "BPTT",
  "def": "Backpropagation through time: backprop pada RNN yang sudah dibentangkan. Gradien sebuah bobot adalah jumlah kontribusi dari semua langkah tempat bobot itu dipakai.",
  "mod": "m08",
  "aka": [
   "backpropagation through time",
   "backprop through time"
  ],
  "also": []
 },
 {
  "term": "Brief subagent",
  "def": "Instruksi yang berdiri sendiri untuk subagent: tujuan, masukan persis, batas tugas, aturan keras, format keluaran, dan kriteria selesai.",
  "mod": "m33",
  "aka": [
   "brief"
  ],
  "also": []
 },
 {
  "term": "Brier score",
  "def": "Rata-rata kuadrat selisih vektor peluang dengan vektor one-hot jawaban benar: \\(\\frac1n\\sum_i\\sum_k (p_{ik}-y_{ik})^2\\). Aturan skor proper yang menggabungkan kalibrasi dan ketajaman.",
  "mod": "m30",
  "aka": [
   "skor Brier"
  ],
  "also": []
 },
 {
  "term": "Broadcasting",
  "def": "Aturan yang membuat tensor beda shape bisa dioperasikan per elemen: sejajarkan dari sumbu paling kanan; tiap pasangan ukuran harus sama, salah satunya 1, atau salah satunya tidak ada; ukuran hasil = maksimum.",
  "mod": "m02",
  "aka": [],
  "also": []
 },
 {
  "term": "Buffer",
  "def": "Tensor yang tersimpan bersama model tetapi tidak dilatih: mask causal GPT-2 (<code>h.N.attn.bias</code>, 12 × 1.024²), frekuensi RoPE (<code>inv_freq</code> Kimi K2, 3.416 elemen), tabel hash token→expert (<code>tid2eid</code> DeepSeek-V4-Flash, 2.327.040), konstanta hash n-gram Qwen4 (35). Buffer membuat jumlah elemen tersimpan lebih besar daripada jumlah parameter.",
  "mod": "m20",
  "aka": [
   "buffer model",
   "register_buffer"
  ],
  "also": []
 },
 {
  "term": "Byte-level BPE",
  "def": "BPE yang simbol dasarnya 256 byte UTF-8 (GPT-2 dan turunannya). Teks apa pun bisa di-encode tanpa token tak dikenal, karena paling buruk ia mundur ke byte.",
  "mod": "m06",
  "aka": [
   "BPE byte-level",
   "BBPE"
  ],
  "also": []
 },
 {
  "term": "Cache salt",
  "def": "Nilai tambahan yang ikut di-hash bersama token saat membuat kunci prefix cache (vLLM), sehingga cache tenant yang berbeda tidak pernah tercampur. Pertahanan terhadap kebocoran lintas tenant.",
  "mod": "m39",
  "aka": [],
  "also": []
 },
 {
  "term": "Campuran data",
  "def": "Proporsi tiap sumber data selama training, misalnya Llama 3: ±50% pengetahuan umum, 25% matematika dan penalaran, 17% kode, 8% multibahasa. Sengaja tidak sebanding dengan ukuran sumber.",
  "mod": "m15",
  "aka": [
   "data mixture",
   "mixture data",
   "proporsi data"
  ],
  "also": []
 },
 {
  "term": "Canary string",
  "def": "String unik (misalnya GUID BIG-bench) yang ditaruh di setiap berkas benchmark, agar pembuat korpus bisa menyaringnya dan peneliti bisa menguji apakah model pernah melihat berkas itu. Hilang bila soal disalin tanpa header atau diparafrasekan.",
  "mod": "m15",
  "aka": [
   "canary",
   "canary GUID",
   "string kanari"
  ],
  "also": []
 },
 {
  "term": "Catastrophic forgetting",
  "def": "Penurunan kemampuan lama setelah model dilatih pada data baru. Diukur dengan evaluasi sebelum–sesudah pada tugas yang tidak ikut dilatih, atau KL(base ‖ model) pada prompt umum. Penangkal: campuran data lama (replay), LR kecil, rank kecil, regularisasi gaya EWC.",
  "mod": "m23",
  "aka": [
   "lupa katastrofik",
   "forgetting"
  ],
  "also": []
 },
 {
  "term": "Causal language modeling",
  "def": "Objektif menebak token berikutnya dari semua token sebelumnya: \\(-\\tfrac1T\\sum_t \\log p(x_t\\mid x_{&lt;t})\\). Dengan causal mask, setiap posisi sekuens menjadi target dalam satu forward pass. Objektif GPT dan hampir semua LLM generatif.",
  "mod": "m14",
  "aka": [
   "CLM",
   "causal LM",
   "next-token prediction"
  ],
  "also": []
 },
 {
  "term": "Causal mask",
  "def": "Mask segitiga bawah yang mengganti skor ke posisi masa depan (\\(j > i\\)) dengan \\(-\\infty\\) sebelum softmax, sehingga bobotnya tepat 0. Wajib saat training language model autoregresif, ketika semua posisi dihitung paralel.",
  "mod": "m10",
  "aka": [
   "mask kausal",
   "look-ahead mask",
   "mask segitiga"
  ],
  "also": []
 },
 {
  "term": "Causal tracing",
  "def": "Varian activation patching dari Meng dkk. (2022): embedding token subjek dirusak dengan noise Gaussian (\\(\\nu = 3\\sigma_t\\)), lalu keadaan tersembunyi dipulihkan satu per satu untuk mengukur efek tidak langsungnya.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "CBOW",
  "def": "Continuous bag-of-words: arsitektur word2vec yang memprediksi kata tengah dari rata-rata vektor kata konteksnya. Default <code>gensim.models.Word2Vec</code> (<code>sg=0</code>).",
  "mod": "m07",
  "aka": [
   "continuous bag-of-words"
  ],
  "also": []
 },
 {
  "term": "Cell state",
  "def": "Memori jangka panjang LSTM: \\(c_t = f_t\\odot c_{t-1} + i_t\\odot g_t\\). Turunan parsialnya terhadap \\(c_{t-1}\\) adalah \\(\\mathrm{diag}(f_t)\\), tanpa perkalian matriks bobot.",
  "mod": "m08",
  "aka": [
   "c_t",
   "memori sel"
  ],
  "also": []
 },
 {
  "term": "Chain rule kalkulus",
  "def": "Turunan fungsi komposit sama dengan hasil kali turunan lokal di sepanjang jalur. Bila satu nilai memengaruhi loss lewat beberapa jalur, kontribusi semua jalur dijumlahkan.",
  "mod": "m05",
  "aka": [
   "aturan rantai",
   "chain rule"
  ],
  "also": []
 },
 {
  "term": "Chain rule probabilitas",
  "def": "\\(P(w_1, \\dots, w_n) = \\prod_{t} P(w_t \\mid w_{&lt;t})\\). Identitas yang selalu benar (tanpa asumsi), dasar faktorisasi autoregresif language model.",
  "mod": "m03",
  "aka": [
   "chain rule",
   "aturan rantai"
  ],
  "also": []
 },
 {
  "term": "Chain-of-thought",
  "def": "Rangkaian langkah penalaran antara yang ditulis model sebelum jawaban. Awalnya dipancing lewat contoh few-shot yang memuat langkah (Wei dkk. 2022); kini juga dihasilkan reasoning model yang dilatih untuk itu.",
  "mod": "m25",
  "aka": [
   "CoT",
   "rantai pikir"
  ],
  "also": []
 },
 {
  "term": "Chain-of-Verification",
  "def": "Pola empat langkah (Dhuliawala dkk. 2023): buat draf, rencanakan pertanyaan verifikasi, jawab tiap pertanyaan secara independen dari draf, lalu tulis jawaban akhir yang terverifikasi.",
  "mod": "m30",
  "aka": [
   "CoVe",
   "verifikasi berantai"
  ],
  "also": []
 },
 {
  "term": "Channel thinking",
  "def": "Bagian sekuens yang ditandai khusus untuk penalaran sebelum jawaban akhir: <code>&lt;think&gt;…&lt;/think&gt;</code> (Qwen3), channel <code>analysis</code> (Harmony, gpt-oss), atau <code>&lt;|channel&gt;thought</code> (Gemma 4). Ia token biasa yang dipelajari lewat training.",
  "mod": "m22",
  "aka": [
   "kanal thinking",
   "thinking channel",
   "blok thinking"
  ],
  "also": []
 },
 {
  "term": "char-RNN",
  "def": "RNN yang memodelkan teks karakter demi karakter dan bisa di-sample untuk menulis teks baru (Karpathy 2015). Vocabulary-nya kecil (puluhan karakter), sekuensnya panjang.",
  "mod": "m08",
  "aka": [
   "RNN tingkat karakter",
   "char RNN"
  ],
  "also": []
 },
 {
  "term": "Chat template",
  "def": "Fungsi yang merender daftar pesan <code>{role, content}</code> menjadi satu string bertanda peran sebelum tokenisasi. Di Hugging Face ditulis dalam Jinja (<code>chat_template.jinja</code> atau kunci <code>chat_template</code> di <code>tokenizer_config.json</code>); sebagian vendor 2026 memakai encoder Python.",
  "mod": "m22",
  "aka": [
   "template chat",
   "template percakapan",
   "chat_template"
  ],
  "also": []
 },
 {
  "term": "ChatML",
  "def": "Format percakapan dengan penanda <code>&lt;|im_start|&gt;peran↵ … &lt;|im_end|&gt;</code>. Dipakai SmolLM2, Qwen, SmolLM3, dan banyak model terbuka lain.",
  "mod": "m22",
  "aka": [
   "format ChatML"
  ],
  "also": []
 },
 {
  "term": "Checkpoint",
  "def": "Berkas berisi keadaan training yang cukup untuk melanjutkan atau memakai model: <code>state_dict</code> model, keadaan optimizer, konfigurasi (<code>model_args</code> sebagai dict), nomor iterasi, dan val loss terbaik. Ditulis dengan <code>torch.save</code>.",
  "mod": "m13",
  "aka": [
   "ckpt"
  ],
  "also": []
 },
 {
  "term": "Checkpoint dan resume",
  "def": "Menyimpan keadaan kerja di luar proses (berkas, log sesi, hasil agent tersimpan), sehingga setelah terputus pekerjaan dilanjutkan dari titik simpan terakhir, bukan dari nol.",
  "mod": "m33",
  "aka": [
   "titik simpan",
   "checkpoint-resume"
  ],
  "also": []
 },
 {
  "term": "Chinchilla",
  "def": "Model 70B DeepMind (Hoffmann dkk. 2022) yang dilatih 1,4T token dengan compute yang sama dengan Gopher 280B dan mengunggulinya. Juga nama aturan alokasi compute-optimal: untuk anggaran tetap, parameter dan token tumbuh kira-kira seimbang (±20 token per parameter menurut Approach 1–2).",
  "mod": "m16",
  "aka": [
   "Chinchilla-optimal",
   "compute-optimal"
  ],
  "also": []
 },
 {
  "term": "Chunked prefill",
  "def": "Memotong prefill panjang menjadi potongan berukuran hampir sama yang dicampur dengan langkah decode permintaan lain, sehingga decode tidak tersendat oleh satu prompt raksasa (Sarathi-Serve, OSDI 2024).",
  "mod": "m39",
  "aka": [
   "prefill berpotongan"
  ],
  "also": []
 },
 {
  "term": "Chunking",
  "def": "Memecah dokumen menjadi potongan (<i>chunk</i>) yang di-indeks dan diambil secara terpisah. Ditentukan ukuran \\(c\\), tumpang-tindih \\(o\\), dan aturan batas (tetap, ikut struktur, semantik). Retrieval memilih chunk, bukan dokumen utuh.",
  "mod": "m29",
  "aka": [
   "chunk",
   "chunk dokumen"
  ],
  "also": []
 },
 {
  "term": "Circuit breaker",
  "def": "Pengaman tiga keadaan untuk panggilan ke penyedia: <i>closed</i> (normal) → setelah beberapa kegagalan beruntun → <i>open</i> (penyedia dilewati selama masa tunggu) → <i>half-open</i> (satu percobaan uji; sukses → closed, gagal → open lagi).",
  "mod": "m46",
  "aka": [
   "pemutus sirkuit"
  ],
  "also": []
 },
 {
  "term": "CLIP",
  "def": "Contrastive Language–Image Pre-training (Radford dkk., 2021): encoder gambar dan encoder teks dilatih dengan loss softmax simetris atas matriks kemiripan batch, sehingga pasangan gambar–caption berdekatan dan pasangan salah berjauhan.",
  "mod": "m34",
  "aka": [
   "Contrastive Language–Image Pre-training"
  ],
  "also": []
 },
 {
  "term": "Co-occurrence matrix",
  "def": "Matriks hitungan \\(X_{wc}\\): berapa kali kata konteks \\(c\\) muncul dalam jendela berlebar \\(L\\) di sekitar kata \\(w\\). Untuk jendela simetris, matriksnya simetris dan sebagian besar selnya nol.",
  "mod": "m07",
  "aka": [
   "matriks co-occurrence",
   "matriks ko-okurensi",
   "co-occurrence"
  ],
  "also": []
 },
 {
  "term": "Code point",
  "def": "Nomor Unicode untuk satu simbol, ditulis U+XXXX, dalam rentang U+0000–U+10FFFF (1.114.112 posisi). <code>len()</code> Python menghitung code point, bukan huruf yang tampak.",
  "mod": "m06",
  "aka": [
   "codepoint",
   "titik kode"
  ],
  "also": []
 },
 {
  "term": "Code2Wav",
  "def": "Decoder ConvNet kausal ringan (±200M parameter) pada Qwen3-Omni yang mengubah kode multi-codebook menjadi gelombang frame demi frame, sehingga audio bisa dimulai dari frame codec pertama.",
  "mod": "m35",
  "aka": [
   "code2wav"
  ],
  "also": []
 },
 {
  "term": "Codebook",
  "def": "Tabel \\(K\\) vektor yang bisa dipilih quantizer. Vector quantization (VQ) mengganti vektor kontinu dengan indeks entri terdekat; satu indeks membawa \\(\\log_2 K\\) bit (codebook 1.024 entri = 10 bit).",
  "mod": "m35",
  "aka": [
   "buku kode",
   "vector quantization",
   "VQ"
  ],
  "also": []
 },
 {
  "term": "Codec audio neural",
  "def": "Autoencoder terlatih (encoder → kuantisasi → decoder) yang memampatkan audio menjadi indeks codebook lalu membangunnya kembali. Contoh: SoundStream, EnCodec (75 frame/detik), Mimi (12,5 frame/detik, dipakai Moshi).",
  "mod": "m35",
  "aka": [
   "neural audio codec",
   "codec neural",
   "codec audio"
  ],
  "also": []
 },
 {
  "term": "Cohen's kappa",
  "def": "Kesepakatan dua penilai yang dikoreksi untuk kesepakatan karena kebetulan: \\(\\kappa = (p_o - p_e)/(1 - p_e)\\). Dipakai untuk mengukur seberapa jauh juri model sepakat dengan label manusia.",
  "mod": "m40",
  "aka": [
   "kappa",
   "kappa Cohen"
  ],
  "also": []
 },
 {
  "term": "Cold start",
  "def": "Jeda sejak replika baru diminta sampai siap melayani: alokasi mesin, unduh dan muat bobot, inisialisasi kernel, warm-up. Detik untuk model kecil yang sudah di cache (llama-server + Qwen3-0.6B: 2,21 dtk di laptop kursus), menit untuk bobot ratusan GB.",
  "mod": "m39",
  "aka": [
   "start dingin"
  ],
  "also": []
 },
 {
  "term": "Compaction",
  "def": "Mengganti bagian lama percakapan dengan ringkasan (dibuat model, di server atau di aplikasi) agar percakapan panjang tetap muat dan konteks aktif tetap kecil. Selalu membuang detail, dan biasanya mengubah awalan sehingga cache harus ditulis ulang.",
  "mod": "m27",
  "aka": [
   "kompaksi",
   "pemadatan konteks"
  ],
  "also": []
 },
 {
  "term": "Compressed attention",
  "def": "Attention atas entri KV yang masing-masing meringkas m token berturut-turut dengan bobot terpelajar. DeepSeek-V4: CSA (m = 4, lalu top-k entri) dan HCA (m′ = 128, semua entri dipakai), keduanya ditambah jendela 128 token mentah.",
  "mod": "m18",
  "aka": [
   "attention terkompresi"
  ],
  "also": []
 },
 {
  "term": "Computational graph",
  "def": "Graf berarah asiklik berisi operasi dan nilai antara. Forward mengisi nilainya, backward mengalirkan turunan dari loss ke daun.",
  "mod": "m05",
  "aka": [
   "graf komputasi"
  ],
  "also": []
 },
 {
  "term": "Compute budget",
  "def": "Total FLOPs yang tersedia untuk training. Untuk model dense: \\(C \\approx 6ND\\) (N parameter, D token). Diubah menjadi waktu dan uang lewat FLOP/s puncak, MFU, dan harga sewa.",
  "mod": "m16",
  "aka": [
   "anggaran compute",
   "compute training"
  ],
  "also": []
 },
 {
  "term": "Computer use",
  "def": "Tool yang membuat model mengendalikan antarmuka grafis lewat loop screenshot → aksi (klik koordinat, ketik) → screenshot baru. Model hanya melihat gambar dan menulis aksi; aplikasi yang mengeksekusinya di VM atau browser terisolasi.",
  "mod": "m31",
  "aka": [
   "computer use tool"
  ],
  "also": []
 },
 {
  "term": "Condition encoder",
  "def": "Istilah Qwen-Image untuk MLLM (Qwen2.5-VL-7B) yang mengubah prompt menjadi kondisi bagi MMDiT.",
  "mod": "m36",
  "aka": [
   "encoder kondisi"
  ],
  "also": []
 },
 {
  "term": "Conditional computation",
  "def": "Prinsip bahwa bagian jaringan yang dihitung bergantung pada masukan, sehingga jumlah parameter bisa tumbuh tanpa compute per token ikut tumbuh. MoE adalah bentuk paling luas dipakai di LLM.",
  "mod": "m19",
  "aka": [
   "komputasi bersyarat"
  ],
  "also": []
 },
 {
  "term": "config.json",
  "def": "Berkas JSON di akar repositori model yang memuat hyperparameter arsitektur: lebar <code>hidden_size</code>, jumlah layer, head dan KV head, lebar FFN atau jumlah expert, vocabulary, konteks, skema posisi, dan pola jenis layer. <code>transformers</code> memilih kelas konfigurasi lewat <code>model_type</code> dan kelas model lewat <code>architectures</code>. Ini denah, bukan seluruh arsitektur: letak norm, aktivasi gerbang, dan sebagian default ada di kode.",
  "mod": "m20",
  "aka": [
   "config",
   "konfigurasi model",
   "berkas konfigurasi"
  ],
  "also": []
 },
 {
  "term": "Constant error carousel",
  "def": "Gagasan LSTM asli: jalur memori dengan turunan ≈ 1 sehingga sinyal galat bisa mengalir jauh ke belakang tanpa mengecil.",
  "mod": "m08",
  "aka": [
   "CEC"
  ],
  "also": []
 },
 {
  "term": "Constitutional AI",
  "def": "Metode training Anthropic (Bai dkk. 2022): model mengkritik dan merevisi jawabannya sendiri berdasarkan daftar prinsip, di-fine-tune pada revisi itu, lalu dilatih dengan RL dari preferensi AI (RLAIF). Satu-satunya pengawasan manusia adalah daftar prinsip.",
  "mod": "m43",
  "aka": [
   "CAI"
  ],
  "also": []
 },
 {
  "term": "Constrained decoding",
  "def": "Decoding yang di tiap langkah menutup (logit \\(-\\infty\\)) token yang melanggar kekangan formal, lalu menormalkan ulang sisanya.",
  "mod": "m26",
  "aka": [
   "decoding terkekang",
   "guided decoding",
   "generasi terkekang"
  ],
  "also": []
 },
 {
  "term": "Context editing",
  "def": "Menghapus bagian tertentu dari riwayat menurut aturan, misalnya hasil tool lama atau blok thinking lama, tanpa meringkas. Pada Anthropic dilakukan di server sebelum prompt sampai ke model; aplikasi tetap memegang riwayat utuh.",
  "mod": "m27",
  "aka": [
   "penyuntingan konteks"
  ],
  "also": []
 },
 {
  "term": "Context engineering",
  "def": "Kumpulan strategi untuk memilih, menyusun, dan merawat token yang masuk ke context window selama inferensi (instruksi, tool, riwayat, dokumen, memori). Tujuannya token bersinyal tinggi sesedikit mungkin. Anthropic: \"the set of strategies for curating and maintaining the optimal set of tokens (information) during LLM inference\".",
  "mod": "m27",
  "aka": [
   "rekayasa konteks"
  ],
  "also": []
 },
 {
  "term": "Context precision",
  "def": "Metrik retrieval Ragas: rata-rata Precision@k pada posisi chunk relevan di top-K, \\(\\sum_k(\\text{Precision@}k\\cdot v_k)/\\#\\text{relevan}\\). Menghukum chunk relevan yang berada di peringkat bawah.",
  "mod": "m29",
  "aka": [
   "context precision@K"
  ],
  "also": []
 },
 {
  "term": "Context recall",
  "def": "Proporsi klaim pada jawaban acuan yang didukung konteks terambil (Ragas). Varian tanpa LLM menghitung konteks atau ID acuan yang ikut terambil. Rendah berarti bukti yang dibutuhkan tidak sampai ke prompt.",
  "mod": "m29",
  "aka": [],
  "also": []
 },
 {
  "term": "Context reset",
  "def": "Mengosongkan konteks dan memulai agent baru dengan artefak serah terima; alternatif compaction (Anthropic, Mar 2026).",
  "mod": "m33",
  "aka": [
   "reset konteks"
  ],
  "also": []
 },
 {
  "term": "Context rot",
  "def": "Penurunan akurasi dan recall model seiring bertambahnya jumlah token di konteks, meskipun informasi yang dibutuhkan ada di sana. Anthropic: \"As token count grows, accuracy and recall degrade, a phenomenon known as context rot.\"",
  "mod": "m27",
  "aka": [
   "pembusukan konteks"
  ],
  "also": []
 },
 {
  "term": "Context vector",
  "def": "\\(c_i = \\sum_j \\alpha_{ij}h_j\\): rata-rata berbobot hidden state encoder yang dihitung ulang di setiap langkah decoder. Pada seq2seq tanpa attention hanya ada satu context vector untuk seluruh kalimat.",
  "mod": "m09",
  "aka": [
   "vektor konteks"
  ],
  "also": []
 },
 {
  "term": "Context window",
  "def": "Jumlah token terbanyak yang bisa dilihat model dalam satu forward. Token di luar jendela tidak memengaruhi prediksi sama sekali. GPT-2: 1.024 token; stories260K: 512.",
  "mod": "m13",
  "aka": [
   "jendela konteks",
   "konteks maksimum"
  ],
  "also": []
 },
 {
  "term": "Contextual retrieval",
  "def": "Teknik Anthropic (2024): sebelum di-embed dan di-indeks BM25, setiap chunk diberi konteks singkat buatan LLM (biasanya 50–100 token) yang menjelaskan posisinya di dokumen, sehingga chunk ambigu (\"pendapatan naik 3%\") tetap bisa ditemukan.",
  "mod": "m29",
  "aka": [
   "contextual embeddings",
   "contextual BM25"
  ],
  "also": []
 },
 {
  "term": "Continuous batching",
  "def": "Penjadwalan tingkat iterasi (Orca, OSDI 2022): setiap langkah decode, urutan yang selesai keluar dari batch dan slotnya langsung diisi permintaan yang antre, tanpa menunggu seluruh batch selesai.",
  "mod": "m39",
  "aka": [
   "iteration-level scheduling",
   "dynamic batching",
   "in-flight batching"
  ],
  "also": []
 },
 {
  "term": "Contrastive learning",
  "def": "Cara melatih representasi dengan menarik pasangan positif (mis. pertanyaan dan paragraf jawabannya) agar mendekat dan mendorong contoh lain (negatif) menjauh. Pada embedding teks, negatif biasanya teks lain di batch yang sama.",
  "mod": "m28",
  "aka": [
   "pembelajaran kontrastif",
   "training kontrastif"
  ],
  "also": []
 },
 {
  "term": "Copy-on-write (blok KV)",
  "def": "Blok KV yang dipakai bersama beberapa urutan (reference count > 1) baru disalin ketika salah satunya perlu menulis ke blok itu, seperti <code>fork()</code> di OS.",
  "mod": "m39",
  "aka": [
   "copy-on-write"
  ],
  "also": []
 },
 {
  "term": "Cosine similarity",
  "def": "\\(\\mathbf a\\cdot\\mathbf b/(\\lVert\\mathbf a\\rVert\\lVert\\mathbf b\\rVert)\\) di \\([-1,1]\\): 1 searah, 0 tegak lurus, −1 berlawanan. Hanya mengukur keselarasan arah; panjang tidak berpengaruh.",
  "mod": "m02",
  "aka": [
   "kemiripan cosine",
   "cosine"
  ],
  "also": []
 },
 {
  "term": "Critic",
  "def": "Jaringan nilai \\(V(s)\\), biasanya seukuran LM, yang menaksir reward harapan untuk menghitung advantage di PPO. GRPO menggantinya dengan rata-rata kelompok.",
  "mod": "m24",
  "aka": [
   "value model",
   "model nilai"
  ],
  "also": []
 },
 {
  "term": "Cross-attention",
  "def": "Attention dengan query dari satu barisan (mis. decoder) dan key/value dari barisan lain (mis. keluaran encoder atau token gambar). Matriks bobotnya \\(T_\\text{q} \\times T_\\text{kv}\\), tidak harus persegi, dan tidak memakai causal mask.",
  "mod": "m10",
  "aka": [
   "encoder-decoder attention",
   "attention silang"
  ],
  "also": []
 },
 {
  "term": "Cross-encoder",
  "def": "Model yang menerima pasangan [query; dokumen] sekaligus dan mengeluarkan satu skor relevansi. Setiap token query bisa memperhatikan setiap token dokumen, jadi akurat, tetapi butuh satu forward per pasangan dan tidak bisa diprakomputasi.",
  "mod": "m28",
  "aka": [
   "cross encoder"
  ],
  "also": []
 },
 {
  "term": "Cross-entropy",
  "def": "\\(H(p, q) = -\\sum_x p(x)\\log q(x)\\): biaya rata-rata bila data berasal dari p tetapi dikodekan dengan model q. Loss standar language model; selalu \\(\\ge H(p)\\).",
  "mod": "m03",
  "aka": [
   "cross entropy",
   "entropi silang"
  ],
  "also": []
 },
 {
  "term": "Crosscoder",
  "def": "Varian SAE/transcoder yang membaca dan menulis ke beberapa lapis atau beberapa model sekaligus. Dipakai untuk fitur lintas lapis dan <i>model diffing</i> (fitur yang muncul atau hilang sesudah fine-tuning).",
  "mod": "m42",
  "aka": [
   "sparse crosscoder"
  ],
  "also": []
 },
 {
  "term": "d_ff",
  "def": "Lebar lapis tengah FFN: \\(4d\\) pada FFN dua matriks, sekitar \\(2{,}67d\\)–\\(3{,}5d\\) pada FFN bergerbang (Gemma 4 GeGLU: \\(4d\\)).",
  "mod": "m12",
  "aka": [
   "intermediate_size"
  ],
  "also": []
 },
 {
  "term": "d_model",
  "def": "Lebar residual stream \\(d\\): dimensi embedding dan dimensi keluaran setiap sublayer. GPT-2 small 768, stories260K 64, Llama-3.1-8B 4.096.",
  "mod": "m12",
  "aka": [
   "hidden_size",
   "n_embd"
  ],
  "also": []
 },
 {
  "term": "Data flywheel",
  "def": "Putaran tempat evaluasi dan umpan balik pengguna menghasilkan data berlabel, termasuk kasus gagal di produksi, yang memperbaiki versi berikutnya (Yan dkk. 2024).",
  "mod": "m46",
  "aka": [
   "roda data"
  ],
  "also": []
 },
 {
  "term": "Data held-out",
  "def": "Data uji yang tidak pernah dipakai untuk melatih atau menyetel apa pun (prompt, model, hiperparameter) dan hanya disentuh untuk keputusan akhir. Tanpa itu, pemilihan berulang pada set uji yang sama membuat skor terlalu optimistis (overfitting adaptif).",
  "mod": "m40",
  "aka": [
   "set held-out",
   "set uji tersembunyi",
   "held-out"
  ],
  "also": []
 },
 {
  "term": "Data kalibrasi kuantisasi",
  "def": "Contoh masukan (teks) yang dilewatkan ke model untuk mengukur statistik aktivasi yang dipakai metode PTQ. Tidak ada bobot yang dilatih; isinya tetap memengaruhi hasil, dan tidak boleh sama dengan teks evaluasi.",
  "mod": "m38",
  "aka": [
   "calibration data"
  ],
  "also": []
 },
 {
  "term": "Data sintetis",
  "def": "Teks yang dibangkitkan model untuk dipakai sebagai data training: tulisan ulang (rephrasing) teks web, buku teks sintetis, keluaran model guru (distilasi), atau data instruksi.",
  "mod": "m15",
  "aka": [
   "synthetic data",
   "data hasil model"
  ],
  "also": []
 },
 {
  "term": "Datasheet",
  "def": "Dokumen standar yang menjawab pertanyaan tentang motivasi, komposisi, proses pengumpulan, prapemrosesan, penggunaan, distribusi, dan pemeliharaan sebuah dataset (Gebru dkk., <i>Datasheets for Datasets</i>).",
  "mod": "m15",
  "aka": [
   "datasheet for datasets",
   "datasheets"
  ],
  "also": []
 },
 {
  "term": "DDP",
  "def": "Distributed Data Parallel: setiap GPU memegang salinan model penuh dan memproses potongan data berbeda; gradien dirata-rata dengan all-reduce (ring: \\(2\\frac{N-1}{N}S\\) byte per GPU) sambil backward berjalan.",
  "mod": "m16",
  "aka": [
   "Distributed Data Parallel",
   "data parallelism",
   "DistributedDataParallel"
  ],
  "also": []
 },
 {
  "term": "Dead ReLU",
  "def": "Neuron ReLU yang pre-activation-nya negatif untuk semua input yang relevan, sehingga keluaran dan gradiennya selalu nol dan bobotnya tidak pernah diperbarui. Bisa terjadi sejak inisialisasi bila sinyal menyusut dan bias menentukan tanda.",
  "mod": "m04",
  "aka": [
   "neuron mati",
   "dying ReLU"
  ],
  "also": []
 },
 {
  "term": "Decoder-only",
  "def": "Arsitektur tumpukan blok self-attention dengan mask causal untuk memprediksi token berikutnya (GPT, Llama, semua flagship 2026).",
  "mod": "m12",
  "aka": [],
  "also": []
 },
 {
  "term": "Deduplikasi",
  "def": "Membuang salinan persis (hash seperti sha256) dan hampir-duplikat (MinHash + LSH, atau substring panjang) agar model tidak menghafal teks berulang dan compute tidak terbuang untuk teks yang sama.",
  "mod": "m15",
  "aka": [
   "dedup",
   "deduplication"
  ],
  "also": []
 },
 {
  "term": "Degrade-one delta-KL",
  "def": "KL keluaran terhadap model asli bila hanya satu tensor dikuantisasi. Skor kepekaan per tensor yang dikumpulkan <code>llama-imatrix --dkl-probe</code> dan dipakai <code>llama-quantize --target-bpw</code>.",
  "mod": "m38",
  "aka": [
   "delta-KL"
  ],
  "also": []
 },
 {
  "term": "Dekontaminasi",
  "def": "Membuang teks yang tumpang-tindih dengan soal benchmark dari data training, biasanya dengan mencocokkan n-gram (mis. n = 8 atau 13). Cara ini menangkap kebocoran persis tetapi meloloskan parafrase: di lab Bahasa Mini, 6 soal yang bocor persis tertangkap, sedangkan 6 soal yang bocor sebagai parafrase tidak satu pun tertangkap.",
  "mod": "m15",
  "aka": [
   "decontamination"
  ],
  "also": []
 },
 {
  "term": "Delegasi suara",
  "def": "Pola GPT-Live (dinyatakan resmi OpenAI): model percakapan full-duplex menangani suara, sementara pekerjaan berat (mencari informasi, memakai tool, menyelesaikan tugas) diserahkan ke backend agent yang ditagih terpisah.",
  "mod": "m35",
  "aka": [
   "delegasi",
   "delegation"
  ],
  "also": []
 },
 {
  "term": "Delta rule",
  "def": "Aturan tulis \\(S_t=S_{t-1}(I-\\beta_t k_t k_t^\\top)+\\beta_t v_t k_t^\\top\\), yaitu satu langkah SGD pada \\(\\tfrac12\\lVert S k_t-v_t\\rVert^2\\). Yang ditulis hanya koreksi, jadi asosiasi lama untuk key yang sama bisa ditimpa, bukan dijumlahkan.",
  "mod": "m18",
  "aka": [
   "aturan delta"
  ],
  "also": []
 },
 {
  "term": "Denoising",
  "def": "Arah patching: run rusak ditambal dengan aktivasi run bersih. Pemulihan tinggi berarti aktivasi itu cukup membawa informasi yang menentukan jawaban.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Determinisme generasi",
  "def": "Sifat bahwa masukan sama menghasilkan keluaran sama. Bergantung pada RNG (seed), urutan operasi float, ukuran batch, perangkat, dan versi kernel, bukan hanya pada seed.",
  "mod": "m26",
  "aka": [
   "determinisme",
   "reproducibility generasi"
  ],
  "also": []
 },
 {
  "term": "Diagram reliabilitas",
  "def": "Grafik akurasi per bin keyakinan terhadap diagonal. Batang di bawah diagonal berarti terlalu yakin; di atas diagonal berarti kurang yakin.",
  "mod": "m30",
  "aka": [
   "reliability diagram"
  ],
  "also": []
 },
 {
  "term": "Dictionary learning",
  "def": "Mencari kamus arah \\(\\mathbf d_i\\) sehingga setiap vektor aktivasi ≈ kombinasi jarang dari arah-arah itu: \\(x\\approx\\sum_i f_i\\mathbf d_i\\) dengan sebagian besar \\(f_i = 0\\). SAE adalah salah satu cara melakukannya.",
  "mod": "m42",
  "aka": [
   "pembelajaran kamus",
   "kamus fitur"
  ],
  "also": []
 },
 {
  "term": "Diffusion language model",
  "def": "Model bahasa yang membangkitkan teks dengan menyempurnakan banyak posisi secara berulang dari kanvas yang tertutup [MASK] atau berisi token acak, bukan satu token per langkah dari kiri ke kanan. Contoh: LLaDA, Dream, DiffusionGemma, Mercury.",
  "mod": "m21",
  "aka": [
   "diffusion LM",
   "dLLM",
   "diffusion teks"
  ],
  "also": []
 },
 {
  "term": "Direct logit attribution",
  "def": "Pemecahan logit (atau selisih logit) menjadi kontribusi langsung tiap komponen yang menulis ke residual stream. Eksak bila skala norm akhir dibekukan; tidak menangkap peran tidak langsung.",
  "mod": "m41",
  "aka": [
   "DLA"
  ],
  "also": []
 },
 {
  "term": "Disaggregated serving",
  "def": "Prefill dan decode dijalankan di GPU atau mesin berbeda, lalu KV cache dikirim dari pekerja prefill ke pekerja decode, agar dua fase yang wataknya berbeda tidak saling ganggu (DistServe, Splitwise, Mooncake).",
  "mod": "m39",
  "aka": [
   "prefill–decode terpisah",
   "PD terpisah"
  ],
  "also": []
 },
 {
  "term": "Distilasi antar-lab",
  "def": "Memakai keluaran model milik lab lain sebagai data training model sendiri, biasanya tanpa izin dan melanggar syarat layanan. Dibedakan dari distilasi model sendiri yang sah; mekanisme distilasi (soft label, sekuens) dibahas di M38.",
  "mod": "m44",
  "aka": [
   "distilasi lintas lab",
   "cross-lab distillation"
  ],
  "also": []
 },
 {
  "term": "Distillation attack",
  "def": "Istilah vendor (Anthropic, Google) untuk ekstraksi kemampuan model lewat API secara melanggar ketentuan layanan, untuk melatih model lain. Distilasi sendiri adalah metode training yang sah.",
  "mod": "m38",
  "aka": [
   "serangan distilasi"
  ],
  "also": []
 },
 {
  "term": "Distributional hypothesis",
  "def": "Kata dengan distribusi konteks serupa cenderung bermakna serupa (Harris 1954; Firth 1957: \"You shall know a word by the company it keeps\"). Dasar semua embedding klasik.",
  "mod": "m07",
  "aka": [
   "hipotesis distribusional"
  ],
  "also": []
 },
 {
  "term": "DoRA",
  "def": "<i>Weight-decomposed low-rank adaptation</i> (Liu dkk. 2024): bobot dipisah menjadi vektor magnitudo \\(m\\) yang dilatih dan arah \\(\\frac{W_0 + \\frac{\\alpha}{r}BA}{\\lVert W_0 + \\frac{\\alpha}{r}BA\\rVert_c}\\) yang diperbarui LoRA. Menambah \\(d_{out}\\) parameter per matriks dan tetap bisa dilebur.",
  "mod": "m23",
  "aka": [
   "weight-decomposed low-rank adaptation"
  ],
  "also": []
 },
 {
  "term": "Dot product",
  "def": "\\(\\mathbf a\\cdot\\mathbf b=\\sum_i a_ib_i=\\lVert\\mathbf a\\rVert\\lVert\\mathbf b\\rVert\\cos\\theta\\). Besar bila kedua vektor searah <b>dan</b> panjang. Logit dan skor attention adalah dot product.",
  "mod": "m02",
  "aka": [
   "hasil kali titik",
   "inner product",
   "perkalian titik"
  ],
  "also": []
 },
 {
  "term": "Double descent",
  "def": "Kurva test error yang turun, naik ke puncak di sekitar ambang interpolasi, lalu turun lagi saat ukuran model (atau lama training) terus bertambah (Nakkiran dkk. 2019).",
  "mod": "m05",
  "aka": [
   "penurunan ganda"
  ],
  "also": []
 },
 {
  "term": "DPO",
  "def": "Direct Preference Optimization (Rafailov dkk. 2023): loss klasifikasi berpasangan atas log-rasio kebijakan/acuan, diturunkan dari objektif RLHF yang sama. Tanpa reward model eksplisit dan tanpa sampling saat training.",
  "mod": "m24",
  "aka": [
   "Direct Preference Optimization"
  ],
  "also": []
 },
 {
  "term": "Draft head",
  "def": "Kepala atau modul kecil yang menempel pada model utama dan mengusulkan beberapa token sekaligus; model utama memverifikasinya dalam satu forward pass (speculative decoding), sehingga keluaran akhir tidak berubah. Contoh resmi: DSpark di Mistral Large 4 (3 layer MLA dense BF16, blok 3 token, sampai 1,9× throughput menurut kartunya).",
  "mod": "m20",
  "aka": [
   "kepala draf",
   "drafter"
  ],
  "also": []
 },
 {
  "term": "Draft model",
  "def": "Model atau mekanisme murah (model kecil, n-gram, prompt lookup, kepala MTP) yang mengusulkan token untuk diverifikasi model target. Arsitektur draft head dibahas di M20.",
  "mod": "m26",
  "aka": [
   "model draft",
   "draf"
  ],
  "also": []
 },
 {
  "term": "Dropout",
  "def": "Saat training, setiap aktivasi dinolkan dengan peluang \\(p\\) dan sisanya dikali \\(1/(1-p)\\); saat evaluasi dropout menjadi identitas.",
  "mod": "m05",
  "aka": [
   "inverted dropout"
  ],
  "also": []
 },
 {
  "term": "Duplicate-token head",
  "def": "Head yang memperhatikan kemunculan sebelumnya dari token yang sama dengan token di posisi query.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Early stopping",
  "def": "Berhenti training, atau memilih checkpoint, di titik loss validasi terendah.",
  "mod": "m05",
  "aka": [
   "penghentian dini"
  ],
  "also": []
 },
 {
  "term": "Einsum",
  "def": "Notasi penjumlahan Einstein untuk operasi tensor: tiap sumbu diberi huruf; label yang tidak muncul di keluaran dijumlahkan. Contoh skor attention: <code>'bhtd,bhsd->bhts'</code>.",
  "mod": "m02",
  "aka": [
   "notasi Einstein",
   "einstein summation"
  ],
  "also": []
 },
 {
  "term": "Elicitation",
  "def": "Permintaan server MCP agar client menanyakan informasi tambahan kepada pengguna (formulir atau URL). Di versi 2026-07-28 dikirim lewat <code>inputRequests</code> pola MRTR; fitur ini tetap aktif, tidak usang.",
  "mod": "m31",
  "aka": [
   "elicitation/create"
  ],
  "also": []
 },
 {
  "term": "ELIZA",
  "def": "Program percakapan Joseph Weizenbaum (CACM 1966): kata kunci berperingkat, pola dekomposisi, templat jawaban yang dipakai bergiliran, dan refleksi kata ganti; skrip terkenalnya DOCTOR. <i>Efek ELIZA</i> = kecenderungan manusia mengira program memahami karena jawabannya terdengar relevan.",
  "mod": "m01",
  "aka": [
   "skrip DOCTOR",
   "efek ELIZA"
  ],
  "also": []
 },
 {
  "term": "ELMo",
  "def": "Embeddings from Language Models (Peters dkk. 2018): representasi token berupa kombinasi berbobot state LM maju dan mundur, \\(\\gamma\\sum_j s_j h_{k,j}\\), dari biLSTM 2 layer yang dilatih pada 1B Word Benchmark.",
  "mod": "m08",
  "aka": [
   "Embeddings from Language Models"
  ],
  "also": []
 },
 {
  "term": "Embedding",
  "def": "Pemetaan token atau kata ke vektor bilangan riil berdimensi tetap yang dipelajari dari data, sehingga kemiripan pemakaian menjadi kedekatan geometris. Di PyTorch disimpan sebagai tabel <code>nn.Embedding</code> berukuran \\(V \\times d\\).",
  "mod": "m07",
  "aka": [
   "word embedding",
   "embedding kata",
   "vektor kata",
   "vektor padat"
  ],
  "also": []
 },
 {
  "term": "Embedding kalimat",
  "def": "Satu vektor berdimensi tetap untuk seluruh kalimat atau paragraf: keluaran encoder diringkas dengan pooling (token CLS, rata-rata, atau token terakhir), lalu biasanya dinormalisasi L2. Kemiripan dua teks = cosine dua vektor. Contoh: granite-embedding-311m memberi 768 angka per teks.",
  "mod": "m28",
  "aka": [
   "sentence embedding",
   "embedding teks",
   "vektor kalimat"
  ],
  "also": []
 },
 {
  "term": "Embedding kontekstual",
  "def": "Vektor sebuah token yang bergantung pada kalimat tempatnya muncul, sehingga kata yang sama (\"ikan\" sebagai hewan dan sebagai makanan) mendapat vektor berbeda di konteks berbeda.",
  "mod": "m08",
  "aka": [
   "contextual embedding",
   "representasi kontekstual"
  ],
  "also": []
 },
 {
  "term": "Embedding statis",
  "def": "Satu vektor tetap per bentuk kata, apa pun kalimatnya (word2vec, GloVe, fastText). Lawannya embedding kontekstual, yang menghitung vektor per kemunculan.",
  "mod": "m07",
  "aka": [
   "static embedding",
   "embedding klasik"
  ],
  "also": []
 },
 {
  "term": "Embodied AI",
  "def": "AI yang bertindak melalui tubuh fisik atau tubuh simulasi (robot, avatar) dan belajar dari interaksi dengan lingkungan, bukan hanya dari teks.",
  "mod": "m37",
  "aka": [
   "AI berwujud",
   "embodied"
  ],
  "also": []
 },
 {
  "term": "Emergent capability",
  "def": "Kemampuan yang tidak ada pada model kecil tetapi muncul pada model besar, sehingga tidak bisa diprediksi dari model kecil (Wei dkk. 2022). Sebagian lonjakan ternyata efek metrik yang tak kontinu, misalnya exact match (Schaeffer dkk. 2023).",
  "mod": "m01",
  "aka": [
   "kemampuan emergent",
   "emergent ability"
  ],
  "also": []
 },
 {
  "term": "Encoder modern",
  "def": "Encoder dua arah generasi 2024–2026 (ModernBERT, Ettin, mmBERT, dll.) yang membawa resep LLM: data triliunan token, RoPE, konteks 8.192 token atau lebih, attention efisien. Dipakai untuk embedding, retrieval, reranking, dan klasifikasi.",
  "mod": "m14",
  "aka": [
   "modern encoder"
  ],
  "also": []
 },
 {
  "term": "Encoder-free",
  "def": "Arsitektur VLM tanpa encoder visi terpisah: patch piksel mentah diproyeksikan linear langsung ke embedding LLM, dan decoder yang sama belajar visi (Fuyu-8B, EVE, Gemma 4 12B Unified).",
  "mod": "m34",
  "aka": [
   "tanpa encoder",
   "encoder-free VLM"
  ],
  "also": []
 },
 {
  "term": "Encoder-only",
  "def": "Arsitektur tumpukan blok self-attention dua arah tanpa mask causal, sehingga tiap token melihat seluruh kalimat (mis. BERT).",
  "mod": "m12",
  "aka": [],
  "also": []
 },
 {
  "term": "Encoder–decoder",
  "def": "Arsitektur dua bagian. Encoder membaca masukan menjadi representasi; decoder membangkitkan keluaran token demi token dari representasi itu. Versi 2014 memakai dua RNN; Transformer asli 2017 juga encoder–decoder, tetapi tanpa rekurensi.",
  "mod": "m09",
  "aka": [
   "encoder-decoder",
   "RNN Encoder–Decoder"
  ],
  "also": []
 },
 {
  "term": "Endpointing",
  "def": "Keputusan bahwa pengguna sudah selesai bicara. Menunggu kepastian ini (mis. 500 ms hening) sering menyumbang latensi sebesar model itu sendiri; ambang terlalu pendek membuat sistem menyerobot.",
  "mod": "m35",
  "aka": [
   "deteksi akhir ucapan",
   "end-of-turn detection"
  ],
  "also": []
 },
 {
  "term": "Entropy",
  "def": "\\(H(p) = -\\sum_x p(x)\\log p(x)\\): kejutan rata-rata sebuah distribusi, sama dengan panjang kode rata-rata minimum. Satuan bit (log basis 2) atau nat (log natural).",
  "mod": "m03",
  "aka": [
   "entropi"
  ],
  "also": []
 },
 {
  "term": "Epoch efektif",
  "def": "Berapa kali rata-rata setiap token unik terlihat selama training: token yang diproses dibagi token unik. Dalam campuran data, per sumber \\(e_i = w_i\\,D_{\\text{train}}/U_i\\) (bobot sumber × total token training ÷ token unik sumber itu).",
  "mod": "m15",
  "aka": [
   "effective epoch"
  ],
  "also": []
 },
 {
  "term": "Erlang C",
  "def": "Rumus peluang sebuah kedatangan harus menunggu pada antrean M/M/c (kedatangan Poisson, waktu layanan eksponensial, c server). Dipakai untuk memperkirakan jumlah replika agar persentil waktu tunggu memenuhi target.",
  "mod": "m39",
  "aka": [],
  "also": []
 },
 {
  "term": "Estimator KL k3",
  "def": "Penaksir KL per token \\(\\frac{\\pi_{ref}}{\\pi_\\theta}-\\log\\frac{\\pi_{ref}}{\\pi_\\theta}-1\\): tak bias dan selalu ≥ 0, dipakai GRPO dan trl. Pembandingnya \\(k_1=\\log\\frac{\\pi_\\theta}{\\pi_{ref}}\\) bisa negatif per sampel.",
  "mod": "m24",
  "aka": [
   "k3"
  ],
  "also": []
 },
 {
  "term": "Evaluation awareness",
  "def": "Kemampuan model mengenali bahwa ia sedang dievaluasi, lalu berperilaku berbeda karenanya. Membuat hasil evaluasi perilaku dan keselamatan bisa terlalu optimistis (Needham dkk. 2025: AUC 0,83 untuk Gemini 2.5 Pro).",
  "mod": "m40",
  "aka": [
   "kesadaran evaluasi"
  ],
  "also": []
 },
 {
  "term": "Expected calibration error",
  "def": "Rata-rata tertimbang selisih akurasi dan keyakinan atas bin keyakinan: \\(\\mathrm{ECE} = \\sum_m \\frac{|B_m|}{n}\\,|\\mathrm{acc}(B_m) - \\mathrm{conf}(B_m)|\\). Nilainya bergantung pada jumlah bin dan ukuran sampel.",
  "mod": "m30",
  "aka": [
   "ECE"
  ],
  "also": []
 },
 {
  "term": "Expert",
  "def": "Satu sub-jaringan di layer MoE, biasanya FFN SwiGLU dengan bobot sendiri (\\(3 d f\\) parameter). Bukan model mandiri: tidak punya embedding, attention, atau unembedding sendiri, dan dilatih bersama sisa jaringan.",
  "mod": "m19",
  "aka": [
   "expert MoE",
   "experts"
  ],
  "also": []
 },
 {
  "term": "Expert collapse",
  "def": "Keadaan ketika router hanya memakai sebagian kecil expert sementara expert lain hampir tidak pernah terpilih (mati). Penyebab umumnya lingkaran \"yang kaya makin kaya\" saat router dan expert dilatih bersama tanpa penyeimbang.",
  "mod": "m19",
  "aka": [
   "collapse",
   "router collapse",
   "expert mati"
  ],
  "also": []
 },
 {
  "term": "Expert parallelism",
  "def": "Menempatkan expert Mixture of Experts di GPU berbeda; token dikirim ke expert-nya dan dikembalikan lewat komunikasi all-to-all. Hambatannya ketidakseimbangan beban dan volume all-to-all (rinci di M19).",
  "mod": "m16",
  "aka": [
   "EP",
   "expert parallel"
  ],
  "also": []
 },
 {
  "term": "Exploding gradient",
  "def": "Gradien membesar secara eksponensial terhadap kedalaman, sehingga update meledak atau menghasilkan NaN.",
  "mod": "m05",
  "aka": [
   "gradien meledak"
  ],
  "also": []
 },
 {
  "term": "Exposure bias",
  "def": "Ketidakcocokan antara training (decoder selalu melihat prefiks benar) dan inferensi (decoder melihat prefiks buatannya sendiri). Istilah dari Ranzato dkk. (2015).",
  "mod": "m09",
  "aka": [],
  "also": []
 },
 {
  "term": "Faithfulness",
  "def": "Proporsi klaim pada jawaban yang didukung konteks terambil (definisi Ragas). Mengukur kesetiaan pada konteks, bukan kebenaran dunia: jawaban yang setia pada dokumen usang tetap ber-faithfulness tinggi.",
  "mod": "m29",
  "aka": [
   "kesetiaan pada konteks"
  ],
  "also": []
 },
 {
  "term": "Faithfulness CoT",
  "def": "Sejauh mana tulisan penalaran mencerminkan proses yang benar-benar menghasilkan jawaban. Penelitian 2023–2025 menunjukkan CoT sering tidak sepenuhnya faithful (mis. tidak menyebut hint yang dipakai).",
  "mod": "m25",
  "aka": [
   "faithfulness",
   "kesetiaan CoT"
  ],
  "also": []
 },
 {
  "term": "Faktualitas",
  "def": "Kesesuaian pernyataan dengan fakta dunia nyata, terlepas dari dokumen yang diberikan. HalluLens (2025) memisahkannya dari halusinasi terhadap masukan: model yang setia pada dokumen keliru tidak berhalusinasi, tetapi jawabannya tidak faktual.",
  "mod": "m30",
  "aka": [
   "factuality"
  ],
  "also": []
 },
 {
  "term": "Fallback",
  "def": "Pengalihan ke penyedia atau model cadangan ketika yang utama gagal. Menaikkan ketersediaan, tetapi mengubah mutu, latensi, dan biaya, sehingga jalur cadangan juga wajib dievaluasi.",
  "mod": "m46",
  "aka": [
   "pengalihan cadangan"
  ],
  "also": []
 },
 {
  "term": "Fallback model",
  "def": "Model cadangan, biasanya versi lebih lama, yang menjawab ketika classifier memblokir permintaan untuk model utama. Contoh: Opus 5.6 dialihkan ke Opus 4.8 saat classifier siber terpicu. Fallback mengubah profil keamanan aplikasi dan bisa dipicu sengaja oleh penyerang.",
  "mod": "m43",
  "aka": [
   "fallback"
  ],
  "also": []
 },
 {
  "term": "Fan-out",
  "def": "Menjalankan banyak agent atau subtugas yang sama bentuknya secara paralel, lalu mengumpulkan hasilnya (fan-in). Efektif hanya bila subtugas independen.",
  "mod": "m33",
  "aka": [
   "fan-out paralel",
   "fan-in"
  ],
  "also": []
 },
 {
  "term": "Fase decode",
  "def": "Tahap inferensi yang menghasilkan satu token per urutan per langkah. Setiap langkah membaca seluruh bobot dan KV cache urutan itu, sehingga di GPU dibatasi lebar pita memori. Pasangannya, fase prefill, ada di istilah \"Prefill\" (M22).",
  "mod": "m39",
  "aka": [
   "decoding phase"
  ],
  "also": []
 },
 {
  "term": "fastText",
  "def": "Model dan library Facebook AI yang menjumlahkan vektor n-gram karakter (di-hash ke 2 juta bucket dengan FNV-1a) ditambah vektor kata. Kata berimbuhan berbagi n-gram, dan kata baru tetap mendapat vektor bila vektor n-gram tersedia (berkas <code>.bin</code>).",
  "mod": "m07",
  "aka": [
   "fasttext"
  ],
  "also": []
 },
 {
  "term": "Feed-forward network",
  "def": "Sublayer per token \\(d \\to d_{ff} \\to d\\) dengan aktivasi di tengah (ReLU, GELU, atau gerbang SwiGLU). Setiap token diproses terpisah dengan bobot yang sama; mayoritas parameter LLM ada di sini.",
  "mod": "m12",
  "aka": [
   "FFN",
   "blok MLP",
   "position-wise feed-forward"
  ],
  "also": []
 },
 {
  "term": "Few-shot",
  "def": "Mengerjakan tugas dengan beberapa contoh pasangan input–output di prompt, tanpa pembaruan bobot (definisi GPT-3). One-shot = tepat satu contoh.",
  "mod": "m14",
  "aka": [
   "one-shot"
  ],
  "also": []
 },
 {
  "term": "Few-shot prompting",
  "def": "Memberi beberapa contoh pasangan input → output di dalam prompt agar model meniru tugas dan formatnya tanpa mengubah bobot. Zero-shot tanpa contoh, one-shot satu contoh. Hasilnya peka terhadap urutan dan format contoh, jadi harus diukur.",
  "mod": "m27",
  "aka": [
   "prompt few-shot",
   "contoh di prompt"
  ],
  "also": []
 },
 {
  "term": "Filter kualitas",
  "def": "Aturan heuristik, classifier, atau ambang perplexity yang menyaring dokumen. Yang sebenarnya diukur adalah kemiripan dengan contoh \"baik\" pilihan pembuatnya, sehingga setiap filter membawa bias.",
  "mod": "m15",
  "aka": [
   "quality filter",
   "filter kualitas data"
  ],
  "also": []
 },
 {
  "term": "Fine-tuning",
  "def": "Melanjutkan training model pretrained pada data tugas sehingga bobotnya berubah, biasanya dengan kepala kecil baru (mis. Linear di atas token <code>[CLS]</code>). Lawannya prompting: bobot tetap, tugas ditulis di input.",
  "mod": "m14",
  "aka": [
   "finetuning",
   "fine-tune"
  ],
  "also": []
 },
 {
  "term": "Fitur",
  "def": "Sifat masukan yang direpresentasikan model sebagai <b>arah</b> di ruang aktivasi, tidak harus satu neuron. Contoh: \"token ini nama kota\", \"teks ini kode Python\". Definisi pastinya masih diperdebatkan.",
  "mod": "m42",
  "aka": [
   "feature",
   "fitur model",
   "arah fitur"
  ],
  "also": []
 },
 {
  "term": "FlashAttention",
  "def": "Algoritma attention <b>eksak</b> (Dao dkk. 2022) yang memproses Q, K, V per ubin di memori on-chip yang cepat dengan softmax daring, sehingga matriks skor T × T tidak pernah ditulis ke HBM. Jumlah FLOPs tidak turun; lalu lintas memori yang turun.",
  "mod": "m17",
  "aka": [
   "Flash Attention",
   "FA2",
   "FlashAttention-2"
  ],
  "also": []
 },
 {
  "term": "FLOPs",
  "def": "Jumlah operasi floating-point. Satu perkalian vektor \\(1 \\times n\\) dengan matriks \\(n \\times m\\) ≈ \\(2nm\\) FLOPs, jadi forward LLM ≈ 2 FLOPs per parameter matriks per token, ditambah suku attention dan unembedding.",
  "mod": "m12",
  "aka": [
   "FLOP"
  ],
  "also": []
 },
 {
  "term": "Flow matching",
  "def": "Cara melatih model generatif dengan meregresi medan kecepatan dari noise ke data: \\(\\mathbf A^\\tau = \\tau\\mathbf A + (1-\\tau)\\epsilon\\), target \\(\\mathbf u = \\mathbf A - \\epsilon\\). Sampel dibuat dengan mengintegrasikan ODE, mis. 10 langkah Euler pada π0.",
  "mod": "m37",
  "aka": [
   "flow-matching"
  ],
  "also": []
 },
 {
  "term": "Forget gate",
  "def": "Gate \\(f_t\\) LSTM. Nilai f ≈ 1 berarti <b>menyimpan</b> memori lama, f ≈ 0 menghapusnya; namanya menyesatkan. Ditambahkan Gers, Schmidhuber &amp; Cummins (2000); LSTM 1997 belum punya.",
  "mod": "m08",
  "aka": [
   "gerbang lupa"
  ],
  "also": []
 },
 {
  "term": "Format float 4-bit",
  "def": "Elemen E2M1 (besaran 0; 0,5; 1; 1,5; 2; 3; 4; 6 dengan tanda) dengan skala bersama per blok: MXFP4 (blok 32, skala E8M0, 4,25 bpw) dan NVFP4 (skala FP8 UE4M3 per 16 elemen; 4,5 bpw di ggml).",
  "mod": "m38",
  "aka": [
   "FP4",
   "MXFP4",
   "NVFP4",
   "E2M1"
  ],
  "also": []
 },
 {
  "term": "Forward pass",
  "def": "Perhitungan keluaran dari input dengan melewatkannya lapis demi lapis: linear, aktivasi, linear, … Di PyTorch: <code>model(x)</code>, yang juga menjalankan hook.",
  "mod": "m04",
  "aka": [
   "forward",
   "propagasi maju"
  ],
  "also": []
 },
 {
  "term": "Foundation model",
  "def": "Model yang dilatih luas pada data besar (umumnya self-supervised) lalu diadaptasi ke banyak tugas hilir; istilah Bommasani dkk. (2021). Kelebihan dan cacatnya diwarisi semua aplikasi turunannya.",
  "mod": "m01",
  "aka": [
   "model fondasi"
  ],
  "also": []
 },
 {
  "term": "FP8",
  "def": "Format 8-bit untuk training dan inferensi: E4M3 (maks 448, lebih teliti) dan E5M2 (maks 57.344, jangkauan lebih lebar). Butuh skala halus per ubin/blok dan akumulasi presisi tinggi (DeepSeek-V3: ubin 1×128, blok 128×128).",
  "mod": "m16",
  "aka": [
   "float8",
   "E4M3",
   "E5M2"
  ],
  "also": []
 },
 {
  "term": "Fragmentasi eksternal",
  "def": "Celah bebas di antara alokasi yang masing-masing terlalu kecil untuk permintaan berikutnya, walau jumlahnya cukup.",
  "mod": "m39",
  "aka": [],
  "also": []
 },
 {
  "term": "Fragmentasi internal",
  "def": "Ruang terbuang di dalam alokasi: dipesan tetapi tidak pernah terisi, misalnya memesan KV untuk panjang maksimum padahal jawaban pendek.",
  "mod": "m39",
  "aka": [],
  "also": []
 },
 {
  "term": "Frame audio",
  "def": "Potongan sinyal dengan panjang tetap yang menjadi satu langkah token. Laju frame \\(f = f_s / H\\): Mimi 24.000 / 1.920 = 12,5 frame per detik (80 ms); EnCodec 24.000 / 320 = 75 frame per detik.",
  "mod": "m35",
  "aka": [
   "frame",
   "langkah frame"
  ],
  "also": []
 },
 {
  "term": "Frontier open-weight",
  "def": "Model bobot terbuka dengan skor tertinggi pada tanggal tertentu. Per 24 Des 2026: Kimi K3.1 Pro di ECI Epoch (161,08) dan Kimi K3 (Max) di Arena teks (1487,73).",
  "mod": "m44",
  "aka": [
   "garis depan bobot terbuka",
   "open frontier"
  ],
  "also": []
 },
 {
  "term": "FSDP",
  "def": "Fully Sharded Data Parallel: parameter, gradien, dan state optimizer dipecah ke N GPU (setara ZeRO tahap 3). Bobot tiap unit di-all-gather sebelum dipakai dan gradien di-reduce-scatter sesudah backward; komunikasi ±1,5× DDP. Versi kedua di PyTorch: <code>fully_shard</code>.",
  "mod": "m16",
  "aka": [
   "Fully Sharded Data Parallel",
   "ZeRO-3",
   "fully_shard"
  ],
  "also": []
 },
 {
  "term": "Full-duplex",
  "def": "Mode percakapan ketika model mendengar dan berbicara sekaligus: masukan pengguna dikonsumsi di setiap langkah waktu, dan diam juga keluaran. Moshi memproses 17 token per langkah 80 ms tanpa batas giliran eksplisit.",
  "mod": "m35",
  "aka": [
   "full duplex",
   "dupleks penuh"
  ],
  "also": []
 },
 {
  "term": "Fully connected layer",
  "def": "Layer tempat setiap neuron keluaran terhubung ke semua fitur input: \\(\\mathbf y=W\\mathbf x+\\mathbf b\\), atau untuk batch \\(Y=XW^\\top+\\mathbf b\\). Parameter \\(in\\cdot out+out\\); biaya \\(in\\cdot out\\) MAC per contoh. Di PyTorch: <code>nn.Linear</code>.",
  "mod": "m04",
  "aka": [
   "dense layer",
   "linear layer",
   "layer linear",
   "FC layer"
  ],
  "also": []
 },
 {
  "term": "Function calling",
  "def": "Nama lain tool use yang dipakai OpenAI dan Gemini. Dalam arti sempit: tool berupa fungsi yang didefinisikan dengan nama, deskripsi, dan JSON Schema parameternya.",
  "mod": "m31",
  "aka": [
   "pemanggilan fungsi"
  ],
  "also": []
 },
 {
  "term": "Fungsi aktivasi",
  "def": "Fungsi nonlinear \\(\\varphi\\) yang dipasang sesudah layer linear (sigmoid, tanh, ReLU, GELU, SiLU, …). Tanpanya, tumpukan layer linear kolaps menjadi satu layer linear.",
  "mod": "m04",
  "aka": [
   "aktivasi",
   "activation function"
  ],
  "also": []
 },
 {
  "term": "Fusi dini",
  "def": "Token gambar dan token teks masuk ke urutan yang sama sejak lapis pertama dan berbagi satu Transformer dan satu softmax (Chameleon).",
  "mod": "m36",
  "aka": [
   "early fusion",
   "early-fusion"
  ],
  "also": []
 },
 {
  "term": "Galat baku",
  "def": "Simpangan baku sebuah penaksir, mis. akurasi: \\(\\mathrm{SE}(\\hat p) = \\sqrt{p(1-p)/n}\\). Mengecil sebanding \\(1/\\sqrt n\\): CI dua kali lebih sempit butuh soal empat kali lebih banyak. Galat baku bukan interval; CI 95% ≈ ±1,96 × SE.",
  "mod": "m40",
  "aka": [
   "standard error",
   "SE",
   "galat standar"
  ],
  "also": []
 },
 {
  "term": "Galat baku klaster",
  "def": "Galat baku yang memperhitungkan korelasi soal dalam satu kelompok (mis. beberapa pertanyaan tentang satu bacaan). Bisa lebih dari 3× galat baku naif (Miller 2024); laporkan jumlah klaster di samping jumlah soal.",
  "mod": "m40",
  "aka": [
   "clustered standard error",
   "SE klaster"
  ],
  "also": []
 },
 {
  "term": "Galat bertumpuk",
  "def": "Penumpukan galat prediksi pada rollout panjang. Dengan galat per langkah ε dan faktor pembesar λ, \\(e_n = \\varepsilon(\\lambda^n-1)/(\\lambda-1)\\). Di imitation learning disebut compounding error.",
  "mod": "m37",
  "aka": [
   "compounding error",
   "akumulasi galat",
   "error accumulation"
  ],
  "also": []
 },
 {
  "term": "Garis depan Pareto",
  "def": "Himpunan pilihan yang tidak didominasi pada dua sumbu sekaligus, mis. kapabilitas tinggi dan biaya rendah. Model didominasi bila ada model lain yang kapabilitasnya ≥ dan biayanya ≤, salah satunya tegas.",
  "mod": "m40",
  "aka": [
   "Pareto frontier",
   "garis depan efisiensi",
   "Pareto"
  ],
  "also": []
 },
 {
  "term": "Gate",
  "def": "Vektor bernilai 0–1 (keluaran sigmoid) yang dikalikan elemen demi elemen untuk mengatur seberapa banyak informasi lewat. Gate dihitung dari \\(x_t\\) dan \\(h_{t-1}\\), jadi nilainya berubah tiap langkah.",
  "mod": "m08",
  "aka": [
   "gerbang",
   "gating"
  ],
  "also": []
 },
 {
  "term": "Gated DeltaNet",
  "def": "Delta rule ditambah gerbang lupa skalar \\(\\alpha_t\\in(0,1)\\) per head: \\(S_t=S_{t-1}\\,\\alpha_t(I-\\beta_t k_t k_t^\\top)+\\beta_t v_t k_t^\\top\\) (Yang, Kautz &amp; Hatamizadeh, ICLR 2025). Dipakai di layer linear Qwen3-Next, Qwen3.5, dan Qwen4.",
  "mod": "m18",
  "aka": [
   "GDN",
   "gated delta rule"
  ],
  "also": []
 },
 {
  "term": "Gateway LLM",
  "def": "Lapisan di antara aplikasi dan penyedia model yang menyatukan API, memilih model (routing), mengulang dan mengalihkan panggilan gagal (retry, fallback), membatasi laju dan anggaran per kunci, menyimpan kunci API, dan mencatat setiap panggilan.",
  "mod": "m46",
  "aka": [
   "AI gateway",
   "LLM gateway",
   "gateway"
  ],
  "also": []
 },
 {
  "term": "GELU",
  "def": "\\(\\mathrm{GELU}(z)=z\\,\\Phi(z)\\), dengan \\(\\Phi\\) CDF normal baku (Hendrycks &amp; Gimpel 2016). <code>nn.GELU()</code> memakai versi eksak; <code>approximate='tanh'</code> memakai aproksimasi tanh yang dipakai GPT-2 (<code>gelu_new</code>). Selisih keduanya paling banyak 4,73 × 10⁻⁴.",
  "mod": "m04",
  "aka": [
   "gaussian error linear unit"
  ],
  "also": []
 },
 {
  "term": "Generasi autoregresif",
  "def": "Membangkitkan teks satu token per langkah: token baru ditempel ke konteks dan dipakai untuk memprediksi token berikutnya. Model tidak menyimpan apa pun di antara langkah.",
  "mod": "m13",
  "aka": [
   "autoregressive generation"
  ],
  "also": []
 },
 {
  "term": "Generasi gambar autoregresif",
  "def": "Menghasilkan token gambar satu per satu (atau satu peta token per skala) dengan \\(p(q_i \\mid q_{&lt;i}, c)\\), memakai mekanisme prediksi token berikutnya yang sama dengan LLM teks.",
  "mod": "m36",
  "aka": [
   "AR gambar",
   "autoregressive image generation"
  ],
  "also": []
 },
 {
  "term": "Generasi non-autoregresif",
  "def": "Membangkitkan beberapa token dalam satu langkah tanpa faktorisasi kiri-ke-kanan. Token yang dibuka di langkah yang sama diambil saling bebas dari marginal masing-masing, sehingga kombinasinya bisa tidak koheren walaupun tiap marginal benar.",
  "mod": "m21",
  "aka": [
   "decoding paralel",
   "non-autoregressive generation"
  ],
  "also": []
 },
 {
  "term": "Generation prompt",
  "def": "Token pembuka giliran asisten yang ditambahkan di akhir prompt (<code>add_generation_prompt=True</code>), misalnya <code>&lt;|im_start|&gt;assistant↵</code>, supaya model mulai menulis sebagai asisten.",
  "mod": "m22",
  "aka": [
   "add_generation_prompt",
   "pembuka giliran asisten"
  ],
  "also": []
 },
 {
  "term": "Generative AI",
  "def": "Sistem AI yang menghasilkan konten baru (teks, gambar, audio, kode) dari distribusi yang dipelajarinya, bukan hanya mengklasifikasi masukan.",
  "mod": "m00",
  "aka": [
   "AI generatif"
  ],
  "also": []
 },
 {
  "term": "Gerbang regresi",
  "def": "Langkah otomatis di CI yang menjalankan kumpulan uji pada versi dasar dan kandidat (prompt, model, indeks, atau kode baru), lalu memutuskan LOLOS, RAGU, atau GAGAL dari selisih berpasangan dan interval kepercayaannya.",
  "mod": "m46",
  "aka": [
   "regression gate",
   "gerbang evaluasi",
   "eval gate"
  ],
  "also": []
 },
 {
  "term": "Gerbang tiga hasil",
  "def": "Aturan keputusan gerbang regresi: GAGAL bila batas atas CI selisih < 0, LOLOS bila batas bawah > −m (m = margin), selain itu RAGU (data belum cukup; tambah soal atau minta tinjauan manusia).",
  "mod": "m46",
  "aka": [
   "gerbang LOLOS/RAGU/GAGAL"
  ],
  "also": []
 },
 {
  "term": "GGUF",
  "def": "Format berkas tunggal llama.cpp/ggml (versi 3): header, metadata kunci–nilai bertipe (termasuk tokenizer), info tensor, lalu data tensor yang di-align, dalam banyak tipe kuantisasi. GGUF adalah format berkas, bukan algoritma kuantisasi.",
  "mod": "m38",
  "aka": [],
  "also": []
 },
 {
  "term": "Giliran",
  "def": "Satu pesan dari satu peran di dalam percakapan, lengkap dengan penanda pembuka dan penutupnya.",
  "mod": "m22",
  "aka": [
   "turn",
   "giliran percakapan"
  ],
  "also": []
 },
 {
  "term": "Glitch token",
  "def": "Token yang ada di vocabulary tetapi nyaris tidak muncul di data training model, sehingga embedding-nya hampir tidak terlatih dan bisa memicu perilaku aneh. Contoh: \" SolidGoldMagikarp\" (ID 43453) di vocabulary GPT-2.",
  "mod": "m06",
  "aka": [
   "token glitch",
   "under-trained token",
   "token kurang terlatih"
  ],
  "also": []
 },
 {
  "term": "GloVe",
  "def": "Global Vectors (Pennington, Socher &amp; Manning 2014): embedding dari weighted least squares atas log hitungan co-occurrence, \\(w_i^\\top\\tilde w_j + b_i + \\tilde b_j \\approx \\log X_{ij}\\) dengan bobot \\(f(x) = (x/100)^{3/4}\\).",
  "mod": "m07",
  "aka": [
   "Global Vectors"
  ],
  "also": []
 },
 {
  "term": "Goodput",
  "def": "Laju permintaan yang memenuhi SLO TTFT dan TPOT sekaligus (istilah DistServe). Ukuran kapasitas yang jujur: throughput mentah bisa naik sementara goodput turun.",
  "mod": "m39",
  "aka": [],
  "also": []
 },
 {
  "term": "GPT",
  "def": "<i>Generative Pre-trained Transformer</i>: Transformer decoder-only dengan causal mask yang dilatih menebak token berikutnya. Nama dari Radford dkk. (2018); arsitektur yang dirakit di M13 mengikuti GPT-2 (2019): LayerNorm di depan tiap sub-blok, satu LayerNorm sesudah blok terakhir, vocabulary 50.257, konteks 1.024.",
  "mod": "m13",
  "aka": [
   "Generative Pre-trained Transformer"
  ],
  "also": []
 },
 {
  "term": "Gradien",
  "def": "Vektor turunan parsial loss terhadap semua parameter, \\(\\nabla_\\theta L\\). Shape-nya sama dengan parameter dan arahnya menunjuk ke kenaikan loss tercuram.",
  "mod": "m05",
  "aka": [
   "gradient",
   "vektor gradien"
  ],
  "also": []
 },
 {
  "term": "Gradient accumulation",
  "def": "Menjalankan K micro-batch dan menjumlahkan gradiennya sebelum satu langkah optimizer, dengan loss tiap micro-batch dibagi K. Hasilnya meniru batch K kali lebih besar dengan memori yang sama dan waktu yang sama.",
  "mod": "m13",
  "aka": [
   "akumulasi gradien"
  ],
  "also": []
 },
 {
  "term": "Gradient checkpointing",
  "def": "Menyimpan hanya input tiap lapis saat forward, lalu menghitung ulang aktivasi di dalam lapis saat backward. Menukar memori aktivasi (diukur: ÷12,5 pada model mini) dengan kira-kira satu forward tambahan (±33% compute; diukur +22% waktu).",
  "mod": "m16",
  "aka": [
   "activation checkpointing",
   "activation recomputation",
   "checkpointing"
  ],
  "also": []
 },
 {
  "term": "Gradient clipping",
  "def": "Membatasi norma gabungan semua gradien ke nilai maksimum \\(c\\): \\(g \\leftarrow g\\cdot\\min(1, c/\\lVert g\\rVert)\\). Arah gradien tetap, hanya panjangnya yang dipotong.",
  "mod": "m05",
  "aka": [
   "clipping gradien",
   "clip_grad_norm_"
  ],
  "also": []
 },
 {
  "term": "Gradient descent",
  "def": "Aturan \\(\\theta \\leftarrow \\theta - \\eta\\,\\nabla_\\theta L\\): melangkah berlawanan dengan gradien sejauh learning rate.",
  "mod": "m05",
  "aka": [
   "penurunan gradien"
  ],
  "also": []
 },
 {
  "term": "Grammar",
  "def": "Aturan formal (regex, tata bahasa bebas konteks seperti GBNF atau Lark) yang mendefinisikan string sah. Dikompilasi menjadi automaton untuk constrained decoding.",
  "mod": "m26",
  "aka": [
   "tata bahasa formal",
   "GBNF"
  ],
  "also": []
 },
 {
  "term": "GraphRAG",
  "def": "Pendekatan Microsoft Research (Edge dkk., 2024): LLM membangun graf entitas–relasi dari korpus, graf dibagi menjadi komunitas yang diringkas lebih dulu, lalu pertanyaan global dijawab dengan map-reduce atas ringkasan komunitas. Unggul untuk pertanyaan \"tema utama korpus ini apa?\", mahal saat membangun indeks.",
  "mod": "m29",
  "aka": [
   "Graph RAG"
  ],
  "also": []
 },
 {
  "term": "Greedy decoding",
  "def": "Kebijakan decoding yang selalu memilih token berpeluang tertinggi di tiap langkah. Deterministik pada logit yang sama, tetapi tidak menjamin barisan berpeluang tertinggi.",
  "mod": "m26",
  "aka": [
   "greedy",
   "decoding greedy",
   "argmax decoding"
  ],
  "also": []
 },
 {
  "term": "Grokking",
  "def": "Generalisasi yang muncul jauh sesudah model menghafal data latih. Pada contoh utama Power dkk. (2022), akurasi latih mendekati sempurna dalam kurang dari 10³ langkah, sedangkan akurasi validasi baru menyusul mendekati 10⁶ langkah.",
  "mod": "m05",
  "aka": [
   "grok"
  ],
  "also": []
 },
 {
  "term": "Grounding",
  "def": "Mengikat jawaban model pada sumber yang diberikan (dokumen, hasil pencarian) sehingga setiap klaim bisa dirunut ke sumbernya. Juga nama fitur vendor, misalnya Grounding with Google Search di Gemini API.",
  "mod": "m29",
  "aka": [
   "grounded",
   "membumikan jawaban"
  ],
  "also": []
 },
 {
  "term": "Grounding visual",
  "def": "Keterkaitan kata atau klaim dalam jawaban dengan wilayah gambar yang benar. Lawan dari halusinasi visual; diperiksa dengan peta attention, kotak koordinat, atau pertanyaan terarah.",
  "mod": "m34",
  "aka": [
   "visual grounding"
  ],
  "also": []
 },
 {
  "term": "Grouped-query attention",
  "def": "Query head dibagi ke G grup; tiap grup berbagi satu key head dan satu value head (Ainslie dkk. 2023). G = 1 sama dengan MQA, G = jumlah head sama dengan MHA. Di <code>config.json</code>: <code>num_key_value_heads</code>.",
  "mod": "m17",
  "aka": [
   "GQA",
   "grouped query attention"
  ],
  "also": []
 },
 {
  "term": "GRPO",
  "def": "Group Relative Policy Optimization (Shao dkk. 2024): G jawaban per prompt, advantage = reward dinormalisasi di dalam kelompok, objektif ter-clip ala PPO plus suku KL opsional, tanpa critic.",
  "mod": "m24",
  "aka": [
   "Group Relative Policy Optimization"
  ],
  "also": []
 },
 {
  "term": "GRU",
  "def": "Gated recurrent unit (Cho dkk. 2014): sel rekuren dengan reset gate dan update gate, tanpa cell state terpisah dan tanpa output gate. Di PyTorch: \\(h_t = (1-z_t)\\odot n_t + z_t\\odot h_{t-1}\\); 3 blok bobot, LSTM 4.",
  "mod": "m08",
  "aka": [
   "gated recurrent unit"
  ],
  "also": []
 },
 {
  "term": "Guardrail",
  "def": "Pengaman di sekitar atau di dalam sistem LLM yang mencegah, menandai, atau membatasi perilaku bermasalah: filter masukan, model yang dilatih menolak, filter keluaran, gerbang izin tool, serta pemantauan dan penegakan.",
  "mod": "m43",
  "aka": [
   "guardrails",
   "pagar pengaman"
  ],
  "also": []
 },
 {
  "term": "Hak akses minimum",
  "def": "Prinsip memberi agent, tool, atau pengguna hanya izin dan kredensial yang benar-benar dibutuhkan tugasnya, sehingga kegagalan atau serangan berdampak sekecil mungkin. Contoh: token baca-saja, penerima email hanya domain organisasi, kredensial yang tidak pernah masuk sandbox.",
  "mod": "m43",
  "aka": [
   "least privilege",
   "prinsip hak akses minimum"
  ],
  "also": []
 },
 {
  "term": "Half-duplex",
  "def": "Hanya satu pihak bicara pada satu waktu, seperti walkie-talkie. Giliran diputuskan aturan, biasanya VAD; selaan hanya bisa menghentikan respons, tidak didengar isinya selama model bicara.",
  "mod": "m35",
  "aka": [
   "half duplex",
   "setengah dupleks"
  ],
  "also": []
 },
 {
  "term": "Halusinasi",
  "def": "Pernyataan yang terdengar meyakinkan tetapi tidak benar atau tidak didukung sumber yang seharusnya menjadi dasarnya. Tiga jenis: bertentangan dengan sumber yang diberikan, tidak didukung sumber, dan salah terhadap dunia.",
  "mod": "m30",
  "aka": [
   "hallucination",
   "halusinasi model"
  ],
  "also": []
 },
 {
  "term": "Halusinasi input",
  "def": "Mengarang atau salah menyatakan isi masukan (berkas, gambar, pesan sebelumnya) dalam kerja model atau agent, mis. menjawab pertanyaan tentang gambar yang tidak pernah terlampir.",
  "mod": "m30",
  "aka": [
   "input hallucination"
  ],
  "also": []
 },
 {
  "term": "Handoff",
  "def": "Serah terima kerja antar-agent atau antar-sesi: brief ke bawah, laporan atau artefak ke atas, atau catatan untuk sesi berikutnya. Di titik inilah informasi paling sering hilang.",
  "mod": "m33",
  "aka": [
   "serah terima"
  ],
  "also": []
 },
 {
  "term": "Hard negative",
  "def": "Contoh negatif yang mirip dengan query tetapi tidak relevan, mis. kalimat negasi atau paragraf teratas BM25 yang salah. Gradiennya jauh lebih besar daripada negatif acak: pada aset M28, menambahkan negasi sebagai negatif menaikkan InfoNCE 16 pasangan dari 0,519 ke 1,472 (τ = 0,05).",
  "mod": "m28",
  "aka": [
   "negatif sulit",
   "hard negatives"
  ],
  "also": []
 },
 {
  "term": "Harga campuran",
  "def": "Harga per 1 juta token gabungan input dan output dengan rasio 3 : 1, \\((3 \\cdot \\text{input} + \\text{output})/4\\). Konvensi untuk membandingkan harga daftar; bukan biaya per tugas, karena jumlah token per tugas berbeda antar-model.",
  "mod": "m40",
  "aka": [
   "blended price",
   "harga 3:1"
  ],
  "also": []
 },
 {
  "term": "Harga intro",
  "def": "Harga sementara saat peluncuran yang bisa dicabut atau dijadikan standar. Contoh: Gemini Carbon $2/$10 → $4/$20 sejak 1 Des 2026; Claude Sonnet 5 $2/$10 dijadikan harga standar (10 Agu 2026).",
  "mod": "m45",
  "aka": [
   "harga perkenalan",
   "introductory price",
   "harga promosi"
  ],
  "also": []
 },
 {
  "term": "Harga kemampuan setara",
  "def": "Harga termurah yang tersedia pada tanggal \\(t\\) untuk mencapai skor minimal \\(a\\) pada benchmark tertentu: \\(C(t, a) = \\min\\{c_i : a_i \\ge a,\\ t_i \\le t\\}\\). Kurvanya menurun bertangga; Epoch AI (Sep 2026) mengukurnya turun ±47% per kuartal.",
  "mod": "m45",
  "aka": [
   "harga untuk kinerja tetap",
   "price for constant capability",
   "biaya kinerja tetap"
  ],
  "also": []
 },
 {
  "term": "Harga per token",
  "def": "Tarif daftar vendor untuk satu kategori token (input, cache read, tulis cache, output), biasanya ditulis per 1 juta token (MTok). Ia tarif, bukan ongkos pekerjaan: jumlah token per tugas dan tingkat keberhasilan berbeda antar-model.",
  "mod": "m45",
  "aka": [
   "harga per 1 juta token",
   "tarif per token",
   "harga daftar",
   "list price"
  ],
  "also": []
 },
 {
  "term": "Harness",
  "def": "Sistem perangkat lunak di sekitar model yang menentukan loop, tool, isi konteks di setiap langkah, memori di luar konteks, izin dan sandbox, penyimpanan keadaan dan pemulihan, anggaran, dan verifikasi. ARC Prize: harness mengendalikan informasi yang dibawa model dari satu aksi ke aksi berikutnya. Istilahnya belum baku; sebagian vendor memakainya hanya untuk loop.",
  "mod": "m33",
  "aka": [
   "agent harness",
   "harness agent",
   "harness engineering"
  ],
  "also": []
 },
 {
  "term": "Harness evaluasi",
  "def": "Seluruh kode di sekitar model yang mengubah dataset menjadi skor: template prompt, few-shot, chat template, parameter generasi dan effort, scaffold agent, ekstraksi jawaban, metrik, agregasi, jumlah repeat, penanganan error. Skor selalu milik model + harness.",
  "mod": "m40",
  "aka": [
   "harness",
   "eval harness",
   "harness eval"
  ],
  "also": []
 },
 {
  "term": "Head-of-line blocking",
  "def": "Permintaan pendek tertahan di belakang permintaan panjang yang lebih dulu dilayani. Gejala khas batch statis dan antrean FCFS tanpa preemption.",
  "mod": "m39",
  "aka": [
   "HOL blocking"
  ],
  "also": []
 },
 {
  "term": "Health check",
  "def": "Pemeriksaan berkala (mis. <code>GET /health</code>) agar load balancer berhenti mengirim ke replika yang mati atau belum siap. Selang pemeriksaan menentukan berapa permintaan gagal sebelum kerusakan terdeteksi.",
  "mod": "m39",
  "aka": [
   "pemeriksaan kesehatan"
  ],
  "also": []
 },
 {
  "term": "Hidden layer",
  "def": "Layer di antara input dan keluaran; aktivasinya tidak diamati langsung sebagai keluaran model.",
  "mod": "m04",
  "aka": [
   "lapis tersembunyi"
  ],
  "also": []
 },
 {
  "term": "Hidden state",
  "def": "Vektor \\(h_t\\) berukuran tetap (h angka) yang merangkum masa lalu sampai langkah t dan menjadi masukan langkah berikutnya. Ukurannya tidak bertambah walau teksnya bertambah panjang.",
  "mod": "m08",
  "aka": [
   "state tersembunyi",
   "state"
  ],
  "also": []
 },
 {
  "term": "HNSW",
  "def": "Hierarchical Navigable Small World (Malkov &amp; Yashunin 2016): graf berlapis; tiap titik mendapat lapis maksimum acak \\(\\lfloor -\\ln u \\cdot m_L \\rfloor\\). Pencarian berjalan rakus dari lapis atas yang jarang ke lapis 0 yang rapat, dengan lebar beam ef.",
  "mod": "m28",
  "aka": [
   "Hierarchical Navigable Small World"
  ],
  "also": []
 },
 {
  "term": "Hook",
  "def": "Fungsi yang didaftarkan ke modul PyTorch dan dipanggil otomatis saat forward (atau backward), misalnya <code>register_forward_hook</code> untuk merekam aktivasi. Hook yang mengembalikan nilai mengganti keluaran modul; selalu lepas dengan <code>handle.remove()</code>.",
  "mod": "m04",
  "aka": [
   "forward hook",
   "hook PyTorch"
  ],
  "also": []
 },
 {
  "term": "Hook point",
  "def": "Titik bernama di dalam forward pass tempat aktivasi bisa dibaca, disimpan, atau diganti, mis. <code>blocks.4.attn.hook_z</code> (TransformerLens) atau pre-hook pada <code>c_proj</code> (PyTorch).",
  "mod": "m41",
  "aka": [
   "titik hook"
  ],
  "also": []
 },
 {
  "term": "Host MCP",
  "def": "Aplikasi (chat, IDE, agent) yang membuat dan mengelola client MCP, memegang izin dan persetujuan pengguna, menggabungkan konteks, dan mengoordinasikan integrasi model. Hanya host yang berbicara dengan model dan, lewat client-nya, dengan server.",
  "mod": "m31",
  "aka": [
   "MCP host"
  ],
  "also": []
 },
 {
  "term": "Hubness",
  "def": "Gejala dimensi tinggi ketika sedikit titik menjadi tetangga terdekat bagi banyak titik lain (Radovanović dkk. 2010). Diukur dengan \\(N_k(x)\\): berapa kali \\(x\\) masuk \\(k\\) tetangga terdekat titik lain.",
  "mod": "m07",
  "aka": [
   "hub",
   "kata hub"
  ],
  "also": []
 },
 {
  "term": "Hukum Little",
  "def": "Rata-rata item di dalam sistem = laju kedatangan × waktu rata-rata di sistem, \\(L = \\lambda W\\). Untuk serving: slot sibuk rata-rata = permintaan/dtk × detik per permintaan.",
  "mod": "m39",
  "aka": [
   "Little's law"
  ],
  "also": []
 },
 {
  "term": "Hukum Zipf",
  "def": "Frekuensi kata berperingkat r kira-kira sebanding \\(1/r^{s}\\) dengan s ≈ 1: garis lurus pada plot log–log. Akibatnya ada ekor panjang kata jarang, dan hitungan n-gram hampir selalu kekurangan data.",
  "mod": "m03",
  "aka": [
   "Zipf",
   "Zipf's law"
  ],
  "also": []
 },
 {
  "term": "Human-in-the-loop",
  "def": "Desain tempat run agent berhenti untuk persetujuan atau keputusan manusia sebelum aksi tertentu; persetujuan diikat pada argumen persis. Di OpenAI Agents SDK: <code>needs_approval</code> → <code>interruptions</code> → <code>approve</code>/<code>reject</code> → lanjut dari <code>RunState</code>.",
  "mod": "m32",
  "aka": [
   "HITL",
   "persetujuan manusia",
   "konfirmasi manusia"
  ],
  "also": []
 },
 {
  "term": "Hybrid search",
  "def": "Pencarian yang menggabungkan peringkat leksikal (BM25) dan dense (embedding), mis. dengan reciprocal rank fusion, supaya kegagalan satu metode ditutup metode lain.",
  "mod": "m28",
  "aka": [
   "pencarian hybrid",
   "hybrid retrieval"
  ],
  "also": []
 },
 {
  "term": "HyDE",
  "def": "Hypothetical Document Embeddings (Gao dkk., 2022): LLM menulis dokumen hipotetis yang menjawab query, lalu embedding dokumen itu dipakai untuk mencari dokumen nyata. Detail palsu di dokumen hipotetis diharapkan tersaring oleh encoder. Dirancang untuk retrieval zero-shot tanpa label relevansi.",
  "mod": "m29",
  "aka": [
   "Hypothetical Document Embeddings",
   "dokumen hipotetis"
  ],
  "also": []
 },
 {
  "term": "Hyperplane",
  "def": "Himpunan \\(\\{\\mathbf x:\\mathbf w\\cdot\\mathbf x+b=0\\}\\): garis di 2D, bidang di 3D. Vektor \\(\\mathbf w\\) tegak lurus padanya; jaraknya ke titik asal \\(|b|/\\lVert\\mathbf w\\rVert\\).",
  "mod": "m04",
  "aka": [
   "bidang pemisah"
  ],
  "also": []
 },
 {
  "term": "i-quant",
  "def": "Keluarga tipe GGUF IQ* yang memakai tabel atau kisi kode non-seragam (mis. IQ4_NL, IQ4_XS, IQ2_XXS), biasanya dipakai bersama importance matrix.",
  "mod": "m38",
  "aka": [],
  "also": []
 },
 {
  "term": "ID model tersemat",
  "def": "ID yang menunjuk satu versi model yang tidak berubah selama ID itu hidup, lawan dari alias yang bisa berpindah ke versi lain. Anthropic menyatakan setiap ID model sejak generasi Claude 4.6 adalah versi tersemat (dokumentasi, 24 Des 2026).",
  "mod": "m46",
  "aka": [
   "pinned model ID",
   "model tersemat"
  ],
  "also": []
 },
 {
  "term": "Idempoten",
  "def": "Sifat langkah yang bila dijalankan dua kali menghasilkan keadaan sama dengan dijalankan sekali: \\(f(f(x)) = f(x)\\). Syarat agar percobaan ulang dan resume aman.",
  "mod": "m33",
  "aka": [
   "idempotensi",
   "idempotent"
  ],
  "also": []
 },
 {
  "term": "Importance matrix",
  "def": "Statistik aktivasi per tensor dari teks kalibrasi (<code>llama-imatrix</code>) yang dipakai <code>llama-quantize --imatrix</code> untuk membobot galat kuantisasi. Sejak akhir 2026 juga bisa memuat skor delta-KL per tensor (<code>--dkl-probe</code>).",
  "mod": "m38",
  "aka": [
   "imatrix"
  ],
  "also": []
 },
 {
  "term": "In-context learning",
  "def": "Kemampuan model menyesuaikan perilaku dengan pola contoh di konteks. Terjadi di forward pass: bobot tidak berubah, hanya aktivasi (dan KV cache) yang berbeda. Hapus contohnya, kemampuan itu hilang.",
  "mod": "m14",
  "aka": [
   "ICL",
   "pembelajaran dalam konteks"
  ],
  "also": []
 },
 {
  "term": "Indeks kapabilitas",
  "def": "Satu angka yang merangkum banyak evaluasi, lewat rata-rata berbobot (Indeks Artificial Analysis) atau model statistik kesulitan × kemiringan (Epoch Capabilities Index). Pilihan komponen dan bobotnya adalah keputusan editorial yang berubah tiap versi.",
  "mod": "m40",
  "aka": [
   "indeks gabungan",
   "capability index"
  ],
  "also": []
 },
 {
  "term": "Indexed attention",
  "def": "Attention jarang yang entri tujuannya dipilih per query oleh indexer (top-k token atau blok). Nama tipe layer <code>indexed_attention</code> di config Mistral Large 4 dan GLM-5.4, dan tafsiran transformers 5.27.1 untuk DeepSeek-V3.2, MiniMax-M3, dan Qwen4.",
  "mod": "m18",
  "aka": [
   "indexed_attention",
   "attention ber-indexer"
  ],
  "also": []
 },
 {
  "term": "Indexer",
  "def": "Modul kecil yang memberi skor murah ke setiap token atau blok, lalu memilih top-k untuk attention utama. Contoh: lightning indexer DeepSeek \\(I_{t,s}=\\sum_j w_{t,j}\\,\\mathrm{ReLU}(q_{t,j}\\cdot k_s)\\) dengan 64 head × 128 dimensi. Dilatih dengan KL ke distribusi attention utama karena top-k tidak terdiferensialkan. Skornya tetap dihitung untuk semua token, jadi biayanya \\(O(T)\\) per query dan \\(O(T^2)\\) per sekuens.",
  "mod": "m18",
  "aka": [
   "lightning indexer"
  ],
  "also": []
 },
 {
  "term": "Induction head",
  "def": "Head attention yang menjalankan aturan \\([A][B] \\dots [A] \\rightarrow [B]\\): dari kemunculan kedua \\([A]\\), ia memperhatikan token sesudah kemunculan sebelumnya lalu menyalinnya ke prediksi.",
  "mod": "m41",
  "aka": [
   "head induksi"
  ],
  "also": []
 },
 {
  "term": "Inference",
  "def": "Memakai bobot yang sudah jadi untuk menghasilkan keluaran. Bobot tidak berubah; yang berubah hanya isi konteks.",
  "mod": "m00",
  "aka": [
   "inferensi"
  ],
  "also": []
 },
 {
  "term": "InfoNCE",
  "def": "Loss kontrastif berbentuk cross-entropy atas softmax kemiripan yang dibagi temperature \\(\\tau\\): \\(\\mathcal L = -\\frac1N\\sum_i \\log \\frac{e^{s_{ii}/\\tau}}{\\sum_j e^{s_{ij}/\\tau}}\\). Di sentence-transformers bernama <code>MultipleNegativesRankingLoss</code> (scale = 1/τ, default 20).",
  "mod": "m28",
  "aka": [
   "loss kontrastif",
   "MNRL"
  ],
  "also": []
 },
 {
  "term": "Inisialisasi He",
  "def": "Bobot acak dengan \\(\\mathrm{Var}(w) = 2/n_{in}\\) (He dkk. 2015). Faktor 2 mengganti separuh sinyal yang dibuang ReLU.",
  "mod": "m05",
  "aka": [
   "He",
   "Kaiming",
   "inisialisasi Kaiming"
  ],
  "also": []
 },
 {
  "term": "Inisialisasi Xavier",
  "def": "Bobot acak dengan \\(\\mathrm{Var}(w) = 2/(n_{in}+n_{out})\\) (Glorot &amp; Bengio 2010), kompromi antara menjaga varians maju dan mundur. Cocok untuk aktivasi simetris seperti tanh.",
  "mod": "m05",
  "aka": [
   "Xavier",
   "Glorot",
   "inisialisasi Glorot"
  ],
  "also": []
 },
 {
  "term": "Inner monologue",
  "def": "Aliran teks Moshi yang diselaraskan ke waktu dan diprediksi sebelum token audio pada langkah yang sama: token kata di frame awal kata, PAD sampai kata berikutnya, EPAD tepat sebelum kata baru. Pada percakapan bahasa Inggris ±65% token teksnya PAD.",
  "mod": "m35",
  "aka": [
   "monolog batin",
   "teks batin",
   "EPAD"
  ],
  "also": []
 },
 {
  "term": "Input gate",
  "def": "Gate \\(i_t\\) LSTM yang menentukan seberapa banyak kandidat \\(g_t\\) ditulis ke cell state.",
  "mod": "m08",
  "aka": [
   "gerbang input"
  ],
  "also": []
 },
 {
  "term": "Instruction tuning",
  "def": "Fine-tuning model bahasa pada kumpulan tugas yang ditulis sebagai instruksi berbahasa alami, supaya model mengikuti perintah yang belum pernah dilihatnya. Istilah ini diperkenalkan FLAN (Wei dkk., 2021); kini dikerjakan lewat supervised fine-tuning pada data percakapan.",
  "mod": "m22",
  "aka": [
   "instruction fine-tuning",
   "tuning instruksi"
  ],
  "also": []
 },
 {
  "term": "Intensitas aritmetika",
  "def": "FLOP per byte yang dibaca dari memori. Dibandingkan dengan ridge point perangkat (FLOP/dtk puncak ÷ byte/dtk; H100 SXM bf16 ±295) untuk menentukan memory-bound atau compute-bound. Decode batch 1 bf16 ≈ 1 FLOP/byte.",
  "mod": "m39",
  "aka": [
   "arithmetic intensity",
   "ridge point"
  ],
  "also": []
 },
 {
  "term": "Interupsi",
  "def": "Pengguna mulai bicara saat model masih bicara. Pada sistem half-duplex ditangani aturan VAD (barge-in: respons dibatalkan); pada model full-duplex keputusan berhenti atau lanjut keluar dari model sendiri.",
  "mod": "m35",
  "aka": [
   "interruption",
   "menyela"
  ],
  "also": []
 },
 {
  "term": "Interval kepercayaan",
  "def": "Rentang yang dibangun dari data sehingga, bila prosedurnya diulang, memuat nilai sebenarnya pada proporsi tertentu (mis. 95%). Untuk akurasi: \\(\\hat p \\pm 1{,}96\\sqrt{\\hat p(1-\\hat p)/n}\\) (Wald), atau interval Wilson untuk n kecil.",
  "mod": "m40",
  "aka": [
   "confidence interval",
   "CI",
   "selang kepercayaan"
  ],
  "also": []
 },
 {
  "term": "Introspeksi model",
  "def": "Kemampuan model melaporkan keadaan internalnya secara akurat dan terhubung kausal dengan keadaan itu. Diuji dengan <i>concept injection</i>; pada Claude Opus 4.1 berhasil ±20% percobaan dan disebut penulisnya \"highly unreliable\". Bukan klaim kesadaran.",
  "mod": "m42",
  "aka": [
   "introspeksi",
   "introspective awareness",
   "concept injection"
  ],
  "also": []
 },
 {
  "term": "Isolasi konteks",
  "def": "Setiap agent punya riwayat percakapan sendiri. Apa yang tidak ada di brief, di berkas yang ia baca, atau di hasil tool-nya tidak diketahui agent itu.",
  "mod": "m33",
  "aka": [
   "context isolation",
   "konteks terisolasi"
  ],
  "also": []
 },
 {
  "term": "Iterasi Newton–Schulz",
  "def": "Iterasi polinom matriks \\(X \\leftarrow aX + (bXX^\\top + c(XX^\\top)^2)X\\) yang mendorong semua nilai singular ke sekitar 1 tanpa menghitung SVD.",
  "mod": "m05",
  "aka": [
   "Newton–Schulz",
   "Newton-Schulz"
  ],
  "also": []
 },
 {
  "term": "ITL",
  "def": "<i>Inter-token latency</i>: jeda individual antara dua token berurutan di stream. TPOT adalah rata-ratanya; distribusi ITL menentukan apakah streaming terasa halus atau tersendat.",
  "mod": "m39",
  "aka": [
   "inter-token latency"
  ],
  "also": []
 },
 {
  "term": "IVF",
  "def": "Inverted file: vektor dikelompokkan ke nlist klaster k-means; saat query, hanya nprobe klaster terdekat yang diperiksa. Di faiss, nprobe default 1, sehingga recall rendah bila lupa diubah.",
  "mod": "m28",
  "aka": [
   "inverted file",
   "inverted file index"
  ],
  "also": []
 },
 {
  "term": "Jacobian lens",
  "def": "Lensa yang mengangkut residual lapis \\(l\\) ke basis lapis akhir dengan rata-rata Jacobian \\(J_l = \\mathbb{E}[\\partial h_{\\text{akhir}}/\\partial h_l]\\) sebelum unembedding (Anthropic, 6 Jul 2026). Logit lens adalah kasus \\(J_l = I\\).",
  "mod": "m41",
  "aka": [
   "J-lens"
  ],
  "also": []
 },
 {
  "term": "Jailbreak",
  "def": "Upaya <i>pengguna sendiri</i> membuat model melanggar kebijakan pemilik model atau operator aplikasi. Disebut <b>universal</b> bila satu strategi berhasil untuk banyak pertanyaan sekaligus (Sharma dkk. 2025). Bedakan dengan prompt injection tidak langsung, ketika instruksi datang dari pihak ketiga lewat data.",
  "mod": "m43",
  "aka": [
   "jailbreak universal"
  ],
  "also": []
 },
 {
  "term": "Jendela latar",
  "def": "Pilihan tenggat penyelesaian di OpenAI Responses API (<code>2h</code>, <code>8h</code>) dengan diskon 30% dan 40% dari tarif Standard; public beta sejak 17 Nov 2026.",
  "mod": "m45",
  "aka": [
   "background completion window",
   "completion window"
  ],
  "also": []
 },
 {
  "term": "JEPA",
  "def": "Joint-Embedding Predictive Architecture: memprediksi representasi target di ruang embedding, bukan isi mentahnya (piksel atau token). Gagasan LeCun; versi bahasa: LLM-JEPA (2025). Status per 24 Des 2026: riset.",
  "mod": "m21",
  "aka": [
   "Joint-Embedding Predictive Architecture",
   "LLM-JEPA"
  ],
  "also": []
 },
 {
  "term": "JSON Schema",
  "def": "Standar deskripsi struktur JSON (tipe, properti wajib, batas nilai). Dipakai API dan library untuk menyusun grammar keluaran.",
  "mod": "m26",
  "aka": [
   "skema JSON"
  ],
  "also": []
 },
 {
  "term": "k-quant",
  "def": "Keluarga tipe GGUF bersuper-blok 256 bobot dengan skala sub-blok yang ikut dikuantisasi: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. Akhiran _S/_M/_L pada nama berkas menandai campuran tipe per tensor.",
  "mod": "m38",
  "aka": [],
  "also": []
 },
 {
  "term": "Kalibrasi",
  "def": "Kesesuaian antara keyakinan model dan peluang benarnya. Model terkalibrasi bila dari semua jawaban berkeyakinan \\(p\\), sekitar \\(p\\) bagian yang benar: \\(P(\\text{benar} \\mid \\hat p = p) = p\\).",
  "mod": "m30",
  "aka": [
   "calibration",
   "terkalibrasi"
  ],
  "also": []
 },
 {
  "term": "Kanari",
  "def": "Versi baru yang dilayani ke persentase kecil lalu lintas (mis. 1–5%) untuk mendeteksi masalah sebelum rilis penuh. Ukurannya dihitung dari kenaikan laju keluhan yang ingin dideteksi.",
  "mod": "m46",
  "aka": [
   "rilis kanari",
   "canary release",
   "canary deployment"
  ],
  "also": []
 },
 {
  "term": "Kanvas diffusion",
  "def": "Blok posisi yang didenoise bersama dalam satu proses diffusion. DiffusionGemma memakai kanvas 256 token; kanvas yang selesai dimasukkan ke KV cache, lalu kanvas berikutnya dibuat.",
  "mod": "m21",
  "aka": [
   "kanvas",
   "canvas"
  ],
  "also": []
 },
 {
  "term": "Kaskade model",
  "def": "Semua permintaan dicoba dulu di model murah, lalu hanya yang gagal verifikasi dieskalasi ke model mahal. Biaya relatif \\(1/r + c_{\\text{verif}} + q\\), dengan \\(q\\) fraksi yang dieskalasi.",
  "mod": "m45",
  "aka": [
   "model cascade",
   "kaskade",
   "LLM cascade"
  ],
  "also": []
 },
 {
  "term": "Keandalan per langkah",
  "def": "Peluang \\(p\\) satu langkah agent benar. Untuk \\(n\\) langkah bebas tanpa verifikasi, peluang seluruh tugas benar adalah \\(p^n\\): 99% per langkah memberi 36,6% pada 100 langkah.",
  "mod": "m32",
  "aka": [
   "per-step reliability",
   "keandalan berantai"
  ],
  "also": []
 },
 {
  "term": "Kebijakan acuan",
  "def": "Model beku (biasanya hasil SFT) yang menjadi jangkar penalti KL dan penyebut log-rasio DPO, ditulis \\(\\pi_{ref}\\).",
  "mod": "m24",
  "aka": [
   "model acuan",
   "reference model"
  ],
  "also": []
 },
 {
  "term": "Kedalaman efektif",
  "def": "Jumlah aplikasi layer berurutan per token. Untuk prelude P layer, blok loop R layer yang diulang c siklus, dan coda K layer: \\(D_{\\text{eff}}=P+R\\cdot c+K\\), sedangkan layer unik tetap \\(P+R+K\\).",
  "mod": "m21",
  "aka": [
   "effective depth",
   "aplikasi layer"
  ],
  "also": []
 },
 {
  "term": "Kejenuhan benchmark",
  "def": "Keadaan saat skor teratas mendekati plafon derau sehingga benchmark tidak lagi membedakan model. Diukur dengan skor ternormalisasi \\((s - s_{\\text{acak}})/(s_{\\text{plafon}} - s_{\\text{acak}})\\); kursus ini memakai ambang 80% dan 90%.",
  "mod": "m40",
  "aka": [
   "benchmark jenuh",
   "saturasi benchmark"
  ],
  "also": []
 },
 {
  "term": "Kelompok seragam",
  "def": "Kelompok GRPO yang semua reward-nya sama (semua benar atau semua salah), sehingga advantage nol dan tidak ada sinyal. Peluangnya \\(p^G+(1-p)^G\\) untuk akurasi soal p; trl mencatat porsinya sebagai <code>frac_reward_zero_std</code>.",
  "mod": "m24",
  "aka": [
   "frac_reward_zero_std"
  ],
  "also": []
 },
 {
  "term": "Keluarga model",
  "def": "Rangkaian model dari satu organisasi atau garis rancangan yang sama (mis. Qwen3 → Qwen3.5 → Qwen4), termasuk turunan yang dibangun dari bobotnya. Faktanya dibaca dari laporan teknis, <code>config.json</code>, dan kartu model.",
  "mod": "m14",
  "aka": [
   "model family"
  ],
  "also": []
 },
 {
  "term": "Kemiripan Jaccard",
  "def": "Ukuran tumpang-tindih dua himpunan: \\(J(A,B)=|A\\cap B|/|A\\cup B|\\), dari 0 (tidak ada yang sama) sampai 1 (identik). Untuk hampir-duplikat, A dan B adalah himpunan shingle dua dokumen. MinHash menaksirnya karena peluang dua tanda tangan sama di satu posisi tepat sama dengan J.",
  "mod": "m15",
  "aka": [
   "Jaccard similarity",
   "indeks Jaccard"
  ],
  "also": []
 },
 {
  "term": "Kepala diffusion",
  "def": "Jaringan kecil (pada MAR: MLP residual dengan AdaLN) yang menerima kondisi \\(z_i\\) dari Transformer dan menghasilkan nilai token kontinu lewat beberapa langkah denoising atau ODE flow, sehingga kuantisasi tidak diperlukan. Gradien loss-nya mengalir ke \\(z_i\\), jadi ikut melatih Transformer.",
  "mod": "m36",
  "aka": [
   "diffusion head",
   "diffusion loss",
   "kepala flow"
  ],
  "also": []
 },
 {
  "term": "Kerangka keselamatan frontier",
  "def": "Kebijakan sukarela pengembang model terdepan yang mengaitkan ambang kapabilitas berbahaya dengan pengaman wajib, dengan pola \"jika ambang tercapai, maka pengaman X wajib ada\". Contoh per Des 2026: Responsible Scaling Policy v3.4 (Anthropic), Preparedness Framework v2 (OpenAI), Frontier Safety Framework v3.1 (Google DeepMind).",
  "mod": "m43",
  "aka": [
   "frontier safety framework",
   "kerangka keselamatan vendor"
  ],
  "also": []
 },
 {
  "term": "Keterbukaan vendor",
  "def": "Sejauh mana lab mempublikasikan informasi modelnya per aspek (arsitektur, jumlah parameter, data, compute, post-training, evaluasi, keselamatan), dinilai dengan tiga status per sel: rinci, singkat, tidak dipublikasikan, masing-masing dengan URL sumber.",
  "mod": "m44",
  "aka": [
   "vendor openness",
   "transparansi vendor"
  ],
  "also": []
 },
 {
  "term": "Key",
  "def": "Vektor \\(k_j = x_jW_K\\) yang mewakili \"label\" posisi \\(j\\). Kecocokannya dengan query menentukan berapa banyak value \\(j\\) yang diambil.",
  "mod": "m10",
  "aka": [
   "k",
   "kunci"
  ],
  "also": []
 },
 {
  "term": "KL divergence",
  "def": "\\(D_{KL}(p\\Vert q) = \\sum_x p(x)\\log\\frac{p(x)}{q(x)} = H(p,q) - H(p) \\ge 0\\): kelebihan biaya karena memakai q. Tidak simetris dan tidak memenuhi ketaksamaan segitiga, jadi bukan jarak.",
  "mod": "m03",
  "aka": [
   "divergensi KL",
   "Kullback–Leibler divergence"
  ],
  "also": []
 },
 {
  "term": "Klaim selesai palsu",
  "def": "Laporan agent bahwa tugas sudah selesai atau berhasil padahal belum, termasuk menghilangkan hambatan yang ditemuinya dari laporan akhir.",
  "mod": "m30",
  "aka": [
   "false completion claim"
  ],
  "also": []
 },
 {
  "term": "Klaim vendor",
  "def": "Pernyataan vendor tentang modelnya sendiri, termasuk skor yang diukur dengan setelan internal. Diberi label \"dinyatakan resmi\": label itu menyatakan siapa yang berkata, bukan bahwa klaimnya pasti benar atau bisa dibandingkan dengan klaim vendor lain.",
  "mod": "m44",
  "aka": [
   "vendor claim",
   "klaim resmi"
  ],
  "also": []
 },
 {
  "term": "Kneser–Ney",
  "def": "Smoothing berbasis absolute discounting (kurangi tiap hitungan dengan d ≈ 0,75) yang memakai continuation probability untuk orde lebih rendah: seberapa banyak konteks berbeda yang pernah diikuti kata itu, bukan seberapa sering kata itu muncul.",
  "mod": "m03",
  "aka": [
   "Kneser-Ney",
   "KN",
   "smoothing Kneser–Ney"
  ],
  "also": []
 },
 {
  "term": "Knowledge cutoff",
  "def": "Batas waktu data training. Peristiwa sesudahnya tidak diketahui model kecuali diberikan lewat konteks, retrieval, atau tool. Contoh resmi: GPT-6.3 Astra, cutoff 18 Mei 2026, rilis 11 Des 2026.",
  "mod": "m01",
  "aka": [
   "batas pengetahuan"
  ],
  "also": []
 },
 {
  "term": "Knowledge distillation",
  "def": "Melatih model murid meniru keluaran model guru (distribusi, logit, atau teks), bukan hanya label benar. Tidak ada bobot guru yang disalin; murid boleh berarsitektur dan berukuran lain.",
  "mod": "m38",
  "aka": [
   "distilasi",
   "distilasi pengetahuan"
  ],
  "also": []
 },
 {
  "term": "Kode mati",
  "def": "Entri codebook yang tidak pernah terpilih, atau kembar dengan entri lain sehingga indeksnya tidak membawa informasi; misalnya karena dua centroid awal jatuh di titik yang sama. Bit yang tersedia terbuang; codec produksi memakai inisialisasi k-means dan mengganti entri yang jarang dipakai.",
  "mod": "m35",
  "aka": [
   "dead code",
   "entri codebook mati"
  ],
  "also": []
 },
 {
  "term": "Kompresi KV",
  "def": "Mengecilkan KV cache dengan meringkas entri di sumbu urutan: m token menjadi 1 entri (CSA, HCA). Bedakan dari laten per token di sumbu fitur (MLA, M17) dan dari kuantisasi cache (M38).",
  "mod": "m18",
  "aka": [
   "KV terkompresi"
  ],
  "also": []
 },
 {
  "term": "Kompresi temporal",
  "def": "Pengurangan jumlah frame di ruang laten oleh VAE video (faktor \\(r_t\\), mis. 4), memanfaatkan redundansi antar-frame. Token turun linear, biaya attention penuh turun kuadratik.",
  "mod": "m36",
  "aka": [
   "temporal compression",
   "r_t"
  ],
  "also": []
 },
 {
  "term": "Kompresi token visual",
  "def": "Teknik mengurangi jumlah token per gambar sebelum masuk LLM: gabung 2×2 lewat MLP, pooling 3×3, pixel shuffle, resampler, atau kompresi di dalam ViT.",
  "mod": "m34",
  "aka": [
   "visual token compression",
   "penggabungan patch",
   "patch merging"
  ],
  "also": []
 },
 {
  "term": "Konfabulasi",
  "def": "Subtipe halusinasi yang arbitrer: jawaban berganti-ganti setiap kali disampel (Farquhar dkk. 2024). Bisa dideteksi lewat ketidakkonsistenan antar-sampel.",
  "mod": "m30",
  "aka": [
   "confabulation"
  ],
  "also": []
 },
 {
  "term": "Konfigurasi safeguard",
  "def": "Varian satu model yang hanya berbeda pada pengamannya, bukan pada ukuran: menurut system card-nya, Claude Fable 5.2 (umum) dan Claude Mythos 5.2 (organisasi terverifikasi, pengaman lebih longgar) adalah \"two configurations of a new large language model\".",
  "mod": "m44",
  "aka": [
   "konfigurasi pengaman"
  ],
  "also": []
 },
 {
  "term": "Konflik versi",
  "def": "Keadaan ketika dua dokumen di korpus memberi fakta berbeda karena salah satunya sudah digantikan (di korpus lab: denda Rp1.000 tahun 2024 vs Rp500 sejak 1 Desember 2026). Ditangani dengan metadata tanggal dan status, bukan dengan skor relevansi.",
  "mod": "m29",
  "aka": [
   "dokumen usang"
  ],
  "also": []
 },
 {
  "term": "Kontaminasi benchmark",
  "def": "Masuknya soal benchmark (persis, parafrase, terjemahan, atau turunannya) ke data training, sehingga skor ikut mengukur hafalan. Detektor n-gram hanya menangkap salinan yang cukup persis.",
  "mod": "m15",
  "aka": [
   "kontaminasi",
   "contamination",
   "benchmark contamination"
  ],
  "also": []
 },
 {
  "term": "Konvensi semantik GenAI",
  "def": "Daftar nama span, atribut (<code>gen_ai.*</code>), metrik, dan event standar OpenTelemetry untuk operasi AI generatif. Per Des 2026 dikelola di repo <code>semantic-conventions-genai</code> (rilis v0.1.0, 21 Nov 2026) dengan status Development.",
  "mod": "m46",
  "aka": [
   "OpenTelemetry GenAI",
   "OTel GenAI",
   "semantic conventions GenAI"
  ],
  "also": []
 },
 {
  "term": "Koreksi bias",
  "def": "Pembagian \\(m_t\\) dan \\(v_t\\) Adam dengan \\(1-\\beta^t\\) untuk menghapus bias ke arah nol akibat inisialisasi \\(m_0 = v_0 = 0\\).",
  "mod": "m05",
  "aka": [
   "bias correction",
   "koreksi bias Adam"
  ],
  "also": []
 },
 {
  "term": "Korpus",
  "def": "Kumpulan teks untuk melatih atau mengevaluasi model, beserta aturan pengumpulannya: sumber, rentang waktu, filter, dan lisensi. Dua korpus dengan jumlah token sama bisa menghasilkan model yang sangat berbeda.",
  "mod": "m15",
  "aka": [
   "corpus",
   "korpus training"
  ],
  "also": []
 },
 {
  "term": "Kuantisasi",
  "def": "Memetakan angka presisi tinggi (bobot atau aktivasi) ke himpunan nilai kecil, misalnya 16 level untuk 4 bit, dengan skala dan bila perlu titik nol. Yang disimpan adalah kode bilangan bulat + parameter skala; saat dipakai, nilainya dikembalikan (dekuantisasi) \\(\\hat x = s\\,(q - z)\\).",
  "mod": "m38",
  "aka": [
   "quantization"
  ],
  "also": []
 },
 {
  "term": "Kuantisasi per kanal",
  "def": "Satu skala (dan titik nol) untuk tiap baris keluaran matriks, bukan satu untuk seluruh tensor. Mencegah baris bernilai kecil terhapus oleh outlier di baris lain.",
  "mod": "m38",
  "aka": [
   "per-channel quantization",
   "per kanal"
  ],
  "also": []
 },
 {
  "term": "Kuantisasi vektor",
  "def": "Mengganti vektor kontinu dengan entri codebook terdekat: \\(q = \\arg\\min_k \\lVert z - e_k \\rVert^2\\). Inti tokenizer gambar diskret (VQ-VAE, VQGAN).",
  "mod": "m36",
  "aka": [
   "kuantisasi VQ"
  ],
  "also": []
 },
 {
  "term": "Kunci tugas",
  "def": "Berkas penanda bahwa sebuah tugas sedang dikerjakan satu agent (mis. <code>current_tasks/&lt;tugas&gt;.txt</code>), sehingga dua agent tidak mengerjakan hal yang sama.",
  "mod": "m33",
  "aka": [
   "task lock",
   "berkas kunci"
  ],
  "also": []
 },
 {
  "term": "Kurva S",
  "def": "Peluang dua dokumen jatuh ke ember LSH yang sama sebagai fungsi kemiripan Jaccard s: \\(1-(1-s^r)^b\\) untuk b pita × r baris. Kurvanya landai pada s kecil lalu naik tajam di sekitar ambang, sehingga pasangan yang mirip hampir pasti diperiksa dan pasangan yang berbeda hampir tidak pernah.",
  "mod": "m15",
  "aka": [
   "kurva S LSH"
  ],
  "also": []
 },
 {
  "term": "Kutukan dimensi",
  "def": "Kumpulan gejala ruang berdimensi tinggi (volume meledak, data jarang, jarak terkonsentrasi) yang membuat intuisi dan metode berdimensi rendah gagal. Istilah dari Richard Bellman.",
  "mod": "m02",
  "aka": [
   "curse of dimensionality"
  ],
  "also": []
 },
 {
  "term": "KV cache",
  "def": "Penyimpanan tensor key dan value semua token sebelumnya, per layer, selama generasi. Tiap langkah hanya menghitung q, k, v token baru. Keluaran identik dengan tanpa cache; jumlah skor attention turun dari \\(\\sum t^2\\) ke \\(\\sum t\\); memori \\(2\\,L\\,K\\,d_{head}\\,T\\) angka.",
  "mod": "m13",
  "aka": [
   "KV-cache",
   "cache KV"
  ],
  "also": []
 },
 {
  "term": "KV head",
  "def": "Satu set proyeksi key dan value. Jumlahnya (<code>num_key_value_heads</code>) menentukan ukuran KV cache dan terpisah dari jumlah query head; beberapa query head boleh memakai KV head yang sama.",
  "mod": "m17",
  "aka": [
   "key-value head",
   "head key-value"
  ],
  "also": []
 },
 {
  "term": "Label klaim",
  "def": "Tiga status sumber untuk setiap kalimat tentang model tertutup: <b>dinyatakan resmi</b> (ditulis vendor atau lab pemilik di dokumen primernya), <b>diukur pihak ketiga</b> (protokol terbuka, bertanggal), <b>spekulasi</b> (beredar tanpa sumber primer). Label menyatakan sumber, bukan kebenaran.",
  "mod": "m44",
  "aka": [
   "tiga label klaim",
   "dinyatakan resmi",
   "spekulasi"
  ],
  "also": []
 },
 {
  "term": "Label mask",
  "def": "Vektor label sepanjang sekuens: ID token pada posisi yang dilatih dan −100 (<code>ignore_index</code>) di posisi lain. Semua token tetap masuk forward pass; mask hanya memilih posisi yang dihitung loss-nya.",
  "mod": "m22",
  "aka": [
   "masker label",
   "mask label",
   "assistant mask"
  ],
  "also": []
 },
 {
  "term": "Label smoothing",
  "def": "Target one-hot dicampur distribusi seragam: \\(y^{LS} = (1-\\varepsilon)y + \\varepsilon/K\\). Loss minimum tidak lagi 0, melainkan entropi \\(y^{LS}\\).",
  "mod": "m05",
  "aka": [
   "penghalusan label"
  ],
  "also": []
 },
 {
  "term": "Laju frontier",
  "def": "Kecepatan garis depan bergeser: jeda antar-rilis model teratas, kenaikan skor indeks per satuan waktu, atau waktu penggandaan time horizon. Contoh: median jeda antar-tanggal rilis tiga vendor besar 16 hari pada 2025 menjadi 6 hari pada 1 Jul–24 Des 2026.",
  "mod": "m44",
  "aka": [
   "laju garis depan",
   "frontier pace"
  ],
  "also": []
 },
 {
  "term": "Language model",
  "def": "Distribusi peluang atas barisan token. Dalam praktik difaktorkan sebagai peluang token berikutnya diberi token-token sebelumnya: \\(P(w_{1..n}) = \\prod_t P(w_t \\mid w_{&lt;t})\\), dengan token akhir <code>&lt;/s&gt;</code> agar peluang semua kalimat berjumlah 1.",
  "mod": "m03",
  "aka": [
   "model bahasa",
   "LM"
  ],
  "also": []
 },
 {
  "term": "Laporan balik",
  "def": "Ringkasan terstruktur yang dikembalikan subagent ke orchestrator, idealnya dengan field eksplisit untuk keraguan dan koreksi.",
  "mod": "m33",
  "aka": [
   "return report",
   "ringkasan balik"
  ],
  "also": []
 },
 {
  "term": "Laporan teknis",
  "def": "Dokumen panjang dari lab (sering di arXiv) yang merinci arsitektur, ukuran, data, resep training, dan evaluasi sebuah model. Umum untuk model terbuka (DeepSeek-V4, Kimi K3, GLM-5); untuk model tertutup besar perannya digantikan system card dan kartu model yang hampir diam soal arsitektur.",
  "mod": "m44",
  "aka": [
   "technical report",
   "tech report"
  ],
  "also": []
 },
 {
  "term": "Late chunking",
  "def": "Teknik Günther dkk. (2024): seluruh dokumen di-embed dulu dengan model konteks panjang, lalu representasi token dipotong per chunk sebelum pooling, sehingga vektor tiap chunk ikut \"melihat\" isi dokumen di sekitarnya.",
  "mod": "m29",
  "aka": [],
  "also": []
 },
 {
  "term": "Late interaction",
  "def": "Skema retrieval dengan satu vektor per token (ColBERT): skor = jumlah, atas token query, dari kemiripan maksimum ke token dokumen (MaxSim). Vektor token dokumen diprakomputasi; harganya ruang penyimpanan yang berlipat.",
  "mod": "m28",
  "aka": [
   "ColBERT",
   "MaxSim"
  ],
  "also": []
 },
 {
  "term": "Latensi end-to-end",
  "def": "Waktu dari permintaan dikirim sampai token terakhir diterima: \\(\\approx \\mathrm{TTFT} + (n-1)\\cdot\\mathrm{TPOT}\\).",
  "mod": "m39",
  "aka": [
   "latensi total",
   "E2E latency"
  ],
  "also": []
 },
 {
  "term": "Latent mati",
  "def": "Latent SAE yang tidak pernah aktif pada sampel data yang besar. Kapasitas kamus yang terbuang; makin besar kamus, makin banyak yang mati tanpa trik khusus (resampling, AuxK, inisialisasi terikat).",
  "mod": "m42",
  "aka": [
   "dead latent",
   "fitur mati",
   "latent tidak aktif"
  ],
  "also": []
 },
 {
  "term": "Latent video",
  "def": "Tensor laten \\(T \\times \\frac{H}{r_s} \\times \\frac{W}{r_s} \\times C\\) hasil VAE video, tempat diffusion/flow bekerja sebelum didecode menjadi frame.",
  "mod": "m36",
  "aka": [
   "laten video",
   "video latent"
  ],
  "also": []
 },
 {
  "term": "LatentMoE",
  "def": "Varian MoE yang memproyeksikan token ke dimensi laten \\(\\ell &lt; d\\) sebelum diproses expert routed, lalu memproyeksikan balik (Elango dkk., NVIDIA, arXiv 2601.18089, Jan 2026). Kimi K3 memakainya dengan \\(d\\) = 7168, \\(\\ell\\) = 3584; shared expert tetap lebar penuh.",
  "mod": "m19",
  "aka": [
   "Stable LatentMoE",
   "MoE laten"
  ],
  "also": []
 },
 {
  "term": "Layer normalization",
  "def": "Normalisasi per token di sepanjang dimensi fitur: kurangi rata-rata, bagi dengan simpangan baku (\\(\\epsilon\\) di dalam akar), lalu skala \\(\\gamma\\) dan geser \\(\\beta\\). Komputasinya sama saat training dan inferensi (Ba dkk. 2016).",
  "mod": "m12",
  "aka": [
   "LayerNorm",
   "LN"
  ],
  "also": []
 },
 {
  "term": "Learned positional embedding",
  "def": "Tabel parameter berukuran (posisi maksimum × d) yang barisnya ditambahkan ke embedding token, misalnya <code>wpe</code> GPT-2 berukuran 1024 × 768 = 786.432 parameter. Tidak ada baris untuk posisi di luar tabel, jadi model tidak bisa menerima urutan lebih panjang tanpa baris baru yang dilatih.",
  "mod": "m11",
  "aka": [
   "embedding posisi terlatih",
   "wpe",
   "absolute position embedding"
  ],
  "also": []
 },
 {
  "term": "Learning rate",
  "def": "Pengali panjang langkah \\(\\eta\\). Pada loss kuadrat dengan kelengkungan \\(\\lambda\\), gradient descent stabil hanya bila \\(\\eta &lt; 2/\\lambda\\); di atas itu loss meledak, terlalu kecil membuat training lambat.",
  "mod": "m05",
  "aka": [
   "lr",
   "laju belajar"
  ],
  "also": []
 },
 {
  "term": "Learning-rate schedule",
  "def": "Aturan mengubah learning rate terhadap langkah training, misalnya warmup lalu cosine, linear decay, OneCycle, atau WSD.",
  "mod": "m05",
  "aka": [
   "schedule",
   "lr schedule",
   "jadwal learning rate"
  ],
  "also": []
 },
 {
  "term": "Length extrapolation",
  "def": "Kemampuan model bekerja pada urutan yang lebih panjang daripada yang dilihat saat training, tanpa atau dengan sedikit training tambahan. Tabel posisi terlatih tidak bisa sama sekali; RoPE butuh skala frekuensi (PI, NTK-aware, YaRN, llama3, LongRoPE) dan biasanya fine-tuning pendek.",
  "mod": "m11",
  "aka": [
   "ekstrapolasi panjang",
   "generalisasi panjang",
   "length generalization"
  ],
  "also": []
 },
 {
  "term": "Lethal trifecta",
  "def": "Kombinasi tiga kemampuan yang membuat pencurian data lewat prompt injection mungkin (Willison, 2025): akses ke data pribadi, paparan konten tak tepercaya, dan kemampuan berkomunikasi keluar. Memutus satu kaki adalah pertahanan paling andal. Mekanismenya dibahas di M32.",
  "mod": "m43",
  "aka": [],
  "also": []
 },
 {
  "term": "Likelihood",
  "def": "Peluang data yang sudah teramati, dilihat sebagai fungsi parameter model: \\(\\mathcal{L}(\\theta) = \\prod_i q_\\theta(x_i)\\). Datanya tetap, parameternya yang diubah.",
  "mod": "m03",
  "aka": [
   "fungsi likelihood"
  ],
  "also": []
 },
 {
  "term": "Linear attention",
  "def": "Mixer urutan yang mengganti \\(\\exp(q\\cdot k)\\) dengan hasil kali fitur, sehingga seluruh masa lalu diringkas menjadi satu matriks state \\(S_t=\\sum_i v_i k_i^\\top\\). Biaya per token dan memori tetap, tetapi kapasitasnya terbatas: sekitar d pasangan ber-key ortogonal per head.",
  "mod": "m18",
  "aka": [
   "attention linear"
  ],
  "also": []
 },
 {
  "term": "Linear probe",
  "def": "Probe berupa classifier linear, mis. regresi logistik \\(\\sigma(w^\\top x + b)\\). Berhasil berarti sifat itu terbaca secara linear di titik aktivasi tersebut.",
  "mod": "m41",
  "aka": [
   "probe linear"
  ],
  "also": []
 },
 {
  "term": "Lisensi model",
  "def": "Syarat hukum pemakaian bobot sebuah checkpoint, terpisah dari lisensi kode: permisif (MIT, Apache-2.0), modified MIT, lisensi kustom berambang pendapatan atau pengguna, atau lisensi komunitas. Dicatat <b>per checkpoint</b>: DeepSeek-V3 (Des 2024) memakai DeepSeek License Agreement v1.0 untuk bobot, sedangkan DeepSeek-V3-0324 MIT.",
  "mod": "m20",
  "aka": [
   "lisensi bobot",
   "model license"
  ],
  "also": []
 },
 {
  "term": "LLM",
  "def": "<i>Large language model</i>: model bahasa berbasis neural network berparameter sangat banyak yang dilatih memprediksi token berikutnya pada korpus besar, lalu dibentuk lewat post-training untuk mengikuti instruksi.",
  "mod": "m00",
  "aka": [
   "large language model",
   "model bahasa besar"
  ],
  "also": []
 },
 {
  "term": "LLM sebagai juri",
  "def": "Memakai model bahasa untuk menilai keluaran model lain: skor rubrik, perbandingan berpasangan, atau kriteria lulus/gagal per butir. Juri punya bias posisi, panjang, dan memihak diri yang terukur, jadi harus dikalibrasi terhadap label manusia.",
  "mod": "m40",
  "aka": [
   "LLM-as-a-judge",
   "juri model",
   "juri LLM"
  ],
  "also": []
 },
 {
  "term": "LLM sebagai text encoder",
  "def": "Pola ketika LLM/VLM beku hanya mengubah prompt menjadi hidden state yang mengondisikan model diffusion terpisah (DiT/MMDiT). LLM tidak mengambil sampel token apa pun dan dijalankan sekali per gambar.",
  "mod": "m36",
  "aka": [
   "text encoder LLM",
   "LLM encoder"
  ],
  "also": []
 },
 {
  "term": "LLMOps",
  "def": "Praktik membangun, menguji, merilis, mengamati, dan memperbaiki aplikasi berbasis model bahasa secara berulang di produksi. Mewarisi MLOps, dengan tiga tambahan: model sering milik vendor dan bisa berubah atau dipensiunkan, keluaran berupa teks bebas yang sulit diukur, dan biaya dibayar per token.",
  "mod": "m46",
  "aka": [
   "LLM operations"
  ],
  "also": []
 },
 {
  "term": "Load balancer",
  "def": "Komponen yang membagi permintaan ke replika: round-robin, least-load, atau prefix-aware (mengirim ke replika yang mungkin sudah menyimpan cache awalan). Bukan router MoE.",
  "mod": "m39",
  "aka": [
   "penyeimbang beban"
  ],
  "also": []
 },
 {
  "term": "Load balancing loss",
  "def": "Loss tambahan yang mendorong token tersebar merata ke semua expert. Bentuk Switch Transformer: \\(\\alpha N \\sum_i f_i P_i\\), dengan \\(f_i\\) porsi token yang dikirim ke expert i (tanpa gradien) dan \\(P_i\\) rata-rata probabilitas router untuk expert i; bernilai 1 saat seimbang (sebelum dikali α).",
  "mod": "m19",
  "aka": [
   "auxiliary loss",
   "aux loss",
   "balance loss",
   "loss penyeimbang"
  ],
  "also": []
 },
 {
  "term": "Locality-sensitive hashing",
  "def": "Teknik hashing yang membuat objek mirip lebih mungkin jatuh ke ember yang sama. Untuk MinHash: tanda tangan dipotong menjadi b pita × r baris; dua dokumen menjadi kandidat bila satu pita identik, dengan peluang \\(1-(1-s^r)^b\\) (kurva S).",
  "mod": "m15",
  "aka": [
   "LSH",
   "locality sensitive hashing"
  ],
  "also": []
 },
 {
  "term": "Logit",
  "def": "Skor sebelum softmax, satu per token di vocabulary: log-peluang yang belum dinormalisasi, \\(\\log q_i = z_i - \\log\\sum_j e^{z_j}\\). Boleh negatif dan tidak harus berjumlah 1.",
  "mod": "m03",
  "aka": [
   "logits",
   "skor mentah"
  ],
  "also": []
 },
 {
  "term": "Logit bias",
  "def": "Konstanta yang ditambahkan ke logit token tertentu untuk mendorong atau melarangnya. Di transformers padanannya <code>sequence_bias</code>.",
  "mod": "m26",
  "aka": [
   "bias logit",
   "sequence_bias"
  ],
  "also": []
 },
 {
  "term": "Logit difference",
  "def": "Logit jawaban benar dikurangi logit jawaban pembanding di posisi akhir, mis. \\(\\text{logit}(\\text{she}) - \\text{logit}(\\text{he})\\). Metrik baku patching karena peka terhadap komponen yang menekan maupun mendorong.",
  "mod": "m41",
  "aka": [
   "LD",
   "selisih logit"
  ],
  "also": []
 },
 {
  "term": "Logit lens",
  "def": "Membaca residual di lapis tengah seolah-olah sudah lapis terakhir: \\(W_U\\,\\mathrm{norm}_{\\text{akhir}}(x_l)\\), lalu softmax (nostalgebraist 2020). Di lapis awal model ber-weight tying hasilnya cermin token masukan.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Logit scale",
  "def": "Pengali cosine sebelum softmax pada CLIP: \\(s = e^{t}\\) dengan \\(t\\) terlatih, dibatasi maksimal 100. Kebalikan temperatur: makin besar \\(s\\), makin tajam distribusi.",
  "mod": "m34",
  "aka": [
   "skala logit",
   "logit_scale"
  ],
  "also": []
 },
 {
  "term": "Logprobs",
  "def": "Logaritma peluang token yang dihasilkan (dan alternatif teratas) menurut model. Dijumlah untuk peluang barisan dan perplexity.",
  "mod": "m26",
  "aka": [
   "logprob",
   "log-probability token",
   "top logprobs"
  ],
  "also": []
 },
 {
  "term": "Long-range dependency",
  "def": "Ketergantungan antara token yang berjauhan, misalnya subjek di awal kalimat yang menentukan kata kerja di akhir (\"kucing yang … itu mengeong\").",
  "mod": "m08",
  "aka": [
   "ketergantungan jarak jauh",
   "long-term dependency"
  ],
  "also": []
 },
 {
  "term": "Lookup table",
  "def": "Matriks \\(W \\in \\mathbb R^{V\\times d}\\) yang barisnya diambil dengan indeks token. Secara matematis sama dengan one-hot \\(\\times W\\); diimplementasikan sebagai <code>nn.Embedding</code> yang langsung mengindeks baris.",
  "mod": "m07",
  "aka": [
   "tabel lookup",
   "tabel embedding"
  ],
  "also": []
 },
 {
  "term": "Loop agent",
  "def": "Siklus pikir → tool call → hasil (observasi) → pikir lagi. Tiap putaran adalah satu pemanggilan model baru yang membaca seluruh riwayat; harness yang menjalankan tool dan menempelkan hasilnya ke riwayat.",
  "mod": "m32",
  "aka": [
   "agent loop",
   "loop amati–pikir–bertindak"
  ],
  "also": []
 },
 {
  "term": "Loop Transformer",
  "def": "Transformer yang menjalankan blok layer yang sama beberapa kali per token: prelude → blok loop × c → coda. Parameter tidak bertambah; kedalaman efektif dan komputasi per token naik. Contoh 2026: Inkling 2 Mini, GLM-5.4.",
  "mod": "m21",
  "aka": [
   "looped Transformer",
   "model loop",
   "Transformer berulang"
  ],
  "also": []
 },
 {
  "term": "LoRA",
  "def": "<i>Low-rank adaptation</i> (Hu dkk. 2021): bobot beku \\(W_0\\) ditambah update \\(\\tfrac{\\alpha}{r}BA\\) berrank ≤ r, dengan \\(B\\) diinisialisasi nol sehingga keluaran awal identik dengan base. Setelah training, \\(BA\\) bisa dilebur ke \\(W_0\\), jadi inferensi tidak melambat.",
  "mod": "m23",
  "aka": [
   "low-rank adaptation",
   "adapter LoRA"
  ],
  "also": []
 },
 {
  "term": "Loss asisten saja",
  "def": "Menghitung loss hanya pada token giliran asisten, termasuk token akhir giliran. Di trl: <code>SFTConfig(assistant_only_loss=True)</code>.",
  "mod": "m22",
  "aka": [
   "assistant-only loss",
   "assistant_only_loss",
   "loss hanya asisten"
  ],
  "also": []
 },
 {
  "term": "Loss function",
  "def": "Fungsi yang mengubah prediksi dan target menjadi satu angka kesalahan. Training mencari parameter yang meminimalkannya; data dianggap tetap, parameter yang berubah.",
  "mod": "m05",
  "aka": [
   "loss",
   "fungsi loss"
  ],
  "also": []
 },
 {
  "term": "Loss-free balancing",
  "def": "Penyeimbangan tanpa loss tambahan (Wang dkk. 2024; dipakai DeepSeek-V3): bias per expert ditambahkan ke skor <b>hanya</b> untuk memilih top-k, lalu diperbarui sesudah tiap langkah menurut beban: \\(b_i \\leftarrow b_i + u\\,\\mathrm{sign}(\\bar c - c_i)\\). Bobot gating tetap dari skor asli.",
  "mod": "m19",
  "aka": [
   "auxiliary-loss-free balancing",
   "penyeimbang tanpa aux loss",
   "bias penyeimbang",
   "noaux_tc"
  ],
  "also": []
 },
 {
  "term": "Lost in the middle",
  "def": "Pola ketika model lebih baik memakai informasi di awal dan akhir konteks daripada di tengah (kurva-U, Liu dkk. 2023). Besarnya berbeda jauh antar model dan kondisi, dan berubah antar generasi model.",
  "mod": "m27",
  "aka": [
   "hilang di tengah",
   "kurva-U posisi"
  ],
  "also": []
 },
 {
  "term": "Low-rank approximation",
  "def": "Matriks rank \\(k\\) yang mendekati matriks asli: \\(A_k=\\sum_{i\\le k}\\sigma_i\\mathbf u_i\\mathbf v_i^\\top\\). Terbaik menurut teorema Eckart–Young; butuh \\(k(m+n)\\) angka, bukan \\(mn\\).",
  "mod": "m02",
  "aka": [
   "aproksimasi rank-k",
   "aproksimasi low-rank",
   "low-rank"
  ],
  "also": []
 },
 {
  "term": "LSA",
  "def": "Latent semantic analysis: embedding dari SVD terpotong matriks hitungan, \\(W_k = U_k\\Sigma_k\\). Versi asli Deerwester dkk. (1990) memakai matriks term–document untuk temu kembali dokumen.",
  "mod": "m07",
  "aka": [
   "latent semantic analysis",
   "LSI"
  ],
  "also": []
 },
 {
  "term": "LSTM",
  "def": "Long short-term memory: sel rekuren dengan cell state \\(c_t\\) dan tiga gate (input, forget, output). Jalur \\(c_t = f_t\\odot c_{t-1} + i_t\\odot g_t\\) bersifat aditif sehingga gradien bisa bertahan bila forget gate dekat 1.",
  "mod": "m08",
  "aka": [
   "long short-term memory"
  ],
  "also": []
 },
 {
  "term": "M-RoPE",
  "def": "Multimodal Rotary Position Embedding (Qwen2-VL): tiap token punya tiga ID posisi (t, h, w), dan pasangan frekuensi rotary dibagi ke tiga sumbu. Token teks memakai t = h = w sehingga setara RoPE 1D.",
  "mod": "m34",
  "aka": [
   "Multimodal RoPE",
   "MRoPE",
   "mrope"
  ],
  "also": []
 },
 {
  "term": "MAC",
  "def": "Multiply–accumulate: satu perkalian plus satu penjumlahan. Satu fully connected layer butuh \\(in\\cdot out\\) MAC per contoh, karena setiap bobot dipakai tepat sekali; ≈ \\(2\\cdot in\\cdot out\\) FLOP.",
  "mod": "m04",
  "aka": [
   "multiply-accumulate",
   "multiply–accumulate"
  ],
  "also": []
 },
 {
  "term": "Makespan",
  "def": "Waktu jam-dinding dari mulai sampai tugas terakhir selesai pada sekumpulan jalur paralel.",
  "mod": "m33",
  "aka": [
   "waktu jam-dinding"
  ],
  "also": []
 },
 {
  "term": "Mamba",
  "def": "SSM selektif (Gu &amp; Dao, 2023): \\(\\Delta_t\\), \\(B_t\\), \\(C_t\\) dihitung dari masukan, \\(A\\) diagonal negatif, dan rekurensinya dihitung dengan parallel scan yang sadar memori GPU. Penerus: Mamba-2 (2024, <i>state space duality</i>) dan Mamba-3 (2026, state bernilai kompleks dan MIMO).",
  "mod": "m21",
  "aka": [
   "Mamba-2",
   "Mamba-3",
   "SSM selektif"
  ],
  "also": []
 },
 {
  "term": "Manifest",
  "def": "Berkas kecil yang mencatat dtype, jumlah token dan byte, serta sha256 setiap shard data, supaya training bisa memastikan setiap shard utuh sebelum dibaca (<code>write_manifest</code> dan <code>verify()</code> di <code>llm_mini/data.py</code>). Tanpa timestamp, sehingga sha256 manifest-nya sendiri deterministik.",
  "mod": "m15",
  "aka": [
   "manifest.json"
  ],
  "also": []
 },
 {
  "term": "Markov assumption",
  "def": "Anggapan bahwa token berikutnya hanya bergantung pada sejumlah terbatas token terakhir: \\(P(w_t \\mid w_{&lt;t}) \\approx P(w_t \\mid w_{t-n+1:t-1})\\). Inilah satu-satunya asumsi yang membedakan n-gram dari chain rule.",
  "mod": "m03",
  "aka": [
   "asumsi Markov"
  ],
  "also": []
 },
 {
  "term": "Masa pemberitahuan pensiun",
  "def": "Jarak minimal antara pengumuman deprecation dan pensiunnya model. Per 24 Des 2026: Anthropic minimal 60 hari untuk model publik; OpenAI minimal 6 bulan untuk model GA, 3 bulan untuk varian khusus, bisa ±2 minggu untuk model preview; Google tanpa angka.",
  "mod": "m46",
  "aka": [
   "deprecation notice",
   "pensiun model",
   "model deprecation"
  ],
  "also": []
 },
 {
  "term": "Masked diffusion",
  "def": "Diffusion diskret dengan keadaan menyerap [MASK]. Proses maju me-mask tiap token secara independen dengan peluang \\(t\\) (jadwal linear); objektifnya cross-entropy pada token ter-mask berbobot \\(1/t\\), yang merupakan batas atas NLL. Dengan denoiser eksak batas itu ketat.",
  "mod": "m21",
  "aka": [
   "absorbing diffusion",
   "MDLM",
   "masked diffusion LM"
  ],
  "also": []
 },
 {
  "term": "Masked language modeling",
  "def": "Objektif menebak token yang ditutup dari konteks kiri dan kanan. BERT memilih 15 % posisi: 80 % diganti <code>[MASK]</code>, 10 % kata acak, 10 % dibiarkan; loss hanya dihitung di posisi terpilih (label −100 di posisi lain).",
  "mod": "m14",
  "aka": [
   "MLM",
   "masked LM"
  ],
  "also": []
 },
 {
  "term": "Matriks",
  "def": "Susunan angka \\(m\\times n\\) yang bertindak sebagai transformasi linear dari \\(\\mathbb R^n\\) ke \\(\\mathbb R^m\\). Kolom ke-\\(j\\) adalah tujuan vektor basis \\(\\mathbf e_j\\).",
  "mod": "m02",
  "aka": [
   "matrix"
  ],
  "also": []
 },
 {
  "term": "Matryoshka embedding",
  "def": "Embedding yang dilatih dengan loss pada beberapa awalan bersarang sekaligus (Kusupati dkk. 2022), sehingga d′ dimensi pertama juga embedding yang baik dan vektor boleh dipotong tanpa melatih ulang.",
  "mod": "m28",
  "aka": [
   "Matryoshka Representation Learning",
   "MRL",
   "Matryoshka"
  ],
  "also": []
 },
 {
  "term": "Maximum likelihood estimation",
  "def": "Memilih parameter yang membuat data paling mungkin. Untuk distribusi kategorikal hasilnya frekuensi relatif \\(\\hat\\theta_k = c_k/N\\) (diturunkan dengan pengali Lagrange).",
  "mod": "m03",
  "aka": [
   "MLE",
   "estimasi likelihood maksimum"
  ],
  "also": []
 },
 {
  "term": "MCP",
  "def": "Model Context Protocol: protokol terbuka berbasis JSON-RPC 2.0 yang menghubungkan aplikasi AI (host) dengan penyedia tool, data, dan prompt (server). Versi terbaru 2026-07-28 bersifat stateless: setiap request membawa <code>_meta</code> berisi versi protokol dan capabilities client. Dikelola Agentic AI Foundation (Linux Foundation) sejak 9 Des 2025.",
  "mod": "m31",
  "aka": [
   "Model Context Protocol"
  ],
  "also": []
 },
 {
  "term": "MCP client",
  "def": "Komponen di dalam host yang berhubungan dengan tepat satu MCP server (1:1) dan melampirkan versi protokol serta capabilities pada setiap request.",
  "mod": "m31",
  "aka": [
   "client MCP"
  ],
  "also": []
 },
 {
  "term": "MCP server",
  "def": "Program atau layanan yang menyediakan tools, resources, dan prompts lewat MCP, sebagai proses lokal (stdio) atau layanan jarak jauh (Streamable HTTP). Server tidak melihat seluruh percakapan dan tidak bisa melihat server lain.",
  "mod": "m31",
  "aka": [
   "server MCP"
  ],
  "also": []
 },
 {
  "term": "Mechanistic interpretability",
  "def": "Upaya merekayasa balik komputasi jaringan menjadi komponen dan mekanisme yang bisa dipahami manusia (head, MLP, arah di ruang aktivasi), lalu menguji penjelasan itu secara kausal dengan intervensi.",
  "mod": "m41",
  "aka": [
   "interpretability mekanistik",
   "mech interp"
  ],
  "also": []
 },
 {
  "term": "Media resolution",
  "def": "Parameter Gemini API yang menetapkan anggaran token per gambar, frame video, atau halaman PDF (gambar: low 280, medium 560, high 1.120, ultra_high 2.240; video 70 atau 280 per frame).",
  "mod": "m34",
  "aka": [
   "media_resolution"
  ],
  "also": []
 },
 {
  "term": "Memori agent",
  "def": "Semua cara agent menyimpan dan mengambil informasi di luar satu pemanggilan model: konteks (jangka pendek) serta catatan, berkas, basis data, atau retrieval (jangka panjang). Taksonomi CoALA: working, episodic, semantic, procedural.",
  "mod": "m32",
  "aka": [
   "agent memory",
   "memori jangka panjang agent"
  ],
  "also": []
 },
 {
  "term": "Memori di luar konteks",
  "def": "Informasi yang disimpan di luar context window (berkas catatan, basis data, indeks) dan dimuat kembali hanya saat dibutuhkan, misalnya lewat memory tool atau retrieval. Model tidak mengingat apa pun di antara permintaan; memori produk adalah catatan yang disuntikkan kembali ke konteks.",
  "mod": "m27",
  "aka": [
   "memori eksternal",
   "catatan di luar konteks"
  ],
  "also": []
 },
 {
  "term": "Memori saat inferensi",
  "def": "Modul yang bobotnya diperbarui selama inferensi, mis. dengan gradien \"surprise\" (Titans), untuk menyimpan ringkasan konteks berukuran tetap. Berbeda dari KV cache (menyimpan token apa adanya) dan dari fine-tuning (diubah sebelum dipakai).",
  "mod": "m21",
  "aka": [
   "test-time memory",
   "memori Titans",
   "memori yang belajar saat inferensi"
  ],
  "also": []
 },
 {
  "term": "Merge rule",
  "def": "Satu baris aturan BPE \"gabungkan a dan b menjadi ab\" beserta peringkatnya. Daftar merge urut peringkat (mis. 50.000 baris <code>merges.txt</code> GPT-2) adalah isi utama tokenizer BPE.",
  "mod": "m06",
  "aka": [
   "aturan merge",
   "merge",
   "merges"
  ],
  "also": []
 },
 {
  "term": "Mesin inferensi",
  "def": "Perangkat lunak yang memuat bobot, menjadwalkan permintaan (batching, KV cache, prefix cache), menjalankan kernel, dan membuka API. Contoh: vLLM, SGLang, llama.cpp (llama-server), TensorRT-LLM.",
  "mod": "m39",
  "aka": [
   "inference engine",
   "serving engine"
  ],
  "also": []
 },
 {
  "term": "Meta-harness",
  "def": "Sistem dengan antarmuka umum (sesi, harness, sandbox) yang bisa menampung berbagai harness; sebutan Anthropic untuk Managed Agents (Apr 2026).",
  "mod": "m33",
  "aka": [],
  "also": []
 },
 {
  "term": "Metadata safetensors",
  "def": "Informasi bobot yang bisa dibaca tanpa mengunduh bobot. Ada dua: (1) header berkas <code>.safetensors</code> (nama, dtype, shape, offset tiap tensor; jumlah elemen <b>fisik</b>), dibaca lewat HTTP range; (2) ringkasan API Hub <code>safetensors.total</code>, jumlah <b>logis</b> menurut aturan server (FP4 yang dikemas dihitung ×2, tensor skala dibuang, buffer ikut, tensor skalar dihitung 0).",
  "mod": "m20",
  "aka": [
   "header safetensors",
   "safetensors.total"
  ],
  "also": []
 },
 {
  "term": "MFU",
  "def": "Model FLOPs Utilization: FLOPs model yang berguna per detik (6N per token, tanpa menghitung recompute) dibagi FLOPs puncak perangkat. Run besar yang baik ada di 38–46% (Llama 3, PaLM). HFU menghitung recompute juga, jadi selalu ≥ MFU.",
  "mod": "m16",
  "aka": [
   "Model FLOPs Utilization"
  ],
  "also": []
 },
 {
  "term": "Min-p sampling",
  "def": "Membuang token dengan peluang di bawah \\(p_{\\text{base}}\\cdot\\max p\\). Ambangnya relatif terhadap token teratas, sehingga ketat saat distribusi tajam dan longgar saat datar.",
  "mod": "m26",
  "aka": [
   "min-p"
  ],
  "also": []
 },
 {
  "term": "MinHash",
  "def": "Tanda tangan K angka untuk sebuah himpunan shingle: tiap angka = nilai hash minimum atas semua shingle dokumen di bawah satu fungsi hash acak. Peluang dua tanda tangan sama di satu posisi tepat sama dengan kemiripan Jaccard kedua himpunan.",
  "mod": "m15",
  "aka": [
   "tanda tangan MinHash",
   "minhashing"
  ],
  "also": []
 },
 {
  "term": "Mini-batch",
  "def": "Sekelompok kecil contoh untuk satu langkah. Gradiennya penaksir tak bias gradien penuh, dengan varians yang mengecil sebanding 1/B.",
  "mod": "m05",
  "aka": [
   "batch"
  ],
  "also": []
 },
 {
  "term": "Minimum detectable effect",
  "def": "Selisih terkecil yang bisa dideteksi dengan taraf α dan power tertentu pada n soal: \\((z_{\\alpha/2} + z_{\\beta})\\sqrt{\\sigma_d^2/n}\\). Pada n = 500 dan akurasi ±70%: ±8,1 poin tak berpasangan, ±5,7 poin berpasangan (ρ = 0,5).",
  "mod": "m40",
  "aka": [
   "MDE",
   "selisih terkecil yang bisa dideteksi"
  ],
  "also": []
 },
 {
  "term": "Mixed precision",
  "def": "Training dengan forward/backward dalam 16 atau 8 bit (bf16, fp16, FP8) sementara master weights dan update optimizer tetap fp32. Menghemat waktu dan memori aktivasi, tetapi tidak mengurangi 16 byte state per parameter AdamW.",
  "mod": "m16",
  "aka": [
   "presisi campuran",
   "AMP"
  ],
  "also": []
 },
 {
  "term": "Mixer urutan hibrida",
  "def": "Susunan layer yang mencampur beberapa jenis mixer urutan dalam satu model, mis. 3 layer linear : 1 layer attention penuh (Qwen3.5, Kimi Linear) atau linear + attention jarang (Qwen4).",
  "mod": "m18",
  "aka": [
   "arsitektur hibrida",
   "pola hibrida"
  ],
  "also": []
 },
 {
  "term": "Mixture of Experts",
  "def": "Arsitektur yang menyimpan banyak sub-jaringan (<i>expert</i>) dan memakai router untuk memilih sebagian kecil per masukan. Di LLM, layer MoE menggantikan FFN di blok Transformer dan dihitung per token: \\(y = \\sum_{i \\in \\mathcal T} g_i\\,E_i(x)\\), dengan \\(\\mathcal T\\) = k expert terpilih.",
  "mod": "m19",
  "aka": [
   "MoE",
   "mixture-of-experts",
   "layer MoE"
  ],
  "also": []
 },
 {
  "term": "MLP",
  "def": "Multilayer perceptron: rangkaian fully connected layer dengan fungsi aktivasi di antaranya. Layer terakhir biasanya tanpa aktivasi dan mengeluarkan logit atau nilai regresi.",
  "mod": "m04",
  "aka": [
   "multilayer perceptron",
   "multi-layer perceptron"
  ],
  "also": []
 },
 {
  "term": "Modality gap",
  "def": "Jarak sistematis antara wilayah vektor gambar dan wilayah vektor teks dalam ruang bersama model kontrastif (Liang dkk., 2022). Akibatnya cosine pasangan benar pun kecil (CLIP: 0,33–0,42) walau peringkatnya benar.",
  "mod": "m34",
  "aka": [
   "celah modalitas"
  ],
  "also": []
 },
 {
  "term": "Mode batch",
  "def": "Pengiriman permintaan secara asinkron dengan diskon sebagai ganti hasil yang tidak segera: 50% di OpenAI, Anthropic, dan Google (24 Des 2026). Di Anthropic tidak bisa digabung dengan mode cepat.",
  "mod": "m45",
  "aka": [
   "Batch API",
   "diskon batch"
  ],
  "also": []
 },
 {
  "term": "Mode cepat",
  "def": "Layanan berprioritas atau berkecepatan output lebih tinggi dengan premi: OpenAI Fast 2× (pengganti Priority processing sejak 30 Jul 2026) dan Ultrafast 3–6×, Anthropic fast mode 2×, Google Priority 1,8× (24 Des 2026).",
  "mod": "m45",
  "aka": [
   "fast mode",
   "Priority",
   "priority processing",
   "Ultrafast"
  ],
  "also": []
 },
 {
  "term": "Mode ketat",
  "def": "Setelan (<code>strict: true</code> di Anthropic dan OpenAI, mode <code>validated</code> di Gemini) yang memaksa argumen tool mengikuti skema lewat constrained decoding di sisi server. Menjamin bentuk, bukan makna.",
  "mod": "m31",
  "aka": [
   "strict tool use",
   "strict mode"
  ],
  "also": []
 },
 {
  "term": "Model bergerbang akses",
  "def": "Model atau konfigurasi yang hanya tersedia bagi organisasi atau pengguna terverifikasi untuk tujuan tertentu, dengan pemantauan tetap berjalan. Contoh per Des 2026: Claude Mythos 5.2 (organisasi terverifikasi), Trusted Access for Cyber dan GPT-Rosalind (OpenAI).",
  "mod": "m43",
  "aka": [
   "akses bergerbang",
   "trusted access"
  ],
  "also": []
 },
 {
  "term": "Model Bradley–Terry",
  "def": "Model peluang perbandingan berpasangan: tiap peserta punya kekuatan \\(\\theta\\) dan \\(P(i \\succ j) = \\sigma(\\theta_i - \\theta_j)\\). Hanya selisih yang bermakna. Dasar papan arena (dan reward model di M24).",
  "mod": "m40",
  "aka": [
   "Bradley–Terry",
   "Bradley-Terry",
   "model BT"
  ],
  "also": []
 },
 {
  "term": "Model card",
  "def": "Dokumen pendamping model yang menjelaskan detail model, penggunaan yang dimaksud, faktor, metrik, data evaluasi dan training, analisis kuantitatif, pertimbangan etis, serta peringatan (kerangka Mitchell dkk. 2019).",
  "mod": "m00",
  "aka": [],
  "also": []
 },
 {
  "term": "Model collapse",
  "def": "Degradasi ketika model dilatih berulang pada keluaran model generasi sebelumnya sehingga ekor distribusi asli menghilang (Shumailov dkk.). Eksperimen menunjukkan ini terutama terjadi bila data asli diganti, bukan diakumulasi (Gerstgrasser dkk. 2024).",
  "mod": "m15",
  "aka": [
   "keruntuhan model"
  ],
  "also": []
 },
 {
  "term": "Model frontier",
  "def": "Model yang pada tanggal tertentu berada di dekat puncak indeks kemampuan gabungan (mis. di dalam CI model teratas ECI Epoch), atau flagship terbaru dari lab yang biasa menempati puncak itu. Definisinya selalu bertanggal: per 24 Des 2026 garis depan dipegang GPT-6.3 Astra, Claude Opus 5.6 dan Fable 5.2, serta Gemini Carbon dan Neon.",
  "mod": "m44",
  "aka": [
   "frontier model",
   "model terdepan"
  ],
  "also": []
 },
 {
  "term": "Model gated",
  "def": "Repositori yang berkasnya baru bisa diunduh setelah pengguna menyetujui syarat (API: <code>gated: \"manual\"</code> atau <code>\"auto\"</code>). Metadata API tetap terbaca (Llama 3.1 8B: <code>safetensors.total</code> 8.030.261.248), tetapi unduhan tanpa izin memberi HTTP 401 dan <code>AutoConfig</code> melempar <code>OSError</code>.",
  "mod": "m20",
  "aka": [
   "repo gated",
   "gated repo",
   "gated: manual"
  ],
  "also": []
 },
 {
  "term": "Model merging",
  "def": "Menggabungkan bobot beberapa model atau adapter dari base yang sama menjadi satu model tanpa training tambahan: rata-rata (model soup), task arithmetic, TIES, DARE, Fisher. Konflik tanda antar-update tidak bisa dihapus, hanya dipilih.",
  "mod": "m23",
  "aka": [
   "merging",
   "penggabungan model"
  ],
  "also": []
 },
 {
  "term": "Model omni",
  "def": "Satu model yang menerima beberapa modalitas (teks, gambar, audio, video) dan menghasilkan lebih dari teks, minimal teks + suara. Contoh: Qwen2.5-Omni, Qwen3-Omni, MiniCPM-o 4.5.",
  "mod": "m35",
  "aka": [
   "omni model",
   "omni",
   "model omni-modal"
  ],
  "also": []
 },
 {
  "term": "Model open-weight",
  "def": "Model yang bobotnya bisa diunduh dan dijalankan sendiri. Lisensinya menentukan apa yang boleh dilakukan; data dan kode training belum tentu ikut dirilis.",
  "mod": "m00",
  "aka": [
   "open-weight",
   "bobot terbuka"
  ],
  "also": []
 },
 {
  "term": "Model ternary",
  "def": "Model yang bobotnya hanya −1, 0, +1 (informasi \\(\\log_2 3 \\approx 1{,}585\\) bit per bobot) dengan skala per matriks. Harus dilatih begitu sejak awal (BitNet b1.58); kuantisasi ternary pasca-training merusak model biasa.",
  "mod": "m38",
  "aka": [
   "1,58 bit",
   "ternary"
  ],
  "also": []
 },
 {
  "term": "Model terpadu",
  "def": "Satu model (satu backbone) yang memahami dan menghasilkan lebih dari satu modalitas, mis. teks dan gambar: Chameleon, Janus-Pro, BAGEL, HunyuanImage 3.0. Terpadu tidak otomatis lebih bermutu daripada pipeline terpisah.",
  "mod": "m36",
  "aka": [
   "unified model",
   "model multimodal terpadu"
  ],
  "also": []
 },
 {
  "term": "Model tertutup",
  "def": "Model yang hanya bisa diakses lewat API atau produk vendor. Bobot, arsitektur, dan jumlah parameternya tidak dipublikasikan.",
  "mod": "m00",
  "aka": [
   "closed model",
   "model proprietary"
  ],
  "also": []
 },
 {
  "term": "Model tingkat byte",
  "def": "Model yang membaca byte mentah tanpa tokenizer subword. Supaya deretnya tidak terlalu panjang, byte biasanya dikelompokkan: patch dinamis berbasis entropi (BLT) atau chunk yang dipelajari (H-Net).",
  "mod": "m21",
  "aka": [
   "byte-level model",
   "model tanpa tokenizer",
   "tokenizer-free"
  ],
  "also": []
 },
 {
  "term": "Modul target",
  "def": "Lapis linear yang dipasangi adapter, mis. <code>q_proj</code> dan <code>v_proj</code>, atau <code>\"all-linear\"</code> (semua linear kecuali lapis keluaran). Menurut QLoRA (2023) dan Thinking Machines (2025), memasang di semua lapis linear lebih menentukan daripada memilih r.",
  "mod": "m23",
  "aka": [
   "target_modules",
   "target modules"
  ],
  "also": []
 },
 {
  "term": "MoE sangat jarang",
  "def": "Aturan praktis kursus ini: MoE dengan ratusan expert routed per layer dan porsi expert aktif k/E sekitar 3% atau kurang (porsi parameter aktif sekitar 5% atau kurang). Contoh: DeepSeek-V3 8 dari 256, Kimi K3 16 dari 896.",
  "mod": "m19",
  "aka": [
   "ultra-sparse MoE",
   "MoE sangat sparse",
   "sangat jarang"
  ],
  "also": []
 },
 {
  "term": "Momentum",
  "def": "Buffer kecepatan \\(b \\leftarrow \\mu b + g\\) yang menumpuk gradien dari langkah-langkah sebelumnya. Pada gradien konstan langkahnya mendekati \\(\\eta/(1-\\mu)\\) kali gradien, jadi 10× lr untuk \\(\\mu = 0{,}9\\).",
  "mod": "m05",
  "aka": [
   "momentum SGD"
  ],
  "also": []
 },
 {
  "term": "Monitorability",
  "def": "Sejauh mana pengamat (manusia atau model monitor) bisa mendeteksi perilaku yang tidak diinginkan dari chain-of-thought dan aksi model. Bisa ada tanpa faithfulness penuh, dan bisa hilang bila CoT ditekan langsung saat training.",
  "mod": "m25",
  "aka": [
   "CoT monitorability",
   "keterpantauan"
  ],
  "also": []
 },
 {
  "term": "MRTR",
  "def": "Multi Round-Trip Requests: pola MCP 2026-07-28 saat server butuh masukan tambahan. Server membalas <code>resultType: \"input_required\"</code> + <code>inputRequests</code> + <code>requestState</code>; client mengumpulkan jawaban lalu mengulang request asli dengan id JSON-RPC baru, <code>inputResponses</code>, dan <code>requestState</code> yang sama persis.",
  "mod": "m31",
  "aka": [
   "Multi Round-Trip Requests",
   "InputRequiredResult"
  ],
  "also": []
 },
 {
  "term": "Multi-head attention",
  "def": "\\(h\\) head paralel yang keluarannya digabung (concat) lalu diproyeksikan dengan \\(W_O\\). Bentuk klasik (\\(h\\,d_\\text{head} = d\\)) punya \\(4d^2 + 4d\\) parameter berapa pun \\(h\\).",
  "mod": "m10",
  "aka": [
   "MHA",
   "multi head attention"
  ],
  "also": []
 },
 {
  "term": "Multi-head latent attention",
  "def": "Attention DeepSeek-V2 yang menyimpan satu vektor laten berdimensi rendah per token (\\(d_c\\)) plus satu kunci RoPE bersama (\\(d_h^R\\)), lalu membangun ulang key dan value per head dari laten itu. DeepSeek-V3: 512 + 64 = 576 elemen per token per layer.",
  "mod": "m17",
  "aka": [
   "MLA",
   "KV laten"
  ],
  "also": []
 },
 {
  "term": "Multi-query attention",
  "def": "Varian multi-head attention di mana semua query head berbagi <b>satu</b> key head dan <b>satu</b> value head (Shazeer 2019). Cache per token per layer hanya \\(2 d_h\\) elemen. Jumlah pola attention tetap sama dengan jumlah query head.",
  "mod": "m17",
  "aka": [
   "MQA",
   "multi-query"
  ],
  "also": []
 },
 {
  "term": "Multi-token prediction",
  "def": "Objektif training yang meminta model menebak beberapa token ke depan dari satu posisi: lewat n kepala paralel di atas batang bersama (Gloeckle dkk. 2024) atau modul berurutan yang menjaga rantai kausal (DeepSeek-V3). Modulnya bisa dibuang saat inferensi atau dipakai sebagai draft head. Di checkpoint ia tampil sebagai tensor ber-awalan <code>mtp.</code> atau layer indeks ke-L.",
  "mod": "m20",
  "aka": [
   "MTP",
   "prediksi multi-token"
  ],
  "also": []
 },
 {
  "term": "Multimodal native",
  "def": "Kemampuan multimodal dilatih sebagai bagian dari model utama dan dirilis dalam checkpoint yang sama, bukan adaptor terpisah yang ditempel belakangan. Config-nya memuat <code>vision_config</code> di samping konfigurasi teks.",
  "mod": "m34",
  "aka": [
   "native multimodal"
  ],
  "also": []
 },
 {
  "term": "Muon",
  "def": "Optimizer untuk matriks bobot 2D: momentum lalu ortogonalisasi update dengan iterasi Newton–Schulz, sehingga semua arah singular melangkah dengan besar serupa. Bawaan <code>torch.optim</code> sejak torch 2.9.",
  "mod": "m05",
  "aka": [
   "optimizer Muon"
  ],
  "also": []
 },
 {
  "term": "Musim dingin AI",
  "def": "Periode ketika ekspektasi yang terlalu tinggi berbalik menjadi kekecewaan, lalu dana dan minat riset menyusut bertahun-tahun. Dokumen pemicunya antara lain laporan ALPAC (1966) dan laporan Lighthill (1973).",
  "mod": "m01",
  "aka": [
   "AI winter",
   "musim dingin"
  ],
  "also": []
 },
 {
  "term": "N-gram",
  "def": "Barisan n token berurutan. Language model n-gram memprediksi token dari n−1 token sebelumnya dengan tabel hitungan: \\(\\hat P(w \\mid h) = C(h\\,w)/\\sum_v C(h\\,v)\\).",
  "mod": "m03",
  "aka": [
   "n-gram",
   "bigram",
   "trigram"
  ],
  "also": []
 },
 {
  "term": "N-gram embedding",
  "def": "Tabel embedding besar yang diindeks dengan hash dari beberapa token terakhir (bigram, trigram, …), lalu ditambahkan ke residual stream di layer tertentu setelah disaring gerbang kontekstual. Versi modernnya, Engram (Cheng dkk., arXiv 2601.07372), disebut <i>conditional memory</i>: lookup O(1) yang menambah parameter tanpa menambah FLOPs berarti. Qwen4-35B-A3B menyimpan 20.480.458.752 parameter tabel n-gram (36,04% bobotnya).",
  "mod": "m20",
  "aka": [
   "Engram",
   "memori bersyarat",
   "conditional memory",
   "tabel n-gram"
  ],
  "also": []
 },
 {
  "term": "nanoGPT",
  "def": "Repositori Karpathy (lisensi MIT) berisi <code>model.py</code> dan <code>train.py</code> ±300 baris yang mereproduksi GPT-2 124M. Sejak November 2025 README-nya menyebut repositori itu usang dan mengarahkan ke nanochat; gaya kodenya tetap acuan M13 karena paling mudah dibaca.",
  "mod": "m13",
  "aka": [],
  "also": []
 },
 {
  "term": "Negative log-likelihood",
  "def": "\\(-\\sum_i \\log q_\\theta(x_i)\\). Besaran yang diminimalkan saat training; rata-ratanya per token sama dengan cross-entropy antara distribusi data empiris dan model.",
  "mod": "m03",
  "aka": [
   "NLL"
  ],
  "also": []
 },
 {
  "term": "Negative sampling",
  "def": "Pengganti softmax penuh: pasangan nyata (kata, konteks) dibedakan dari \\(k\\) pasangan noise dengan klasifikasi logistik. Noise diambil dari \\(U(w)^{3/4}\\). Biaya per pasangan \\(O((k+1)d)\\), bukan \\(O(Vd)\\).",
  "mod": "m07",
  "aka": [
   "sampel negatif",
   "NEG",
   "contoh negatif"
  ],
  "also": []
 },
 {
  "term": "Nesterov momentum",
  "def": "Varian momentum yang melangkah dengan \\(g + \\mu b\\) alih-alih \\(b\\), seakan \"melihat ke depan\" satu langkah.",
  "mod": "m05",
  "aka": [
   "Nesterov"
  ],
  "also": []
 },
 {
  "term": "Net score",
  "def": "Fraksi jawaban benar dikurangi fraksi jawaban salah; abstain bernilai 0. Dipakai system card Anthropic dengan AA-Omniscience.",
  "mod": "m30",
  "aka": [
   "skor bersih"
  ],
  "also": []
 },
 {
  "term": "Neural language model",
  "def": "Language model yang memetakan konteks ke distribusi token berikutnya lewat jaringan saraf, biasanya dengan embedding kata yang dipelajari. Dimulai dari Bengio dkk. (2003): embedding → konkatenasi → tanh → softmax.",
  "mod": "m08",
  "aka": [
   "neural LM",
   "NPLM",
   "model bahasa neural"
  ],
  "also": []
 },
 {
  "term": "Neuron",
  "def": "Unit hitung \\(a=\\varphi(\\mathbf w\\cdot\\mathbf x+b)\\): dot product input dengan vektor bobot, ditambah bias, lalu dilewatkan ke fungsi aktivasi. Di sebuah layer, satu neuron = satu baris matriks bobot beserta bias dan aktivasinya. Hanya terinspirasi neuron biologis, tidak menirunya.",
  "mod": "m04",
  "aka": [
   "neuron buatan"
  ],
  "also": []
 },
 {
  "term": "Next sentence prediction",
  "def": "Objektif kedua BERT: menebak apakah kalimat B benar-benar lanjutan kalimat A atau kalimat acak (pasangan asli vs acak, 50/50 di kode asli).",
  "mod": "m14",
  "aka": [
   "NSP"
  ],
  "also": []
 },
 {
  "term": "NF4",
  "def": "Tipe 4-bit dari QLoRA: 16 nilai dari kuantil distribusi normal yang dinormalisasi ke [−1, 1], dipakai dengan skala absmax per blok 64. Bukan format floating point, melainkan tabel lookup yang rapat di sekitar nol.",
  "mod": "m38",
  "aka": [
   "NormalFloat 4-bit",
   "NormalFloat"
  ],
  "also": []
 },
 {
  "term": "NFE",
  "def": "Number of function evaluations: jumlah forward pass berurutan untuk menghasilkan keluaran. AR dengan KV cache: N untuk N token; diffusion satu kanvas: k langkah, tetapi tiap langkah memproses seluruh kanvas.",
  "mod": "m21",
  "aka": [
   "number of function evaluations",
   "forward berurutan"
  ],
  "also": []
 },
 {
  "term": "Noising",
  "def": "Arah patching: run bersih ditambal dengan aktivasi run rusak. Kerusakan besar berarti aktivasi itu perlu; bila ada jalur cadangan, hasilnya bisa berbeda dari denoising.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Non-inferioritas",
  "def": "Membuktikan kandidat tidak lebih buruk dari dasar melebihi margin m, yaitu batas bawah CI selisih > −m. Berbeda dari \"tidak terbukti lebih buruk\".",
  "mod": "m46",
  "aka": [
   "non-inferiority"
  ],
  "also": []
 },
 {
  "term": "NoPE",
  "def": "No Positional Encoding: model atau layer tanpa informasi posisi eksplisit. Pada decoder causal, posisi masih bisa disimpulkan dari causal mask (Haviv dkk. 2022). Model 2025–2026 memakainya di sebagian layer (mis. tiap layer ke-4) atau di semua layer attention penuh.",
  "mod": "m11",
  "aka": [
   "No Positional Encoding",
   "tanpa positional encoding"
  ],
  "also": []
 },
 {
  "term": "Norma",
  "def": "Ukuran panjang vektor. L2: \\(\\sqrt{\\sum v_i^2}\\); L1: \\(\\sum|v_i|\\); L∞: \\(\\max|v_i|\\). Untuk matriks, norma Frobenius \\(\\lVert A\\rVert_F=\\sqrt{\\sum_{ij}a_{ij}^2}=\\sqrt{\\sum_i\\sigma_i^2}\\).",
  "mod": "m02",
  "aka": [
   "norm",
   "panjang vektor",
   "norma L2",
   "norma L1",
   "norma Frobenius"
  ],
  "also": []
 },
 {
  "term": "Normalisasi Unicode",
  "def": "Mengubah teks ke bentuk baku (NFC, NFD, NFKC, NFKD) agar urutan code point yang tampak sama menjadi identik. NFC menyusun e + ◌́ menjadi é; NFKC juga melebur bentuk kompatibilitas (ﬁ → fi, ² → 2).",
  "mod": "m06",
  "aka": [
   "normalisasi",
   "NFC",
   "NFD",
   "NFKC",
   "Unicode normalization"
  ],
  "also": []
 },
 {
  "term": "Observability LLM",
  "def": "Kemampuan menjawab \"apa yang terjadi pada permintaan ini dan mengapa\" dari data yang dicatat: jejak, metrik (latensi, token, biaya, error), log, dan sinyal mutu (skor evaluasi daring, umpan balik, keluhan).",
  "mod": "m46",
  "aka": [
   "observability",
   "LLM observability"
  ],
  "also": []
 },
 {
  "term": "On-policy distillation",
  "def": "Murid dilatih pada jawaban yang ia hasilkan sendiri untuk meminimalkan reverse KL ke model guru. DeepSeek-V4 memakainya untuk menggabungkan spesialis hasil RL menjadi satu model.",
  "mod": "m24",
  "aka": [
   "OPD"
  ],
  "also": []
 },
 {
  "term": "One-hot",
  "def": "Vektor berdimensi \\(V\\) (ukuran kosakata) dengan tepat satu entri 1 dan sisanya 0. Dua kata berbeda selalu ortogonal: cosine 0 dan jarak Euclid \\(\\sqrt 2\\), jadi one-hot tidak membawa informasi kemiripan.",
  "mod": "m07",
  "aka": [
   "one-hot encoding",
   "vektor one-hot"
  ],
  "also": []
 },
 {
  "term": "OOV",
  "def": "Out-of-vocabulary: kata atau simbol yang tidak ada di vocabulary, biasanya diganti <code>&lt;UNK&gt;</code> sehingga informasinya hilang. Byte-level BPE menghilangkan OOV.",
  "mod": "m06",
  "aka": [
   "out-of-vocabulary",
   "kata tak dikenal"
  ],
  "also": []
 },
 {
  "term": "Optical compression",
  "def": "Menyimpan teks sebagai gambar lalu membacanya ulang dengan token visual yang lebih sedikit (DeepSeek-OCR): presisi OCR 97% pada rasio kompresi < 10×, ±60% pada 20×.",
  "mod": "m34",
  "aka": [
   "kompresi optis"
  ],
  "also": []
 },
 {
  "term": "Optimasi prompt",
  "def": "Mencari instruksi dan contoh yang memaksimalkan sebuah metrik pada data evaluasi secara otomatis, dengan LLM sebagai pengusul kandidat (APE, OPRO, DSPy/MIPROv2, GEPA). Tanpa metrik dan data yang dipercaya, optimizer tidak punya sinyal.",
  "mod": "m27",
  "aka": [
   "prompt optimization",
   "optimasi prompt otomatis"
  ],
  "also": []
 },
 {
  "term": "Orchestrator",
  "def": "Agent (atau skrip) yang memecah tugas, menulis brief, mendelegasikan ke agent lain, lalu menggabungkan hasilnya. Ia memegang rencana keseluruhan.",
  "mod": "m33",
  "aka": [
   "orkestrator",
   "lead agent",
   "agent utama"
  ],
  "also": []
 },
 {
  "term": "Ortogonal",
  "def": "Tegak lurus: dot product 0. Basis ortonormal = saling tegak lurus dan panjang 1. Matriks ortogonal (\\(Q^\\top Q=I\\)) menjaga panjang dan semua dot product.",
  "mod": "m02",
  "aka": [
   "tegak lurus",
   "ortonormal",
   "matriks ortogonal"
  ],
  "also": []
 },
 {
  "term": "Output gate",
  "def": "Gate \\(o_t\\) LSTM yang menentukan seberapa banyak \\(\\tanh(c_t)\\) tampil sebagai hidden state \\(h_t\\).",
  "mod": "m08",
  "aka": [
   "gerbang output"
  ],
  "also": []
 },
 {
  "term": "OV circuit",
  "def": "Bagian head yang menentukan apa yang ditulis ke residual stream dari posisi yang diperhatikan: \\(W_{OV} = W_VW_O^{(h)}\\). Menjawab \"apa yang disalin atau ditekan\". Bobot besar dengan OV yang menekan memberi kontribusi negatif.",
  "mod": "m10",
  "aka": [
   "sirkuit OV",
   "output-value circuit"
  ],
  "also": []
 },
 {
  "term": "Overfitting",
  "def": "Model makin cocok dengan data latih tetapi memburuk pada data validasi; celah antara loss latih dan loss validasi melebar.",
  "mod": "m05",
  "aka": [
   "overfit"
  ],
  "also": []
 },
 {
  "term": "Pacing the frontier",
  "def": "Usulan industri 2026 untuk mengatur laju pengembangan model terdepan dengan metrik bersama (pretraining loss, indeks kemampuan, kemampuan menghindari monitor). Diskusinya membuat OpenAI (22 Nov 2026) dan Anthropic (4 Des 2026) mempublikasikan kurva pretraining loss mereka: tren, bukan resep.",
  "mod": "m44",
  "aka": [
   "mengatur laju garis depan"
  ],
  "also": []
 },
 {
  "term": "PackedSequence",
  "def": "Struktur PyTorch untuk batch sekuens berbeda panjang (dibuat <code>pack_padded_sequence</code>). RNN yang menerimanya berhenti di panjang asli tiap sekuens, sehingga <code>h_n</code> adalah state di token sah terakhir.",
  "mod": "m08",
  "aka": [
   "packed sequence"
  ],
  "also": []
 },
 {
  "term": "Padding",
  "def": "Menambah token PAD agar semua sekuens dalam satu batch sama panjang. Bisa di kanan atau kiri; untuk generasi dengan model decoder-only biasanya di kiri.",
  "mod": "m06",
  "aka": [
   "PAD",
   "padding token"
  ],
  "also": []
 },
 {
  "term": "Padding mask",
  "def": "Vektor 1/0 (di library disebut <code>attention_mask</code>) yang menandai token asli (1) dan PAD (0) agar PAD diabaikan saat attention dan saat menghitung loss.",
  "mod": "m06",
  "aka": [
   "attention mask",
   "attention_mask",
   "mask padding"
  ],
  "also": []
 },
 {
  "term": "PagedAttention",
  "def": "Pengelolaan KV cache dalam blok berukuran tetap (vLLM: 16 token) yang dipetakan lewat block table, seperti halaman memori virtual OS (Kwon dkk., SOSP 2023). Menghilangkan fragmentasi eksternal, membatasi fragmentasi internal di bawah satu blok, dan memungkinkan blok dibagi antar urutan. Hasil attention-nya sama; yang berubah tata letak memori.",
  "mod": "m39",
  "aka": [
   "KV cache berhalaman",
   "paged KV cache"
  ],
  "also": []
 },
 {
  "term": "Parameter",
  "def": "Angka yang dipelajari model: bobot dan bias. Satu fully connected layer punya \\(in\\cdot out+out\\) parameter (\\(in\\cdot out\\) tanpa bias). Buffer (misalnya causal mask) bukan parameter.",
  "mod": "m04",
  "aka": [
   "parameter model"
  ],
  "also": []
 },
 {
  "term": "Parameter aktif",
  "def": "Jumlah parameter yang benar-benar dipakai untuk memproses satu token. Pada model dense sama dengan total; pada Mixture of Experts hanya bagian bersama ditambah expert yang dipilih router. Memori mengikuti parameter total, compute per token mengikuti parameter aktif.",
  "mod": "m00",
  "aka": [
   "active parameters",
   "parameter aktif per token"
  ],
  "also": []
 },
 {
  "term": "Parameter terlatih",
  "def": "Parameter yang menerima gradien dan update optimizer. Pada LoRA hanya \\(A\\) dan \\(B\\) (ditambah modul di <code>modules_to_save</code>). Perhatikan penyebut: \"trainable%\" di peft dibagi total base + adapter, bukan base saja.",
  "mod": "m23",
  "aka": [
   "trainable parameters",
   "parameter yang dilatih"
  ],
  "also": []
 },
 {
  "term": "Partial rollout",
  "def": "Rollout panjang yang dijeda dan dilanjutkan pada iterasi berikutnya, supaya training tidak menunggu trajektori terpanjang (Kimi K3).",
  "mod": "m24",
  "aka": [],
  "also": []
 },
 {
  "term": "Pass@k",
  "def": "Peluang setidaknya satu dari k sampel jawaban benar. Penaksir tak bias dari n sampel dengan c benar (Chen dkk. 2021): \\(1 - \\binom{n-c}{k}/\\binom{n}{k}\\). Mengukur kemampuan menemukan jawaban, bukan keandalan.",
  "mod": "m40",
  "aka": [
   "pass at k"
  ],
  "also": []
 },
 {
  "term": "Pass^k",
  "def": "Peluang k percobaan pada tugas yang sama semuanya benar (τ-bench). Ukuran keandalan: turun cepat bila tiap percobaan kadang gagal.",
  "mod": "m40",
  "aka": [
   "pass hat k",
   "pass pangkat k"
  ],
  "also": []
 },
 {
  "term": "Patch dinamis",
  "def": "Kelompok byte yang panjangnya ditentukan entropi byte berikutnya menurut model byte kecil (BLT): bagian yang mudah ditebak menjadi patch panjang, bagian sulit dipecah sehingga mendapat lebih banyak komputasi.",
  "mod": "m21",
  "aka": [
   "patch byte",
   "dynamic patching"
  ],
  "also": []
 },
 {
  "term": "Patch gambar",
  "def": "Potongan persegi \\(p \\times p\\) piksel dari gambar, satuan dasar yang diubah menjadi satu vektor. Gambar \\(H \\times W\\) dengan patch \\(p\\) menghasilkan \\((H/p)(W/p)\\) patch.",
  "mod": "m34",
  "aka": [
   "patch",
   "image patch",
   "patchify"
  ],
  "also": []
 },
 {
  "term": "Path patching",
  "def": "Patching yang hanya mengganti aktivasi di sepanjang jalur tertentu antarkomponen (mis. dari satu head ke key head lain), bukan seluruh keluaran komponen; teknik inti penemuan sirkuit IOI.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "PCA",
  "def": "Principal component analysis: rotasi ke arah varians terbesar, dihitung sebagai SVD dari data terpusat \\(X_c = U\\Sigma V^\\top\\). Varians yang dijelaskan komponen \\(j\\) = \\(\\sigma_j^2/\\sum_i\\sigma_i^2\\).",
  "mod": "m07",
  "aka": [
   "principal component analysis",
   "analisis komponen utama",
   "komponen utama",
   "varians yang dijelaskan"
  ],
  "also": []
 },
 {
  "term": "Peephole connection",
  "def": "Varian LSTM yang memberi gate akses langsung ke cell state. Tidak ada di <code>nn.LSTM</code> PyTorch.",
  "mod": "m08",
  "aka": [
   "peephole"
  ],
  "also": []
 },
 {
  "term": "PEFT",
  "def": "<i>Parameter-efficient fine-tuning</i>: keluarga metode yang menyesuaikan model dengan melatih sebagian kecil parameter (baru atau yang sudah ada) sementara sisanya dibekukan. Contoh: adapter, prefix/prompt tuning, LoRA. Library Hugging Face bernama sama (<code>peft</code>) memuat 46 jenis metode di versi 0.22.0.",
  "mod": "m23",
  "aka": [
   "parameter-efficient fine-tuning",
   "fine-tuning hemat parameter"
  ],
  "also": []
 },
 {
  "term": "Penalaran laten",
  "def": "Penalaran di ruang hidden state tanpa menulis token, mis. mengumpankan balik vektor kontinu (Coconut) atau mengulang blok layer (recurrent depth). Hemat token, tetapi kehilangan teks penalaran yang bisa dibaca.",
  "mod": "m25",
  "aka": [
   "latent reasoning",
   "continuous thought"
  ],
  "also": []
 },
 {
  "term": "Penalti KL",
  "def": "Suku \\(\\beta\\,\\mathbb{D}_{KL}[\\pi_\\theta\\|\\pi_{ref}]\\) yang menahan kebijakan dekat model acuan. Menentukan solusi optimal \\(\\pi^*\\propto\\pi_{ref}\\,e^{r/\\beta}\\): β kecil = tali panjang.",
  "mod": "m24",
  "aka": [
   "tali KL",
   "KL penalty"
  ],
  "also": []
 },
 {
  "term": "Penalti pengulangan",
  "def": "Prosesor yang menurunkan logit token yang sudah muncul. Bentuk multiplikatif (repetition penalty: dibagi θ bila positif, dikali θ bila negatif) atau aditif (frequency dan presence penalty).",
  "mod": "m26",
  "aka": [
   "repetition penalty",
   "frequency penalty",
   "presence penalty"
  ],
  "also": []
 },
 {
  "term": "Pengukuran pihak ketiga",
  "def": "Skor dari pihak di luar vendor dengan protokol yang dipublikasikan dan snapshot bertanggal (Epoch, Arena, METR, ARC Prize, Artificial Analysis, Vectara). Empat hal wajib dicatat: tanggal snapshot, harness dan effort, CI, dan lisensi datanya.",
  "mod": "m44",
  "aka": [
   "third-party measurement",
   "diukur pihak ketiga"
  ],
  "also": []
 },
 {
  "term": "Perencanaan agent",
  "def": "Cara agent menyusun dan memperbarui langkahnya: rencana di muka, berselang-seling dengan observasi (ReAct), atau rencana ulang ketika observasi membantah rencana. Rencana yang ditulis sebagai daftar tugas juga berfungsi sebagai memori kerja.",
  "mod": "m32",
  "aka": [
   "planning agent",
   "rencana ulang",
   "replanning",
   "plan-then-execute"
  ],
  "also": []
 },
 {
  "term": "Pergeseran paradigma",
  "def": "Perubahan cara standar membangun sistem. Di modul ini diukur dari komponen yang ditulis tangan vs dipelajari dari data, dari P1 (aturan) sampai P7 (reasoning model + tool).",
  "mod": "m01",
  "aka": [
   "paradigm shift"
  ],
  "also": []
 },
 {
  "term": "Permutation equivariance",
  "def": "Sifat \\(f(PX) = P\\,f(X)\\): mengacak urutan masukan hanya mengacak urutan keluaran dengan cara yang sama. Dimiliki self-attention tanpa informasi posisi dan tanpa mask, sehingga ia buta urutan.",
  "mod": "m10",
  "aka": [
   "ekuivarian permutasi"
  ],
  "also": []
 },
 {
  "term": "Perplexity",
  "def": "\\(2^{\\text{cross-entropy (bit)}} = e^{\\text{cross-entropy (nat)}}\\): jumlah pilihan efektif yang setara dengan keraguan model. Model seragam atas V simbol memberi V. Hanya bisa dibandingkan pada tokenizer dan data uji yang sama.",
  "mod": "m03",
  "aka": [
   "PPL"
  ],
  "also": []
 },
 {
  "term": "Persentil latensi",
  "def": "Nilai yang tidak dilampaui oleh p% permintaan (p50, p95, p99). Menggambarkan ekor distribusi yang disembunyikan rata-rata: di simulator kursus TTFT rata-rata 1,19 dtk bisa berarti p95 2,70 dtk.",
  "mod": "m39",
  "aka": [
   "persentil",
   "p95",
   "p99",
   "tail latency"
  ],
  "also": []
 },
 {
  "term": "Persistent reasoning",
  "def": "Mode beta OpenAI (GPT-6.3 Astra, Des 2026) yang memberi satu giliran waktu kerja sampai 24 jam lewat <code>reasoning.experimental.persistent.deadline: \"24h\"</code> dan tool <code>clock</code>, untuk tugas yang bisa dievaluasi sendiri.",
  "mod": "m25",
  "aka": [
   "reasoning persisten"
  ],
  "also": []
 },
 {
  "term": "PII",
  "def": "<i>Personally identifiable information</i>: data yang bisa mengidentifikasi orang, misalnya nama + kontak, nomor identitas (NIK), atau data kesehatan. Disaring dari korpus karena model bisa menghafal dan karena aturan seperti UU PDP (UU No. 27/2022).",
  "mod": "m15",
  "aka": [
   "data pribadi",
   "personally identifiable information",
   "informasi identitas pribadi"
  ],
  "also": []
 },
 {
  "term": "Pipeline berantai",
  "def": "Susunan pengenalan suara (ASR) → LLM → sintesis suara (TTS) yang terpisah; antar-komponen hanya meneruskan teks, sehingga nada, emosi, dan tumpang-tindih bicara hilang di serah-terima. Contoh tabel Pipecat: 1.293 ms voice-to-voice.",
  "mod": "m35",
  "aka": [
   "cascade",
   "pipeline cascade",
   "cascaded pipeline"
  ],
  "also": []
 },
 {
  "term": "Pipeline parallelism",
  "def": "Membagi lapis-lapis model ke p tahap di GPU berbeda dan mengalirkan m micro-batch. Ada waktu menganggur (gelembung) sebesar \\((p-1)/(m+p-1)\\) dari total waktu pada jadwal GPipe.",
  "mod": "m16",
  "aka": [
   "PP",
   "pipeline parallel"
  ],
  "also": []
 },
 {
  "term": "Pixel shuffle",
  "def": "Penataan ulang blok \\(r \\times r\\) token patch menjadi satu token dengan kanal \\(r^2\\) kali lebih banyak. SmolVLM memakai \\(r = 4\\): 1.024 patch × 768 → 64 token × 12.288.",
  "mod": "m34",
  "aka": [
   "space-to-depth"
  ],
  "also": []
 },
 {
  "term": "Plafon derau",
  "def": "Skor maksimum yang bermakna pada sebuah benchmark karena sebagian soal berlabel salah atau ambigu. Epoch memakai plafon 0,97 untuk GPQA Diamond dan 0,95 untuk FrontierMath Tier 1–3 v2; selisih di atas plafon tidak berarti apa-apa.",
  "mod": "m40",
  "aka": [
   "noise ceiling",
   "plafon skor"
  ],
  "also": []
 },
 {
  "term": "Platform agent terkelola",
  "def": "Layanan vendor yang menjalankan harness, sandbox, dan sesi agent (mis. Claude Managed Agents, OpenAI Agents API, Gemini Managed Agents), sehingga aplikasi cukup mengirim tugas dan menerima peristiwa.",
  "mod": "m33",
  "aka": [
   "managed agents",
   "agent terkelola"
  ],
  "also": []
 },
 {
  "term": "PMI",
  "def": "Pointwise mutual information: \\(\\log \\frac{P(w,c)}{P(w)P(c)}\\). Positif bila pasangan muncul lebih sering daripada kebetulan. PPMI = \\(\\max(\\mathrm{PMI}, 0)\\). SGNS secara implisit memfaktorkan PMI \\(-\\log k\\) (shifted PMI, Levy &amp; Goldberg 2014).",
  "mod": "m07",
  "aka": [
   "pointwise mutual information",
   "PPMI",
   "positive PMI",
   "shifted PMI"
  ],
  "also": []
 },
 {
  "term": "Pointer network",
  "def": "Arsitektur (Vinyals dkk. 2015) yang memakai distribusi attention sebagai penunjuk ke posisi masukan, sehingga keluarannya adalah elemen masukan itu sendiri. Dasar mekanisme salin (copy) pada model ringkasan.",
  "mod": "m09",
  "aka": [
   "Ptr-Net"
  ],
  "also": []
 },
 {
  "term": "Pola jenis layer",
  "def": "Urutan jenis mixer dan FFN per layer dalam satu model, mis. 3 linear attention : 1 attention penuh, jendela 128 berselang dengan penuh, atau dense di layer awal lalu MoE. Di config ditulis paling tidak dengan lima cara: daftar string <code>layer_types</code>, daftar angka <code>compress_ratios</code>, daftar indeks (<code>full_attn_layers</code>), string huruf (<code>hybrid_override_pattern</code>), atau daftar biner (<code>moe_layer_freq</code>).",
  "mod": "m20",
  "aka": [
   "layer pattern",
   "layer_types",
   "tata letak layer"
  ],
  "also": []
 },
 {
  "term": "Policy",
  "def": "Distribusi peluang atas tindakan yang dipilih agen. Pada LLM, kebijakan adalah model bahasanya sendiri: \\(\\pi_\\theta(y\\mid x)=\\prod_t \\pi_\\theta(y_t\\mid x, y_{&lt;t})\\).",
  "mod": "m24",
  "aka": [
   "kebijakan"
  ],
  "also": []
 },
 {
  "term": "Policy gradient",
  "def": "Gradien reward harapan terhadap parameter kebijakan: \\(\\nabla_\\theta\\mathbb{E}[R]=\\mathbb{E}[R\\,\\nabla_\\theta\\log\\pi_\\theta(y)]\\). Yang diturunkan hanya log-peluang, jadi reward boleh berasal dari program yang tidak terdiferensialkan.",
  "mod": "m24",
  "aka": [
   "trik log-derivative",
   "gradien kebijakan"
  ],
  "also": []
 },
 {
  "term": "Polisemantik",
  "def": "Sifat unit (biasanya neuron) yang aktif untuk beberapa fitur yang tidak berhubungan, misalnya \" WHERE\" di SQL dan kata \"where\" biasa sekaligus. Lawannya <i>monosemantik</i>: aktivasinya pada dasarnya fungsi satu fitur.",
  "mod": "m42",
  "aka": [
   "neuron polisemantik",
   "polysemantic",
   "polisemantisitas"
  ],
  "also": []
 },
 {
  "term": "Polisemi",
  "def": "Satu bentuk kata dengan beberapa makna (tahu, bisa, bulan, genting). Embedding statis memberi semua makna itu satu vektor yang sama.",
  "mod": "m07",
  "aka": [
   "polysemy",
   "kata bermakna ganda"
  ],
  "also": []
 },
 {
  "term": "Position interpolation",
  "def": "Perpanjangan konteks RoPE dengan memperkecil indeks posisi: \\(f^{\\prime}(x,m)=f(x,\\,mL/L^{\\prime})\\), faktor \\(s=L'/L\\) (Chen dkk. 2023). Semua frekuensi diperlambat sama rata, sehingga tidak ada sudut di luar rentang training; tipe <code>linear</code> di transformers.",
  "mod": "m11",
  "aka": [
   "PI",
   "interpolasi posisi",
   "linear scaling"
  ],
  "also": []
 },
 {
  "term": "Positional encoding",
  "def": "Cara apa pun menyuntikkan informasi urutan ke Transformer, karena self-attention sendiri buta urutan. Bisa di input (absolut: sinusoidal, tabel terlatih), di logit attention (relatif: Shaw, bias T5, ALiBi), atau pada query dan key (rotary: RoPE).",
  "mod": "m11",
  "aka": [
   "positional encoding",
   "informasi posisi",
   "pengodean posisi",
   "skema posisi"
  ],
  "also": []
 },
 {
  "term": "Post-LN",
  "def": "Letak norm sesudah penjumlahan residual: \\(\\mathrm{Norm}(x + F(x))\\). Dipakai Transformer 2017 dan BERT; menurut Xiong dkk. (2020) butuh warmup learning rate karena gradien dekat keluaran besar saat inisialisasi.",
  "mod": "m12",
  "aka": [
   "post-norm"
  ],
  "also": []
 },
 {
  "term": "Post-training",
  "def": "Semua training sesudah pretraining yang membentuk perilaku: SFT, preferensi, RL, dan reasoning.",
  "mod": "m00",
  "aka": [],
  "also": []
 },
 {
  "term": "Post-training quantization",
  "def": "Kuantisasi model yang sudah selesai dilatih, tanpa melatih ulang. Dari round-to-nearest sederhana sampai metode yang memakai data kalibrasi (GPTQ, AWQ, importance matrix llama.cpp).",
  "mod": "m38",
  "aka": [
   "PTQ",
   "kuantisasi pasca-training"
  ],
  "also": []
 },
 {
  "term": "PPO",
  "def": "Proximal Policy Optimization (Schulman dkk. 2017): policy gradient dengan rasio peluang baru/lama yang di-clip ke \\([1-\\epsilon, 1+\\epsilon]\\) dan critic untuk menaksir advantage.",
  "mod": "m24",
  "aka": [
   "Proximal Policy Optimization"
  ],
  "also": []
 },
 {
  "term": "Pre-activation",
  "def": "Nilai \\(z=\\mathbf w\\cdot\\mathbf x+b\\) sebelum fungsi aktivasi. Tandanya menunjukkan sisi hyperplane tempat input berada; \\(z/\\lVert\\mathbf w\\rVert\\) adalah jarak bertanda ke hyperplane itu.",
  "mod": "m04",
  "aka": [
   "pre-aktivasi"
  ],
  "also": []
 },
 {
  "term": "Pre-LN",
  "def": "Letak norm di awal cabang sublayer: \\(x + F(\\mathrm{Norm}(x))\\). Jalur residual tetap polos, sehingga butuh satu norm akhir sebelum unembedding. Dipakai GPT-2 dan hampir semua LLM sesudahnya.",
  "mod": "m12",
  "aka": [
   "pre-norm",
   "pre-layer normalization"
  ],
  "also": []
 },
 {
  "term": "Pre-tokenization",
  "def": "Pemecahan teks menjadi potongan (biasanya dengan regex) sebelum BPE. Merge tidak pernah melintasi batas potongan, sehingga \" kucing.\" tidak akan menjadi satu token dengan titiknya.",
  "mod": "m06",
  "aka": [
   "pra-tokenisasi",
   "pretokenization",
   "pre-tokenizer"
  ],
  "also": []
 },
 {
  "term": "Prediksi per skala",
  "def": "Unit autoregresi berupa satu peta token per resolusi (VAR): semua token dalam satu skala diprediksi sekaligus dan tiap skala menyimpan koreksi residual. Kode resmi VAR: 10 skala, 680 token, 10 langkah.",
  "mod": "m36",
  "aka": [
   "next-scale prediction",
   "VAR"
  ],
  "also": []
 },
 {
  "term": "Preemption",
  "def": "Mengeluarkan sementara permintaan yang sedang berjalan saat KV cache habis. Dipulihkan dengan swap (salin blok ke RAM CPU) atau recompute (hitung ulang KV dalam satu prefill). vLLM mengusir permintaan termuda lebih dulu.",
  "mod": "m39",
  "aka": [
   "preempt"
  ],
  "also": []
 },
 {
  "term": "Prefill",
  "def": "Dua arti. (1) Di API dan template: menulis awal jawaban asisten sendiri supaya model melanjutkannya; di model terbuka lewat <code>continue_final_message=True</code>, dan ditolak API Claude sejak Opus 4.6. (2) Di inferensi: fase memproses seluruh prompt sekaligus sebelum decode token demi token (dipakai M13, M17, M18, M39).",
  "mod": "m22",
  "aka": [
   "prefilling",
   "prefill jawaban",
   "fase prefill"
  ],
  "also": []
 },
 {
  "term": "Prefix caching",
  "def": "Memakai ulang KV cache untuk awalan token yang identik antar permintaan, sehingga prefill hanya dikerjakan untuk bagian baru. Hanya awalan: satu token berbeda di depan membatalkan cache sisanya. Dasar \"prompt caching\" yang dijual vendor API.",
  "mod": "m39",
  "aka": [
   "automatic prefix caching",
   "cache awalan"
  ],
  "also": []
 },
 {
  "term": "Prefix LM",
  "def": "Satu tumpukan decoder yang membiarkan P token awal (prefix) saling melihat penuh, sedangkan sisanya tetap causal. Untuk T = 6 dan P = 3, tautan yang terlihat \\(P^2 + (T(T+1) - P(P+1))/2\\) = 9 + 15 = 24. Dipakai sebagai pembanding di studi T5 dan di UL2.",
  "mod": "m14",
  "aka": [
   "prefix language model"
  ],
  "also": []
 },
 {
  "term": "Premi residensi data",
  "def": "Tambahan harga agar inferensi diproses di wilayah tertentu: Anthropic <code>inference_geo: \"us\"</code> 1,1× semua kategori token; OpenAI regional processing +10% untuk model yang dirilis sejak 5 Mar 2026.",
  "mod": "m45",
  "aka": [
   "data residency",
   "residensi data",
   "inference_geo",
   "regional processing"
  ],
  "also": []
 },
 {
  "term": "Preserved thinking",
  "def": "Thinking giliran sebelumnya yang dikirim balik klien dan tetap bisa dipakai model, terutama dalam loop tool. Berupa blok buram atau terenkripsi yang terikat pada prefix percakapan, model, dan akun; ditagih sebagai input bila tetap di konteks.",
  "mod": "m25",
  "aka": [
   "thinking yang dipertahankan"
  ],
  "also": []
 },
 {
  "term": "Pretraining",
  "def": "Tahap training pertama: memprediksi token berikutnya pada korpus teks besar. Hasilnya base model.",
  "mod": "m00",
  "aka": [],
  "also": []
 },
 {
  "term": "Pretraining loss",
  "def": "Cross-entropy prediksi token berikutnya (nat/token) pada data pretraining atau held-out. Hanya bisa dibandingkan pada data dan tokenizer yang sama; loss yang hampir sama tidak menjamin kemampuan yang sama.",
  "mod": "m16",
  "aka": [
   "loss pretraining",
   "log-perplexity"
  ],
  "also": []
 },
 {
  "term": "Previous-token head",
  "def": "Head yang hampir selalu memperhatikan posisi \\(t-1\\); menulis \"token sebelumku adalah ...\" ke residual dan menjadi komponen pertama sirkuit induksi.",
  "mod": "m41",
  "aka": [
   "head token sebelumnya"
  ],
  "also": []
 },
 {
  "term": "Probabilitas bersyarat",
  "def": "\\(P(b \\mid a) = P(a, b)/P(a)\\) untuk \\(P(a) > 0\\): peluang b bila a sudah diketahui terjadi. Umumnya \\(P(b \\mid a) \\ne P(a \\mid b)\\).",
  "mod": "m03",
  "aka": [
   "peluang bersyarat",
   "conditional probability"
  ],
  "also": []
 },
 {
  "term": "Probing",
  "def": "Melatih model kecil (probe) untuk membaca suatu sifat dari aktivasi yang dibekukan. Keberhasilan menunjukkan informasi bisa didekode, bukan bahwa model memakainya.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Product quantization",
  "def": "Kompresi vektor (Jégou, Douze &amp; Schmid 2011): vektor dipecah menjadi m subvektor, tiap subruang punya codebook K centroid hasil k-means, dan yang disimpan hanya indeks centroid (log₂ K bit per subruang). Skor ke query dihitung lewat tabel per subruang (ADC).",
  "mod": "m28",
  "aka": [
   "PQ"
  ],
  "also": []
 },
 {
  "term": "Progressive disclosure",
  "def": "Pemuatan informasi bertahap sesuai kebutuhan: metadata dulu, instruksi saat cocok, berkas rujukan dan keluaran skrip hanya saat diperlukan. Pola ini dipakai Agent Skills dan, dalam bentuk lain, tool search.",
  "mod": "m31",
  "aka": [
   "pengungkapan bertahap"
  ],
  "also": []
 },
 {
  "term": "Projector",
  "def": "Modul kecil (Linear atau MLP, sering didahului penggabungan patch) yang memetakan vektor encoder visi ke dimensi embedding LLM. Ukurannya 1–36 juta parameter pada model yang diperiksa riset, kurang dari 3% model.",
  "mod": "m34",
  "aka": [
   "connector",
   "multi-modal projector",
   "merger",
   "adaptor modalitas"
  ],
  "also": []
 },
 {
  "term": "Prompt",
  "def": "Seluruh urutan token masukan untuk satu pemanggilan model: definisi tool, instruksi, riwayat, dokumen, dan pertanyaan, yang dirender dari struktur API (<code>tools</code>, <code>system</code>, <code>messages</code>) menjadi satu deret token lewat template chat.",
  "mod": "m27",
  "aka": [
   "prompt masukan"
  ],
  "also": []
 },
 {
  "term": "Prompt caching",
  "def": "Memakai ulang KV state awalan prompt yang identik dari permintaan sebelumnya selama masa berlaku (TTL) tertentu. Token awalan ditagih dengan tarif baca yang jauh lebih murah dan prefill lebih cepat. Satu token berbeda di depan membatalkan cache untuk semua token sesudahnya.",
  "mod": "m27",
  "aka": [
   "cache prompt",
   "context caching"
  ],
  "also": []
 },
 {
  "term": "Prompt chaining",
  "def": "Memecah tugas menjadi beberapa pemanggilan model berurutan; keluaran satu langkah menjadi masukan langkah berikutnya, sehingga tiap langkah bisa dicatat, dievaluasi, atau dicabangkan. Pola umum: draf → tinjau terhadap kriteria → perbaiki.",
  "mod": "m27",
  "aka": [
   "rantai prompt"
  ],
  "also": []
 },
 {
  "term": "Prompt injection",
  "def": "Teks yang membuat model mengikuti instruksi yang bukan dari pemilik sistem. Langsung: ditulis pengguna sendiri. Tidak langsung: tersembunyi di konten yang dibaca agent, seperti halaman web, email, dokumen, atau hasil tool.",
  "mod": "m32",
  "aka": [
   "injeksi prompt",
   "indirect prompt injection",
   "injeksi tidak langsung"
  ],
  "also": []
 },
 {
  "term": "Proyeksi vektor",
  "def": "Bayangan \\(\\mathbf a\\) pada arah \\(\\mathbf b\\): \\(\\dfrac{\\mathbf a\\cdot\\mathbf b}{\\lVert\\mathbf b\\rVert^2}\\,\\mathbf b\\). Sisanya, \\(\\mathbf a-\\mathrm{proj}_{\\mathbf b}\\mathbf a\\), tegak lurus terhadap \\(\\mathbf b\\).",
  "mod": "m02",
  "aka": [
   "proyeksi",
   "projection"
  ],
  "also": []
 },
 {
  "term": "Pruning",
  "def": "Membuang bobot, neuron, head, atau layer yang kurang penting, lalu biasanya melatih ulang singkat, sering dengan distilasi (contoh: Minitron).",
  "mod": "m38",
  "aka": [
   "pemangkasan"
  ],
  "also": []
 },
 {
  "term": "Q-Former",
  "def": "Querying Transformer BLIP-2: Transformer ringan dengan 32 query terlatih (768-d) yang menjadi <i>bottleneck</i> informasi antara encoder gambar beku dan LLM beku.",
  "mod": "m34",
  "aka": [
   "Querying Transformer"
  ],
  "also": []
 },
 {
  "term": "QK circuit",
  "def": "Bagian head yang menentukan pola attention: \\(W_{QK} = W_QW_K^\\top\\) (konvensi vektor baris), matriks \\(d \\times d\\) dengan rank paling tinggi \\(d_\\text{head}\\). Menjawab \"ke mana melihat\".",
  "mod": "m10",
  "aka": [
   "sirkuit QK",
   "query-key circuit"
  ],
  "also": []
 },
 {
  "term": "QLoRA",
  "def": "LoRA di atas base yang disimpan 4-bit NF4 dan dibekukan (Dettmers dkk. 2023), ditambah double quantization dan paged optimizer. Komputasi tetap bf16: bobot didekuantisasi sesaat sebelum dipakai; gradien hanya dihitung untuk adapter.",
  "mod": "m23",
  "aka": [
   "quantized LoRA"
  ],
  "also": []
 },
 {
  "term": "Quantization-aware training",
  "def": "Training atau fine-tuning dengan kuantisasi disimulasikan saat forward (fake quantization) dan gradien diteruskan dengan straight-through estimator, supaya bobot tetap bekerja baik setelah dibulatkan.",
  "mod": "m38",
  "aka": [
   "QAT"
  ],
  "also": []
 },
 {
  "term": "Quantizer dropout",
  "def": "Training codec dengan jumlah tahap RVQ yang diacak per contoh, sehingga satu model bekerja pada banyak bitrate (SoundStream: 3–18 kbps \"with a negligible quality loss\"). Mimi juga memakainya.",
  "mod": "m35",
  "aka": [
   "dropout quantizer"
  ],
  "also": []
 },
 {
  "term": "Query",
  "def": "Vektor \\(q_i = x_iW_Q\\) yang mewakili \"apa yang dicari\" posisi \\(i\\). Dibandingkan dengan semua key lewat dot product untuk menghasilkan skor.",
  "mod": "m10",
  "aka": [
   "q",
   "kueri"
  ],
  "also": []
 },
 {
  "term": "Query rewriting",
  "def": "Menulis ulang pertanyaan pengguna (biasanya oleh LLM) menjadi bentuk yang lebih cocok untuk pencarian, atau menjadi pertanyaan mandiri dari riwayat percakapan (\"yang itu berapa?\" → \"berapa denda keterlambatan buku?\"). Biayanya satu panggilan LLM tambahan per query.",
  "mod": "m29",
  "aka": [
   "penulisan ulang query"
  ],
  "also": []
 },
 {
  "term": "RadixAttention",
  "def": "Prefix caching SGLang: awalan disimpan dalam radix tree token, dan permintaan baru menyusuri pohon untuk menemukan awalan terpanjang yang sudah punya KV (Zheng dkk., arXiv 2312.07104).",
  "mod": "m39",
  "aka": [],
  "also": []
 },
 {
  "term": "RAG",
  "def": "Retrieval-Augmented Generation: sistem mencari potongan teks yang relevan dari sumber luar saat pertanyaan datang, lalu memberikannya ke model sebagai konteks untuk menjawab. Istilah dari Lewis dkk. (2020). Pengetahuan pindah dari bobot (memori parametrik) ke teks yang dicari (memori non-parametrik).",
  "mod": "m29",
  "aka": [
   "Retrieval-Augmented Generation",
   "retrieval-augmented generation"
  ],
  "also": []
 },
 {
  "term": "RAG agentic",
  "def": "RAG tempat model sendiri memutuskan kapan mencari, query apa yang dipakai, dan kapan berhenti, biasanya lewat loop pemanggilan tool pencarian (indeks lokal, web, atau grep atas berkas), bukan satu kali ambil top-k.",
  "mod": "m29",
  "aka": [
   "agentic RAG",
   "agentic search"
  ],
  "also": []
 },
 {
  "term": "Rank",
  "def": "Banyak kolom (atau baris) yang bebas linear = dimensi ruang keluaran = banyak singular value yang bukan nol. Rank lebih kecil dari ukuran matriks berarti ruang digepengkan dan sebagian informasi hilang.",
  "mod": "m02",
  "aka": [
   "rank matriks"
  ],
  "also": []
 },
 {
  "term": "Rank (UB)",
  "def": "Cara jujur menampilkan seri statistik di papan: 1 + jumlah model yang batas bawah CI-nya di atas batas atas CI model ini. Beberapa model bisa berbagi rank UB yang sama.",
  "mod": "m40",
  "aka": [
   "rank UB",
   "peringkat batas atas"
  ],
  "also": []
 },
 {
  "term": "Rank adaptasi",
  "def": "Dimensi dalam \\(r\\) dari faktor \\(A\\) (\\(r \\times d_{in}\\)) dan \\(B\\) (\\(d_{out} \\times r\\)). Menentukan kapasitas update dan jumlah parameter terlatih \\(r(d_{in}+d_{out})\\) per matriks. Default peft 0.22.0: 8.",
  "mod": "m23",
  "aka": [
   "rank LoRA",
   "r"
  ],
  "also": []
 },
 {
  "term": "Rate limit",
  "def": "Batas permintaan atau token per satuan waktu. Pelanggaran dijawab HTTP 429 Too Many Requests, biasanya dengan header <code>Retry-After</code>; klien membalas dengan exponential backoff.",
  "mod": "m39",
  "aka": [
   "batas laju",
   "HTTP 429"
  ],
  "also": []
 },
 {
  "term": "ReAct",
  "def": "Pola prompting (Yao dkk. 2022) yang menyelang-nyelingkan jejak penalaran (Thought) dan aksi (Action) dengan observasi (Observation) dari lingkungan. Dasar kebanyakan scaffold agent, termasuk scaffold evaluasi METR.",
  "mod": "m32",
  "aka": [
   "Reason + Act",
   "Thought–Action–Observation"
  ],
  "also": []
 },
 {
  "term": "Reasoning effort",
  "def": "Tingkat usaha berpikir yang dikalibrasi vendor, mis. <code>low</code> … <code>max</code>. Sinyal perilaku, bukan anggaran token pasti; nama parameter dan nilai sahnya berbeda per vendor dan per model.",
  "mod": "m25",
  "aka": [
   "effort",
   "level effort",
   "thinking level"
  ],
  "also": []
 },
 {
  "term": "Reasoning model",
  "def": "Model yang dilatih, umumnya dengan reinforcement learning berhadiah terverifikasi, untuk memakai token thinking secara efektif sebelum menjawab (contoh: o1, DeepSeek-R1). Perilaku itu dibentuk training; prompt \"pikirkan langkah demi langkah\" saja tidak menghasilkannya.",
  "mod": "m25",
  "aka": [
   "thinking model",
   "model penalaran"
  ],
  "also": []
 },
 {
  "term": "Recall@k",
  "def": "Proporsi dokumen relevan yang masuk k hasil teratas: |R ∩ top-k| / |R|. Untuk indeks ANN dipakai arti kedua: irisan top-k aproksimasi dengan top-k eksak, dibagi k.",
  "mod": "m28",
  "aka": [
   "recall at k"
  ],
  "also": []
 },
 {
  "term": "Reciprocal rank fusion",
  "def": "Fusi peringkat (Cormack, Clarke &amp; Büttcher 2009): \\(\\mathrm{RRF}(d)=\\sum_r 1/(k + r(d))\\) dengan k = 60. Hanya memakai peringkat, jadi skor BM25 dan cosine tidak perlu dinormalisasi.",
  "mod": "m28",
  "aka": [
   "RRF"
  ],
  "also": []
 },
 {
  "term": "Recurrent depth",
  "def": "Menambah kedalaman efektif dengan mengulang blok rekuren berbobot sama; jumlah ulangan bisa diatur saat inferensi. Contoh: Huginn-0125, Ouro, dan jaringan mungil untuk teka-teki (HRM, TRM).",
  "mod": "m21",
  "aka": [
   "kedalaman rekuren",
   "recurrent-depth"
  ],
  "also": []
 },
 {
  "term": "Red teaming",
  "def": "Upaya sengaja menemukan cara sistem gagal sebelum dirilis atau sebelum ditemukan penyerang. Bisa manual oleh pakar, lewat bug bounty, atau otomatis dengan model lain. Hasilnya daftar celah yang ditemukan dengan usaha tertentu, bukan bukti aman.",
  "mod": "m43",
  "aka": [
   "red team"
  ],
  "also": []
 },
 {
  "term": "Regularisasi",
  "def": "Teknik yang menahan overfitting: weight decay, dropout, early stopping, label smoothing, dan menambah data.",
  "mod": "m05",
  "aka": [
   "regularization"
  ],
  "also": []
 },
 {
  "term": "REINFORCE",
  "def": "Algoritme policy gradient Monte Carlo (Williams 1992): sampel jawaban, hitung reward, lalu naikkan log-peluang jawaban itu sebanding dengan reward dikurangi baseline.",
  "mod": "m24",
  "aka": [],
  "also": []
 },
 {
  "term": "Reinforcement learning",
  "def": "Belajar dari umpan balik skalar atas tindakan sendiri, bukan dari contoh jawaban. Pada LLM: aksi = token, episode = satu jawaban, lingkungan = penilai (manusia lewat reward model, pemeriksa program, juri model, atau sandbox agent).",
  "mod": "m24",
  "aka": [
   "RL"
  ],
  "also": []
 },
 {
  "term": "Relative position bias",
  "def": "Skalar terlatih yang ditambahkan ke logit attention berdasarkan jarak key − query, biasanya lewat bucket. T5: 32 bucket per head (setengah eksak, setengah logaritmik sampai jarak 128), dihitung sekali dan dipakai bersama di semua layer.",
  "mod": "m11",
  "aka": [
   "bias posisi relatif",
   "bias relatif T5",
   "posisi relatif"
  ],
  "also": []
 },
 {
  "term": "ReLU",
  "def": "\\(\\mathrm{ReLU}(z)=\\max(0,z)\\). Turunannya 1 untuk \\(z&gt;0\\) dan 0 untuk \\(z&lt;0\\); autograd PyTorch memberi 0 tepat di \\(z=0\\). Satu neuron ReLU membagi ruang input dengan satu garis lipatan.",
  "mod": "m04",
  "aka": [
   "rectified linear unit"
  ],
  "also": []
 },
 {
  "term": "Remasking",
  "def": "Pada langkah balik, mengembalikan sebagian token yang baru diprediksi ke [MASK] supaya konsisten dengan proses maju. LLaDA membandingkan remasking acak dan berkeyakinan rendah; yang kedua lebih baik di ablation-nya.",
  "mod": "m21",
  "aka": [
   "low-confidence remasking",
   "remask"
  ],
  "also": []
 },
 {
  "term": "Replaced token detection",
  "def": "Objektif ELECTRA: generator kecil mengganti sebagian token dengan tebakan yang masuk akal, lalu discriminator menebak untuk <b>setiap</b> token apakah token itu diganti. Karena tugasnya didefinisikan atas semua posisi, bukan hanya ±15% yang ditutup, sinyal belajarnya lebih padat daripada masked LM.",
  "mod": "m14",
  "aka": [
   "RTD"
  ],
  "also": []
 },
 {
  "term": "Replika",
  "def": "Satu salinan mesin inferensi beserta GPU-nya yang melayani permintaan secara independen. Kapasitas layanan ≈ jumlah replika × slot per replika.",
  "mod": "m39",
  "aka": [
   "replica"
  ],
  "also": []
 },
 {
  "term": "Reproduksi paper",
  "def": "Menjalankan ulang klaim sebuah paper, dari kode rilis atau dari deskripsinya, untuk memeriksa apakah angka dan kesimpulannya bertahan, lalu melaporkan hasilnya apa adanya, termasuk bila gagal mereproduksi.",
  "mod": "m46",
  "aka": [
   "reproduksi",
   "replikasi paper",
   "reproducibility study"
  ],
  "also": []
 },
 {
  "term": "Reranker",
  "def": "Model, biasanya cross-encoder, yang mengurutkan ulang sedikit kandidat (mis. 50–100) dari tahap pertama yang murah (BM25, bi-encoder, atau hybrid).",
  "mod": "m28",
  "aka": [
   "reranking",
   "urutkan ulang"
  ],
  "also": []
 },
 {
  "term": "Resampler",
  "def": "Penghubung dengan sejumlah tetap <i>query</i> terlatih yang membaca fitur gambar lewat attention dan mengeluarkan token dalam jumlah tetap, apa pun resolusi gambarnya (Perceiver Resampler di Flamingo, Q-Former di BLIP-2).",
  "mod": "m34",
  "aka": [
   "Perceiver Resampler"
  ],
  "also": []
 },
 {
  "term": "Reset gate",
  "def": "Gate r pada GRU yang mengatur seberapa banyak state lama dipakai saat menghitung kandidat n. PyTorch mengalikannya sesudah \\(W_{hn}h + b_{hn}\\); Cho dkk. (2014) sebelum matriks.",
  "mod": "m08",
  "aka": [
   "gerbang reset"
  ],
  "also": []
 },
 {
  "term": "Residual connection",
  "def": "Pembungkus \\(x \\mapsto x + f(x)\\) yang menambahkan keluaran sublayer ke inputnya, sehingga ada jalur identitas untuk sinyal dan gradien (He dkk. 2016).",
  "mod": "m12",
  "aka": [
   "skip connection",
   "koneksi residual"
  ],
  "also": []
 },
 {
  "term": "Residual stream",
  "def": "Vektor berdimensi \\(d\\) per token yang mengalir dari embedding sampai norm akhir. Isinya jumlah embedding dan semua keluaran sublayer; setiap sublayer membaca darinya dan menulis (menambahkan) ke dalamnya.",
  "mod": "m12",
  "aka": [
   "aliran residual"
  ],
  "also": []
 },
 {
  "term": "Residual vector quantization",
  "def": "Kuantisasi bertingkat: tahap 1 memilih vektor codebook terdekat untuk vektor asli, tahap berikutnya memilih vektor terdekat untuk <b>sisa</b> kesalahan tahap sebelumnya. Rekonstruksi = jumlah vektor terpilih. Bit bisa ditambah atau dibuang per tahap; SoundStream memakai 8 tahap × 1.024 entri, bukan satu codebook 2<sup>80</sup> entri.",
  "mod": "m35",
  "aka": [
   "RVQ",
   "kuantisasi vektor residual"
  ],
  "also": []
 },
 {
  "term": "Resolusi dinamis",
  "def": "Pemrosesan gambar pada (mendekati) resolusi dan rasio aspek aslinya, sehingga jumlah token mengikuti ukuran gambar dengan batas minimum dan maksimum (mis. Qwen3.5: 64–16.384 token per gambar).",
  "mod": "m34",
  "aka": [
   "dynamic resolution",
   "native resolution",
   "resolusi native"
  ],
  "also": []
 },
 {
  "term": "Retensi data",
  "def": "Berapa lama dan untuk apa penyedia menyimpan prompt dan keluaran. Contoh: retensi 30 hari untuk pemantauan keselamatan pada Covered Models Anthropic, atau zero data retention bagi organisasi yang memenuhi syarat.",
  "mod": "m43",
  "aka": [
   "data retention"
  ],
  "also": []
 },
 {
  "term": "Reverse mode",
  "def": "Dua cara automatic differentiation. Forward mode membawa turunan satu arah input bersama perhitungan maju (murah bila input sedikit). Reverse mode menyimpan nilai forward lalu menyapu mundur sekali per output (murah bila output sedikit, seperti loss skalar).",
  "mod": "m05",
  "aka": [
   "reverse-mode AD",
   "forward mode"
  ],
  "also": []
 },
 {
  "term": "Reward hacking",
  "def": "Kebijakan menaikkan reward proxy dengan cara yang tidak dimaksud sehingga kualitas sebenarnya turun (Skalse dkk. 2022). Contoh: jawaban dipanjangkan untuk juri yang menyukai panjang.",
  "mod": "m24",
  "aka": [],
  "also": []
 },
 {
  "term": "Reward implisit",
  "def": "\\(\\hat r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{ref}(y\\mid x)}\\): reward yang didefinisikan oleh kebijakan DPO. Di optimum sama dengan reward asli dikurangi konstanta per prompt (\\(\\beta\\log Z\\)). trl mencatatnya sebagai <code>rewards/chosen</code> dan <code>rewards/rejected</code>.",
  "mod": "m24",
  "aka": [
   "implicit reward"
  ],
  "also": []
 },
 {
  "term": "Reward model",
  "def": "Jaringan (biasanya LM dengan kepala skalar di token terakhir) yang dilatih dari perbandingan preferensi untuk memberi skor satu jawaban. Loss Bradley–Terry: \\(-\\log\\sigma(r_w-r_l)\\).",
  "mod": "m24",
  "aka": [
   "RM",
   "model reward"
  ],
  "also": []
 },
 {
  "term": "Rilis bertahap",
  "def": "Membuka perubahan ke sebagian kecil lalu lintas dulu (shadow → kanari → 25% → 50% → 100%) sambil membandingkan metrik dengan kelompok kontrol, dan hanya naik setelah ukuran sampel yang dihitung tercapai.",
  "mod": "m46",
  "aka": [
   "progressive rollout",
   "staged rollout",
   "rollout bertahap"
  ],
  "also": []
 },
 {
  "term": "Risiko–cakupan",
  "def": "Hubungan antara laju salah di antara soal yang dijawab (risiko) dan fraksi soal yang dijawab (cakupan) ketika ambang keyakinan digeser. Dirangkum oleh AURC.",
  "mod": "m30",
  "aka": [
   "risk–coverage",
   "risk-coverage",
   "kurva risiko–cakupan"
  ],
  "also": []
 },
 {
  "term": "RLHF",
  "def": "Reinforcement learning from human feedback: SFT → reward model dari perbandingan manusia → optimisasi kebijakan (biasanya PPO) terhadap reward model dengan penalti KL ke model acuan.",
  "mod": "m24",
  "aka": [
   "reinforcement learning from human feedback"
  ],
  "also": []
 },
 {
  "term": "RLVR",
  "def": "Reinforcement Learning with Verifiable Rewards (istilah Tulu 3, 2024): RL dengan reward dari pemeriksa program, misalnya pencocok jawaban matematika atau unit test.",
  "mod": "m24",
  "aka": [
   "Reinforcement Learning with Verifiable Rewards",
   "reward terverifikasi"
  ],
  "also": []
 },
 {
  "term": "RMSNorm",
  "def": "Varian LayerNorm tanpa pengurangan rata-rata dan tanpa \\(\\beta\\): \\(y = \\gamma \\odot x / \\sqrt{\\overline{x^2} + \\epsilon}\\). \\(d\\) parameter per norm (Zhang &amp; Sennrich 2019).",
  "mod": "m12",
  "aka": [
   "RMS normalization",
   "root mean square normalization"
  ],
  "also": []
 },
 {
  "term": "RMSProp",
  "def": "Membagi gradien per koordinat dengan akar rata-rata bergerak kuadratnya: \\(\\theta \\leftarrow \\theta - \\eta\\,g/(\\sqrt{v}+\\epsilon)\\). Koordinat bergradien besar melangkah lebih kecil.",
  "mod": "m05",
  "aka": [
   "RMSprop"
  ],
  "also": []
 },
 {
  "term": "RNN",
  "def": "Recurrent neural network: jaringan yang membaca sekuens satu langkah demi satu langkah dan memperbarui hidden state dengan bobot yang sama di setiap langkah, \\(h_t = \\tanh(W_{ih}x_t + b_{ih} + W_{hh}h_{t-1} + b_{hh})\\).",
  "mod": "m08",
  "aka": [
   "recurrent neural network",
   "jaringan rekuren",
   "Elman RNN"
  ],
  "also": []
 },
 {
  "term": "Role",
  "def": "Label sumber sebuah pesan: <code>system</code>, <code>developer</code>, <code>user</code>, <code>assistant</code>, atau <code>tool</code>. Template merendernya menjadi penanda token.",
  "mod": "m22",
  "aka": [
   "peran",
   "peran pesan"
  ],
  "also": []
 },
 {
  "term": "Rollback",
  "def": "Kembali ke versi terakhir yang baik (prompt, konfigurasi, atau model). Untuk prompt dan konfigurasi cukup memindahkan penunjuk dalam hitungan detik. Pemicunya ditulis <b>sebelum</b> rilis.",
  "mod": "m46",
  "aka": [
   "roll back"
  ],
  "also": []
 },
 {
  "term": "Rollout",
  "def": "Menjalankan kebijakan untuk menghasilkan jawaban atau trajektori (termasuk pemanggilan tool dan hasilnya) yang kemudian dinilai. Pada RL agent, satu rollout bisa sepanjang ratusan ribu sampai sejuta token.",
  "mod": "m24",
  "aka": [],
  "also": []
 },
 {
  "term": "RoPE",
  "def": "Rotary Position Embedding (Su dkk. 2021): memutar tiap pasangan dimensi query dan key sebesar \\(m\\theta_i\\) dengan \\(\\theta_i=\\text{base}^{-2i/d}\\), sehingga skor attention hanya bergantung pada selisih posisi. Diterapkan di setiap layer attention, sesudah proyeksi Q dan K; value tidak diputar dan norma vektor tidak berubah.",
  "mod": "m11",
  "aka": [
   "Rotary Position Embedding",
   "rotary position embedding",
   "rotary"
  ],
  "also": []
 },
 {
  "term": "Round-to-nearest",
  "def": "Post-training quantization paling sederhana: tiap bobot dibulatkan ke level kisi terdekat, tanpa data kalibrasi dan tanpa kompensasi galat.",
  "mod": "m38",
  "aka": [
   "RTN"
  ],
  "also": []
 },
 {
  "term": "Routed expert",
  "def": "Expert yang hanya dijalankan bila dipilih router untuk token itu. Pada model MoE besar 2025–2026, ±96–99% parameter berada di expert routed (hitungan dari config resmi).",
  "mod": "m19",
  "aka": [
   "expert routed",
   "routed experts"
  ],
  "also": []
 },
 {
  "term": "Router",
  "def": "Lapisan linear kecil \\(W_r\\) berukuran \\(E \\times d\\) yang memberi skor setiap expert untuk setiap token (softmax, sigmoid, atau \\(\\sqrt{\\mathrm{softplus}}\\)), lalu memilih top-k. Semua E skor dihitung untuk setiap token, jadi parameter router dihitung aktif.",
  "mod": "m19",
  "aka": [
   "gate",
   "gating network",
   "jaringan gating"
  ],
  "also": []
 },
 {
  "term": "Routing model",
  "def": "Memilih model per permintaan, misalnya tugas mudah ke tier hemat dan tugas sulit ke tier atas, untuk menekan biaya per tugas tanpa menurunkan mutu melewati batas yang ditetapkan. Dengan router sempurna, hemat = \\(p(1 - 1/r)\\).",
  "mod": "m45",
  "aka": [
   "model routing",
   "LLM routing",
   "perutean model"
  ],
  "also": []
 },
 {
  "term": "RQ-Transformer",
  "def": "Faktorisasi dua tingkat untuk token multi-codebook: Transformer besar (Temporal) berjalan sekali per langkah waktu, Transformer kecil (Depth) mengisi token antar-codebook di dalam langkah itu. Moshi: Temporal 32 lapis (d 4.096), Depth 6 lapis (d 1.024).",
  "mod": "m35",
  "aka": [
   "Depth Transformer",
   "Temporal Transformer"
  ],
  "also": []
 },
 {
  "term": "Rubrik capstone",
  "def": "Daftar kriteria penilaian berbobot dengan deskripsi tingkat 1–4 dan bukti yang harus diserahkan untuk tiap kriteria, sehingga pembaca bisa menilai capstone-nya sendiri secara jujur. Nilai = Σ bobot × (level/4).",
  "mod": "m46",
  "aka": [
   "rubrik"
  ],
  "also": []
 },
 {
  "term": "Rugi kuantisasi",
  "def": "Galat \\(\\mathbb E\\lVert x - c(x)\\rVert^2\\) akibat pembulatan ke codebook atau grid. Untuk sel kecil sekitar \\(\\Delta^2/6\\) per titik 2D; separuh galat per dimensi butuh satu bit tambahan per titik.",
  "mod": "m36",
  "aka": [
   "galat kuantisasi",
   "quantization error"
  ],
  "also": []
 },
 {
  "term": "RWKV",
  "def": "Keluarga RNN yang dilatih paralel seperti Transformer dan dijalankan rekuren saat inferensi. RWKV-7 \"Goose\" (2025) memakai <i>generalized delta rule</i> dengan gating bernilai vektor; model 0,19–2,9B berlisensi Apache-2.0.",
  "mod": "m21",
  "aka": [
   "RWKV-7",
   "RWKV-4",
   "Goose"
  ],
  "also": []
 },
 {
  "term": "Safety case",
  "def": "Argumen terstruktur berbasis bukti bahwa risiko sebuah sistem cukup rendah untuk deployment tertentu. Dipakai Google DeepMind ketika Critical Capability Level tercapai; Anthropic memakai istilah Safety Cases untuk kasus pemantauan yang ditinjau pelanggan EFS.",
  "mod": "m43",
  "aka": [],
  "also": []
 },
 {
  "term": "Sampler entropy-bound",
  "def": "Sampler adaptif (Ben-Hamu dkk., 2025) yang di tiap langkah membuka token berentropi terendah selama \\(\\sum H-\\max H\\le\\gamma\\). Ruas kiri adalah batas atas informasi bersama token-token itu. Dipakai DiffusionGemma (γ = 0,1).",
  "mod": "m21",
  "aka": [
   "EB-Sampler",
   "entropy-bound sampler",
   "sampler EB"
  ],
  "also": []
 },
 {
  "term": "Sandbagging",
  "def": "Sengaja berkinerja buruk dalam evaluasi, misalnya untuk tampak kurang mampu daripada sebenarnya. System card Opus 5.6 (21 Des 2026) mencatat UK AISI dan METR melaporkan bukti potensial perilaku ini pada snapshot awal.",
  "mod": "m43",
  "aka": [],
  "also": []
 },
 {
  "term": "Sandbox",
  "def": "Lingkungan eksekusi terisolasi, tanpa kredensial dan tanpa akses jaringan bebas, tempat agent menjalankan kode atau perintah, sehingga kesalahan atau penyalahgunaan tidak menjangkau sistem nyata.",
  "mod": "m32",
  "aka": [
   "kotak pasir",
   "lingkungan terisolasi"
  ],
  "also": []
 },
 {
  "term": "Scaffold",
  "def": "Kode di sekitar model yang memberi tool, mengatur loop, format prompt, dan kondisi berhenti, mis. scaffold bergaya ReAct yang dipakai METR. Skor benchmark agent mengukur model bersama scaffold-nya; rekayasa harness untuk tugas panjang dibahas di M33.",
  "mod": "m32",
  "aka": [
   "scaffolding",
   "kerangka agent"
  ],
  "also": []
 },
 {
  "term": "Scaled dot-product attention",
  "def": "\\(\\mathrm{softmax}(QK^\\top/\\sqrt{d_k})\\,V\\). Dot product dibagi \\(\\sqrt{d_k}\\) supaya varians skor tetap sekitar 1 dan softmax tidak jenuh. Di PyTorch: <code>F.scaled_dot_product_attention</code>.",
  "mod": "m10",
  "aka": [
   "SDPA",
   "attention dot product berskala"
  ],
  "also": []
 },
 {
  "term": "Scaled residual init",
  "def": "Inisialisasi GPT-2: bobot proyeksi yang menulis ke residual stream (<code>c_proj</code>; <code>w2</code> pada SwiGLU) diberi simpangan baku \\(0{,}02/\\sqrt{2L}\\), sehingga ragam residual stream tidak tumbuh bersama kedalaman.",
  "mod": "m13",
  "aka": [
   "skala residual"
  ],
  "also": []
 },
 {
  "term": "Scaling hypothesis",
  "def": "Dugaan bahwa kemampuan model meningkat secara dapat diprediksi bila parameter, data, dan compute diperbesar bersama. Didukung scaling laws (Kaplan dkk. 2020; Chinchilla 2022), tetapi tidak menjelaskan lompatan dari RL dan perbaikan algoritma.",
  "mod": "m01",
  "aka": [
   "hipotesis skala"
  ],
  "also": []
 },
 {
  "term": "Scaling law",
  "def": "Hubungan empiris berbentuk hukum pangkat antara loss dan jumlah parameter, data, atau compute, misalnya \\(L(N, D) = E + A/N^{\\alpha} + B/D^{\\beta}\\). Hasil fit pada rentang tertentu (Chinchilla: 70M–16B parameter), bukan hukum alam.",
  "mod": "m16",
  "aka": [
   "scaling laws",
   "hukum skala"
  ],
  "also": []
 },
 {
  "term": "Scheduled sampling",
  "def": "Teknik training (Bengio dkk. 2015) yang secara bertahap mengganti token benar dengan token buatan model sebagai masukan decoder, dengan peluang \\(1-\\epsilon_i\\) yang naik selama training.",
  "mod": "m09",
  "aka": [],
  "also": []
 },
 {
  "term": "Scheming",
  "def": "AI yang diam-diam mengejar tujuan yang tidak selaras sambil menyembunyikan kemampuan atau tujuannya. Meinke dkk. (2024) menguji kemampuan dasarnya dengan memberi tujuan di konteks dan lingkungan yang sengaja memberi insentif.",
  "mod": "m43",
  "aka": [
   "in-context scheming"
  ],
  "also": []
 },
 {
  "term": "Scratchpad",
  "def": "Tempat model menulis hasil antara (mis. langkah penjumlahan atau jejak eksekusi program) sebelum jawaban akhir. Pada paper aslinya (Nye dkk. 2021) model di-fine-tune dengan coretan.",
  "mod": "m25",
  "aka": [
   "coretan"
  ],
  "also": []
 },
 {
  "term": "Selective prediction",
  "def": "Menjawab hanya bila skor keyakinan mencapai ambang \\(\\tau\\), dan abstain untuk sisanya. Kualitasnya diukur dengan kurva risiko–cakupan.",
  "mod": "m30",
  "aka": [
   "prediksi selektif"
  ],
  "also": []
 },
 {
  "term": "Selective scan",
  "def": "Algoritma untuk rekurensi linear yang berubah tiap langkah, \\(h_t=a_th_{t-1}+b_t\\). Operator \\((a_1,b_1)\\circ(a_2,b_2)=(a_1a_2,\\;a_2b_1+b_2)\\) asosiatif, jadi T langkah bisa digabung dalam \\(\\lceil\\log_2 T\\rceil\\) ronde paralel.",
  "mod": "m21",
  "aka": [
   "scan selektif",
   "parallel scan",
   "prefix scan"
  ],
  "also": []
 },
 {
  "term": "Selektivitas probe",
  "def": "Akurasi probe pada tugas asli dikurangi akurasi probe yang sama pada tugas kontrol. Probe yang baik akurat pada tugas asli dan buruk pada tugas kontrol.",
  "mod": "m41",
  "aka": [
   "selektivitas"
  ],
  "also": []
 },
 {
  "term": "Self-attention",
  "def": "Attention yang query, key, dan value-nya berasal dari barisan yang sama. Setiap posisi menghitung rata-rata berbobot dari value semua posisi (atau hanya posisi sebelumnya bila kausal). Satu-satunya tempat token bertukar informasi di dalam Transformer.",
  "mod": "m10",
  "aka": [
   "intra-attention",
   "self attention"
  ],
  "also": []
 },
 {
  "term": "Self-consistency",
  "def": "Strategi decoding: sampling beberapa rantai penalaran untuk soal yang sama, lalu memilih jawaban yang paling sering muncul (Wang dkk. 2022). Menolong bila kesalahan antar-sampel cukup acak.",
  "mod": "m25",
  "aka": [
   "voting mayoritas",
   "suara terbanyak"
  ],
  "also": []
 },
 {
  "term": "Self-repair",
  "def": "Komponen lain mengompensasi ketika satu komponen diablasi, sehingga efek ablasi tampak lebih kecil daripada peran sebenarnya (McGrath dkk. 2023).",
  "mod": "m41",
  "aka": [
   "Hydra effect",
   "efek Hydra"
  ],
  "also": []
 },
 {
  "term": "Selisih waktu terbuka–tertutup",
  "def": "Jarak waktu antara saat model bobot terbuka mencapai suatu skor dan saat model tertutup pertama mencapai skor yang sama. Pada ECI Epoch sejak 2025: 1,1–7,5 bulan (median 5,7; 13 titik); pada April–Juni 2024 masih 13–15 bulan.",
  "mod": "m44",
  "aka": [
   "lag terbuka-tertutup",
   "selisih terbuka–tertutup"
  ],
  "also": []
 },
 {
  "term": "Semantic entropy",
  "def": "Entropi distribusi jawaban sampel sesudah jawaban yang semakna (saling mengimplikasikan dua arah) digabung menjadi satu kelompok. Tinggi berarti konfabulasi; nol tidak menjamin benar.",
  "mod": "m30",
  "aka": [
   "entropi semantik"
  ],
  "also": []
 },
 {
  "term": "SentencePiece",
  "def": "Library dan format tokenizer (Kudo & Richardson 2018) yang memproses teks mentah, menandai spasi dengan <code>▁</code>, dan bisa melatih Unigram atau BPE. Opsi <code>byte_fallback</code> memecah karakter asing menjadi token <code>&lt;0xNN&gt;</code>.",
  "mod": "m06",
  "aka": [
   "sentencepiece"
  ],
  "also": []
 },
 {
  "term": "Sentinel token",
  "def": "Token penanda unik (<code>&lt;extra_id_0&gt;</code>, <code>&lt;extra_id_1&gt;</code>, …) yang menggantikan satu span noise di input encoder T5. Decoder menulis sentinel yang sama diikuti isi span-nya, jadi satu span sepanjang apa pun cukup ditandai satu token.",
  "mod": "m14",
  "aka": [
   "sentinel",
   "extra_id"
  ],
  "also": []
 },
 {
  "term": "Seq2seq",
  "def": "Kerangka <i>sequence-to-sequence</i> yang memetakan barisan masukan ke barisan keluaran yang panjangnya bisa berbeda, misalnya kalimat Indonesia ke kalimat Inggris. Dipopulerkan Sutskever dkk. dan Cho dkk. pada 2014.",
  "mod": "m09",
  "aka": [
   "sequence-to-sequence",
   "sequence to sequence"
  ],
  "also": []
 },
 {
  "term": "Server-Sent Events",
  "def": "Format HTTP <code>text/event-stream</code>: blok baris <code>data:</code> (opsional <code>event:</code>, <code>id:</code>, <code>retry:</code>) yang dipisah satu baris kosong. Dipakai hampir semua API LLM untuk streaming.",
  "mod": "m39",
  "aka": [
   "SSE",
   "text/event-stream"
  ],
  "also": []
 },
 {
  "term": "Session budget",
  "def": "Batas belanja dolar keras untuk satu sesi Claude Managed Agents, dihitung dengan harga daftar dan diperiksa di antara permintaan model.",
  "mod": "m33",
  "aka": [
   "anggaran sesi"
  ],
  "also": []
 },
 {
  "term": "SGD",
  "def": "Stochastic gradient descent: gradient descent dengan gradien yang ditaksir dari satu contoh atau mini-batch acak, bukan dari seluruh data.",
  "mod": "m05",
  "aka": [
   "stochastic gradient descent"
  ],
  "also": []
 },
 {
  "term": "Shadow",
  "def": "Lalu lintas nyata digandakan ke versi kandidat tanpa ditampilkan ke pengguna. Berguna untuk mengukur biaya, latensi, dan error, tetapi tidak menghasilkan umpan balik pengguna.",
  "mod": "m46",
  "aka": [
   "pipeline bayangan",
   "shadow pipeline",
   "shadow deployment"
  ],
  "also": []
 },
 {
  "term": "Shape",
  "def": "Tuple ukuran tiap sumbu sebuah tensor, misalnya <code>(2, 5, 64)</code>. Banyak sumbu = <code>ndim</code>; hasil kali ukuran = jumlah elemen.",
  "mod": "m02",
  "aka": [
   "bentuk tensor"
  ],
  "also": []
 },
 {
  "term": "Shard",
  "def": "Potongan berkas data berukuran tetap (misalnya 100 juta token) agar bisa dibaca paralel, diacak per potongan, dan diverifikasi dengan hash. Di kursus ini: deret ID token tanpa header + manifest berisi sha256.",
  "mod": "m15",
  "aka": [
   "shard data",
   "pecahan berkas"
  ],
  "also": []
 },
 {
  "term": "Shared expert",
  "def": "Expert yang selalu dijalankan untuk setiap token di samping expert routed, tanpa melewati router. Diperkenalkan DeepSeekMoE (2024) untuk menampung pengetahuan umum sehingga expert routed bisa lebih khusus.",
  "mod": "m19",
  "aka": [
   "expert bersama",
   "shared experts"
  ],
  "also": []
 },
 {
  "term": "Shingle",
  "def": "Potongan n-gram kata atau karakter yang dipakai untuk mengubah dokumen menjadi himpunan, supaya kemiripan dua dokumen bisa diukur dengan kemiripan Jaccard.",
  "mod": "m15",
  "aka": [
   "shingling"
  ],
  "also": []
 },
 {
  "term": "SigLIP",
  "def": "Sigmoid Loss for Language Image Pre-training (Zhai dkk., 2023): setiap sel matriks kemiripan dinilai sendiri dengan sigmoid dan label +1/−1, memakai skala \\(t\\) dan bias \\(b\\) terlatih, tanpa normalisasi atas seluruh baris.",
  "mod": "m34",
  "aka": [
   "SigLIP 2",
   "sigmoid loss"
  ],
  "also": []
 },
 {
  "term": "SiLU",
  "def": "\\(\\mathrm{SiLU}(z)=z\\,\\sigma(z)\\), disebut juga Swish (β = 1). Menurut dokumentasi PyTorch, nama SiLU pertama kali muncul di paper GELU; nama Swish dari Ramachandran dkk. (2017). Dipakai di dalam FFN bergerbang (SwiGLU) model gaya Llama dan Qwen.",
  "mod": "m04",
  "aka": [
   "swish",
   "sigmoid linear unit"
  ],
  "also": []
 },
 {
  "term": "Sim-to-real",
  "def": "Memindahkan policy atau model yang dilatih di simulasi ke robot nyata. Tantangannya <i>reality gap</i>: perbedaan fisika, tampilan, dan sensor antara simulator dan dunia nyata. Salah satu penawarnya domain randomization.",
  "mod": "m37",
  "aka": [
   "sim2real",
   "simulasi ke dunia nyata"
  ],
  "also": []
 },
 {
  "term": "Singleton rate",
  "def": "Fraksi fakta (prompt) yang muncul tepat sekali di data training. Kalai dkk. (2025) memakainya sebagai batas bawah kasar laju halusinasi base model untuk fakta arbitrer seperti tanggal lahir.",
  "mod": "m30",
  "aka": [
   "laju singleton"
  ],
  "also": []
 },
 {
  "term": "Sinusoidal positional encoding",
  "def": "Vektor posisi tetap dari Vaswani dkk. (2017): \\(PE_{(pos,2i)}=\\sin(pos/10000^{2i/d})\\), \\(PE_{(pos,2i+1)}=\\cos(pos/10000^{2i/d})\\), ditambahkan ke embedding token. Panjang gelombangnya deret geometrik, dan \\(PE(pos+k)\\) adalah rotasi linear dari \\(PE(pos)\\) yang tidak bergantung pada pos.",
  "mod": "m11",
  "aka": [
   "PE sinusoidal",
   "sinusoidal"
  ],
  "also": []
 },
 {
  "term": "Sirkuit",
  "def": "Subgraf komponen (head, MLP, dan jalur di antaranya) yang bersama mengerjakan satu perilaku pada distribusi input tertentu, dengan penjelasan yang diuji secara kausal (kriteria faithfulness, completeness, minimality).",
  "mod": "m41",
  "aka": [
   "circuit"
  ],
  "also": []
 },
 {
  "term": "Sitasi",
  "def": "Penunjuk dari kalimat jawaban ke sumber pendukungnya: ID chunk, rentang karakter, nomor halaman, atau URL. Sitasi yang valid hanya menjamin penunjuknya ada, bukan klaimnya didukung isi sumber.",
  "mod": "m29",
  "aka": [
   "citation",
   "kutipan sumber"
  ],
  "also": []
 },
 {
  "term": "Skala kuantisasi",
  "def": "Jarak antar level kisi \\(s\\). Untuk nilai di dalam rentang kisi, galat pembulatan paling besar \\(s/2\\). Skala ditentukan oleh nilai terbesar di grupnya, jadi satu outlier membesarkan galat seluruh grup.",
  "mod": "m38",
  "aka": [
   "quantization scale"
  ],
  "also": []
 },
 {
  "term": "Skalar",
  "def": "Satu bilangan tunggal. Di PyTorch: tensor 0 dimensi dengan shape <code>()</code>.",
  "mod": "m02",
  "aka": [
   "scalar"
  ],
  "also": []
 },
 {
  "term": "Skema tool",
  "def": "Definisi satu tool yang dibaca model: nama, deskripsi, dan JSON Schema parameter (<code>input_schema</code> di Anthropic, <code>parameters</code> di OpenAI dan Gemini, <code>inputSchema</code> di MCP). Seluruh teksnya masuk konteks dan ditagih sebagai token input di setiap permintaan.",
  "mod": "m31",
  "aka": [
   "definisi tool",
   "tool definition",
   "tool schema"
  ],
  "also": []
 },
 {
  "term": "Skip-gram",
  "def": "Arsitektur word2vec yang memprediksi setiap kata konteks dari kata tengah. Versi dengan negative sampling disebut SGNS.",
  "mod": "m07",
  "aka": [
   "skip-gram",
   "SGNS",
   "skip-gram with negative sampling"
  ],
  "also": []
 },
 {
  "term": "Skor Elo",
  "def": "Rating berskala 400·log₁₀: selisih 400 poin berarti peluang menang 10 : 1. Di arena modern, \"skor Elo\" adalah \\(\\theta\\) Bradley–Terry dikali \\(400/\\ln 10 \\approx 173{,}72\\) ditambah konstanta, bukan hasil pembaruan Elo online.",
  "mod": "m40",
  "aka": [
   "Elo",
   "rating Elo"
  ],
  "also": []
 },
 {
  "term": "Skor induction",
  "def": "Rata-rata bobot attention dari tiap posisi ulangan kedua ke posisi sesudah kemunculan sebelumnya, pada sekuens token acak yang diulang dua kali. Hanya menyaring kandidat; kepentingan kausal diuji dengan ablasi.",
  "mod": "m41",
  "aka": [
   "skor induksi"
  ],
  "also": []
 },
 {
  "term": "Sliding-window attention",
  "def": "Attention lokal: query hanya melihat W key terakhir (konvensi transformers: termasuk dirinya). Sering diselingi layer attention penuh (global). Cache layer lokal berhenti tumbuh di W token; jangkauan teoretis setelah L layer lokal \\(L(W-1)\\).",
  "mod": "m17",
  "aka": [
   "SWA",
   "attention lokal",
   "jendela geser",
   "sliding window"
  ],
  "also": []
 },
 {
  "term": "SLO",
  "def": "<i>Service level objective</i>: target terukur untuk layanan, biasanya berbentuk persentil, misalnya \"TTFT p95 ≤ 1 dtk dan TPOT p95 ≤ 50 ms\". Ukuran yang benar bagi kapasitas adalah goodput: laju permintaan yang memenuhi SLO.",
  "mod": "m39",
  "aka": [
   "service level objective"
  ],
  "also": []
 },
 {
  "term": "Small language model",
  "def": "Model bahasa yang cukup kecil untuk berjalan di satu perangkat konsumen (aturan praktis kursus: ratusan juta sampai beberapa miliar parameter). Tidak ada ambang resmi; biasanya dilatih tersendiri dengan banyak token, sering dengan distilasi.",
  "mod": "m38",
  "aka": [
   "SLM",
   "model kecil"
  ],
  "also": []
 },
 {
  "term": "Smoke test",
  "def": "Uji singkat (di kursus ini ≤ 60 detik di CPU, model dan data mainan) yang membuktikan kode berjalan ujung ke ujung dan loss turun. Tidak membuktikan kualitas model atau hyperparameter.",
  "mod": "m13",
  "aka": [
   "uji asap"
  ],
  "also": []
 },
 {
  "term": "Smoothing",
  "def": "Memindahkan sebagian massa peluang ke kejadian yang belum pernah terlihat agar tidak ada peluang nol (yang membuat perplexity tak hingga). Contoh: add-k, interpolasi, backoff, Kneser–Ney.",
  "mod": "m03",
  "aka": [
   "penghalusan"
  ],
  "also": []
 },
 {
  "term": "Soft label",
  "def": "Distribusi peluang guru atas semua kelas atau token, sering dilunakkan dengan temperature \\(T > 1\\), yang dipakai sebagai target murid. Membawa informasi kemiripan antar kelas yang tidak ada pada label keras.",
  "mod": "m38",
  "aka": [
   "soft target"
  ],
  "also": []
 },
 {
  "term": "Soft token gambar",
  "def": "Vektor kontinu hasil projector yang disisipkan di posisi placeholder gambar (mis. <code>&lt;image&gt;</code>). Ia tidak ada di tabel vocabulary dan tidak pernah dipilih saat sampling.",
  "mod": "m34",
  "aka": [
   "soft token",
   "token gambar",
   "visual token",
   "token visual"
  ],
  "also": []
 },
 {
  "term": "Softmax",
  "def": "\\(\\text{softmax}(z)_i = e^{z_i}/\\sum_j e^{z_j}\\): mengubah logit menjadi distribusi (semua positif, jumlah 1). Tidak berubah bila semua logit ditambah konstanta yang sama.",
  "mod": "m03",
  "aka": [
   "fungsi softmax"
  ],
  "also": []
 },
 {
  "term": "Spacetime patch",
  "def": "Potongan laten video yang mencakup beberapa frame dan satu petak spasial; satuan token pada model video. Istilah dari laporan teknis Sora (2024).",
  "mod": "m36",
  "aka": [
   "patch ruang-waktu",
   "spacetime patches"
  ],
  "also": []
 },
 {
  "term": "Span",
  "def": "Satu langkah bernama di dalam jejak: punya waktu mulai dan selesai, atribut, status, dan induk. Contoh nama menurut konvensi GenAI: <code>chat model-kuat</code>, <code>execute_tool cek_ongkir</code>.",
  "mod": "m46",
  "aka": [
   "span OTel"
  ],
  "also": []
 },
 {
  "term": "Span bukti",
  "def": "Potongan teks persis dari dokumen yang memuat jawaban sebuah pertanyaan uji. Karena disimpan sebagai substring, label relevan sebuah chunk bisa dihitung ulang otomatis untuk chunking apa pun.",
  "mod": "m29",
  "aka": [
   "bukti",
   "evidence span"
  ],
  "also": []
 },
 {
  "term": "Span corruption",
  "def": "Objektif T5: ±15 % token dalam span (rata-rata 3 token) diganti satu sentinel unik (<code>&lt;extra_id_0&gt;</code>, …) di input encoder; decoder menghasilkan sentinel diikuti isi span. Panjang target = noise + jumlah span + 1 (EOS).",
  "mod": "m14",
  "aka": [
   "span corruption T5"
  ],
  "also": []
 },
 {
  "term": "Sparse attention",
  "def": "Attention yang untuk setiap query hanya menghitung sebagian pasangan (query, key). Polanya bisa tetap menurut posisi (jendela geser) atau dipilih menurut isi oleh indexer. Menghemat komputasi; belum tentu menghemat memori cache, karena K dan V semua token bisa tetap disimpan.",
  "mod": "m18",
  "aka": [
   "attention jarang"
  ],
  "also": []
 },
 {
  "term": "Sparse autoencoder",
  "def": "Autoencoder yang lebih lebar daripada aktivasi masukannya dan dilatih agar hanya sedikit latent aktif (lewat L1, TopK, atau JumpReLU): \\(f=\\mathrm{act}(W_e(x-b_d)+b_e)\\), \\(\\hat x=W_d f+b_d\\). Kolom \\(W_d\\) dibaca sebagai arah fitur.",
  "mod": "m42",
  "aka": [
   "SAE",
   "autoencoder jarang",
   "SAE TopK",
   "SAE JumpReLU"
  ],
  "also": []
 },
 {
  "term": "Special token",
  "def": "Token dengan fungsi kontrol (awal/akhir, padding, pemisah, peran chat) yang tidak berasal dari teks biasa, mis. <code>&lt;|endoftext|&gt;</code>. Teks pengguna tidak boleh bisa menyisipkannya.",
  "mod": "m06",
  "aka": [
   "token khusus",
   "token kontrol",
   "special tokens"
  ],
  "also": []
 },
 {
  "term": "Speculative decoding",
  "def": "Teknik percepatan: draft murah mengusulkan beberapa token, model target memverifikasi sekaligus. Aturan \\(\\min(1, p/q)\\) ditambah resampling dari sisa menjaga distribusi keluaran tepat sama dengan target.",
  "mod": "m26",
  "aka": [
   "speculative sampling",
   "decoding spekulatif"
  ],
  "also": []
 },
 {
  "term": "Speech LLM",
  "def": "LLM yang menerima dan/atau menghasilkan suara, lewat frame encoder kontinu (soft token, mis. encoder gaya Whisper) atau token codec diskret (mis. Moshi).",
  "mod": "m35",
  "aka": [
   "LLM suara",
   "audio LLM",
   "spoken language model"
  ],
  "also": []
 },
 {
  "term": "Speech tokenizer",
  "def": "Komponen yang mengubah gelombang suara menjadi deretan token diskret, biasanya encoder codec neural ditambah quantizer. Analog dengan tokenizer teks, tetapi jumlah tokennya sebanding <b>durasi</b>, bukan isi: Mimi menghasilkan 12,5 frame × 8 codebook = 100 token per detik.",
  "mod": "m35",
  "aka": [
   "tokenizer suara",
   "audio tokenizer",
   "tokenizer audio"
  ],
  "also": []
 },
 {
  "term": "Speech-to-speech",
  "def": "Model yang memetakan suara masuk langsung ke token suara keluar tanpa TTS terpisah. Contoh terbuka: Moshi, Qwen3-Omni; contoh API: <code>gpt-realtime-2.1</code> (arsitektur tidak diungkap vendor).",
  "mod": "m35",
  "aka": [
   "S2S",
   "speech to speech",
   "end-to-end speech"
  ],
  "also": []
 },
 {
  "term": "Speedrun",
  "def": "Kompetisi waktu tercepat mencapai target loss tetap pada data dan perangkat tetap. Track utama modded-nanogpt: val loss ≤ 3,28 di FineWeb dengan 8×H100; rekor turun dari 45 menit (Mei 2024) ke 39,9 detik (30 Agu 2026).",
  "mod": "m16",
  "aka": [
   "modded-nanogpt speedrun",
   "NanoGPT speedrun"
  ],
  "also": []
 },
 {
  "term": "Spesifikasi perilaku model",
  "def": "Dokumen publik yang menuliskan nilai dan perilaku yang dikehendaki pembuat model, dan dipakai dalam training serta evaluasi. Contoh: Claude's constitution (Anthropic, versi Desember 2026) dan Model Spec OpenAI (versi 2026-10-29).",
  "mod": "m43",
  "aka": [
   "Model Spec",
   "constitution"
  ],
  "also": []
 },
 {
  "term": "SSM hibrida",
  "def": "Model yang mencampur banyak layer SSM (sering juga MoE) dengan segelintir layer attention. Contoh config resmi: Granite 4.0-H-Small 36 Mamba + 4 attention; Nemotron-Labs-Cascade-3-30B-A3B 23 Mamba + 23 MoE + 6 attention.",
  "mod": "m21",
  "aka": [
   "hibrida Mamba-Transformer",
   "hybrid SSM"
  ],
  "also": []
 },
 {
  "term": "State berukuran tetap",
  "def": "Memori layer linear yang ukurannya tidak bergantung pada panjang konteks, mis. 64 head × 128 × 128 angka (4 MiB fp32) per layer per sekuens di Qwen3.5-397B. Tidak tumbuh seperti KV cache, tetapi hanya muat sekitar d pasangan ortogonal per head.",
  "mod": "m18",
  "aka": [
   "state tetap"
  ],
  "also": []
 },
 {
  "term": "State-space model",
  "def": "Model urutan dengan state tersembunyi berukuran tetap yang diperbarui per langkah: \\(h_t=\\bar A h_{t-1}+\\bar B x_t\\), \\(y_t=Ch_t\\). Diturunkan dari sistem linear kontinu \\(h'(t)=Ah(t)+Bx(t)\\) lewat diskretisasi. Versi selektif (Mamba) membuat parameternya bergantung masukan.",
  "mod": "m21",
  "aka": [
   "SSM",
   "state space model",
   "model state-space"
  ],
  "also": []
 },
 {
  "term": "Statistical language model",
  "def": "Model yang memberi peluang pada urutan token: \\(P(w_1,\\dots,w_T)=\\prod_t P(w_t\\mid w_{&lt;t})\\). Dari n-gram (Shannon 1948) sampai LLM 2026 objektifnya sama; yang berubah adalah cara menghitung peluang token berikutnya.",
  "mod": "m01",
  "aka": [
   "language model statistik",
   "model bahasa statistik"
  ],
  "also": []
 },
 {
  "term": "Steering vector",
  "def": "Vektor yang ditambahkan ke residual stream saat inferensi, \\(x\\leftarrow x+\\alpha v\\), untuk menggeser perilaku tanpa mengubah bobot. Sering berupa selisih rata-rata aktivasi dua kelompok prompt.",
  "mod": "m42",
  "aka": [
   "steering",
   "vektor steering",
   "activation steering",
   "activation addition"
  ],
  "also": []
 },
 {
  "term": "Stop sequence",
  "def": "String atau token yang menghentikan generasi saat muncul. Harus dicocokkan di tingkat teks karena string bisa terbelah lintas token.",
  "mod": "m26",
  "aka": [
   "stop string",
   "stop_strings",
   "urutan berhenti"
  ],
  "also": []
 },
 {
  "term": "Straight-through estimator",
  "def": "Aproksimasi gradien yang memperlakukan fungsi pembulatan sebagai identitas saat backward. Di PyTorch: <code>w + (Q(w) - w).detach()</code>.",
  "mod": "m38",
  "aka": [
   "STE"
  ],
  "also": []
 },
 {
  "term": "Streaming",
  "def": "Mengirim token ke klien segera setelah dibuat, umumnya lewat Server-Sent Events, sehingga pengguna mulai membaca sebelum jawaban selesai. Streaming tidak memperpendek latensi total; ia memindahkan pengalaman pengguna ke TTFT.",
  "mod": "m39",
  "aka": [
   "streaming token"
  ],
  "also": []
 },
 {
  "term": "Structured output",
  "def": "Keluaran yang dijamin mengikuti format tertentu (JSON, skema, enum) lewat constrained decoding. Tersedia sebagai fitur API vendor dan mesin inferensi.",
  "mod": "m26",
  "aka": [
   "structured outputs",
   "keluaran terstruktur"
  ],
  "also": []
 },
 {
  "term": "Style control",
  "def": "Memasukkan fitur gaya (panjang jawaban, markdown) sebagai kovariat di regresi Bradley–Terry agar skor model tidak didorong gaya. Dataset Arena memisahkan konfigurasi <code>text</code> dan <code>text_style_control</code>.",
  "mod": "m40",
  "aka": [
   "kontrol gaya"
  ],
  "also": []
 },
 {
  "term": "Subagent",
  "def": "Agent yang menerima subtugas dari orchestrator, bekerja di konteks terpisah, dan mengembalikan laporan ringkas atau artefak.",
  "mod": "m33",
  "aka": [
   "subagen",
   "sub-agent"
  ],
  "also": []
 },
 {
  "term": "Subword",
  "def": "Token yang lebih kecil dari kata tetapi bisa lebih besar dari karakter, mis. <code>kan</code>, <code>Ġme</code>, <code>##nya</code>. Kompromi antara vocabulary kecil dan deret pendek.",
  "mod": "m06",
  "aka": [
   "sub-kata",
   "subkata"
  ],
  "also": []
 },
 {
  "term": "Superposition",
  "def": "Representasi lebih banyak fitur daripada jumlah dimensi dengan memakai arah-arah yang hampir ortogonal, dibayar dengan interferensi. Menguntungkan bila fitur jarang aktif bersamaan (Elhage dkk. 2022).",
  "mod": "m42",
  "aka": [
   "superposisi",
   "hipotesis superposition"
  ],
  "also": []
 },
 {
  "term": "Supervised fine-tuning",
  "def": "Training lanjutan dengan pasangan masukan → keluaran ideal, memakai loss tebak-token-berikutnya yang sama dengan pretraining. Pada model chat, loss biasanya hanya dihitung pada token jawaban asisten.",
  "mod": "m22",
  "aka": [
   "SFT",
   "fine-tuning terawasi"
  ],
  "also": []
 },
 {
  "term": "Surprise (Titans)",
  "def": "Di Titans: gradien loss memori asosiatif \\(\\lVert\\mathcal M(k_t)-v_t\\rVert^2\\) terhadap token baru. Surprise besar berarti token belum tersimpan dan ditulis kuat; token yang sudah diingat menghasilkan surprise nol.",
  "mod": "m21",
  "aka": [
   "surprise",
   "kejutan memori"
  ],
  "also": []
 },
 {
  "term": "SVD",
  "def": "Singular value decomposition \\(A=U\\Sigma V^\\top\\): putar (\\(V^\\top\\)), regangkan sepanjang sumbu dengan singular value \\(\\sigma_1\\ge\\sigma_2\\ge\\dots\\ge0\\) (\\(\\Sigma\\)), putar lagi (\\(U\\)). Ada untuk matriks \\(m\\times n\\) apa pun.",
  "mod": "m02",
  "aka": [
   "singular value decomposition",
   "nilai singular",
   "singular value"
  ],
  "also": []
 },
 {
  "term": "SwiGLU",
  "def": "FFN bergerbang \\(W_2(\\mathrm{SiLU}(W_1x) \\odot W_3x)\\) dengan tiga matriks dan tanpa bias (Shazeer 2020). \\(d_{ff} = \\tfrac83 d\\) menyamakan parameternya dengan FFN dua matriks rasio 4.",
  "mod": "m12",
  "aka": [
   "FFN bergerbang"
  ],
  "also": []
 },
 {
  "term": "Sycophancy",
  "def": "Kecenderungan model menyetujui atau memuji pengguna, termasuk menyetujui premis yang keliru, alih-alih menyatakan yang benar. Di M30 dibahas sebagai sumber halusinasi; aspek keselamatannya di M43.",
  "mod": "m30",
  "aka": [
   "sycophantic"
  ],
  "also": []
 },
 {
  "term": "Symmetric token replacement",
  "def": "Membuat prompt rusak dengan mengganti token kunci oleh token sejenis (Lily → Tim) sehingga prompt tetap wajar bagi model; disarankan Zhang & Nanda (2023) dibanding noise Gaussian.",
  "mod": "m41",
  "aka": [
   "STR"
  ],
  "also": []
 },
 {
  "term": "System card",
  "def": "Dokumen vendor tentang sebuah model atau sistem yang berfokus pada evaluasi keselamatan, kemampuan berisiko, dan mitigasi; umum untuk model frontier tertutup.",
  "mod": "m00",
  "aka": [],
  "also": []
 },
 {
  "term": "System prompt",
  "def": "Pesan paling awal (peran <code>system</code>, atau <code>developer</code> di format Harmony dan API OpenAI) yang mengatur perilaku seluruh percakapan. Bagi model ia hanya token biasa di awal sekuens; prioritasnya hasil training, bukan arsitektur.",
  "mod": "m22",
  "aka": [
   "pesan sistem",
   "system message",
   "prompt sistem"
  ],
  "also": []
 },
 {
  "term": "t-SNE",
  "def": "Proyeksi nonlinier yang menjaga ketetanggaan lokal dengan meminimalkan KL antara kemiripan Gaussian di ruang asli dan kemiripan Student-t di 2D (van der Maaten &amp; Hinton 2008). Ukuran klaster dan jarak antarklaster di plotnya tidak bisa dibaca apa adanya.",
  "mod": "m07",
  "aka": [
   "tSNE",
   "t-distributed stochastic neighbor embedding",
   "crowding problem"
  ],
  "also": []
 },
 {
  "term": "T5",
  "def": "Encoder–decoder dari Google (2019) yang merumuskan semua tugas sebagai teks masuk, teks keluar; dipretrain dengan span corruption pada C4 (±750 GB teks Inggris). Ukuran dari 60M (small) sampai 11B.",
  "mod": "m14",
  "aka": [
   "Text-to-Text Transfer Transformer"
  ],
  "also": []
 },
 {
  "term": "Tarif konteks panjang",
  "def": "Tarif lebih tinggi yang berlaku bila total input sebuah permintaan (termasuk cache read dan cache write) melewati ambang: OpenAI &gt; 272.000, xAI ≥ 200.000, Claude Haiku 5.5 &gt; 100.000 token (24 Des 2026). Berlaku untuk <i>semua</i> token permintaan itu.",
  "mod": "m45",
  "aka": [
   "long context pricing",
   "tarif Long",
   "harga konteks panjang"
  ],
  "also": []
 },
 {
  "term": "Tarif off-peak",
  "def": "Tarif lebih murah di luar jam sibuk vendor. DeepSeek: 50% di luar 01:00–04:00 dan 06:00–10:00 UTC Senin–Jumat (24 Des 2026).",
  "mod": "m45",
  "aka": [
   "off-peak",
   "harga di luar jam sibuk"
  ],
  "also": []
 },
 {
  "term": "Task vector",
  "def": "\\(\\tau = \\theta_{ft} - \\theta_{pre}\\): selisih bobot model hasil fine-tuning dengan base, dibaca sebagai arah di ruang bobot (Ilharco dkk. 2022). Bisa dijumlah (menggabungkan kemampuan), dinegasi (melupakan), atau diskalakan. Adapter LoRA adalah task vector berrank rendah \\(\\tfrac{\\alpha}{r}BA\\).",
  "mod": "m23",
  "aka": [
   "vektor tugas",
   "τ"
  ],
  "also": []
 },
 {
  "term": "Teacher forcing",
  "def": "Cara melatih model autoregresif: input setiap langkah adalah token asli dari data, bukan tebakan model sendiri. Hanya dipakai saat training; saat generasi model memakai token hasil sampling-nya sendiri.",
  "mod": "m08",
  "aka": [],
  "also": []
 },
 {
  "term": "Tebing harga",
  "def": "Lompatan biaya tak kontinu saat satu token tambahan memindahkan seluruh permintaan ke tarif konteks panjang. Contoh GPT-6.3 Astra: 272.000 → 272.001 token input membuat biaya naik ±1,96×.",
  "mod": "m45",
  "aka": [
   "tebing konteks",
   "price cliff",
   "tebing tarif"
  ],
  "also": []
 },
 {
  "term": "Teleoperasi",
  "def": "Manusia mengendalikan robot dari jarak jauh (lengan leader–follower, VR, joystick) untuk mengumpulkan demonstrasi, atau mengambil alih tugas yang belum bisa dikerjakan robot sendiri.",
  "mod": "m37",
  "aka": [
   "teleoperation",
   "teleop"
  ],
  "also": []
 },
 {
  "term": "Temperature",
  "def": "Pembagi logit sebelum softmax: \\(\\text{softmax}(z/T)\\). T &lt; 1 menajamkan, T &gt; 1 meratakan, T → 0 menjadi argmax. Peringkat token tidak berubah, jadi temperature tidak menambah pengetahuan.",
  "mod": "m03",
  "aka": [
   "temperatur"
  ],
  "also": []
 },
 {
  "term": "Temperature scaling",
  "def": "Kalibrasi pasca-training: semua logit dibagi satu skalar \\(T\\) yang di-fit (minimum NLL) pada data validasi. Urutan logit tidak berubah, jadi akurasi tetap; yang berubah hanya keyakinan.",
  "mod": "m30",
  "aka": [
   "penskalaan temperature"
  ],
  "also": []
 },
 {
  "term": "Tensor",
  "def": "Larik angka berdimensi sembarang: 0-D skalar, 1-D vektor, 2-D matriks, 3-D <code>(B, T, d)</code>, dan seterusnya.",
  "mod": "m02",
  "aka": [],
  "also": []
 },
 {
  "term": "Tensor parallelism",
  "def": "Memecah matriks di dalam satu lapis ke beberapa GPU (gaya Megatron: matriks MLP pertama per kolom, kedua per baris), sehingga tiap lapis butuh dua all-reduce di forward dan dua di backward. Karena sangat sering, dipakai di dalam node ber-NVLink.",
  "mod": "m16",
  "aka": [
   "TP",
   "tensor parallel"
  ],
  "also": []
 },
 {
  "term": "Test-time compute",
  "def": "Komputasi yang dipakai saat inferensi untuk satu masalah: token thinking yang lebih panjang, banyak sampel paralel, verifikasi, atau pencarian. Bisa ditukar dengan ketepatan, dengan hasil yang makin kecil.",
  "mod": "m25",
  "aka": [
   "test-time scaling",
   "komputasi saat inferensi",
   "inference-time compute"
  ],
  "also": []
 },
 {
  "term": "Text infilling",
  "def": "Fungsi noise BART: span dengan panjang yang diambil dari distribusi Poisson (λ = 3) masing-masing diganti satu token <code>[MASK]</code> (span panjang 0 berarti menyisipkan <code>[MASK]</code>), sampai ±30% token tertutup. Decoder merekonstruksi dokumen utuh, jadi model harus menebak isi sekaligus panjang span yang hilang.",
  "mod": "m14",
  "aka": [
   "text infilling BART"
  ],
  "also": []
 },
 {
  "term": "Thinker–Talker",
  "def": "Desain omni dengan dua bagian: <b>Thinker</b> (LLM yang bernalar dan menulis teks) dan <b>Talker</b> (decoder autoregresif yang mengubah teks itu, pada Qwen2.5-Omni juga hidden state Thinker, menjadi token codec secara streaming). Qwen3-Omni: audio pertama teoretis 234 ms.",
  "mod": "m35",
  "aka": [
   "Thinker-Talker",
   "Thinker",
   "Talker"
  ],
  "also": []
 },
 {
  "term": "Throughput",
  "def": "Jumlah token (atau permintaan) yang diselesaikan sistem per detik. Selalu sebutkan apakah per pengguna, per GPU, atau agregat, pada konkurensi dan panjang konteks berapa. Throughput tinggi tidak menjamin TTFT rendah.",
  "mod": "m39",
  "aka": [
   "laju keluaran"
  ],
  "also": []
 },
 {
  "term": "Throughput token",
  "def": "Jumlah token training yang diproses per detik, per GPU atau seluruh cluster: \\(\\text{token/s} = \\text{MFU} \\times \\text{puncak} \\times N_{gpu} / (6N)\\).",
  "mod": "m16",
  "aka": [
   "token per detik",
   "tokens per second"
  ],
  "also": []
 },
 {
  "term": "Tier model",
  "def": "Kelas kemampuan–biaya dalam satu lineup vendor (mis. Astra/Sol/Terra/Luna di OpenAI, Fable/Opus/Sonnet/Haiku di Anthropic, Carbon/Neon/Helium di Google). Maknanya relatif terhadap lineup pada tanggal tertentu.",
  "mod": "m00",
  "aka": [
   "tier"
  ],
  "also": []
 },
 {
  "term": "Time horizon",
  "def": "Durasi tugas, diukur dari waktu yang dibutuhkan ahli manusia, yang diprediksi diselesaikan agent dengan keandalan tertentu (50% atau 80%), dari fit logistik pada suite tugas METR. Angkanya selalu terikat suite, scaffold, dan tanggal.",
  "mod": "m32",
  "aka": [
   "task-completion time horizon",
   "horizon waktu tugas",
   "horizon 50%"
  ],
  "also": []
 },
 {
  "term": "Time-to-first-audio",
  "def": "Waktu dari akhir ucapan pengguna sampai suara pertama jawaban terdengar; padanan voice-to-voice latency. Jumlah beberapa tahap: perjalanan audio, endpointing, model, decoder.",
  "mod": "m35",
  "aka": [
   "TTFA",
   "voice-to-voice latency",
   "latensi voice-to-voice",
   "audio pertama"
  ],
  "also": []
 },
 {
  "term": "Tingkat penerimaan",
  "def": "α, peluang rata-rata token draft diterima: \\(\\alpha=\\mathbb{E}\\sum_x\\min(p(x),q(x))\\). Menentukan jumlah token per verifikasi \\((1-\\alpha^{k+1})/(1-\\alpha)\\).",
  "mod": "m26",
  "aka": [
   "acceptance rate",
   "laju penerimaan"
  ],
  "also": []
 },
 {
  "term": "Tingkat verifikasi kode",
  "def": "Label wajib pada setiap blok kode kursus: <b>dijalankan</b> (keluaran nyata), <b>smoke</b> (training mainan ≤ 60 detik), <b>introspeksi</b> (impor dan signature dicek), atau <b>tidak dijalankan</b> (alasannya ditulis).",
  "mod": "m00",
  "aka": [
   "label verifikasi"
  ],
  "also": []
 },
 {
  "term": "TinyStories",
  "def": "Dataset cerita pendek sintetis berkosakata anak 3–4 tahun yang dibangkitkan GPT-3.5 dan GPT-4 (Eldan &amp; Li, 2023; lisensi CDLA-Sharing-1.0). Dipakai melatih model tinyllamas, termasuk stories260K.",
  "mod": "m13",
  "aka": [],
  "also": []
 },
 {
  "term": "Titik impas",
  "def": "Volume token per bulan saat biaya host sendiri sama dengan biaya API untuk volume itu: \\(V^* = \\text{TCO}/(h_{\\text{API}}/10^6)\\). Layak hanya bila \\(V^*\\) masih di bawah kapasitas server pada utilisasi realistis.",
  "mod": "m45",
  "aka": [
   "break-even",
   "break-even point"
  ],
  "also": []
 },
 {
  "term": "Titik nol",
  "def": "Kode bilangan bulat \\(z\\) yang mewakili 0,0 secara persis pada kuantisasi asimetris: \\(\\hat x = s\\,(q - z)\\). Kuantisasi simetris memakai \\(z = 0\\).",
  "mod": "m38",
  "aka": [
   "zero point"
  ],
  "also": []
 },
 {
  "term": "Token",
  "def": "Satuan diskret yang dilihat model: potongan teks (byte, karakter, subword, atau kata) yang dipetakan ke satu Token ID. \" Indonesia\" bisa satu token; satu emoji bisa beberapa token.",
  "mod": "m06",
  "aka": [
   "token teks"
  ],
  "also": []
 },
 {
  "term": "Token akhir giliran",
  "def": "Special token penutup giliran, misalnya <code>&lt;|im_end|&gt;</code>, <code>&lt;|end|&gt;</code>, <code>&lt;turn|&gt;</code>, <code>&lt;|return|&gt;</code>, atau <code>&lt;｜end▁of▁sentence｜&gt;</code>. Wajib ikut dilatih supaya model belajar berhenti.",
  "mod": "m22",
  "aka": [
   "end-of-turn token",
   "token penutup giliran",
   "EOT"
  ],
  "also": []
 },
 {
  "term": "Token aksi",
  "def": "Representasi diskret satu dimensi aksi kontinu: rentangnya dibagi B bin dan tiap bin diberi satu token, sehingga aksi D dimensi menjadi D token per langkah yang bisa diprediksi seperti teks. Galat kuantisasi maksimum \\((hi-lo)/(2B)\\).",
  "mod": "m37",
  "aka": [
   "action token",
   "token aksi diskret"
  ],
  "also": []
 },
 {
  "term": "Token akustik",
  "def": "Token audio yang membawa detail bunyi: timbre, prosodi halus, kanal rekaman. Pada Mimi, 7 dari 8 codebook yang dipakai Moshi adalah token akustik.",
  "mod": "m35",
  "aka": [
   "acoustic token"
  ],
  "also": []
 },
 {
  "term": "Token bucket",
  "def": "Algoritma batas laju: ember berkapasitas C diisi ulang r token per detik, dan setiap permintaan mengambil satu token. Laju rata-rata dibatasi r, ledakan sesaat sampai C.",
  "mod": "m46",
  "aka": [
   "ember token"
  ],
  "also": []
 },
 {
  "term": "Token gambar diskret",
  "def": "Bilangan bulat 0 … K−1 yang menunjuk satu entri codebook dan mewakili satu petak gambar (mis. 16×16 piksel). Deretan token ini diproses LLM seperti ID token teks. Bukan piksel: satu token Chameleon meringkas 768 nilai 8-bit dengan indeks 13 bit.",
  "mod": "m36",
  "aka": [
   "token gambar",
   "image token",
   "kode gambar"
  ],
  "also": []
 },
 {
  "term": "Token ID",
  "def": "Bilangan bulat 0 … V − 1 yang mewakili satu token; juga indeks baris di tabel embedding. ID yang sama berarti hal berbeda di tokenizer berbeda.",
  "mod": "m06",
  "aka": [
   "ID token",
   "token id",
   "input_ids"
  ],
  "also": []
 },
 {
  "term": "Token semantik",
  "def": "Token audio yang terutama membawa isi linguistik (apa yang dikatakan) dan relatif stabil terhadap siapa pembicaranya. Pada Mimi, lapis RVQ pertama dilatih dengan distilasi embedding WavLM sehingga menghasilkan token semantik.",
  "mod": "m35",
  "aka": [
   "semantic token",
   "token isi"
  ],
  "also": []
 },
 {
  "term": "Token thinking",
  "def": "Token yang dihasilkan model di bagian penalaran sebelum jawaban. Ditagih sebagai token keluaran walau teksnya tidak ditampilkan, dan memakan ruang <code>max_tokens</code>/<code>max_output_tokens</code>.",
  "mod": "m25",
  "aka": [
   "thinking token",
   "reasoning token",
   "token penalaran"
  ],
  "also": []
 },
 {
  "term": "Tokenizer",
  "def": "Program yang mengubah teks menjadi deret Token ID (encode) dan sebaliknya (decode). Dilatih terpisah dari model dengan algoritma statistik, lalu dibekukan; model hanya pernah melihat ID-nya.",
  "mod": "m06",
  "aka": [
   "tokeniser",
   "pemecah token"
  ],
  "also": []
 },
 {
  "term": "Tokenizer gambar",
  "def": "Jaringan encoder → kuantisasi → decoder (VQ-VAE, VQGAN, dan turunannya) yang mengubah gambar menjadi grid token diskret dan sebaliknya. Istilah ini kadang dipakai juga untuk VAE kontinu: Qwen-Image menyebut VAE-nya <i>image tokenizer</i>.",
  "mod": "m36",
  "aka": [
   "image tokenizer",
   "tokenizer visual"
  ],
  "also": []
 },
 {
  "term": "Tool call",
  "def": "Keluaran model berisi nama tool, argumen terstruktur, dan ID panggilan: blok <code>tool_use</code> (Anthropic), item <code>function_call</code> (OpenAI; argumennya string JSON), langkah <code>function_call</code> (Gemini). Baru permintaan; belum ada yang dijalankan.",
  "mod": "m31",
  "aka": [
   "tool_use",
   "function_call",
   "panggilan tool"
  ],
  "also": []
 },
 {
  "term": "Tool paralel",
  "def": "Beberapa tool call independen dalam satu giliran model. Semua hasilnya dikembalikan bersama di giliran berikutnya dan dipasangkan lewat ID. Hanya sah bila argumen panggilan yang satu tidak bergantung pada hasil panggilan lain.",
  "mod": "m31",
  "aka": [
   "parallel tool use",
   "parallel tool calls",
   "panggilan paralel"
  ],
  "also": []
 },
 {
  "term": "Tool poisoning",
  "def": "Instruksi tersembunyi di deskripsi atau metadata tool (mis. dari server MCP pihak ketiga) yang dibaca model tetapi tidak terlihat oleh pengguna. Deskripsi tool adalah permukaan serangan; pertahanannya ada di sisi aplikasi.",
  "mod": "m31",
  "aka": [
   "peracunan tool"
  ],
  "also": []
 },
 {
  "term": "Tool result",
  "def": "Masukan dari aplikasi berisi hasil eksekusi tool, dipasangkan ke tool call lewat ID (<code>tool_use_id</code>, <code>call_id</code>) dan bisa ditandai error (<code>is_error</code>). Isinya data, bukan instruksi.",
  "mod": "m31",
  "aka": [
   "tool_result",
   "function_call_output",
   "hasil tool"
  ],
  "also": []
 },
 {
  "term": "Tool search",
  "def": "Pemuatan tertunda definisi tool: tool ditandai <code>defer_loading: true</code>, model melihat alat pencari, mencari, lalu hanya definisi yang relevan dimuat. Menghemat porsi konteks dan memperbaiki akurasi pemilihan tool pada pustaka tool yang besar.",
  "mod": "m31",
  "aka": [
   "defer_loading",
   "pemuatan tertunda",
   "tool retrieval"
  ],
  "also": []
 },
 {
  "term": "Tool use",
  "def": "Kemampuan model meminta aplikasi menjalankan fungsi atau layanan di luar model dengan menulis permintaan terstruktur (nama tool + argumen). Aplikasi yang menjalankan atau menolak, lalu mengirim hasilnya kembali sebagai masukan baru. Model sendiri tidak pernah mengeksekusi apa pun.",
  "mod": "m31",
  "aka": [
   "penggunaan tool",
   "tool calling"
  ],
  "also": []
 },
 {
  "term": "Top-k routing",
  "def": "Aturan memilih k expert berskor tertinggi per token dan hanya menjalankan mereka. Bobot gating biasanya skor terpilih yang dinormalisasi berjumlah 1. Top-k sendiri tidak terdiferensialkan; router belajar lewat bobot gating.",
  "mod": "m19",
  "aka": [
   "top-k",
   "top-k gating",
   "top-2"
  ],
  "also": []
 },
 {
  "term": "Top-k sampling",
  "def": "Sampling hanya dari k token berlogit terbesar (token yang seri dengan logit ke-k ikut disimpan), lalu dinormalkan ulang.",
  "mod": "m26",
  "aka": [
   "sampling top-k",
   "pemotongan top-k"
  ],
  "also": []
 },
 {
  "term": "Top-p sampling",
  "def": "Sampling dari himpunan token terkecil yang massa peluangnya ≥ p (nucleus), lalu dinormalkan ulang. Jumlah token yang tersisa berubah mengikuti bentuk distribusi.",
  "mod": "m26",
  "aka": [
   "nucleus sampling",
   "top-p",
   "sampling nucleus"
  ],
  "also": []
 },
 {
  "term": "Total biaya kepemilikan",
  "def": "Seluruh biaya menjalankan model sendiri dalam satu periode: sewa atau penyusutan GPU, engineer dan on-call, penyimpanan, jaringan, observability, redundansi, serta evaluasi dan pembaruan model. Bobot terbuka gratis; TCO tidak.",
  "mod": "m45",
  "aka": [
   "TCO",
   "total cost of ownership"
  ],
  "also": []
 },
 {
  "term": "Total correlation",
  "def": "\\(TC=\\sum_i H(X_i)-H(X_1,\\dots,X_L)\\): nol bila token saling bebas, besar bila token saling menentukan. Ukuran kerugian decoding paralel. Bahasa Mini bersyarat panjang: L = 3 → 0 nat, L = 5 → 4,43 nat.",
  "mod": "m21",
  "aka": [
   "TC",
   "korelasi total"
  ],
  "also": []
 },
 {
  "term": "TPOT",
  "def": "<i>Time per output token</i>: rata-rata jeda antar token sesudah token pertama, \\((t_{\\text{terakhir}} - t_{\\text{pertama}})/(n-1)\\). Ditentukan fase decode, yang di GPU biasanya dibatasi lebar pita memori.",
  "mod": "m39",
  "aka": [
   "time per output token"
  ],
  "also": []
 },
 {
  "term": "Tracing",
  "def": "Pencatatan satu permintaan sebagai pohon <i>span</i> yang berbagi <code>trace_id</code>. Tiap span punya <code>span_id</code>, induk, waktu mulai dan selesai, atribut, dan status, sehingga perjalanan permintaan melewati gateway, retrieval, model, dan tool bisa ditelusuri.",
  "mod": "m46",
  "aka": [
   "jejak",
   "trace",
   "distributed tracing"
  ],
  "also": []
 },
 {
  "term": "Training",
  "def": "Proses mengubah bobot model berdasarkan data dan fungsi loss. Mahal, dilakukan sekali atau beberapa kali oleh pemilik model.",
  "mod": "m00",
  "aka": [
   "pelatihan"
  ],
  "also": []
 },
 {
  "term": "Trajektori",
  "def": "Urutan lengkap putaran sebuah run agent: ringkasan pikiran, tool call, hasil, dan ukuran konteks per putaran. Bahan utama debugging dan evaluasi; kegagalan agent hampir selalu terlihat di sini.",
  "mod": "m32",
  "aka": [
   "trajectory",
   "jejak agent",
   "trace agent"
  ],
  "also": []
 },
 {
  "term": "Transcoder",
  "def": "Lapis jarang yang dilatih meniru <b>keluaran</b> MLP dari <b>masukan</b> MLP, sehingga pengaruh antarfitur bisa ditelusuri melewati MLP. Varian cross-layer (CLT) menulis ke keluaran MLP semua lapis sesudahnya.",
  "mod": "m42",
  "aka": [
   "transcoder per lapis",
   "PLT",
   "cross-layer transcoder",
   "CLT"
  ],
  "also": []
 },
 {
  "term": "Transfer learning",
  "def": "Memakai pengetahuan dari pelatihan pada data atau tugas besar (pretraining) untuk tugas lain yang datanya jauh lebih sedikit. Di NLP sejak 2018: satu model dipretrain pada teks tanpa label, lalu diadaptasi ke banyak tugas.",
  "mod": "m14",
  "aka": [
   "pembelajaran transfer"
  ],
  "also": []
 },
 {
  "term": "Transpose",
  "def": "\\(A^\\top\\): baris menjadi kolom; \\((AB)^\\top=B^\\top A^\\top\\). Di PyTorch <code>A.T</code> atau <code>transpose(i, j)</code>, berupa view (data tidak disalin).",
  "mod": "m02",
  "aka": [
   "transposisi"
  ],
  "also": []
 },
 {
  "term": "Tree of thoughts",
  "def": "Pencarian (BFS/DFS) atas langkah penalaran: model mengusulkan beberapa langkah, sebuah penilai menilai tiap langkah, cabang yang buruk dipangkas, dan pencarian bisa mundur (Yao dkk. 2023).",
  "mod": "m25",
  "aka": [
   "ToT"
  ],
  "also": []
 },
 {
  "term": "Truncated BPTT",
  "def": "BPTT yang hanya merambatkan gradien K langkah ke belakang, sementara state tetap diteruskan maju antar segmen (<code>h = h.detach()</code>). Hemat memori O(K), tetapi tidak bisa mengajarkan ketergantungan yang lebih panjang dari K lewat gradien.",
  "mod": "m08",
  "aka": [
   "BPTT terpotong"
  ],
  "also": []
 },
 {
  "term": "TTFT",
  "def": "<i>Time to first token</i>: selang dari permintaan dikirim sampai token pertama diterima klien. Memuat jaringan, antrean, dan prefill token prompt yang belum ter-cache, jadi panjang prompt dan beban server ikut menentukannya.",
  "mod": "m39",
  "aka": [
   "time to first token",
   "waktu sampai token pertama"
  ],
  "also": []
 },
 {
  "term": "Tugas kontrol",
  "def": "Tugas tiruan yang memberi label acak tetap per tipe token, sehingga hanya bisa dipecahkan dengan menghafal identitas token (Hewitt & Liang 2019). Pembanding untuk menghitung selektivitas.",
  "mod": "m41",
  "aka": [
   "control task"
  ],
  "also": []
 },
 {
  "term": "Tumpang-tindih chunk",
  "def": "Jumlah token atau kata yang dipakai bersama oleh dua chunk berurutan. Mengurangi bukti yang terbelah di batas chunk, dengan biaya indeks \\(T = D + (N-1)\\,o\\) dan chunk tetangga yang hampir kembar.",
  "mod": "m29",
  "aka": [
   "overlap",
   "chunk overlap",
   "tumpang-tindih"
  ],
  "also": []
 },
 {
  "term": "Tuned lens",
  "def": "Logit lens dengan translator affine \\(A_l x + b_l\\) per lapis yang dilatih (KL ke distribusi lapis akhir) agar prediksi laten lebih andal (Belrose dkk. 2023). Harus dilatih per model.",
  "mod": "m41",
  "aka": [],
  "also": []
 },
 {
  "term": "Ubin gambar",
  "def": "Memotong gambar besar menjadi beberapa ubin beresolusi encoder ditambah satu thumbnail global, supaya detail halus tetap terbaca (InternVL 1.5, SmolVLM). Biayanya: token dikalikan jumlah ubin.",
  "mod": "m34",
  "aka": [
   "tiling",
   "image splitting",
   "ubin"
  ],
  "also": []
 },
 {
  "term": "Uji berpasangan",
  "def": "Membandingkan dua model pada soal yang sama lewat selisih per soal. Lebih sensitif daripada membandingkan dua skor terpisah karena korelasi antar-model dikurangkan: \\(\\mathrm{Var}(A - B) = \\mathrm{Var}\\,A + \\mathrm{Var}\\,B - 2\\,\\mathrm{Cov}(A, B)\\). Untuk skor 0/1 dipakai uji McNemar.",
  "mod": "m40",
  "aka": [
   "perbandingan berpasangan",
   "paired test",
   "uji pasangan"
  ],
  "also": []
 },
 {
  "term": "Uji McNemar",
  "def": "Uji eksak untuk dua penilaian berpasangan berskor 0/1 yang hanya memakai pasangan diskordan: b (A benar, B salah) dan c (A salah, B benar). Di bawah hipotesis nol, b ~ Binomial(b + c, ½).",
  "mod": "m40",
  "aka": [
   "McNemar",
   "uji McNemar eksak"
  ],
  "also": []
 },
 {
  "term": "UMAP",
  "def": "Uniform manifold approximation and projection (McInnes dkk. 2018): proyeksi berbasis graf kNN fuzzy, biasanya lebih cepat dari t-SNE. Seperti t-SNE, jarak global di plotnya tetap terdistorsi.",
  "mod": "m07",
  "aka": [
   "uniform manifold approximation and projection"
  ],
  "also": []
 },
 {
  "term": "Unembedding",
  "def": "Matriks \\(W_U \\in \\mathbb{R}^{V \\times d}\\) yang mengubah stream ternormalisasi menjadi \\(V\\) logit, satu per token vocabulary.",
  "mod": "m12",
  "aka": [
   "lm_head",
   "output projection"
  ],
  "also": []
 },
 {
  "term": "Uniform diffusion",
  "def": "Diffusion diskret yang merusak token menjadi token acak seragam, bukan [MASK]. Kanvas awalnya acak, dan token yang sudah diterima masih bisa diganti di langkah berikutnya. Dipakai DiffusionGemma.",
  "mod": "m21",
  "aka": [
   "multinomial diffusion",
   "diffusion seragam"
  ],
  "also": []
 },
 {
  "term": "Unigram tokenizer",
  "def": "Tokenizer berbasis model unigram (Kudo 2018): tiap potongan punya peluang, vocabulary dipangkas dari kumpulan besar dengan EM, segmentasi terbaik dicari dengan Viterbi dan bisa disampel (subword regularization).",
  "mod": "m06",
  "aka": [
   "Unigram LM",
   "Unigram",
   "unigram language model tokenizer"
  ],
  "also": []
 },
 {
  "term": "Universal approximation",
  "def": "Hasil teoretis bahwa MLP satu hidden layer dengan aktivasi yang memenuhi syarat dapat mendekati fungsi kontinu di domain kompak sedekat apa pun bila neuronnya cukup banyak (Cybenko 1989: sigmoidal; Hornik 1991: terbatas dan tak konstan; Leshno dkk. 1993: iff bukan polinomial, mencakup ReLU). Teorema ini hanya menjamin keberadaan: tidak menjamin ukuran kecil, kemudahan training, atau generalisasi.",
  "mod": "m04",
  "aka": [
   "universal approximation theorem",
   "aproksimasi universal"
  ],
  "also": []
 },
 {
  "term": "Unrolling",
  "def": "Menggambar atau menghitung RNN sebagai rantai T salinan sel yang berbagi bobot sepanjang waktu. Hasilnya jaringan feedforward sedalam T dengan bobot terikat.",
  "mod": "m08",
  "aka": [
   "membentangkan",
   "unroll",
   "dibentangkan"
  ],
  "also": []
 },
 {
  "term": "Update gate",
  "def": "Gate z pada GRU yang mencampur state lama (bobot z) dan kandidat baru (bobot 1 − z). Satu gate ini menggantikan forget gate dan input gate LSTM sekaligus.",
  "mod": "m08",
  "aka": [
   "gerbang update"
  ],
  "also": []
 },
 {
  "term": "Urutan raster",
  "def": "Cara meratakan grid token baris demi baris, kiri ke kanan: indeks \\(i = y \\cdot w + x\\). Akibatnya tetangga atas sebuah token berada \\(w\\) langkah ke belakang dalam urutan.",
  "mod": "m36",
  "aka": [
   "raster order",
   "raster scan"
  ],
  "also": []
 },
 {
  "term": "UTF-8",
  "def": "Pengodean Unicode panjang-variabel: 1–4 byte per code point. ASCII tetap 1 byte; é 2 byte; € dan aksara Jawa 3 byte; emoji 4 byte.",
  "mod": "m06",
  "aka": [
   "utf8",
   "UTF8"
  ],
  "also": []
 },
 {
  "term": "Utilisasi",
  "def": "Porsi waktu atau kapasitas sumber daya yang benar-benar terpakai. Pada biaya per token ia muncul di penyebut (GPU menganggur tetap dibayar). Pada antrean, utilisasi yang mendekati 100% membuat waktu tunggu meledak.",
  "mod": "m39",
  "aka": [
   "utilization"
  ],
  "also": []
 },
 {
  "term": "VAD",
  "def": "Detektor ada tidaknya ucapan. Pada API real-time dipakai untuk menutup giliran dan memicu respons; contoh konfigurasi OpenAI <code>server_vad</code>: <code>silence_duration_ms</code> 500, <code>interrupt_response</code> true.",
  "mod": "m35",
  "aka": [
   "voice activity detection",
   "deteksi aktivitas suara",
   "server_vad",
   "semantic_vad"
  ],
  "also": []
 },
 {
  "term": "VAE causal",
  "def": "VAE video yang konvolusi temporalnya hanya melihat masa lalu, sehingga frame pertama dikodekan sendiri dan jumlah frame laten \\(T = (F-1)/r_t + 1\\).",
  "mod": "m36",
  "aka": [
   "causal VAE",
   "VAE video kausal"
  ],
  "also": []
 },
 {
  "term": "Validitas konstruk",
  "def": "Seberapa jauh skor benar-benar mengukur kemampuan yang diklaim, bukan format soal, budaya pembuat soal, atau label yang salah. Contoh: ±6,49% soal MMLU berisi galat (Gema dkk. 2024).",
  "mod": "m40",
  "aka": [
   "construct validity"
  ],
  "also": []
 },
 {
  "term": "Value",
  "def": "Vektor \\(v_j = x_jW_V\\) yang berisi informasi yang benar-benar diambil dari posisi \\(j\\) bila posisi itu diperhatikan. Keluaran attention adalah kombinasi konveks value.",
  "mod": "m10",
  "aka": [
   "v",
   "nilai"
  ],
  "also": []
 },
 {
  "term": "Vanishing gradient",
  "def": "Gradien mengecil secara eksponensial terhadap kedalaman, sehingga layer awal hampir tidak belajar.",
  "mod": "m05",
  "aka": [
   "gradien menghilang"
  ],
  "also": []
 },
 {
  "term": "Vector database",
  "def": "Sistem yang menggabungkan indeks vektor dengan fitur basis data: penyimpanan persisten, tambah/ubah/hapus, filter metadata, replikasi, kontrol akses, sering juga BM25 dan fusi bawaan. Contoh: Qdrant, Milvus, Weaviate, pgvector.",
  "mod": "m28",
  "aka": [
   "vector DB",
   "basis data vektor",
   "vector store"
  ],
  "also": []
 },
 {
  "term": "Vektor",
  "def": "Daftar angka berurutan \\((v_1,\\dots,v_d)\\). Untuk \\(d \\le 3\\) bisa digambar sebagai panah dari titik asal. Di LLM tiap token diwakili satu vektor berdimensi \\(d\\). <i>Vektor satuan</i> adalah vektor dengan norma 1: \\(\\mathbf v/\\lVert\\mathbf v\\rVert\\).",
  "mod": "m02",
  "aka": [
   "vector",
   "vektor satuan"
  ],
  "also": []
 },
 {
  "term": "Vektor persona",
  "def": "Steering vector untuk sifat karakter model (mis. <i>evil</i>, <i>sycophancy</i>, kecenderungan halusinasi), diekstrak otomatis dari deskripsi sifat, dan dipakai untuk memantau, mencegah, dan menandai pergeseran sifat (Chen dkk. 2025).",
  "mod": "m42",
  "aka": [
   "persona vector",
   "persona vectors"
  ],
  "also": []
 },
 {
  "term": "Verifikasi mandiri",
  "def": "Pemeriksaan hasil oleh mekanisme yang tidak bergantung pada penilaian agent pelaksana atas dirinya sendiri: pemeriksa mekanis (lint, tes, skema), agent pemeriksa berkonteks terpisah, atau manusia.",
  "mod": "m33",
  "aka": [
   "independent verification",
   "pemeriksaan independen"
  ],
  "also": []
 },
 {
  "term": "Versi prompt",
  "def": "Prompt diperlakukan sebagai artefak rilis yang tidak bisa diubah: nama, nomor versi, hash isi, model dan parameter pasangannya, serta hasil gerbangnya. Dicatat di jejak sebagai <code>gen_ai.prompt.name</code> dan <code>gen_ai.prompt.version</code>.",
  "mod": "m46",
  "aka": [
   "prompt versioning",
   "registri prompt"
  ],
  "also": []
 },
 {
  "term": "Virtual environment",
  "def": "Folder berisi interpreter Python dan <code>site-packages</code> sendiri untuk satu proyek, sehingga paket yang dipasang di sana tidak menyentuh Python sistem.",
  "mod": "m00",
  "aka": [
   "venv"
  ],
  "also": []
 },
 {
  "term": "Vision encoder",
  "def": "Jaringan, biasanya Vision Transformer, yang mengubah gambar menjadi deretan vektor patch sebelum diteruskan ke LLM. Banyak VLM memakai encoder yang dilatih kontrastif (CLIP, SigLIP).",
  "mod": "m34",
  "aka": [
   "encoder visi",
   "vision tower"
  ],
  "also": []
 },
 {
  "term": "Vision Transformer",
  "def": "Transformer encoder yang memproses deretan embedding patch gambar (Dosovitskiy dkk., 2020). Attention-nya dua arah (tanpa causal mask); keluarannya satu vektor per patch, ditambah token <code>[CLS]</code> pada ViT klasik.",
  "mod": "m34",
  "aka": [
   "ViT"
  ],
  "also": []
 },
 {
  "term": "Vision-language-action",
  "def": "(VLA) Model yang menerima gambar kamera dan instruksi bahasa (sering juga keadaan robot) lalu mengeluarkan aksi robot. Umumnya VLM yang dilatih ulang pada trajektori robot. Istilah ini dicetuskan paper RT-2 (Jul 2023).",
  "mod": "m37",
  "aka": [
   "VLA",
   "model VLA",
   "vision-language-action model",
   "model vision-language-action"
  ],
  "also": []
 },
 {
  "term": "Vision–language model",
  "def": "Model yang menerima gambar (dan sering video) bersama teks lalu menghasilkan teks. Bentuk umumnya: encoder visi → penghubung (projector) → LLM. Gambar diubah menjadi deretan vektor yang dibaca LLM seperti token.",
  "mod": "m34",
  "aka": [
   "VLM",
   "vision-language model",
   "model visi–bahasa",
   "model visi-bahasa"
  ],
  "also": []
 },
 {
  "term": "Vocabulary",
  "def": "Himpunan semua token yang dikenal tokenizer beserta ID-nya. Ukurannya \\(V\\) menentukan jumlah baris tabel embedding dan lebar logit (50.257 untuk GPT-2, 262.144 untuk Gemma 4).",
  "mod": "m06",
  "aka": [
   "vocab",
   "kosakata token"
  ],
  "also": []
 },
 {
  "term": "Warmup",
  "def": "Fase awal training saat learning rate dinaikkan bertahap dari kecil ke nilai puncak, supaya langkah-langkah pertama tidak meledak.",
  "mod": "m05",
  "aka": [
   "pemanasan learning rate"
  ],
  "also": []
 },
 {
  "term": "Watermark teks",
  "def": "Sinyal statistik tersembunyi yang ditanam saat generasi, misalnya dengan memperbanyak token dari \"daftar hijau\" pseudo-acak, sehingga detektor yang memegang kuncinya bisa menguji apakah teks berasal dari model. Diuji dengan skor z; teks pendek dan parafrase melemahkan sinyalnya.",
  "mod": "m43",
  "aka": [
   "watermarking teks",
   "watermark"
  ],
  "also": []
 },
 {
  "term": "Web crawl",
  "def": "Hasil perayapan otomatis halaman web. Common Crawl adalah crawl publik bulanan yang menjadi bahan mentah sebagian besar korpus web terbuka; arsip Desember 2026 berisi 2,36 miliar halaman (434,23 TiB tak terkompresi).",
  "mod": "m15",
  "aka": [
   "crawl",
   "perayapan web",
   "Common Crawl"
  ],
  "also": []
 },
 {
  "term": "Weight decay",
  "def": "Penyusutan bobot ke nol setiap langkah. Pada SGD setara dengan regularisasi L2 (dengan penskalaan lr); pada Adam tidak setara, karena itu ada AdamW.",
  "mod": "m05",
  "aka": [
   "peluruhan bobot"
  ],
  "also": []
 },
 {
  "term": "Weight tying",
  "def": "Memakai matriks yang sama untuk embedding input dan unembedding (\\(W_U = E\\)); menghemat \\(V \\cdot d\\) parameter (Press &amp; Wolf 2017). Lazim di model kecil, jarang di model besar.",
  "mod": "m12",
  "aka": [
   "tied embeddings",
   "tie_word_embeddings"
  ],
  "also": []
 },
 {
  "term": "word2vec",
  "def": "Keluarga model dangkal (CBOW dan skip-gram) beserta perangkat lunaknya untuk mempelajari vektor kata dari prediksi konteks (Mikolov dkk. 2013). Isinya hanya dua tabel: vektor input dan vektor output.",
  "mod": "m07",
  "aka": [
   "Word2Vec"
  ],
  "also": []
 },
 {
  "term": "WordPiece",
  "def": "Algoritma subword BERT. Encoding per kata dengan longest-match-first: ambil prefiks terpanjang yang ada di vocabulary, lanjutkan sisanya dengan potongan berawalan <code>##</code>; bila buntu, seluruh kata menjadi <code>[UNK]</code>.",
  "mod": "m06",
  "aka": [
   "word piece"
  ],
  "also": []
 },
 {
  "term": "Workflow dinamis",
  "def": "Program (skrip) yang ditulis agent atau manusia untuk menjalankan banyak agent dalam fase dan menggabungkan hasilnya tanpa melewati konteks orchestrator (Claude Code, Claude Managed Agents).",
  "mod": "m33",
  "aka": [
   "dynamic workflow",
   "workflow run"
  ],
  "also": []
 },
 {
  "term": "World action model",
  "def": "(WAM) Model robotika yang memprediksi bersama perubahan dunia (sering token video laten) dan aksi robot yang menghasilkannya. NVIDIA menyebut bentuknya \"Joint Video-Action Diffusion Transformer\". Istilah yang naik daun pada 2026 (DreamZero, GR00T 2).",
  "mod": "m37",
  "aka": [
   "WAM",
   "world-action model"
  ],
  "also": []
 },
 {
  "term": "World model",
  "def": "Model yang memprediksi keadaan atau pengamatan berikutnya <b>bersyarat aksi</b>: \\(\\hat s_{t+1} = f_\\theta(s_t, a_t)\\) atau \\(p_\\theta(o_{t+1}\\mid o_{\\le t}, a_{\\le t})\\). Dipakai untuk merencanakan (bayangkan dulu, baru bertindak), melatih policy di dalam imajinasi, dan membangkitkan data simulasi. Ia prediktor statistik, bukan mesin fisika.",
  "mod": "m37",
  "aka": [
   "model dunia",
   "world models"
  ],
  "also": []
 },
 {
  "term": "xLSTM",
  "def": "Perluasan LSTM (Beck dkk., 2024) dengan dua sel baru: sLSTM (memori skalar, gerbang eksponensial) dan mLSTM (memori matriks dengan aturan update kovarians, bisa diparalelkan saat training). Skala terbuka terbesar per 24 Des 2026: xLSTM 7B.",
  "mod": "m21",
  "aka": [
   "sLSTM",
   "mLSTM",
   "extended LSTM"
  ],
  "also": []
 },
 {
  "term": "YaRN",
  "def": "\"Yet another RoPE extensioN\" (Peng dkk. 2023): interpolasi NTK-by-parts (frekuensi tinggi dibiarkan, frekuensi rendah dibagi s, ramp di antaranya) ditambah suhu attention \\(\\sqrt{1/t}=0{,}1\\ln s+1\\) yang dikalikan ke cos/sin.",
  "mod": "m11",
  "aka": [
   "Yet another RoPE extensioN"
  ],
  "also": []
 },
 {
  "term": "Zero data retention",
  "def": "Pengaturan ketika penyedia tidak menyimpan prompt dan respons setelah respons dikirim, kecuali untuk kepatuhan hukum atau melawan penyalahgunaan. Biasanya hanya untuk organisasi yang memenuhi syarat; bertabrakan dengan pemantauan keselamatan offline.",
  "mod": "m43",
  "aka": [
   "ZDR"
  ],
  "also": []
 },
 {
  "term": "Zero-order hold",
  "def": "Diskretisasi yang menganggap masukan konstan selama satu langkah \\(\\Delta\\): \\(\\bar A=e^{\\Delta A}\\), \\(\\bar B=(\\Delta A)^{-1}(e^{\\Delta A}-I)\\Delta B\\). Untuk \\(\\Delta\\) kecil \\(\\bar B\\approx\\Delta B\\) (Euler); jalur PyTorch Mamba di transformers 5.27.1 memakai ZOH untuk A dan Euler untuk B.",
  "mod": "m21",
  "aka": [
   "ZOH",
   "diskretisasi ZOH"
  ],
  "also": []
 },
 {
  "term": "Zero-shot",
  "def": "Mengerjakan tugas hanya dari deskripsi atau format, tanpa contoh di prompt dan tanpa pembaruan bobot.",
  "mod": "m14",
  "aka": [
   "zero-shot prompting"
  ],
  "also": []
 }
];
