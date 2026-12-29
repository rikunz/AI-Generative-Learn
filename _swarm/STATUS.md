# STATUS — Generative AI Engineering

<!-- TURUNAN: dibuat oleh `node tools/status.mjs --write` dari artefak di disk. Jangan disunting manual. Catatan dan kejadian ditulis di _swarm/LOG.md. -->

Riset final 47/47 · Build 47/47 · Review 47/47 · QA 47/47.

Arti tanda: ✅ selesai · 🟡 parsial · ❌ belum.

## Fondasi (Fase 0)

| Tahap | Butir | Status |
|---|---|---|
| 0A | Venv verifikasi | ✅ |
| 0A | Daftar paket dipin (tools/requirements-venv.txt) | ✅ |
| 0A | Tool riset (fetch-text, yt-verify, lint-research) | ✅ |
| 0A | Skrip workflow dibangkitkan | ✅ |
| 0B | Design system dan runtime (course.css, course.js) | ✅ |
| 0B | Library lab adaptasi (plot2d, viz3d, nn) | ✅ |
| 0B | Library lab baru (txt, lm, vec, sim) | ✅ |
| 0B | Aset inti stories260k + NOTICE | ✅ |
| 0B | Registry kurikulum (assets/data/curriculum.js) | ✅ |
| 0B | Template modul | ✅ |
| 0B | Tool QA (check-page, probe, build-index) | ✅ |
| 0B | Kerangka project/ (bahasa_mini.py, rng.py) | ✅ |
| 0B | AUTHORING-GUIDE §6–§7 terisi | ✅ |

## Gelombang 1 — Fondasi

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M00 | m00-orientasi | ✅ 16,8k kata, terverifikasi | ✅ index 157 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M01 | m01-sejarah-evolusi | ✅ 18,3k kata, terverifikasi | ✅ index 192 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M02 | m02-vektor-ruang | ✅ 18,0k kata, terverifikasi | ✅ index 172 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M03 | m03-probabilitas-ngram | ✅ 17,4k kata, terverifikasi | ✅ index 135 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M04 | m04-neuron-mlp | ✅ 21,8k kata, terverifikasi | ✅ index 219 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M05 | m05-backprop-optimisasi | ✅ 18,1k kata, terverifikasi | ✅ index 167 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |

## Gelombang 2 — Dari teks ke Transformer

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M06 | m06-tokenisasi | ✅ 19,8k kata, terverifikasi | ✅ index 169 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M07 | m07-embedding-kata | ✅ 21,0k kata, terverifikasi | ✅ index 154 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M08 | m08-rnn-lstm | ✅ 20,6k kata, terverifikasi | ✅ index 167 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M09 | m09-seq2seq-attention | ✅ 21,6k kata, terverifikasi | ✅ index 177 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M10 | m10-self-attention | ✅ 18,7k kata, terverifikasi | ✅ index 191 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M11 | m11-posisi | ✅ 19,1k kata, terverifikasi | ✅ index 219 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M12 | m12-blok-transformer | ✅ 19,1k kata, terverifikasi | ✅ index 175 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M13 | m13-gpt-dari-nol | ✅ 21,9k kata, terverifikasi | ✅ index 179 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |

## Gelombang 3 — Pretraining & arsitektur modern

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M14 | m14-pretraining-keluarga | ✅ 16,5k kata, terverifikasi | ✅ index 185 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M15 | m15-data-llm | ✅ 19,4k kata, terverifikasi | ✅ index 180 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M16 | m16-training-skala | ✅ 19,6k kata, terverifikasi | ✅ index 200 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M17 | m17-efisiensi-attention | ✅ 18,6k kata, terverifikasi | ✅ index 197 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M18 | m18-attention-sejuta-token | ✅ 19,7k kata, terverifikasi | ✅ index 183 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M19 | m19-mixture-of-experts | ✅ 16,5k kata, terverifikasi | ✅ index 163 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M20 | m20-bedah-model-terbuka | ✅ 18,7k kata, terverifikasi | ✅ index 205 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M21 | m21-arsitektur-alternatif | ✅ 19,3k kata, terverifikasi | ✅ index 170 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |

## Gelombang 4 — Post-training & reasoning

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M22 | m22-instruction-tuning | ✅ 17,4k kata, terverifikasi | ✅ index 191 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M23 | m23-peft-lora | ✅ 18,8k kata, terverifikasi | ✅ index 167 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M24 | m24-preferensi-rl | ✅ 19,1k kata, terverifikasi | ✅ index 163 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M25 | m25-reasoning | ✅ 18,2k kata, terverifikasi | ✅ index 162 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |

## Gelombang 5 — Memakai model

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M26 | m26-decoding-sampling | ✅ 18,8k kata, terverifikasi | ✅ index 171 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M27 | m27-prompting-konteks | ✅ 23,3k kata, terverifikasi | ✅ index 152 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M28 | m28-embedding-vector-search | ✅ 17,0k kata, terverifikasi | ✅ index 197 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M29 | m29-rag | ✅ 20,0k kata, terverifikasi | ✅ index 147 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M30 | m30-halusinasi | ✅ 18,8k kata, terverifikasi | ✅ index 167 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M31 | m31-tool-use-mcp | ✅ 21,4k kata, terverifikasi | ✅ index 183 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M32 | m32-agent | ✅ 19,8k kata, terverifikasi | ✅ index 156 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M33 | m33-harness-agent | ✅ 23,7k kata, terverifikasi | ✅ index 174 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |

## Gelombang 6 — Multimodal & efisiensi

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M34 | m34-vision-language | ✅ 18,8k kata, terverifikasi | ✅ index 169 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M35 | m35-audio-omni | ✅ 21,4k kata, terverifikasi | ✅ index 212 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M36 | m36-generasi-multimodal | ✅ 19,2k kata, terverifikasi | ✅ index 193 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M37 | m37-world-model-vla | ✅ 21,9k kata, terverifikasi | ✅ index 153 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M38 | m38-kuantisasi-distilasi | ✅ 19,8k kata, terverifikasi | ✅ index 169 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M39 | m39-inference-serving | ✅ 20,0k kata, terverifikasi | ✅ index 192 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |

## Gelombang 7 — Evaluasi, interpretability, safety & industri

| Modul | Folder | Riset | Build | Review | QA |
|---|---|---|---|---|---|
| M40 | m40-evaluasi | ✅ 20,4k kata, terverifikasi | ✅ index 170 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M41 | m41-interp-dasar | ✅ 21,0k kata, terverifikasi | ✅ index 160 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M42 | m42-interp-fitur | ✅ 22,1k kata, terverifikasi | ✅ index 200 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M43 | m43-safety-regulasi | ✅ 23,7k kata, terverifikasi | ✅ index 187 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M44 | m44-frontier-2026 | ✅ 16,0k kata, terverifikasi | ✅ index 213 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M45 | m45-ekonomi-model | ✅ 18,5k kata, terverifikasi | ✅ index 156 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
| M46 | m46-llmops-capstone | ✅ 21,8k kata, terverifikasi | ✅ index 183 kB | ✅ lolos-dengan-perbaikan | ✅ bersih |
