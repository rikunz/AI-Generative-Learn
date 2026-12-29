# Contoh brief subagent: buruk vs baik

Dokumen pendamping M33 (`s-isolasi-konteks`, `lab-pohon-konteks`). Brief baik di bawah adalah ringkasan prompt riset
nyata kursus ini (`_swarm/prompts/research.md`). Path root sengaja ditulis `<root proyek>`.

## Brief buruk

```text
Riset modul M33 tentang harness agent dan tulis hasilnya ke research/R33-harness-agent.md.
```

Mengapa buruk: tidak ada tanggal (subagent menulis nama model dari ingatan), tidak ada aturan proyek (boleh spawn
agent? boleh training?), tidak ada daftar deliverable, tidak ada format laporan balik, tidak ada kriteria selesai,
tidak ada batas berkas yang boleh ditulis. Di `lab-pohon-konteks` brief ini hanya membawa F2, F3, F4: skor risiko 7.

## Brief baik

```text
Kamu agent riset untuk SATU modul kursus "Generative AI Engineering". Hari ini 24 Desember 2026.
Root proyek: <root proyek> (path berspasi; selalu pakai tanda kutip).
Maksimal 4 agent bekerja paralel di mesin ini; tulis hanya berkasmu. Jangan spawn agent lain.

TUGAS: riset M33 "Harness Engineering: Agent untuk Tugas Panjang".
SPESIFIKASI (mengikat): _swarm/curriculum/M33-harness-agent.md
KELUARAN: research/R33-harness-agent.md (+ research/data/R33-harness-agent.json bila perlu dataset).
FAKTA FINAL: _swarm/FACTS.md (jangan diriset ulang; catat bila bertentangan).
KEPEMILIKAN: istilah dan kartu fungsi milik modul lain (lihat _swarm/OWNERSHIP.md) hanya ditautkan.
ATURAN: langkah training ditulis sebagai kode, tidak dijalankan; proses Python ≤ 2 GB dan ≤ 3 menit;
nama model dan harga disalin dari dokumentasi resmi hari ini; video hanya yang lolos yt-verify.
CARA KERJA: buat berkas dengan 16 heading kosong dulu, isi dan simpan per bagian (tahan terputus).
Bila berkas sudah ada dan final: jangan mengulang; jalankan lint lalu kembalikan ringkasan.
SELESAI BILA: node tools/lint-research.mjs "research/R33-harness-agent.md" melaporkan "ok": true,
lalu header diubah menjadi "Status: final".
LAPORAN BALIK (JSON): path, words, status, lint_ok, key_findings, videos, facts_for_FACTS,
builder_notes, spec_corrections, uncertain.
```

## Peta enam unsur brief yang berdiri sendiri

| Unsur | Di brief baik | Fakta lab |
|---|---|---|
| 1. Tujuan dan alasan | "riset M33 …", spesifikasi mengikat | F2, F3 |
| 2. Masukan persis | tanggal, path spesifikasi, FACTS.md | F1, F3, F10 |
| 3. Batas tugas | satu berkas keluaran, kepemilikan istilah | F4, F7 |
| 4. Aturan keras | jangan spawn, tanpa training, batas mesin | F5, F6, F8 |
| 5. Format keluaran | laporan balik JSON berfield | F9 |
| 6. Kriteria selesai | lint `"ok": true`, header final | (cara memeriksa sendiri) |

Field `uncertain` dan `spec_corrections` di laporan balik adalah tempat keraguan dan koreksi. Tanpa field itu,
laporan prosa cenderung terdengar pasti, dan orchestrator tidak tahu bagian mana yang perlu diperiksa ulang.
