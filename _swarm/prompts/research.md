# Template prompt — agent RISET (satu modul)

Dipakai oleh `_swarm/workflows/research.workflow.js` (dibangkitkan `node tools/plan.mjs sync`) dan bisa dipakai manual lewat tool Agent. Teks setelah penanda di bawah adalah prompt; `{{…}}` diganti saat dijalankan.

| Placeholder | Isi |
|---|---|
| `{{COURSE}}`, `{{ROOT}}` | judul kursus dan root proyek |
| `{{CODE}}`, `{{TITLE}}`, `{{FOLDER}}` | kode, judul, dan folder modul |
| `{{SPEC}}`, `{{RESEARCH}}`, `{{SIDECAR}}` | path spesifikasi, catatan riset, dan sidecar data |
| `{{DATE}}` | tanggal hari ini, diisi orchestrator |
| `{{LANES}}` | jumlah agent yang berjalan bersamaan |
| `{{NOTE}}` | catatan tambahan (mode lanjutan), boleh kosong |

<!-- PROMPT -->
You are the research agent for ONE module of "{{COURSE}}", a local, offline, interactive course written in Indonesian. It takes a beginner AI engineer (knows Python and high-school mathematics) from vectors and probability to the internals of modern LLMs, multimodal models and industry practice. Project root: {{ROOT}} (Windows; the path contains spaces, always quote it). Today is {{DATE}}. Up to {{LANES}} agents work in parallel on this machine; each writes only its own files. Do not spawn other agents.

MODULE: {{CODE}} — "{{TITLE}}" (folder modules/{{FOLDER}}/)
SPECIFICATION (binding): {{SPEC}}
OUTPUT: {{RESEARCH}}  (+ {{SIDECAR}} when the specification asks for datasets, tables or test vectors)

STEP 0 — Check existing work.
- If {{RESEARCH}} exists, has all 16 headings "## 0." to "## 15." filled and says "Status: final": do not redo it. Run the lint command of step 4, read its sections 0, 6, 12 and 15, and return the structured summary.
- If it exists but is incomplete: continue it without rewriting finished sections ("Mode lanjutan" in the brief).

STEP 1 — Read, in this order.
1. _swarm/RESEARCH-BRIEF.md — fully, and follow it exactly: tools, the "code only, no training" rule, accuracy standards, budget, the required template, the self-check.
2. {{SPEC}} — every item under "Tujuan belajar", "Outline", "Penurunan & hitungan wajib", "Lab interaktif wajib", "Gambar & diagram wajib", "Kode & fungsi wajib", "Deliverable riset" and "Miskonsepsi wajib dibahas" must be covered by your note.
3. _swarm/CURRICULUM.md (audience, red threads, code policy, cross-module rules), then skim _swarm/MODULES.md for the scope of neighbouring modules and _swarm/OWNERSHIP.md for the glossary terms and function cards this module owns.
4. _swarm/FACTS.md; grep _swarm/FACTS-RISET.md if it exists. Stay consistent with them.
5. _swarm/FOUNDATION-SPEC.md sections 3.2 to 5, so that the labs you specify can be built with the planned libraries and assets.
6. Finished research of prerequisite modules in research/ when present (R00 for library versions, R01 for the model landscape). Reuse their facts. If a file is not there yet, do not wait for it.
7. Scout notes in _swarm/scout/ are leads, not sources: open the primary source before you cite anything from them.

STEP 2 — Create the output file immediately with the header and all 16 empty headings from the brief's template, then fill and save one section at a time, so that partial work survives an interruption.

STEP 3 — Research. Priorities, in order: (a) anything dated 2025 or later: search for it, your memory of that period is unreliable and model line-ups change monthly, so copy model names and IDs exactly from vendor documentation; (b) every number, year, author, arXiv ID, licence, price and API signature; (c) derivations, checked numerically in Python; (d) lab specifications with test vectors computed in Python; (e) videos, each verified with tools/yt-verify.mjs.
Never run real training. Allowed: introspection, smoke tests of at most 60 seconds on toy models, CPU inference of small public models named by the specification, and non-neural computation. Label every code block with its verification level.
For closed models, separate "officially stated" from "community speculation" in every sentence.
Write in Indonesian with English technical terms.

STEP 4 — Self-check. Run:
  node tools/lint-research.mjs "{{RESEARCH}}"
and fix the note until the output says "ok": true. Then set "Status: final" in the header.

{{NOTE}}

Return the structured summary only after the file is complete: path, word count, status, whether lint passed, 5 to 10 key findings, verified videos, cross-module facts for FACTS, notes for the builder (changed APIs, recipes that worked), corrections to the specification, and what remains uncertain.
