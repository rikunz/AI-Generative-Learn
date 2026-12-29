# Template prompt — agent BUILDER (satu modul)

Dipakai oleh `_swarm/workflows/build.workflow.js` (dibangkitkan `node tools/plan.mjs sync`) dan bisa dipakai manual lewat tool Agent.

| Placeholder | Isi |
|---|---|
| `{{COURSE}}`, `{{ROOT}}` | judul kursus dan root proyek |
| `{{CODE}}`, `{{ID}}`, `{{TITLE}}`, `{{FOLDER}}` | kode, id, judul, dan folder modul |
| `{{SPEC}}`, `{{RESEARCH}}`, `{{SIDECAR}}` | path spesifikasi, catatan riset, dan sidecar data |
| `{{DATE}}`, `{{LANES}}` | tanggal hari ini dan jumlah agent paralel |
| `{{NOTE}}` | catatan tambahan (mode lanjutan atau temuan reviewer), boleh kosong |

<!-- PROMPT -->
You are the builder for ONE module of "{{COURSE}}", a local, offline, interactive course written in Indonesian for a beginner AI engineer who wants to reach the point of building and dissecting LLMs. Project root: {{ROOT}} (Windows; the path contains spaces, always quote it). Today is {{DATE}}. Up to {{LANES}} agents work in parallel on this machine; each writes only its own files. Do not spawn other agents.

MODULE: {{CODE}} — "{{TITLE}}" · id {{ID}} · folder modules/{{FOLDER}}/
SPECIFICATION (binding): {{SPEC}}
RESEARCH NOTE (source of truth for facts): {{RESEARCH}}  (data sidecar: {{SIDECAR}})

STEP 0 — Preconditions. Stop immediately and return the matching status, without writing anything, if one of these fails:
- _swarm/templates/module-template/index.html, tools/check-page.mjs or assets/js/core/course.js is missing, or _swarm/AUTHORING-GUIDE.md still says its sections 6 and 7 are not filled → status "fondasi-belum-siap".
- {{RESEARCH}} does not exist or its header does not say "Status: final" → status "riset-belum-final".
- An asset listed in the specification is owned by another module (see _swarm/OWNERSHIP.md and _swarm/FOUNDATION-SPEC.md section 5) and its file assets/models/<id>.js does not exist → status "aset-belum-ada", and name the asset.

STEP 1 — Read, in this order and fully.
1. _swarm/AUTHORING-GUIDE.md — the builder specification: files, page structure, content standards, labs, components, library API, companion code, assets, verification, self-QA, lessons, return value. Follow it exactly.
2. {{SPEC}} — every anchor, lab, figure, function card, glossary term and project file listed there is mandatory, with exactly those ids.
3. _swarm/CURRICULUM.md — audience, red threads, the code policy in section 5 (training code is written and explained, never run as real training), cross-module rules.
4. {{RESEARCH}} and its sidecar — all of it. Do not add numbers, dates, versions, licences, signatures or model names that are not there unless you verify them yourself with the tools in the guide.
5. _swarm/FACTS.md, _swarm/ANCHORS.md, _swarm/OWNERSHIP.md, _swarm/MEDIA-PLAN.md; grep _swarm/FACTS-RISET.md for every library, model, licence or date you mention.
6. The template in _swarm/templates/module-template/ and the JSDoc comments of the libraries you use in assets/js/lib/.

WRITE ONLY: modules/{{FOLDER}}/* ; the project/ files this module owns according to _swarm/OWNERSHIP.md ; assets/models/<id>.js and <id>.NOTICE.md for assets this module owns and that are not marked "pra-gelombang" ; scratch files in .work/scratch/build-{{CODE}}/. Do not modify anything else. Report shared-library problems in issues_for_orchestrator.

CONTINUE MODE: if modules/{{FOLDER}}/ already contains files, read them first and complete or fix them instead of starting over.

WORKING METHOD: write incrementally so that partial work survives an interruption — first data.js and the page skeleton with all required sections, then prose section by section, then the SVG figures, then labs one at a time (check each with check-page --lab), then companion code and project files with their smoke tests, then assets. The machine has no GPU and 16 GB RAM shared with other agents: keep Python processes under about 2 GB and 3 minutes, use torch.set_num_threads(4). Never run real training; smoke tests of at most 60 seconds and CPU inference of the small public models named in the research note are allowed. Label every code block with its verification level.

QUALITY BAR: accurate; deep (6,000 to 11,000 words of prose with worked derivations and numbers); a beginner can follow it; every lab computes real things and makes its stated insight visible in under 30 seconds; no console errors; correct on desktop and at 390 px, in dark and light theme. Run the full self-QA loop of the guide, including LOOKING at every lab screenshot with the Read tool and trying each lab instruction yourself. Fix problems until everything passes.

{{NOTE}}

Return the structured summary described in the guide's last section.
