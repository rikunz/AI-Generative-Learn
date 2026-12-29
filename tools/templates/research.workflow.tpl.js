export const meta = {
  name: 'aigen-research',
  description: 'Riset modul Generative AI Engineering: maksimal 4 jalur paralel; tiap modul diriset lalu diverifikasi agent kedua',
  whenToUse: 'Dijalankan user per gelombang. args: {date, wave | codes | all, lanes?, verify?, model?, effort?}',
  phases: [
    { title: 'Riset', detail: 'satu agent per modul menulis research/RNN-<slug>.md' },
    { title: 'Verifikasi', detail: 'agent kedua memeriksa klaim berisiko, lint, dan kelengkapan' },
  ],
}
// @generated-note
//
// Cara pakai (orchestrator, hanya atas permintaan eksplisit user):
//   Workflow({ scriptPath: "<root>/_swarm/workflows/research.workflow.js",
//              args: { date: "24 December 2026", wave: 1 } })
// args:
//   date    (wajib) tanggal hari ini sebagai teks; skrip workflow tidak boleh membaca jam
//   wave    nomor gelombang 1-7, ATAU
//   codes   daftar kode modul, mis. ["M02", "M03"], ATAU
//   all     true untuk semua modul (tidak disarankan: riset dilakukan per gelombang)
//   lanes   jumlah jalur paralel, default 4, maksimum 4 (aturan user: riset "4 by 4")
//   verify  false untuk melewati tahap verifikasi (default true)
//   model   opsional: nama model untuk semua agent; bila kosong mengikuti model sesi
//   effort  opsional: tingkat effort untuk semua agent; bila kosong mengikuti sesi

const ROOT = /*__ROOT__*/""
const COURSE = /*__COURSE__*/""
const ALL = /*__MODULES__*/[]
const PROMPTS = /*__PROMPTS__*/{}

const MAX_LANES = 4
const STOP_AFTER_FAILS = 3

const A = (typeof args === 'object' && args) || {}
if (typeof A.date !== 'string' || !A.date.trim()) throw new Error('args.date wajib diisi, mis. {"date": "24 December 2026", "wave": 1}')
const byCodes = Array.isArray(A.codes) && A.codes.length ? A.codes.map(String) : null
if (byCodes) {
  const unknown = byCodes.filter((c) => !ALL.some((m) => m.code === c))
  if (unknown.length) throw new Error('Kode modul tidak dikenal: ' + unknown.join(', '))
}
const PICK = byCodes ? ALL.filter((m) => byCodes.includes(m.code))
  : Number.isInteger(A.wave) ? ALL.filter((m) => m.wave === A.wave)
  : A.all === true ? ALL.slice()
  : null
if (!PICK) throw new Error('Pilih modul: args.wave (angka), args.codes (daftar kode), atau args.all = true')
if (!PICK.length) throw new Error('Tidak ada modul yang cocok dengan args')

const LANES = Math.max(1, Math.min(MAX_LANES, PICK.length, Number.isInteger(A.lanes) ? A.lanes : MAX_LANES))
const VERIFY = A.verify !== false
const EXTRA = {}
if (typeof A.model === 'string' && A.model) EXTRA.model = A.model
if (typeof A.effort === 'string' && A.effort) EXTRA.effort = A.effort

const fill = (tpl, m, note) => tpl
  .split('{{COURSE}}').join(COURSE)
  .split('{{ROOT}}').join(ROOT)
  .split('{{CODE}}').join(m.code)
  .split('{{ID}}').join(m.id)
  .split('{{TITLE}}').join(m.title)
  .split('{{FOLDER}}').join(m.folder)
  .split('{{SPEC}}').join(m.spec)
  .split('{{RESEARCH}}').join(m.research)
  .split('{{SIDECAR}}').join(m.sidecar)
  .split('{{DATE}}').join(A.date)
  .split('{{LANES}}').join(String(LANES))
  .split('{{NOTE}}').join(note || '')

const RESEARCH_SCHEMA = {
  type: 'object',
  properties: {
    code: { type: 'string' },
    path: { type: 'string' },
    words: { type: 'integer' },
    status: { type: 'string', enum: ['final', 'parsial'] },
    sections_filled: { type: 'integer', description: 'berapa dari 16 heading (0-15) yang terisi penuh' },
    lint_ok: { type: 'boolean', description: 'tools/lint-research.mjs melaporkan ok: true' },
    key_findings: { type: 'array', items: { type: 'string' } },
    videos: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, title: { type: 'string' } }, required: ['id', 'title'] } },
    facts_for_FACTS: { type: 'array', items: { type: 'string' }, description: 'fakta lintas modul terverifikasi + sumber dan tanggal' },
    builder_notes: { type: 'array', items: { type: 'string' } },
    spec_corrections: { type: 'array', items: { type: 'string' }, description: 'hal di spesifikasi modul yang keliru atau usang, dengan bukti' },
    uncertain: { type: 'array', items: { type: 'string' } },
  },
  required: ['code', 'path', 'words', 'status', 'sections_filled', 'lint_ok', 'key_findings', 'videos', 'facts_for_FACTS', 'builder_notes', 'spec_corrections', 'uncertain'],
}

const VERIFY_SCHEMA = {
  type: 'object',
  properties: {
    code: { type: 'string' },
    verdict: { type: 'string', enum: ['lolos', 'lolos-dengan-perbaikan', 'gagal'] },
    claims_checked: { type: 'integer' },
    claims_wrong: { type: 'integer' },
    fixes: { type: 'array', items: { type: 'string' } },
    missing: { type: 'array', items: { type: 'string' }, description: 'deliverable, lab, gambar, atau kartu fungsi yang masih kurang' },
    lint_ok: { type: 'boolean' },
    notes: { type: 'array', items: { type: 'string' } },
  },
  required: ['code', 'verdict', 'claims_checked', 'claims_wrong', 'fixes', 'missing', 'lint_ok', 'notes'],
}

const run = (kind, m, opts, note) => agent(fill(PROMPTS[kind], m, note), { agentType: 'general-purpose', ...EXTRA, ...opts })
  .catch((e) => ({ error: String((e && e.message) || e) }))
const bad = (r) => !r || !!r.error
const why = (r) => (!r ? 'agent berhenti' : r.error ? r.error.slice(0, 140) : r.status || r.verdict || 'tidak diketahui')

const results = new Array(PICK.length).fill(null)
let next = 0
let done = 0
let streak = 0
let halted = false

async function lane() {
  while (next < PICK.length && !halted) {
    const i = next++
    const m = PICK[i]
    let r = await run('research', m, { label: `riset:${m.code}`, phase: 'Riset', schema: RESEARCH_SCHEMA }, '')
    if (bad(r) || r.status !== 'final') {
      log(`${m.code}: riset belum final (${why(r)}); dilanjutkan sekali lagi`)
      r = await run('research', m, { label: `riset:${m.code} (lanjutan)`, phase: 'Riset', schema: RESEARCH_SCHEMA },
        'NOTE: a previous attempt stopped before finishing. Use "Mode lanjutan": read the existing file, keep finished sections, complete the rest, run the lint, then set "Status: final".')
    }
    const researchOk = !bad(r) && r.status === 'final'
    let v = null
    if (researchOk && VERIFY) {
      v = await run('verify', m, { label: `verifikasi:${m.code}`, phase: 'Verifikasi', schema: VERIFY_SCHEMA }, '')
    }
    const ok = researchOk && (!VERIFY || (!bad(v) && v.verdict !== 'gagal'))
    results[i] = { module: m.code, file: m.research, ok, research: r, verify: v }
    done++
    streak = ok ? 0 : streak + 1
    log(`${m.code}: ${ok ? 'selesai' : 'BELUM SELESAI'} (${done}/${PICK.length})`
      + (researchOk ? ` · ${r.words} kata` : ` · riset: ${why(r)}`)
      + (VERIFY && researchOk ? ` · verifikasi: ${bad(v) ? why(v) : `${v.verdict}, ${v.claims_wrong}/${v.claims_checked} klaim salah`}` : ''))
    if (streak >= STOP_AFTER_FAILS && !halted) {
      halted = true
      log(`${STOP_AFTER_FAILS} modul berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan; jalankan ulang dengan args.codes berisi modul yang belum selesai.`)
    }
  }
}

log(`Riset dimulai: ${PICK.map((m) => m.code).join(', ')} · ${LANES} jalur · verifikasi ${VERIFY ? 'aktif' : 'mati'}`)
await Promise.all(Array.from({ length: LANES }, () => lane()))

const finished = results.filter((r) => r && r.ok).map((r) => r.module)
const pending = PICK.map((m) => m.code).filter((c) => !finished.includes(c))
log(`Riset berhenti: ${finished.length} selesai, ${pending.length} belum${pending.length ? ' (' + pending.join(', ') + ')' : ''}`)
return { kind: 'research', date: A.date, lanes: LANES, verify: VERIFY, halted, finished, pending, results }
