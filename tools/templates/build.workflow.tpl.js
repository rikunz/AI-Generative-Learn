export const meta = {
  name: 'aigen-build',
  description: 'Build modul Generative AI Engineering: 2 jalur paralel; tiap modul dibangun lalu direview agent kedua',
  whenToUse: 'Dijalankan user per gelombang setelah risetnya final dan fondasi siap. args: {date, wave | codes | all, lanes?, review?, model?, effort?}',
  phases: [
    { title: 'Build', detail: 'satu agent per modul: halaman, lab, kode pendamping, aset, QA mandiri' },
    { title: 'Review', detail: 'agent kedua memeriksa fakta, lab, kode; memperbaiki hal kecil' },
    { title: 'Perbaikan', detail: 'builder memperbaiki temuan pemblokir dari reviewer' },
  ],
}
// @generated-note
//
// Cara pakai (orchestrator, hanya atas permintaan eksplisit user):
//   Workflow({ scriptPath: "<root>/_swarm/workflows/build.workflow.js",
//              args: { date: "24 December 2026", wave: 1 } })
// args:
//   date    (wajib) tanggal hari ini sebagai teks
//   wave    nomor gelombang 1-7, ATAU
//   codes   daftar kode modul berurutan, mis. ["M02", "M03"], ATAU
//   all     true untuk semua modul (tidak disarankan)
//   lanes   jumlah jalur paralel, default 2 (aturan user: build "2 by 2"); maksimum 4,
//           dan hanya dinaikkan bila user memintanya
//   review  false untuk melewati tahap review (default true)
//   model   opsional: nama model untuk semua agent; bila kosong mengikuti model sesi
//   effort  opsional: tingkat effort untuk semua agent; bila kosong mengikuti sesi
//
// Modul diambil berurutan. Dengan 2 jalur, paling banyak 2 modul bertetangga dibangun
// bersamaan; mereka saling menaut lewat anchor tetap di _swarm/ANCHORS.md.

const ROOT = /*__ROOT__*/""
const COURSE = /*__COURSE__*/""
const ALL = /*__MODULES__*/[]
const PROMPTS = /*__PROMPTS__*/{}

const DEFAULT_LANES = 2
const MAX_LANES = 4
const STOP_AFTER_FAILS = 2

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

const LANES = Math.max(1, Math.min(MAX_LANES, PICK.length, Number.isInteger(A.lanes) ? A.lanes : DEFAULT_LANES))
const REVIEW = A.review !== false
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

const QA = {
  type: 'object',
  properties: {
    errors: { type: 'integer' }, warnings: { type: 'integer' }, katexErrors: { type: 'integer' }, blank2d: { type: 'integer' },
    overflow: { type: 'boolean' }, missing: { type: 'integer' }, selftest: { type: 'string', description: 'lolos/total' },
  },
  required: ['errors', 'warnings', 'katexErrors', 'blank2d', 'overflow', 'missing', 'selftest'],
}

const BUILD_SCHEMA = {
  type: 'object',
  properties: {
    module: { type: 'string' },
    status: { type: 'string', enum: ['selesai', 'parsial', 'riset-belum-final', 'fondasi-belum-siap', 'aset-belum-ada'] },
    blocked_by: { type: 'string', description: 'bila status terblokir: apa yang belum ada' },
    words: { type: 'integer' },
    sections: { type: 'integer' },
    labs: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, title: { type: 'string' }, kind: { type: 'string' } }, required: ['id', 'title', 'kind'] } },
    counts: { type: 'object', properties: { fns: { type: 'integer' }, quiz: { type: 'integer' }, videos: { type: 'integer' }, refs: { type: 'integer' }, glossary: { type: 'integer' }, figures: { type: 'integer' } }, required: ['fns', 'quiz', 'videos', 'refs', 'glossary', 'figures'] },
    code: { type: 'object', properties: { files: { type: 'integer' }, dijalankan: { type: 'integer' }, smoke_lolos: { type: 'integer' }, tidak_dijalankan: { type: 'array', items: { type: 'string' } } }, required: ['files', 'dijalankan', 'smoke_lolos', 'tidak_dijalankan'] },
    assets_made: { type: 'array', items: { type: 'string' }, description: 'id aset, ukuran kB, lisensi sumber' },
    qa: QA,
    corrections: { type: 'array', items: { type: 'string' } },
    issues_for_orchestrator: { type: 'array', items: { type: 'string' } },
  },
  required: ['module', 'status', 'words', 'sections', 'labs', 'counts', 'code', 'assets_made', 'qa', 'corrections', 'issues_for_orchestrator'],
}

const REVIEW_SCHEMA = {
  type: 'object',
  properties: {
    module: { type: 'string' },
    verdict: { type: 'string', enum: ['lolos', 'lolos-dengan-perbaikan', 'perlu-perbaikan'] },
    facts_checked: { type: 'integer' },
    facts_wrong: { type: 'integer' },
    labs_checked: { type: 'integer' },
    fixed: { type: 'array', items: { type: 'string' } },
    blocking: { type: 'array', items: { type: 'string' }, description: 'masalah pemblokir yang tersisa, ditulis agar bisa langsung dikerjakan builder' },
    minor: { type: 'array', items: { type: 'string' } },
    qa: QA,
  },
  required: ['module', 'verdict', 'facts_checked', 'facts_wrong', 'labs_checked', 'fixed', 'blocking', 'minor', 'qa'],
}

const run = (kind, m, opts, note) => agent(fill(PROMPTS[kind], m, note), { agentType: 'general-purpose', ...EXTRA, ...opts })
  .catch((e) => ({ error: String((e && e.message) || e) }))
const bad = (r) => !r || !!r.error
const why = (r) => (!r ? 'agent berhenti' : r.error ? r.error.slice(0, 140) : r.status || r.verdict || 'tidak diketahui')
const BLOCKED = ['riset-belum-final', 'aset-belum-ada']

const results = new Array(PICK.length).fill(null)
let next = 0
let done = 0
let streak = 0
let halted = false

async function lane(name) {
  while (next < PICK.length && !halted) {
    const i = next++
    const m = PICK[i]
    const buildOpts = { label: `build:${m.code}`, phase: 'Build', schema: BUILD_SCHEMA }
    let b = await run('builder', m, buildOpts, '')

    if (!bad(b) && b.status === 'fondasi-belum-siap') {
      results[i] = { module: m.code, ok: false, blocked: b.status, build: b, review: null }
      done++
      if (!halted) {
        halted = true
        log(`${m.code}: fondasi belum siap (${b.blocked_by || 'lihat _swarm/STATUS.md'}). Build dihentikan; selesaikan Fase 0B dulu.`)
      }
      break
    }
    if (!bad(b) && BLOCKED.includes(b.status)) {
      results[i] = { module: m.code, ok: false, blocked: b.status, build: b, review: null }
      done++
      log(`${m.code}: dilewati, ${b.status}${b.blocked_by ? ' (' + b.blocked_by + ')' : ''} (${done}/${PICK.length})`)
      continue
    }
    if (bad(b) || b.status !== 'selesai') {
      log(`${m.code}: build belum selesai (${why(b)}); dilanjutkan sekali lagi`)
      b = await run('builder', m, { ...buildOpts, label: `build:${m.code} (lanjutan)` },
        'NOTE: a previous attempt stopped before finishing. Use CONTINUE MODE: inspect the existing files, finish what is missing, and run the full self-QA loop.')
    }
    let buildOk = !bad(b) && b.status === 'selesai'

    let v = null
    let fixed = false
    if (buildOk && REVIEW) {
      v = await run('review', m, { label: `review:${m.code}`, phase: 'Review', schema: REVIEW_SCHEMA }, '')
      if (!bad(v) && v.verdict === 'perlu-perbaikan' && Array.isArray(v.blocking) && v.blocking.length) {
        log(`${m.code}: reviewer menemukan ${v.blocking.length} masalah pemblokir; builder memperbaiki`)
        const note = 'NOTE: an independent reviewer found blocking problems in this module (full note: _swarm/reviews/' + m.code + '.md). Use CONTINUE MODE, fix exactly these, then re-run the full self-QA loop:\n- ' + v.blocking.join('\n- ')
        const b2 = await run('builder', m, { label: `build:${m.code} (perbaikan)`, phase: 'Perbaikan', schema: BUILD_SCHEMA }, note)
        fixed = true
        if (!bad(b2) && b2.status === 'selesai') b = b2
        else buildOk = false
      }
    }

    const ok = buildOk
    const needsQa = ok && (fixed || !REVIEW || bad(v))
    results[i] = { module: m.code, ok, lane: name, fixed_after_review: fixed, build: b, review: v }
    done++
    streak = ok ? 0 : streak + 1
    log(`${m.code}: ${ok ? 'selesai' : 'BELUM SELESAI'} di jalur ${name} (${done}/${PICK.length})`
      + (ok ? ` · ${b.words} kata, ${b.labs.length} lab, selftest ${b.qa.selftest}` : ` · ${why(b)}`)
      + (REVIEW && v ? ` · review: ${bad(v) ? why(v) : v.verdict}` : '')
      + (needsQa ? ' · periksa teliti saat QA orchestrator' : ''))
    if (streak >= STOP_AFTER_FAILS && !halted) {
      halted = true
      log(`${STOP_AFTER_FAILS} modul berturut-turut gagal (kemungkinan limit pemakaian). Build dihentikan; jalankan ulang dengan args.codes berisi modul yang belum selesai.`)
    }
  }
}

log(`Build dimulai: ${PICK.map((m) => m.code).join(', ')} · ${LANES} jalur · review ${REVIEW ? 'aktif' : 'mati'}`)
await Promise.all(Array.from({ length: LANES }, (_, k) => lane(String.fromCharCode(65 + k))))

const finished = results.filter((r) => r && r.ok).map((r) => r.module)
const blocked = results.filter((r) => r && r.blocked).map((r) => `${r.module}: ${r.blocked}`)
const pending = PICK.map((m) => m.code).filter((c) => !finished.includes(c))
log(`Build berhenti: ${finished.length} selesai, ${pending.length} belum${pending.length ? ' (' + pending.join(', ') + ')' : ''}. QA orchestrator wajib untuk tiap modul yang selesai.`)
return { kind: 'build', date: A.date, lanes: LANES, review: REVIEW, halted, finished, blocked, pending, results }
