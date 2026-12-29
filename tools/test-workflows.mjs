#!/usr/bin/env node
// test-workflows.mjs — menguji skrip workflow hasil `plan.mjs sync` dengan agent TIRUAN.
// Tidak ada model yang dipanggil. Yang diuji: sintaks, meta literal, validasi args, batas jalur
// (riset ≤ 4, build default 2), urutan tahap per modul, ulang sekali saat gagal, penghentian saat
// gagal beruntun, penanganan status terblokir, dan pengisian placeholder prompt.
//
//   node tools/test-workflows.mjs          keluar 0 bila semua lolos

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WF = path.join(ROOT, '_swarm', 'workflows');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const DATE = '24 December 2026';

let pass = 0;
const fails = [];
const check = (name, cond, detail = '') => { if (cond) pass++; else fails.push(`${name}${detail ? ' — ' + detail : ''}`); };

function load(file) {
  let src = fs.readFileSync(file, 'utf8');
  const mm = src.match(/^export const meta = (\{[\s\S]*?\n\})\n/m);
  if (!mm) throw new Error(`${file}: "export const meta = {...}" tidak ditemukan di awal`);
  // meta harus literal murni: dievaluasi tanpa akses ke variabel apa pun
  const meta = Function('"use strict"; return (' + mm[1] + ')')();
  src = src.replace('export const meta', 'const meta');
  const fn = new AsyncFunction('agent', 'log', 'phase', 'args', 'parallel', 'pipeline', 'budget', 'workflow', src);
  return { meta, fn, src };
}

const hash = (s) => [...s].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);

// Hasil bawaan yang memenuhi skema masing-masing tahap.
const OK = {
  riset: (code) => ({ code, path: 'research/x.md', words: 9000, status: 'final', sections_filled: 16, lint_ok: true, key_findings: [], videos: [], facts_for_FACTS: [], builder_notes: [], spec_corrections: [], uncertain: [] }),
  verifikasi: (code) => ({ code, verdict: 'lolos', claims_checked: 25, claims_wrong: 0, fixes: [], missing: [], lint_ok: true, notes: [] }),
  build: (code) => ({ module: code, status: 'selesai', words: 8000, sections: 12, labs: [{ id: 'lab-a', title: 'A', kind: '2D' }], counts: { fns: 5, quiz: 10, videos: 2, refs: 9, glossary: 12, figures: 6 }, code: { files: 3, dijalankan: 2, smoke_lolos: 1, tidak_dijalankan: [] }, assets_made: [], qa: { errors: 0, warnings: 0, katexErrors: 0, blank2d: 0, overflow: false, missing: 0, selftest: '12/12' }, corrections: [], issues_for_orchestrator: [] }),
  review: (code) => ({ module: code, verdict: 'lolos', facts_checked: 30, facts_wrong: 0, labs_checked: 5, fixed: [], blocking: [], minor: [], qa: { errors: 0, warnings: 0, katexErrors: 0, blank2d: 0, overflow: false, missing: 0, selftest: '12/12' } }),
};

// label "riset:M02 (lanjutan)" → { stage: 'riset', code: 'M02', variant: 'lanjutan' }
const parse = (label) => { const m = String(label).match(/^([a-z]+):(M\d\d)(?: \(([a-z]+)\))?$/); return m ? { stage: m[1], code: m[2], variant: m[3] || '' } : { stage: '?', code: '?', variant: '' }; };

async function runWf(wf, args, override = () => undefined) {
  const calls = [];
  const logs = [];
  let active = 0;
  let maxActive = 0;
  let tick = 0;
  const agent = (prompt, opts = {}) => new Promise((resolve, reject) => {
    const info = parse(opts.label);
    const call = { prompt, opts, ...info, start: tick++, end: -1 };
    calls.push(call);
    active++;
    maxActive = Math.max(maxActive, active);
    const o = override(call, calls);
    const delay = 1 + (hash(String(opts.label)) % 7);
    setTimeout(() => {
      active--;
      call.end = tick++;
      if (o && o.throw) reject(new Error(o.throw));
      else if (o && 'result' in o) resolve(o.result);
      else resolve((OK[info.stage] || (() => null))(info.code));
    }, delay);
  });
  let out = null;
  let error = null;
  try { out = await wf.fn(agent, (m) => logs.push(String(m)), () => {}, args, null, null, { total: null, spent: () => 0, remaining: () => Infinity }, null); }
  catch (e) { error = String((e && e.message) || e); }
  return { out, error, calls, logs, maxActive };
}

function staticChecks(name, wf, promptKeys) {
  check(`${name}: meta.name dan description`, typeof wf.meta.name === 'string' && typeof wf.meta.description === 'string');
  check(`${name}: meta.phases terisi`, Array.isArray(wf.meta.phases) && wf.meta.phases.length >= 2);
  check(`${name}: tidak ada penanda template tersisa`, !wf.src.includes('/*__'));
  check(`${name}: bertanda turunan`, wf.src.includes('TURUNAN: dibuat oleh'));
  check(`${name}: tidak memakai jam atau acak`, !/Date\.now|Math\.random|new Date\(\)/.test(wf.src));
  for (const k of promptKeys) check(`${name}: prompt "${k}" tertanam`, wf.src.includes(`"${k}":`));
}

function promptChecks(name, wf, calls, lanes) {
  const titles = new Set(wf.meta.phases.map((p) => p.title));
  for (const c of calls) {
    check(`${name}: prompt ${c.opts.label} tanpa placeholder tersisa`, !c.prompt.includes('{{'), c.prompt.match(/\{\{[A-Z]+\}\}/)?.[0]);
    check(`${name}: prompt ${c.opts.label} memuat kode modul dan tanggal`, c.prompt.includes(c.code) && c.prompt.includes(DATE));
    check(`${name}: fase ${c.opts.label} terdaftar di meta`, titles.has(c.opts.phase), c.opts.phase);
    check(`${name}: agentType ${c.opts.label}`, c.opts.agentType === 'general-purpose');
    const s = c.opts.schema;
    check(`${name}: skema ${c.opts.label} sah`, s && s.type === 'object' && Array.isArray(s.required) && s.required.every((k) => k in s.properties));
    check(`${name}: prompt ${c.opts.label} menyebut jumlah jalur`, c.prompt.includes(`Up to ${lanes} agents`));
  }
}

const codesOf = (calls, stage, variant = '') => calls.filter((c) => c.stage === stage && c.variant === variant).map((c) => c.code);

// ===================================================================== RISET
{
  const wf = load(path.join(WF, 'research.workflow.js'));
  staticChecks('riset', wf, ['research', 'verify']);

  // R1: gelombang 1, jalur bawaan
  let r = await runWf(wf, { date: DATE, wave: 1 });
  check('R1 tanpa error', !r.error, r.error);
  check('R1 enam modul selesai', r.out && r.out.finished.join() === 'M00,M01,M02,M03,M04,M05', r.out && r.out.finished.join());
  check('R1 tidak ada yang tertunda', r.out && r.out.pending.length === 0);
  check('R1 paling banyak 4 agent bersamaan', r.maxActive <= 4, String(r.maxActive));
  check('R1 benar-benar paralel (4 jalur terpakai)', r.maxActive === 4, String(r.maxActive));
  check('R1 12 pemanggilan (6 riset + 6 verifikasi)', r.calls.length === 12, String(r.calls.length));
  check('R1 riset dimulai berurutan', codesOf(r.calls, 'riset').join() === 'M00,M01,M02,M03,M04,M05');
  for (const code of ['M00', 'M03', 'M05']) {
    const a = r.calls.find((c) => c.stage === 'riset' && c.code === code);
    const b = r.calls.find((c) => c.stage === 'verifikasi' && c.code === code);
    check(`R1 verifikasi ${code} sesudah risetnya selesai`, a && b && b.start > a.end);
  }
  promptChecks('R1', wf, r.calls, 4);

  // R2: batas jalur
  r = await runWf(wf, { date: DATE, wave: 2, lanes: 9 });
  check('R2 lanes 9 dibatasi menjadi 4', r.maxActive <= 4 && r.out.lanes === 4, `${r.maxActive}/${r.out && r.out.lanes}`);
  r = await runWf(wf, { date: DATE, wave: 2, lanes: 1 });
  check('R2 lanes 1 berjalan satu per satu', r.maxActive === 1, String(r.maxActive));
  check('R2 lanes 1 urut M06..M13', codesOf(r.calls, 'riset').join() === 'M06,M07,M08,M09,M10,M11,M12,M13');

  // R3: riset parsial → diulang sekali dalam mode lanjutan
  r = await runWf(wf, { date: DATE, codes: ['M02', 'M03'] }, (c) => (c.stage === 'riset' && c.code === 'M02' && !c.variant ? { result: { ...OK.riset('M02'), status: 'parsial' } } : undefined));
  check('R3 M02 diulang sekali', codesOf(r.calls, 'riset', 'lanjutan').join() === 'M02');
  check('R3 M02 akhirnya selesai', r.out.finished.includes('M02'));
  check('R3 catatan lanjutan masuk prompt', r.calls.find((c) => c.variant === 'lanjutan').prompt.includes('Mode lanjutan'));

  // R4: agent melempar error, R5: agent mengembalikan null
  r = await runWf(wf, { date: DATE, codes: ['M03'] }, (c) => (c.stage === 'riset' && !c.variant ? { throw: 'usage limit' } : undefined));
  check('R4 error ditangkap dan diulang', !r.error && r.out.finished.join() === 'M03' && r.calls.filter((c) => c.stage === 'riset').length === 2);
  r = await runWf(wf, { date: DATE, codes: ['M03'] }, (c) => (c.stage === 'riset' && !c.variant ? { result: null } : undefined));
  check('R5 hasil null diulang', !r.error && r.out.finished.join() === 'M03');

  // R6: verifikasi gagal → modul belum selesai
  r = await runWf(wf, { date: DATE, codes: ['M02', 'M03'] }, (c) => (c.stage === 'verifikasi' && c.code === 'M03' ? { result: { ...OK.verifikasi('M03'), verdict: 'gagal' } } : undefined));
  check('R6 verifikasi gagal masuk daftar tertunda', r.out.pending.join() === 'M03' && r.out.finished.join() === 'M02');

  // R7: tiga gagal beruntun → antrean berhenti
  r = await runWf(wf, { date: DATE, wave: 2, lanes: 1 }, (c) => (c.stage === 'riset' ? { result: { ...OK.riset(c.code), status: 'parsial' } } : undefined));
  check('R7 berhenti setelah 3 modul gagal', r.out.halted === true && new Set(codesOf(r.calls, 'riset')).size === 3, String(new Set(codesOf(r.calls, 'riset')).size));
  check('R7 tiap modul gagal dicoba dua kali', r.calls.length === 6, String(r.calls.length));
  check('R7 delapan modul tetap tertunda', r.out.pending.length === 8);

  // R8: tanpa verifikasi, R9: model dan effort diteruskan
  r = await runWf(wf, { date: DATE, codes: ['M04'], verify: false });
  check('R8 verify:false tanpa tahap verifikasi', r.calls.length === 1 && r.out.finished.join() === 'M04');
  r = await runWf(wf, { date: DATE, codes: ['M04'], model: 'sonnet', effort: 'high' });
  check('R9 model dan effort diteruskan', r.calls.every((c) => c.opts.model === 'sonnet' && c.opts.effort === 'high'));
  r = await runWf(wf, { date: DATE, codes: ['M04'] });
  check('R9 tanpa model: mengikuti sesi', r.calls.every((c) => !('model' in c.opts) && !('effort' in c.opts)));

  // R10: validasi args
  check('R10 tanpa date ditolak', /args\.date/.test((await runWf(wf, { wave: 1 })).error || ''));
  check('R10 tanpa pilihan modul ditolak', /Pilih modul/.test((await runWf(wf, { date: DATE })).error || ''));
  check('R10 kode tak dikenal ditolak', /tidak dikenal/.test((await runWf(wf, { date: DATE, codes: ['M99'] })).error || ''));
  check('R10 gelombang kosong ditolak', /Tidak ada modul/.test((await runWf(wf, { date: DATE, wave: 99 })).error || ''));
  check('R10 args kosong ditolak', !!(await runWf(wf, undefined)).error);

  // R11: codes mengikuti urutan kurikulum
  r = await runWf(wf, { date: DATE, codes: ['M05', 'M02'], lanes: 1 });
  check('R11 urutan mengikuti kurikulum', codesOf(r.calls, 'riset').join() === 'M02,M05');

  // R12: all:true memuat 47 modul dengan 4 jalur
  r = await runWf(wf, { date: DATE, all: true, verify: false });
  check('R12 all:true = 47 modul', r.calls.length === 47 && r.out.finished.length === 47, String(r.calls.length));
  check('R12 tetap paling banyak 4 bersamaan', r.maxActive <= 4, String(r.maxActive));
}

// ===================================================================== BUILD
{
  const wf = load(path.join(WF, 'build.workflow.js'));
  staticChecks('build', wf, ['builder', 'review']);

  // B1: gelombang 1, dua jalur
  let r = await runWf(wf, { date: DATE, wave: 1 });
  check('B1 tanpa error', !r.error, r.error);
  check('B1 enam modul selesai', r.out && r.out.finished.join() === 'M00,M01,M02,M03,M04,M05', r.out && r.out.finished.join());
  check('B1 paling banyak 2 agent bersamaan', r.maxActive <= 2, String(r.maxActive));
  check('B1 dua jalur benar-benar terpakai', r.maxActive === 2 && r.out.lanes === 2);
  check('B1 12 pemanggilan (6 build + 6 review)', r.calls.length === 12, String(r.calls.length));
  check('B1 build dimulai berurutan', codesOf(r.calls, 'build').join() === 'M00,M01,M02,M03,M04,M05');
  for (const code of ['M00', 'M04']) {
    const a = r.calls.find((c) => c.stage === 'build' && c.code === code);
    const b = r.calls.find((c) => c.stage === 'review' && c.code === code);
    check(`B1 review ${code} sesudah build selesai`, a && b && b.start > a.end);
  }
  promptChecks('B1', wf, r.calls, 2);

  // B2: batas jalur
  r = await runWf(wf, { date: DATE, wave: 2, lanes: 4 });
  check('B2 lanes 4 diizinkan', r.maxActive <= 4 && r.out.lanes === 4);
  r = await runWf(wf, { date: DATE, wave: 2, lanes: 10 });
  check('B2 lanes 10 dibatasi menjadi 4', r.maxActive <= 4 && r.out.lanes === 4);

  // B3: fondasi belum siap → berhenti segera
  r = await runWf(wf, { date: DATE, wave: 1 }, (c) => (c.stage === 'build' ? { result: { ...OK.build(c.code), status: 'fondasi-belum-siap', blocked_by: 'template' } } : undefined));
  check('B3 berhenti karena fondasi', r.out.halted === true && r.out.finished.length === 0);
  check('B3 paling banyak 2 builder sempat jalan', r.calls.length <= 2 && r.calls.every((c) => c.stage === 'build'), String(r.calls.length));

  // B4: riset belum final → dilewati tanpa diulang, yang lain lanjut
  r = await runWf(wf, { date: DATE, wave: 1 }, (c) => (c.stage === 'build' && c.code === 'M02' ? { result: { ...OK.build('M02'), status: 'riset-belum-final' } } : undefined));
  check('B4 M02 dilewati tanpa diulang', r.calls.filter((c) => c.code === 'M02').length === 1);
  check('B4 modul lain selesai', r.out.finished.join() === 'M00,M01,M03,M04,M05' && r.out.blocked.join() === 'M02: riset-belum-final');
  check('B4 tidak menghentikan antrean', r.out.halted === false);

  // B5: reviewer menemukan masalah pemblokir → builder memperbaiki sekali
  r = await runWf(wf, { date: DATE, codes: ['M03'] }, (c) => (c.stage === 'review' ? { result: { ...OK.review('M03'), verdict: 'perlu-perbaikan', blocking: ['Lab 3.2 readout salah', 'Angka entropy tidak cocok riset'] } } : undefined));
  const fix = r.calls.find((c) => c.variant === 'perbaikan');
  check('B5 tahap perbaikan dijalankan', !!fix && fix.opts.phase === 'Perbaikan');
  check('B5 temuan reviewer masuk prompt perbaikan', !!fix && fix.prompt.includes('Lab 3.2 readout salah') && fix.prompt.includes('_swarm/reviews/M03.md'));
  check('B5 modul selesai dan ditandai', r.out.finished.join() === 'M03' && r.out.results[0].fixed_after_review === true);
  check('B5 tiga pemanggilan', r.calls.length === 3, String(r.calls.length));

  // B6: build parsial → lanjutan
  r = await runWf(wf, { date: DATE, codes: ['M04'] }, (c) => (c.stage === 'build' && !c.variant ? { result: { ...OK.build('M04'), status: 'parsial' } } : undefined));
  check('B6 build parsial dilanjutkan', codesOf(r.calls, 'build', 'lanjutan').join() === 'M04' && r.out.finished.join() === 'M04');

  // B7: dua gagal beruntun → berhenti
  r = await runWf(wf, { date: DATE, wave: 2, lanes: 1 }, (c) => (c.stage === 'build' ? { throw: 'usage limit' } : undefined));
  check('B7 berhenti setelah 2 modul gagal', r.out.halted === true && new Set(codesOf(r.calls, 'build')).size === 2);
  check('B7 tanpa review untuk build gagal', r.calls.every((c) => c.stage === 'build'));

  // B8: tanpa review
  r = await runWf(wf, { date: DATE, codes: ['M05'], review: false });
  check('B8 review:false tanpa tahap review', r.calls.length === 1 && r.out.finished.join() === 'M05');

  // B9: validasi args
  check('B9 tanpa date ditolak', /args\.date/.test((await runWf(wf, { wave: 1 })).error || ''));
  check('B9 tanpa pilihan modul ditolak', /Pilih modul/.test((await runWf(wf, { date: DATE })).error || ''));

  // B10: aset belum ada → dilewati
  r = await runWf(wf, { date: DATE, codes: ['M18', 'M19'] }, (c) => (c.stage === 'build' && c.code === 'M18' ? { result: { ...OK.build('M18'), status: 'aset-belum-ada', blocked_by: 'konfig-model' } } : undefined));
  check('B10 aset belum ada dilewati', r.out.blocked.join() === 'M18: aset-belum-ada' && r.out.finished.join() === 'M19');
}

console.log(`${pass} pemeriksaan lolos, ${fails.length} gagal`);
for (const f of fails) console.log('GAGAL: ' + f);
process.exit(fails.length ? 1 : 0);
