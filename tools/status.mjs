#!/usr/bin/env node
// status.mjs — status kerja dihitung dari ARTEFAK di disk, bukan dari ingatan.
//
//   node tools/status.mjs                    tabel ringkas di terminal
//   node tools/status.mjs --wave 2           satu gelombang
//   node tools/status.mjs --write            tulis ulang _swarm/STATUS.md
//   node tools/status.mjs --pending research --wave 1     cetak JSON daftar kode yang risetnya belum final
//   node tools/status.mjs --pending build --wave 1        cetak JSON daftar kode yang riset final tetapi belum lolos build
//
// Arti tanda:  ✅ selesai · 🟡 parsial · ❌ belum · — tidak berlaku

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { lintResearch } from './lint-research.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const flag = (n) => argv.includes('--' + n);
const opt = (n, d) => { const i = argv.indexOf('--' + n); return i > -1 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : d; };
const P = (...a) => path.join(ROOT, ...a);
const exists = (...a) => fs.existsSync(P(...a));
const read = (p) => fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, '');

const manifestPath = P('_swarm', 'modules.json');
if (!fs.existsSync(manifestPath)) { console.error('_swarm/modules.json belum ada: jalankan `node tools/plan.mjs sync`'); process.exit(2); }
const manifest = JSON.parse(read(manifestPath));
const wave = opt('wave', null);
const modules = manifest.modules.filter((m) => !wave || m.wave === +wave);

function researchState(m) {
  if (!exists(m.research)) return { mark: '❌', note: '', final: false };
  const r = lintResearch(P(m.research));
  const verified = /^### Log verifikasi/m.test(read(P(m.research)));
  const kata = `${(r.words / 1000).toFixed(1).replace('.', ',')}k kata`;
  if (r.ok && r.status === 'final') return { mark: '✅', note: `${kata}${verified ? ', terverifikasi' : ', belum diverifikasi'}`, final: true, verified };
  return { mark: '🟡', note: `${kata}, ${r.errors.length} error lint${r.status === 'final' ? ' (header final)' : ''}`, final: false };
}

function buildState(m) {
  const dir = ['modules', m.folder];
  const files = ['index.html', 'data.js', 'labs.js'].filter((f) => exists(...dir, f));
  if (!files.length) return { mark: '❌', note: '' };
  if (files.length < 3) return { mark: '🟡', note: `${files.length}/3 berkas` };
  const kb = Math.round(fs.statSync(P(...dir, 'index.html')).size / 1024);
  return { mark: '✅', note: `index ${kb} kB` };
}

function reviewState(m) {
  const p = P('_swarm', 'reviews', m.code + '.md');
  if (!fs.existsSync(p)) return { mark: '❌', note: '' };
  const t = read(p);
  const v = (t.match(/perlu-perbaikan|lolos-dengan-perbaikan|lolos/) || [''])[0];
  return { mark: v === 'perlu-perbaikan' ? '🟡' : v ? '✅' : '🟡', note: v || 'tanpa putusan' };
}

function qaState(m) {
  const p = P('.work', 'qa', 'reports', `modules__${m.folder}.json`);
  if (!fs.existsSync(p)) return { mark: '❌', note: '' };
  try {
    const j = JSON.parse(read(p));
    const n = (k) => (Array.isArray(j[k]) ? j[k].length : typeof j[k] === 'number' ? j[k] : 0);
    const bad = n('errors') + n('warnings') + n('katexErrors') + n('localRequestFailures') + n('blank2dCanvases') + (j.horizontalOverflow ? 1 : 0);
    return { mark: bad ? '🟡' : '✅', note: bad ? `${bad} temuan` : 'bersih' };
  } catch { return { mark: '🟡', note: 'laporan tidak terbaca' }; }
}

const rows = modules.map((m) => ({ m, research: researchState(m), build: buildState(m), review: reviewState(m), qa: qaState(m) }));

// ---- mode daftar tertunda
const pend = opt('pending', null);
if (pend) {
  const list = pend === 'research' ? rows.filter((r) => !r.research.final)
    : pend === 'build' ? rows.filter((r) => r.research.final && !(r.build.mark === '✅' && r.qa.mark === '✅'))
    : null;
  if (!list) { console.error('--pending harus "research" atau "build"'); process.exit(2); }
  console.log(JSON.stringify(list.map((r) => r.m.code)));
  process.exit(0);
}

// ---- fondasi
const foundation = [
  ['0A', 'Venv verifikasi', exists('.work', 'venv', 'Scripts', 'python.exe') || exists('.work', 'venv', 'bin', 'python')],
  ['0A', 'Daftar paket dipin (tools/requirements-venv.txt)', exists('tools', 'requirements-venv.txt')],
  ['0A', 'Tool riset (fetch-text, yt-verify, lint-research)', ['fetch-text.mjs', 'yt-verify.mjs', 'lint-research.mjs'].every((f) => exists('tools', f))],
  ['0A', 'Skrip workflow dibangkitkan', exists('_swarm', 'workflows', 'research.workflow.js') && exists('_swarm', 'workflows', 'build.workflow.js')],
  ['0B', 'Design system dan runtime (course.css, course.js)', exists('assets', 'css', 'course.css') && exists('assets', 'js', 'core', 'course.js')],
  ['0B', 'Library lab adaptasi (plot2d, viz3d, nn)', ['plot2d.js', 'viz3d.js', 'nn.js'].every((f) => exists('assets', 'js', 'lib', f))],
  ['0B', 'Library lab baru (txt, lm, vec, sim)', ['txt.js', 'lm.js', 'vec.js', 'sim.js'].every((f) => exists('assets', 'js', 'lib', f))],
  ['0B', 'Aset inti stories260k + NOTICE', exists('assets', 'models', 'stories260k.js') && exists('assets', 'models', 'stories260k.NOTICE.md')],
  ['0B', 'Registry kurikulum (assets/data/curriculum.js)', exists('assets', 'data', 'curriculum.js')],
  ['0B', 'Template modul', exists('_swarm', 'templates', 'module-template', 'index.html')],
  ['0B', 'Tool QA (check-page, probe, build-index)', ['check-page.mjs', 'probe.mjs', 'build-index.mjs'].every((f) => exists('tools', f))],
  ['0B', 'Kerangka project/ (bahasa_mini.py, rng.py)', exists('project', 'llm_mini', 'bahasa_mini.py') && exists('project', 'llm_mini', 'rng.py')],
  ['0B', 'AUTHORING-GUIDE §6–§7 terisi', exists('_swarm', 'AUTHORING-GUIDE.md') && !/_Diisi setelah Fase 0B/.test(read(P('_swarm', 'AUTHORING-GUIDE.md')))],
];

const count = (k, mark = '✅') => rows.filter((r) => r[k].mark === mark).length;
const summary = `Riset final ${count('research')}/${rows.length} · Build ${count('build')}/${rows.length} · Review ${count('review')}/${rows.length} · QA ${count('qa')}/${rows.length}`;

if (flag('write')) {
  const cell = (s) => (s.note ? `${s.mark} ${s.note}` : s.mark);
  let t = `# STATUS — Generative AI Engineering\n\n<!-- TURUNAN: dibuat oleh \`node tools/status.mjs --write\` dari artefak di disk. Jangan disunting manual. Catatan dan kejadian ditulis di _swarm/LOG.md. -->\n\n${summary}.\n\nArti tanda: ✅ selesai · 🟡 parsial · ❌ belum.\n\n## Fondasi (Fase 0)\n\n| Tahap | Butir | Status |\n|---|---|---|\n`;
  for (const [stage, name, ok] of foundation) t += `| ${stage} | ${name} | ${ok ? '✅' : '❌'} |\n`;
  for (const w of manifest.waves) {
    const rs = rows.filter((r) => r.m.wave === w.n);
    if (!rs.length) continue;
    t += `\n## Gelombang ${w.n} — ${w.title}\n\n| Modul | Folder | Riset | Build | Review | QA |\n|---|---|---|---|---|---|\n`;
    for (const r of rs) t += `| ${r.m.code} | ${r.m.folder} | ${cell(r.research)} | ${cell(r.build)} | ${cell(r.review)} | ${cell(r.qa)} |\n`;
  }
  fs.writeFileSync(P('_swarm', 'STATUS.md'), t, 'utf8');
  console.log('tulis _swarm/STATUS.md');
}

console.log(summary);
console.log('Fondasi: ' + foundation.map(([s, n, ok]) => `${ok ? '✅' : '❌'} ${s} ${n}`).join('\n         '));
for (const r of rows) console.log(`${r.m.code}  gel.${r.m.wave}  riset ${r.research.mark}  build ${r.build.mark}  review ${r.review.mark}  QA ${r.qa.mark}   ${r.m.short}${r.research.note ? '  (' + r.research.note + ')' : ''}`);
