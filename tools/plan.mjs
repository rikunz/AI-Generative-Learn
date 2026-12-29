#!/usr/bin/env node
// plan.mjs — satu sumber kebenaran rencana kursus.
//
// Sumber (disunting manusia/orchestrator):
//   _swarm/curriculum/_course.json      judul kursus, bagian, gelombang, jalur belajar
//   _swarm/curriculum/MNN-<slug>.md     spesifikasi satu modul: blok ```json (meta) + isi
//   _swarm/prompts/*.md                 template prompt agent (teks setelah baris <!-- PROMPT -->)
//   tools/templates/*.workflow.tpl.js   kerangka skrip Workflow
//
// Turunan (JANGAN disunting manual; dibuat ulang oleh `sync`):
//   _swarm/modules.json  _swarm/MODULES.md  _swarm/ANCHORS.md  _swarm/OWNERSHIP.md
//   _swarm/workflows/research.workflow.js  _swarm/workflows/build.workflow.js
//   assets/data/curriculum.js (hanya dengan --assets, dipakai Fase 0)
//
// Pemakaian:
//   node tools/plan.mjs check            periksa saja (exit 1 bila ada error)
//   node tools/plan.mjs sync             periksa lalu tulis file turunan
//   node tools/plan.mjs sync --assets    juga tulis assets/data/curriculum.js
//   node tools/plan.mjs list [--wave N]  cetak daftar kode modul (JSON)

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SW = path.join(ROOT, '_swarm');
const CUR = path.join(SW, 'curriculum');
const argv = process.argv.slice(2);
const cmd = argv[0] || 'check';
const flag = (n) => argv.includes('--' + n);
const opt = (n, d) => { const i = argv.indexOf('--' + n); return i > -1 && argv[i + 1] ? argv[i + 1] : d; };

const errors = [];
const warns = [];
const err = (m) => errors.push(m);
const warn = (m) => warns.push(m);
const read = (p) => fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
const rel = (p) => path.relative(ROOT, p).replace(/\\/g, '/');

// ---------------------------------------------------------------- muat sumber
const course = JSON.parse(read(path.join(CUR, '_course.json')));
const PARTS = new Map(course.parts.map((p) => [p.id, p]));
const WAVES = new Map(course.waves.map((w) => [w.n, w]));
const REQ_SECTIONS = course.specSections.required;
const KNOWN_SECTIONS = new Set([...REQ_SECTIONS, ...course.specSections.optional]);
const KINDS = new Set(['2D', '3D', 'aset nyata', 'training live', 'kalkulator', 'simulasi']);

function parseSpec(file) {
  const name = path.basename(file);
  const raw = read(file);
  const fm = name.match(/^(M\d\d)-([a-z0-9-]+)\.md$/);
  if (!fm) { err(`${name}: nama file harus MNN-<slug>.md`); return null; }
  const h1 = raw.match(/^# (M\d\d) — (.+)$/m);
  if (!h1) { err(`${name}: baris pertama harus "# MNN — Judul"`); return null; }
  const jm = raw.match(/```json\n([\s\S]*?)\n```/);
  if (!jm) { err(`${name}: blok \`\`\`json meta tidak ditemukan`); return null; }
  let meta;
  try { meta = JSON.parse(jm[1]); } catch (e) { err(`${name}: JSON meta tidak valid: ${e.message}`); return null; }
  const body = raw.slice(jm.index + jm[0].length);
  const sections = [...body.matchAll(/^## (.+)$/gm)].map((m) => m[1].trim());
  const words = body.replace(/```[\s\S]*?```/g, ' ').split(/\s+/).filter(Boolean).length;
  const guide = /\*\*Pertanyaan pemandu\.\*\*/.test(body);
  return { name, file, code: fm[1], slug: fm[2], h1code: h1[1], h1title: h1[2].trim(), meta, body, sections, words, guide };
}

const files = fs.readdirSync(CUR).filter((f) => /^M\d\d-.*\.md$/.test(f)).sort();
const specs = files.map((f) => parseSpec(path.join(CUR, f))).filter(Boolean);
const byCode = new Map();

// ---------------------------------------------------------------- validasi per modul
const STR = ['code', 'slug', 'title', 'short', 'part', 'level', 'scope'];
const ARR = ['prereq', 'anchors', 'labs', 'terms', 'fns', 'assets', 'project', 'videos'];
for (const s of specs) {
  const m = s.meta;
  const tag = s.code;
  for (const k of STR) if (typeof m[k] !== 'string' || !m[k].trim()) err(`${tag}: meta.${k} wajib berupa string`);
  for (const k of ARR) if (!Array.isArray(m[k])) err(`${tag}: meta.${k} wajib berupa array`);
  if (!Number.isInteger(m.minutes) || m.minutes < 60 || m.minutes > 240) err(`${tag}: meta.minutes harus bilangan bulat 60–240`);
  if (!Number.isInteger(m.wave) || !WAVES.has(m.wave)) err(`${tag}: meta.wave tidak dikenal`);
  if (m.code !== s.code || s.h1code !== s.code) err(`${tag}: kode di nama file, heading, dan meta harus sama`);
  if (m.slug !== s.slug) err(`${tag}: meta.slug (${m.slug}) ≠ nama file (${s.slug})`);
  if (m.title !== s.h1title) err(`${tag}: meta.title ≠ judul heading`);
  if (!PARTS.has(m.part)) err(`${tag}: meta.part "${m.part}" tidak ada di _course.json`);
  if (byCode.has(s.code)) err(`${tag}: kode ganda`);
  byCode.set(s.code, s);
  if (!s.guide) err(`${tag}: paragraf "**Pertanyaan pemandu.**" tidak ada`);
  for (const sec of REQ_SECTIONS) if (!s.sections.includes(sec)) err(`${tag}: bagian "## ${sec}" tidak ada`);
  for (const sec of s.sections) if (!KNOWN_SECTIONS.has(sec)) warn(`${tag}: bagian tak dikenal "## ${sec}"`);
  if (s.words < 450) warn(`${tag}: spesifikasi pendek (${s.words} kata)`);
  if ((m.scope || '').length > 330) warn(`${tag}: meta.scope terlalu panjang (${m.scope.length} karakter; maks 330)`);

  // anchor
  const seenA = new Set();
  for (const a of m.anchors || []) {
    if (!/^s-[a-z0-9-]+$/.test(a)) err(`${tag}: anchor "${a}" harus berpola s-xxx`);
    if (seenA.has(a)) err(`${tag}: anchor ganda "${a}"`);
    seenA.add(a);
    if (!s.body.includes('`' + a + '`')) err(`${tag}: anchor \`${a}\` tidak muncul di isi (Outline)`);
  }
  if ((m.anchors || []).length < 4) err(`${tag}: minimal 4 anchor`);
  for (const a of ['s-latihan', 's-ringkasan', 's-kuis', 's-video', 's-ref']) if (seenA.has(a)) err(`${tag}: anchor "${a}" dicadangkan template`);

  // lab
  const seenL = new Set();
  let n3d = 0;
  for (const l of m.labs || []) {
    if (!l || typeof l.id !== 'string' || typeof l.title !== 'string' || !Array.isArray(l.kind)) { err(`${tag}: lab harus {id, title, kind[]}`); continue; }
    if (!/^lab-[a-z0-9-]+$/.test(l.id)) err(`${tag}: id lab "${l.id}" harus berpola lab-xxx`);
    if (seenL.has(l.id)) err(`${tag}: id lab ganda "${l.id}"`);
    seenL.add(l.id);
    for (const k of l.kind) if (!KINDS.has(k)) err(`${tag}: jenis lab "${k}" tidak dikenal (${[...KINDS].join(', ')})`);
    if (!l.kind.includes('2D') && !l.kind.includes('3D')) err(`${tag}: lab ${l.id} harus bertanda 2D atau 3D`);
    if (l.kind.includes('3D')) n3d++;
    if (!s.body.includes('`' + l.id + '`')) err(`${tag}: lab \`${l.id}\` tidak dijelaskan di isi`);
  }
  if ((m.labs || []).length < 4) err(`${tag}: minimal 4 lab`);
  if (n3d < 1) err(`${tag}: minimal 1 lab 3D`);
  for (const lid of [...s.body.matchAll(/`(lab-[a-z0-9-]+)`/g)].map((x) => x[1])) if (!seenL.has(lid)) err(`${tag}: isi menyebut \`${lid}\` yang tidak ada di meta.labs`);

  // prasyarat
  for (const p of m.prereq || []) {
    if (!/^M\d\d$/.test(p)) err(`${tag}: prasyarat "${p}" tidak valid`);
    else if (p >= s.code) err(`${tag}: prasyarat ${p} harus bernomor lebih kecil`);
  }
  for (const v of m.videos || []) if (!/^v-[a-z0-9-]+$/.test(v)) err(`${tag}: id video "${v}" harus berpola v-xxx`);
  for (const f of m.project || []) if (!/^project\//.test(f)) err(`${tag}: berkas proyek "${f}" harus diawali project/`);
}

// ---------------------------------------------------------------- validasi lintas modul
const codes = [...byCode.keys()].sort();
codes.forEach((c, i) => { if (c !== 'M' + String(i).padStart(2, '0')) err(`urutan kode berlubang di sekitar ${c} (seharusnya M${String(i).padStart(2, '0')})`); });
for (const s of specs) {
  for (const p of s.meta.prereq || []) {
    const q = byCode.get(p);
    if (!q) err(`${s.code}: prasyarat ${p} tidak ada`);
    else if (q.meta.wave > s.meta.wave) err(`${s.code}: prasyarat ${p} ada di gelombang lebih akhir`);
  }
}
const own = (key, label, norm = (x) => x.toLowerCase()) => {
  const map = new Map();
  for (const s of specs) for (const t of s.meta[key] || []) {
    const k = norm(t);
    if (map.has(k)) (label === 'istilah' ? err : warn)(`${label} "${t}" dimiliki ${map.get(k).code} dan ${s.code}`);
    else map.set(k, { code: s.code, name: t });
  }
  return map;
};
const termOwner = own('terms', 'istilah');
const fnOwner = own('fns', 'kartu fungsi', (x) => x);
const projOwner = own('project', 'berkas proyek', (x) => x);
const videoOwner = own('videos', 'video', (x) => x);

const trackList = (t) => (t.modules === '*' ? codes : t.modules);
for (const t of course.tracks) {
  const set = new Set(trackList(t));
  for (const c of set) {
    if (!byCode.has(c)) { err(`jalur ${t.id}: modul ${c} tidak ada`); continue; }
    const miss = (byCode.get(c).meta.prereq || []).filter((p) => !set.has(p));
    if (miss.length && t.id === 'inti') warn(`jalur inti: ${c} butuh ${miss.join(', ')} yang tidak ada di jalur`);
  }
}
const waveCount = new Map();
for (const s of specs) waveCount.set(s.meta.wave, (waveCount.get(s.meta.wave) || 0) + 1);
for (const w of course.waves) if (!waveCount.get(w.n)) warn(`gelombang ${w.n} belum punya modul`);
// gelombang harus berupa rentang kode yang bersambung (supaya "2 jalur berurutan" masuk akal)
{ let last = 0; for (const c of codes) { const w = byCode.get(c).meta.wave; if (w < last) err(`${c}: gelombang ${w} muncul setelah gelombang ${last}; gelombang harus naik mengikuti nomor modul`); last = Math.max(last, w); } }

// ---------------------------------------------------------------- bentuk manifest
const modules = codes.map((c) => {
  const s = byCode.get(c);
  const m = s.meta;
  const id = c.toLowerCase();
  return {
    code: c, id, slug: m.slug, folder: `${id}-${m.slug}`, title: m.title, short: m.short, part: m.part, level: m.level,
    minutes: m.minutes, prereq: m.prereq, wave: m.wave, scope: m.scope,
    spec: rel(s.file), research: `research/R${c.slice(1)}-${m.slug}.md`, sidecar: `research/data/R${c.slice(1)}-${m.slug}.json`,
    anchors: m.anchors, labs: m.labs, terms: m.terms, fns: m.fns, assets: m.assets, project: m.project, videos: m.videos,
  };
});
const manifest = {
  _note: 'TURUNAN: dibuat oleh `node tools/plan.mjs sync` dari _swarm/curriculum/. Jangan disunting manual.',
  course: course.course, parts: course.parts, waves: course.waves,
  tracks: course.tracks.map((t) => ({ ...t, modules: trackList(t) })),
  modules,
};

// ---------------------------------------------------------------- laporan
const totalMin = modules.reduce((a, m) => a + m.minutes, 0);
const totalLabs = modules.reduce((a, m) => a + m.labs.length, 0);
const total3d = modules.reduce((a, m) => a + m.labs.filter((l) => l.kind.includes('3D')).length, 0);
const summary = `${modules.length} modul · ${Math.round(totalMin / 60)} jam · ${totalLabs} lab (${total3d} lab 3D) · ${termOwner.size} istilah · ${fnOwner.size} kartu fungsi · ${projOwner.size} berkas proyek · ${videoOwner.size} kandidat video`;

if (cmd === 'list') {
  const w = opt('wave', null);
  console.log(JSON.stringify(modules.filter((m) => !w || m.wave === +w).map((m) => m.code)));
  process.exit(errors.length ? 1 : 0);
}

for (const w of warns) console.log('peringatan: ' + w);
for (const e of errors) console.log('ERROR: ' + e);
console.log(`\n${summary}\n${errors.length} error, ${warns.length} peringatan`);
if (errors.length) process.exit(1);
if (cmd !== 'sync') process.exit(0);

// ---------------------------------------------------------------- tulis turunan
const HEAD = '<!-- TURUNAN: dibuat oleh `node tools/plan.mjs sync`. Jangan disunting manual; ubah _swarm/curriculum/ lalu jalankan sync. -->\n\n';
const write = (p, text) => { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, text.replace(/\n/g, '\n'), 'utf8'); console.log('tulis ' + rel(p)); };
const title = (c) => byCode.get(c).meta.short;

write(path.join(SW, 'modules.json'), JSON.stringify(manifest, null, 1) + '\n');

// MODULES.md
{
  let t = `# Daftar modul — ${course.course.title}\n\n${HEAD}${summary}.\n\nSpesifikasi lengkap tiap modul ada di \`_swarm/curriculum/MNN-<slug>.md\`. Kolom "Cakupan" adalah ringkasan satu kalimat untuk mengetahui batas modul tetangga.\n`;
  for (const p of course.parts) {
    const ms = modules.filter((m) => m.part === p.id);
    if (!ms.length) continue;
    t += `\n## Bagian ${p.n} — ${p.title}\n\n| Kode | Modul | Gel. | Menit | Prasyarat | Lab (3D) | Cakupan |\n|---|---|---|---|---|---|---|\n`;
    for (const m of ms) t += `| ${m.code} | **${m.title}**<br>\`modules/${m.folder}/\` | ${m.wave} | ${m.minutes} | ${m.prereq.join(', ') || '—'} | ${m.labs.length} (${m.labs.filter((l) => l.kind.includes('3D')).length}) | ${m.scope} |\n`;
  }
  t += `\n## Gelombang\n\n| Gel. | Nama | Modul | Jumlah | Catatan |\n|---|---|---|---|---|\n`;
  for (const w of course.waves) { const ms = modules.filter((m) => m.wave === w.n); t += `| ${w.n} | ${w.title} | ${ms.length ? ms[0].code + '–' + ms[ms.length - 1].code : '—'} | ${ms.length} | ${w.note} |\n`; }
  t += `\n## Jalur belajar\n\n`;
  for (const tr of manifest.tracks) t += `- **${tr.title}** (${tr.modules.length} modul): ${tr.desc} ${tr.id === 'full' ? '' : '\\\n  ' + tr.modules.join(', ')}\n`;
  write(path.join(SW, 'MODULES.md'), t);
}

// ANCHORS.md
{
  let t = `# Anchor tetap antar-modul\n\n${HEAD}Id di bawah ini **wajib ada** di halaman modul pemiliknya: anchor sebagai \`id\` pada \`section.sec\` (atau pada \`h3\`/\`figure\` di dalamnya bila bagiannya digabung), lab sebagai \`id\` pada \`div.lab\`. Modul lain boleh menautkannya sejak awal, meskipun halamannya belum dibangun. Builder boleh menambah bagian lain dengan id bebas.\n\nFormat tautan: \`../<folder>/index.html#<id>\`\n\n| Modul | Folder | Anchor wajib | Lab wajib |\n|---|---|---|---|\n`;
  for (const m of modules) t += `| ${m.code} | ${m.folder} | ${m.anchors.map((a) => '`' + a + '`').join(' ')} | ${m.labs.map((l) => '`' + l.id + '`').join(' ')} |\n`;
  write(path.join(SW, 'ANCHORS.md'), t);
}

// OWNERSHIP.md
{
  const sortId = (a, b) => a.name.localeCompare(b.name, 'id');
  let t = `# Kepemilikan — satu fakta, satu tempat\n\n${HEAD}Setiap istilah glosarium, kartu fungsi, berkas proyek, dan video penjelasan punya **tepat satu modul pemilik**. Modul lain merujuknya (\`data-g\`, tautan, atau menyalin signature persis), tidak mendefinisikan ulang.\n\n## Istilah glosarium (${termOwner.size})\n\n| Istilah | Pemilik |\n|---|---|\n`;
  for (const v of [...termOwner.values()].sort(sortId)) t += `| ${v.name} | ${v.code} ${title(v.code)} |\n`;
  t += `\n## Kartu fungsi (${fnOwner.size})\n\nModul lain yang memakai fungsi yang sama menyalin \`sig\` dari kartu pemilik.\n\n| Fungsi / kelas / perintah | Pemilik |\n|---|---|\n`;
  for (const v of [...fnOwner.values()].sort(sortId)) t += `| \`${v.name}\` | ${v.code} |\n`;
  t += `\n## Berkas proyek benang merah (${projOwner.size})\n\n| Berkas | Pemilik |\n|---|---|\n`;
  for (const v of [...projOwner.values()].sort(sortId)) t += `| \`${v.name}\` | ${v.code} ${title(v.code)} |\n`;
  t += `\n## Aset publik bersama → modul pemakai\n\n| Aset (\`assets/models/\`) | Dipakai oleh |\n|---|---|\n`;
  const assetUse = new Map();
  for (const m of modules) for (const a of m.assets) assetUse.set(a, [...(assetUse.get(a) || []), m.code]);
  for (const [a, us] of [...assetUse.entries()].sort()) t += `| \`${a}\` | ${us.join(', ')} |\n`;
  t += `\n## Kandidat video penjelasan (${videoOwner.size})\n\n| Id | Pemilik |\n|---|---|\n`;
  for (const v of [...videoOwner.values()].sort(sortId)) t += `| \`${v.name}\` | ${v.code} ${title(v.code)} |\n`;
  write(path.join(SW, 'OWNERSHIP.md'), t);
}

// workflows
{
  const tplDir = path.join(ROOT, 'tools', 'templates');
  const promptOf = (name) => {
    const p = path.join(SW, 'prompts', name + '.md');
    if (!fs.existsSync(p)) return null;
    const raw = read(p);
    const i = raw.indexOf('<!-- PROMPT -->');
    if (i < 0) { console.log(`peringatan: ${rel(p)} tanpa penanda <!-- PROMPT -->`); return null; }
    return raw.slice(i + '<!-- PROMPT -->'.length).trim();
  };
  const slim = modules.map((m) => ({ code: m.code, id: m.id, folder: m.folder, title: m.title, wave: m.wave, part: m.part, spec: m.spec, research: m.research, sidecar: m.sidecar }));
  for (const [tpl, out, names] of [['research.workflow.tpl.js', 'research.workflow.js', ['research', 'verify']], ['build.workflow.tpl.js', 'build.workflow.js', ['builder', 'review']]]) {
    const tp = path.join(tplDir, tpl);
    if (!fs.existsSync(tp)) { console.log(`lewati ${out}: ${rel(tp)} belum ada`); continue; }
    const prompts = {};
    let ok = true;
    for (const n of names) { prompts[n] = promptOf(n); if (!prompts[n]) ok = false; }
    if (!ok) { console.log(`lewati ${out}: template prompt belum lengkap`); continue; }
    let js = read(tp);
    for (const [mark, val] of [['/*__MODULES__*/[]', JSON.stringify(slim, null, 1)], ['/*__PROMPTS__*/{}', JSON.stringify(prompts, null, 1)], ['/*__ROOT__*/""', JSON.stringify(course.course.root)], ['/*__COURSE__*/""', JSON.stringify(course.course.title)]]) {
      if (!js.includes(mark)) { console.log(`peringatan: ${tpl} tanpa penanda ${mark}`); continue; }
      js = js.split(mark).join(val);
    }
    js = js.replace('// @generated-note', `// TURUNAN: dibuat oleh \`node tools/plan.mjs sync\` dari tools/templates/${tpl} + _swarm/prompts/. Jangan disunting manual.`);
    write(path.join(SW, 'workflows', out), js);
  }
}

// curriculum.js (Fase 0)
if (flag('assets')) {
  const q = (s) => "'" + String(s).replace(/\\/g, '\\\\').replace(/'/g, "\\'") + "'";
  let t = `/* Registry kurikulum — TURUNAN dari _swarm/curriculum/ (node tools/plan.mjs sync --assets). Jangan disunting manual.\n   \`id\` modul dipakai sebagai kunci progres di localStorage. */\nwindow.VAI_CURRICULUM = {\n  course: { title: ${q(course.course.title)}, subtitle: ${q(course.course.subtitle)}, version: ${q(course.course.version)} },\n  parts: [\n`;
  for (const p of course.parts) t += `    { id: ${q(p.id)}, n: ${q(p.n)}, title: ${q(p.title)} },\n`;
  t += `  ],\n  tracks: [\n`;
  for (const tr of manifest.tracks) t += `    { id: ${q(tr.id)}, title: ${q(tr.title)}, desc: ${q(tr.desc)}, modules: [${tr.modules.map((c) => q(c.toLowerCase())).join(',')}] },\n`;
  t += `  ],\n  modules: [\n`;
  for (const m of modules) t += `    { id: ${q(m.id)}, code: ${q(m.code)}, part: ${q(m.part)}, folder: ${q(m.folder)}, title: ${q(m.title)}, short: ${q(m.short)}, level: ${q(m.level)}, minutes: ${m.minutes}, prereq: [${m.prereq.map((c) => q(c.toLowerCase())).join(', ')}] },\n`;
  t += `  ],\n};\n`;
  write(path.join(ROOT, 'assets', 'data', 'curriculum.js'), t);
}
console.log('selesai.');
