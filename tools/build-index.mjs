#!/usr/bin/env node
/* build-index.mjs — bangun indeks lintas modul dari modules/<folder>/{data.js,index.html}.

   Output (di assets/data/, dimuat via <script> biasa → aman untuk file://):
     glossary-all.js → window.VAI_GLOSSARY_ALL = [{term, def, mod, aka, also}]
     search-index.js → window.VAI_SEARCH       = [{t, s, h, x}]   (h relatif ke root proyek)
     fns-all.js      → window.VAI_FNS_ALL      = [{...fn, mod, onPage}]
     refs-all.js     → window.VAI_REFS_ALL     = {videos:[...], refs:[...]}
     stats.js        → window.VAI_STATS         = {modules:{mNN:{words, secs:[[id,judul,noDone?]], labs:[[id,judul,tags]], ...}}, totals:{...}}
                       (untuk hub index.html: jumlah bagian/lab per modul tanpa memuat fns-all/refs-all)

   Pemakaian:
     node tools/build-index.mjs           tulis semua file + cetak laporan
     node tools/build-index.mjs --check   laporan saja (tidak menulis)
     node tools/build-index.mjs --json    laporan sebagai JSON

   Aturan prioritas glosarium: definisi dari modul PALING AWAL (urutan kurikulum) menang;
   modul lain yang mendefinisikan istilah sama dicatat di `also` dan dilaporkan sebagai duplikat.
   Di halaman modul, definisi lokal modul itu sendiri tetap menang (course.js). */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ARGS = new Set(process.argv.slice(2));
const CHECK = ARGS.has('--check');
const JSON_OUT = ARGS.has('--json');
const rel = (...p) => path.join(ROOT, ...p);

const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, ''); // sama dengan course.js
const gkey = (s) => String(s).toLowerCase().trim().replace(/\s+/g, ' ');                       // sama dengan course.js
const decode = (s) => s
  .replace(/&nbsp;/g, ' ').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"')
  .replace(/&#39;|&apos;/g, "'").replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(+n))
  .replace(/&#x([0-9a-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16))).replace(/&amp;/g, '&');
const strip = (html) => decode(String(html || '')
  .replace(/<!--[\s\S]*?-->/g, ' ')
  .replace(/<(script|style|svg)\b[\s\S]*?<\/\1>/gi, ' ')
  .replace(/<[^>]+>/g, ' '))
  .replace(/\\[()[\]]/g, '').replace(/\$\$/g, '')
  .replace(/\s+/g, ' ').replace(/\s+([,.;:!?)\]}%])/g, '$1').replace(/([(\[{])\s+/g, '$1').trim();
const clip = (s, n = 220) => (s.length > n ? s.slice(0, n).replace(/\s+\S*$/, '') + '…' : s);
const attrs = (tag) => { const o = {}; tag.replace(/([\w:-]+)(?:\s*=\s*"([^"]*)"|\s*=\s*'([^']*)')?/g, (_, k, a, b) => { o[k.toLowerCase()] = a ?? b ?? ''; return ''; }); return o; };
const hasClass = (a, c) => (' ' + (a.class || '') + ' ').includes(' ' + c + ' ');

function runScript(file, ctx) {
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(file, 'utf8'), ctx, { filename: file, timeout: 3000 });
  return ctx;
}

function loadCurriculum() {
  return runScript(rel('assets/data/curriculum.js'), { window: {} }).window.VAI_CURRICULUM;
}

function loadModuleData(file) {
  const got = {};
  const noop = () => {};
  // Proxy: data.js hanya boleh memanggil VAI.registerModule; properti lain → no-op agar tidak crash.
  const VAI = new Proxy({ registerModule: (id, d) => { got[id] = Object.assign(got[id] || {}, d); } }, { get: (t, k) => (k in t ? t[k] : noop) }); // gabung seperti course.js: data.js boleh memanggil registerModule lebih dari sekali (mis. blok sidecar)
  const ctx = { VAI, console };
  ctx.window = ctx; ctx.self = ctx; ctx.globalThis = ctx;
  runScript(file, ctx);
  return got;
}

function parsePage(html) {
  const main = (html.match(/<main\b[\s\S]*?<\/main>/i) || [html])[0];
  const out = { sections: [], labs: [], fnRefs: new Set(), fnRefAll: false, words: 0 };
  out.words = strip(main.replace(/<div class="code"[\s\S]*?<\/div>/gi, ' ')).split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length;

  // sections: potong main per <section class="sec">
  const secTags = [...main.matchAll(/<section\b([^>]*)>/gi)].map((m) => ({ idx: m.index, end: m.index + m[0].length, a: attrs(m[1]) })).filter((s) => hasClass(s.a, 'sec') && s.a.id);
  secTags.forEach((s, i) => {
    const chunk = main.slice(s.end, i + 1 < secTags.length ? secTags[i + 1].idx : main.length);
    const h2 = chunk.match(/<h2\b[^>]*>([\s\S]*?)<\/h2>/i);
    const title = s.a['data-title'] ? decode(s.a['data-title']) : (h2 ? strip(h2[1]) : s.a.id); // data-title mentah bisa berisi &amp; (QA integrasi)
    const p = chunk.match(/<p\b[^>]*>([\s\S]*?)<\/p>/i);
    const h3s = [...chunk.matchAll(/<h3\b[^>]*>([\s\S]*?)<\/h3>/gi)].map((m) => strip(m[1].replace(/<small\b[\s\S]*?<\/small>/gi, ''))).filter(Boolean);
    out.sections.push({ id: s.a.id, title, noDone: 'data-no-done' in s.a, x: clip([p ? strip(p[1]) : '', h3s.length ? 'Subbagian: ' + h3s.join(' · ') : ''].filter(Boolean).join(' — '), 320) });
  });

  // labs
  for (const m of main.matchAll(/<div\b([^>]*)>/gi)) {
    const a = attrs(m[1]);
    if (!hasClass(a, 'lab') || !a.id) continue;
    const rest = main.slice(m.index, m.index + 4000);
    const t = rest.match(/class="lab-title"[^>]*>([\s\S]*?)<\/h3>/i);
    out.labs.push({ id: a.id, title: t ? strip(t[1]) : a.id, tags: a['data-tags'] || '' });
  }

  // fn-ref blocks (kartu fungsi yang benar-benar dirender di halaman)
  for (const m of main.matchAll(/data-fns="([^"]*)"/gi)) {
    if (m[1].trim() === '*') out.fnRefAll = true;
    else m[1].split(',').map((s) => s.trim()).filter(Boolean).forEach((id) => out.fnRefs.add(id));
  }
  return out;
}

const normGlossary = (g) => (Array.isArray(g) ? g : Object.entries(g || {}).map(([term, def]) => ({ term, def })));

/* ------------------------------------------------------------------ */
const C = loadCurriculum();
const report = { modules: [], warnings: [] };
const glossary = new Map();
const search = [];
const fnsAll = [];
const fnSeen = new Map();
const videos = [];
const refsByKey = new Map();
const statsMods = {};

for (const m of C.modules) {
  const dir = rel('modules', m.folder);
  const href = `modules/${m.folder}/index.html`;
  const row = { code: m.code, folder: m.folder, built: false };
  report.modules.push(row);
  const dataFile = path.join(dir, 'data.js');
  const pageFile = path.join(dir, 'index.html');
  if (!fs.existsSync(pageFile) || !fs.existsSync(dataFile)) continue;
  row.built = true;

  let data = {};
  try {
    const got = loadModuleData(dataFile);
    data = got[m.id] || {};
    const ids = Object.keys(got);
    if (!got[m.id]) report.warnings.push(`${m.code}: data.js tidak memanggil registerModule('${m.id}', …) (ditemukan: ${ids.join(', ') || '—'})`);
  } catch (e) {
    report.warnings.push(`${m.code}: data.js gagal dieksekusi — ${e.message}`);
  }
  const page = parsePage(fs.readFileSync(pageFile, 'utf8'));

  // --- search: bagian & lab
  page.sections.filter((s) => !s.noDone).forEach((s) => search.push({ t: `${m.code} · ${s.title}`, s: `Bagian · ${m.code} ${m.short}`, h: `${href}#${s.id}`, x: s.x }));
  page.labs.forEach((l) => search.push({ t: `Lab: ${l.title}`, s: `Lab · ${m.code}${l.tags ? ' · ' + l.tags : ''}`, h: `${href}#${l.id}`, x: '' }));

  // --- glosarium
  const g = normGlossary(data.glossary);
  g.forEach((e) => {
    if (!e || !e.term) return;
    const k = gkey(e.term);
    if (!glossary.has(k)) glossary.set(k, { term: e.term, def: e.def, mod: m.id, aka: e.aka || [], also: [] });
    else { const prev = glossary.get(k); prev.also.push(m.id); report.warnings.push(`Glosarium duplikat: "${e.term}" di ${m.code} (sudah didefinisikan di ${C.modules.find((x) => x.id === prev.mod).code})`); }
  });

  // --- fungsi
  const fns = data.fns || [];
  const notOnPage = [];
  fns.forEach((f) => {
    if (!f || !f.id) return;
    const onPage = page.fnRefAll || page.fnRefs.has(f.id);
    if (!onPage) notOnPage.push(f.id);
    if (fnSeen.has(f.id)) report.warnings.push(`Fungsi duplikat id "${f.id}" di ${m.code} (juga di ${fnSeen.get(f.id)})`); else fnSeen.set(f.id, m.code);
    fnsAll.push(Object.assign({}, f, { mod: m.id, onPage }));
    search.push({ t: f.name || f.id, s: `Fungsi · ${m.code}${f.lib ? ' · ' + f.lib : ''}`, h: onPage ? `${href}#fn-${slug(f.id)}` : href, x: clip(strip(f.what), 200) });
  });
  if (notOnPage.length) report.warnings.push(`${m.code}: ${notOnPage.length} fungsi terdaftar tapi tidak dirender di blok .fn-ref mana pun: ${notOnPage.join(', ')}`);

  // --- video & referensi
  (data.videos || []).forEach((v) => videos.push(Object.assign({}, v, { mod: m.id })));
  (data.refs || []).forEach((r) => {
    const k = (r.url || r.title || '').toLowerCase().replace(/\/+$/, '');
    if (!k) return;
    if (refsByKey.has(k)) refsByKey.get(k).mods.push(m.id);
    else refsByKey.set(k, Object.assign({}, r, { mods: [m.id] }));
  });

  Object.assign(row, {
    words: page.words,
    sections: page.sections.filter((s) => !s.noDone).length,
    labs: page.labs.length,
    labs3d: page.labs.filter((l) => /\b3D\b/i.test(l.tags)).length,
    glossary: g.length,
    fns: fns.length,
    fnsNotOnPage: notOnPage.length,
    quiz: (data.quiz || []).length,
    videos: (data.videos || []).length,
    refs: (data.refs || []).length,
  });
  statsMods[m.id] = {
    words: page.words,
    secs: page.sections.map((s) => (s.noDone ? [s.id, s.title, 1] : [s.id, s.title])), // urutan halaman; [2]=1 → data-no-done (kuis, glosarium, …) — nomor §N.k = indeks k di sini
    labs: page.labs.map((l) => [l.id, l.title, l.tags]),
    glossary: g.length, fns: fns.length, quiz: (data.quiz || []).length,
    videos: (data.videos || []).length, refs: (data.refs || []).length,
  };
}

// duplikat video lintas modul (boleh, tapi dilaporkan)
const vcount = new Map();
videos.forEach((v) => vcount.set(v.id, (vcount.get(v.id) || []).concat(v.mod)));
vcount.forEach((mods, id) => { if (mods.length > 1) report.warnings.push(`Video ${id} dipakai di ${mods.length} modul: ${mods.join(', ')}`); });

const glossaryAll = [...glossary.values()].sort((a, b) => a.term.localeCompare(b.term, 'id'));
const refsAll = { videos, refs: [...refsByKey.values()] };
const sm = Object.values(statsMods);
const stats = { modules: statsMods, totals: {
  built: sm.length, of: C.modules.length,
  words: sm.reduce((a, r) => a + r.words, 0),
  sections: sm.reduce((a, r) => a + r.secs.filter((x) => !x[2]).length, 0),
  labs: sm.reduce((a, r) => a + r.labs.length, 0),
  labs3d: sm.reduce((a, r) => a + r.labs.filter((l) => /\b3D\b/i.test(l[2])).length, 0),
  quiz: sm.reduce((a, r) => a + r.quiz, 0),
  glossary: glossaryAll.length,
  fns: fnSeen.size,
  videos: new Set(videos.map((v) => v.id)).size,
  refs: refsAll.refs.length,
} };

/* ------------------------------------------------------------------ */
const banner = (what) => `/* AUTO-GENERATED oleh tools/build-index.mjs — JANGAN diedit manual.\n   ${what}\n   Jalankan ulang: node tools/build-index.mjs */\n`;
const outputs = [
  ['assets/data/glossary-all.js', banner('Glosarium gabungan semua modul (definisi modul paling awal menang).') + 'window.VAI_GLOSSARY_ALL = ' + JSON.stringify(glossaryAll, null, 1) + ';\n'],
  ['assets/data/search-index.js', banner('Indeks pencarian lintas modul: bagian, lab, fungsi. h relatif ke root proyek. VAI_BUILT = modul yang sudah dibangun (sidebar menandai sisanya "segera").') + 'window.VAI_SEARCH = ' + JSON.stringify(search, null, 1) + ';\nwindow.VAI_BUILT = ' + JSON.stringify(C.modules.filter((m) => statsMods[m.id]).map((m) => m.id)) + ';\n'],
  ['assets/data/fns-all.js', banner('Semua kartu fungsi dari semua modul (untuk pages/indeks-fungsi.html).') + 'window.VAI_FNS_ALL = ' + JSON.stringify(fnsAll, null, 1) + ';\n'],
  ['assets/data/refs-all.js', banner('Semua video & referensi dari semua modul (untuk pages/sumber-belajar.html).') + 'window.VAI_REFS_ALL = ' + JSON.stringify(refsAll, null, 1) + ';\n'],
  ['assets/data/stats.js', banner('Statistik per modul (bagian, lab, jumlah istilah/fungsi/kuis/video/ref) untuk hub index.html.') + 'window.VAI_STATS = ' + JSON.stringify(stats) + ';\n'],
];
if (!CHECK) outputs.forEach(([f, s]) => fs.writeFileSync(rel(f), s, 'utf8'));

report.totals = { built: report.modules.filter((r) => r.built).length, of: C.modules.length, glossary: glossaryAll.length, search: search.length, fns: fnsAll.length, videos: videos.length, refs: refsAll.refs.length, written: !CHECK };

if (JSON_OUT) { console.log(JSON.stringify(report, null, 2)); process.exit(0); }
const pad = (s, n) => String(s ?? '').padEnd(n);
console.log(pad('Modul', 6) + pad('Kata', 7) + pad('Sec', 5) + pad('Lab', 5) + pad('3D', 4) + pad('Glos', 6) + pad('Fn', 5) + pad('!Fn', 5) + pad('Kuis', 6) + pad('Vid', 5) + 'Ref');
report.modules.forEach((r) => console.log(r.built
  ? pad(r.code, 6) + pad(r.words, 7) + pad(r.sections, 5) + pad(r.labs, 5) + pad(r.labs3d, 4) + pad(r.glossary, 6) + pad(r.fns, 5) + pad(r.fnsNotOnPage, 5) + pad(r.quiz, 6) + pad(r.videos, 5) + r.refs
  : pad(r.code, 6) + '— belum dibangun'));
console.log(`\nTotal: ${report.totals.built}/${report.totals.of} modul · ${report.totals.glossary} istilah · ${report.totals.search} entri cari · ${report.totals.fns} fungsi · ${report.totals.videos} video · ${report.totals.refs} referensi unik` + (CHECK ? ' · (--check: tidak menulis file)' : ' · file ditulis ke assets/data/'));
if (report.warnings.length) { console.log(`\nPeringatan (${report.warnings.length}):`); report.warnings.forEach((w) => console.log(' - ' + w)); }
