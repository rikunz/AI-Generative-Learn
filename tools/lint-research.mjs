#!/usr/bin/env node
// lint-research.mjs — memeriksa satu catatan riset terhadap template dan spesifikasi modulnya.
// Dipakai agent riset (periksa sendiri), agent verifikasi, dan tools/status.mjs.
//
//   node tools/lint-research.mjs research/R10-self-attention.md
//   node tools/lint-research.mjs <berkas mana pun> --as M10     (uji terhadap spesifikasi M10)
// Keluaran: JSON {ok, errors[], warnings[], …}. Kode keluar 0 bila ok, 1 bila ada error.
//
// "ok" berarti BENTUK dan CAKUPAN lengkap. Kebenaran isi tetap tugas agent verifikasi.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HEADINGS = [
  'Ringkasan untuk builder', 'Urutan pengajaran yang direkomendasikan', 'Penjelasan konsep inti', 'Detail arsitektur & layer',
  'Kode terverifikasi & referensi fungsi', 'Angka penting & praktik industri', 'Perkembangan terbaru 2025–2026', 'Spesifikasi lab interaktif',
  'Spesifikasi gambar, diagram & storyboard video', 'Kesalahan umum, miskonsepsi & tips debugging', 'Bank soal kuis', 'Latihan & rancangan kode pendamping',
  'Video YouTube terverifikasi', 'Referensi', 'Glosarium modul', 'Catatan ketidakpastian & koreksi',
];
const MIN_CHARS = [400, 300, 3000, 300, 800, 300, 80, 1500, 500, 300, 1200, 300, 80, 600, 400, 150];
const MIN_WORDS_ERROR = 4000;
const MIN_WORDS_WARN = 6500;

const read = (p) => fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
const norm = (s) => s.toLowerCase().replace(/[–—]/g, '-').replace(/\s+/g, ' ').trim();

export function lintResearch(file, { as = null } = {}) {
  const abs = path.isAbsolute(file) ? file : path.resolve(process.cwd(), file);
  const rel = path.relative(ROOT, abs).replace(/\\/g, '/');
  const out = { ok: false, file: rel, module: null, status: null, words: 0, sections: [], errors: [], warnings: [] };
  const err = (m) => out.errors.push(m);
  const warn = (m) => out.warnings.push(m);
  if (!fs.existsSync(abs)) { err('berkas tidak ada'); return out; }
  const raw = read(abs);

  // ---- spesifikasi modul
  let mod = null;
  let specBody = '';
  try {
    const manifest = JSON.parse(read(path.join(ROOT, '_swarm', 'modules.json')));
    mod = (as ? manifest.modules.find((m) => m.code === as) : manifest.modules.find((m) => m.research === rel)) || null;
    if (mod) { const s = read(path.join(ROOT, mod.spec)); specBody = s.slice(s.indexOf('```', s.indexOf('```json') + 7) + 3); }
  } catch (e) { warn('modules.json tidak terbaca; jalankan `node tools/plan.mjs sync` (' + e.message + ')'); }
  if (mod) out.module = mod.code; else warn('berkas ini tidak terdaftar sebagai riset modul mana pun di modules.json; cakupan spesifikasi tidak diperiksa');

  // ---- header
  const lines = raw.split('\n');
  if (!/^# R\d\d — .+/.test(lines[0] || '')) err('baris pertama harus "# RNN — Judul Modul"');
  const head = lines.slice(0, 6).join('\n');
  const st = head.match(/Status:\s*(parsial|final)/);
  if (!/^> Riset swarm • Tanggal: \d{4}-\d{2}-\d{2} • Modul: \S+ • Status: (parsial|final)/m.test(head)) err('baris header harus "> Riset swarm • Tanggal: YYYY-MM-DD • Modul: <folder> • Status: parsial|final"');
  out.status = st ? st[1] : null;
  if (mod && !head.includes(mod.folder)) warn(`header tidak menyebut folder modul ${mod.folder}`);

  // ---- heading
  const re = /^## (\d+)\. (.+)$/gm;
  const found = [];
  let m;
  while ((m = re.exec(raw))) found.push({ n: +m[1], title: m[2].trim(), at: m.index, bodyAt: m.index + m[0].length });
  const sec = new Map();
  found.forEach((h, i) => {
    const body = raw.slice(h.bodyAt, i + 1 < found.length ? found[i + 1].at : raw.length);
    sec.set(h.n, body);
    out.sections.push({ n: h.n, title: h.title, chars: body.trim().length });
  });
  HEADINGS.forEach((title, n) => {
    const h = found.find((x) => x.n === n);
    if (!h) { err(`heading "## ${n}. ${title}" tidak ada`); return; }
    if (norm(h.title) !== norm(title)) err(`heading ${n} harus berjudul "${title}" (ditemukan "${h.title}")`);
    const chars = (sec.get(n) || '').trim().length;
    if (chars < MIN_CHARS[n]) err(`bagian ${n} terlalu pendek (${chars} karakter; minimal ${MIN_CHARS[n]})`);
  });
  const order = found.map((h) => h.n);
  if (order.join() !== [...order].sort((a, b) => a - b).join()) err('urutan heading tidak naik');
  if (found.length > HEADINGS.length) warn(`ada ${found.length} heading bernomor; yang diharapkan ${HEADINGS.length}`);

  // ---- panjang
  out.words = raw.split(/\s+/).filter(Boolean).length;
  if (out.words < MIN_WORDS_ERROR) err(`terlalu pendek: ${out.words} kata (minimal ${MIN_WORDS_ERROR}; target 7.000–12.000)`);
  else if (out.words < MIN_WORDS_WARN) warn(`pendek: ${out.words} kata (target 7.000–12.000)`);

  // ---- sisa placeholder
  for (const p of [/\bTODO\b/, /\bTBD\b/, /\(belum diisi\)/i, /lorem ipsum/i, /<YYYY-MM-DD>/, /\{\{[A-Z_]+\}\}/]) {
    const hit = raw.match(p);
    if (hit) err(`masih ada penanda sementara: "${hit[0]}"`);
  }

  // ---- cakupan terhadap spesifikasi
  const S = (n) => sec.get(n) || '';
  if (mod) {
    for (const a of mod.anchors) if (!S(1).includes(a)) err(`§1 tidak memuat anchor wajib ${a}`);
    for (const l of mod.labs) if (!S(7).includes(l.id)) err(`§7 tidak memuat spesifikasi lab ${l.id}`);
    const nFig = (specBody.match(/^- G\d+ /gm) || []).length;
    for (let k = 1; k <= nFig; k++) if (!new RegExp(`\\bG${k}\\b`).test(S(8))) err(`§8 tidak memuat spesifikasi gambar G${k}`);
    for (const v of mod.videos) if (!S(8).includes(v)) err(`§8 tidak memuat storyboard video ${v}`);
    const s4 = S(4);
    for (const f of mod.fns) { const short = f.split('.').slice(-1)[0]; if (!s4.includes(f) && !s4.includes(short)) err(`§4 tidak memuat fungsi wajib ${f}`); }
    const s14 = norm(S(14));
    for (const t of mod.terms) if (!s14.includes(norm(t))) err(`§14 tidak mendefinisikan istilah "${t}"`);
    const s11 = S(11);
    for (const p of mod.project) if (!s11.includes(path.posix.basename(p))) err(`§11 tidak merancang berkas proyek ${p}`);
    const uji = (S(7).match(/vektor uji/gi) || []).length;
    if (uji < mod.labs.length) warn(`§7 menyebut "vektor uji" ${uji} kali untuk ${mod.labs.length} lab; tiap lab butuh 3–6 vektor uji`);
  }

  // ---- isi wajib lain
  if (!/\[(dijalankan|smoke|introspeksi|tidak dijalankan)/.test(S(4))) err('§4 tidak memakai label tingkat verifikasi ([dijalankan], [smoke], [introspeksi], [tidak dijalankan: …])');
  const urls = (S(13).match(/https?:\/\/\S+/g) || []).length;
  if (urls < 6) err(`§13 hanya memuat ${urls} URL (minimal 6)`);
  if (!/\[dicek\]/.test(S(13))) warn('§13 tidak menandai satu pun rujukan dengan [dicek]');
  const quiz = (S(10).match(/^\s*(?:#{3,4}\s*)?(?:\*\*)?(?:Soal\s*)?\d+[.)]/gm) || []).length;
  if (quiz < 10) warn(`§10 tampaknya memuat ${quiz} soal (minimal 10; periksa bila formatmu berbeda)`);
  const vids = [...S(12).matchAll(/(?:^|[|`\s])([A-Za-z0-9_-]{11})(?=[|`\s])/gm)].map((x) => x[1]).filter((id) => /[A-Z]/.test(id) && /[a-z]/.test(id));
  if (!vids.length && !/tidak ada video/i.test(S(12))) warn('§12 tidak memuat ID video; bila memang tidak ada yang lolos verifikasi, tulis "tidak ada video yang lolos verifikasi"');
  if (!/^### Fakta lintas modul/m.test(S(15))) err('§15 harus diakhiri subbagian "### Fakta lintas modul" (boleh berisi "- tidak ada")');

  // ---- sidecar
  if (mod) {
    const side = path.join(ROOT, mod.sidecar);
    if (fs.existsSync(side)) {
      try {
        const j = JSON.parse(read(side));
        if (!j || typeof j !== 'object' || Array.isArray(j)) err('sidecar harus berupa objek JSON dengan kunci per dataset');
        else for (const [k, v] of Object.entries(j)) if (!v || typeof v !== 'object' || !('_sumber' in v) || !('_tanggal' in v)) warn(`sidecar: dataset "${k}" tanpa _sumber atau _tanggal`);
        out.sidecar = { file: mod.sidecar, datasets: Object.keys(j).length, kB: Math.round(fs.statSync(side).size / 1024) };
      } catch (e) { err('sidecar bukan JSON yang sah: ' + e.message); }
    } else if (/research\/data\/R\d\d/.test(raw)) warn(`catatan merujuk sidecar tetapi ${mod.sidecar} tidak ada`);
  }

  if (out.status === 'final' && out.errors.length) err('header menyebut "Status: final" tetapi catatan belum lolos pemeriksaan di atas');
  out.ok = out.errors.length === 0;
  return out;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const file = process.argv[2];
  if (!file) { console.error('pemakaian: node tools/lint-research.mjs research/RNN-<slug>.md'); process.exit(2); }
  const i = process.argv.indexOf('--as');
  const r = lintResearch(file, { as: i > -1 ? process.argv[i + 1] : null });
  console.log(JSON.stringify(r, null, 1));
  process.exit(r.ok ? 0 : 1);
}
