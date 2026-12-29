// Alat naskah narasi video. Ringan: komposisi dijalankan di Node dengan document/canvas/GSAP tiruan, tanpa peramban dan tanpa render.
//   node tools/naskah.mjs layar <id>        apa yang tampil di layar, dengan detiknya (judul, takarir, panel, teks kanvas)
//   node tools/naskah.mjs cek [id ...]      periksa videos/src/<id>/naskah.json (tanpa id: semua yang sudah ada)
//   node tools/naskah.mjs tampil <id>       naskah sebagai dialog berwaktu, siap dibaca
//   node tools/naskah.mjs adegan <id ...>   detik mulai tiap adegan (JSON), dipakai videos/kit/campur.py
import fs from 'node:fs'; import path from 'node:path'; import vm from 'node:vm'; import { fileURLToPath } from 'node:url';
const AKAR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), SRC = path.join(AKAR, 'videos/src');
const polos = (h) => String(h).replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]*>/g, '').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&nbsp;/g, ' ').replace(/\s+/g, ' ').trim();
const dtk = (t) => t.toFixed(1).replace('.', ',').padStart(6);

/** Jalankan komposisi dengan stub; kembalikan jendela adegan, takarir, panel, dan jejak teks kanvas. */
export function baca(id) {
  const f = path.join(SRC, id, 'index.html'), html = fs.readFileSync(f, 'utf8'), root = html.match(/<div id="root"[^>]*>/)[0], atr = (k) => (root.match(new RegExp(`data-${k}="([^"]*)"`)) || [])[1];
  const dur = +atr('duration'), dom = [], frames = []; let layar = new Map();
  // elemen dan gsap tiruan: apa pun boleh dipanggil, tidak ada yang digambar
  const apa = () => new Proxy(function () {}, { get: (o, k) => (k === Symbol.toPrimitive ? () => 0 : k === 'length' ? 0 : k === Symbol.iterator ? function* () {} : k in o ? o[k] : apa()), set: (o, k, v) => ((o[k] = v), true), apply: () => apa(), construct: () => apa() });
  const elemen = (tag = 'div') => { const e = { tag, style: {}, dataset: {}, className: '', innerHTML: '', textContent: '', children: [], classList: { add() {}, remove() {}, toggle() {} }, setAttribute() {}, getAttribute: () => null, removeAttribute() {}, appendChild(c) { e.children.push(c); return c; }, append(...c) { e.children.push(...c); }, insertBefore(c) { e.children.push(c); return c; }, remove() {}, addEventListener() {}, querySelector: () => elemen(), querySelectorAll: () => [], getBoundingClientRect: () => ({ x: 0, y: 0, left: 0, top: 0, width: 100, height: 30, right: 100, bottom: 30 }), insertAdjacentHTML(_, h) { e.innerHTML += h; }, width: 1920, height: 1080, offsetWidth: 100, offsetHeight: 30, getContext: () => ktx }; return e; };
  const tumpuk = []; let S = { globalAlpha: 1, font: '10px sans' };
  const ktx = new Proxy({}, { get(_, k) {
    if (k === 'save') return () => tumpuk.push({ ...S }); if (k === 'restore') return () => { if (tumpuk.length) S = tumpuk.pop(); };
    if (k === 'measureText') return (s) => ({ width: String(s).length * (parseFloat((S.font.match(/([\d.]+)px/) || [])[1]) || 10) * 0.55, actualBoundingBoxAscent: 10, actualBoundingBoxDescent: 3 });
    if (k === 'fillText') return (s, x, y) => { if (S.globalAlpha >= 0.5 && x > -50 && x < 1970 && y > -20 && y < 1100) { const q = String(s).trim(); if (q) layar.set(q, Math.max(layar.get(q) || 0, S.globalAlpha)); } };
    if (k === 'canvas') return elemen('canvas'); if (k in S) return S[k];
    if (/^create.*Gradient$/.test(k)) return () => ({ addColorStop() {} }); if (k === 'createPattern') return () => ({}); if (k === 'getImageData' || k === 'createImageData') return (a, b, w, h) => ({ data: new Uint8ClampedArray(4 * (w || a) * (h || b)), width: w || a, height: h || b });
    return () => {}; }, set(_, k, v) { S[k] = v; return true; } });
  const akar = elemen(); akar.dataset = { duration: atr('duration'), compositionId: atr('composition-id'), width: atr('width'), height: atr('height') };
  let detik = 0; const tl = new Proxy({}, { get: (_, k) => (k === 'time' ? () => detik : k === 'duration' ? () => dur : () => tl) });
  const ctx = { console: { log() {}, warn() {}, error() {}, info() {} }, performance: { now: () => 0 }, setTimeout: () => 0, clearTimeout() {}, requestAnimationFrame: () => 0, structuredClone, TextEncoder, TextDecoder, atob, btoa, Path2D: class { moveTo() {} lineTo() {} arc() {} closePath() {} rect() {} roundRect() {} bezierCurveTo() {} quadraticCurveTo() {} addPath() {} },
    getComputedStyle: () => ({ getPropertyValue: () => '' }), gsap: { timeline: () => tl, set() {}, to() {}, fromTo() {}, from() {}, registerPlugin() {}, parseEase: () => (u) => u, utils: apa() }, katex: { render(t, e) { e.innerHTML = t; }, renderToString: (t) => t } };
  ctx.document = { getElementById: (i) => (i === 'root' ? akar : elemen()), createElement: (t) => elemen(t), createElementNS: (_, t) => elemen(t), createTextNode: (t) => ({ textContent: t }), querySelector: (s) => (/composition/.test(s) ? akar : elemen()), querySelectorAll: () => [], body: elemen('body'), head: elemen('head'), documentElement: elemen('html'), fonts: { ready: Promise.resolve(), load: () => Promise.resolve([]) }, addEventListener() {}, currentScript: null };
  ctx.window = ctx.self = ctx.globalThis = ctx; ctx.navigator = { userAgent: 'node', hardwareConcurrency: 4 }; ctx.location = { href: 'file:///', hash: '', search: '' }; ctx.addEventListener = () => {}; ctx.matchMedia = () => ({ matches: false, addEventListener() {} });
  vm.createContext(ctx);
  for (const m of html.matchAll(/<script(?:\s+src="([^"]+)")?[^>]*>([\s\S]*?)<\/script>/g)) {
    if (m[1] && /gsap|katex/.test(m[1])) continue;
    vm.runInContext(m[1] ? fs.readFileSync(path.resolve(path.dirname(f), m[1]), 'utf8') : m[2], ctx, { filename: m[1] || `${id}/index.html` });
    if (m[1] && m[1].endsWith('common/kit.js')) { const K = vm.runInContext('Kit', ctx); for (const n of ['title', 'sub', 'panel', 'eq']) { const asli = K[n]; K[n] = (h, a, b, ...r) => { dom.push({ jenis: n, a: +a, b: +b, teks: n === 'eq' ? String(h) : polos(h) }); return asli(h, a, b, ...r); }; } const of = K.onFrame; K.onFrame = (g) => { frames.push(g); return of(g); }; }
  }
  // jejak teks kanvas: kapan tiap tulisan mulai terlihat dan kapan hilang
  const jejak = [], buka = new Map(); for (let t = 0; t <= dur + 1e-9; t += 0.25) { detik = t; layar = new Map(); tumpuk.length = 0; S = { globalAlpha: 1, font: '10px sans' }; frames.forEach((g) => g(Math.min(t, dur - 0.01))); for (const q of layar.keys()) if (!buka.has(q)) buka.set(q, t); for (const [q, a] of buka) if (!layar.has(q)) { jejak.push({ a, b: t, teks: q }); buka.delete(q); } } for (const [q, a] of buka) jejak.push({ a, b: dur, teks: q });
  const kick = polos((html.match(/class="kick[^>]*>([\s\S]*?)<\/div>/) || [])[1] || ''), adegan = dom.filter((d) => d.jenis === 'title').map((d, i, v) => ({ ...d, sampai: v[i + 1] ? v[i + 1].a : dur })), judul = polos((html.match(/<title>([\s\S]*?)<\/title>/) || [])[1] || '');
  return { id, dur, kick, judul, adegan, dom, jejak: jejak.sort((x, y) => x.a - y.a) };
}

/** Tempo tokoh (huruf per detik, termasuk jeda) menurut audisi katalog. Suara asli boleh lebih lama: waktu gambar direnggangkan videos/kit/campur.py. */
export const TOKOH = { narator: 13.5, hening: 10.9, kobar: 17.0, percik: 15.4, ruji: 14.3 }, PENJELAS = 'hening';
export const kira = (s, oleh) => s.length / TOKOH[oleh];

function cek(id) {
  const G = [], P = [], f = path.join(process.env.NASKAH_DIR || SRC, id, 'naskah.json'); let N; try { N = JSON.parse(fs.readFileSync(f, 'utf8')); } catch (e) { return { id, G: ['naskah.json tidak terbaca: ' + e.message], P }; }
  const V = baca(id), n = N.narasi || []; if (N.id !== id) G.push(`id "${N.id}" ≠ folder`); if (N.durasi !== V.dur) G.push(`durasi ${N.durasi} ≠ video ${V.dur}`); if (!n.length) G.push('narasi kosong');
  const ada = new Set(['teks', 'lafal', 'oleh', 'mulai', 'batas', 'seeds']); let isi = 0; const solo = n.every((q) => q.oleh === 'narator'), penjelas = solo ? 'narator' : PENJELAS, penanya = [...new Set(n.map((q) => q.oleh).filter((o) => o !== penjelas))]; let tanya = 0, renggang = 0; if (!solo && penanya.length !== 1) G.push(`harus ada tepat satu penanya, sekarang: ${penanya.join(', ') || 'tidak ada'}`);
  n.forEach((q, i) => {
    const k = `#${i} (${q.mulai}–${q.batas})`, ucap = q.lafal || q.teks || '', lama = q.batas - q.mulai; if (!TOKOH[q.oleh]) { G.push(`${k} "oleh" harus salah satu dari ${Object.keys(TOKOH).join(', ')}`); return; } const est = kira(ucap, q.oleh); for (const x of Object.keys(q)) if (!ada.has(x)) G.push(`${k} kunci tidak dikenal: ${x}`);
    if (!q.teks || !(lama > 0)) { G.push(`${k} teks kosong atau waktu terbalik`); return; } if (q.oleh !== penjelas) tanya += est; isi += est; renggang += Math.max(0, est - lama);
    if (/[0-9]/.test(ucap)) G.push(`${k} masih ada angka digit: tulis dengan huruf`); if (/[%=+×→≈√<>/\\()[\]{}*_^~|·…"“”]/.test(ucap)) G.push(`${k} ada simbol yang tidak bisa diucapkan: ${ucap.match(/[%=+×→≈√<>/\\()[\]{}*_^~|·…"“”]/)[0]}`); if (/[—–]/.test(ucap)) G.push(`${k} pakai koma atau titik, bukan tanda pisah panjang`);
    const kapital = (q.teks.match(/\b[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b/g) || []); if (kapital.length && !q.lafal) G.push(`${k} singkatan ${[...new Set(kapital)].join(', ')} perlu "lafal"`);
    if (ucap.length < 18) P.push(`${k} sangat pendek (${ucap.length} huruf): suara tiruan sering tidak stabil di bawah 18 huruf`); if (ucap.length > 190) G.push(`${k} terlalu panjang (${ucap.length} huruf), pecah jadi dua`);
    if (est > 2.4 * lama) G.push(`${k} terlalu padat: perkiraan ${est.toFixed(1)} s untuk jatah ${lama.toFixed(1)} s; gambar akan melambat lebih dari 2,4 kali`); else if (est < lama - 2.5) P.push(`${k} jatah longgar ${(lama - est).toFixed(1)} s; "batas" boleh dimajukan`);
    const w = V.adegan.find((a) => q.mulai >= a.a - 0.05 && q.mulai < a.sampai); if (!w) G.push(`${k} mulai sebelum adegan pertama`); else { if (q.batas > w.sampai + 0.05) G.push(`${k} melewati adegan "${w.teks}" yang berakhir ${w.sampai}`); if (q.mulai < w.a + 0.3) P.push(`${k} mulai kurang dari 0,3 s setelah judul adegan muncul`); }
    const s = n[i + 1]; if (s) { const j = s.mulai - q.batas; if (j < 0.15) G.push(`${k} jarak ke kalimat berikutnya ${j.toFixed(2)} s, minimal 0,15`); if (s.mulai - (q.mulai + est) > 6.5) P.push(`${k} hening ±${(s.mulai - q.mulai - est).toFixed(1)} s sesudahnya`); }
  });
  if (n.length) { if (n[0].mulai > 2.5) P.push(`narasi baru mulai di ${n[0].mulai} s`); if (n.at(-1).batas > V.dur) G.push('kalimat terakhir melewati akhir video'); for (const a of V.adegan) if (!n.some((q) => q.mulai >= a.a - 0.05 && q.mulai < a.sampai)) G.push(`adegan "${a.teks}" (${a.a}–${a.sampai}) tanpa narasi`); }
  const pb = tanya / (isi || 1); if (!solo && (pb < 0.1 || pb > 0.42)) P.push(`porsi ${penanya[0]} ${(100 * pb).toFixed(0)}% (sasaran 10–40%)`); const t = isi / (V.dur + renggang); if (t < 0.55) P.push(`terlalu sepi: ${(100 * t).toFixed(0)}% waktu terisi`);
  return { id, G, P, ket: `${n.length} kalimat, ${n.reduce((s, q) => s + q.teks.length, 0)} huruf, ${solo ? 'satu narator' : `${penanya[0]} ${(100 * pb).toFixed(0)}%`}, perkiraan ${V.dur} -> ${(V.dur + renggang).toFixed(0)} s` };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [op, ...ids] = process.argv.slice(2), semua = fs.readdirSync(SRC).filter((d) => d.startsWith('v-'));
  if (op === 'layar' && ids.length) for (const id of ids) {
    const V = baca(id); console.log(`${V.id} | ${V.kick} | ${V.judul} | ${V.dur} s`);
    for (const a of V.adegan) { console.log(`\n== ${dtk(a.a)} – ${dtk(a.sampai).trim()}  ${a.teks}`); for (const d of V.dom) if (d.jenis !== 'title' && d.a >= a.a - 0.05 && d.a < a.sampai) console.log(`   ${dtk(d.a)} ${d.jenis === 'sub' ? 'takarir' : d.jenis}: ${d.teks}`); const m = V.jejak.filter((j) => j.a >= a.a - 0.05 && j.a < a.sampai && j.b - j.a >= 0.75), per = new Map(); m.forEach((j) => per.set(j.a, [...(per.get(j.a) || []), j.teks])); [...per].slice(0, 40).forEach(([t, v]) => console.log(`   ${dtk(t)} layar: ${[...new Set(v)].slice(0, 24).join(' | ').slice(0, 420)}`)); if (per.size > 40) console.log(`   … ${per.size - 40} saat lain tidak ditampilkan`); }
  } else if (op === 'cek') {
    const h = (ids.length ? ids : semua.filter((d) => fs.existsSync(path.join(SRC, d, 'naskah.json')))).map(cek); for (const r of h) { console.log(`${r.G.length ? 'GAGAL' : 'LOLOS'} ${r.id}: ${r.ket || ''}`); r.G.forEach((x) => console.log('   error  ' + x)); r.P.forEach((x) => console.log('   catatan ' + x)); } console.log(`${h.filter((r) => !r.G.length).length}/${h.length} lolos`); process.exit(h.some((r) => r.G.length) ? 1 : 0);
  } else if (op === 'adegan' && ids.length) console.log(JSON.stringify(Object.fromEntries(ids.map((id) => [id, baca(id).adegan.map((a) => a.a)]))));
  else if (op === 'tampil' && ids.length) for (const id of ids) { const V = baca(id), N = JSON.parse(fs.readFileSync(path.join(SRC, id, 'naskah.json'), 'utf8')); console.log(`${id} | ${V.judul}`); for (const a of V.adegan) { console.log(`\n== ${dtk(a.a)}  ${a.teks}`); for (const q of N.narasi) if (q.mulai >= a.a - 0.05 && q.mulai < a.sampai) console.log(`   ${dtk(q.mulai)}–${dtk(q.batas).trim()}  ${q.oleh.toUpperCase()}: ${q.teks}`); } }
  else { console.log(fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(0, 5).join('\n')); process.exit(2); }
}
