/* Gambar komposisi video canvas 2D tanpa peramban: DOM, GSAP, dan KaTeX tiruan di atas Skia (@napi-rs/canvas).
   Dipakai intip.mjs (periksa tata letak di laptop) dan buat_video.py di Colab (±10x lebih cepat daripada memotret Chromium):
     node panggung.mjs render <video> <frame awal> <frame akhir> <keluaran.mp4> '<opsi enkoder ffmpeg, JSON>'
     node panggung.mjs potret <video> <detik,...> <keluaran.jpg>      node panggung.mjs sampul <video> <detik> <keluaran.jpg>
   Keluaran "-" = hanya mengukur kecepatan, tanpa ffmpeg. AI_GEN_AKAR = akar proyek. PANGGUNG_ALAT = folder berisi node_modules
   (@napi-rs/canvas, mathjax-full) dan font/; di laptop bawaannya .work/panggung (salinan milik AI Image).
   Tidak mendukung three.js/WebGL. Asalnya AI Image/_swarm/tools/video/panggung.mjs. */
import fs from 'node:fs'; import path from 'node:path'; import vm from 'node:vm'; import { createRequire } from 'node:module'; import { fileURLToPath } from 'node:url'; import { spawn } from 'node:child_process';
const INI = fileURLToPath(import.meta.url), A = process.env.AI_GEN_AKAR || path.resolve(path.dirname(INI), '../..'), ALAT = process.env.PANGGUNG_ALAT || path.join(A, '.work/panggung'), req = createRequire(path.join(ALAT, 'x.js'));
const { createCanvas, GlobalFonts, Path2D, ImageData, loadImage } = req('@napi-rs/canvas');
for (const [w, n] of Object.entries({ 400: 'Regular', 500: 'Medium', 600: 'SemiBold', 700: 'Bold', 800: 'ExtraBold' })) { GlobalFonts.registerFromPath(path.join(ALAT, 'font', `Inter-${n}.otf`), 'Inter' + w); GlobalFonts.registerFromPath(path.join(ALAT, 'font', `JetBrainsMono-${n}.ttf`), 'JBM' + w); }
const CTX = Object.getPrototypeOf(createCanvas(1, 1).getContext('2d')), asli = Object.getOwnPropertyDescriptor(CTX, 'font'), FONT = new Map();
Object.defineProperty(CTX, 'font', { configurable: true, get() { return asli.get.call(this); }, set(v) { let f = FONT.get(v); if (!f) { const m = /^\s*(?:(\d+|bold|normal)\s+)?([\d.]+)px\s+(.*)$/.exec(v); if (!m) throw new Error('font tidak dikenali: ' + v); const w = Math.min(800, Math.max(400, Math.round((m[1] === 'bold' ? 700 : +m[1] || 400) / 100) * 100)); FONT.set(v, (f = `${m[2]}px ${/mono|consol/i.test(m[3]) ? 'JBM' : 'Inter'}${w}`)); } asli.set.call(this, f); } });
const polos = (h) => h.replace(/<[^>]+>/g, '').replace(/&nbsp;/g, ' ').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&'), ukur = createCanvas(4, 4).getContext('2d');
const kelas = (e) => ({ add: (...c) => { e.className = [...new Set([...e.className.split(' '), ...c])].join(' ').trim(); }, remove: (...c) => { e.className = e.className.split(' ').filter((k) => !c.includes(k)).join(' '); }, contains: (c) => e.className.split(' ').includes(c), toggle() {} });
class El { constructor(tag) { Object.assign(this, { tag, style: {}, dataset: {}, anak: [], className: '', html: '', id: '', sorot: {} }); this.classList = kelas(this); }
  get innerHTML() { return this.html; } set innerHTML(h) { this.html = h; } get textContent() { return polos(this.html); } set textContent(s) { this.html = s; }
  appendChild(e) { this.anak.push(e); return e; } insertAdjacentHTML(_, h) { this.html += h; } setAttribute() {} addEventListener() {} get clientWidth() { return 1920; } get clientHeight() { return 1080; }
  get scrollWidth() { ukur.font = '800 66px Inter'; return ukur.measureText(this.textContent).width - 1.45 * this.textContent.length; }
  querySelectorAll(q) { const c = q.replace(/^\./, ''), out = []; if (this.tex) return [(this.sorot[c] ||= new El('span'))]; (function cari(e) { e.anak.forEach((k) => { if ((k.className || '').split(' ').includes(c)) out.push(k); if (k.anak) cari(k); }); })(this); return out; } querySelector(q) { return this.querySelectorAll(q)[0] || null; } }
const kanvas = (w = 300, h = 150) => { const c = createCanvas(w, h); Object.assign(c, { style: {}, dataset: {}, className: '', anak: [], setAttribute() {}, addEventListener() {} }); c.classList = kelas(c); const a = c.getContext.bind(c); let g; c.getContext = (j, o) => (j === '2d' ? (g ||= a('2d', o)) : null); return c; };
const nilai = (e) => (e._g ||= { opacity: 1, y: 0, scaleX: 1 }), pilih = (v) => Object.fromEntries(Object.entries(v).filter(([k]) => ['opacity', 'y', 'scaleX'].includes(k))), EASE = { 'power2.out': (u) => 1 - (1 - u) ** 3, 'power1.in': (u) => u * u, none: (u) => u };
const gsap = { set: (e, v) => Object.assign(nilai(e), v), timeline: () => { const W = []; let T = 0; const tl = { time: () => T, pause: () => tl, to(e, v, a = 0) { W.push({ e, v, a, d: v.duration, f: null }); return tl; }, fromTo(e, f, v, a = 0) { W.push({ e, v, a, d: v.duration, f }); return tl; },
  seek(t) { T = t; const D = new Set(); for (const w of W) { if (w.v.onUpdate) continue; const n = nilai(w.e); if (!D.has(w.e)) { D.add(w.e); if (w.f) Object.assign(n, pilih(w.f)); } if (t < w.a) continue; const u = (EASE[w.v.ease] || EASE['power2.out'])(Math.min(1, (t - w.a) / (w.d || 1e-6))), dari = w.f ? pilih(w.f) : { ...n }; for (const [k, b] of Object.entries(pilih(w.v))) n[k] = (dari[k] ?? n[k]) + (b - (dari[k] ?? n[k])) * u; } W.forEach((w) => w.v.onUpdate && w.v.onUpdate()); return tl; } }; return tl; } };
/* rumus: MathJax menjadi SVG; bagian \htmlClass{h-x} diwarnai menurut keadaan sorotnya */
const svg = (() => { const { mathjax } = req('mathjax-full/js/mathjax.js'), { TeX } = req('mathjax-full/js/input/tex.js'), { SVG } = req('mathjax-full/js/output/svg.js'), { liteAdaptor } = req('mathjax-full/js/adaptors/liteAdaptor.js'), { RegisterHTMLHandler } = req('mathjax-full/js/handlers/html.js'), { AllPackages } = req('mathjax-full/js/input/tex/AllPackages.js'), ad = liteAdaptor(); RegisterHTMLHandler(ad); const doc = mathjax.document('', { InputJax: new TeX({ packages: AllPackages }), OutputJax: new SVG({ fontCache: 'none' }) }); return (tex) => ad.innerHTML(doc.convert(tex.replace(/\\htmlClass\{([^}]*)\}/g, '\\class{$1}'), { display: true })); })();
const RUMUS = new Map();
async function rumus(e, k) { const w0 = Object.entries(e.sorot).filter(([, v]) => v.style.color), kunci = k + e.tex + w0.map(([n, v]) => n + v.style.color); if (!RUMUS.has(kunci)) { let s = svg(e.tex); if (/data-mml-node="merror"/.test(s)) throw new Error('rumus gagal: ' + e.tex); const [w, h] = ['width', 'height'].map((k) => +new RegExp(`${k}="([\\d.]+)ex"`).exec(s)[1]); for (const [n, v] of w0) s = s.replace(new RegExp(`<g ([^>]*)class="\\s*${n}"`, 'g'), `<g $1 fill="${v.style.color}" stroke="${v.style.color}"`); s = s.replace(/width="[\d.]+ex"/, `width="${Math.ceil(2 * w * k)}"`).replace(/height="[\d.]+ex"/, `height="${Math.ceil(2 * h * k)}"`).replace(/currentColor/g, '#e9ecf3'); RUMUS.set(kunci, { w, h, im: await loadImage(Buffer.from(s)) }); } return RUMUS.get(kunci); }
/** Muat videos/src/<nama>. Hasil: { G: dialog, cv: canvas gambar, dasar: canvas akhir, frame(t) -> kotak judul dan rumus } */
export function muat(nama) {
  const DIR = path.join(A, 'videos/src', nama), html = fs.readFileSync(path.join(DIR, 'index.html'), 'utf8'), ID = {}, akar = new El('div'); ID.root = akar;
  for (const m of /<div id="root"([^>]*)>/.exec(html)[1].matchAll(/data-([a-z-]+)="([^"]*)"/g)) akar.dataset[m[1].replace(/-(\w)/g, (_, c) => c.toUpperCase())] = m[2];
  const badan = html.slice(html.indexOf('<div id="root"'), html.indexOf('<script'));
  for (const m of badan.matchAll(/<canvas ([^>]*)>/g)) { const at = (n) => (new RegExp(`\\b${n}="([^"]*)"`).exec(m[1]) || [])[1], c = kanvas(+at('width') || 1920, +at('height') || 1080); c.id = at('id'); c.className = at('class') || ''; ID[c.id] = c; akar.anak.push(c); }
  const kick = new El('div'); kick.className = 'kick clip'; kick.html = (/<div class="kick[^"]*"[^>]*>([\s\S]*?)<\/div>/.exec(badan) || [, ''])[1]; akar.anak.push(kick);
  const buat = (t) => (t === 'canvas' ? kanvas() : new El(t)), dok = { getElementById: (i) => ID[i] || (ID[i] = new El('div')), createElement: buat, createElementNS: (_, t) => buat(t), documentElement: new El('html'), body: new El('body'), querySelector: () => null, querySelectorAll: () => [], addEventListener() {}, fonts: { ready: Promise.resolve() }, readyState: 'complete' };
  const W = { document: dok, gsap, Path2D, ImageData, console, performance, setTimeout, clearTimeout, requestAnimationFrame: () => 0, devicePixelRatio: 1, addEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }), getComputedStyle: () => ({ getPropertyValue: () => '' }), localStorage: { getItem: () => null, setItem() {} }, location: { href: '', search: '' }, navigator: { userAgent: 'panggung' }, katex: { render: (tex, e) => { e.tex = tex; } }, atob, btoa, TextDecoder, TextEncoder, structuredClone };
  W.window = W.self = W.globalThis = W; vm.createContext(W);
  for (const m of html.matchAll(/<script(?:\s+src="([^"]+)")?[^>]*>([\s\S]*?)<\/script>/g)) if (!(m[1] && /gsap|katex/.test(m[1]))) vm.runInContext(m[1] ? fs.readFileSync(path.resolve(DIR, m[1]), 'utf8') : m[2], W, { filename: m[1] || 'index.html', lineOffset: m[1] ? 0 : html.slice(0, m.index).split('\n').length - 1 });
  const tl = (W.__timelines || {})[akar.dataset.compositionId]; if (!tl) throw new Error('timeline tidak terdaftar: Kit.done() belum dipanggil?');
  const dasar = kanvas(1920, 1080), g = dasar.getContext('2d'), px = (v, d) => (v == null ? d : parseFloat(v)), latar = createCanvas(1920, 1080), q = latar.getContext('2d'); q.fillStyle = '#0b0d12'; q.fillRect(0, 0, 1920, 1080); q.fillStyle = 'rgba(255,255,255,.035)'; for (let y = 1; y < 1080; y += 34) for (let x = 1; x < 1920; x += 34) { q.beginPath(); q.arc(x, y, 1, 0, 7); q.fill(); }
  const tulisKick = (h) => { const b = polos((/<b>(.*?)<\/b>/.exec(h) || [, ''])[1]), i = polos((/<i>(.*?)<\/i>/.exec(h) || [, ''])[1]), s = polos(h.replace(/<b>.*?<\/b>|<i>.*?<\/i>/g, '')); g.font = '700 24px "JetBrains Mono"'; const n = g.measureText(b).width; g.fillStyle = '#f25fb4'; g.beginPath(); g.roundRect(96, 62, n + 28, 45, 9); g.fill(); g.fillStyle = '#1c0512'; g.fillText(b, 110, 93); g.fillStyle = '#8b95a9'; const x = 96 + n + 28 + 18; g.fillText(s, x, 93); if (i) { const x2 = x + g.measureText(s).width + 18; g.globalAlpha *= 0.8; g.font = '600 20px "JetBrains Mono"'; g.fillText('·', x2, 91.5); g.fillText(i, x2 + 30, 91.5); } };
  async function frame(t) {
    tl.seek(t, false); const kotak = []; g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = 1; g.drawImage(latar, 0, 0);
    for (const e of akar.anak) { const { opacity: al, y: dy, scaleX } = nilai(e), c = (e.className || '').split(' '); if (al < 0.004) continue; g.save(); g.globalAlpha = al;
      if (e.getContext) g.drawImage(e, px(e.style.left, 0), px(e.style.top, 0));
      else if (c.includes('title')) { const z = px(e.style.fontSize, 66); g.font = `800 ${z}px Inter`; g.fillStyle = '#e9ecf3'; g.letterSpacing = -0.022 * z + 'px'; g.fillText(e.textContent, 96, 118 + z * 0.904 + dy); kotak.push({ s: 'JUDUL ' + e.textContent, al, z, x1: 96, x2: 96 + g.measureText(e.textContent).width, y1: 118 + z * 0.12, y2: 118 + z * 0.95 }); g.letterSpacing = '0px'; }
      else if (e.tex) { const k = px(e.style.fontSize, 46) * 1.21 * 0.431 * 1.035, { w, h, im } = await rumus(e, k), x = px(e.style.left, 0), y = px(e.style.top, 0); g.imageSmoothingQuality = 'high'; g.drawImage(im, x, y + dy, w * k, h * k); kotak.push({ s: 'RUMUS ' + e.tex.slice(0, 40), al, z: 40, x1: x, x2: x + w * k, y1: y, y2: y + h * k }); }
      else if (c.includes('kick')) tulisKick(e.html); else if (c.includes('bar')) { g.fillStyle = '#f25fb4'; g.fillRect(0, 1073, 1920 * scaleX, 7); }
      g.restore(); }
    return kotak;
  }
  return { G: W.DIALOG, cv: ID.cv, dasar, frame, UJI: W.UJI };
}
export { A, CTX, createCanvas, loadImage };
const UTAMA = process.argv[1] && path.resolve(process.argv[1]) === INI ? process.argv[2] : null;
if (UTAMA === 'potret' || UTAMA === 'sampul') {
  const [, , , nama, detik, keluar] = process.argv, P = muat(nama), T = detik.split(',').map(Number), satu = UTAMA === 'sampul', [w, h, k] = satu ? [1280, 720, 1] : [640, 360, 4], L = createCanvas(w * k, h * Math.ceil(T.length / k)), g = L.getContext('2d'); g.imageSmoothingQuality = 'high';
  for (const [i, t] of T.entries()) { await P.frame(t); g.drawImage(P.dasar, (i % k) * w, Math.floor(i / k) * h, w, h); }
  fs.writeFileSync(keluar, L.toBuffer('image/jpeg', satu ? 90 : 86)); console.log(`${UTAMA} ${nama}: ${T.length} frame -> ${keluar}`);
}
if (UTAMA === 'render') {
  const [, , , nama, a, b, keluar, enk] = process.argv, P = muat(nama), f0 = +a, f1 = +b, t0 = Date.now();
  const ff = keluar === '-' ? null : spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '1920x1080', '-r', '30', '-i', '-', '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p', ...JSON.parse(enk), '-r', '30', keluar], { stdio: ['pipe', 'inherit', 'inherit'] }), selesai = ff && new Promise((ok) => ff.on('close', ok));
  for (let f = f0; f < f1; f++) { await P.frame(f / 30); const d = P.dasar.data(); if (ff && !ff.stdin.write(Buffer.from(d))) await new Promise((ok) => ff.stdin.once('drain', ok)); if ((f - f0) % 300 === 299 || f === f1 - 1) console.log(`[${nama}] ${f - f0 + 1}/${f1 - f0} frame, ${((f - f0 + 1) / ((Date.now() - t0) / 1000)).toFixed(1)} fps`); }
  if (ff) { ff.stdin.end(); const k = await selesai; if (k) { console.error('ffmpeg gagal, kode', k); process.exit(1); } }
}
