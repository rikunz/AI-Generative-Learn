/* node tools/video/sapu.mjs <video> [langkah detik]: periksa tumpukan teks di SELURUH video, tiap 0,3 detik (intip.mjs hanya tiga titik per kalimat).
   Aturannya sama dengan periksa() di tools/video/intip.mjs; ditambah lama satu frame digambar. */
import { CTX, muat } from './panggung.mjs';
let CATAT = null; const tulis = CTX.fillText;
CTX.fillText = function (s, x, y, ...r) {
  if (CATAT && this.canvas === CATAT.cv) { const m = this.measureText(String(s)), t = this.getTransform(), kiri = x - m.actualBoundingBoxLeft, z = +/([\d.]+)px/.exec(this.font)[1], P = [[kiri, y - m.actualBoundingBoxAscent], [x + m.actualBoundingBoxRight, y + m.actualBoundingBoxDescent]].map(([a, b]) => [t.a * a + t.c * b + t.e, t.b * a + t.d * b + t.f]); CATAT.teks.push({ s: String(s), al: this.globalAlpha, z, x1: P[0][0], x2: P[1][0], y1: P[0][1], y2: P[1][1] }); }
  return tulis.call(this, s, x, y, ...r);
};
const nama = process.argv[2], dt = +(process.argv[3] || 0.3), P = muat(nama), M = new Map(), lapor = (s, t) => { const v = M.get(s) || { a: t, b: t, n: 0 }; v.b = t; v.n++; M.set(s, v); }; let lama = 0, n = 0, maks = 0;
for (let t = 0.05; t < P.G.durasi; t += dt) {
  CATAT = { cv: P.cv, teks: [] }; const t0 = performance.now(), k = await P.frame(t), ms = performance.now() - t0; lama += ms; maks = Math.max(maks, ms); n++;
  const X = [...CATAT.teks, ...k].filter((q) => q.al > 0.35 && q.s.trim()); CATAT = null;
  for (const q of X) { if (q.x1 < 90 || q.x2 > 1832) lapor(`tepi ${Math.round(q.x1)}-${Math.round(q.x2)}: "${q.s.slice(0, 40)}"`, t); if (q.y2 > 826) lapor(`bawah y ${Math.round(q.y2)}: "${q.s.slice(0, 40)}"`, t); if (q.y1 < 100) lapor(`atas y ${Math.round(q.y1)}: "${q.s.slice(0, 40)}"`, t); }
  for (let a = 0; a < X.length; a++) for (let b = a + 1; b < X.length; b++) { const p = X[a], q = X[b], w = Math.min(p.x2, q.x2) - Math.max(p.x1, q.x1), h = Math.min(p.y2, q.y2) - Math.max(p.y1, q.y1); if (w > 3 && h > 3 && (w * h) / Math.min((p.x2 - p.x1) * (p.y2 - p.y1), (q.x2 - q.x1) * (q.y2 - q.y1)) > 0.08) lapor(`"${p.s.slice(0, 34)}" x "${q.s.slice(0, 34)}"`, t); }
}
console.log(`${nama}: ${n} frame, rata-rata ${(lama / n).toFixed(0)} ms, terlama ${maks.toFixed(0)} ms, ${M.size} temuan`); for (const [s, v] of M) console.log(`  ${v.a.toFixed(1)}-${v.b.toFixed(1)} s (${v.n}x) ${s}`);
