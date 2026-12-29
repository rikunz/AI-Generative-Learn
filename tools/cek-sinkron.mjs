// Cocokkan video bersuara dengan versi senyapnya: di awal dan tengah kalimat, frame yang tampil harus frame yang sama.
//   node tools/cek-sinkron.mjs <senyap.mp4> <baru.mp4> <campur.json> <naskah.json> [--tokoh]
// --tokoh: gambar sudah dienkode ulang dengan wajah tokoh; pojok kanan bawah diabaikan dan selisih kecil karena kompresi diterima.
import { chromium } from 'playwright-core'; import fs from 'node:fs'; import path from 'node:path';
const T = process.argv.includes('--tokoh'), [senyap, baru, json, naskah] = process.argv.slice(2).filter((a) => !a.startsWith('--')), url = (f) => 'file:///' + encodeURI(path.resolve(f).replace(/\\/g, '/'));
const J = JSON.parse(fs.readFileSync(json, 'utf8')), N = JSON.parse(fs.readFileSync(naskah, 'utf8')).narasi, cum = [0]; for (const [c, d] of J.langkah) for (let i = 0; i < c; i++) cum.push(cum.at(-1) + d / 90000);
const titik = N.flatMap((q, k) => [q.mulai, (q.mulai + q.batas) / 2].map((t) => ({ k, f: Math.floor(t * 30) }))).filter((_, i) => i % 3 === 0).map(({ k, f }) => {
  if (!T) return { k, f, tz: (cum[f] + cum[f + 1]) / 2, awal: cum[f] };                       // waktu frame berubah-ubah (stts)
  const j = Math.ceil(cum[f] * 30 - 1e-6), i = cum.findIndex((v, n) => cum[n + 1] > j / 30 + 1e-6); return { k, f: i, tz: (j + 0.5) / 30, awal: j / 30 };   // 30 fps tetap
});
const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--allow-file-access-from-files', '--mute-audio'] }), p = await b.newPage(); await p.goto(url(naskah));
const r = await p.evaluate(async ({ a, z, titik, T }) => {
  const buat = async (src) => { const v = document.createElement('video'); v.muted = true; v.preload = 'auto'; v.src = src; await new Promise((ok, no) => { v.oncanplay = ok; v.onerror = () => no(new Error('gagal memuat ' + src)); }); return v; };
  const A = await buat(a), Z = await buat(z), W = 960, H = 540, kanvas = () => Object.assign(document.createElement('canvas'), { width: W, height: H }).getContext('2d', { willReadFrequently: true }), ca = kanvas(), cz = kanvas();
  const ke = (v, t) => new Promise((ok, no) => { const h = setTimeout(() => no(new Error('frame tidak datang di detik ' + t)), 30000); v.requestVideoFrameCallback((_, i) => { clearTimeout(h); ok(i.mediaTime); }); v.currentTime = t; }), out = [];
  for (const q of titik) {
    const ma = await ke(A, (q.f + 0.5) / 30), mz = await ke(Z, q.tz); ca.drawImage(A, 0, 0, W, H); cz.drawImage(Z, 0, 0, W, H); const x = ca.getImageData(0, 0, W, H).data, y = cz.getImageData(0, 0, W, H).data; let s = 0, mx = 0, n = 0;
    for (let i = 0; i < x.length; i += 4) { const px = (i / 4) % W, py = Math.floor(i / 4 / W); if (T && px > 796 && py > 436) continue; const d = (Math.abs(x[i] - y[i]) + Math.abs(x[i + 1] - y[i + 1]) + Math.abs(x[i + 2] - y[i + 2])) / 3; s += d; n++; if (d > mx) mx = d; }
    out.push({ k: q.k, f: q.f, ma, mz, harap: q.awal, rata: s / n, mx });
  }
  return { out, da: A.duration, dz: Z.duration };
}, { a: url(senyap), z: url(baru), titik, T });
await b.close(); const maks = (g) => Math.max(...r.out.map(g)), salah = r.out.filter((q) => (T ? q.rata > 2.5 : q.mx > 8) || Math.abs(q.mz - q.harap) > 0.002 || Math.abs(q.ma - q.f / 30) > 0.002);
console.log(`${path.basename(baru)}: ${r.da.toFixed(1)} -> ${r.dz.toFixed(1)} s, ${r.out.length} titik, selisih piksel rata-rata terbesar ${maks((q) => q.rata).toFixed(2)}/255, selisih waktu frame terbesar ${(1000 * maks((q) => Math.abs(q.mz - q.harap))).toFixed(1)} ms: ${salah.length ? 'SALAH ' + JSON.stringify(salah.slice(0, 4)) : 'SINKRON'}`); process.exit(salah.length ? 1 : 0);
