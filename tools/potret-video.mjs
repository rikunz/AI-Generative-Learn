// Montase beberapa frame MP4:  node tools/potret-video.mjs <video.mp4> <detik,detik,…> <keluaran.jpg> [kolom=2] [lebar=960] [x,y,w,h potongan]
import { chromium } from 'playwright-core'; import path from 'node:path';
const [, , f, ts, out, kol = '2', lebar = '960', potong = '0,0,1920,1080'] = process.argv, T = ts.split(',').map(Number), [x, y, w, h] = potong.split(',').map(Number), W = +lebar, H = Math.round(W * h / w), K = Math.min(+kol, T.length);
const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--allow-file-access-from-files', '--mute-audio'] }), p = await b.newPage({ viewport: { width: W * K, height: H * Math.ceil(T.length / K) } }), u = 'file:///' + encodeURI(path.resolve(f).replace(/\\/g, '/'));
await p.goto('file:///' + encodeURI(path.resolve(import.meta.dirname, 'package.json').replace(/\\/g, '/')));
await p.evaluate(async ({ u, T, x, y, w, h, W, H, K }) => {
  document.body.innerHTML = ''; document.body.style.margin = 0; const v = document.createElement('video'); v.muted = true; v.preload = 'auto'; v.src = u; await new Promise((ok, no) => { v.oncanplay = ok; v.onerror = () => no(new Error('gagal memuat ' + u)); });
  const c = Object.assign(document.createElement('canvas'), { width: W * K, height: H * Math.ceil(T.length / K) }); document.body.append(c); const g = c.getContext('2d'); g.imageSmoothingQuality = 'high';
  for (const [i, t] of T.entries()) { await new Promise((ok, no) => { const h = setTimeout(() => no(new Error('frame tidak datang di detik ' + t)), 30000); v.requestVideoFrameCallback(() => { clearTimeout(h); ok(); }); v.currentTime = Math.min(t, v.duration - .05); }); g.drawImage(v, x, y, w, h, (i % K) * W, Math.floor(i / K) * H, W, H); }
}, { u, T, x, y, w, h, W, H, K });
await p.screenshot({ path: out, type: 'jpeg', quality: 88 }); await b.close(); console.log(out);
