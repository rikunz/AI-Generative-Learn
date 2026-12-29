// Perbarui poster dari video jadi:  node tools/poster.mjs [--senyap] [id ...]      --senyap: ambil framenya dari .work/video-senyap/<id>.mp4
// Detiknya dibaca dari garis kemajuan merah muda di dasar poster lama, lalu frame yang sama diambil dari videos/<id>.mp4 lewat campur.json.
import { chromium } from 'playwright-core'; import fs from 'node:fs'; import path from 'node:path';
const A = path.resolve(import.meta.dirname, '..'), url = (f) => 'file:///' + encodeURI(path.join(A, f).replace(/\\/g, '/')), semua = fs.readdirSync(path.join(A, 'videos/poster')).filter((f) => /^v-.*\.png$/.test(f)).map((f) => f.slice(0, -4)), SENYAP = process.argv.includes('--senyap'), arg = process.argv.slice(2).filter((a) => !a.startsWith('--')), ids = arg.length ? arg : semua;
const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--allow-file-access-from-files', '--mute-audio'] });
for (const id of ids) {
  const cj = path.join(A, `.work/suara/${id}/campur.json`), cum = [0]; if (!SENYAP && !fs.existsSync(cj)) { console.log(`${id}: belum bersuara, dilewati`); continue; } const D = +fs.readFileSync(path.join(A, `videos/src/${id}/index.html`), 'utf8').match(/data-duration="([\d.]+)"/)[1]; for (const [c, d] of SENYAP ? [[Math.round(D * 30), 3000]] : JSON.parse(fs.readFileSync(cj, 'utf8')).langkah) for (let i = 0; i < c; i++) cum.push(cum.at(-1) + d / 90000);
  const simpan = path.join(A, `.work/poster-lama/${id}.png`); fs.mkdirSync(path.dirname(simpan), { recursive: true }); if (!fs.existsSync(simpan)) fs.copyFileSync(path.join(A, `videos/poster/${id}.png`), simpan);
  const p = await b.newPage(); await p.goto(url('tools/package.json'));
  const r = await p.evaluate(async ({ poster, baru, cum, D }) => {
    const W = 1920, H = 1080, k = () => Object.assign(document.createElement('canvas'), { width: W, height: H }).getContext('2d', { willReadFrequently: true }), batas = (kerja, apa) => new Promise((ok, no) => { const h = setTimeout(() => no(new Error(apa + ' tidak selesai dalam 30 detik')), 30000); kerja((x) => { clearTimeout(h); ok(x); }, no); });
    const g = new Image(); g.src = poster; await g.decode(); const a = k(); a.drawImage(g, 0, 0, W, H); const G = a.getImageData(0, H - 3, W, 1).data; let x = 0; while (x < W && G[4 * x] > 180 && G[4 * x + 1] < 140 && G[4 * x + 2] > 120) x++; if (!x) throw new Error('garis kemajuan tidak ditemukan di poster lama');
    const f = Math.min(cum.length - 2, Math.round(x / W * D * 30)), t = (cum[f] + cum[f + 1]) / 2, v = document.createElement('video'); v.muted = true; v.preload = 'auto';
    await batas((ok, no) => { v.oncanplay = ok; v.onerror = () => no(new Error('gagal memuat ' + baru)); v.src = baru; }, 'memuat video'); await batas((ok) => { v.requestVideoFrameCallback(ok); v.currentTime = t; }, 'mengambil frame');
    const c = k(); c.drawImage(v, 0, 0); const P = a.getImageData(0, 0, W, H).data, Q = c.getImageData(0, 0, W, H).data; let s = 0, n = 0; for (let i = 0; i < P.length; i += 4) { const q = i / 4; if (q % W > 1580 && q / W > 860) continue; s += Math.abs(P[i] - Q[i]) + Math.abs(P[i + 1] - Q[i + 1]) + Math.abs(P[i + 2] - Q[i + 2]); n += 3; }
    return { beda: s / n, asal: f / 30, t, png: c.canvas.toDataURL('image/png').split(',')[1] };
  }, { poster: url(`.work/poster-lama/${id}.png`), baru: url(SENYAP ? `.work/video-senyap/${id}.mp4` : `videos/${id}.mp4`), cum, D });
  await p.close(); fs.writeFileSync(path.join(A, `videos/poster/${id}.png`), Buffer.from(r.png, 'base64')); console.log(`${id}: poster dari detik ${r.t.toFixed(1)} (asal ${r.asal.toFixed(2)}, selisih ${r.beda.toFixed(2)}/255)`);
}
await b.close();
