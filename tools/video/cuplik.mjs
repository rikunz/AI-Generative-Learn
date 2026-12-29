/* Lihat hasil akhir sebuah video: satu cuplikan per kalimat dan per contoh suara, diambil dari MP4-nya sendiri, plus pemeriksaan suara.
     node tools/video/cuplik.mjs <aigen-….zip | nama video terpasang> [...]
   Tiap cuplikan dibandingkan dengan potret "siap" dari Colab (<video>.potret.jpg di dalam ZIP-nya, atau .work/qa/video/colab/): render yang
   rusak bisa lolos semua pemeriksaan dekode, tetapi berbeda dari potretnya.
   Hasil: .work/qa/video/akhir/<video>.jpg. Memutar video di Chrome (satu pemutar kecil, ±300 MB RAM); tidak merender apa pun. */
import fs from 'node:fs'; import path from 'node:path'; import { execFileSync } from 'node:child_process'; import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';
import { A, createCanvas, loadImage } from './panggung.mjs';
const QA = path.join(A, '.work/qa/video'), OUT = path.join(QA, 'akhir'), POTRET = path.join(QA, 'colab'), TMP = path.join(A, '.work/cache/cuplik'), KOL = 4;
if (process.argv.length < 3) { console.error('pakai: node cuplik.mjs <aigen-….zip | nama video> [...]'); process.exit(2); }
for (const d of [OUT, POTRET]) fs.mkdirSync(d, { recursive: true });

/* ---------- daftar video: [nama, mp4, dialog.js] ---------- */
const daftar = [];
for (const a of process.argv.slice(2)) {
  if (!a.endsWith('.zip')) { daftar.push([a, path.join(A, 'videos', a + '.mp4'), path.join(A, 'videos/src', a, 'dialog.js')]); continue; }
  fs.mkdirSync(TMP, { recursive: true }); execFileSync(path.join(A, '.work/venv/Scripts/python.exe'), ['-I', '-m', 'zipfile', '-e', a, TMP]);
  for (const f of fs.readdirSync(TMP)) { const v = f.slice(0, -4); if (f.endsWith('.potret.jpg')) fs.copyFileSync(path.join(TMP, f), path.join(POTRET, f)); if (f.endsWith('.mp4') && !daftar.some(([n]) => n === v)) daftar.push([v, path.join(TMP, f), path.join(TMP, v + '.dialog.js')]); }
}
for (const [v, mp4, js] of daftar) for (const f of [mp4, js]) if (!fs.existsSync(f)) { console.error(`${v}: ${f} tidak ada`); process.exit(1); }

/* ---------- periksa satu per satu ---------- */
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--allow-file-access-from-files', '--autoplay-policy=no-user-gesture-required'] });
const page = await (await browser.newContext({ viewport: { width: 640, height: 360 }, deviceScaleFactor: 1 })).newPage(); let buruk = 0;
for (const [v, mp4, js] of daftar) {
  const D = JSON.parse(fs.readFileSync(js, 'utf8').split('window.DIALOG = ')[1].trim().replace(/;$/, '')), T = [...D.kalimat.map((k) => k.mulai + 0.7 * (k.akhir - k.mulai)), ...D.putar.map((q) => (q.mulai + q.akhir) / 2)]; // urutan yang sama dengan detik_potret() di buat_video.py
  const hal = path.join(OUT, '_putar.html'); fs.writeFileSync(hal, `<body style="margin:0;background:#000"><video id=v preload=auto style="width:640px;height:360px;display:block" src="${pathToFileURL(mp4)}"></video>`); await page.goto(String(pathToFileURL(hal)));
  const [detik, w, h] = await page.evaluate(() => new Promise((ok, no) => { const e = document.getElementById('v'), s = () => ok([e.duration, e.videoWidth, e.videoHeight]); e.onerror = () => no(new Error('video rusak: ' + e.error?.message)); e.readyState >= 1 ? s() : (e.onloadedmetadata = s); }));
  const [maju, bita, hilang] = await page.evaluate(async () => { const e = document.getElementById('v'); e.muted = true; e.currentTime = 3; await e.play(); await new Promise((r) => setTimeout(r, 1500)); e.pause(); return [e.currentTime - 3, e.webkitAudioDecodedByteCount, e.getVideoPlaybackQuality().droppedVideoFrames]; });
  const L = createCanvas(640 * KOL, 360 * Math.ceil(T.length / KOL)), g = L.getContext('2d');
  for (const [i, t] of T.entries()) { await page.evaluate((t) => new Promise((ok) => { const e = document.getElementById('v'); e.onseeked = () => requestAnimationFrame(() => requestAnimationFrame(ok)); e.currentTime = t; }), t); g.drawImage(await loadImage(await page.screenshot({ type: 'jpeg', quality: 88 })), (i % KOL) * 640, Math.floor(i / KOL) * 360); }
  const f = path.join(OUT, v + '.jpg'); fs.writeFileSync(f, L.toBuffer('image/jpeg', 84)); fs.unlinkSync(hal);
  const pot = path.join(POTRET, v + '.potret.jpg'); let banding = 'potret Colab tidak ada, lihat sendiri lembarnya';
  if (fs.existsSync(pot)) { // rata-rata selisih kecerahan per petak, pada ukuran kecil supaya beda huruf dan kompresi tidak dihitung
    const kecil = (im) => { const c = createCanvas(160 * KOL, 90 * Math.ceil(T.length / KOL)), q = c.getContext('2d'); q.drawImage(im, 0, 0, c.width, c.height); return q; }, a = kecil(L), b = kecil(await loadImage(pot));
    const beda = T.map((_, i) => { const [x, y] = [(i % KOL) * 160, Math.floor(i / KOL) * 90], p = a.getImageData(x, y, 160, 90).data, r = b.getImageData(x, y, 160, 90).data; let s = 0; for (let k = 0; k < p.length; k += 4) s += Math.abs(p[k] + p[k + 1] + p[k + 2] - r[k] - r[k + 1] - r[k + 2]) / 3; return s / (p.length / 4); });
    const jauh = beda.map((d, i) => [i, d]).filter(([, d]) => d > 18); buruk += jauh.length; banding = `beda terbesar dari potret ${Math.max(...beda).toFixed(1)} dari 255` + (jauh.length ? ` — PERIKSA petak ${jauh.map(([i, d]) => `${i} (${d.toFixed(0)})`).join(', ')}` : ', cocok');
  }
  if (Math.abs(detik - D.durasi) > 0.15 || w !== 1920 || h !== 1080 || maju < 1 || !bita) buruk++;
  console.log(`${v}: ${detik.toFixed(2)} s (dialog ${D.durasi}), ${w}×${h}, diputar 1,5 s -> ${maju.toFixed(2)} s, suara terdekode ${bita} bita, frame terbuang ${hilang} · ${T.length} cuplikan -> ${f} · ${banding}`);
}
await browser.close(); fs.rmSync(TMP, { recursive: true, force: true }); process.exit(buruk ? 1 : 0);
