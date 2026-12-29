/* Periksa tata letak komposisi video tanpa Chrome dan tanpa merender videonya (±200 MB RAM, beberapa detik).
     node tools/video/intip.mjs <video>                        lembar potret: satu petak per kalimat dan per contoh suara, plus daftar masalah
     node tools/video/intip.mjs <video> --kalimat 3,4,7        kalimat tertentu saja (dengan contoh suaranya); --saat 0.5 = di bagian lain kalimatnya
     node tools/video/intip.mjs <video> --pindah               lembar pergantian adegan: tiga petak per pergantian
     node tools/video/intip.mjs <video> --besar 12.5,k3,k7@0.4,nada@0.5   frame penuh: detik, kalimat (bawaan 85%), atau contoh suara
     node tools/video/intip.mjs <video> --uji                  cetak window.UJI (angka yang tampil atau diucapkan)
     node tools/video/intip.mjs <video> --banding <potret.jpg>  selisih tiap petak dari potret Colab (dialog.js harus yang dari Colab)
   Hasilnya di .work/qa/video/. Masalah yang dicari: teks bertumpuk, keluar dari area aman, terlalu kecil, koordinat rusak, dialog.js
   atau contoh.js yang sudah basi. Gambarnya dari panggung.mjs, sama persis dengan yang dirender di Colab. */
import fs from 'node:fs'; import path from 'node:path';
import { A, CTX, createCanvas, loadImage, muat } from './panggung.mjs';
const arg = process.argv.slice(2), ada = (n) => arg.includes('--' + n), ops = (n) => (ada(n) ? arg[arg.indexOf('--' + n) + 1] : null), nama = arg[0];
if (!nama || nama.startsWith('--')) { console.error(fs.readFileSync(import.meta.filename, 'utf8').split('*/')[0]); process.exit(2); }

/* ---------- catat setiap teks di canvas gambar ---------- */
let CATAT = null; const tulis = CTX.fillText;
CTX.fillText = function (s, x, y, ...r) {
  if (CATAT && this.canvas === CATAT.cv) { const m = this.measureText(String(s)), t = this.getTransform(), kiri = x - m.actualBoundingBoxLeft, z = +/([\d.]+)px/.exec(this.font)[1]; const P = [[kiri, y - m.actualBoundingBoxAscent], [x + m.actualBoundingBoxRight, y + m.actualBoundingBoxDescent]].map(([a, b]) => [t.a * a + t.c * b + t.e, t.b * a + t.d * b + t.f]);
    CATAT.teks.push({ s: String(s), al: this.globalAlpha, z: z * Math.hypot(t.a, t.b), x1: Math.min(P[0][0], P[1][0]), x2: Math.max(P[0][0], P[1][0]), y1: Math.min(P[0][1], P[1][1]), y2: Math.max(P[0][1], P[1][1]), rusak: ![x, y].every(Number.isFinite) }); }
  return tulis.call(this, s, x, y, ...r);
};
const gagal = (apa, e) => { console.error(`GAGAL ${apa}:\n${(e.stack || String(e)).split('\n').slice(0, 5).join('\n')}`); process.exit(1); };
const t0 = performance.now(); let P; try { P = muat(nama); } catch (e) { gagal('memuat komposisi', e); }
const { G, dasar: DASAR } = P, muatnya = (performance.now() - t0) / 1000;
if (ada('uji')) { console.log(JSON.stringify(P.UJI, null, 1)); process.exit(0); }
async function frame(t) { CATAT = { cv: P.cv, teks: [] }; try { const k = await P.frame(t); return [...CATAT.teks, ...k]; } catch (e) { return gagal(`menggambar detik ${t.toFixed(2)}`, e); } finally { CATAT = null; } }

/* ---------- periksa ---------- */
const MASALAH = new Map(), lapor = (s, di) => { if (!MASALAH.has(s)) MASALAH.set(s, di); };
function periksa(X, di) {
  X = X.filter((q) => q.al > 0.35 && q.s.trim());
  for (const q of X) { const n = `"${q.s.slice(0, 46)}"`; if (q.rusak) lapor(`koordinat rusak: ${n}`, di); if (q.x1 < 40 || q.x2 > 1884) lapor(`keluar tepi kiri/kanan (${Math.round(q.x1)}–${Math.round(q.x2)}): ${n}`, di); if (q.y2 > 832) lapor(`masuk area teks berjalan (y ${Math.round(q.y2)}): ${n}`, di); if (q.y1 < 100) lapor(`terlalu atas (y ${Math.round(q.y1)}): ${n}`, di); if (q.z < 21) lapor(`huruf terlalu kecil (${q.z.toFixed(0)} px): ${n}`, di); }
  for (let a = 0; a < X.length; a++) for (let b = a + 1; b < X.length; b++) { const p = X[a], q = X[b], w = Math.min(p.x2, q.x2) - Math.max(p.x1, q.x1), h = Math.min(p.y2, q.y2) - Math.max(p.y1, q.y1); if (w > 3 && h > 3 && (w * h) / Math.min((p.x2 - p.x1) * (p.y2 - p.y1), (q.x2 - q.x1) * (q.y2 - q.y1)) > 0.1) lapor(`teks bertumpuk: "${p.s.slice(0, 40)}" × "${q.s.slice(0, 40)}"`, di); }
}
{ // dialog.js dan contoh.js harus dibuat dari naskah dan WAV yang sekarang
  const dir = path.join(A, 'videos/src', nama), N = JSON.parse(fs.readFileSync(path.join(dir, 'naskah.json'), 'utf8')), K = N.adegan.flatMap((a) => a.kalimat.map((k) => k.replace(/^narator: /, '').replace(/(\s*\[[^\]]*\])+$/, '')));
  if (K.length !== G.kalimat.length || K.some((k, i) => k !== G.kalimat[i].teks)) lapor('naskah.json sudah berubah: jalankan suara.py pratinjau lagi', 'dialog.js');
  const js = path.join(dir, 'contoh.js'), umur = fs.existsSync(js) ? fs.statSync(js).mtimeMs : 0; for (const [n, c] of Object.entries(N.contoh || {})) { const f = c.berkas || `suara/${n}.wav`, w = path.join(dir, f); if (fs.existsSync(w) && fs.statSync(w).mtimeMs > umur) lapor(`${f} lebih baru: jalankan suara.py pratinjau lagi`, 'contoh.js'); }
}

/* ---------- daftar petak ---------- */
const saat = +(ops('saat') ?? 0.85), diKalimat = (i, u) => G.kalimat[i].mulai + u * (G.kalimat[i].akhir - G.kalimat[i].mulai), diBunyi = (q, u) => q.mulai + u * (q.akhir - q.mulai), KOL = 4, lw = 640, lh = 360, keluar = path.join(A, '.work/qa/video'); fs.mkdirSync(keluar, { recursive: true });
const pilih = ops('kalimat') ? ops('kalimat').split(',').map(Number) : G.kalimat.map((_, i) => i), PINDAH = G.kalimat.flatMap((q, i) => (i && q.adegan !== G.kalimat[i - 1].adegan ? [[i, [q.mulai - 0.7, q.mulai - 0.42, q.mulai - 0.1]]] : [])); // sesaat sebelum, di tengah, dan sesudah pergantian adegan
let petak = pilih.flatMap((i) => [{ t: diKalimat(i, saat), label: String(i), cek: [diKalimat(i, 0.12), diKalimat(i, 0.45)] }, ...G.putar.filter((q) => q.kalimat === i).map((q) => ({ t: diBunyi(q, 0.6), label: '♪ ' + q.nama, cek: [diBunyi(q, 0.1), diBunyi(q, 0.97), q.akhir + 0.2] }))]);
if (ada('pindah')) petak = PINDAH.flatMap(([i, T]) => T.map((t, k) => ({ t, label: `${i - 1}→${i} ${'abc'[k]}`, cek: [] })));

if (ops('besar')) for (const s of ops('besar').split(',')) {
  const [a, u] = s.split('@'), q = G.putar.find((v) => v.nama === a), t = q ? diBunyi(q, +(u ?? 0.6)) : /^k\d+$/.test(a) ? diKalimat(+a.slice(1), +(u ?? 0.85)) : +a; if (!Number.isFinite(t)) gagal('membaca --besar', new Error(`"${s}" bukan detik, k<nomor kalimat>, atau nama contoh`));
  periksa(await frame(t), `detik ${t.toFixed(1)}`); const f = path.join(keluar, `${nama}-${s.replace('@', '_')}.jpg`); fs.writeFileSync(f, DASAR.toBuffer('image/jpeg', 88)); console.log(`${f} · detik ${t.toFixed(2)}`);
} else {
  const banding = ops('banding') && (await loadImage(ops('banding')));
  if (banding) petak = [...G.kalimat.map((_, i) => ({ t: diKalimat(i, 0.7), label: String(i), cek: [] })), ...G.putar.map((q) => ({ t: diBunyi(q, 0.5), label: '♪ ' + q.nama, cek: [] }))]; // urutan dan saat yang sama dengan detik_potret() di buat_video.py
  const L = createCanvas(lw * KOL, lh * Math.ceil(petak.length / KOL)), lg = L.getContext('2d'), beda = [];
  for (const [n, q] of petak.entries()) { const x = (n % KOL) * lw, y = Math.floor(n / KOL) * lh, di = `${/^\d+$/.test(q.label) ? 'kalimat ' : ''}${q.label}`; for (const t of q.cek) periksa(await frame(t), `${di} (${t.toFixed(1)} s)`); periksa(await frame(q.t), `${di} (${q.t.toFixed(1)} s)`); lg.imageSmoothingQuality = 'high'; lg.drawImage(DASAR, x, y, lw - (banding ? 0 : 4), lh - (banding ? 0 : 4));
    if (banding) { const kecil = (im) => { const c = createCanvas(160, 90), k = c.getContext('2d'); k.drawImage(im, x, y, lw, lh, 0, 0, 160, 90); return k.getImageData(0, 0, 160, 90).data; }, p = kecil(L), r = kecil(banding); let s = 0; for (let k = 0; k < p.length; k += 4) s += Math.abs(p[k] + p[k + 1] + p[k + 2] - r[k] - r[k + 1] - r[k + 2]) / 3; beda.push(s / (p.length / 4)); }
    else { lg.font = '800 22px Inter'; lg.fillStyle = '#f6c445'; lg.textAlign = 'right'; lg.fillText(q.label, x + lw - 14, y + 28); } }
  if (!banding && !ada('pindah') && !ops('kalimat')) for (const [i, T] of PINDAH) for (const t of T) periksa(await frame(t), `pergantian ke kalimat ${i} (${t.toFixed(1)} s)`);
  const f = path.join(keluar, nama + (banding ? '.banding' : ada('pindah') ? '.pindah' : ops('kalimat') ? '.sebagian' : '') + '.jpg'); fs.writeFileSync(f, L.toBuffer('image/jpeg', 84)); console.log(`${f} · ${petak.length} petak · ${G.kalimat.length} kalimat, ${G.putar.length} contoh diputar · ${G.durasi} s · dimuat ${muatnya.toFixed(1)} s`); if (banding) console.log('beda dari potret Colab (0-255):', beda.map((d) => d.toFixed(1)).join(' '));
}
if (muatnya > 10) lapor(`memuat ${muatnya.toFixed(1)} s, paling lama 10 s`, 'komposisi');
console.log(MASALAH.size ? `${MASALAH.size} masalah:\n` + [...MASALAH].map(([s, d]) => `  ${d}: ${s}`).join('\n') : 'tata letak: tidak ada masalah');
