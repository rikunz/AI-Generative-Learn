/* Hitung ulang setiap "a × b = c" yang tertulis di layar video, dengan angka persis seperti yang dibaca penonton.
     node tools/video/hitung.mjs [video ...] [--semua]        (tanpa nama = semua video canvas; --semua = tampilkan juga yang cocok)
   Melaporkan hasil yang tidak cocok bila dihitung dari angka yang tampil (misalnya 0,98 × 0,8 = 0,79: aslinya 0,982 × 0,8).
   Tidak bisa memeriksa tabel (kolom tanpa tanda "=") dan rumus KaTeX. */
import fs from 'node:fs'; import path from 'node:path'; import vm from 'node:vm';
import { A, CTX, muat } from './panggung.mjs';
const arg = process.argv.slice(2), SEMUA = arg.includes('--semua'), S = path.join(A, 'videos/src'), pil = arg.filter((a) => !a.startsWith('--')), V = pil.length ? pil : fs.readdirSync(S).filter((v) => fs.existsSync(path.join(S, v, 'naskah.json')) && fs.readFileSync(path.join(S, v, 'naskah.json'), 'utf8').includes('"adegan"') && fs.existsSync(path.join(S, v, 'dialog.js')));
let CAT = null, cv = null; const tulis = CTX.fillText;
CTX.fillText = function (s, x, y, ...r) { if (CAT && this.canvas === cv && String(s).trim()) { const m = this.measureText(String(s)), t = this.getTransform(), a = x - m.actualBoundingBoxLeft, b = x + m.actualBoundingBoxRight; CAT.push({ s: String(s).trim(), al: this.globalAlpha, x1: t.a * a + t.e, x2: t.a * b + t.e, y: t.d * y + t.f, z: +/([\d.]+)px/.exec(this.font)[1] * t.a }); } return tulis.call(this, s, x, y, ...r); };
const N = String.raw`(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?`, angka = (s) => +s.replace(/\./g, '').replace(',', '.');
/** nilai sebuah ekspresi teks, atau null bila bukan hitungan */
const nilai = (e) => { let s = ' ' + e.replace(/[−–]/g, '-') + ' '; if (!/[+\-×·÷/√²^]/.test(s.replace(/^\s*[-+]/, ''))) return null;
  s = s.replace(new RegExp(N, 'g'), (n) => ` ${angka(n)} `).replace(/½/g, '(1/2)').replace(/[×·]/g, '*').replace(/÷/g, '/').replace(/²/g, '**2').replace(/e\s*\^/g, ' Math.exp').replace(/\^/g, '**').replace(/√\s*\(/g, ' Math.sqrt(').replace(/√\s*([\d.]+)/g, ' Math.sqrt($1)').replace(/\(\s*-\s*([\d.]+)\s*\)/g, '(-$1)');
  if (/[a-zA-Zα-ωΑ-Ωσμεβ?…]/.test(s.replace(/Math\.(exp|sqrt)/g, ''))) return null; try { const v = vm.runInNewContext(s); return Number.isFinite(v) ? v : null; } catch { return null; } };
const MAT = /(?:e\s*\^|[\d.,()+\-−–×·÷/√²½^\s])+$/; // bagian hitungan di ujung kiri tanda =
const uji = (baris) => { const out = [], P = baris.replace(/\s*\|\s*(?=[=→])/g, ' ').replace(/([+\-−×·÷/(])\s*\|\s*/g, '$1 ').replace(/\s*\|\s*([+\-−×·÷/)])/g, ' $1').split(/\s*[=→]\s*/); for (let i = 0; i + 1 < P.length; i++) { const kanan = new RegExp(`^([-−+]?)\\s*(${N})`).exec(P[i + 1]); if (!kanan) continue; const d = (kanan[2].split(',')[1] || '').length, h = angka(kanan[2]) * (/[-−]/.test(kanan[1]) ? -1 : 1);
    const m = MAT.exec(P[i]), kiri = m ? m[0].trim().replace(/^[).,\s]+/, '').split(/(?<=[\d)²])\s+(?=[\d(√½])/).pop() : '', v = kiri ? nilai(kiri) : null; if (v == null) continue; const kali = /^[\s\d.,+\-−]*(miliar|juta|ribu)/.test(P[i + 1]) ? null : 1; if (!kali) continue; out.push({ e: `${kiri.trim()} = ${kanan[0]}`, v, ok: Math.abs(v - h) <= 0.5 * 10 ** -d + 1e-9 }); }
  for (const m of baris.matchAll(new RegExp(`([\\d.,()+\\-−×·÷/√²½\\se^]*[×÷+/√²][\\d.,()+\\-−×·÷/√²½\\se^]*)\\s*\\|\\s*([-−]?)(${N})`, 'g'))) { // baris tabel: hitungan di kiri, hasil di kolom kanan tanpa tanda "="; hanya beda kecil yang dilaporkan
    const v = nilai(m[1].trim()), d = (m[3].split(',')[1] || '').length, h = angka(m[3]) * (m[2] ? -1 : 1); if (v == null || !h) continue; const b = Math.abs(v - h); if (b <= 0.5 * 10 ** -d + 1e-9) out.push({ e: `${m[1].trim()} | ${m[2]}${m[3]}`, v, ok: true }); else if (b / Math.abs(h) < 0.1) out.push({ e: `${m[1].trim()} | ${m[2]}${m[3]}`, v, ok: false }); }
  return out; };
let total = 0, salah = 0;
for (const nama of V) { const P = muat(nama), L = new Map(); cv = P.cv;
  for (const [i, k] of P.G.kalimat.entries()) for (const u of [0.35, 0.6, 0.85, 1.03]) { CAT = []; await P.frame(k.mulai + u * (k.akhir - k.mulai)); const X = CAT.filter((q) => q.al > 0.75).sort((a, b) => a.y - b.y || a.x1 - b.x1), G = []; CAT = null;
    for (const q of X) { const g = G.find((g) => Math.abs(g.y - q.y) < 0.35 * Math.min(g.z, q.z) && !g.t.some((r) => Math.min(r.x2, q.x2) - Math.max(r.x1, q.x1) > 4)); g ? g.t.push(q) : G.push({ y: q.y, z: q.z, t: [q] }); }
    for (const g of G) { g.t.sort((a, b) => a.x1 - b.x1); let s = '', x = null; for (const q of g.t) { s += (x == null ? '' : q.x1 - x > 2.6 * q.z ? '  |  ' : ' ') + q.s; x = q.x2; } for (const h of uji(s)) if (!L.has(h.e)) L.set(h.e, { ...h, i }); } }
  const B = [...L.values()].filter((h) => !h.ok); total += L.size; salah += B.length; console.log(`${nama}: ${L.size} hitungan, ${B.length} tidak cocok`); for (const h of SEMUA ? L.values() : B) console.log(`   ${h.ok ? 'ok   ' : 'BEDA '} kalimat ${h.i}: ${h.e}   (dari angka yang tampil: ${+h.v.toPrecision(5)})`.replace(/\.(?=\d+\)$)/, ',')); }
console.log(`jumlah: ${total} hitungan, ${salah} tidak cocok`);
