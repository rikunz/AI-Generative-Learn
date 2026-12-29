// paritas_js.cjs — sisi JavaScript uji paritas kuantisasi M38: kuantizer labs.js vs llm_mini/quantize.py.
//
// Tingkat verifikasi: [dijalankan] (Node 24, < 5 detik). Jalankan dari folder modules/m38-kuantisasi-distilasi/code/
// SESUDAH `python paritas_kuantisasi.py`:
//     node paritas_js.cjs
// Memuat assets/js/lib/lm.js, assets/models/stories260k.js, dan ../labs.js di sandbox vm (VAI.lab diganti stub),
// lalu menjalankan VAI.m38.quantMat pada data yang sama dengan Python. Lulus bila semua kode q identik dan
// |Δx^| ≤ 1e-12 (8 nilai pertama; jumlah x^ ≤ 1e-9 relatif karena urutan penjumlahan berbeda).
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const HERE = __dirname, ROOT = path.resolve(HERE, '../../..');
const ctx = { console, performance, Math, atob: (s) => Buffer.from(s, 'base64').toString('binary'), TextEncoder, TextDecoder, setTimeout };
ctx.window = ctx;
ctx.VAI = { lab() {}, registerModule() {}, css: () => '#888' };
vm.createContext(ctx);
for (const f of ['assets/js/lib/lm.js', 'assets/models/stories260k.js', 'modules/m38-kuantisasi-distilasi/labs.js']) {
  vm.runInContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), ctx, { filename: f });
}
const jsonPath = path.join(HERE, 'out', 'paritas_vektor.json');
if (!fs.existsSync(jsonPath)) { console.error('out/paritas_vektor.json belum ada: jalankan dulu  python paritas_kuantisasi.py'); process.exit(2); }
const M = ctx.VAI.m38, data = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
const m = ctx.LM.load(ctx.VAI.weights.stories260k), tl = M.tensorList(m.cfg);
const sumber = {
  vektor6: { src: data.vektor6.x[0], rows: 1, cols: 6, off: 0 },
  setengah: { src: data.setengah.x[0], rows: 1, cols: 5, off: 0 },
  wq0: Object.assign({ src: m.W.wq }, tl.find((t) => t.name === 'wq0')),
  w20: Object.assign({ src: m.W.w2 }, tl.find((t) => t.name === 'w20')),
};
let total = 0, gagal = 0, dmax = 0;
for (const [nama, s] of Object.entries(sumber)) {
  for (const [k, ref] of Object.entries(data[nama].hasil)) {
    const [, sch, b, g] = /^(sym|asym|ternary)(\d)_(\w+)$/.exec(k);
    const r = M.quantMat(s.src, s.rows, s.cols, +b, sch, g, s.off);
    let beda = 0;
    for (let i = 0; i < ref.q.length; i++) if (r.q[i] !== ref.q[i]) beda++;
    const d8 = Math.max(...ref.xhat8.map((v, i) => Math.abs(v - r.xhat[i])));
    const sum = r.xhat.reduce((a, v) => a + v, 0), dsum = Math.abs(sum - ref.sum) / Math.max(1, Math.abs(ref.sum));
    dmax = Math.max(dmax, d8);
    const ok = beda === 0 && d8 <= 1e-12 && dsum <= 1e-9 && M.fnv1a(r.q) === ref.fnv;
    total++; if (!ok) gagal++;
    console.log(`${ok ? 'ok  ' : 'GAGAL'} ${nama.padEnd(8)} ${k.padEnd(16)} kode beda ${beda}/${ref.q.length}  |Δx^| maks ${d8.toExponential(1)}  fnv ${M.fnv1a(r.q)}`);
  }
}
console.log(`\n${total - gagal}/${total} konfigurasi identik; |Δx^| maks keseluruhan ${dmax.toExponential(1)}`);
process.exit(gagal ? 1 : 0);
