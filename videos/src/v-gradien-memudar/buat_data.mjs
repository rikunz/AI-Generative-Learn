/* node videos/src/v-gradien-memudar/buat_data.mjs -> data.js
   Tiga deret angka dari inti lab M08 (modules/m08-rnn-lstm/labs.js, VAI.m08.core), supaya gambarnya sama dengan lab dan tabel modul:
     jejak : jarak ingatan kalimat "kucing yang ..." dan "anjing yang ..." di tiap langkah (RNN 6 angka, bobot acak tetap)
     rnn16 : log10 norma dh_T/dh_t untuk jarak 1..60, RNN tanh 16 angka, bobot ortogonal x 0,9
     lstm  : log10 norma dc_T/dc_t untuk jarak 1..60, LSTM 16 angka, bias forget gate 3 */
import fs from 'node:fs'; import path from 'node:path'; import vm from 'node:vm'; import { fileURLToPath } from 'node:url';
const sini = path.dirname(fileURLToPath(import.meta.url)), akar = path.resolve(sini, '../../..'), W = { console, VAI: {} };
W.window = W.self = W.globalThis = W; vm.createContext(W);
for (const f of ['assets/js/lib/nn.js', 'assets/js/lib/img.js', 'assets/js/lib/txt.js', 'modules/m08-rnn-lstm/labs.js']) vm.runInContext(fs.readFileSync(path.join(akar, f), 'utf8'), W, { filename: f });
const { unroll, jac } = W.VAI.m08.core, jalan = (s) => unroll.run(s.split(' ')), bulat = (V, d) => Array.from(V, (v) => +v.toFixed(d));
const DATA = {
  jejak: bulat(unroll.dist(jalan('kucing yang makan nasi itu mengeong .'), jalan('anjing yang makan nasi itu menggonggong .')).slice(0, 5), 4),
  rnn16: bulat(jac.rnn({ s: 0.9, xs: 1, mode: 'orto' }).lg, 5),
  lstm: bulat(jac.lstm(3).lg, 5),
};
fs.writeFileSync(path.join(sini, 'data.js'), `// Dibuat buat_data.mjs dari inti lab M08. Jangan diedit manual.\nwindow.DATA = ${JSON.stringify(DATA)};\n`);
const pada = (V, d) => (10 ** V[d - 1]).toExponential(3);
console.log('jejak', DATA.jejak.join(' '), '(modul: 1,82 1,03 0,40 0,12 0,05)');
console.log('rnn16 jarak 1, 5, 10, 20, 60:', [1, 5, 10, 20, 60].map((d) => pada(DATA.rnn16, d)).join(' '), '(modul: 0,898 0,053 3,0e-3 1,0e-5 7,9e-15)');
console.log('lstm jarak 10, 30, 60:', [10, 30, 60].map((d) => pada(DATA.lstm, d)).join(' '), '(modul: 0,981 1,050 1,081); terkecil', (10 ** Math.min(...DATA.lstm)).toFixed(3), 'terbesar', (10 ** Math.max(...DATA.lstm)).toFixed(3));
