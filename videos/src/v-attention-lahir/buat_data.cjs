// Bangkitkan data.js video v-attention-lahir dari sidecar riset R09 (jangan sunting data.js tangan).
// Jalankan: node videos/src/v-attention-lahir/buat_data.cjs
const fs = require('fs'), path = require('path');
const R = JSON.parse(fs.readFileSync(path.join(__dirname, '../../../research/data/R09-seq2seq-attention.json'), 'utf8'));
const out = {
  _sumber: 'research/data/R09-seq2seq-attention.json: bahdanau_fig2 (koordinat vektor Gambar 2, bukan tabel resmi paper), attention_contoh, garis_waktu',
  fig2: Object.fromEntries(Object.entries(R.bahdanau_fig2.series).map(([k, v]) => [k, v.map((p) => p[1])])),
  contoh: R.attention_contoh,
  waktu: R.garis_waktu.items,
};
fs.writeFileSync(path.join(__dirname, 'data.js'), '/* DIBANGKITKAN oleh buat_data.cjs dari sidecar R09. Jangan disunting tangan. */\nwindow.V09 = ' + JSON.stringify(out) + ';\n');
console.log('data.js ditulis:', Object.keys(out.fig2).join(', '), '| waktu', out.waktu.length);
