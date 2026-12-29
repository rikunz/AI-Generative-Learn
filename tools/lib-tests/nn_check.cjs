// Uji NN.mlp (assets/js/lib/nn.js) terhadap PyTorch (nn_ref.py): forward, gradien MSE, AdamW, leaky ReLU slope 0,01,
// dan dropout terbalik (mask yang sama dikirim ke torch). Juga sifat statistik dropout dan mode eval.
// Jalankan dari akar proyek: node tools/lib-tests/nn_check.cjs
const path = require('path'), { execFileSync } = require('child_process');
const G = require('./load.cjs')('nn');
const { NN } = G, ROOT = path.resolve(__dirname, '../..');
let fail = 0, nCheck = 0;
const ok = (cond, msg, extra) => { nCheck++; if (!cond) { fail++; console.log('  GAGAL:', msg, extra === undefined ? '' : JSON.stringify(extra).slice(0, 300)); } };
const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i]) / Math.max(1, Math.abs(b[i]))), 0);
const A = (x) => Array.from(x);
ok(typeof G.IMG === 'undefined', 'NN.mlp diuji tanpa img.js');

const r = NN.rng(5), randn = (n) => Float32Array.from({ length: n }, () => r.normal()), cases = [], nets = [];
for (const act of ['silu', 'tanh', 'relu', 'gelu', 'lrelu', 'sigmoid']) {
  const net = NN.mlp([3, 8, 8, 2], { act, seed: 4 }), X = randn(15), T = randn(10);
  cases.push({ act, slope: 0.01, sizes: net.sizes, W: net.layers.map((L) => A(L.W)), b: net.layers.map((L) => A(L.b)), X: A(X), T: A(T), adamw: act === 'silu' ? { lr: 0.01, betas: [0.9, 0.999], eps: 1e-8, weight_decay: 0.1 } : null });
  nets.push({ net, X, T, kind: act });
}
{ // dropout p = 0,5 pada leaky ReLU slope 0,1: mask dari forward JS dikirim ke torch
  const net = NN.mlp([4, 16, 16, 3], { act: 'lrelu', slope: 0.1, seed: 9, dropout: 0.5 }), X = randn(24), T = randn(18);
  const W0 = net.layers.map((L) => A(L.W)), b0 = net.layers.map((L) => A(L.b));
  net.forward(X, 6);
  cases.push({ act: 'lrelu', slope: 0.1, sizes: net.sizes, W: W0, b: b0, X: A(X), T: A(T), masks: net.layers.slice(0, -1).map((L) => A(L.mask)) });
  nets.push({ net, X, T, kind: 'dropout', reuse: true });
}
const ref = JSON.parse(execFileSync(path.join(ROOT, '.work/venv/Scripts/python.exe'), [path.join(__dirname, 'nn_ref.py')], { input: JSON.stringify({ cases }), maxBuffer: 64 << 20, encoding: 'utf8' }));

nets.forEach(({ net, X, T, kind, reuse }, i) => {
  const Y = reuse ? net.layers[net.layers.length - 1].a : net.forward(X), { loss, grad } = NN.mse(Y, T);
  net.zero(); net.backward(grad);
  const R = ref[i];
  ok(maxDiff(A(Y), R.Y) < 2e-5 && Math.abs(loss - R.loss) < 2e-5, `${kind}: forward dan loss = torch`, [maxDiff(A(Y), R.Y), loss, R.loss]);
  const gw = maxDiff(net.layers.flatMap((L) => A(L.gW)), R.gW.flat()), gb = maxDiff(net.layers.flatMap((L) => A(L.gb)), R.gb.flat());
  ok(gw < 2e-5 && gb < 2e-5, `${kind}: gradien = torch`, [gw, gb]);
  if (cases[i].adamw) { net.adam({ lr: 0.01, wd: 0.1 }); const d = maxDiff(net.layers.flatMap((L) => A(L.W)), R.W1.flat()); ok(d < 2e-6, `${kind}: satu langkah AdamW = torch.optim.AdamW`, d); }
});

{ // sifat dropout
  const net = NN.mlp([10, 400, 2], { act: 'relu', seed: 1, dropout: 0.3 }), X = Float32Array.from({ length: 10 * 50 }, (_, k) => Math.sin(k));
  net.forward(X, 50); const m = net.layers[0].mask, zeros = m.filter((v) => v === 0).length / m.length, mean = m.reduce((a, b) => a + b, 0) / m.length;
  ok(Math.abs(zeros - 0.3) < 0.01 && Math.abs(mean - 1) < 0.02 && m.every((v) => v === 0 || Math.abs(v - 1 / 0.7) < 1e-6), 'dropout: fraksi nol ≈ p, skala 1/(1−p), rata-rata mask ≈ 1', [zeros, mean]);
  const Ye = A(net.eval().forward(X, 50)), plain = NN.mlp([10, 400, 2], { act: 'relu', seed: 1 }), Yp = A(plain.forward(X, 50));
  ok(maxDiff(Ye, Yp) === 0 && net.layers[0].dropped === false, 'eval(): tanpa dropout, sama dengan jaringan tanpa dropout');
  ok(net.train().training === true, 'train() mengembalikan mode training');
}
ok(NN.act('lrelu')(-2) === -0.02 && NN.act('lrelu', 0.2)(-2) === -0.4, 'NN.act lrelu slope default 0,01 dan bisa diatur');

console.log(fail ? `\n${fail} dari ${nCheck} pemeriksaan GAGAL` : `\nsemua ${nCheck} pemeriksaan lolos`);
process.exitCode = fail ? 1 : 0;
