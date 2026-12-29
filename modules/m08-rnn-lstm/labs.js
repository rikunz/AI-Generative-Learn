/* =========================================================================
   M08 · Neural Language Model, RNN, LSTM & GRU — lab interaktif + selftest.
   Inti komputasi ada di VAI.m08.core (bisa diuji di Node tanpa DOM); UI tiap lab memanggilnya.
   Sumber angka: dihitung di browser (NN.mlp, TXT.mini/TXT.ngram, IMG.rng, IMG.la.svd, GRU+BPTT di bawah)
   atau rekaman run mainan riset R08 (berlabel). Vektor uji: research/R08-rnn-lstm.md §7 dan code/*.py.
   Library kursus belum punya NN.rnn, jadi GRU tingkat karakter + BPTT + Adam ditulis di sini dan dicek
   paritasnya terhadap nn.GRU + nn.Linear PyTorch (code/gru_paritas.py) di selftest.
   ========================================================================= */
(function () {
  'use strict';
  const M = (VAI.m08 = VAI.m08 || {});
  const core = (M.core = {});
  const W8 = typeof window !== 'undefined' ? window : globalThis;
  const RNG = (seed) => (W8.IMG && W8.IMG.rng ? W8.IMG.rng(seed) : W8.NN.rng(seed));
  const { sqrt, exp, log, tanh, abs, max, min, floor, LN2 } = Math;
  const sig = (z) => 1 / (1 + exp(-z));

  /* ---------- format angka gaya Indonesia ---------- */
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }).replace(/^-/, '−');
  const nfx = (v, d = 3) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d }).replace(/^-/, '−');
  /** angka kecil/besar → 3,0·10⁻³; dari log10 bila diberi lg */
  const sci = (v, d = 1, lg) => {
    let sg = '';
    if (lg == null) { if (v === 0) return '0'; if (!isFinite(v)) return '∞'; if (v < 0) sg = '−'; lg = Math.log10(abs(v)); }
    if (lg < -300) return '< 10⁻³⁰⁰';
    if (lg >= -2 && lg < 4) { const x = 10 ** lg; return sg + nf(x, x < 0.1 ? 4 : x < 10 ? 3 : 1); }
    let e = floor(lg), m = 10 ** (lg - e);
    if (+m.toFixed(d) >= 10) { m /= 10; e += 1; }
    return sg + m.toFixed(d).replace('.', ',') + '·10' + String(e).split('').map((c) => SUP[c]).join('');
  };
  /** versi HTML untuk readout: 3,0·10<sup>−3</sup> (superskrip Unicode terlalu kecil di font mono tebal) */
  const sciH = (v, d = 1, lg) => sci(v, d, lg).replace(/10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)$/, (_, e) => '10<sup>' + Array.from(e, (ch) => (ch === '⁻' ? '−' : String('⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(ch)))).join('') + '</sup>');
  M.fmt = { nf, nfx, sci, sciH };
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c="${n}"]`), r: (n) => el.querySelector(`[data-role="${n}"]`) });
  const onVisible = (el, cb) => { if (typeof IntersectionObserver === 'undefined') return; new IntersectionObserver((e) => cb(e[e.length - 1].isIntersecting)).observe(el); };

  /* =====================================================================
     INTI 1 — NPLM Bengio (lab-nplm): NN.mlp + tabel embedding C, resep R08 §7.1
     ===================================================================== */
  core.nplm = (() => {
    const V = 88, H = 64, BS = 128, LR = 0.01;
    const corp = {}, ex = {};
    const corpus = (n, seed) => (corp[n + ':' + seed] = corp[n + ':' + seed] || W8.TXT.mini.corpus(n, seed));
    /** contoh (konteks ctx token, target) per posisi; kalimat dipad <s> di depan, target termasuk </s> */
    const examples = (n, seed, ctx) => {
      const key = n + ':' + seed + ':' + ctx;
      if (ex[key]) return ex[key];
      const S = corpus(n, seed), ID = new Map(W8.TXT.mini.VOCAB.map((w, i) => [w, i])), X = [], Y = [], si = [], pos = [];
      S.forEach((s, k) => { const t = Array(ctx).fill('<s>').concat(s, ['</s>']); for (let i = ctx; i < t.length; i++) { for (let q = i - ctx; q < i; q++) X.push(ID.get(t[q])); Y.push(ID.get(t[i])); si.push(k); pos.push(i - ctx); } });
      return (ex[key] = { X: Int32Array.from(X), Y: Int32Array.from(Y), si: Int32Array.from(si), pos: Int32Array.from(pos), n: Y.length, ctx, sents: S });
    };
    const make = (ctx, m, seed = 8) => {
      const rc = RNG(seed), C = new Float32Array(V * m);
      for (let i = 0; i < C.length; i++) C[i] = rc.normal() * 0.5;
      const net = W8.NN.mlp([ctx * m, H, V], { act: 'tanh', out: 'linear', init: 'xavier', seed });
      return { ctx, m, C, net, mC: new Float32Array(C.length), vC: new Float32Array(C.length), gC: new Float32Array(C.length), stC: 0, step: 0, rb: RNG(seed + 2), nParams: C.length + net.nParams };
    };
    const embed = (md, X, idx, n) => { const { ctx, m, C } = md, E = new Float32Array(n * ctx * m); for (let r = 0; r < n; r++) { const e = idx ? idx[r] : r; for (let k = 0; k < ctx; k++) { const w = X[e * ctx + k]; E.set(C.subarray(w * m, w * m + m), (r * ctx + k) * m); } } return E; };
    /** satu langkah Adam pada batch 128 (indeks dari rb = IMG.rng(seed + 2)) → loss batch */
    const step = (md, D) => {
      const { ctx, m, C, net, gC, mC, vC } = md, idx = new Int32Array(BS);
      for (let b = 0; b < BS; b++) idx[b] = floor(md.rb.uniform() * D.n);
      const Y = net.forward(embed(md, D.X, idx, BS), BS), lab = Int32Array.from(idx, (i) => D.Y[i]), r = W8.NN.xent(Y, lab, V);
      net.zero(); const dE = net.backward(r.grad); net.adam({ lr: LR });
      gC.fill(0);
      for (let b = 0; b < BS; b++) for (let k = 0; k < ctx; k++) { const w = D.X[idx[b] * ctx + k], o = (b * ctx + k) * m; for (let j = 0; j < m; j++) gC[w * m + j] += dE[o + j]; }
      md.stC++; const c1 = 1 - 0.9 ** md.stC, c2 = 1 - 0.999 ** md.stC;
      for (let i = 0; i < C.length; i++) { mC[i] = 0.9 * mC[i] + 0.1 * gC[i]; vC[i] = 0.999 * vC[i] + 0.001 * gC[i] * gC[i]; C[i] -= (LR * (mC[i] / c1)) / (sqrt(vC[i] / c2) + 1e-8); }
      md.step++;
      return r.loss;
    };
    /** log-peluang target untuk semua contoh D (blok 2.048) → Float64Array; perplexity = exp(−rata-rata) */
    const logp = (md, D) => {
      const out = new Float64Array(D.n), B = 2048; md.net.eval();
      for (let s = 0; s < D.n; s += B) {
        const n = min(B, D.n - s), idx = Int32Array.from({ length: n }, (_, i) => s + i), Y = md.net.forward(embed(md, D.X, idx, n), n);
        for (let i = 0; i < n; i++) { const o = i * V; let mx = -Infinity; for (let k = 0; k < V; k++) if (Y[o + k] > mx) mx = Y[o + k]; let z = 0; for (let k = 0; k < V; k++) z += exp(Y[o + k] - mx); out[s + i] = Y[o + D.Y[s + i]] - mx - log(z); }
      }
      md.net.train();
      return out;
    };
    const ppl = (lp) => { let s = 0; for (const v of lp) s += v; return exp(-s / lp.length); };
    /** distribusi model untuk satu konteks (larik ctx id) → Float64Array 88 */
    const dist = (md, ctxIds) => { md.net.eval(); const Y = md.net.forward(embed(md, Int32Array.from(ctxIds), null, 1), 1); md.net.train(); let mx = -Infinity; for (let k = 0; k < V; k++) mx = max(mx, Y[k]); const p = new Float64Array(V); let z = 0; for (let k = 0; k < V; k++) z += p[k] = exp(Y[k] - mx); for (let k = 0; k < V; k++) p[k] /= z; return p; };
    /** posisi uji yang konteks ctx-tokennya tidak pernah muncul di data latih */
    const novel = (Dtr, Dte) => { const seen = new Set(), ctx = Dtr.ctx; for (let e = 0; e < Dtr.n; e++) seen.add(Array.prototype.join.call(Dtr.X.subarray(e * ctx, e * ctx + ctx), ',')); const out = []; for (let e = 0; e < Dte.n; e++) if (!seen.has(Array.prototype.join.call(Dte.X.subarray(e * ctx, e * ctx + ctx), ','))) out.push(e); return out; };
    // KN orde ctx+1 pada korpus uji (TXT.ngram, d = 0,75; dihitung riset R08 dan diperiksa selftest)
    const KN = { 20000: { 2: 4.58333, 3: 3.57229, 4: 3.39577, 5: 3.24534, 6: 3.0978, 7: 3.09519 }, 2000: { 2: 4.78444, 3: 3.82874, 4: 3.685, 5: 3.56037, 6: 3.45495, 7: 3.482 } };
    // rekaman PyTorch R08: PPL uji pada langkah 0, 250, …, 1.500 (latih 20.000 kalimat, H 64, lr 0,01, seed 8)
    const REK = { '1,2': [87.985, 6.852, 5.974, 5.382, 5.211, 5.092, 5.050], '1,8': [88.049, 5.100, 5.000, 4.897, 4.892, 4.832, 4.810], '1,16': [89.378, 5.056, 4.994, 4.900, 4.884, 4.873, 4.824], '2,2': [88.769, 4.867, 4.439, 4.122, 4.054, 3.969, 3.967], '2,8': [91.353, 4.045, 3.968, 3.871, 3.827, 3.797, 3.796], '2,16': [87.657, 3.981, 3.931, 3.853, 3.820, 3.783, 3.788], '3,2': [88.023, 4.584, 4.257, 3.946, 3.862, 3.801, 3.828], '3,8': [87.922, 3.864, 3.753, 3.647, 3.627, 3.587, 3.584], '3,16': [92.061, 3.772, 3.698, 3.618, 3.603, 3.549, 3.581], '4,2': [90.436, 4.256, 3.925, 3.722, 3.642, 3.565, 3.607], '4,8': [90.695, 3.659, 3.566, 3.450, 3.417, 3.367, 3.402], '4,16': [97.912, 3.567, 3.473, 3.410, 3.391, 3.356, 3.370], '6,2': [91.021, 4.231, 3.889, 3.647, 3.587, 3.466, 3.475], '6,8': [89.160, 3.499, 3.356, 3.265, 3.243, 3.172, 3.182], '6,16': [84.524, 3.397, 3.281, 3.219, 3.193, 3.141, 3.160] };
    return { V, H, corpus, examples, make, step, logp, ppl, dist, novel, KN, REK, FLOOR: 2.921149 };
  })();

  /* =====================================================================
     INTI 2 — RNN kecil yang dibentangkan (lab-rnn-unroll-3d): h = 6, one-hot 88, IMG.rng(80), resep R08 §7.2
     ===================================================================== */
  core.unroll = (() => {
    const n = 6, V = 88; let W = null;
    const weights = () => {
      if (W) return W;
      const r = RNG(80), Wxh = new Float64Array(n * V), Whh = new Float64Array(n * n);
      for (let i = 0; i < Wxh.length; i++) Wxh[i] = 0.8 * r.normal();
      for (let i = 0; i < Whh.length; i++) Whh[i] = (0.9 / sqrt(n)) * r.normal();
      const A = Array.from({ length: n }, (_, i) => Array.from(Whh.subarray(i * n, i * n + n)));
      const smax = W8.IMG.la.svd(A).S[0];
      // radius spektral lewat rumus Gelfand: ‖Wᴷ‖^(1/K), K = 2¹² dengan kuadrat berulang yang dinormalkan
      let P = A.map((r) => r.slice()), lg = 0;
      for (let k = 0; k < 12; k++) { P = W8.IMG.la.mul(P, P); lg *= 2; let f = 0; P.forEach((row) => row.forEach((v) => { f += v * v; })); f = sqrt(f); P = P.map((row) => row.map((v) => v / f)); lg += log(f); }
      return (W = { n, V, Wxh, Whh, smax, rho: exp(lg / 4096) });
    };
    const ID = () => new Map(W8.TXT.mini.VOCAB.map((w, i) => [w, i]));
    /** jalankan RNN pada larik token; skala mengalikan W_hh. → [{tok, wh, wx, pre, h}] */
    const run = (toks, scale = 1) => {
      const { Wxh, Whh } = weights(), id = ID(); let h = new Float64Array(n); const out = [];
      for (const tk of toks) {
        const x = id.get(tk), wh = new Float64Array(n), wx = new Float64Array(n), pre = new Float64Array(n), hn = new Float64Array(n);
        for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += Whh[i * n + j] * h[j]; wh[i] = scale * s; wx[i] = Wxh[i * V + x]; pre[i] = wh[i] + wx[i]; hn[i] = tanh(pre[i]); }
        out.push({ tok: tk, wh, wx, pre, h: hn }); h = hn;
      }
      return out;
    };
    const dist = (A, B) => A.map((a, t) => { let s = 0; for (let i = 0; i < n; i++) s += (a.h[i] - B[t].h[i]) ** 2; return sqrt(s); });
    return { weights, run, dist, n, V, params: n * (V + n) + 2 * n };
  })();

  /* =====================================================================
     INTI 3 — hasil kali Jacobian (lab-gradien-memudar), resep R08 §7.3. float64, skala log untuk mencegah underflow.
     ===================================================================== */
  core.jac = (() => {
    const N = 16, D = 4, T = 60; let R = null, L = null;
    const draw = (r, rows, cols, k) => { const a = new Float64Array(rows * cols); for (let i = 0; i < a.length; i++) a[i] = r.normal() * k; return a; };
    const toA = (a, rows, cols) => Array.from({ length: rows }, (_, i) => Array.from(a.subarray(i * cols, i * cols + cols)));
    const smaxOf = (G, n) => W8.IMG.la.svd(toA(G, n, n)).S[0];
    const rnnSetup = () => {
      if (R) return R;
      const r = RNG(8), W0 = draw(r, N, N, 1), Wx = draw(r, N, D, 0.5), X = draw(r, T, D, 1);
      const Q = Float64Array.from(W0);   // Gram–Schmidt termodifikasi pada kolom W0
      for (let j = 0; j < N; j++) {
        for (let k = 0; k < j; k++) { let d = 0; for (let i = 0; i < N; i++) d += Q[i * N + k] * Q[i * N + j]; for (let i = 0; i < N; i++) Q[i * N + j] -= d * Q[i * N + k]; }
        let nr = 0; for (let i = 0; i < N; i++) nr += Q[i * N + j] ** 2; nr = sqrt(nr); for (let i = 0; i < N; i++) Q[i * N + j] /= nr;
      }
      const s0 = smaxOf(W0, N);
      let P = toA(W0, N, N), lg = 0;   // radius spektral W0 (Gelfand, K = 2¹²)
      for (let k = 0; k < 12; k++) { P = W8.IMG.la.mul(P, P); lg *= 2; let f = 0; P.forEach((row) => row.forEach((v) => { f += v * v; })); f = sqrt(f); P = P.map((row) => row.map((v) => v / f)); lg += log(f); }
      return (R = { W0, Wx, X, Q, s0, rho0: exp(lg / 4096) });
    };
    /** kalikan G (n×n) dari kanan dengan A (n×n); kembalikan G baru dan geser skala log bila perlu */
    const mulR = (G, A, n, st) => { const O = new Float64Array(n * n); for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const g = G[i * n + k]; if (g === 0) continue; for (let j = 0; j < n; j++) O[i * n + j] += g * A[k * n + j]; } let mx = 0; for (const v of O) mx = max(mx, abs(v)); if (mx > 0 && (mx < 1e-30 || mx > 1e30)) { for (let i = 0; i < O.length; i++) O[i] /= mx; st.lg += Math.log10(mx); } return O; };
    /** RNN: o = {s, xs, mode: 'orto'|'gauss', linear} → {lg (log10 norma, indeks = jarak − 1), bound (log10 s^jarak), meanAbsH, sigma, rho} */
    const rnn = (o) => {
      const { W0, Wx, X, Q, s0, rho0 } = rnnSetup(), s = o.s, xs = o.xs == null ? 1 : o.xs;
      const W = new Float64Array(N * N); for (let i = 0; i < W.length; i++) W[i] = s * (o.mode === 'gauss' ? W0[i] / s0 : Q[i]);
      const H = [new Float64Array(N)]; let sumAbs = 0, explode = false;
      for (let t = 0; t < T; t++) { const h = H[t], a = new Float64Array(N); for (let i = 0; i < N; i++) { let v = 0; for (let j = 0; j < N; j++) v += W[i * N + j] * h[j]; for (let d = 0; d < D; d++) v += Wx[i * D + d] * xs * X[t * D + d]; a[i] = o.linear ? v : tanh(v); sumAbs += abs(a[i]); if (!isFinite(a[i])) explode = true; } H.push(a); }
      let G = new Float64Array(N * N); for (let i = 0; i < N; i++) G[i * N + i] = 1;
      const st = { lg: 0 }, lg = [], A = new Float64Array(N * N);
      for (let k = T; k >= 1; k--) {
        for (let i = 0; i < N; i++) { const dk = o.linear ? 1 : 1 - H[k][i] ** 2; for (let j = 0; j < N; j++) A[i * N + j] = dk * W[i * N + j]; }
        G = mulR(G, A, N, st);
        const sm = smaxOf(G, N); lg.push(sm > 0 ? Math.log10(sm) + st.lg : -Infinity);
      }
      return { lg, bound: lg.map((_, i) => (i + 1) * Math.log10(s)), meanAbsH: sumAbs / (N * T), explode, sigma: s, rho: o.mode === 'gauss' ? (s * rho0) / s0 : s };
    };
    const lstmSetup = () => { if (L) return L; const r = RNG(18), Wih = draw(r, 4 * N, D, 0.5), Whh = draw(r, 4 * N, N, 0.25), X = draw(r, T, D, 1); return (L = { Wih, Whh, X }); };
    /** LSTM (urutan gate i, f, g, o), bias 0 kecuali blok forget = bf → {lg (‖∂c_T/∂c_t‖₂ penuh), lgProdF (max_j Π f), meanF} */
    const lstm = (bf) => {
      const { Wih, Whh, X } = lstmSetup(), N2 = 2 * N, S = [null];
      let h = new Float64Array(N), c = new Float64Array(N), sumF = 0;
      for (let t = 0; t < T; t++) {
        const a = new Float64Array(4 * N);
        for (let r = 0; r < 4 * N; r++) { let v = r >= N && r < 2 * N ? bf : 0; for (let d = 0; d < D; d++) v += Wih[r * D + d] * X[t * D + d]; for (let j = 0; j < N; j++) v += Whh[r * N + j] * h[j]; a[r] = v; }
        const i = new Float64Array(N), f = new Float64Array(N), g = new Float64Array(N), o = new Float64Array(N), cn = new Float64Array(N), hn = new Float64Array(N);
        for (let q = 0; q < N; q++) { i[q] = sig(a[q]); f[q] = sig(a[N + q]); g[q] = tanh(a[2 * N + q]); o[q] = sig(a[3 * N + q]); cn[q] = f[q] * c[q] + i[q] * g[q]; hn[q] = o[q] * tanh(cn[q]); sumF += f[q]; }
        S.push({ i, f, g, o, cp: c, c: cn }); h = hn; c = cn;
      }
      let P = new Float64Array(N2 * N2); for (let q = 0; q < N2; q++) P[q * N2 + q] = 1;
      const st = { lg: 0 }, lg = [], lgF = [], A = new Float64Array(N2 * N2), F = new Float64Array(N).fill(1); let lgFoff = 0;
      for (let k = T; k >= 1; k--) {
        const { i, f, g, o, cp, c: ck } = S[k]; A.fill(0);
        for (let r = 0; r < N; r++) {
          const tc = tanh(ck[r]), a1 = cp[r] * f[r] * (1 - f[r]), a2 = g[r] * i[r] * (1 - i[r]), a3 = i[r] * (1 - g[r] * g[r]), ho = tc * o[r] * (1 - o[r]), hc = o[r] * (1 - tc * tc);
          for (let j = 0; j < N; j++) { const dch = a1 * Whh[(N + r) * N + j] + a2 * Whh[r * N + j] + a3 * Whh[(2 * N + r) * N + j]; A[(N + r) * N2 + j] = dch; A[r * N2 + j] = ho * Whh[(3 * N + r) * N + j] + hc * dch; }
          A[r * N2 + N + r] = hc * f[r]; A[(N + r) * N2 + N + r] = f[r];
        }
        P = mulR(P, A, N2, st);
        const B = new Float64Array(N * N); for (let r = 0; r < N; r++) for (let j = 0; j < N; j++) B[r * N + j] = P[(N + r) * N2 + N + j];
        const sm = smaxOf(B, N); lg.push(sm > 0 ? Math.log10(sm) + st.lg : -Infinity);
        let fm = 0; for (let q = 0; q < N; q++) { F[q] *= f[q]; fm = max(fm, F[q]); } if (fm < 1e-200) { for (let q = 0; q < N; q++) F[q] /= fm; lgFoff += Math.log10(fm); fm = 1; } lgF.push(Math.log10(fm) + lgFoff);
      }
      return { lg, lgProdF: lgF, meanF: sumF / (N * T) };
    };
    return { rnnSetup, lstmSetup, rnn, lstm, N, D, T };
  })();

  /* =====================================================================
     INTI 4 — LSTM 2 unit rancangan tangan (lab-lstm-gate), resep R08 §7.4. Token [A, B, x, y, ]], unit [m, s].
     ===================================================================== */
  core.gate = (() => {
    const TOK = ['A', 'B', 'x', 'y', ']'];
    const params = (K1 = 8, K2 = 10) => { const K3 = 5, K4 = 8, KS = 8, WIS = -21, Wih = Array.from({ length: 8 }, () => [0, 0, 0, 0, 0]), Whh = Array.from({ length: 8 }, () => [0, 0]), b = new Array(8).fill(0); b[0] = K1; Whh[0][1] = WIS; b[1] = KS; b[2] = K2; b[3] = -KS; Wih[4][0] = K3; Wih[4][1] = -K3; b[5] = KS; Wih[6][4] = 2 * K4; b[6] = -K4; b[7] = KS; return { Wih, Whh, b }; };
    /** jejak per langkah: {tok, i, f, g, o, c, h} (masing-masing [m, s]); opsi ringkas = hanya simpan c_m, h_m */
    const run = (seq, o = {}) => {
      const { Wih, Whh, b } = params(o.K1, o.K2); let h = [0, 0], c = [0, 0]; const tr = [], cm = new Float64Array(seq.length);
      for (let t = 0; t < seq.length; t++) {
        const x = TOK.indexOf(seq[t]), a = b.map((bb, r) => bb + (x >= 0 ? Wih[r][x] : 0) + Whh[r][0] * h[0] + Whh[r][1] * h[1]);
        const i = [sig(a[0]), sig(a[1])], f = [sig(a[2]), sig(a[3])], g = [tanh(a[4]), tanh(a[5])], og = [sig(a[6]), sig(a[7])];
        c = [f[0] * c[0] + i[0] * g[0], f[1] * c[1] + i[1] * g[1]]; h = [og[0] * tanh(c[0]), og[1] * tanh(c[1])];
        cm[t] = c[0]; if (!o.ringkas) tr.push({ tok: seq[t], i, f, g, o: og, c, h });
      }
      return { trace: tr, h, c, cm };
    };
    const jawab = (hm) => (hm > 0.01 ? 'A' : hm < -0.01 ? 'B' : 'tidak tahu');
    return { TOK, params, run, jawab };
  })();

  /* =====================================================================
     INTI 5 — GRU tingkat karakter + BPTT + Adam (lab-char-rnn). Formulasi persis nn.GRU PyTorch 2.16:
       r = σ(W_ir x + b_ir + W_hr h + b_hr), z = σ(…), n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn)), h' = (1 − z) ⊙ n + z ⊙ h.
     Input one-hot → W_ih x = kolom W_ih. Bobot U(−1/√H, 1/√H) dari IMG.rng(seed): W_ih, W_hh, b_ih, b_hh, W_o, b_o.
     ===================================================================== */
  core.gru = (V, H, seed) => {
    const R = RNG(seed), k = 1 / sqrt(H), G3 = 3 * H, order = ['Wih', 'Whh', 'bih', 'bhh', 'Wo', 'bo'];
    const P = { Wih: new Float64Array(G3 * V), Whh: new Float64Array(G3 * H), bih: new Float64Array(G3), bhh: new Float64Array(G3), Wo: new Float64Array(V * H), bo: new Float64Array(V) };
    for (const nm of order) { const a = P[nm]; for (let i = 0; i < a.length; i++) a[i] = (2 * R.uniform() - 1) * k; }
    const grad = {}, m1 = {}, m2 = {}; for (const nm of order) { grad[nm] = new Float64Array(P[nm].length); m1[nm] = new Float64Array(P[nm].length); m2[nm] = new Float64Array(P[nm].length); }
    let nstep = 0; const WT = new Float64Array(V * G3);
    const refresh = () => { const W = P.Wih, b = P.bih; for (let v = 0; v < V; v++) { const o = v * G3; for (let i = 0; i < G3; i++) WT[o + i] = W[i * V + v] + b[i]; } };
    const cell = (x, h, out) => { const Whh = P.Whh, bhh = P.bhh, go = x * G3; for (let j = 0; j < H; j++) { let sr = bhh[j], sz = bhh[H + j], sn = bhh[2 * H + j]; const qr = j * H, qz = (H + j) * H, qn = (2 * H + j) * H; for (let q = 0; q < H; q++) { const hq = h[q]; sr += Whh[qr + q] * hq; sz += Whh[qz + q] * hq; sn += Whh[qn + q] * hq; } const r = 1 / (1 + exp(-(WT[go + j] + sr))), z = 1 / (1 + exp(-(WT[go + H + j] + sz))), nn = tanh(WT[go + 2 * H + j] + r * sn); out[j] = (1 - z) * nn + z * h[j]; } };
    const logits = (h, ho, o) => { const Wo = P.Wo, bo = P.bo; for (let v = 0; v < V; v++) { let s = bo[v]; const q = v * H; for (let j = 0; j < H; j++) s += Wo[q + j] * h[ho + j]; o[v] = s; } return o; };
    let buf = null;
    /** forward + BPTT pada B potongan (masing-masing ≥ T+1 indeks); loss rata-rata; gradien diakumulasi ke grad */
    const trainBatch = (seqs, T) => {
      const B = seqs.length, N = B * T;
      if (!buf || buf.B !== B || buf.T !== T) buf = { B, T, hs: new Float64Array((T + 1) * B * H), R: new Float64Array(N * H), Z: new Float64Array(N * H), Nn: new Float64Array(N * H), GHn: new Float64Array(N * H), dl: new Float64Array(N * V), dh: new Float64Array(B * H) };
      const { hs, R: R_, Z: Z_, Nn: N_, GHn, dl } = buf, lg = new Float64Array(V), Whh = P.Whh, bhh = P.bhh, Wo = P.Wo;
      refresh(); hs.fill(0, 0, B * H); let loss = 0;
      for (let t = 0; t < T; t++) for (let b = 0; b < B; b++) {
        const hp = (t * B + b) * H, hn = ((t + 1) * B + b) * H, go = seqs[b][t] * G3, o = (t * B + b) * H;
        for (let j = 0; j < H; j++) { let sr = bhh[j], sz = bhh[H + j], sn = bhh[2 * H + j]; const qr = j * H, qz = (H + j) * H, qn = (2 * H + j) * H; for (let q = 0; q < H; q++) { const hq = hs[hp + q]; sr += Whh[qr + q] * hq; sz += Whh[qz + q] * hq; sn += Whh[qn + q] * hq; } const r = 1 / (1 + exp(-(WT[go + j] + sr))), z = 1 / (1 + exp(-(WT[go + H + j] + sz))), nn = tanh(WT[go + 2 * H + j] + r * sn); R_[o + j] = r; Z_[o + j] = z; N_[o + j] = nn; GHn[o + j] = sn; hs[hn + j] = (1 - z) * nn + z * hs[hp + j]; }
        logits(hs, hn, lg); let m = -Infinity; for (let v = 0; v < V; v++) if (lg[v] > m) m = lg[v]; let s = 0; for (let v = 0; v < V; v++) s += exp(lg[v] - m);
        const y = seqs[b][t + 1], ls = m + log(s), d0 = (t * B + b) * V; loss += ls - lg[y];
        for (let v = 0; v < V; v++) dl[d0 + v] = exp(lg[v] - ls) / N; dl[d0 + y] -= 1 / N;
      }
      const gWo = grad.Wo, gbo = grad.bo, gWhh = grad.Whh, gbhh = grad.bhh, gWih = grad.Wih, gbih = grad.bih, dh = buf.dh, dgh = new Float64Array(G3), dhp = new Float64Array(H); dh.fill(0);
      for (let t = T - 1; t >= 0; t--) for (let b = 0; b < B; b++) {
        const hp = (t * B + b) * H, hn = ((t + 1) * B + b) * H, d0 = (t * B + b) * V, o = (t * B + b) * H, db = b * H, x = seqs[b][t];
        for (let v = 0; v < V; v++) { const g = dl[d0 + v]; gbo[v] += g; const q = v * H; for (let j = 0; j < H; j++) { gWo[q + j] += g * hs[hn + j]; dh[db + j] += Wo[q + j] * g; } }
        for (let j = 0; j < H; j++) { const r = R_[o + j], z = Z_[o + j], nn = N_[o + j], g = dh[db + j], dn = g * (1 - z), dz = g * (hs[hp + j] - nn), dan = dn * (1 - nn * nn), dr = dan * GHn[o + j], daz = dz * z * (1 - z), dar = dr * r * (1 - r); dgh[j] = dar; dgh[H + j] = daz; dgh[2 * H + j] = dan * r; gbih[j] += dar; gbih[H + j] += daz; gbih[2 * H + j] += dan; gWih[j * V + x] += dar; gWih[(H + j) * V + x] += daz; gWih[(2 * H + j) * V + x] += dan; dhp[j] = g * z; }
        for (let i = 0; i < G3; i++) { const g = dgh[i]; gbhh[i] += g; const q = i * H; for (let j = 0; j < H; j++) { gWhh[q + j] += g * hs[hp + j]; dhp[j] += Whh[q + j] * g; } }
        for (let j = 0; j < H; j++) dh[db + j] = dhp[j];
      }
      return loss / N;
    };
    const zero = () => { for (const nm of order) grad[nm].fill(0); };
    const gradNorm = () => { let s = 0; for (const nm of order) { const g = grad[nm]; for (let i = 0; i < g.length; i++) s += g[i] * g[i]; } return sqrt(s); };
    /** torch.nn.utils.clip_grad_norm_(clip) lalu torch.optim.Adam(lr) (β 0,9/0,999, eps 1e-8) */
    const adam = (lr, clip) => { const gn = gradNorm(), sc = clip ? min(1, clip / (gn + 1e-6)) : 1; nstep++; const c1 = 1 - 0.9 ** nstep, c2 = 1 - 0.999 ** nstep, a1 = lr / c1; for (const nm of order) { const p = P[nm], g = grad[nm], a = m1[nm], v = m2[nm]; for (let i = 0; i < p.length; i++) { const gg = g[i] * sc; a[i] = 0.9 * a[i] + 0.1 * gg; v[i] = 0.999 * v[i] + 0.001 * gg * gg; p[i] -= (a1 * a[i]) / (sqrt(v[i] / c2) + 1e-8); } } return gn; };
    /** bpc bertahap (state diteruskan antar potongan Tc karakter, protokol val_bpc R08): ev.run(anggaranMs) → true bila selesai; ev.value */
    const bpcEval = (data, Tc) => { refresh(); let h = new Float64Array(H), h2 = new Float64Array(H); const lgv = new Float64Array(V), stop = data.length - 1 - Tc; let i = 0, t = 0, tot = 0, n = 0; const ev = { value: NaN, done: false, run(ms = 1e9) { const t0 = Date.now(); while (i < stop) { cell(data[i + t], h, h2); const tmp = h; h = h2; h2 = tmp; logits(h, 0, lgv); let m = -Infinity; for (let v = 0; v < V; v++) if (lgv[v] > m) m = lgv[v]; let s = 0; for (let v = 0; v < V; v++) s += exp(lgv[v] - m); tot += m + log(s) - lgv[data[i + t + 1]]; n++; if (++t === Tc) { t = 0; i += Tc; if (Date.now() - t0 > ms) return false; } } ev.value = tot / n / LN2; ev.done = true; return true; } }; return ev; };
    const bpc = (data, Tc) => { const ev = bpcEval(data, Tc); ev.run(); return ev.value; };
    /** sampel n karakter dari awalan (larik indeks), temperature temp; satu rng.uniform() per karakter */
    const sample = (prime, n, temp, rng) => { refresh(); let h = new Float64Array(H), h2 = new Float64Array(H); const lgv = new Float64Array(V), p = new Float64Array(V), out = prime.slice(); for (const x of prime) { cell(x, h, h2); const tmp = h; h = h2; h2 = tmp; } for (let s = 0; s < n; s++) { logits(h, 0, lgv); let m = -Infinity; for (let v = 0; v < V; v++) if (lgv[v] / temp > m) m = lgv[v] / temp; let S = 0; for (let v = 0; v < V; v++) S += p[v] = exp(lgv[v] / temp - m); const u = rng.uniform() * S; let acc = 0, q = 0; for (; q < V - 1; q++) { acc += p[q]; if (acc > u) break; } out.push(q); cell(q, h, h2); const tmp = h; h = h2; h2 = tmp; } return out; };
    /** aktivasi hidden sepanjang teks (state diteruskan) → Float64Array (panjang × H) */
    const acts = (data) => { refresh(); let h = new Float64Array(H), h2 = new Float64Array(H); const A = new Float64Array(data.length * H); for (let t = 0; t < data.length; t++) { cell(data[t], h, h2); const tmp = h; h = h2; h2 = tmp; A.set(h, t * H); } return A; };
    return { P, grad, V, H, nParams: order.reduce((s, nm) => s + P[nm].length, 0), trainBatch, zero, adam, gradNorm, bpc, bpcEval, sample, acts, get step() { return nstep; } };
  };
  core.charData = (() => {
    let D = null;
    return () => {
      if (D) return D;
      const A = VAI.assets && VAI.assets['teks-uu28-2014'];
      if (!A) return null;
      const text = A.text.toLowerCase().replace(/\n/g, ' ').replace(/"/g, '”'), chars = Array.from(new Set(Array.from(text))).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      const stoi = new Map(chars.map((c, i) => [c, i])), data = Int32Array.from(Array.from(text), (c) => stoi.get(c)), ntr = floor(0.9 * data.length);
      let cnt = new Map(); for (let i = 0; i < ntr; i++) cnt.set(data[i], (cnt.get(data[i]) || 0) + 1); let H0 = 0; cnt.forEach((v) => { H0 -= (v / ntr) * Math.log2(v / ntr); });
      return (D = { text, chars, stoi, data, ntr, train: data.subarray(0, ntr), val: data.subarray(ntr), valText: text.slice(ntr), V: chars.length, H0 });
    };
  })();
  // rekaman PyTorch R08 (char_rnn_exp.py): bpc validasi pada langkah 0/100/200/400/600/1.000
  core.charRek = { steps: [0, 100, 200, 400, 600, 1000], H48: [5.6, 3.205, 2.75, 2.192, 1.931, 1.787], H64: [5.6, 3.254, 2.852, 2.162, 1.898, 1.68] };

  /* =====================================================================
     INTI 6 — T3 diperpanjang (lab-ketergantungan-panjang), resep R08 §7.6. BUKAN bagian Bahasa Mini v1.
     ===================================================================== */
  core.lr = (() => {
    const mini = () => W8.TXT.mini;
    const t3 = (r, j) => { const T = mini(), SU = T.SUARA, HEW = Object.keys(SU), VERBS = ['makan', 'mengejar', 'melihat'], OBJ = { makan: T.MAKANAN, mengejar: T.HEWAN.concat(['bola']), melihat: T.HEWAN.concat(T.BENDA, T.MAKANAN) }, pick = (o) => o[floor(r.uniform() * o.length)]; const h = pick(HEW), v = pick(VERBS), ob = pick(OBJ[v]), adj = []; for (let k = 0; k < j; k++) adj.push(pick(T.SIFAT)); return [h, 'yang', v, ob].concat(adj, ['itu', SU[h], '.']); };
    const makeSet = (n, seed, jmax, j) => { const r = RNG(seed), out = []; for (let i = 0; i < n; i++) { const jj = j != null ? j : floor(r.uniform() * (jmax + 1)); out.push(t3(r, jj)); } return out; };
    let train = null; const tests = {}, lms = {}, acc = {}, cache = {};
    const getTrain = () => (train = train || makeSet(5000, 11, 10));
    const getTest = (j) => (tests[j] = tests[j] || makeSet(400, 1000 + j, null, j));
    const lm = (n) => (lms[n] = lms[n] || W8.TXT.ngram(n, { smoothing: 'kn' }).fit(getTrain(), mini().VOCAB.slice(1)));
    const suaraW = () => Object.values(mini().SUARA);
    /** tebakan KN orde n untuk awalan (token sampai "itu") → kata suara dengan peluang tertinggi */
    const guess = (n, prefix) => { const ctx = Array(n - 1).fill('<s>').concat(prefix).slice(-(n - 1)), key = n + '|' + ctx.join(' '); if (cache[key]) return cache[key]; const L = lm(n); let best = -1, bw = null; for (const w of suaraW()) { const p = L.prob(w, ctx); if (p > best) { best = p; bw = w; } } return (cache[key] = bw); };
    /** akurasi KN orde n pada j tertentu (400 kalimat uji) */
    const knAcc = (n, j) => { const k = n + ':' + j; if (acc[k] != null) return acc[k]; let ok = 0; for (const s of getTest(j)) { const p = s.indexOf('itu') + 1; ok += guess(n, s.slice(0, p)) === s[p] ? 1 : 0; } return (acc[k] = ok / 400); };
    // rekaman PyTorch R08 (akurasi per j = 0..20), latih 5.000 kalimat j 0–10, batch 64, Adam, clipping 1,0, seed 8
    const REK = {
      nplm6: [1, 1, 0.2, 0.1775, 0.19, 0.22, 0.22, 0.2025, 0.18, 0.2025, 0.2, 0.2075, 0.1625, 0.1975, 0.215, 0.2375, 0.21, 0.2525, 0.2275, 0.2075, 0.1575],
      nplm10: [1, 0.9975, 0.9975, 0.9875, 0.985, 0.9675, 0.215, 0.2025, 0.185, 0.1875, 0.15, 0.2175, 0.19, 0.1875, 0.1825, 0.2, 0.21, 0.1575, 0.195, 0.25, 0.175],
      rnn: [0.175, 0.24, 0.21, 0.17, 0.195, 0.1825, 0.15, 0.2, 0.17, 0.195, 0.21, 0.1575, 0.2125, 0.1925, 0.205, 0.1975, 0.255, 0.205, 0.175, 0.21, 0.1825],
      rnn01: [0.5725, 0.6225, 0.6025, 0.5725, 0.5675, 0.605, 0.61, 0.605, 0.605, 0.59, 0.605, 0.6375, 0.565, 0.44, 0.4025, 0.37, 0.345, 0.3675, 0.365, 0.3025, 0.335],
      rnn64: [0.9775, 1, 0.9825, 0.98, 0.955, 0.8575, 0.8825, 0.85, 0.795, 0.7725, 0.8475, 0.8675, 0.735, 0.6575, 0.5875, 0.565, 0.5575, 0.5975, 0.5975, 0.565, 0.5825],
      rnnj2: [1, 1, 1, 0.9125, 0.7625, 0.555, 0.285, 0.18, 0.1, 0.085, 0.035, 0.0275, 0.0375, 0.025, 0.02, 0.035, 0.0225, 0.0325, 0.0575, 0.0925, 0.215],
      gru: new Array(21).fill(1),
      lstm: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.9975, 1, 0.9875, 0.9825, 0.9675, 0.9325, 0.9025],
    };
    const peek = (n, j) => acc[n + ':' + j];
    return { t3, makeSet, getTrain, getTest, lm, guess, knAcc, peek, REK, suaraW };
  })();

  /* =====================================================================
     SELFTEST — angka acuan dari riset R08 §7 dan code/*.py (bukan dari kode lab ini)
     ===================================================================== */
  M.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol, rel) => out.push({ lab, name, got, exp, tol, pass: rel ? abs(got - exp) <= tol * abs(exp) : abs(got - exp) <= tol });
    // lab-nplm
    { const P = core.nplm; row('lab-nplm', 'parameter konteks 3, m 8', P.make(3, 8).nParams, 8024, 0); row('lab-nplm', 'parameter konteks 6, m 16', P.make(6, 16).nParams, 13336, 0); row('lab-nplm', 'parameter konteks 1, m 2', P.make(1, 2).nParams, 6088, 0);
      const tr = P.examples(20000, 1, 3), te = P.examples(2000, 2, 3), md = P.make(3, 8);
      row('lab-nplm', 'contoh latih (token terprediksi) corpus(20000, 1)', tr.n, 142615, 0); row('lab-nplm', 'contoh uji corpus(2000, 2)', te.n, 14229, 0);
      row('lab-nplm', 'PPL uji awal konteks 3, m 8 (R08: 87,922)', P.ppl(P.logp(md, te)), 87.922, 0.01);
      for (let s = 0; s < 250; s++) P.step(md, tr);
      row('lab-nplm', 'PPL uji langkah 250 (PyTorch R08: 3,86422)', P.ppl(P.logp(md, te)), 3.86422, 0.02);
      const kn4 = W8.TXT.ngram(4, { smoothing: 'kn' }).fit(P.corpus(20000, 1), W8.TXT.mini.VOCAB.slice(1));
      row('lab-nplm', 'KN orde 4, PPL uji (konstanta lab = R08 3,39577)', kn4.perplexity(P.corpus(2000, 2)), P.KN[20000][4], 1e-4); }
    // lab-rnn-unroll-3d
    { const U = core.unroll, W = U.weights(); row('lab-rnn-unroll-3d', 'W_ih[0,0]', W.Wxh[0], -0.133785, 1e-5); row('lab-rnn-unroll-3d', 'W_ih[0,1]', W.Wxh[1], -0.540576, 1e-5); row('lab-rnn-unroll-3d', 'W_hh[0,0]', W.Whh[0], 0.317479, 1e-5); row('lab-rnn-unroll-3d', 'σ_max(W_hh) = 1,5571', W.smax, 1.55714, 1e-4); row('lab-rnn-unroll-3d', 'radius spektral W_hh (numpy 0,664227)', W.rho, 0.664227, 2e-3);
      const A = U.run('kucing yang makan nasi itu mengeong .'.split(' ')), B = U.run('anjing yang makan nasi itu menggonggong .'.split(' '));
      [[0, [-0.259391, 0.923283, 0.791887, 0.710497, -0.215635, -0.345499]], [1, [0.722214, 0.282422, -0.979522, 0.891252, 0.714527, 0.780575]], [5, [0.516428, -0.70458, -0.9328, 0.852352, -0.8601, 0.062467]], [6, [0.811551, -0.23296, 0.632705, 0.939586, -0.962919, 0.091738]]].forEach(([t, v]) => row('lab-rnn-unroll-3d', `h_${t + 1} maks |selisih|`, max(...v.map((x, i) => abs(A[t].h[i] - x))), 0, 1e-5));
      U.dist(A, B).forEach((d, t) => row('lab-rnn-unroll-3d', `‖h_${t + 1} − h'_${t + 1}‖`, d, [1.8185, 1.0343, 0.4013, 0.1158, 0.0505, 1.3355, 0.6996][t], 1e-4)); row('lab-rnn-unroll-3d', 'parameter PyTorch (dua bias)', U.params, 576, 0); }
    // lab-gradien-memudar
    { const J = core.jac, S = J.rnnSetup(); row('lab-gradien-memudar', 'W0[0,0]', S.W0[0], -1.3607075, 1e-6); row('lab-gradien-memudar', 'W0[0,1]', S.W0[1], -1.3639989, 1e-6); row('lab-gradien-memudar', 'Wx[0,0]', S.Wx[0], -0.3994349, 1e-6); row('lab-gradien-memudar', 'X[0,1]', S.X[1], -0.3623774, 1e-6); row('lab-gradien-memudar', 'σ_max(W0)', S.s0, 7.1757082, 1e-6); row('lab-gradien-memudar', 'Q[0,0]', S.Q[0], -0.5764975, 1e-6); row('lab-gradien-memudar', 'Q[0,1]', S.Q[1], -0.2503893, 1e-6); row('lab-gradien-memudar', 'ρ(W0)/σ_max(W0) (numpy 0,600682)', S.rho0 / S.s0, 0.600682, 2e-3);
      const at = (c, d) => 10 ** c.lg[d - 1], r09 = J.rnn({ s: 0.9, xs: 1, mode: 'orto' });
      [[1, 0.898323], [2, 0.526084], [5, 0.0529929], [10, 3.000804e-3], [30, 5.993032e-8], [60, 7.889312e-15]].forEach(([d, v]) => row('lab-gradien-memudar', `RNN orto tanh s 0,9 jarak ${d}`, at(r09, d), v, 1e-5, true));
      row('lab-gradien-memudar', 'rata-rata |h| s 0,9 (R08 0,5933)', r09.meanAbsH, 0.5933, 1e-4);
      const r15 = J.rnn({ s: 1.5, xs: 1, mode: 'orto' }); row('lab-gradien-memudar', 'RNN s 1,5 jarak 10', at(r15, 10), 0.459021, 1e-5, true); row('lab-gradien-memudar', 'RNN s 1,5 jarak 60', at(r15, 60), 9.904243e-5, 1e-5, true);
      const lin = J.rnn({ s: 1.1, xs: 1, mode: 'orto', linear: true }); row('lab-gradien-memudar', 'linear s 1,1 jarak 60 = 1,1⁶⁰', at(lin, 60), 304.4816, 1e-5, true);
      const x01 = J.rnn({ s: 1.5, xs: 0.1, mode: 'orto' }); row('lab-gradien-memudar', 'skala input 0,1, s 1,5 jarak 60', at(x01, 60), 567.9946, 1e-5, true);
      const L = J.lstmSetup(); row('lab-gradien-memudar', 'LSTM W_ih[0,0]', L.Wih[0], -0.5403275, 1e-6); row('lab-gradien-memudar', 'LSTM W_hh[0,0]', L.Whh[0], -0.3621317, 1e-6);
      const l0 = J.lstm(0), l3 = J.lstm(3), l5 = J.lstm(5);
      [[1, 0.9722861], [10, 9.723544e-3], [60, 1.361616e-10]].forEach(([d, v]) => row('lab-gradien-memudar', `LSTM b_f 0 ‖∂c_T/∂c_t‖ jarak ${d}`, at(l0, d), v, 1e-5, true));
      row('lab-gradien-memudar', 'LSTM b_f 0 max Π f jarak 10', 10 ** l0.lgProdF[9], 9.141719e-4, 1e-5, true); row('lab-gradien-memudar', 'LSTM b_f 0 max Π f jarak 60', 10 ** l0.lgProdF[59], 3.133345e-19, 1e-5, true);
      [[1, 0.9983757], [10, 0.9806979], [60, 1.081214]].forEach(([d, v]) => row('lab-gradien-memudar', `LSTM b_f 3 jarak ${d}`, at(l3, d), v, 1e-5, true));
      row('lab-gradien-memudar', 'LSTM b_f 3 max Π f jarak 60', 10 ** l3.lgProdF[59], 0.0731888, 1e-5, true); row('lab-gradien-memudar', 'LSTM b_f 5 jarak 60 (R08 12,29)', at(l5, 60), 12.2861, 1e-4, true); row('lab-gradien-memudar', 'LSTM b_f 0 rata-rata f (R08 0,507)', l0.meanF, 0.507, 1e-3); }
    // lab-lstm-gate
    { const Gt = core.gate, a = Gt.run(Array.from('AxByB]'));
      row('lab-lstm-gate', '"AxByB]" c_m', a.c[0], 0.99867, 1e-5); row('lab-lstm-gate', '"AxByB]" c_s', a.c[1], 1.0, 1e-5); row('lab-lstm-gate', '"AxByB]" h_m', a.h[0], 0.76078, 1e-5); row('lab-lstm-gate', '"AxByB]" h_s', a.h[1], 0.76134, 1e-5);
      row('lab-lstm-gate', '"AxByB]" i_m langkah 1', a.trace[0].i[0], 0.99966, 1e-5); row('lab-lstm-gate', '"AxByB]" i_m langkah 2', a.trace[1].i[0], 0.00034, 1e-5);
      row('lab-lstm-gate', '"BAAA]" h_m', Gt.run(Array.from('BAAA]')).h[0], -0.76066, 1e-5); row('lab-lstm-gate', '"A]" h_m', Gt.run(['A', ']']).h[0], 0.761141, 1e-6);
      const wc = (k) => Gt.run(['A'].concat(Array(k).fill('B'), [']']), { ringkas: true }).h[0];
      row('lab-lstm-gate', 'A + 1.000 × B → h_m', wc(1000), 0.55333, 1e-5); row('lab-lstm-gate', 'A + 2.000 × B → h_m', wc(2000), 0.25797, 1e-5);
      row('lab-lstm-gate', 'A + 2.735 × B → "A" (1 = ya)', Gt.jawab(wc(2735)) === 'A' ? 1 : 0, 1, 0); row('lab-lstm-gate', 'A + 2.736 × B → "tidak tahu"', Gt.jawab(wc(2736)) === 'tidak tahu' ? 1 : 0, 1, 0); row('lab-lstm-gate', 'A + 2.795 × B → "B"', Gt.jawab(wc(2795)) === 'B' ? 1 : 0, 1, 0);
      const ax = (K2, L) => Gt.run(['A'].concat(Array(L).fill('x'), [']']), { K2, ringkas: true }).h[0];
      row('lab-lstm-gate', 'K2 4, A + 100 × x → h_m', ax(4, 100), 0.15844, 1e-5); row('lab-lstm-gate', 'K2 2, A + 20 × x → h_m', ax(2, 20), 0.0694, 1e-4); row('lab-lstm-gate', 'K2 2, A + 50 × x → h_m', ax(2, 50), 0.00154, 1e-5); }
    // lab-char-rnn: paritas mesin GRU JS terhadap nn.GRU + nn.Linear PyTorch (code/gru_paritas.py, float64)
    { const D = core.charData();
      if (D) {
        row('lab-char-rnn', 'V karakter (R08: 48)', D.V, 48, 0); row('lab-char-rnn', 'vocab sama dengan R08 (1 = ya)', D.chars.join('') === ' %(),-./0123456789:;abcdefghijklmnopqrstuvwxyz“”' ? 1 : 0, 1, 0); row('lab-char-rnn', 'karakter latih (R08: 98.924)', D.ntr, 98924, 0); row('lab-char-rnn', 'entropi unigram latih bit (R08: 4,239)', D.H0, 4.23942, 1e-4);
        const g = core.gru(D.V, 48, 8); row('lab-char-rnn', 'parameter GRU 48 + Linear', g.nParams, 16464, 0);
        row('lab-char-rnn', 'W_ih[0,0] (PyTorch −0,099219038)', g.P.Wih[0], -0.099219038, 1e-9);
        const seqs = [D.train.subarray(0, 9), D.train.subarray(1000, 1009)]; g.zero(); const L0 = g.trainBatch(seqs, 8);
        row('lab-char-rnn', 'loss batch tetap (PyTorch 3,85803521)', L0, 3.85803521144, 1e-9); row('lab-char-rnn', 'norma gradien (PyTorch 0,360624627)', g.gradNorm(), 0.360624627061, 1e-9);
        row('lab-char-rnn', '∂L/∂W_hh[0,0] (PyTorch)', g.grad.Whh[0], -1.15735520335e-05, 1e-12); row('lab-char-rnn', '∂L/∂b_o[0] (PyTorch)', g.grad.bo[0], -0.105116477239, 1e-9);
        g.adam(0.01, 1.0); g.zero(); row('lab-char-rnn', 'loss sesudah 1 langkah Adam (PyTorch 3,74854198)', g.trainBatch(seqs, 8), 3.74854197666, 1e-8);
        row('lab-char-rnn', 'bpc val[:2049] sesudah 1 Adam (PyTorch 5,48241724)', g.bpc(D.val.subarray(0, 2049), 256), 5.48241724256, 1e-8);
      } else row('lab-char-rnn', 'aset teks-uu28-2014 dimuat (1 = ya)', 0, 1, 0); }
    // lab-ketergantungan-panjang
    { const LR = core.lr; row('lab-ketergantungan-panjang', 'contoh t3(rng(1), 0) = "burung yang makan pisang itu berkicau ." (1 = ya)', LR.t3(RNG(1), 0).join(' ') === 'burung yang makan pisang itu berkicau .' ? 1 : 0, 1, 0);
      row('lab-ketergantungan-panjang', 'KN orde 7, j = 0 (R08 0,9325)', LR.knAcc(7, 0), 0.9325, 1e-9); row('lab-ketergantungan-panjang', 'KN orde 7, j = 1 (R08 0,49)', LR.knAcc(7, 1), 0.49, 1e-9); row('lab-ketergantungan-panjang', 'KN orde 5, j = 0 (R08 0,1825)', LR.knAcc(5, 0), 0.1825, 1e-9);
      row('lab-ketergantungan-panjang', 'rekaman LSTM j = 20 (R08 0,9025)', LR.REK.lstm[20], 0.9025, 0); }
    return out;
  };

  if (typeof document === 'undefined' || !W8.Plot) return;   // Node: hanya inti + selftest

  /* =====================================================================
     HERO — jejak kata pertama di hidden state RNN (dihitung dengan core.unroll)
     ===================================================================== */
  VAI.lab('hero-m08', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Dua kalimat Bahasa Mini yang hanya berbeda di kata pertama dibaca RNN kecil; batang menunjukkan jarak hidden state keduanya per langkah: 1,82 lalu menyusut ke 0,05 sebelum kata keenam.');
    el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = W8.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
    const S1 = 'kucing yang makan nasi itu mengeong .'.split(' '), S2 = 'anjing yang makan nasi itu menggonggong .'.split(' ');
    const A = core.unroll.run(S1), B = core.unroll.run(S2), d = core.unroll.dist(A, B), T = S1.length;
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, W8.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const cut = (s, px, font) => { ctx.font = font; if (ctx.measureText(s).width <= px) return s; for (let n = s.length - 1; n > 2; n--) { const t = s.slice(0, n) + '…'; if (ctx.measureText(t).width <= px) return t; } return s.slice(0, 2) + '…'; };
    const STEP = 0.55, HOLD = 6, CYCLE = T * STEP + HOLD;
    const draw = () => {
      const th = Plot.theme(), pad = 14, colW = (w - 2 * pad) / T, shown = reduce ? T : Math.min(T, floor(clock / STEP) + 1), fs = Math.max(10, Math.min(13, colW / 5.2)), narrow = w < 420;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, 'Jejak kata pertama di hidden state RNN', pad, 22, { theme: th, size: 13.5, weight: 700, color: th.ink });
      Plot.text(ctx, narrow ? '‖h_t − h′_t‖, dua kalimat beda kata pertama' : 'jarak ‖h_t − h′_t‖ antara dua kalimat yang hanya beda kata pertama (h = 6)', pad, 40, { theme: th, size: 11.5, color: th.muted });
      const rowY = [54, 80], barTop = 124, barBot = h - 44, mx = 2;
      [S1, S2].forEach((S, k) => S.forEach((tk, t) => {
        const x = pad + t * colW, diff = t === 0 || t === 5, col = k ? th.orange : th.cyan, a0 = t < shown ? 1 : 0.4;
        ctx.globalAlpha = a0 * (diff ? 0.25 : 1); ctx.fillStyle = diff ? col : th.panel2; Plot.rrect(ctx, x + 2, rowY[k], colW - 4, 22, 5); ctx.fill();
        ctx.globalAlpha = a0; ctx.strokeStyle = diff ? col : th.line2; ctx.lineWidth = 1; Plot.rrect(ctx, x + 2.5, rowY[k] + 0.5, colW - 5, 21, 5); ctx.stroke();
        Plot.text(ctx, cut(tk, colW - 8, `500 ${fs}px ${th.mono}`), x + colW / 2, rowY[k] + 15, { theme: th, size: fs, mono: true, align: 'center', color: th.ink }); ctx.globalAlpha = 1;
      }));
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(pad, barBot + 0.5); ctx.lineTo(w - pad, barBot + 0.5); ctx.stroke();
      for (let t = 0; t < T; t++) Plot.text(ctx, String(t + 1), pad + t * colW + colW / 2, barBot + 15, { theme: th, size: 10.5, mono: true, align: 'center', color: th.muted });
      for (let t = 0; t < shown; t++) {
        const x = pad + t * colW, frac = reduce || t < shown - 1 ? 1 : Math.min(1, (clock - t * STEP) / 0.4), bh = ((barBot - barTop) * d[t] * frac) / mx;
        ctx.fillStyle = t === 5 ? th.orange : th.accent; ctx.globalAlpha = 0.88; Plot.rrect(ctx, x + colW * 0.2, barBot - bh, colW * 0.6, Math.max(1.5, bh), 3); ctx.fill(); ctx.globalAlpha = 1;
        Plot.text(ctx, nf(d[t], 2), x + colW / 2, barBot - bh - 6, { theme: th, size: 11.5, mono: true, align: 'center', color: th.ink, weight: 600 });
      }
      const msg = shown >= 6 ? (narrow ? 'naik lagi di langkah 6: token keenam berbeda' : 'naik lagi di langkah 6 hanya karena token keenam memang berbeda') : shown >= 5 ? 'pada "itu" jejak kata pertama tinggal 0,05' : 'bobot yang sama dipakai di setiap langkah';
      Plot.text(ctx, msg, pad, h - 12, { theme: th, size: 11.5, color: th.ink2 });
    };
    const loop = (now) => { if (!vis) return; const dt = Math.min(0.1, Math.max(0, (now - last) / 1000)); last = now; clock += dt; if (clock > CYCLE) clock = 0; draw(); raf = requestAnimationFrame(loop); };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    onVisible(el, (v) => { vis = v; if (v && !reduce) { last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); } });
    size(); clock = T * STEP + 0.01; draw();
  }, { eager: true });

  /* =====================================================================
     Lab 8.1 — Neural LM jendela tetap (training live)
     ===================================================================== */
  const KELAS = (() => {
    const T = () => W8.TXT.mini, map = new Map(), add = (arr, k) => arr.forEach((w) => { if (!map.has(w)) map.set(w, k); });
    return () => {
      if (map.size) return map;
      const M2 = T(); add(['?', 'dan', 'sangat', 'tidak', 'lalu', 'karena', 'siapa', 'apa', 'mana', '</s>'], 'mati'); map.set('ikan', 'hewanmakanan');
      add(M2.NAMA, 'NAMA'); add(M2.HEWAN, 'HEWAN'); add(M2.MAKANAN, 'MAKANAN'); add(M2.BENDA, 'BENDA'); add(M2.TEMPAT, 'TEMPAT'); add(M2.SIFAT, 'SIFAT'); add(M2.ANGKA, 'ANGKA'); add(M2.VT.concat(M2.VI), 'KERJA'); add(Object.values(M2.SUARA), 'SUARA'); add(['<s>', '.'], 'TANDA'); add(M2.FUNGSI, 'FUNGSI');
      return map;
    };
  })();
  const KWARNA = (th) => ({ NAMA: th.cyan, HEWAN: th.green, hewanmakanan: th.green, MAKANAN: th.orange, BENDA: th.yellow, TEMPAT: th.violet, SIFAT: VAI.css('--accent-2') || th.accent, ANGKA: th.red, KERJA: th.ink, SUARA: th.accent, FUNGSI: th.muted, TANDA: th.ink2, mati: th.faint || th.muted });
  const KNAMA = { NAMA: 'nama', HEWAN: 'hewan', MAKANAN: 'makanan', BENDA: 'benda', TEMPAT: 'tempat', SIFAT: 'sifat', ANGKA: 'angka', KERJA: 'kerja', SUARA: 'suara', FUNGSI: 'fungsi', mati: 'tak pernah jadi konteks' };
  VAI.lab('lab-nplm', (el) => {
    const { c, r } = kit(el), P = core.nplm, VOC = W8.TXT.mini.VOCAB, LABELED = new Set(['kucing', 'anjing', 'ikan', 'budi', 'sari', 'satu', 'tujuh', 'pasar', 'dapur', 'mengeong', 'berkokok', 'makan', 'besar', 'nasi', 'buku', 'yang', 'dan']);
    let st = null, running = false, visible = true, target = 1500, hover = -1, job = 0;
    const cfg = () => ({ ctx: +c('ctx').value, m: +c('m').value, n: +c('data').value });
    const evalNow = () => { st.lp = P.logp(st.md, st.te); st.curve.push([st.md.step, P.ppl(st.lp)]); };
    const project = () => { const { md } = st, m = md.m, rows = Array.from({ length: P.V }, (_, i) => Array.from(md.C.subarray(i * m, i * m + m))); if (m === 2) return { xy: rows, evr: null }; const pc = W8.VEC.pca(rows, 2), sc = pc.scores.data; return { xy: rows.map((_, i) => [sc[2 * i], sc[2 * i + 1]]), evr: pc.evr[0] + pc.evr[1] }; };
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const kn = P.KN[st.n][st.ctx + 1], rek = st.n === 20000 ? P.REK[st.ctx + ',' + st.m] : null, xmax = Math.max(1500, target, st.md.step);
      const items = [{ label: 'NPLM (browser)', color: theme.accent }, { label: `KN orde ${st.ctx + 1}`, color: theme.cyan, dash: [6, 4] }, { label: 'lantai eksak', color: theme.green, dash: [2, 3] }]; if (rek) items.splice(1, 0, { label: 'rekaman PyTorch', color: theme.muted, dash: [3, 3] });
      const nr = Plot.legendRows(ctx, items, w - 60, theme).length, a = Plot.area(w, h, { l: 44, r: 22, t: 14 + 16 * nr, b: 34 }), zoom = st.md.step >= 100;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, xmax], y: zoom ? [2.7, 8] : [2.5, 100], ylog: true, yticks: zoom ? [3, 4, 5, 6, 8] : [3, 5, 10, 30, 100], xlabel: 'langkah', theme, xthin: true });
      if (rek) Plot.line(ctx, rek.map((_, i) => i * 250), rek, sx, sy, { color: theme.muted, width: 1.3, dash: [3, 3], clip: a });
      if (kn) Plot.line(ctx, [0, xmax], [kn, kn], sx, sy, { color: theme.cyan, width: 1.4, dash: [6, 4], clip: a });
      Plot.line(ctx, [0, xmax], [P.FLOOR, P.FLOOR], sx, sy, { color: theme.green, width: 1.4, dash: [2, 3], clip: a });
      Plot.line(ctx, st.curve.map((p) => p[0]), st.curve.map((p) => p[1]), sx, sy, { color: theme.accent, width: 2.2, clip: a });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0 - 4, a.w, a.h + 8); ctx.clip(); st.curve.forEach(([x, y]) => Plot.dot(ctx, sx(x), sy(y), 2.6, theme.accent)); ctx.restore();
      if (zoom) Plot.text(ctx, `langkah 0: PPL ${nf(st.curve[0][1], 1)} (di atas sumbu)`, a.x1 - 4, a.y0 + 14, { theme, size: 11, color: theme.muted, align: 'right' });
      Plot.legendWrap(ctx, items, a.x0 + 2, 14, w - 60, theme);
    }, { height: 300 });
    const peta = Plot.mount(r('peta'), ({ ctx, w, h, theme }) => {
      if (!st || !st.xy) return;
      const KL = KELAS(), COL = KWARNA(theme), xs = st.xy.map((p) => p[0]), ys = st.xy.map((p) => p[1]);
      const lx = [Math.min(...xs), Math.max(...xs)], ly = [Math.min(...ys), Math.max(...ys)], px = (lx[1] - lx[0]) * 0.08 || 1, py = (ly[1] - ly[0]) * 0.08 || 1;
      const leg = ['NAMA', 'HEWAN', 'MAKANAN', 'BENDA', 'TEMPAT', 'SIFAT', 'ANGKA', 'KERJA', 'SUARA', 'FUNGSI', 'mati'].map((k) => ({ label: KNAMA[k], color: COL[k], mark: 'dot' }));
      const nr = Plot.legendRows(ctx, leg, w - 16, theme).length, a = Plot.area(w, h, { l: 12, r: 12, t: 22 + 16 * nr, b: 12 });
      const sx = Plot.scale(lx[0] - px, lx[1] + px, a.x0, a.x1), sy = Plot.scale(ly[0] - py, ly[1] + py, a.y1, a.y0);
      Plot.text(ctx, st.m === 2 ? 'tabel C langsung (m = 2)' : `PCA tabel C · 2 komponen = ${nf((st.evr || 0) * 100, 0)}% varians`, 8, 14, { theme, size: 11.5, color: theme.ink2, weight: 600 });
      Plot.legendWrap(ctx, leg, 8, 32, w - 16, theme);
      st.xy.forEach((p, i) => { const k = KL.get(VOC[i]) || 'FUNGSI', X = sx(p[0]), Y = sy(p[1]); if (k === 'mati') { ctx.strokeStyle = COL.mati; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(X, Y, 3.4, 0, 6.283); ctx.stroke(); } else Plot.dot(ctx, X, Y, i === hover ? 5 : 3.4, COL[k]); });
      const small = w < 420;
      st.xy.forEach((p, i) => { if (!(LABELED.has(VOC[i]) && !small) && i !== hover && !(small && ['kucing', 'satu', 'mengeong', 'budi'].includes(VOC[i]))) return; const X = sx(p[0]), Y = sy(p[1]), sz = i === hover ? 12.5 : 11; ctx.font = `500 ${sz}px ${theme.mono}`; const tw = ctx.measureText(VOC[i]).width, left = X + 5 + tw > w - 4; Plot.text(ctx, VOC[i], left ? X - 5 : X + 5, Math.max(a.y0 + 10, Y - 4), { theme, size: sz, mono: true, align: left ? 'right' : 'left', color: i === hover ? theme.ink : theme.ink2, weight: i === hover ? 700 : 500 }); });
      st.map = { sx, sy };
    }, { height: 300 });
    r('peta').addEventListener('mousemove', (e) => { if (!st || !st.map) return; const p = peta.pos(e); let bi = -1, bd = 14 * 14; st.xy.forEach((q, i) => { const dx = st.map.sx(q[0]) - p.x, dy = st.map.sy(q[1]) - p.y, dd = dx * dx + dy * dy; if (dd < bd) { bd = dd; bi = i; } }); if (bi !== hover) { hover = bi; peta.redraw(); } });
    r('peta').addEventListener('mouseleave', () => { hover = -1; peta.redraw(); });
    const readout = () => {
      const kn = P.KN[st.n][st.ctx + 1], last = st.curve[st.curve.length - 1];
      r('out').innerHTML = stat(nf(st.md.step, 0), 'langkah', 'acc') + stat(nfx(last[1], 3), 'PPL uji NPLM') + stat(kn ? nfx(kn, 3) : '–', `PPL uji KN orde ${st.ctx + 1}`, 'cyan') + stat(nfx(P.FLOOR, 3), 'lantai eksak') + stat(st.loss == null ? '–' : nfx(st.loss, 3), 'loss batch terakhir') + stat(nf(st.md.nParams, 0), 'parameter');
    };
    const novel = () => {
      const my = ++job, box = r('baru'), { tr, te, md } = st;
      box.innerHTML = '<p class="m08-busy">Menghitung perbandingan pada posisi berkonteks baru…</p>';
      setTimeout(() => {
        if (my !== job) return;
        const pos = P.novel(tr, te);
        if (!pos.length) { box.innerHTML = `<h4>Konteks baru</h4><p class="small mb0">Dengan konteks ${st.ctx} token, semua konteks di data uji sudah pernah muncul di data latih, jadi tidak ada posisi untuk diuji. Coba konteks 6.</p>`; return; }
        const kn = W8.TXT.ngram(st.ctx + 1, { smoothing: 'kn' }).fit(tr.sents, VOC.slice(1)), lp = st.lp || P.logp(md, te);
        let sN = 0, sK = 0, sT = 0, i = 0; const gap = [], pre = (e) => { const s = te.sents[te.si[e]].concat(['</s>']), k = te.pos[e]; return { s, k }; };
        const chunk = () => {
          if (my !== job) return;
          const t0 = Date.now();
          for (; i < pos.length && Date.now() - t0 < 30; i++) { const e = pos[i], { s, k } = pre(e), ctxW = Array(st.ctx).fill('<s>').concat(s.slice(0, k)).slice(-st.ctx), lk = log(kn.prob(s[k], ctxW)); sN += lp[e]; sK += lk; const tdist = W8.TXT.mini.nextDist(s.slice(0, k)); sT += log(tdist[VOC.indexOf(s[k])]); gap.push([lp[e] - lk, e]); }
          if (i < pos.length) { box.innerHTML = `<p class="m08-busy">Menghitung perbandingan pada posisi berkonteks baru… ${i}/${pos.length}</p>`; setTimeout(chunk, 0); return; }
          const top3 = (p) => Array.from(p.keys()).sort((x, y) => p[y] - p[x]).slice(0, 3).filter((q) => p[q] >= 0.005).map((q) => `${esc(VOC[q])} ${nfx(p[q], 2)}`).join(', ') || '–';
          gap.sort((x, y) => y[0] - x[0]); const pick = []; for (const [, e] of gap) { const key = te.sents[te.si[e]].join(' '); if (!pick.some((q) => te.sents[te.si[q]].join(' ') === key)) pick.push(e); if (pick.length === 3) break; }
          const ex = pick.map((e) => { const { s, k } = pre(e), ctxW = Array(st.ctx).fill('<s>').concat(s.slice(0, k)).slice(-st.ctx), ids = ctxW.map((w) => VOC.indexOf(w)), pn = P.dist(md, ids), pk = Float64Array.from(VOC, (w) => (w === '<s>' ? 0 : kn.prob(w, ctxW))), pt = W8.TXT.mini.nextDist(s.slice(0, k)); return `<li><span class="mono">${esc(ctxW.join(' '))} → <b>${esc(s[k])}</b></span><br><span class="small">NPLM: <span class="mono">${top3(pn)}</span> · KN: <span class="mono">${top3(pk)}</span> · benar: <span class="mono">${top3(pt)}</span></span></li>`; }).join('');
          box.innerHTML = `<h4>Konteks baru (konteks ${st.ctx} token, langkah ${nf(md.step, 0)})</h4><p class="small">${nf(pos.length, 0)} dari ${nf(te.n, 0)} posisi uji (${nf((pos.length / te.n) * 100, 2)}%) punya konteks yang tidak pernah muncul di data latih. Perplexity pada posisi itu: <b>NPLM ${nfx(exp(-sN / pos.length), 3)}</b> · KN orde ${st.ctx + 1} ${nfx(exp(-sK / pos.length), 3)} · kebenaran eksak ${nfx(exp(-sT / pos.length), 3)}.</p><p class="small mb0">Tiga posisi (dari kalimat berbeda) tempat NPLM paling unggul atas KN; dipilih, bukan acak. Angka = peluang tiga token teratas.</p><ol class="small">${ex}</ol>`;
        };
        chunk();
      }, 30);
    };
    const reset = () => {
      running = false; job++; c('run').textContent = 'Latih 1.500 langkah';
      const { ctx, m, n } = cfg();
      st = { ctx, m, n, tr: P.examples(n, 1, ctx), te: P.examples(2000, 2, ctx), md: P.make(ctx, m), curve: [], loss: null, lp: null };
      target = 1500; evalNow(); Object.assign(st, project());
      r('baru').innerHTML = `<h4>Konteks baru</h4><p class="small mb0">Sesudah training berhenti, panel ini membandingkan NPLM, Kneser–Ney orde ${ctx + 1}, dan kebenaran eksak pada posisi uji yang konteks ${ctx} tokennya tidak pernah muncul di data latih.</p>`;
      kurva.redraw(); peta.redraw(); readout();
    };
    const finish = () => { running = false; c('run').textContent = st.md.step >= target ? 'Latih 1.500 langkah lagi' : 'Lanjutkan'; kurva.redraw(); peta.redraw(); readout(); novel(); };
    const loop = () => {
      if (!running || !visible) return;
      const t0 = Date.now();
      while (st.md.step < target && Date.now() - t0 < 22) { st.loss = P.step(st.md, st.tr); if (st.md.step % 100 === 0) { evalNow(); Object.assign(st, project()); kurva.redraw(); peta.redraw(); readout(); break; } }
      if (st.md.step >= target) { finish(); return; }
      requestAnimationFrame(loop);
    };
    onVisible(el, (v) => { visible = v; if (v && running) requestAnimationFrame(loop); });
    c('run').addEventListener('click', () => { if (running) { finish(); return; } if (st.md.step >= target) target = (floor(st.md.step / 1500) + 1) * 1500; running = true; job++; c('run').textContent = 'Jeda'; requestAnimationFrame(loop); });
    c('step').addEventListener('click', () => { if (running) return; st.loss = P.step(st.md, st.tr); evalNow(); Object.assign(st, project()); kurva.redraw(); peta.redraw(); readout(); });
    c('reset').addEventListener('click', reset);
    ['ctx', 'm', 'data'].forEach((k) => c(k).addEventListener('change', reset));
    reset();
  });

  /* =====================================================================
     Lab 8.2 — RNN dibentangkan sepanjang waktu (3D)
     ===================================================================== */
  VAI.lab('lab-rnn-unroll-3d', (el) => {
    const { c, r } = kit(el), U = core.unroll, Wt = U.weights();
    const PRESET = [['kucing yang makan nasi itu mengeong .', 'anjing yang makan nasi itu menggonggong .'], ['budi membaca buku di sekolah .', 'sari membaca buku di sekolah .'], ['tiga tambah empat sama dengan tujuh .', 'dua tambah empat sama dengan enam .']];
    let S1, S2, A, B, T, sel = 0, scale = 1, rk = 0, groups = [], loopObj = [], arrows = [], anim = null;
    const twinOf = (s) => { const T0 = W8.TXT.mini, cls = [T0.NAMA, T0.HEWAN.filter((x) => x !== 'ikan'), T0.ANGKA].find((g) => g.includes(s[0])); const alt = cls ? cls[(cls.indexOf(s[0]) + 1) % cls.length] : s[0] === 'budi' ? 'sari' : 'budi'; return [alt].concat(s.slice(1)); };
    const v = V3.create(el.querySelector('.v3-host'), { height: 360, camera: [1.5, 3.6, 8.5], target: [0, 0.6, 0], grid: { size: 20, div: 20 }, help: 'Seret: putar · Scroll: zoom · Klik kotak: hitungan langkah itu' });
    const sp = 1.55;
    const xPos = (t) => (t - (T - 1) / 2) * sp;
    const build = () => {
      if (!v) return;
      v.clear(); groups = []; arrows = []; loopObj = [];
      const folded = c('lipat').checked;
      for (let t = 0; t < T; t++) {
        const g = v.group({ pos: [folded ? 0 : xPos(t), 0, 0] }), on = t === sel;
        g.visible = !folded || on;
        v.box({ size: [1.05, 0.62, 0.62], pos: [0, 0.31, 0], color: '--violet', opacity: on ? 0.9 : 0.4, parent: g, tip: `<b>Langkah ${t + 1}: "${esc(A[t].tok)}"</b><code>h = [${Array.from(A[t].h, (x) => nfx(x, 2)).join('; ')}]</code>Klik untuk melihat hitungannya.`, onClick: () => select(t) });
        for (let j = 0; j < 6; j++) { const val = A[t].h[j], hg = Math.max(0.03, abs(val) * 1.25); v.box({ size: [0.12, hg, 0.12], pos: [(j - 2.5) * 0.16, 0.64 + hg / 2, 0], color: val >= 0 ? '--cyan' : '--orange', edges: false, opacity: on ? 1 : 0.8, parent: g, tip: `h<sub>${t + 1}</sub>[${j}] = ${nfx(val, 3)}` }); }
        v.label(A[t].tok, null, { follow: g, offset: [0, -0.28, 0.42], cls: 'plain small' });
        groups.push(g);
      }
      for (let t = 1; t < T; t++) { const ar = v.arrow([xPos(t - 1) + 0.56, 0.31, 0], [xPos(t) - 0.56, 0.31, 0], { color: '--violet' }); ar.visible = !folded; arrows.push(ar); }
      const narrow = el.clientWidth < 620, lab = v.label(narrow ? 'W_hh (sama)' : 'W_hh (sama di setiap panah)', [(xPos(0) + xPos(1)) / 2, narrow ? 1.05 : 0.75, 0], { cls: 'small' }); if (folded) lab.visible = false; arrows.push({ set visible(b) { lab.visible = b; } });
      const h0 = v.sphere({ r: 0.1, pos: [xPos(0) - sp * 0.75, 0.31, 0], color: '--muted', tip: '<b>h₀ = 0</b>Hidden state awal.' }); const h0l = v.label('h₀ = 0', [xPos(0) - sp * 0.75, -0.2, 0.3], { cls: 'plain small' }); h0.visible = !folded; h0l.visible = !folded; arrows.push(h0, { set visible(b) { h0l.visible = b; } });
      const loop = v.tube([[0.55, 0.31, 0], [1.05, 0.31, 0.55], [0, 0.31, 1.05], [-1.05, 0.31, 0.55], [-0.56, 0.31, 0.05]], { radius: 0.028, color: '--violet', opacity: 0.9 });
      const ll = v.label('W_hh: keluaran kembali sebagai masukan', [0, 0.1, 1.25], { cls: 'small' }); loop.visible = folded; ll.visible = folded; loopObj = [loop, { set visible(b) { ll.visible = b; } }];
      if (!build.fitted) { v.fit(null, 1.05, narrow ? [0.9, 0.6, 0.8] : [0.25, 0.55, 1]); build.fitted = true; }
    };
    const setFold = (folded) => { if (!v) return; arrows.forEach((a) => { a.visible = false; }); loopObj.forEach((o) => { o.visible = false; }); groups.forEach((g) => { g.visible = true; }); anim = { folded, t0: performance.now() }; };
    if (v) v.onFrame(() => {
      if (!anim) return;
      const u = Math.min(1, (performance.now() - anim.t0) / 650), e = u * u * (3 - 2 * u);
      groups.forEach((g, t) => { const x = xPos(t); g.position.x = anim.folded ? x * (1 - e) : x * e; });
      if (u >= 1) { const f = anim.folded; anim = null; groups.forEach((g, t) => { g.visible = !f || t === sel; }); arrows.forEach((a) => { a.visible = !f; }); loopObj.forEach((o) => { o.visible = f; }); if (f) v.fit(groups[sel], 1.6, [0.35, 0.6, 1]); else { build.fitted = false; v.fit(null, 1.05, el.clientWidth < 620 ? [0.9, 0.6, 0.8] : [0.25, 0.55, 1]); build.fitted = true; } }
    });
    const plot = Plot.mount(r('selisih'), ({ ctx, w, h, theme }) => {
      if (!A) return;
      const twin = c('kembar').checked, ys = twin ? U.dist(A, B) : A.map((s) => sqrt(s.h.reduce((q, x) => q + x * x, 0))), a = Plot.area(w, h, { l: 40, r: 12, t: 24, b: 28 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0.5, T + 0.5], y: [0, twin ? 2.5 : 2.6], xticks: Array.from({ length: T }, (_, i) => i + 1), xfmt: (x) => { const tk = A[x - 1] ? A[x - 1].tok : ''; return w < 480 ? String(x) : tk.length > 7 ? tk.slice(0, 6) + '…' : tk; }, yticks: 3, theme });
      Plot.text(ctx, twin ? `‖h_t − h′_t‖: kalimat kembar "${B[0].tok} …"` : '‖h_t‖ per langkah', a.x0, 15, { theme, size: 11.5, color: theme.ink2, weight: 600 });
      ys.forEach((y, t) => { ctx.fillStyle = t === sel ? theme.accent : theme.violet; ctx.globalAlpha = t === sel ? 0.95 : 0.6; const x = sx(t + 1), bw = Math.min(26, (a.w / T) * 0.55); ctx.fillRect(x - bw / 2, sy(y), bw, sy(0) - sy(y)); ctx.globalAlpha = 1; Plot.text(ctx, nf(y, 2), x, sy(y) - 4, { theme, size: 10.5, mono: true, align: 'center', color: theme.ink2 }); });
    }, { height: 150 });
    const info = () => {
      const s = A[sel], fmt = (x) => (x >= 0 ? '+' : '−') + nfx(abs(x), 3);
      r('hitung').innerHTML = `<h4>Langkah ${sel + 1}: x = "${esc(s.tok)}"${scale !== 1 ? ` · W_hh × ${nf(scale, 1)}` : ''}</h4><div class="table-wrap"><table class="m08-num"><thead><tr><th>j</th><th>W_hh·h<sub>t−1</sub></th><th>+ kolom W_ih</th><th>= pra</th><th>h<sub>t</sub></th></tr></thead><tbody>${Array.from({ length: 6 }, (_, j) => `<tr><td>${j}</td><td class="mono">${fmt(s.wh[j])}</td><td class="mono">${fmt(s.wx[j])}</td><td class="mono">${fmt(s.pre[j])}</td><td class="mono"><b>${fmt(s.h[j])}</b></td></tr>`).join('')}</tbody></table></div><p class="small mb0">Kolom pertama memakai h<sub>t−1</sub> dari langkah ${sel}${sel ? '' : ' (h₀ = 0)'} dan matriks W_hh yang sama dengan semua langkah lain.</p>`;
    };
    const readout = () => {
      const s = A[sel], nh = sqrt(s.h.reduce((q, x) => q + x * x, 0)), twin = c('kembar').checked;
      r('out').innerHTML = stat(`${sel + 1} / ${T}`, 'langkah aktif', 'acc') + stat(nfx(scale * Wt.smax, 2), 'σ_max(W_hh)') + stat(nfx(scale * Wt.rho, 2), 'radius spektral W_hh') + stat(nfx(nh, 3), '‖h_t‖') + (twin ? stat(nfx(U.dist(A, B)[sel], 3), '‖h_t − h′_t‖', 'cyan') : '') + stat(nf(U.params, 0), 'parameter (PyTorch, dua bias)');
    };
    function select(t) { sel = t; c('t').value = t + 1; VAI.refreshControls(el); build(); plot.redraw(); info(); readout(); }
    const compute = (keepSel) => {
      const k = +c('kal').value;
      if (k < 3) { S1 = PRESET[k][0].split(' '); S2 = PRESET[k][1].split(' '); } else { S1 = W8.TXT.mini.sample(RNG(9000 + rk)); S2 = twinOf(S1); }
      scale = +c('s').value; A = U.run(S1, scale); B = U.run(S2, scale);
      if (T !== S1.length) build.fitted = false;
      T = S1.length;
      c('t').max = T; if (!keepSel || sel >= T) sel = 0; c('t').value = sel + 1; VAI.refreshControls(el);
      build(); plot.redraw(); info(); readout();
    };
    c('kal').addEventListener('change', () => compute(false));
    c('t').addEventListener('input', () => select(+c('t').value - 1));
    c('s').addEventListener('input', VAI.debounce(() => compute(true), 40));
    c('kembar').addEventListener('change', () => { plot.redraw(); readout(); });
    c('lipat').addEventListener('change', () => setFold(c('lipat').checked));
    c('acak').addEventListener('click', () => { rk++; c('kal').value = '3'; compute(false); });
    compute(false);
  });

  /* =====================================================================
     Lab 8.3 — Gradien yang memudar (simulasi eksak)
     ===================================================================== */
  VAI.lab('lab-gradien-memudar', (el) => {
    const { c, r } = kit(el), J = core.jac; let cur = null, pins = [];
    const opts = () => ({ model: c('model').dataset.value || 'rnn', s: +c('s').value, xs: +c('xs').value, mode: c('mode').value, linear: c('lin').checked, bf: +c('bf').value });
    const label = (o) => (o.model === 'lstm' ? `LSTM b_f = ${nf(o.bf, 1)}` : `RNN ${o.mode === 'orto' ? 'orto' : 'Gauss'} s = ${nf(o.s, 1)}${o.linear ? ' linear' : ''}${o.xs !== 1 ? ' input ' + nf(o.xs, 1) : ''}`);
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!cur) return;
      const PAL = [theme.cyan, theme.violet, theme.green, theme.yellow, theme.orange, theme.red];
      const items = [{ label: label(cur.o), color: theme.accent }, { label: cur.o.model === 'lstm' ? 'jalur aditif saja: max Π f' : 'batas s^jarak', color: theme.muted, dash: [5, 4] }].concat(pins.map((p, i) => ({ label: p.label, color: PAL[i % PAL.length] })));
      const nr = Plot.legendRows(ctx, items, w - 70, theme).length, a = Plot.area(w, h, { l: 52, r: 12, t: 14 + 16 * nr, b: 34 });
      const lo = -30, hi = 5, sx = Plot.scale(1, 60, a.x0, a.x1), sy = Plot.scale(lo, hi, a.y1, a.y0), YT = [-30, -25, -20, -15, -10, -5, 0, 5];
      Plot.axes(ctx, a, { x: [1, 60], y: [lo, hi], yticks: YT, yfmt: () => '', xticks: [1, 10, 20, 30, 40, 50, 60], xlabel: 'jarak T − t (langkah)', theme });
      ctx.save(); YT.forEach((e) => { const y = sy(e), ex = String(e).replace('-', '−'); ctx.font = `500 9.5px ${theme.font}`; const wE = ctx.measureText(ex).width; ctx.font = `500 11.5px ${theme.font}`; const w10 = ctx.measureText('10').width, x1 = a.x0 - 6; Plot.text(ctx, '10', x1 - wE - w10, y + 4, { theme, size: 11.5 }); Plot.text(ctx, ex, x1 - wE, y - 1, { theme, size: 9.5 }); }); ctx.restore();
      const X = Array.from({ length: 60 }, (_, i) => i + 1), clipv = (v) => (isFinite(v) ? Math.max(lo - 1, Math.min(hi + 1, v)) : null);
      pins.forEach((p, i) => Plot.line(ctx, X, p.lg.map(clipv), sx, sy, { color: PAL[i % PAL.length], width: 1.3, clip: a, alpha: 0.85 }));
      Plot.line(ctx, X, cur.bound.map(clipv), sx, sy, { color: theme.muted, width: 1.4, dash: [5, 4], clip: a });
      Plot.line(ctx, X, cur.lg.map(clipv), sx, sy, { color: theme.accent, width: 2.4, clip: a });
      ctx.save(); ctx.strokeStyle = theme.line2; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(a.x0, sy(0) + 0.5); ctx.lineTo(a.x1, sy(0) + 0.5); ctx.stroke(); ctx.restore();
      if (cur.lg.some((v) => v < lo)) Plot.text(ctx, `di bawah 10⁻³⁰: terpotong (minimum ${sci(0, 1, Math.min(...cur.lg.filter(isFinite)))})`, a.x1 - 4, a.y1 - 6, { theme, size: 11, align: 'right', color: theme.muted });
      Plot.legendWrap(ctx, items, a.x0 + 2, 14, w - 70, theme);
    }, { height: 320 });
    const compute = () => {
      const o = opts();
      el.querySelectorAll('[data-only]').forEach((n) => { n.style.display = n.dataset.only === o.model ? '' : 'none'; });
      if (o.model === 'lstm') { const L = J.lstm(o.bf); cur = { o, lg: L.lg, bound: L.lgProdF, meanF: L.meanF }; }
      else { const R = J.rnn(o); cur = { o, lg: R.lg, bound: R.bound, R }; }
      const at = (d) => sciH(0, 1, cur.lg[d - 1]);
      let html = stat(at(1), 'jarak 1') + stat(at(10), 'jarak 10') + stat(at(20), 'jarak 20', 'acc') + stat(at(60), 'jarak 60');
      if (o.model === 'lstm') html += stat(nfx(cur.meanF, 3), 'rata-rata forget gate f', 'cyan') + stat(sciH(0, 1, cur.bound[59]), 'max Π f, jarak 60');
      else html += stat(nfx(cur.R.sigma, 2), 'σ_max(W_hh)', 'cyan') + stat(nfx(cur.R.rho, 2), 'radius spektral') + stat(cur.R.meanAbsH > 1e4 ? sciH(cur.R.meanAbsH, 1) : nfx(cur.R.meanAbsH, 3), cur.R.meanAbsH > 10 ? 'rata-rata |h|: state meledak' : 'rata-rata |h|', cur.R.meanAbsH > 10 ? 'acc' : '');
      r('out').innerHTML = html;
      plot.redraw();
    };
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    c('pin').addEventListener('click', () => { if (!cur) return; pins.push({ label: label(cur.o), lg: cur.lg.slice() }); if (pins.length > 6) pins.shift(); plot.redraw(); });
    c('unpin').addEventListener('click', () => { pins = []; plot.redraw(); });
    compute();
  });

  /* =====================================================================
     Lab 8.4 — Inspektur gate LSTM (bobot rancangan tangan)
     ===================================================================== */
  VAI.lab('lab-lstm-gate', (el) => {
    const { c, r } = kit(el), Gt = core.gate; let seq = Array.from('AxByB]'), res = null, rk = 0;
    const ROWS = [['i', 0, 'gate', 'i_m'], ['f', 0, 'gate', 'f_m'], ['g', 0, 'pm', 'g_m'], ['o', 0, 'gate', 'o_m'], ['c', 0, 'pm', 'c_m'], ['h', 0, 'pm', 'h_m'], ['i', 1, 'gate', 'i_s'], ['f', 1, 'gate', 'f_s'], ['g', 1, 'pm', 'g_s'], ['o', 1, 'gate', 'o_s'], ['c', 1, 'pm', 'c_s'], ['h', 1, 'pm', 'h_s']];
    const K = () => ({ K1: +c('K1').value, K2: +c('K2').value });
    const peta = Plot.mount(r('peta'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const tr = res.trace, Tn = tr.length, lw = 46, top = 34, cellH = (h - top - 26) / 12, maxCols = Math.max(8, floor((w - lw - 10) / 13));
      let cols = Array.from({ length: Tn }, (_, t) => t), gap = -1;
      if (Tn > maxCols) { const half = floor((maxCols - 1) / 2); cols = Array.from({ length: half }, (_, t) => t).concat([-1], Array.from({ length: half }, (_, t) => Tn - half + t)); gap = half; }
      const cw = (w - lw - 10) / cols.length;
      Plot.text(ctx, Plot.fitText(ctx, [`${Tn} langkah${gap >= 0 ? ' (kolom tengah diringkas)' : ''} · gate: 0 → 1 (viridis) · g, c, h: −1 → 1 (biru → merah)`, `${Tn} langkah${gap >= 0 ? ' (diringkas)' : ''} · gate 0 → 1 · g, c, h −1 → 1`, `${Tn} langkah${gap >= 0 ? ' (diringkas)' : ''}`], w - 16, { theme, size: 11.5, weight: 600 }), 8, 16, { theme, size: 11.5, color: theme.ink2, weight: 600 });
      ROWS.forEach(([nm, u, kind, lab], ri) => {
        const y = top + ri * cellH; Plot.text(ctx, lab, lw - 6, y + cellH / 2 + 4, { theme, size: 11, mono: true, align: 'right', color: ri < 6 ? theme.ink : theme.muted });
        cols.forEach((t, k) => { const x = lw + k * cw; if (t < 0) { Plot.text(ctx, '…', x + cw / 2, y + cellH / 2 + 4, { theme, size: 12, align: 'center' }); return; } const v = tr[t][nm][u], col = kind === 'gate' ? Plot.cmap('viridis', v) : Plot.cmap('diverge', (v + 1) / 2); ctx.fillStyle = Plot.rgb(col); ctx.fillRect(x + 0.5, y + 0.5, cw - 1, cellH - 1); if (cw > 46 && cellH > 14) { const lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]; Plot.text(ctx, abs(v) < 1e-3 && v !== 0 ? sci(v, 1) : nfx(v, abs(v) >= 0.99 && abs(v) < 1 ? 5 : 3), x + cw / 2, y + cellH / 2 + 4, { theme, size: 10.5, mono: true, align: 'center', color: lum > 140 ? '#111' : '#f4f4f4' }); } });
      });
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(lw, top + 6 * cellH + 0.5); ctx.lineTo(w - 10, top + 6 * cellH + 0.5); ctx.stroke();
      cols.forEach((t, k) => { if (t < 0) return; const x = lw + k * cw, tok = tr[t].tok; if (tok === ']') { ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(x + 1, top + 1, cw - 2, 12 * cellH - 2); ctx.lineWidth = 1; } if (cw >= 9) Plot.text(ctx, tok, x + cw / 2, top + 12 * cellH + 15, { theme, size: Math.min(12, cw), mono: true, align: 'center', color: tok === ']' ? theme.accent : theme.ink2 }); });
    }, { height: 300 });
    const cm = Plot.mount(r('cm'), ({ ctx, w, h, theme }) => {
      if (!res) return;
      const Tn = res.cm.length, a = Plot.area(w, h, { l: 44, r: 16, t: 22, b: 38 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, Math.max(1, Tn - 1)], y: [-1.05, 1.05], yticks: [-1, 0, 1], xlabel: 'langkah', theme, xthin: true });
      const stepK = Math.max(1, floor(Tn / 800)), xs = [], ys = []; for (let t = 0; t < Tn; t += stepK) { xs.push(t); ys.push(res.cm[t]); } xs.push(Tn - 1); ys.push(res.cm[Tn - 1]);
      Plot.line(ctx, xs, ys, sx, sy, { color: theme.cyan, width: 2, clip: a });
      Plot.text(ctx, 'cell state c_m (memori) per langkah', a.x0, 14, { theme, size: 11.5, color: theme.ink2, weight: 600 });
    }, { height: 170 });
    const update = () => {
      const k = K(); res = Gt.run(seq, { K1: k.K1, K2: k.K2 });
      const lastB = seq.lastIndexOf(']'), first = seq[0];
      let ans = null, hm = null; if (lastB >= 0) { hm = res.trace.length ? res.trace[lastB].h[0] : res.h[0]; ans = Gt.jawab(hm); }
      const want = first === 'A' || first === 'B' ? first : null, cls = ans == null ? '' : ans === 'tidak tahu' ? 'idk' : want && ans === want ? 'ok' : want ? 'bad' : 'idk';
      r('jawab').innerHTML = ans == null ? '<h4>Belum ada tanda <code>]</code></h4><p class="small mb0">Tambahkan <code>]</code> untuk membaca jawaban: h_m &gt; 0,01 → A, h_m &lt; −0,01 → B, selain itu "tidak tahu".</p>' : `<h4>Tebakan di <code>]</code>: <span class="m08-answer ${cls}">${ans}</span> (h_m = ${nfx(hm, 5)})</h4><p class="small mb0">Simbol pertama: <b>${want || esc(first) + ' (bukan A/B)'}</b>${want ? (ans === want ? ' → benar.' : ans === 'tidak tahu' ? ' → model tidak yakin.' : ' → salah.') : '.'} f_m = σ(K2) = ${nfx(sig(k.K2), 5)} · i_m sesudah langkah pertama ≈ ${sciH(sig(k.K1 - 21 * 0.761339), 1)}.</p>`;
      r('out').innerHTML = stat(ans || '–', 'tebakan', 'acc') + stat(hm == null ? '–' : nfx(hm, 5), 'h_m di ]') + stat(nfx(res.cm[res.cm.length - 1] || 0, 5), 'c_m akhir', 'cyan') + stat(nf(seq.length, 0), 'panjang sekuens') + stat(nfx(sig(k.K2), 5), 'f_m = σ(K2)');
      peta.redraw(); cm.redraw();
    };
    el.querySelectorAll('[data-tok]').forEach((b) => b.addEventListener('click', () => { if (seq.length > 400) seq = []; seq.push(b.dataset.tok); update(); }));
    c('hapus').addEventListener('click', () => { seq.pop(); update(); });
    c('awal').addEventListener('click', () => { seq = Array.from('AxByB]'); update(); });
    c('acak').addEventListener('click', () => { const g = RNG(4242 + rk++), L = +c('L').value; seq = ['AB'[floor(g.uniform() * 2)]]; for (let q = 0; q < L; q++) seq.push('ABxy'[floor(g.uniform() * 4)]); seq.push(']'); update(); });
    c('ax').addEventListener('click', () => { seq = ['A'].concat(Array(+c('L').value).fill('x'), [']']); update(); });
    c('buruk').addEventListener('click', () => { seq = ['A'].concat(Array(+c('k').value).fill('B'), [']']); update(); });
    c('desain').addEventListener('click', () => { c('K1').value = 8; c('K2').value = 10; VAI.refreshControls(el); update(); });
    ['K1', 'K2'].forEach((k) => c(k).addEventListener('input', VAI.debounce(update, 30)));
    update();
  });

  /* =====================================================================
     Lab 8.5 — char-RNN menulis (training live, GRU core.gru)
     ===================================================================== */
  VAI.lab('lab-char-rnn', (el) => {
    const { c, r } = kit(el), D = core.charData();
    if (!D) { r('sampel').innerHTML = '<div>Aset teks-uu28-2014 tidak dimuat.</div>'; return; }
    const CK = [0, 100, 200, 400, 600, 1000], H = 48, B = 8, T = 32, LR = 0.01, prime = Array.from('pasal ', (q) => D.stoi.get(q));
    let g, rb, evals, samples, running = false, visible = true, ev = null, lastLoss = null, trainMs = 0, sk = 0, actsShow = null, best = null;
    const dec = (ids) => ids.map((i) => D.chars[i]).join('');
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!evals) return;
      const items = [{ label: 'GRU di browser', color: theme.accent }, { label: 'rekaman PyTorch R08', color: theme.muted, dash: [3, 3] }, { label: 'entropi unigram 4,239', color: theme.green, dash: [2, 3] }];
      const nr = Plot.legendRows(ctx, items, w - 60, theme).length, a = Plot.area(w, h, { l: 44, r: 22, t: 14 + 16 * nr, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 1000], y: [1.5, 6], yticks: [2, 3, 4, 5, 6], xlabel: 'langkah', ylabel: 'bit/kar', theme });
      Plot.line(ctx, core.charRek.steps, core.charRek.H48, sx, sy, { color: theme.muted, width: 1.3, dash: [3, 3], clip: a });
      Plot.line(ctx, [0, 1000], [D.H0, D.H0], sx, sy, { color: theme.green, width: 1.3, dash: [2, 3], clip: a });
      Plot.line(ctx, evals.map((e) => e[0]), evals.map((e) => e[1]), sx, sy, { color: theme.accent, width: 2.2, clip: a });
      evals.forEach(([x, y]) => Plot.dot(ctx, sx(x), sy(y), 2.8, theme.accent));
      if (running && g.step % 100) Plot.vline(ctx, a, sx(g.step), theme.line2, [2, 3]);
      Plot.legendWrap(ctx, items, a.x0 + 2, 14, w - 60, theme);
    }, { height: 260 });
    const showSamples = () => {
      const T0 = +c('T').value, rows = CK.filter((s) => samples[s]).map((s) => `<div><b>langkah ${nf(s, 0)} · ${nfx(evals.find((e) => e[0] === s)[1], 3)} bpc</b>${esc(samples[s])}</div>`);
      const now = dec(g.sample(prime, 160, T0, RNG(7000 + sk)));
      rows.push(`<div><b>sekarang · langkah ${nf(g.step, 0)} · temperature ${nf(T0, 1)}</b>${esc(now)}</div>`);
      r('sampel').innerHTML = rows.join('');
    };
    const showNeuron = () => {
      const u = +c('unit').value; if (!actsShow) actsShow = g.acts(D.val.subarray(0, 300));
      const txt = D.valText.slice(0, 300); let html = '';
      for (let t = 0; t < txt.length; t++) { const v = actsShow[t * H + u], pct = Math.round(Math.min(1, abs(v)) * 75); html += `<span style="background:color-mix(in srgb, var(${v >= 0 ? '--cyan' : '--orange'}) ${pct}%, transparent)">${txt[t] === ' ' ? '&nbsp;' : esc(txt[t])}</span>`; }
      r('neuron').innerHTML = html;
      r('neuronlabel').innerHTML = `<b>Unit ${u}</b> pada 300 karakter pertama teks validasi (cyan = aktivasi positif, jingga = negatif; makin pekat makin besar |h|)${best && best.u === u ? ` · korelasi dengan "${best.label}": r = ${nfx(best.r, 2)}` : ''}.`;
    };
    const readout = () => { const last = evals[evals.length - 1]; r('out').innerHTML = stat(nf(g.step, 0), 'langkah', 'acc') + stat(nfx(last[1], 3), `bpc validasi (langkah ${nf(last[0], 0)})`) + stat(lastLoss == null ? '–' : nfx(lastLoss / LN2, 3), 'bpc batch latih terakhir') + stat(nf(trainMs / 1000, 1) + ' dtk', 'waktu training', 'cyan') + stat(nf(g.nParams, 0), 'parameter'); };
    const reset = () => { running = false; ev = null; c('run').textContent = 'Mulai training'; g = core.gru(D.V, H, 8); rb = RNG(8); evals = [[0, g.bpc(D.val, 256)]]; samples = { 0: dec(g.sample(prime, 160, 0.8, RNG(1))) }; lastLoss = null; trainMs = 0; actsShow = null; best = null; kurva.redraw(); showSamples(); showNeuron(); readout(); };
    const stop = (txt) => { running = false; c('run').textContent = txt; kurva.redraw(); readout(); };
    const loop = () => {
      if (!running || !visible) return;
      const t0 = Date.now();
      if (ev) { if (ev.run(24)) { evals.push([g.step, ev.value]); if (CK.includes(g.step)) samples[g.step] = dec(g.sample(prime, 160, 0.8, RNG(1))); ev = null; actsShow = null; kurva.redraw(); showSamples(); showNeuron(); readout(); if (g.step >= 1000) { stop('Training selesai (ulang: Reset)'); return; } } requestAnimationFrame(loop); return; }
      while (Date.now() - t0 < 26) {
        const seqs = []; for (let b = 0; b < B; b++) { const s = floor(rb.uniform() * (D.ntr - T - 1)); seqs.push(D.train.subarray(s, s + T + 1)); }
        g.zero(); lastLoss = g.trainBatch(seqs, T); g.adam(LR, 1.0);
        if (g.step % 100 === 0) { ev = g.bpcEval(D.val, 256); break; }
      }
      trainMs += Date.now() - t0;
      if (g.step % 20 === 0) { kurva.redraw(); readout(); }
      requestAnimationFrame(loop);
    };
    onVisible(el, (v) => { visible = v; if (v && running) requestAnimationFrame(loop); });
    c('run').addEventListener('click', () => { if (g.step >= 1000 && !ev) return; if (running) { stop('Lanjutkan'); return; } running = true; c('run').textContent = 'Jeda'; requestAnimationFrame(loop); });
    c('reset').addEventListener('click', reset);
    c('T').addEventListener('input', VAI.debounce(showSamples, 60));
    c('resample').addEventListener('click', () => { sk++; showSamples(); });
    c('unit').addEventListener('input', VAI.debounce(showNeuron, 30));
    c('cari').addEventListener('click', () => {
      const fit = c('fitur').value, txt = D.valText, n = txt.length, A = g.acts(D.val); let depth = 0; const f = new Float64Array(n);
      for (let t = 0; t < n; t++) { const ch = txt[t]; if (fit === 'kurung') { if (ch === '(') depth++; f[t] = depth > 0 ? 1 : 0; if (ch === ')') depth = max(0, depth - 1); } else f[t] = fit === 'huruf' ? (/[a-z]/.test(ch) ? 1 : 0) : /[0-9]/.test(ch) ? 1 : 0; }
      let bu = 0, br = 0; for (let j = 0; j < H; j++) { let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0; for (let t = 0; t < n; t++) { const x = A[t * H + j], y = f[t]; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; } const rr = (n * sxy - sx * sy) / sqrt((n * sxx - sx * sx) * (n * syy - sy * sy) || 1); if (abs(rr) > abs(br)) { br = rr; bu = j; } }
      best = { u: bu, r: br, label: c('fitur').selectedOptions[0].textContent }; c('unit').value = bu; VAI.refreshControls(el); showNeuron();
    });
    reset();
  });

  /* =====================================================================
     Lab 8.6 — Uji ketergantungan jarak jauh (KN di browser + rekaman neural R08)
     ===================================================================== */
  VAI.lab('lab-ketergantungan-panjang', (el) => {
    const { c, r } = kit(el), LR = core.lr, th0 = Plot.theme();
    const MODELS = [
      { id: 'kn3', label: 'KN orde 3', n: 3, dash: [6, 4] }, { id: 'kn5', label: 'KN orde 5', n: 5, dash: [6, 4] }, { id: 'kn7', label: 'KN orde 7', n: 7, dash: [6, 4], on: true }, { id: 'kn9', label: 'KN orde 9', n: 9, dash: [6, 4] },
      { id: 'nplm6', label: 'NPLM jendela 6', dash: [2, 3], on: true }, { id: 'nplm10', label: 'NPLM jendela 10', dash: [2, 3], on: true },
      { id: 'rnn', label: 'RNN h32 lr 0,005' }, { id: 'rnn01', label: 'RNN h32 lr 0,01' }, { id: 'rnn64', label: 'RNN h64', on: true }, { id: 'rnnj2', label: 'RNN latih j 0–2' },
      { id: 'gru', label: 'GRU h32', width: 2.6, on: true }, { id: 'lstm', label: 'LSTM h32', width: 2.6, on: true },
    ];
    const COLORS = (th) => ({ kn3: th.muted, kn5: th.ink2, kn7: th.cyan, kn9: th.violet, nplm6: th.yellow, nplm10: th.orange, rnn: th.muted, rnn01: th.ink2, rnn64: th.red, rnnj2: th.faint || th.muted, gru: th.green, lstm: th.accent });
    const on = new Set(MODELS.filter((m) => m.on).map((m) => m.id)), knTodo = []; let ek = 0, done = 0;
    [3, 5, 7, 9].forEach((n) => { for (let j = 0; j <= 20; j++) knTodo.push([n, j]); });
    r('checks').innerHTML = MODELS.map((m) => `<label class="toggle"><input type="checkbox" data-m="${m.id}"${m.on ? ' checked' : ''}> ${esc(m.label)}</label>`).join('');
    const accOf = (m, j) => (m.n ? LR.peek(m.n, j) : LR.REK[m.id][j]);
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      const COL = COLORS(theme), vis = MODELS.filter((m) => on.has(m.id)), items = vis.map((m) => ({ label: m.label, color: COL[m.id], dash: m.dash }));
      const nr = Plot.legendRows(ctx, items, w - 60, theme).length, a = Plot.area(w, h, { l: 44, r: 12, t: 14 + 16 * nr, b: 34 });
      const sx = Plot.scale(5, 25, a.x0, a.x1), sy = Plot.scale(0, 1.05, a.y1, a.y0);
      ctx.fillStyle = theme.line; ctx.globalAlpha = 0.55; ctx.fillRect(sx(5), a.y0, sx(15) - sx(5), a.h); ctx.globalAlpha = 1;
      Plot.axes(ctx, a, { x: [5, 25], y: [0, 1.05], xticks: [5, 10, 15, 20, 25], yticks: [0, 0.2, 0.4, 0.6, 0.8, 1], yfmt: (v) => nf(v, 1), xlabel: 'jarak subjek → suara (token)', theme });
      Plot.text(ctx, 'jarak latih 5–15', sx(10), a.y1 - 6, { theme, size: 11, align: 'center', color: theme.muted });
      Plot.line(ctx, [5, 25], [0.2, 0.2], sx, sy, { color: theme.muted, width: 1.2, dash: [4, 4], clip: a }); Plot.text(ctx, 'tebakan acak 20%', a.x1 - 2, sy(0.2) + 14, { theme, size: 11, align: 'right', color: theme.muted });
      const j = +c('j').value; Plot.vline(ctx, a, sx(5 + j), theme.line2, [2, 3]);
      const X = Array.from({ length: 21 }, (_, q) => 5 + q);
      vis.forEach((m) => { const ys = X.map((_, q) => { const v = accOf(m, q); return v == null ? null : v; }); Plot.line(ctx, X, ys, sx, sy, { color: COL[m.id], width: m.width || 1.8, dash: m.dash, clip: a }); });
      Plot.legendWrap(ctx, items, a.x0 + 2, 14, w - 60, theme);
      if (done < knTodo.length) Plot.text(ctx, `menghitung KN di browser… ${done}/${knTodo.length}`, a.x1 - 4, a.y0 + 14, { theme, size: 11, align: 'right', color: theme.ink2 });
    }, { height: 320 });
    const contoh = () => {
      const j = +c('j').value, s = LR.t3(RNG(5000 + ek), j), p = s.indexOf('itu') + 1;
      const kn = [5, 7, 9].map((n) => { const gss = LR.guess(n, s.slice(0, p)); return `KN-${n}: ${esc(gss)} ${gss === s[p] ? '✓' : '✗'}`; }).join(' · ');
      r('contoh').innerHTML = s.map((tk, i) => `<span class="${i === 0 ? 'subj' : i === p ? 'ans' : i >= 4 && i < 4 + j ? 'adj' : ''}">${esc(tk)}</span>`).join('') + `<span style="border:0;background:none">→ ${kn}</span>`;
    };
    const readout = () => {
      const j = +c('j').value; r('out').innerHTML = stat(`${5 + j}`, `jarak (j = ${j})`, 'acc') + MODELS.filter((m) => on.has(m.id)).map((m) => { const v = accOf(m, j); return stat(v == null ? '…' : nf(v * 100, 1) + '%', m.label); }).join('');
    };
    const konfig = () => {
      const box = r('konfig'); box.style.display = c('konfig').checked ? '' : 'none';
      box.innerHTML = '<h4>Konfigurasi rekaman (riset R08, PyTorch 2.16, CPU)</h4><div class="table-wrap"><table class="m08-num"><thead><tr><th>model</th><th>parameter</th><th>lr</th><th>langkah</th><th>detik</th></tr></thead><tbody>' + [['NPLM jendela 6 (m 16, h 64)', '13.336', '0,005', '2.000', '25,5'], ['NPLM jendela 10', '17.432', '0,005', '2.000', '30,8'], ['RNN h32 (embedding 16)', '5.912', '0,005', '2.000', '32,9'], ['RNN h32', '5.912', '0,01', '3.000', '47,0'], ['RNN h64', '12.376', '0,005', '3.000', '49,0'], ['RNN h32 latih j 0–2', '5.912', '0,005', '3.000', '35,5'], ['GRU h32', '9.112', '0,01', '2.000', '48,0'], ['LSTM h32', '10.712', '0,01', '2.000', '30,5']].map((q) => `<tr>${q.map((x) => `<td>${x}</td>`).join('')}</tr>`).join('') + '</tbody></table></div><p class="small mb0">Semua: latih 5.000 kalimat (j seragam 0–10, seed 11), batch 64, Adam, clipping norma 1,0, seed 8; uji 400 kalimat per j (seed 1000 + j). Satu seed per konfigurasi: perlakukan sebagai contoh, bukan hukum.</p>';
    };
    const work = () => {
      const t0 = Date.now();
      while (done < knTodo.length && Date.now() - t0 < 25) { const [n, j] = knTodo[done++]; LR.knAcc(n, j); }
      plot.redraw(); readout();
      if (done < knTodo.length) setTimeout(work, 0); else contoh();
    };
    el.addEventListener('change', (e) => { const m = e.target.dataset && e.target.dataset.m; if (m) { if (e.target.checked) on.add(m); else on.delete(m); plot.redraw(); readout(); } if (e.target === c('konfig')) konfig(); });
    c('j').addEventListener('input', VAI.debounce(() => { plot.redraw(); readout(); contoh(); }, 30));
    c('contoh').addEventListener('click', () => { ek++; contoh(); });
    konfig(); plot.redraw(); readout(); r('contoh').innerHTML = '<span style="border:0;background:none" class="m08-busy">menyiapkan data T3 diperpanjang…</span>';
    setTimeout(work, 50);
  });
})();
