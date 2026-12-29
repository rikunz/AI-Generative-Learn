/* ==========================================================================
   NN — neural network mini untuk lab (classic script → window.NN)
   1) NN.mlp(...)  : MLP dengan backprop + Adam/SGD, cukup cepat untuk training live di browser.
   2) NN.F.*       : operator inferensi (conv, norm, attention, …) untuk menjalankan bobot nyata hasil notebook.
   3) NN.unpack(p) : membaca VAI.weights['…'] yang ditulis notebooks/common/export_weights.py.
   Konvensi: batch vektor = Float32Array baris-utama (n × d). Citra = {c, h, w, data} CHW (sama dengan IMG). Token = {n, d, data}.
   Diuji silang terhadap PyTorch: tools/lib-tests/.
   ========================================================================== */
(function () {
  'use strict';
  const NN = (window.NN = {});
  const F = (NN.F = {});
  const { sqrt, exp, tanh, max, min, abs, PI, floor } = Math;

  /* ---------- GEMM: C[m×n] = A[m×k]·B[k×n] ---------- */
  // Kernel SIMD (Rust → WASM, sumber: ../AI Image/_swarm/tools/nn-wasm). Bila WASM tidak tersedia, dipakai loop JavaScript.
  const WASM = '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';
  let wm = null;
  try { const b = atob(WASM), u = new Uint8Array(b.length); for (let i = 0; i < u.length; i++) u[i] = b.charCodeAt(i); if (u.length) { const ex = new WebAssembly.Instance(new WebAssembly.Module(u)).exports; wm = { ex, mem: ex.memory, base: ex.base() }; } } catch (e) { wm = null; }
  NN.useWasm = true;
  NN.simd = () => !!wm && NN.useWasm;
  /** siapkan memori WASM untuk panjang (jumlah f32) tertentu → view Float32Array per blok, ter-align 16 byte */
  const views = (...lens) => { let p = wm.base; const at = lens.map((l) => { const o = p; p += (l * 4 + 15) & ~15; return o; }); const need = p - wm.mem.buffer.byteLength; if (need > 0) wm.mem.grow(Math.ceil(need / 65536)); return at.map((o, i) => new Float32Array(wm.mem.buffer, o, lens[i])); };
  /** fillB: opsional, mengisi B langsung ke memori WASM (menghindari salinan) */
  const gemm = (A, B, m, k, n, C, fillB) => {
    if (NN.simd() && m * k * n > 4096) {
      const [a, b, c] = views(m * k, k * n, m * n); a.set(A.length === m * k ? A : A.subarray(0, m * k)); if (fillB) fillB(b); else b.set(B.length === k * n ? B : B.subarray(0, k * n)); if (C) c.set(C); else c.fill(0);
      wm.ex.gemm(m, k, n, a.byteOffset, b.byteOffset, c.byteOffset); if (C) { C.set(c); return C; } return c.slice();
    }
    if (fillB) { B = new Float32Array(k * n); fillB(B); }
    const O = C || new Float32Array(m * n);
    for (let i = 0; i < m; i++) { const o = i * n; let p = 0; for (; p + 4 <= k; p += 4) { const w0 = A[i * k + p], w1 = A[i * k + p + 1], w2 = A[i * k + p + 2], w3 = A[i * k + p + 3], b0 = p * n, b1 = b0 + n, b2 = b1 + n, b3 = b2 + n; for (let j = 0; j < n; j++) O[o + j] += w0 * B[b0 + j] + w1 * B[b1 + j] + w2 * B[b2 + j] + w3 * B[b3 + j]; } for (; p < k; p++) { const w = A[i * k + p], b0 = p * n; for (let j = 0; j < n; j++) O[o + j] += w * B[b0 + j]; } }
    return O;
  };
  const transpose = (A, m, n) => { const T = new Float32Array(m * n); for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) T[j * m + i] = A[i * n + j]; return T; };
  NN.gemm = gemm; NN.transpose = transpose;

  /* ---------- aktivasi ---------- */
  // pendekatan erf Abramowitz–Stegun 7.1.26 (galat < 1,5e-7) → GELU eksak seperti nn.GELU()
  const erf = (x) => { const s = x < 0 ? -1 : 1; x = abs(x); const t = 1 / (1 + 0.3275911 * x); return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x)); };
  const sig = (x) => 1 / (1 + exp(-x));
  // leaky ReLU: slope default 0,01 seperti torch.nn.LeakyReLU (kursus AI Image memakai 0,2); NN.mlp menerima opt.slope
  const lrelu = (sl) => [(x) => (x > 0 ? x : sl * x), (x) => (x > 0 ? 1 : sl)];
  const ACT = {
    linear: [(x) => x, () => 1],
    relu: [(x) => (x > 0 ? x : 0), (x) => (x > 0 ? 1 : 0)],
    lrelu: lrelu(0.01),
    tanh: [tanh, (x, y) => 1 - y * y],
    sigmoid: [sig, (x, y) => y * (1 - y)],
    silu: [(x) => x * sig(x), (x) => { const s = sig(x); return s * (1 + x * (1 - s)); }],
    gelu: [(x) => 0.5 * x * (1 + erf(x * Math.SQRT1_2)), (x) => 0.5 * (1 + erf(x * Math.SQRT1_2)) + (x * exp(-0.5 * x * x)) / sqrt(2 * PI)],
    softplus: [(x) => (x > 30 ? x : Math.log1p(exp(x))), sig],
    sin: [Math.sin, Math.cos],
  };
  NN.act = (name, slope) => (name === 'lrelu' && slope != null ? lrelu(slope)[0] : ACT[name][0]);
  /** mulberry32 + Box–Muller dengan spare, identik IMG.rng (dipakai bila img.js tidak dimuat) */
  NN.rng = (seed) => {
    let s = (seed >>> 0) || 0x9e3779b9, spare = null;
    const uniform = () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let u = 0; while (u === 0) u = uniform(); const v = uniform(), r = sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * PI * v); return r * Math.cos(2 * PI * v); };
    return { uniform, normal };
  };

  /* ---------- MLP ---------- */
  /**
   * NN.mlp([dIn, h1, …, dOut], { act='silu', out='linear', seed=0, init='he'|'xavier'|'torch', gain=1, outScale=1, slope=0.01, dropout=0 })
   * Metode: forward(X, n) → Y (n×dOut, buffer dipakai ulang) · backward(dY) → dX (akumulasi gradien) · zero() ·
   *   adam({lr=1e-3, b1=.9, b2=.999, eps=1e-8, wd=0, clip=0}) (AdamW: weight decay terpisah) · sgd({lr, mom=0}) · gradNorm() ·
   *   layers[i].W/b (Float32Array, W baris-utama out×in) · nParams · clone() · copyFrom(net) · ema(net, decay) · load({W:[…], b:[…]}) ·
   *   hidden(i) → aktivasi layer ke-i dari forward terakhir · train() / eval() (mode dropout, default training seperti PyTorch).
   * slope: kemiringan leaky ReLU (act 'lrelu'). dropout: peluang p dropout terbalik pada keluaran tiap layer tersembunyi
   *   (mask Bernoulli, skala 1/(1−p), hanya saat training; aliran RNG terpisah dari inisialisasi).
   */
  NN.mlp = (sizes, opt = {}) => {
    const L = sizes.length - 1, rngOf = (window.IMG || {}).rng ? window.IMG.rng : NN.rng, R = rngOf(opt.seed == null ? 1 : opt.seed + 1);
    const pick = (nm) => (nm === 'lrelu' ? lrelu(opt.slope == null ? 0.01 : opt.slope) : ACT[nm]);
    const act = pick(opt.act || 'silu'), out = pick(opt.out || 'linear'), init = opt.init || 'he', pDrop = opt.dropout || 0, RD = NN.rng((opt.seed == null ? 1 : opt.seed) + 7919);
    const layers = []; let nParams = 0;
    for (let l = 0; l < L; l++) {
      const i = sizes[l], o = sizes[l + 1], W = new Float32Array(i * o), b = new Float32Array(o), last = l === L - 1;
      const g = (opt.gain || 1) * (last ? (opt.outScale == null ? 1 : opt.outScale) : 1);
      if (init === 'torch') { const k = 1 / sqrt(i); for (let j = 0; j < W.length; j++) W[j] = g * (2 * R.uniform() - 1) * k; for (let j = 0; j < o; j++) b[j] = last && opt.outScale === 0 ? 0 : (2 * R.uniform() - 1) * k; }
      else { const s = g * (init === 'xavier' ? sqrt(2 / (i + o)) : sqrt((last ? 1 : 2) / i)); for (let j = 0; j < W.length; j++) W[j] = s * R.normal(); }
      layers.push({ i, o, W, b, gW: new Float32Array(i * o), gb: new Float32Array(o), mW: new Float32Array(i * o), vW: new Float32Array(i * o), mb: new Float32Array(o), vb: new Float32Array(o), z: null, a: null });
      nParams += W.length + o;
    }
    let N = 0, X0 = null, step = 0;
    const net = {
      sizes: sizes.slice(), layers, nParams, training: true, dropout: pDrop,
      train() { net.training = true; return net; },
      eval() { net.training = false; return net; },
      forward(X, n) {
        if (n == null) n = X.length / sizes[0];
        N = n; X0 = X; let a = X;
        for (let l = 0; l < L; l++) {
          const Y = layers[l], { i: di, o: dn, W, b } = Y, f = l === L - 1 ? out[0] : act[0], drop = l < L - 1 && net.training && net.dropout > 0;
          if (!Y.z || Y.z.length !== n * dn) { Y.z = new Float32Array(n * dn); Y.a = new Float32Array(n * dn); Y.h0 = null; Y.mask = null; }
          const z = Y.z, h = Y.a;
          for (let s = 0; s < n; s++) z.set(b, s * dn); gemm(a, transpose(W, dn, di), n, di, dn, z); for (let q = 0; q < z.length; q++) h[q] = f(z[q]);
          if (drop) {
            if (!Y.mask || Y.mask.length !== h.length) { Y.mask = new Float32Array(h.length); Y.h0 = new Float32Array(h.length); }
            const keep = 1 - net.dropout, sc = 1 / keep; Y.h0.set(h);
            for (let q = 0; q < h.length; q++) { Y.mask[q] = RD.uniform() < keep ? sc : 0; h[q] *= Y.mask[q]; }
            Y.dropped = true;
          } else Y.dropped = false;
          a = h;
        }
        return a;
      },
      backward(dY) {
        let g = dY;
        for (let l = L - 1; l >= 0; l--) {
          const Y = layers[l], { i: di, o: dn, W, gW, gb, z, a } = Y, d = l === L - 1 ? out[1] : act[1], inp = l ? layers[l - 1].a : X0, E = new Float32Array(N * dn);
          if (Y.dropped) { const h0 = Y.h0, m = Y.mask; for (let q = 0; q < E.length; q++) { E[q] = g[q] * m[q] * d(z[q], h0[q]); gb[q % dn] += E[q]; } }
          else for (let q = 0; q < E.length; q++) { E[q] = g[q] * d(z[q], a[q]); gb[q % dn] += E[q]; }
          gemm(transpose(E, N, dn), inp, dn, N, di, gW); g = gemm(E, W, N, dn, di);
        }
        return g;
      },
      zero() { layers.forEach((Y) => { Y.gW.fill(0); Y.gb.fill(0); }); },
      gradNorm() { let s = 0; layers.forEach((Y) => { for (let k = 0; k < Y.gW.length; k++) s += Y.gW[k] ** 2; for (let k = 0; k < Y.gb.length; k++) s += Y.gb[k] ** 2; }); return sqrt(s); },
      adam({ lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0, clip = 0 } = {}) {
        step++; const c1 = 1 - b1 ** step, c2 = 1 - b2 ** step, gn = clip ? net.gradNorm() : 0, sc = clip && gn > clip ? clip / gn : 1;
        const up = (P, G, M, V, d) => { for (let k = 0; k < P.length; k++) { const g = G[k] * sc; M[k] = b1 * M[k] + (1 - b1) * g; V[k] = b2 * V[k] + (1 - b2) * g * g; if (d) P[k] -= lr * d * P[k]; P[k] -= (lr * (M[k] / c1)) / (sqrt(V[k] / c2) + eps); } };
        layers.forEach((Y) => { up(Y.W, Y.gW, Y.mW, Y.vW, wd); up(Y.b, Y.gb, Y.mb, Y.vb, wd); });
      },
      sgd({ lr = 1e-2, mom = 0 } = {}) { const up = (P, G, M) => { for (let k = 0; k < P.length; k++) { M[k] = mom * M[k] + G[k]; P[k] -= lr * M[k]; } }; layers.forEach((Y) => { up(Y.W, Y.gW, Y.mW); up(Y.b, Y.gb, Y.mb); }); },
      hidden: (i) => layers[i].a,
      copyFrom(m) { layers.forEach((Y, l) => { Y.W.set(m.layers[l].W); Y.b.set(m.layers[l].b); }); return net; },
      clone() { return NN.mlp(sizes, opt).copyFrom(net); },
      ema(m, d = 0.999) { layers.forEach((Y, l) => { const q = m.layers[l]; for (let k = 0; k < Y.W.length; k++) Y.W[k] = d * Y.W[k] + (1 - d) * q.W[k]; for (let k = 0; k < Y.b.length; k++) Y.b[k] = d * Y.b[k] + (1 - d) * q.b[k]; }); },
      load(w) { layers.forEach((Y, l) => { Y.W.set(w.W[l]); Y.b.set(w.b[l]); }); return net; },
    };
    return net;
  };
  /** loss MSE rata-rata per elemen → { loss, grad } */
  NN.mse = (Y, T) => { const g = new Float32Array(Y.length); let s = 0; for (let k = 0; k < Y.length; k++) { const d = Y[k] - T[k]; s += d * d; g[k] = (2 * d) / Y.length; } return { loss: s / Y.length, grad: g }; };
  /** cross-entropy dari logits (n×K) & label int → { loss, grad, acc, prob } */
  NN.xent = (Y, lab, K) => { const n = lab.length, g = new Float32Array(Y.length), p = new Float32Array(Y.length); let s = 0, c = 0; for (let i = 0; i < n; i++) { let m = -Infinity, am = 0; for (let k = 0; k < K; k++) if (Y[i * K + k] > m) { m = Y[i * K + k]; am = k; } let z = 0; for (let k = 0; k < K; k++) z += p[i * K + k] = exp(Y[i * K + k] - m); for (let k = 0; k < K; k++) { p[i * K + k] /= z; g[i * K + k] = (p[i * K + k] - (k === lab[i] ? 1 : 0)) / n; } s -= Math.log(max(1e-12, p[i * K + lab[i]])); if (am === lab[i]) c++; } return { loss: s / n, grad: g, acc: c / n, prob: p }; };

  /* ---------- operator citra (CHW) ---------- */
  const im = (c, h, w, data) => ({ c, h, w, data: data || new Float32Array(c * h * w) });
  /** W: { shape:[cOut, cIn/groups, kh, kw], data }, b: { data } | null. opt: { stride=1, pad=0, dilation=1, groups=1 } */
  F.conv2d = (x, W, b, { stride: s = 1, pad: p = 0, groups: G = 1, dilation: dl = 1 } = {}) => {
    const [co, ci, kh, kw] = W.shape, H = floor((x.h + 2 * p - dl * (kh - 1) - 1) / s) + 1, Wd = floor((x.w + 2 * p - dl * (kw - 1) - 1) / s) + 1, o = im(co, H, Wd), D = o.data, X = x.data, Q = W.data, cog = co / G;
    if (ci * G !== x.c) throw new Error(`conv2d: kanal input ${x.c}, bobot mengharapkan ${ci * G}`);
    if (G === 1) { // im2col + GEMM
      const n = H * Wd, K = ci * kh * kw; if (b) for (let k = 0; k < co; k++) D.fill(b.data[k], k * n, (k + 1) * n);
      if (kh === 1 && kw === 1 && s === 1 && p === 0) { gemm(Q, X, co, ci, n, D); return o; }
      gemm(Q, null, co, K, n, D, (B) => { let r = 0; for (let c = 0; c < ci; c++) for (let a = 0; a < kh; a++) for (let q = 0; q < kw; q++, r += n) for (let y = 0; y < H; y++) { const yy = y * s - p + a * dl, t = r + y * Wd; if (yy < 0 || yy >= x.h) { B.fill(0, t, t + Wd); continue; } const i = (c * x.h + yy) * x.w; for (let e = 0; e < Wd; e++) { const xx = e * s - p + q * dl; B[t + e] = xx < 0 || xx >= x.w ? 0 : X[i + xx]; } } });
      return o;
    }
    for (let k = 0; k < co; k++) {
      const g = floor(k / cog), oo = k * H * Wd; if (b) D.fill(b.data[k], oo, oo + H * Wd);
      for (let c = 0; c < ci; c++) { const xo = (g * ci + c) * x.h * x.w; for (let a = 0; a < kh; a++) for (let q = 0; q < kw; q++) {
        const w = Q[((k * ci + c) * kh + a) * kw + q]; if (w === 0) continue;
        const ad = a * dl, qd = q * dl, y0 = max(0, Math.ceil((p - ad) / s)), y1 = min(H - 1, floor((x.h - 1 + p - ad) / s)), x0 = max(0, Math.ceil((p - qd) / s)), x1 = min(Wd - 1, floor((x.w - 1 + p - qd) / s));
        for (let y = y0; y <= y1; y++) { let i = xo + (y * s - p + ad) * x.w + x0 * s - p + qd, j = oo + y * Wd + x0; const e = oo + y * Wd + x1; if (s === 1) for (; j <= e; j++, i++) D[j] += w * X[i]; else for (; j <= e; j++, i += s) D[j] += w * X[i]; }
      } }
    }
    return o;
  };
  /** transposed conv. W: [cIn, cOut, kh, kw] (seperti nn.ConvTranspose2d, groups=1) */
  F.convT2d = (x, W, b, { stride: s = 1, pad: p = 0, outPad = 0 } = {}) => { const [ci, co, kh, kw] = W.shape, H = (x.h - 1) * s - 2 * p + kh + outPad, Wd = (x.w - 1) * s - 2 * p + kw + outPad, o = im(co, H, Wd); if (b) for (let k = 0; k < co; k++) o.data.fill(b.data[k], k * H * Wd, (k + 1) * H * Wd); for (let c = 0; c < ci; c++) for (let k = 0; k < co; k++) for (let y = 0; y < x.h; y++) for (let q = 0; q < x.w; q++) { const v = x.data[(c * x.h + y) * x.w + q]; if (v === 0) continue; for (let a = 0; a < kh; a++) { const yy = y * s - p + a; if (yy < 0 || yy >= H) continue; for (let e = 0; e < kw; e++) { const xx = q * s - p + e; if (xx >= 0 && xx < Wd) o.data[(k * H + yy) * Wd + xx] += v * W.data[((c * co + k) * kh + a) * kw + e]; } } } return o; };
  F.groupNorm = (x, G, w, b, eps = 1e-5) => { const o = im(x.c, x.h, x.w), n = x.h * x.w, cg = x.c / G; for (let g = 0; g < G; g++) { const a = g * cg * n, e = a + cg * n; let s = 0, s2 = 0; for (let i = a; i < e; i++) s += x.data[i]; const m = s / (e - a); for (let i = a; i < e; i++) s2 += (x.data[i] - m) ** 2; const r = 1 / sqrt(s2 / (e - a) + eps); for (let c = g * cg; c < (g + 1) * cg; c++) { const ww = w ? w.data[c] : 1, bb = b ? b.data[c] : 0; for (let i = c * n; i < (c + 1) * n; i++) o.data[i] = (x.data[i] - m) * r * ww + bb; } } return o; };
  /** BatchNorm2d mode eval */
  F.batchNorm = (x, w, b, mean, vari, eps = 1e-5) => { const o = im(x.c, x.h, x.w), n = x.h * x.w; for (let c = 0; c < x.c; c++) { const r = w.data[c] / sqrt(vari.data[c] + eps), m = mean.data[c], bb = b.data[c]; for (let i = c * n; i < (c + 1) * n; i++) o.data[i] = (x.data[i] - m) * r + bb; } return o; };
  const mapT = (f) => (x) => { const o = Object.assign({}, x, { data: new Float32Array(x.data.length) }); for (let i = 0; i < o.data.length; i++) o.data[i] = f(x.data[i]); return o; };
  Object.keys(ACT).forEach((k) => { F[k] = mapT(ACT[k][0]); }); // F.relu, F.silu, F.gelu, …
  F.geluTanh = mapT((x) => 0.5 * x * (1 + tanh(sqrt(2 / PI) * (x + 0.044715 * x ** 3))));
  F.add = (a, b, k = 1) => { const o = Object.assign({}, a, { data: new Float32Array(a.data.length) }); for (let i = 0; i < o.data.length; i++) o.data[i] = a.data[i] + k * b.data[i]; return o; };
  F.scale = (a, k) => { const o = Object.assign({}, a, { data: new Float32Array(a.data.length) }); for (let i = 0; i < o.data.length; i++) o.data[i] = a.data[i] * k; return o; };
  /** tambahkan vektor per kanal (mis. embedding waktu) ke citra */
  F.addChan = (x, v) => { const o = im(x.c, x.h, x.w), n = x.h * x.w, d = v.data || v; for (let c = 0; c < x.c; c++) for (let i = c * n; i < (c + 1) * n; i++) o.data[i] = x.data[i] + d[c]; return o; };
  F.concat = (a, b) => { const o = im(a.c + b.c, a.h, a.w); o.data.set(a.data); o.data.set(b.data, a.data.length); return o; };
  F.maxPool = (x, k = 2, s = k) => { const H = floor((x.h - k) / s) + 1, W = floor((x.w - k) / s) + 1, o = im(x.c, H, W); for (let c = 0; c < x.c; c++) for (let y = 0; y < H; y++) for (let q = 0; q < W; q++) { let m = -Infinity; for (let a = 0; a < k; a++) for (let e = 0; e < k; e++) m = max(m, x.data[(c * x.h + y * s + a) * x.w + q * s + e]); o.data[(c * H + y) * W + q] = m; } return o; };
  F.avgPool = (x, k = 2, s = k) => { const H = floor((x.h - k) / s) + 1, W = floor((x.w - k) / s) + 1, o = im(x.c, H, W); for (let c = 0; c < x.c; c++) for (let y = 0; y < H; y++) for (let q = 0; q < W; q++) { let m = 0; for (let a = 0; a < k; a++) for (let e = 0; e < k; e++) m += x.data[(c * x.h + y * s + a) * x.w + q * s + e]; o.data[(c * H + y) * W + q] = m / (k * k); } return o; };
  /** global average pooling → token {n:1, d:c} */
  F.gap = (x) => { const o = new Float32Array(x.c), n = x.h * x.w; for (let c = 0; c < x.c; c++) { let s = 0; for (let i = c * n; i < (c + 1) * n; i++) s += x.data[i]; o[c] = s / n; } return { n: 1, d: x.c, data: o }; };
  F.upNearest = (x, f = 2) => { const o = im(x.c, x.h * f, x.w * f); for (let c = 0; c < x.c; c++) for (let y = 0; y < o.h; y++) for (let q = 0; q < o.w; q++) o.data[(c * o.h + y) * o.w + q] = x.data[(c * x.h + floor(y / f)) * x.w + floor(q / f)]; return o; };
  /** kebalikan pixelShuffle, sama dengan F.pixel_unshuffle: C×rH×rW → Cr²×H×W */
  F.pixelUnshuffle = (x, r = 2) => { const H = x.h / r, W = x.w / r, o = im(x.c * r * r, H, W), n = H * W; for (let c = 0; c < x.c; c++) for (let a = 0; a < r; a++) for (let b = 0; b < r; b++) for (let y = 0; y < H; y++) for (let q = 0; q < W; q++) o.data[(c * r * r + a * r + b) * n + y * W + q] = x.data[(c * x.h + y * r + a) * x.w + q * r + b]; return o; };
  /** bilinear ×f, sama dengan F.interpolate(mode='bilinear', align_corners=False) */
  F.upBilinear = (x, f = 2) => { const o = im(x.c, x.h * f, x.w * f), ax = (n, m) => Array.from({ length: m }, (_, i) => { const s = Math.min(n - 1, Math.max(0, (i + 0.5) / f - 0.5)), a = floor(s), b = Math.min(n - 1, a + 1); return [a, b, s - a]; }), Y = ax(x.h, o.h), X = ax(x.w, o.w); for (let c = 0; c < x.c; c++) { const k = c * x.h * x.w; for (let y = 0; y < o.h; y++) { const [y0, y1, v] = Y[y]; for (let q = 0; q < o.w; q++) { const [x0, x1, u] = X[q], g = (r, t) => x.data[k + r * x.w + t]; o.data[(c * o.h + y) * o.w + q] = (1 - v) * ((1 - u) * g(y0, x0) + u * g(y0, x1)) + v * ((1 - u) * g(y1, x0) + u * g(y1, x1)); } } } return o; };
  F.pixelShuffle = (x, r = 2) => { const C = x.c / (r * r), o = im(C, x.h * r, x.w * r); for (let c = 0; c < C; c++) for (let a = 0; a < r; a++) for (let b = 0; b < r; b++) for (let y = 0; y < x.h; y++) for (let q = 0; q < x.w; q++) o.data[(c * o.h + y * r + a) * o.w + q * r + b] = x.data[((c * r * r + a * r + b) * x.h + y) * x.w + q]; return o; };

  /* ---------- operator token {n, d, data} ---------- */
  const tk = (n, d, data) => ({ n, d, data: data || new Float32Array(n * d) });
  NN.tok = tk;
  /** W: { shape:[dOut, dIn] } */
  F.linear = (x, W, b) => { const [o, i] = W.shape, y = tk(x.n, o), Q = W.data; if (i !== x.d) throw new Error(`linear: dimensi input ${x.d}, bobot mengharapkan ${i}`); if (b) for (let s = 0; s < x.n; s++) y.data.set(b.data, s * o); if (!W._T) Object.defineProperty(W, '_T', { value: transpose(Q, o, i), configurable: true }); gemm(x.data, W._T, x.n, i, o, y.data); return y; };
  F.layerNorm = (x, w, b, eps = 1e-5) => { const o = tk(x.n, x.d); for (let s = 0; s < x.n; s++) { const a = s * x.d; let m = 0, v = 0; for (let k = 0; k < x.d; k++) m += x.data[a + k]; m /= x.d; for (let k = 0; k < x.d; k++) v += (x.data[a + k] - m) ** 2; const r = 1 / sqrt(v / x.d + eps); for (let k = 0; k < x.d; k++) o.data[a + k] = (x.data[a + k] - m) * r * (w ? w.data[k] : 1) + (b ? b.data[k] : 0); } return o; };
  F.rmsNorm = (x, w, eps = 1e-6) => { const o = tk(x.n, x.d); for (let s = 0; s < x.n; s++) { const a = s * x.d; let v = 0; for (let k = 0; k < x.d; k++) v += x.data[a + k] ** 2; const r = 1 / sqrt(v / x.d + eps); for (let k = 0; k < x.d; k++) o.data[a + k] = x.data[a + k] * r * (w ? w.data[k] : 1); } return o; };
  F.softmax = (x, T = 1) => { const o = tk(x.n, x.d); for (let s = 0; s < x.n; s++) { const a = s * x.d; let m = -Infinity, z = 0; for (let k = 0; k < x.d; k++) m = max(m, x.data[a + k]); for (let k = 0; k < x.d; k++) z += o.data[a + k] = exp((x.data[a + k] - m) / T); for (let k = 0; k < x.d; k++) o.data[a + k] /= z; } return o; };
  /**
   * Scaled dot-product attention multi-head. q {n,d}, k {m,d}, v {m,d} sudah diproyeksikan.
   * opt: { mask: Uint8Array(n*m) 1 = boleh dilihat, scale } → { out {n,d}, w: Float32Array(heads*n*m) }
   */
  F.attention = (q, k, v, heads = 1, { mask = null, scale } = {}) => { const n = q.n, m = k.n, d = q.d, dh = d / heads, sc = scale == null ? 1 / sqrt(dh) : scale, out = tk(n, v.d), w = new Float32Array(heads * n * m), dv = v.d / heads; for (let h = 0; h < heads; h++) { const Q = new Float32Array(n * dh), KT = new Float32Array(dh * m), V = new Float32Array(m * dv); for (let i = 0; i < n; i++) for (let e = 0; e < dh; e++) Q[i * dh + e] = q.data[i * d + h * dh + e] * sc; for (let j = 0; j < m; j++) { for (let e = 0; e < dh; e++) KT[e * m + j] = k.data[j * d + h * dh + e]; for (let e = 0; e < dv; e++) V[j * dv + e] = v.data[j * v.d + h * dv + e]; } const S = gemm(Q, KT, n, dh, m); for (let i = 0; i < n; i++) { const r = i * m; let mx = -Infinity, z = 0; for (let j = 0; j < m; j++) if ((!mask || mask[r + j]) && S[r + j] > mx) mx = S[r + j]; for (let j = 0; j < m; j++) z += S[r + j] = mx === -Infinity || (mask && !mask[r + j]) ? 0 : exp(S[r + j] - mx); if (z) for (let j = 0; j < m; j++) S[r + j] /= z; } w.set(S, h * n * m); const O = gemm(S, V, n, m, dv); for (let i = 0; i < n; i++) for (let e = 0; e < dv; e++) out.data[i * v.d + h * dv + e] = O[i * dv + e]; } return { out, w }; };
  /** citra CHW ↔ token (urutan baris): N = h*w, d = c */
  F.toTokens = (x) => { const n = x.h * x.w, o = tk(n, x.c); for (let c = 0; c < x.c; c++) for (let i = 0; i < n; i++) o.data[i * x.c + c] = x.data[c * n + i]; return o; };
  F.toImage = (t, h, w) => { const o = im(t.d, h, w), n = h * w; for (let c = 0; c < t.d; c++) for (let i = 0; i < n; i++) o.data[c * n + i] = t.data[i * t.d + c]; return o; };
  /** patchify: citra C×H×W → token (H/p·W/p) × (C·p·p), urutan elemen (c, y, x) seperti einops 'c (h p) (w q) -> (h w) (c p q)' */
  F.patchify = (x, p) => { const H = x.h / p, W = x.w / p, o = tk(H * W, x.c * p * p); for (let y = 0; y < H; y++) for (let q = 0; q < W; q++) for (let c = 0; c < x.c; c++) for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) o.data[(y * W + q) * o.d + (c * p + a) * p + b] = x.data[(c * x.h + y * p + a) * x.w + q * p + b]; return o; };
  F.unpatchify = (t, p, c, h, w) => { const o = im(c, h, w), W = w / p, H = h / p; for (let y = 0; y < H; y++) for (let q = 0; q < W; q++) for (let k = 0; k < c; k++) for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) o.data[(k * h + y * p + a) * w + q * p + b] = t.data[(y * W + q) * t.d + (k * p + a) * p + b]; return o; };
  /** embedding: tabel {shape:[V, d]} + ids → token */
  F.embed = (E, ids) => { const d = E.shape[1], o = tk(ids.length, d); ids.forEach((id, i) => o.data.set(E.data.subarray(id * d, (id + 1) * d), i * d)); return o; };
  /** embedding waktu sinusoidal: [cos(t·f), sin(t·f)], f_i = exp(−ln(maxPeriod)·i/(dim/2)); sama dengan timestep_embedding di repo DiT */
  F.timeEmbed = (t, dim, maxPeriod = 10000) => { const h = dim >> 1, o = tk(1, dim); for (let i = 0; i < h; i++) { const a = t * exp((-Math.log(maxPeriod) * i) / h); o.data[i] = Math.cos(a); o.data[h + i] = Math.sin(a); } return o; };
  F.argmax = (d) => { let m = -Infinity, k = 0; for (let i = 0; i < d.length; i++) if (d[i] > m) { m = d[i]; k = i; } return k; };

  /* ---------- bobot dari notebook ---------- */
  const half = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15); };
  /** p = VAI.weights['nama'] → { 'layer.weight': { shape, data: Float32Array }, … }; p.meta tetap di p */
  NN.unpack = (p) => {
    const bin = atob(p.b), u = new Uint8Array(bin.length); for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(i);
    const dv = new DataView(u.buffer), out = {};
    p.t.forEach((e) => { const n = e.s.reduce((a, b) => a * b, 1), d = new Float32Array(n); if (e.d === 'i8') { const per = n / e.s[0]; for (let i = 0; i < n; i++) d[i] = dv.getInt8(e.o + i) * e.k[floor(i / per)]; } else for (let i = 0; i < n; i++) d[i] = half(dv.getUint16(e.o + 2 * i, true)); out[e.n] = { shape: e.s, data: d }; });
    return out;
  };
  NN.countParams = (W) => Object.values(W).reduce((s, t) => s + t.data.length, 0);
  /** beri kesempatan browser menggambar di antara langkah komputasi berat: await NN.tick() */
  NN.tick = () => new Promise((r) => (window.requestAnimationFrame ? requestAnimationFrame(() => setTimeout(r, 0)) : setTimeout(r, 0)));
})();
