/* ==========================================================================
   GEN — alat model generatif 2D untuk lab (classic script → window.GEN)
   Distribusi mainan, score/velocity EKSAK dari Gaussian mixture, noise schedule, sampler, dan jarak antar-distribusi.
   Titik 2D disimpan sebagai Float32Array [x0, y0, x1, y1, …].
   Konvensi diffusion: x_t = √ᾱ_t·x0 + √(1−ᾱ_t)·ε, indeks t = 0..T−1 (seperti diffusers).
   Konvensi flow matching: x_t = (1−t)·x0 + t·ε, t = 1 noise, t = 0 data (seperti SD3/FLUX); v = dx/dt = ε − x0.
   Diuji silang terhadap NumPy/diffusers: tools/lib-tests/.
   ========================================================================== */
(function () {
  'use strict';
  const GEN = (window.GEN = {});
  const { sqrt, exp, log, cos, sin, PI, floor, max, min, hypot } = Math;
  const TAU = 2 * PI;

  /* ---------- distribusi data 2D (kira-kira di dalam [−2,2]²) ---------- */
  const D = {
    gauss8: (r) => { const k = floor(r.uniform() * 8), a = (k * TAU) / 8; return [1.5 * cos(a) + 0.09 * r.normal(), 1.5 * sin(a) + 0.09 * r.normal(), k]; },
    grid25: (r) => { const i = floor(r.uniform() * 5), j = floor(r.uniform() * 5); return [(i - 2) * 0.8 + 0.05 * r.normal(), (j - 2) * 0.8 + 0.05 * r.normal(), i * 5 + j]; },
    moons: (r) => { const k = r.uniform() < 0.5 ? 0 : 1, a = PI * r.uniform(); return k ? [1.1 * (1 - cos(a)) - 0.55, 1.1 * (0.5 - sin(a)) - 0.1 + 0.08 * r.normal(), 1] : [1.1 * cos(a) - 0.55, 1.1 * sin(a) - 0.1 + 0.08 * r.normal(), 0]; },
    rings: (r) => { const k = r.uniform() < 0.5 ? 0 : 1, a = TAU * r.uniform(), q = (k ? 1.7 : 0.8) + 0.06 * r.normal(); return [q * cos(a), q * sin(a), k]; },
    spiral: (r) => { const k = r.uniform() < 0.5 ? 0 : 1, u = sqrt(r.uniform()), a = u * 3 * PI + k * PI, q = u * 1.9; return [q * cos(a) + 0.05 * r.normal(), q * sin(a) + 0.05 * r.normal(), k]; },
    checker: (r) => { let x, y; do { x = 4 * r.uniform() - 2; y = 4 * r.uniform() - 2; } while ((floor(x) + floor(y)) & 1); return [x, y, x > 0 ? 1 : 0]; },
    dua: (r) => { const k = r.uniform() < 0.5 ? 0 : 1; return [(k ? 1.2 : -1.2) + 0.3 * r.normal(), 0.3 * r.normal(), k]; },
    senyum: (r) => { const u = r.uniform(); if (u < 0.5) { const a = TAU * r.uniform(); return [1.8 * cos(a) + 0.03 * r.normal(), 1.8 * sin(a) + 0.03 * r.normal(), 0]; } if (u < 0.7) return [(r.uniform() < 0.5 ? -0.6 : 0.6) + 0.1 * r.normal(), 0.6 + 0.14 * r.normal(), 1]; const a = PI * (1.15 + 0.7 * r.uniform()); return [1.05 * cos(a) + 0.03 * r.normal(), 1.05 * sin(a) + 0.03 * r.normal(), 2]; },
  };
  GEN.DATA = Object.keys(D);
  GEN.LABEL = { gauss8: '8 Gaussian', grid25: 'Grid 25', moons: 'Dua bulan sabit', rings: 'Dua cincin', spiral: 'Spiral', checker: 'Papan catur', dua: 'Dua Gaussian', senyum: 'Wajah senyum' };
  /** n sampel → { x: Float32Array(2n), y: Int32Array(n) label/mode } */
  GEN.sample = (name, n, rng) => { const f = D[name], x = new Float32Array(2 * n), y = new Int32Array(n); for (let i = 0; i < n; i++) { const p = f(rng); x[2 * i] = p[0]; x[2 * i + 1] = p[1]; y[i] = p[2]; } return { x, y }; };
  GEN.randn = (n, rng) => { const x = new Float32Array(n); for (let i = 0; i < n; i++) x[i] = rng.normal(); return x; };

  /* ---------- Gaussian mixture dengan score eksak ---------- */
  /**
   * GEN.gmm({ mu:[[x,y],…], s: simpangan baku (angka atau array), w?: bobot, y?: label per komponen })
   * Marginal pada x_t = a·x0 + b·ε adalah Σ w_k N(a·μ_k, (a²s_k² + b²)I), sehingga E[x0|x_t], ε, score, dan v diketahui persis.
   */
  GEN.gmm = ({ mu, s = 0.1, w, y }) => {
    const K = mu.length, S = Array.isArray(s) ? s : new Array(K).fill(s), W0 = w || new Array(K).fill(1 / K), sw = W0.reduce((p, q) => p + q, 0), W = W0.map((v) => v / sw), Y = y || mu.map((_, i) => i), lr = new Float64Array(K);
    /** isi tanggung jawab r_k ∝ w_k N(x; aμ_k, a²s²+b²) dalam log; return logsumexp */
    const resp = (px, py, a, b, cls) => { let m = -Infinity; for (let k = 0; k < K; k++) { if (cls != null && Y[k] !== cls) { lr[k] = -Infinity; continue; } const v = a * a * S[k] * S[k] + b * b; lr[k] = log(W[k]) - log(TAU * v) - ((px - a * mu[k][0]) ** 2 + (py - a * mu[k][1]) ** 2) / (2 * v); if (lr[k] > m) m = lr[k]; } let z = 0; for (let k = 0; k < K; k++) z += exp(lr[k] - m); const ls = m + log(z); for (let k = 0; k < K; k++) lr[k] = exp(lr[k] - ls); return ls; };
    const g = {
      mu, s: S, w: W, y: Y, K,
      sample(n, rng, cls) { const x = new Float32Array(2 * n), lab = new Int32Array(n), id = Y.map((v, i) => i).filter((i) => cls == null || Y[i] === cls), tot = id.reduce((a, i) => a + W[i], 0); for (let i = 0; i < n; i++) { let u = rng.uniform() * tot, k = id[id.length - 1]; for (const j of id) { u -= W[j]; if (u <= 0) { k = j; break; } } x[2 * i] = mu[k][0] + S[k] * rng.normal(); x[2 * i + 1] = mu[k][1] + S[k] * rng.normal(); lab[i] = Y[k]; } return { x, y: lab }; },
      /** log-density marginal di (x, y) untuk x_t = a·x0 + b·ε (a=1, b=0 → data asli); cls opsional = kondisi kelas (dinormalisasi) */
      logp(px, py, a = 1, b = 0, cls) { const l = resp(px, py, a, b, cls); return cls == null ? l : l - log(Y.reduce((q, v, k) => q + (v === cls ? W[k] : 0), 0)); },
      /** E[x0 | x_t] */
      x0(px, py, a, b, cls) { resp(px, py, a, b, cls); let ox = 0, oy = 0; for (let k = 0; k < K; k++) { if (!lr[k]) continue; const c = (a * S[k] * S[k]) / (a * a * S[k] * S[k] + b * b); ox += lr[k] * (mu[k][0] + c * (px - a * mu[k][0])); oy += lr[k] * (mu[k][1] + c * (py - a * mu[k][1])); } return [ox, oy]; },
      /** ∇ log p_t(x) */
      score(px, py, a, b, cls) { resp(px, py, a, b, cls); let ox = 0, oy = 0; for (let k = 0; k < K; k++) { const v = a * a * S[k] * S[k] + b * b; ox -= (lr[k] * (px - a * mu[k][0])) / v; oy -= (lr[k] * (py - a * mu[k][1])) / v; } return [ox, oy]; },
      /** E[ε | x_t] = −b·score */
      eps(px, py, a, b, cls) { const q = g.score(px, py, a, b, cls); return [-b * q[0], -b * q[1]]; },
      /** velocity flow matching linear pada t: E[ε − x0 | x_t], x_t = (1−t)x0 + tε */
      v(px, py, t, cls) { const a = 1 - t, b = t, x = g.x0(px, py, a, b, cls); return b < 1e-6 ? g._v0(px, py, cls) : [(px - a * x[0]) / b - x[0], (py - a * x[1]) / b - x[1]]; },
      _v0(px, py) { return [-px, -py]; }, // limit t→0: E[ε]=0, x0=x
      /** model ε batch: (X, n, a, b, cls) → Float32Array; guidance cfg opsional: ε̃ = ε_u + g(ε_c − ε_u) */
      epsBatch(X, n, a, b, { cls = null, cfg = 1 } = {}) { const o = new Float32Array(2 * n); for (let i = 0; i < n; i++) { const x = X[2 * i], y2 = X[2 * i + 1]; let e = g.eps(x, y2, a, b, cls); if (cls != null && cfg !== 1) { const u = g.eps(x, y2, a, b); e = [u[0] + cfg * (e[0] - u[0]), u[1] + cfg * (e[1] - u[1])]; } o[2 * i] = e[0]; o[2 * i + 1] = e[1]; } return o; },
      /** E[x0 | x] batch, x = a·x0 + b·ε; cfg diterapkan pada x̂0 (setara dengan cfg pada ε) */
      x0Batch(X, n, a, b, { cls = null, cfg = 1 } = {}) { const o = new Float32Array(2 * n); for (let i = 0; i < n; i++) { const x = X[2 * i], y2 = X[2 * i + 1]; let e = g.x0(x, y2, a, b, cls); if (cls != null && cfg !== 1) { const u = g.x0(x, y2, a, b); e = [u[0] + cfg * (e[0] - u[0]), u[1] + cfg * (e[1] - u[1])]; } o[2 * i] = e[0]; o[2 * i + 1] = e[1]; } return o; },
      vBatch(X, n, t, { cls = null, cfg = 1 } = {}) { const o = new Float32Array(2 * n); for (let i = 0; i < n; i++) { const x = X[2 * i], y2 = X[2 * i + 1]; let e = g.v(x, y2, t, cls); if (cls != null && cfg !== 1) { const u = g.v(x, y2, t); e = [u[0] + cfg * (e[0] - u[0]), u[1] + cfg * (e[1] - u[1])]; } o[2 * i] = e[0]; o[2 * i + 1] = e[1]; } return o; },
    };
    return g;
  };
  /** GMM siap pakai. Untuk bentuk lengkung, komponen diletakkan rapat di sepanjang kurva. */
  GEN.preset = (name) => {
    const ring = (n, r, y, ph = 0) => Array.from({ length: n }, (_, i) => [[r * cos((i * TAU) / n + ph), r * sin((i * TAU) / n + ph)], y]);
    const mk = (arr, s) => GEN.gmm({ mu: arr.map((a) => a[0]), y: arr.map((a) => a[1]), s });
    switch (name) {
      case 'gauss8': return GEN.gmm({ mu: ring(8, 1.5, 0).map((a) => a[0]), s: 0.09 });
      case 'dua': return GEN.gmm({ mu: [[-1.2, 0], [1.2, 0]], s: 0.3 });
      case 'dua-kelas': return GEN.gmm({ mu: [[-1, 0.5], [-0.6, -0.9], [1, 0.4], [0.5, -0.8]], s: [0.32, 0.26, 0.3, 0.28], y: [0, 0, 1, 1] });
      case 'grid25': return GEN.gmm({ mu: Array.from({ length: 25 }, (_, k) => [(floor(k / 5) - 2) * 0.8, ((k % 5) - 2) * 0.8]), s: 0.05 });
      case 'rings': return mk([...ring(16, 0.8, 0), ...ring(34, 1.7, 1)], 0.09);
      case 'moons': return mk([...Array.from({ length: 20 }, (_, i) => { const a = (PI * (i + 0.5)) / 20; return [[1.1 * cos(a) - 0.55, 1.1 * sin(a) - 0.1], 0]; }), ...Array.from({ length: 20 }, (_, i) => { const a = (PI * (i + 0.5)) / 20; return [[1.1 * (1 - cos(a)) - 0.55, 1.1 * (0.5 - sin(a)) - 0.1], 1]; })], 0.1);
      case 'spiral': return mk([0, 1].flatMap((k) => Array.from({ length: 34 }, (_, i) => { const u = sqrt((i + 0.5) / 34), a = u * 3 * PI + k * PI; return [[1.9 * u * cos(a), 1.9 * u * sin(a)], k]; })), 0.07);
      default: throw new Error('preset GMM tidak dikenal: ' + name);
    }
  };

  /* ---------- noise schedule ---------- */
  /**
   * GEN.schedule(kind, T=1000, { b0, b1, s=0.008, zeroSNR }) → { T, betas, acp (ᾱ), snr, logsnr, postVar }
   * kind: 'linear' (DDPM 1e-4→0,02), 'scaled_linear' (SD 0,00085→0,012), 'cosine' (Nichol & Dhariwal), 'sigmoid'
   */
  GEN.schedule = (kind = 'linear', T = 1000, o = {}) => {
    const lin = (a, b, i) => a + ((b - a) * i) / (T - 1); let betas = new Float64Array(T);
    if (kind === 'linear') { const k = o.b0 == null ? 1000 / T : 1, a = (o.b0 == null ? 1e-4 : o.b0) * k, b = (o.b1 == null ? 0.02 : o.b1) * k; for (let i = 0; i < T; i++) betas[i] = min(0.999, lin(a, b, i)); }
    else if (kind === 'scaled_linear') { const a = sqrt(o.b0 == null ? 0.00085 : o.b0), b = sqrt(o.b1 == null ? 0.012 : o.b1); for (let i = 0; i < T; i++) betas[i] = lin(a, b, i) ** 2; }
    else if (kind === 'cosine') { const s = o.s == null ? 0.008 : o.s, f = (t) => cos(((t + s) / (1 + s)) * (PI / 2)) ** 2; for (let i = 0; i < T; i++) betas[i] = min(0.999, 1 - f((i + 1) / T) / f(i / T)); }
    else if (kind === 'sigmoid') { const a = o.b0 == null ? 1e-4 : o.b0, b = o.b1 == null ? 0.02 : o.b1; for (let i = 0; i < T; i++) betas[i] = (b - a) / (1 + exp(-lin(-6, 6, i))) + a; }
    else throw new Error('schedule tidak dikenal: ' + kind);
    let acp = new Float64Array(T), p = 1; for (let i = 0; i < T; i++) acp[i] = p *= 1 - betas[i];
    if (o.zeroSNR) { const q = acp.map(sqrt), q0 = q[0], qT = q[T - 1]; for (let i = 0; i < T; i++) acp[i] = (((q[i] - qT) * q0) / (q0 - qT)) ** 2; for (let i = T - 1; i > 0; i--) betas[i] = 1 - acp[i] / acp[i - 1]; betas[0] = 1 - acp[0]; }
    const snr = acp.map((a) => a / (1 - a)), postVar = betas.map((b, i) => (b * (1 - (i ? acp[i - 1] : 1))) / (1 - acp[i]));
    return { kind, T, betas, acp, snr, logsnr: snr.map(log), postVar };
  };
  /** langkah inferensi menurun. spacing: 'trailing' | 'leading' | 'linspace' (definisi diffusers, steps_offset=0) */
  GEN.timesteps = (T, n, spacing = 'trailing') => { if (spacing === 'linspace') return Array.from({ length: n }, (_, i) => Math.round(((T - 1) * (n - 1 - i)) / max(1, n - 1))); if (spacing === 'leading') { const r = floor(T / n); return Array.from({ length: n }, (_, i) => (n - 1 - i) * r); } const r = T / n; return Array.from({ length: n }, (_, i) => Math.round(T - i * r) - 1); };
  /** jadwal sigma Karras (EDM) σ_i, i = 0..n−1, ditambah 0 di akhir */
  GEN.karras = (n, smin = 0.0292, smax = 14.6146, rho = 7) => { const a = smax ** (1 / rho), b = smin ** (1 / rho), o = []; for (let i = 0; i < n; i++) o.push((a + (i / max(1, n - 1)) * (b - a)) ** rho); o.push(0); return o; };

  /* ---------- konversi parameterisasi (skalar/elemen) ---------- */
  GEN.conv = {
    x0FromEps: (x, e, ac) => (x - sqrt(1 - ac) * e) / sqrt(ac), epsFromX0: (x, x0, ac) => (x - sqrt(ac) * x0) / sqrt(1 - ac),
    v: (x0, e, ac) => sqrt(ac) * e - sqrt(1 - ac) * x0, x0FromV: (x, v, ac) => sqrt(ac) * x - sqrt(1 - ac) * v, epsFromV: (x, v, ac) => sqrt(ac) * v + sqrt(1 - ac) * x,
  };

  /* ---------- sampler diffusion ---------- */
  /**
   * GEN.diffuse({ model, x, acp, ts, method, eta=0, rng, clip=0, onStep })
   *   model(X, n, a, b, t) → ε̂ (Float32Array) dengan a = √ᾱ, b = √(1−ᾱ), t = indeks timestep.
   *   n = X.length / 2 (jumlah titik 2D); untuk citra abaikan n, X adalah tensor yang diratakan.
   *   method: 'ddpm' | 'ddim' | 'euler' | 'heun' | 'dpmpp2m' | 'euler_a'. ts: indeks timestep menurun (GEN.timesteps).
   *   onStep({ i, t, x, x0 }) dipanggil setelah tiap langkah. Return { x, nfe }.
   */
  GEN.diffuse = ({ model, x, acp, ts, method = 'ddim', eta = 0, rng, clip = 0, onStep }) => {
    let X = Float32Array.from(x), nfe = 0, prevD = null, prevH = 0; const n = X.length / 2, N = X.length, ac = (t) => (t < 0 ? 1 : acp[t]);
    const call = (Z, A, u) => { nfe++; return model(Z, n, sqrt(A), sqrt(1 - A), u); };
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i], tp = i + 1 < ts.length ? ts[i + 1] : -1, A = ac(t), P = ac(tp), sa = sqrt(A), sb = sqrt(1 - A), e = call(X, A, t), x0 = new Float32Array(N), Y = new Float32Array(N);
      for (let k = 0; k < N; k++) { x0[k] = (X[k] - sb * e[k]) / sa; if (clip) x0[k] = max(-clip, min(clip, x0[k])); }
      const s = sb / sa, sn = sqrt((1 - P) / P); // σ gaya k-diffusion: x̄ = x/√ᾱ
      if (method === 'ddpm') { const b = 1 - A / P, c0 = (sqrt(P) * b) / (1 - A), c1 = (sqrt(1 - b) * (1 - P)) / (1 - A), sd = sqrt(max(0, (b * (1 - P)) / (1 - A))); for (let k = 0; k < N; k++) Y[k] = c0 * x0[k] + c1 * X[k] + (tp >= 0 ? sd * rng.normal() : 0); }
      else if (method === 'ddim') { const sd = eta * sqrt(max(0, ((1 - P) / (1 - A)) * (1 - A / P))), c = sqrt(max(0, 1 - P - sd * sd)); for (let k = 0; k < N; k++) { const ek = clip ? (X[k] - sa * x0[k]) / sb : e[k]; Y[k] = sqrt(P) * x0[k] + c * ek + (sd ? sd * rng.normal() : 0); } }
      else if (method === 'euler') { for (let k = 0; k < N; k++) Y[k] = (X[k] / sa + (sn - s) * e[k]) * sqrt(P); }
      else if (method === 'euler_a') { const up = min(sn, sqrt(max(0, (sn * sn * (s * s - sn * sn)) / (s * s)))), dn = sqrt(max(0, sn * sn - up * up)); for (let k = 0; k < N; k++) Y[k] = (X[k] / sa + (dn - s) * e[k] + (up ? up * rng.normal() : 0)) * sqrt(P); }
      else if (method === 'heun') { const Z = new Float32Array(N); for (let k = 0; k < N; k++) Z[k] = (X[k] / sa + (sn - s) * e[k]) * sqrt(P); if (tp >= 0) { const e2 = call(Z, P, tp); for (let k = 0; k < N; k++) Y[k] = (X[k] / sa + ((sn - s) * (e[k] + e2[k])) / 2) * sqrt(P); } else Y.set(Z); }
      else if (method === 'dpmpp2m') { const l = -log(s), ln = -log(max(sn, 1e-12)), h = ln - l, last = tp < 0; for (let k = 0; k < N; k++) { let d = x0[k]; if (prevD && !last) { const r = prevH / h; d = (1 + 1 / (2 * r)) * x0[k] - (1 / (2 * r)) * prevD[k]; } const xb = X[k] / sa; Y[k] = (last ? d : (sn / s) * xb - (exp(-h) - 1) * d) * sqrt(P); } prevD = x0; prevH = h; }
      else throw new Error('sampler tidak dikenal: ' + method);
      X = Y; if (onStep) onStep({ i, t, tNext: tp, x: X, x0 });
    }
    return { x: X, nfe };
  };
  /**
   * Sampler di ruang σ (variance exploding, gaya EDM/k-diffusion): x = x0 + σ·ε.
   * GEN.sigmaSample({ denoise(X, n, σ) → x̂0, x (sudah berskala σ_maks), sigmas (menurun, diakhiri 0; mis. GEN.karras), method, rng, eta=1, churn=0, onStep })
   *   method: 'euler' | 'heun' | 'dpmpp2m' | 'euler_a'. onStep({ i, sigma, x, x0 }). Return { x, nfe }.
   * Untuk GMM: denoise = (X, n, s) => gmm.x0Batch(X, n, 1, s).
   */
  GEN.sigmaSample = ({ denoise, x, sigmas, method = 'euler', rng, eta = 1, churn = 0, onStep }) => {
    let X = Float32Array.from(x), nfe = 0, old = null, hl = 0; const N = X.length, n = N / 2, f = (Z, s) => { nfe++; return denoise(Z, n, s); };
    for (let i = 0; i + 1 < sigmas.length; i++) {
      let s = sigmas[i]; const u = sigmas[i + 1];
      if (churn > 0 && rng) { const g = min(churn / (sigmas.length - 1), Math.SQRT2 - 1), sh = s * (1 + g), k = sqrt(sh * sh - s * s); for (let j = 0; j < N; j++) X[j] += k * rng.normal(); s = sh; }
      const D = f(X, s), Y = new Float32Array(N);
      if (method === 'euler_a') { const up = min(u, eta * sqrt(max(0, (u * u * (s * s - u * u)) / (s * s)))), dn = sqrt(max(0, u * u - up * up)); for (let j = 0; j < N; j++) Y[j] = X[j] + ((dn - s) * (X[j] - D[j])) / s + (up ? up * rng.normal() : 0); }
      else if (method === 'dpmpp2m') { if (u === 0) Y.set(D); else { const h = log(s / u); for (let j = 0; j < N; j++) { let d = D[j]; if (old) { const r = hl / h; d = (1 + 1 / (2 * r)) * D[j] - old[j] / (2 * r); } Y[j] = (u / s) * X[j] - (exp(-h) - 1) * d; } hl = h; } old = D; }
      else { for (let j = 0; j < N; j++) Y[j] = X[j] + ((u - s) * (X[j] - D[j])) / s; if (method === 'heun' && u > 0) { const D2 = f(Y, u); for (let j = 0; j < N; j++) Y[j] = X[j] + ((u - s) * ((X[j] - D[j]) / s + (Y[j] - D2[j]) / u)) / 2; } }
      X = Y; if (onStep) onStep({ i, sigma: u, x: X, x0: D });
    }
    return { x: X, nfe };
  };
  /* ---------- sampler flow (ODE dari t=1 ke t=0) ---------- */
  GEN.shift = (t, s) => (s * t) / (1 + (s - 1) * t);
  /** GEN.flow({ model(X, n, t) → v, x, steps, method:'euler'|'heun'|'midpoint'|'rk4', shift=1, onStep }) → { x, nfe } */
  GEN.flow = ({ model, x, steps = 20, method = 'euler', shift = 1, onStep }) => {
    let X = Float32Array.from(x), nfe = 0; const N = X.length, n = N / 2, f = (Z, t) => { nfe++; return model(Z, n, t); }, ax = (a, b, k) => { const o = new Float32Array(N); for (let i = 0; i < N; i++) o[i] = a[i] + k * b[i]; return o; };
    for (let i = 0; i < steps; i++) { const t = GEN.shift(1 - i / steps, shift), u = GEN.shift(1 - (i + 1) / steps, shift), h = u - t, k1 = f(X, t); let Y; if (method === 'euler') Y = ax(X, k1, h); else if (method === 'midpoint') Y = ax(X, f(ax(X, k1, h / 2), t + h / 2), h); else if (method === 'heun') { const k2 = f(ax(X, k1, h), u); Y = new Float32Array(N); for (let k = 0; k < N; k++) Y[k] = X[k] + (h * (k1[k] + k2[k])) / 2; } else { const k2 = f(ax(X, k1, h / 2), t + h / 2), k3 = f(ax(X, k2, h / 2), t + h / 2), k4 = f(ax(X, k3, h), u); Y = new Float32Array(N); for (let k = 0; k < N; k++) Y[k] = X[k] + (h * (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k])) / 6; } X = Y; if (onStep) onStep({ i, t: u, x: X, v: k1 }); }
    return { x: X, nfe };
  };

  /* ---------- jarak antar himpunan titik ---------- */
  /** energy distance (akar) antara dua himpunan titik 2D; subsampel maks `cap` titik */
  GEN.energy = (A, B, cap = 400) => { const na = min(cap, A.length / 2), nb = min(cap, B.length / 2), m = (P, Q, p, q) => { let s = 0; for (let i = 0; i < p; i++) for (let j = 0; j < q; j++) s += hypot(P[2 * i] - Q[2 * j], P[2 * i + 1] - Q[2 * j + 1]); return s / (p * q); }; return sqrt(max(0, 2 * m(A, B, na, nb) - m(A, A, na, na) - m(B, B, nb, nb))); };
  /** sliced Wasserstein-2 (n sama) dengan `dirs` arah deterministik */
  GEN.swd = (A, B, dirs = 32) => { const n = min(A.length, B.length) / 2; let s = 0; for (let k = 0; k < dirs; k++) { const a = (PI * (k + 0.5)) / dirs, c = cos(a), d = sin(a), p = new Float64Array(n), q = new Float64Array(n); for (let i = 0; i < n; i++) { p[i] = A[2 * i] * c + A[2 * i + 1] * d; q[i] = B[2 * i] * c + B[2 * i + 1] * d; } p.sort(); q.sort(); for (let i = 0; i < n; i++) s += (p[i] - q[i]) ** 2; } return sqrt(s / (dirs * n)); };
  /** cakupan mode: { covered, good (fraksi sampel dalam radius r dari suatu mode), counts } */
  GEN.modes = (X, mu, r = 0.3, minFrac = 0.02) => { const n = X.length / 2, c = new Array(mu.length).fill(0); let ok = 0; for (let i = 0; i < n; i++) { let b = -1, m = Infinity; for (let k = 0; k < mu.length; k++) { const d = hypot(X[2 * i] - mu[k][0], X[2 * i + 1] - mu[k][1]); if (d < m) { m = d; b = k; } } if (m < r) { c[b]++; ok++; } } return { covered: c.filter((v) => v / n > minFrac).length, good: ok / n, counts: c }; };
})();
