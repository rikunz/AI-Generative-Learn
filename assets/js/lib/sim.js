/* ==========================================================================
   SIM — simulator dan statistik untuk lab (classic script → window.SIM)
   Kursus Generative AI Engineering. Diuji: tools/lib-tests/sim_check.cjs terhadap sidecar riset
   R19 (router MoE), R24 (bandit, DPO, GRPO), R25/R40 (interval, Bradley–Terry), R30 (kalibrasi),
   R32 (agent, keandalan), R33 (antrean jalur), R39 (continuous batching).

   SIM.ci.wilson(29, 30) · SIM.ci.diff({pA: .712, pB: .704, n: 500}) · SIM.ci.nNeeded({p: .7, delta: .01})
   const v = SIM.bt.simulate({theta: [1, .9, .8, .4, 0], N: 2000, seed: 42}); SIM.bt(v, 5, {B: 100, seed: 43})
   SIM.calib.evaluate(logits, keys, {T: 1}) · SIM.reliability.formula(.99, 100, .9, 1, .2)
   SIM.agent.exact(SIM.agent.graph(), 10) · SIM.lanes({N: 8, lanes: 4, stages: [{name: 'riset', minutes: 30}, {name: 'verifikasi', minutes: 25}]})
   SIM.batching.run(SIM.batching.requests({lambda: 20, seed: 7}), {policy: 'continuous', Bmax: 32})
   const r = SIM.router({mode: 'aux', k: 2}); r.step() · const b = SIM.bandit({seed: 24}); b.step()
   const d = SIM.dpo({beta: .5}); d.step() · const g = SIM.grpo({G: 8, seed: 24}); g.step()
   ========================================================================== */
(function () {
  'use strict';
  const SIM = (window.SIM = {});
  const { sqrt, log, exp, floor, ceil, max, min, abs, PI } = Math;

  /** mulberry32 + Box–Muller dengan spare; identik IMG.rng / VEC.rng / project/llm_mini/rng.py */
  SIM.rng = (seed) => {
    let s = (seed >>> 0) || 0x9e3779b9, spare = null;
    const uniform = () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let u = 0; while (u === 0) u = uniform(); const v = uniform(), r = sqrt(-2 * log(u)); spare = r * Math.sin(2 * PI * v); return r * Math.cos(2 * PI * v); };
    return { uniform, normal, int: (a, b) => a + floor(uniform() * (b - a + 1)) };
  };
  const sig = (z) => (z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z)));
  const logsig = (x) => (x >= 0 ? -Math.log1p(exp(-x)) : x - Math.log1p(exp(x)));
  const softmax = (z) => { let m = -Infinity; for (const v of z) if (v > m) m = v; const e = z.map((v) => exp(v - m)); let s = 0; for (const v of e) s += v; return e.map((v) => v / s); };
  const pickCum = (pi, u) => { let c = 0; for (let k = 0; k < pi.length; k++) { c += pi[k]; if (u < c) return k; } return pi.length - 1; };
  SIM.sigmoid = sig; SIM.softmax = softmax;

  /* ---------- distribusi ---------- */
  /** erf/erfc presisi ganda: deret Taylor untuk |x| < 2,5, pecahan berlanjut untuk ekor */
  const erfcCF = (x) => { let f = 0; for (let n = 60; n >= 1; n--) f = (n / 2) / (x + f); return exp(-x * x) / sqrt(PI) / (x + f); };
  SIM.erf = (x) => { if (abs(x) < 2.5) { let s = x, term = x; for (let n = 1; n < 100; n++) { term *= (-x * x) / n; const add = term / (2 * n + 1); s += add; if (abs(add) < 1e-17 * abs(s)) break; } return (2 / sqrt(PI)) * s; } return x > 0 ? 1 - erfcCF(x) : erfcCF(-x) - 1; };
  SIM.erfc = (x) => (x >= 2.5 ? erfcCF(x) : x <= -2.5 ? 2 - erfcCF(-x) : 1 - SIM.erf(x));
  /** Φ(x) dan Φ⁻¹(p): Acklam + satu langkah Halley dengan Φ presisi ganda */
  SIM.normCdf = (x) => 0.5 * SIM.erfc(-x / Math.SQRT2);
  SIM.normInv = (p) => {
    if (p <= 0) return -Infinity; if (p >= 1) return Infinity;
    const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239],
      b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1],
      c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
      d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let x;
    if (p < 0.02425) { const q = sqrt(-2 * log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p > 1 - 0.02425) { const q = sqrt(-2 * log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else { const q = p - 0.5, r = q * q; x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    for (let it = 0; it < 2; it++) { const e = SIM.normCdf(x) - p, u = e * sqrt(2 * PI) * exp((x * x) / 2); x -= u / (1 + (x * u) / 2); }
    return x;
  };
  /** CDF binomial P(X ≤ k), X ~ Bin(n, p), dihitung di ruang log */
  SIM.binomCdf = (k, n, p) => {
    if (k < 0) return 0; if (k >= n) return 1; if (p <= 0) return 1; if (p >= 1) return 0;
    let lp = n * log(1 - p); const lr = log(p / (1 - p)), terms = [lp];
    for (let i = 0; i < k; i++) { lp += log((n - i) / (i + 1)) + lr; terms.push(lp); }
    const m = max(...terms); let s = 0; for (const t of terms) s += exp(t - m);
    return min(1, exp(m) * s);
  };

  /* ---------- interval kepercayaan (R40 §7.1, R25) ---------- */
  SIM.ci = {
    /** z = Φ⁻¹(1 − (1 − conf)/2) */
    z: (conf = 0.95) => SIM.normInv(1 - (1 - conf) / 2),
    /** Wald [p − z·se, p + z·se]; k jumlah benar (atau proporsi bila k < 1 dan n diberikan sebagai pembagi) */
    wald(k, n, conf = 0.95) { const p = k / n, z = SIM.ci.z(conf), se = sqrt((p * (1 - p)) / n); return { p, se, lo: p - z * se, hi: p + z * se }; },
    /** Wilson: (p + z²/2n ± z√(p(1−p)/n + z²/4n²)) / (1 + z²/n) */
    wilson(k, n, conf = 0.95) { const p = k / n, z = SIM.ci.z(conf), z2 = z * z, den = 1 + z2 / n, c = (p + z2 / (2 * n)) / den, h = (z * sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / den; return { p, lo: max(0, c - h), hi: min(1, c + h) }; },
    /** McNemar eksak dua sisi: 2·min(BinomCDF(min(b,c); b+c; 0,5), 0,5), dibatasi ≤ 1 */
    mcnemar: (b, c) => (b + c === 0 ? 1 : min(1, 2 * min(SIM.binomCdf(min(b, c), b + c, 0.5), 0.5))),
    /**
     * selisih dua skor: mode 'terpisah' | 'korelasi' (rho) | 'hitungan' (b = A-saja, c = B-saja). → {d, se, z, p, lo, hi, pMcNemar?}
     * Semua dalam proporsi (kalikan 100 untuk poin).
     */
    diff({ pA, pB, n, mode = 'terpisah', rho = 0, b = 0, c = 0, conf = 0.95 } = {}) {
      const z = SIM.ci.z(conf); let d, se, extra = {};
      if (mode === 'hitungan') { d = (b - c) / n; const varD = (((b + c) / n - d * d) * n) / (n - 1); se = sqrt(max(varD, 0) / n); extra.pMcNemar = SIM.ci.mcnemar(b, c); }
      else { const sA = sqrt((pA * (1 - pA)) / n), sB = sqrt((pB * (1 - pB)) / n); d = pA - pB; se = sqrt(max(0, sA * sA + sB * sB - (mode === 'korelasi' ? 2 * rho * sA * sB : 0))); }
      const zs = se > 0 ? d / se : 0;
      return Object.assign({ d, se, z: zs, p: se > 0 ? SIM.erfc(abs(zs) / Math.SQRT2) : 1, lo: d - z * se, hi: d + z * se, containsZero: d - z * se <= 0 && d + z * se >= 0 }, extra);
    },
    /** n soal per model untuk mendeteksi selisih δ (pB = p + δ) dengan power tertentu: ceil((z_{α/2} + z_power)²·var/δ²) */
    nNeeded({ p, delta, rho = 0, conf = 0.95, power = 0.8 } = {}) { const z = SIM.ci.z(conf) + SIM.normInv(power), q = p + delta, v = p * (1 - p) + q * (1 - q) - 2 * rho * sqrt(p * (1 - p) * q * (1 - q)); return ceil((z * z * v) / (delta * delta)); },
  };

  /* ---------- Bradley–Terry dan Elo (R40 §7.2) ---------- */
  const btFit = (votes, K, { iters = 300, anchor = K - 1 } = {}) => {
    const W = new Float64Array(K), Nm = Array.from({ length: K }, () => new Float64Array(K));
    for (const [w, l] of votes) { W[w]++; Nm[w][l]++; Nm[l][w]++; }
    const wins = Array.from(W); for (let i = 0; i < K; i++) if (W[i] === 0) W[i] = 0.5;
    let p = new Float64Array(K).fill(1);
    for (let it = 0; it < iters; it++) {
      const np = new Float64Array(K);
      for (let i = 0; i < K; i++) { let s = 0; for (let j = 0; j < K; j++) if (j !== i && Nm[i][j] > 0) s += Nm[i][j] / (p[i] + p[j]); np[i] = s > 0 ? W[i] / s : p[i]; }
      let ml = 0; for (let i = 0; i < K; i++) ml += log(np[i]) / K;
      for (let i = 0; i < K; i++) np[i] = exp(log(np[i]) - ml);
      p = np;
    }
    const theta = Array.from(p, (v) => log(v));
    return { theta, thetaAnchored: theta.map((t) => t - theta[anchor]), elo: theta.map((t) => 1000 + 173.7178 * (t - theta[anchor])), wins, games: Nm.map((r) => Array.from(r)) };
  };
  /** SIM.bt(suara [[menang, kalah]…], K, {iters = 300, anchor = K − 1, B = 0, seed}) → fit (+ bootstrap bila B > 0) */
  SIM.bt = (votes, K, opts = {}) => { const f = btFit(votes, K, opts); return opts.B ? Object.assign(f, SIM.bt.bootstrap(votes, K, opts)) : f; };
  SIM.bt.fit = btFit;
  /** suara simulasi: i = floor(u·K), j = floor(u·(K−1)) (lewati i), pA = σ(θi − θj + bpos), menang bila u < pA */
  SIM.bt.simulate = ({ theta, N, bpos = 0, seed = 42 }) => {
    const r = SIM.rng(seed), K = theta.length, v = [];
    for (let t = 0; t < N; t++) { const i = floor(r.uniform() * K); let j = floor(r.uniform() * (K - 1)); if (j >= i) j++; v.push(r.uniform() < sig(theta[i] - theta[j] + bpos) ? [i, j] : [j, i]); }
    return v;
  };
  /** bootstrap B kali (r2 = rng(seed), default seed simulasi + 1): CI θ = [urut[floor(0,025(B−1))], urut[ceil(0,975(B−1))]]; peringkat = 1 + #{θ_k > θ_i} */
  SIM.bt.bootstrap = (votes, K, { B = 100, seed = 43, iters = 300 } = {}) => {
    const r = SIM.rng(seed), N = votes.length, th = Array.from({ length: K }, () => []), rk = Array.from({ length: K }, () => []);
    for (let b = 0; b < B; b++) {
      const s = []; for (let t = 0; t < N; t++) s.push(votes[floor(r.uniform() * N)]);
      const f = btFit(s, K, { iters });
      for (let i = 0; i < K; i++) { th[i].push(f.theta[i]); rk[i].push(1 + f.theta.filter((t) => t > f.theta[i]).length); }
    }
    const lo = floor(0.025 * (B - 1)), hi = ceil(0.975 * (B - 1)), ci = (arr) => { const s = arr.slice().sort((a, b) => a - b); return [s[lo], s[hi]]; };
    return { thetaCI: th.map(ci), rankCI: rk.map(ci), B };
  };
  /** Elo online: E = 1/(1 + 10^((R_l − R_w)/400)); R_w += K(1 − E); R_l −= K(1 − E) */
  SIM.bt.eloOnline = (votes, K, { k = 4, init = 1000 } = {}) => { const R = new Array(K).fill(init); for (const [w, l] of votes) { const e = 1 / (1 + Math.pow(10, (R[l] - R[w]) / 400)); R[w] += k * (1 - e); R[l] -= k * (1 - e); } return R; };

  /* ---------- kalibrasi (R30 §7.2–7.3) ---------- */
  SIM.calib = {
    /** bin_i = clamp(ceil(conf·B − 1e−9) − 1, 0, B − 1); ECE = Σ (n_b/n)|acc_b − conf_b| */
    ece(conf, correct, B = 10) {
      const bins = Array.from({ length: B }, (_, i) => ({ lo: i / B, hi: (i + 1) / B, n: 0, conf: 0, acc: 0 })), n = conf.length;
      conf.forEach((c, i) => { const b = min(B - 1, max(0, ceil(c * B - 1e-9) - 1)); bins[b].n++; bins[b].conf += c; bins[b].acc += correct[i] ? 1 : 0; });
      let e = 0; for (const b of bins) if (b.n) { b.conf /= b.n; b.acc /= b.n; e += (b.n / n) * abs(b.acc - b.conf); }
      return { ece: e, bins };
    },
    /** dari logit: P = softmax(logit/T); conf = max P; pred = argmax; NLL; Brier; ECE; sebaran prediksi */
    evaluate(logits, keys, { T = 1, bins = 10, idx = null } = {}) {
      const ids = idx || logits.map((_, i) => i), conf = [], correct = [], pred = [], K = logits[0].length, counts = new Array(K).fill(0);
      let nll = 0, brier = 0;
      for (const i of ids) {
        const P = softmax(logits[i].map((v) => v / T)); let a = 0; for (let k = 1; k < K; k++) if (P[k] > P[a]) a = k;
        conf.push(P[a]); pred.push(a); correct.push(a === keys[i]); counts[a]++;
        nll -= log(P[keys[i]]); for (let k = 0; k < K; k++) brier += (P[k] - (k === keys[i] ? 1 : 0)) ** 2;
      }
      const n = ids.length, e = SIM.calib.ece(conf, correct, bins);
      return { n, acc: correct.filter(Boolean).length / n, meanConf: conf.reduce((a, b) => a + b, 0) / n, ece: e.ece, bins: e.bins, nll: nll / n, brier: brier / n, conf, correct, pred, predCounts: counts };
    },
    /** T* = argmin NLL atas grid (default 0,05 … 10, langkah 0,01) */
    fitT(logits, keys, { idx = null, from = 0.05, to = 10, step = 0.01 } = {}) { let best = Infinity, bt = 1; for (let k = 0; ; k++) { const T = Math.round((from + k * step) * 1e6) / 1e6; if (T > to + 1e-9) break; const v = SIM.calib.evaluate(logits, keys, { T, idx }).nll; if (v < best - 1e-15) { best = v; bt = T; } } return bt; },
    /** kurva risiko–cakupan (urut keyakinan menurun, seri → indeks kecil) dan AURC = rata-rata risiko pada tiap cakupan k/n */
    riskCoverage(conf, correct) { const o = conf.map((c, i) => ({ c, i })).sort((a, b) => b.c - a.c || a.i - b.i), n = o.length, curve = []; let err = 0, aurc = 0; o.forEach((e, k) => { if (!correct[e.i]) err++; const risk = err / (k + 1); curve.push({ coverage: (k + 1) / n, risk, threshold: e.c }); aurc += risk / n; }); return { curve, aurc }; },
    /** permukaan risiko–cakupan deterministik R30 §7.3: q_i = √((i+0,5)/G), u_j = (j+0,5)/G, c = κq + (1−κ)u */
    grid({ G = 200, kappa = 0.5, tau = 0.5 } = {}) { let m = 0, risk = 0; for (let i = 0; i < G; i++) { const q = sqrt((i + 0.5) / G); for (let j = 0; j < G; j++) if (kappa * q + (1 - kappa) * ((j + 0.5) / G) >= tau) { m++; risk += 1 - q; } } return { coverage: m / (G * G), risk: m ? risk / m : NaN }; },
    /** cakupan maksimum dengan risiko ≤ ε (τ dari 0 sampai 1 dengan langkah tauStep) */
    maxCoverage({ G = 200, kappa = 1, eps = 0.1, tauStep = 0.01 } = {}) { let best = 0; for (let k = 0; k * tauStep <= 1 + 1e-12; k++) { const g = SIM.calib.grid({ G, kappa, tau: k * tauStep }); if (g.risk <= eps && g.coverage > best) best = g.coverage; } return best; },
  };

  /* ---------- keandalan berantai dan agent sebagai graf (R32) ---------- */
  SIM.reliability = (p, n, opts = {}) => { const f = SIM.reliability.formula(p, n, opts.d || 0, opts.r || 0, opts.v || 0); return opts.trials ? Object.assign(f, { mc: SIM.reliability.monteCarlo(p, n, opts.d || 0, opts.r || 0, opts.trials, opts.seed || 32) }) : f; };
  /** rumus tertutup R32 §4.3: q = (1−p)d, S = Σ_{k≤r} q^k, c = pS, h = q^{r+1} */
  SIM.reliability.formula = (p, n, d = 0, r = 0, v = 0) => {
    const q = (1 - p) * d; let S = 0; for (let k = 0; k <= r; k++) S += q ** k;
    const c = p * S, h = q ** (r + 1), ok = c ** n, stop = 1 - (1 - h) ** n, calls = S * (h === 0 ? n : (1 - (1 - h) ** n) / h);
    return { P_berhasil: ok, P_salah_diam: (1 - h) ** n - ok, P_berhenti: stop, E_panggilan: calls, E_biaya: calls * (1 + (d > 0 ? v : 0)) };
  };
  /** Monte Carlo R32 §4.3: undian 1 = langkah benar?, bila gagal undian 2 = terdeteksi?; satu Rng(seed) per konfigurasi */
  SIM.reliability.monteCarlo = (p, n, d, r, trials, seed = 32) => {
    const g = SIM.rng(seed), cnt = { berhasil: 0, salahDiam: 0, berhenti: 0 }; let total = 0;
    for (let t = 0; t < trials; t++) {
      let calls = 0, diam = false, stop = false;
      for (let s = 0; s < n; s++) { let ulang = 0; for (;;) { calls++; if (g.uniform() < p) break; if (!(g.uniform() < d)) { diam = true; break; } if (ulang === r) { stop = true; break; } ulang++; } if (stop) break; }
      cnt[stop ? 'berhenti' : diam ? 'salahDiam' : 'berhasil']++; total += calls;
    }
    return { berhasil: cnt.berhasil / trials, salahDiam: cnt.salahDiam / trials, berhenti: cnt.berhenti / trials, calls: total / trials };
  };
  const STATES = ['Rencana', 'Bertindak', 'Mengamati', 'Memeriksa', 'Selesai'];
  SIM.agent = (graph = SIM.agent.graph(), policy = {}) => ({ graph, exact: SIM.agent.exact(graph, policy.T == null ? 10 : policy.T), walker: (o) => SIM.agent.walker(graph, Object.assign({ T: policy.T == null ? 10 : policy.T }, o)) });
  SIM.agent.STATES = STATES;
  /** graf R32 §3.4: Mengamati → Bertindak (obsAct), Memeriksa → Selesai (done) / Rencana (replan) / Bertindak (sisa) */
  SIM.agent.graph = ({ obsAct = 0.4, done = 0.3, replan = 0.2 } = {}) => ({ Rencana: { Bertindak: 1 }, Bertindak: { Mengamati: 1 }, Mengamati: { Memeriksa: 1 - obsAct, Bertindak: obsAct }, Memeriksa: { Selesai: done, Rencana: replan, Bertindak: max(0, 1 - done - replan) } });
  // nama keadaan tidak peka huruf besar (sidecar R32 memakai huruf kecil)
  const lowerGraph = (g) => Object.fromEntries(Object.entries(g).map(([s, tr]) => [s.toLowerCase(), Object.fromEntries(Object.entries(tr).map(([s2, q]) => [s2.toLowerCase(), q]))]));
  /** DP eksak atas (keadaan, putaran terpakai); putaran dihitung saat masuk Bertindak; batas bila putaran > T */
  SIM.agent.exact = (graph, T = 10) => {
    const G = lowerGraph(graph); let dist = new Map([['rencana|0', 1]]), pDone = 0, pLim = 0, eT = 0;
    for (let it = 0; it < 100000; it++) {
      let mass = 0; for (const v of dist.values()) mass += v; if (mass < 1e-13) break;
      const nd = new Map();
      for (const [key, m] of dist) {
        const [s, ts] = key.split('|'), t = +ts;
        for (const [s2, q] of Object.entries(G[s] || {})) { if (!q) continue; if (s2 === 'selesai') { pDone += m * q; eT += m * q * t; continue; } const t2 = t + (s2 === 'bertindak' ? 1 : 0); if (t2 > T) { pLim += m * q; continue; } const k2 = s2 + '|' + t2; nd.set(k2, (nd.get(k2) || 0) + m * q); }
      }
      dist = nd;
    }
    return { pDone, pLimit: pLim, eTurns: pDone > 0 ? eT / pDone : NaN };
  };
  /** n token Monte Carlo berjalan di graf (satu uniform per transisi); step() memajukan semua token satu sisi */
  SIM.agent.walker = (graph, { T = 10, n = 200, seed = 1 } = {}) => {
    const G = lowerGraph(graph), r = SIM.rng(seed), toks = Array.from({ length: n }, () => ({ s: 'rencana', t: 0, end: null })), W = { toks, done: 0, limit: 0, steps: 0 };
    W.step = () => {
      for (const k of toks) {
        if (k.end) continue;
        const opts = Object.entries(G[k.s] || {}).filter(([, q]) => q > 0), s2 = opts[pickCum(opts.map(([, q]) => q), r.uniform())][0];
        if (s2 === 'selesai') { k.s = s2; k.end = 'selesai'; W.done++; continue; }
        const t2 = k.t + (s2 === 'bertindak' ? 1 : 0);
        if (t2 > T) { k.end = 'batas'; W.limit++; continue; }
        k.s = s2; k.t = t2;
      }
      W.steps++; return W;
    };
    W.active = () => toks.filter((k) => !k.end).length;
    return W;
  };

  /* ---------- antrean jalur (R33 §4.1, port run_lanes harness.py) ---------- */
  /** np.round(x, nd): kalikan 10^nd, rint (seri ke genap), bagi kembali (0,0625 → 0,062) */
  SIM.npRound = (x, nd = 0) => { const m = 10 ** nd, y = x * m, f = floor(y), d = y - f; return (d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1) / m; };
  const pyFixed = (x, nd) => { const [ip, fp] = abs(x).toFixed(40).split('.'), rest = fp.slice(nd), half = '5'.padEnd(rest.length, '0'); let n = BigInt(ip + fp.slice(0, nd)); if (rest > half || (rest === half && n % 2n === 1n)) n += 1n; const s = n.toString().padStart(nd + 1, '0'); return (x < 0 && n !== 0n ? '-' : '') + (nd ? s.slice(0, -nd) + '.' + s.slice(-nd) : s); };
  SIM.pyFixed = pyFixed;
  /**
   * SIM.lanes({tasks | N, lanes, stages: [{name, minutes, failRate, retryMinutes}], stopAfterFails = 3, retryOnce = true,
   *   limit: {budget, window, policy: 'fail'|'wait'} | null, seed = 1, rate = 1, plan, agent}) — waktu disimulasikan (discrete-event).
   * stages[0] = kerja, sisanya pemeriksa. Agent tiruan: Rng(seed).uniform() ≥ failRate → final. Seri waktu selesai: urut nomor jalur.
   * → {finished, pending, halted, makespan, busy, idle, limitHits, log, runs: [{lane, stage, code, attempt, begin, end, ok, status}]}
   */
  SIM.lanes = (o = {}) => {
    const tasks = o.tasks || Array.from({ length: o.N || 8 }, (_, i) => 'M' + String(i).padStart(2, '0')), stages = o.stages;
    const lanes = max(1, min(o.lanes || 1, tasks.length)), stopAfter = o.stopAfterFails == null ? 3 : o.stopAfterFails, retryOnce = o.retryOnce !== false, limit = o.limit || null, rate = o.rate == null ? 1 : o.rate;
    const rnd = SIM.rng(o.seed == null ? 1 : o.seed).uniform, byName = Object.fromEntries(stages.map((s) => [s.name, s]));
    const agent = o.agent || ((stage, code, attempt) => {
      const key = stage + '|' + code + '|' + attempt; if (o.plan && o.plan[key]) return o.plan[key];
      const s = byName[stage], minutes = attempt === 1 ? s.minutes : s.retryMinutes != null ? s.retryMinutes : s.minutes / 2, ok = rnd() >= (s.failRate || 0);
      return { ok, minutes, rate, status: ok ? 'final' : 'parsial' };
    });
    const log = [], st = { next: 0, streak: 0, halted: false }, finished = [], done = new Map(), limitHits = [], runs = [];
    let now = 0;
    const say = (m) => log.push(`[${pyFixed(now, 1).padStart(7)} mnt] ${m}`);
    function* laneProc(name) {
      while (st.next < tasks.length && !st.halted) {
        const code = tasks[st.next]; st.next++;
        const work = stages[0].name;
        let r = yield [work, code, 1];
        if (!r.ok && retryOnce) { say(`${code}: ${work} belum final (${r.status}); dilanjutkan sekali lagi`); r = yield [work, code, 2]; }
        let ok = r.ok; const notes = [];
        for (const s of stages.slice(1)) { if (!ok) break; const v = yield [s.name, code, 1]; notes.push(`${s.name}: ${v.status}`); ok = v.ok; }
        done.set(code, ok); if (ok) finished.push(code);
        st.streak = ok ? 0 : st.streak + 1;
        say(`${code}: ${ok ? 'selesai' : 'BELUM SELESAI'} di jalur ${name} (${done.size}/${tasks.length})` + (notes.length ? ' · ' + notes.join(', ') : ''));
        if (st.streak >= stopAfter && !st.halted) { st.halted = true; say(`${stopAfter} tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.`); }
      }
    }
    const running = new Map(), gens = new Map(), usage = { used: 0, winStart: 0, blockedUntil: null };
    let busy = 0;
    const launch = (k, req) => {
      const [stage, code, attempt] = req; let res = agent(stage, code, attempt);
      const blocked = usage.blockedUntil !== null && now < usage.blockedUntil;
      if (limit && blocked && limit.policy === 'fail') res = { ok: false, minutes: 0, rate: 0, status: 'error: usage limit' };
      const run = { lane: String.fromCharCode(65 + k), stage, code, attempt, begin: now, end: now + res.minutes };
      runs.push(run); running.set(k, { end: now + res.minutes, rate: res.rate, res, begin: now, run });
    };
    const resume = (k, res) => { const x = gens.get(k).g.next(res); if (!x.done) launch(k, x.value); };
    for (let k = 0; k < lanes; k++) { const g = laneProc(String.fromCharCode(65 + k)); gens.set(k, { g }); const x = g.next(); if (!x.done) launch(k, x.value); }
    while (running.size) {
      const paused = limit && limit.policy === 'wait' && usage.blockedUntil !== null;
      if (paused) { const tr = usage.blockedUntil; for (const a of running.values()) { a.end += tr - now; a.run.end = a.end; a.run.waited = (a.run.waited || 0) + (tr - now); } now = tr; usage.used = 0; usage.winStart = tr; usage.blockedUntil = null; say('jendela pemakaian reset; agent yang menunggu melanjutkan'); continue; }
      let totalRate = 0, tFinish = Infinity; for (const a of running.values()) { if (a.end > now) totalRate += a.rate; if (a.end < tFinish) tFinish = a.end; }
      const tWin = limit ? usage.winStart + limit.window : Infinity;
      let tHit = Infinity; if (limit && totalRate > 0) tHit = now + max(0, limit.budget - usage.used) / totalRate;
      const tEvt = min(tFinish, tWin, tHit), dt = tEvt - now;
      if (limit) usage.used += totalRate * dt;
      let nb = 0; for (const a of running.values()) if (a.end > now - 1e-12) nb++; busy += dt * nb;
      now = tEvt;
      if (tHit <= tFinish && tHit <= tWin && tHit < Infinity) {
        limitHits.push(now); usage.blockedUntil = tWin; say(`BATAS PEMAKAIAN tercapai; jendela reset pada ${pyFixed(tWin, 1)} mnt`);
        if (limit.policy === 'fail') for (const a of running.values()) { a.end = now; a.run.end = now; a.res = { ok: false, minutes: now - a.begin, rate: 0, status: 'error: usage limit' }; }
        continue;
      }
      if (tWin <= tFinish && tWin < Infinity) { usage.used = 0; usage.winStart = tWin; if (usage.blockedUntil !== null && now >= usage.blockedUntil) usage.blockedUntil = null; continue; }
      const ends = Array.from(running.keys()).filter((k) => running.get(k).end <= now + 1e-12).sort((a, b) => a - b);
      for (const k of ends) { const a = running.get(k); running.delete(k); a.run.ok = a.res.ok; a.run.status = a.res.status; resume(k, a.res); }
    }
    const pending = tasks.filter((c) => !finished.includes(c));
    say(`Berhenti: ${finished.length} selesai, ${pending.length} belum` + (pending.length ? ` (${pending.join(', ')})` : ''));
    return { finished, pending, halted: st.halted, makespan: now, busy, idle: lanes * now - busy, limitHits, log, runs, lanes };
  };
  /** makespan tanpa gagal: ceil(N/L)·Σd */
  SIM.lanes.formula = (n, lanes, minutes) => ceil(n / lanes) * minutes.reduce((a, b) => a + b, 0);

  /* ---------- continuous batching (R39 §7.2) ---------- */
  SIM.batching = {
    /** generator permintaan: t += −ln(1−u)/λ, arr = floor(1000t) ms; p = int(16,128); o = u < pShort ? int(8,32) : int(128,256) */
    requests({ n = 200, lambda = 20, seed = 7, pShort = 0.7 } = {}) { const r = SIM.rng(seed), out = []; let t = 0; for (let i = 0; i < n; i++) { const u = r.uniform(); t += -log(1 - u) / lambda; const arr = floor(t * 1000), p = r.int(16, 128), o = r.uniform() < pShort ? r.int(8, 32) : r.int(128, 256); out.push({ arr, p, o }); } return out; },
    /** waktu iterasi ilustratif R39: 8,0 + 0,1·n_seq + 0,03·token prefill (ms) */
    iterMs: (nSeq, prefill) => 8.0 + 0.1 * nSeq + 0.03 * prefill,
    /**
     * run(permintaan, {policy: 'static'|'continuous', Bmax = 32, iterMs}) → {throughput (token/dtk), ttftMean, ttftP95, latMean, latP95, tEnd, reqs: [{arr, p, o, first, last, start}], iters: [{t0, t1, seqs}]}
     * Statis: slot yang selesai tetap dihitung (padding). Persentil nearest-rank: urut, indeks ⌈q·n⌉ − 1.
     */
    run(reqs, { policy = 'continuous', Bmax = 32, iterMs = SIM.batching.iterMs } = {}) {
      const R = reqs.map((x) => Object.assign({}, x, { first: null, last: null, g: 0 })), n = R.length, iters = [];
      let q = 0, t = 0;
      const step = (seqIds, prefill) => { const t0 = t; t += iterMs(seqIds.length, prefill); iters.push({ t0, t1: t, seqs: seqIds.slice() }); };
      if (policy === 'static') {
        while (q < n) {
          if (R[q].arr > t) t = R[q].arr;
          const batch = []; while (q < n && batch.length < Bmax && R[q].arr <= t) batch.push(q++);
          step(batch, batch.reduce((a, i) => a + R[i].p, 0));
          for (const i of batch) { R[i].first = t; R[i].g = 1; if (R[i].o === 1) R[i].last = t; }
          const mo = max(...batch.map((i) => R[i].o));
          for (let s = 0; s < mo - 1; s++) { step(batch, 0); for (const i of batch) if (R[i].g < R[i].o) { R[i].g++; if (R[i].g === R[i].o) R[i].last = t; } }
        }
      } else {
        let run = [], fin = 0;
        while (fin < n) {
          if (!run.length && q < n && R[q].arr > t) t = R[q].arr;
          const nw = []; while (q < n && run.length + nw.length < Bmax && R[q].arr <= t) nw.push(q++);
          step(run.concat(nw), nw.reduce((a, i) => a + R[i].p, 0));
          for (const i of run) { R[i].g++; if (R[i].g === R[i].o) { R[i].last = t; fin++; } }
          for (const i of nw) { R[i].first = t; R[i].g = 1; if (R[i].o === 1) { R[i].last = t; fin++; } }
          run = run.concat(nw).filter((i) => R[i].g < R[i].o);
        }
      }
      const pct = (arr, p) => { const s = arr.slice().sort((a, b) => a - b); return s[ceil(p * s.length) - 1]; };
      const ttft = R.map((x) => x.first - x.arr), lat = R.map((x) => x.last - x.arr), mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
      return { policy, Bmax, throughput: R.reduce((a, x) => a + x.o, 0) / (t / 1000), ttftMean: mean(ttft), ttftP95: pct(ttft, 0.95), latMean: mean(lat), latP95: pct(lat, 0.95), tEnd: t, reqs: R, iters };
    },
  };

  /* ---------- router MoE mainan (R19 §7.2, port sim_lb.py) ---------- */
  /**
   * SIM.router({mode: 'none'|'aux'|'bias', score: 'softmax'|'sigmoid', k = 2, normalize = (k > 1), E = 8, d = 8, dout = 4, C = 8, B = 64,
   *   steps = 300, lrE = 0.1, lrR = 1.0, alpha = 0.1, u = 0.01, seed = 7, initRouter = 0.01, initExpert = 0.05})
   * RNG sim_lb.py: mulberry32 + gauss tanpa spare (u1 = max(u, 1e−12)). Gradien persis acuan (gate ternormalisasi memakai gradien gate mentah).
   * → {step() → {step, mse, load (fraksi), bias}, run(n), hist (tiap 20 langkah + terakhir), result() → {mati, maxvio, mseFinal, load}}
   */
  SIM.router = (o = {}) => {
    const k = o.k || 2, given = Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined)); /* kunci bernilai undefined tidak menimpa default, mis. normalize = (k > 1) (laporan builder M19) */
    const P = Object.assign({ mode: 'none', score: 'softmax', normalize: k > 1, E: 8, d: 8, dout: 4, C: 8, B: 64, steps: 300, lrE: 0.1, lrR: 1.0, alpha: 0.1, u: 0.01, seed: 7, initRouter: 0.01, initExpert: 0.05 }, given, { k });
    const { E, d, dout, C, B } = P, r = SIM.rng(P.seed).uniform, gauss = () => { const u1 = max(r(), 1e-12), u2 = r(); return sqrt(-2 * log(u1)) * Math.cos(2 * PI * u2); };
    const mu = Array.from({ length: C }, () => Array.from({ length: d }, () => gauss() * 2));
    const Wt = Array.from({ length: C }, () => Array.from({ length: dout }, () => Array.from({ length: d }, () => gauss() / sqrt(d))));
    const We = Array.from({ length: E }, () => Array.from({ length: dout }, () => Array.from({ length: d }, () => (P.initExpert > 0 ? gauss() * P.initExpert : 0))));
    const Rw = Array.from({ length: E }, () => Array.from({ length: d }, () => gauss() * P.initRouter));
    const bias = new Array(E).fill(0), hist = [];
    let stepNo = 0, last = null;
    const dotv = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
    const step = () => {
      if (stepNo >= P.steps) return null;
      const cs = Array.from({ length: B }, () => floor(r() * C));
      const X = cs.map((cc) => mu[cc].map((m) => m + gauss() * 0.3));
      const Y = X.map((x, b) => Wt[cs[b]].map((row) => dotv(row, x)));
      const S = X.map((x) => { const z = Rw.map((rw) => dotv(rw, x)); if (P.score === 'softmax') return softmax(z); return z.map((v) => 1 / (1 + exp(-v))); });
      const gR = Rw.map((rw) => rw.map(() => 0)), gW = We.map((w) => w.map((row) => row.map(() => 0))), load = new Array(E).fill(0);
      let mse = 0;
      for (let i = 0; i < B; i++) {
        const Si = S[i], T = Array.from({ length: E }, (_, e) => e).sort((a, b) => Si[b] + bias[b] - (Si[a] + bias[a]) || a - b).slice(0, k);
        const sT = T.map((e) => Si[e]), sum = sT.reduce((a, b) => a + b, 0), g = P.normalize ? sT.map((v) => v / sum) : sT;
        const outs = T.map((e) => We[e].map((row) => dotv(row, X[i]))), yhat = new Array(dout).fill(0);
        for (let o2 = 0; o2 < dout; o2++) { let s = 0; for (let j = 0; j < T.length; j++) s += g[j] * outs[j][o2]; yhat[o2] = s; }
        const err = yhat.map((v, o2) => v - Y[i][o2]); mse += 0.5 * dotv(err, err);
        const dg = outs.map((ou) => dotv(ou, err));
        T.forEach((e, j) => { for (let o2 = 0; o2 < dout; o2++) for (let t = 0; t < d; t++) gW[e][o2][t] += g[j] * err[o2] * X[i][t]; load[e] += 1; });
        let dz;
        if (P.score === 'softmax') { const dS = new Array(E).fill(0); T.forEach((e, j) => { dS[e] = dg[j]; }); const inner = dS.reduce((a, v, e) => a + v * Si[e], 0); dz = Si.map((s, e) => s * (dS[e] - inner)); }
        else { dz = new Array(E).fill(0); T.forEach((e, j) => { dz[e] = dg[j] * sT[j] * (1 - sT[j]); }); }
        for (let e = 0; e < E; e++) for (let t = 0; t < d; t++) gR[e][t] += dz[e] * X[i][t];
      }
      if (P.mode === 'aux') {
        const f = load.map((l) => l / (B * k));
        for (let i = 0; i < B; i++) {
          const Si = S[i], gp = f.map((v) => P.alpha * E * v); let dz;
          if (P.score === 'softmax') { const inner = gp.reduce((a, v, e) => a + v * Si[e], 0); dz = Si.map((s, e) => s * (gp[e] - inner)); }
          else { const ss = Si.reduce((a, b) => a + b, 0), sn = Si.map((v) => v / ss), inner = gp.reduce((a, v, e) => a + v * sn[e], 0); dz = Si.map((s, e) => ((s * (1 - s)) / ss) * (gp[e] - inner)); }
          for (let e = 0; e < E; e++) for (let t = 0; t < d; t++) gR[e][t] += dz[e] * X[i][t];
        }
      }
      for (let e = 0; e < E; e++) for (let o2 = 0; o2 < dout; o2++) for (let t = 0; t < d; t++) We[e][o2][t] -= (P.lrE * gW[e][o2][t]) / B;
      for (let e = 0; e < E; e++) for (let t = 0; t < d; t++) Rw[e][t] -= (P.lrR * gR[e][t]) / B;
      if (P.mode === 'bias') { const m = load.reduce((a, b) => a + b, 0) / E; for (let e = 0; e < E; e++) bias[e] += P.u * Math.sign(m - load[e]); }
      const tot = load.reduce((a, b) => a + b, 0);
      last = { step: stepNo, mse: mse / B, load: load.map((l) => l / tot), bias: bias.slice(), counts: load };
      if (stepNo % 20 === 0 || stepNo === P.steps - 1) hist.push(last);
      stepNo++;
      return last;
    };
    const R = { params: P, hist, step, mu, Wt, We, Rw, bias };
    R.run = (n = P.steps) => { let e = null; for (let i = 0; i < n; i++) { const x = step(); if (!x) break; e = x; } return e; };
    R.result = () => { const fl = last.load.map((v) => SIM.npRound(v, 3)), mx = max(...fl); return { mati: fl.filter((v) => v < 0.02).length, maxvio: SIM.npRound((mx - 1 / E) * E, 3), mseFinal: last.mse, load: last.load, loadRounded: fl }; };
    return R;
  };
  /** aux loss Switch: N·Σ f_i·P_i */
  SIM.router.switchAux = (f, Pm) => f.length * f.reduce((a, v, i) => a + v * Pm[i], 0);
  /** satu langkah bias bebas-aux: bias += u·sign(rata-rata beban − beban) */
  SIM.router.biasStep = (bias, load, u) => { const m = load.reduce((a, b) => a + b, 0) / load.length; return bias.map((b, i) => b + u * Math.sign(m - load[i])); };

  /* ---------- RL mainan (R24 §7.1, 7.2, 7.4) ---------- */
  /** bandit REINFORCE: per langkah u1 → aksi (kumulatif), u2 → reward Bernoulli; baseline EMA 0,9 (awal 0) */
  SIM.bandit = ({ p = [0.2, 0.9, 0.5, 0.4], theta0 = [1, 0, -1, 0.5], lr = 0.5, baseline = false, seed = 24, ema = 0.9 } = {}) => {
    const r = SIM.rng(seed), theta = theta0.slice(); let b = 0, t = 0;
    const B = { theta, get baselineValue() { return b; }, pi: () => softmax(theta) };
    B.step = () => {
      const pi = softmax(theta), u1 = r.uniform(), a = pickCum(pi, u1), u2 = r.uniform(), rew = u2 < p[a] ? 1 : 0, bb = baseline ? b : 0;
      for (let k = 0; k < theta.length; k++) theta[k] += lr * (rew - bb) * ((k === a ? 1 : 0) - pi[k]);
      if (baseline) b = ema * b + (1 - ema) * rew;
      return { step: t++, u: u1, a, u2, r: rew, b: bb, piBefore: pi };
    };
    B.run = (n) => { let e; for (let i = 0; i < n; i++) e = B.step(); return e; };
    return B;
  };
  /** gradien eksak J(θ) = π·r: ∇ = π ⊙ (r − π·r) */
  SIM.bandit.exactGrad = (theta, rew) => { const pi = softmax(theta), J = pi.reduce((a, v, i) => a + v * rew[i], 0); return { pi, J, grad: pi.map((v, i) => v * (rew[i] - J)) }; };
  /** trace Var[(r − b)(e_a − π)] eksak; kind 'bernoulli' (r ~ Bern(p_a), lab bandit) atau 'deterministic' (r_a tetap, contoh tiga aksi) */
  SIM.bandit.gradVariance = (theta, p, b = 0, { kind = 'bernoulli' } = {}) => {
    const pi = softmax(theta), K = pi.length, Eg = new Array(K).fill(0); let E2 = 0;
    for (let a = 0; a < K; a++) { const ea = pi.map((v, k) => (k === a ? 1 : 0) - v), n2 = ea.reduce((s, v) => s + v * v, 0), m2 = kind === 'deterministic' ? (p[a] - b) ** 2 : p[a] * (1 - b) ** 2 + (1 - p[a]) * b * b; E2 += pi[a] * m2 * n2; for (let k = 0; k < K; k++) Eg[k] += pi[a] * (p[a] - b) * ea[k]; }
    return E2 - Eg.reduce((s, v) => s + v * v, 0);
  };
  /** DPO tabular: θ mulai log π_ref; semua pasangan i<j; label lunak σ(r*_i − r*_j) atau keras; θ −= (η/β)·g/n_pasangan */
  SIM.dpo = ({ logitsRef = [1, 0.5, 0, -0.5, -1], rStar = [0, 1, 0.5, -0.5, 1.5], beta = 0.5, eta = 1.0, labels = 'soft' } = {}) => {
    const piRef = softmax(logitsRef), thRef = piRef.map((v) => log(v)), theta = thRef.slice(), K = theta.length, pairs = [];
    for (let i = 0; i < K; i++) for (let j = i + 1; j < K; j++) pairs.push([i, j, labels === 'hard' ? (rStar[i] > rStar[j] ? 1 : rStar[i] < rStar[j] ? 0 : 0.5) : sig(rStar[i] - rStar[j])]);
    const D = { theta, piRef, thetaRef: thRef, beta, steps: 0 };
    const lossGrad = () => { const g = new Array(K).fill(0); let L = 0; for (const [i, j, pij] of pairs) { const dd = theta[i] - thRef[i] - (theta[j] - thRef[j]); L += -(pij * logsig(beta * dd) + (1 - pij) * logsig(-beta * dd)); const dL = -beta * (pij * sig(-beta * dd) - (1 - pij) * sig(beta * dd)); g[i] += dL; g[j] -= dL; } return { L: L / pairs.length, g }; };
    D.loss = () => lossGrad().L;
    D.pi = () => softmax(theta);
    D.kl = () => { const pi = D.pi(); return pi.reduce((a, v, i) => a + (v > 0 ? v * log(v / piRef[i]) : 0), 0); };
    D.implicitReward = () => { const pi = D.pi(); return pi.map((v, i) => beta * log(v / piRef[i])); };
    D.step = () => { const { g } = lossGrad(); for (let k = 0; k < K; k++) theta[k] -= ((eta / beta) * g[k]) / pairs.length; D.steps++; return { step: D.steps, loss: D.loss(), pi: D.pi(), kl: D.kl() }; };
    D.run = (n) => { let e; for (let i = 0; i < n; i++) e = D.step(); return e; };
    return D;
  };
  /** satu pasangan DPO: z = β[(log π_w − log π_ref,w) − (log π_l − log π_ref,l)], loss = −log σ(z) */
  SIM.dpo.pair = ({ logpRefW, logpRefL, logpW, logpL, beta = 0.1 }) => { const rw = beta * (logpW - logpRefW), rl = beta * (logpL - logpRefL), z = rw - rl; return { z, loss: -logsig(z), rewardW: rw, rewardL: rl, weight: sig(-z) }; };
  /** GRPO tabular: soal berurutan, G jawaban per soal (u → token, kumulatif), advantage trl (ddof 1, ε 1e−4) / pop / none */
  SIM.grpo = ({ answers = [3, 7, 7, 8, 9, 7], G = 8, lr = 0.5, seed = 24, adv = 'trl', V = 10 } = {}) => {
    const r = SIM.rng(seed), theta = answers.map(() => new Array(V).fill(0)), Q = { theta, answers, steps: 0, noSignal: 0, groups: 0 };
    Q.accuracy = () => answers.reduce((a, ans, q) => a + softmax(theta[q])[ans], 0) / answers.length;
    Q.step = () => {
      const groups = [];
      answers.forEach((ans, q) => {
        const pi = softmax(theta[q]), outs = [], rs = [];
        for (let i = 0; i < G; i++) { const o = pickCum(pi, r.uniform()); outs.push(o); rs.push(o === ans ? 1 : 0); }
        const A = SIM.grpo.advantage(rs, adv), flat = rs.every((v) => v === rs[0]); if (flat) Q.noSignal++; Q.groups++;
        const grad = new Array(V).fill(0);
        if (!flat) for (let i = 0; i < G; i++) for (let k = 0; k < V; k++) grad[k] += (A[i] * ((k === outs[i] ? 1 : 0) - pi[k])) / G;
        for (let k = 0; k < V; k++) theta[q][k] += lr * grad[k];
        groups.push({ q, outs, r: rs, A: flat ? A.map(() => 0) : A, grad });
      });
      Q.steps++; return { step: Q.steps, groups, accuracy: Q.accuracy() };
    };
    Q.run = (n) => { let e; for (let i = 0; i < n; i++) e = Q.step(); return e; };
    return Q;
  };
  /** advantage kelompok: 'trl' = (r − mean)/(std_ddof1 + 1e−4); 'pop' = (r − mean)/std_pop; 'none' = r − mean; kelompok seragam → 0 */
  SIM.grpo.advantage = (rs, mode = 'trl') => {
    const n = rs.length, m = rs.reduce((a, b) => a + b, 0) / n, ss = rs.reduce((a, v) => a + (v - m) ** 2, 0);
    if (mode === 'none') return rs.map((v) => v - m);
    if (mode === 'pop') { const sd = sqrt(ss / n); return rs.map((v) => (sd > 0 ? (v - m) / sd : 0)); }
    const sd = n > 1 ? sqrt(ss / (n - 1)) : 0; return rs.map((v) => (v - m) / (sd + 1e-4));
  };
})();
