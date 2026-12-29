/* ==========================================================================
   VEC — vektor, embedding, dan pencarian (classic script → window.VEC)
   Kursus Generative AI Engineering. Diuji: tools/lib-tests/vec_check.cjs (R07, R28, R35, sklearn).

   const T = VEC.unpack(VAI.assets['wordvec-en']); VEC.knn(T, 'king', 10, 'cos', {exclude: [T.id('king')]})
   VEC.analogy(T, 'man', 'king', 'woman', {method: 'add'})        // a : b :: c : ?  (b − a + c)
   const p = VEC.pca(X, 2); p.scores · p.evr · p.project(x)
   const t = VEC.tsne(X, {perplexity: 30}); t.step(10); t.Y
   const km = VEC.kmeans(X, 4, {iters: 20}); VEC.rvq(X, 4, 3)
   const ix = VEC.hnsw.build(X, {M: 4, efConstruction: 32}); ix.search(q, {k: 5, ef: 16}) → {ids, visited, trace}
   const pq = VEC.pq.train(X, {m: 8, K: 16}); VEC.pq.encode(pq, X)
   const w2v = VEC.sgns(TXT.mini.corpus(2000, 1), {vocab: TXT.mini.VOCAB}); w2v.step() / w2v.run(500)
   Matriks = {data, n, d} baris-utama; array of array juga diterima.
   ========================================================================== */
(function () {
  'use strict';
  const VEC = (window.VEC = {});
  const { sqrt, log, exp, floor, max, min, abs, PI } = Math;

  /** mulberry32 + Box–Muller dengan spare; identik IMG.rng dan project/llm_mini/rng.py */
  VEC.rng = (seed) => {
    let s = (seed >>> 0) || 0x9e3779b9, spare = null;
    const uniform = () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const normal = () => { if (spare !== null) { const v = spare; spare = null; return v; } let u = 0; while (u === 0) u = uniform(); const v = uniform(), r = sqrt(-2 * log(u)); spare = r * Math.sin(2 * PI * v); return r * Math.cos(2 * PI * v); };
    return { uniform, normal, int: (a, b) => a + floor(uniform() * (b - a + 1)) };
  };

  /* ---------- vektor & matriks ---------- */
  const mat = (X, d) => {
    if (X && X.data && X.n !== undefined) return X;
    if (ArrayBuffer.isView(X) && d) return { data: X, n: X.length / d, d };
    const n = X.length, dd = n ? X[0].length : 0, data = new Float64Array(n * dd);
    for (let i = 0; i < n; i++) for (let j = 0; j < dd; j++) data[i * dd + j] = X[i][j];
    return { data, n, d: dd };
  };
  const row = (M, i) => M.data.subarray(i * M.d, (i + 1) * M.d);
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const d2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const t = a[i] - b[i]; s += t * t; } return s; };
  VEC.mat = mat; VEC.row = row; VEC.dot = dot; VEC.dist2 = d2;
  VEC.toArrays = (X) => { const M = mat(X); return Array.from({ length: M.n }, (_, i) => Array.from(row(M, i))); };
  VEC.norm = (a) => sqrt(dot(a, a));
  VEC.dist = (a, b) => sqrt(d2(a, b));
  VEC.cos = (a, b) => { const na = sqrt(dot(a, a)), nb = sqrt(dot(b, b)); return na && nb ? dot(a, b) / (na * nb) : 0; };
  VEC.normalize = (a) => { const n = sqrt(dot(a, a)) || 1, o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] / n; return o; };
  VEC.normalizeRows = (X) => { const M = mat(X), o = new Float64Array(M.n * M.d); for (let i = 0; i < M.n; i++) { const r = row(M, i), nr = sqrt(dot(r, r)) || 1; for (let j = 0; j < M.d; j++) o[i * M.d + j] = r[j] / nr; } return { data: o, n: M.n, d: M.d }; };
  /** kombinasi linear Σ c_i · v_i (mis. b − a + c: VEC.lin([1, -1, 1], [B, A, C])) */
  VEC.lin = (coefs, vecs) => { const o = new Float64Array(vecs[0].length); coefs.forEach((c, k) => { const v = vecs[k]; for (let i = 0; i < o.length; i++) o[i] += c * v[i]; }); return o; };

  /* ---------- aset vektor terkuantisasi ---------- */
  const b64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(i); return u; };
  /**
   * VEC.unpack(aset) — format 'vec-int8-v1' (AUTHORING-GUIDE §7):
   * {n, d, q: base64 Int8Array n·d (baris demi baris), scale: number[] | base64 Float32Array n, scaleDiv = 1, words?: string[] | 'w1\nw2…',
   *  cat?: {kategori: [indeks…]} | string[] per baris, meta?}. Dekuantisasi x = q·scale/scaleDiv (resep R07: scaleDiv 1; korpus R28: 127).
   * → {n, d, words, index, X (Float32Array), E (Float32Array baris satuan), mat, emat, catOf, cats, meta, id(w), find(w) (tanpa beda huruf besar), vec(w|i), unit(w|i)}
   */
  VEC.unpack = (a) => {
    if (!a) throw new Error('VEC.unpack: aset tidak ada (muat skrip asetnya dulu)');
    const qb = typeof a.q === 'string' ? b64(a.q) : a.q, q = new Int8Array(qb.buffer, qb.byteOffset, qb.length);
    const words = typeof a.words === 'string' ? a.words.split('\n') : a.words || null;
    const n = a.n || (words ? words.length : 0), d = a.d || q.length / n;
    if (n * d !== q.length) throw new Error(`VEC.unpack: ukuran q ${q.length} ≠ n·d = ${n}·${d}`);
    let scale = a.scale;
    if (typeof scale === 'string') { const u = b64(scale); scale = new Float32Array(u.buffer, 0, u.length >> 2); }
    const div = a.scaleDiv || 1, X = new Float32Array(n * d), E = new Float32Array(n * d);
    for (let i = 0; i < n; i++) {
      const s = Math.fround(scale[i] / div); let nn = 0;
      for (let j = 0; j < d; j++) { const v = Math.fround(q[i * d + j] * s); X[i * d + j] = v; nn += v * v; }
      nn = sqrt(nn) || 1; for (let j = 0; j < d; j++) E[i * d + j] = X[i * d + j] / nn;
    }
    const index = new Map(), lower = new Map();
    (words || []).forEach((w, i) => { if (!index.has(w)) index.set(w, i); const k = w.toLowerCase(); if (!lower.has(k)) lower.set(k, []); lower.get(k).push(i); });
    const catOf = new Array(n).fill(null);
    if (Array.isArray(a.cat)) a.cat.forEach((c, i) => { catOf[i] = c || null; });
    else if (a.cat) for (const [c, ids] of Object.entries(a.cat)) for (const i of ids) if (catOf[i] === null) catOf[i] = c;
    const T = { n, d, words: words || Array.from({ length: n }, (_, i) => String(i)), index, q, scale, X, E, mat: { data: X, n, d }, emat: { data: E, n, d }, catOf, cats: a.cat && !Array.isArray(a.cat) ? Object.keys(a.cat) : Array.from(new Set(catOf.filter(Boolean))), meta: a.meta || {} };
    T.id = (w) => (typeof w === 'number' ? w : index.has(w) ? index.get(w) : -1);
    T.find = (w) => lower.get(String(w).toLowerCase()) || [];
    T.vec = (w) => row(T.mat, T.id(w));
    T.unit = (w) => row(T.emat, T.id(w));
    return T;
  };

  /* ---------- tetangga terdekat & analogi ---------- */
  const tableOf = (T, metric) => (T && T.E && T.emat ? { M: metric === 'cos' ? T.emat : T.mat, unit: metric === 'cos', T } : { M: mat(T), unit: false, T: null });
  const qVec = (tb, q) => (typeof q === 'string' || (typeof q === 'number' && tb.T) ? row(tb.M, tb.T ? tb.T.id(q) : q) : typeof q === 'number' ? row(tb.M, q) : q);
  /**
   * VEC.knn(tabel, q, k = 10, metric = 'cos'|'dot'|'l2', {exclude: [indeks…]}) → [{i, s, word?}]
   * q: vektor, indeks baris, atau kata (tabel dari unpack). cos/dot urut skor menurun; l2: s = jarak Euclid, urut menaik. Seri → indeks kecil.
   */
  VEC.knn = (T, q, k = 10, metric = 'cos', { exclude = [] } = {}) => {
    const tb = tableOf(T, metric), M = tb.M, qv = qVec(tb, q), ex = new Set(exclude), qn = metric === 'cos' ? sqrt(dot(qv, qv)) || 1 : 1, out = [];
    for (let i = 0; i < M.n; i++) {
      if (ex.has(i)) continue;
      const r = row(M, i);
      const s = metric === 'l2' ? sqrt(d2(r, qv)) : metric === 'dot' ? dot(r, qv) : dot(r, qv) / ((tb.unit ? 1 : sqrt(dot(r, r)) || 1) * qn);
      out.push({ i, s });
    }
    out.sort(metric === 'l2' ? (a, b) => a.s - b.s || a.i - b.i : (a, b) => b.s - a.s || a.i - b.i);
    const top = out.slice(0, k);
    if (tb.T) top.forEach((o) => { o.word = tb.T.words[o.i]; });
    return top;
  };
  /**
   * VEC.analogy(tabel, a, b, c, {method: 'add'|'mul', k = 10, exclude = true}) — konvensi "a : b :: c : ?" → target b − a + c
   * (gensim most_similar(positive=[b, c], negative=[a])). 'add' = 3CosAdd: cos(E[w], normalize(E[b] − E[a] + E[c])).
   * 'mul' = 3CosMul (Levy & Goldberg 2014): ((cos(w,b)+1)/2)·((cos(w,c)+1)/2) / ((cos(w,a)+1)/2 + 0,001). → [{i, s, word?}]
   */
  VEC.analogy = (T, a, b, c, { method = 'add', k = 10, exclude = true } = {}) => {
    const tb = tableOf(T, 'cos'), U = tb.unit ? tb.M : VEC.normalizeRows(tb.M);
    const id = (x) => (typeof x === 'number' ? x : tb.T ? tb.T.id(x) : -1), ia = id(a), ib = id(b), ic = id(c);
    if (ia < 0 || ib < 0 || ic < 0) throw new Error('VEC.analogy: kata tidak ada di tabel');
    const A = row(U, ia), B = row(U, ib), C = row(U, ic), ex = exclude ? new Set([ia, ib, ic]) : new Set(), out = [];
    const t = VEC.normalize(VEC.lin([1, -1, 1], [B, A, C]));
    for (let i = 0; i < U.n; i++) {
      if (ex.has(i)) continue;
      const r = row(U, i);
      out.push({ i, s: method === 'mul' ? (((dot(r, B) + 1) / 2) * ((dot(r, C) + 1) / 2)) / ((dot(r, A) + 1) / 2 + 0.001) : dot(r, t) });
    }
    out.sort((x, y) => y.s - x.s || x.i - y.i);
    const top = out.slice(0, k);
    if (tb.T) top.forEach((o) => { o.word = tb.T.words[o.i]; });
    return top;
  };

  /* ---------- eigen & PCA ---------- */
  /** VEC.eigSym(A Float64Array n·n simetris, n) → {values (menurun), vectors: Float64Array[] } — Jacobi siklik (cocok sampai ±400) */
  const eigSym = (A0, n) => {
    const a = Float64Array.from(A0), V = new Float64Array(n * n);
    for (let i = 0; i < n; i++) V[i * n + i] = 1;
    let scale = 0; for (let i = 0; i < n * n; i++) scale += a[i] * a[i];
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
      if (off <= 1e-30 * scale) break;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q]; if (apq === 0) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq), t = (th >= 0 ? 1 : -1) / (abs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k * n + p], vkq = V[k * n + q]; V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq; }
      }
    }
    const ord = Array.from({ length: n }, (_, i) => i).sort((x, y) => a[y * n + y] - a[x * n + x]);
    return { values: ord.map((i) => a[i * n + i]), vectors: ord.map((i) => { const v = new Float64Array(n); for (let k = 0; k < n; k++) v[k] = V[k * n + i]; return v; }) };
  };
  /** k eigen teratas: Jacobi penuh sampai n = 400, lebih besar → iterasi subruang + Rayleigh–Ritz */
  const topEigs = (A, n, k) => {
    if (n <= 400) { const e = eigSym(A, n); return { values: e.values.slice(0, k), vectors: e.vectors.slice(0, k) }; }
    const p = min(n, k + 8), r = VEC.rng(12345); let Q = Array.from({ length: p }, () => Float64Array.from({ length: n }, () => r.normal()));
    const mul = (v) => { const o = new Float64Array(n); for (let i = 0; i < n; i++) { let s = 0; const off = i * n; for (let j = 0; j < n; j++) s += A[off + j] * v[j]; o[i] = s; } return o; };
    const orth = (B) => { for (let i = 0; i < B.length; i++) { for (let j = 0; j < i; j++) { const c = dot(B[i], B[j]); for (let t = 0; t < n; t++) B[i][t] -= c * B[j][t]; } const nr = sqrt(dot(B[i], B[i])) || 1; for (let t = 0; t < n; t++) B[i][t] /= nr; } return B; };
    Q = orth(Q);
    for (let it = 0; it < 80; it++) Q = orth(Q.map(mul));
    const AQ = Q.map(mul), Tm = new Float64Array(p * p);
    for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) Tm[i * p + j] = dot(Q[i], AQ[j]);
    const e = eigSym(Tm, p);
    return { values: e.values.slice(0, k), vectors: e.vectors.slice(0, k).map((w) => { const v = new Float64Array(n); for (let i = 0; i < p; i++) for (let t = 0; t < n; t++) v[t] += w[i] * Q[i][t]; return v; }) };
  };
  VEC.eigSym = eigSym;
  /**
   * VEC.pca(X, k = 2, {center = true}) → {k, n, d, mean, components (k × Float64Array d), var (eigen kovarians, pembagi n − 1), evr, S (nilai singular),
   *   scores (matriks n × k), project(x), transform(X)}. Tanda: entri |terbesar| tiap komponen positif (sklearn 1.10 dan resep R07).
   * Jalur: d ≤ n → kovarians d × d; n < d → matriks Gram n × n (R28: 300 × 768 lewat Gram 300 × 300).
   */
  VEC.pca = (X, k = 2, { center = true } = {}) => {
    const M = mat(X), { n, d } = M, mean = new Float64Array(d), Xc = new Float64Array(n * d);
    k = min(k, n, d);
    if (center) { for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += M.data[i * d + j]; for (let j = 0; j < d; j++) mean[j] /= n; }
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) Xc[i * d + j] = M.data[i * d + j] - mean[j];
    const dn = max(n - 1, 1); let total = 0; for (let i = 0; i < Xc.length; i++) total += Xc[i] * Xc[i]; total /= dn;
    let comps, vals;
    if (d <= n) {
      const C = new Float64Array(d * d);
      for (let i = 0; i < n; i++) { const o = i * d; for (let a = 0; a < d; a++) { const xa = Xc[o + a]; if (xa === 0) continue; for (let b = a; b < d; b++) C[a * d + b] += xa * Xc[o + b]; } }
      for (let a = 0; a < d; a++) for (let b = a; b < d; b++) { C[a * d + b] /= dn; C[b * d + a] = C[a * d + b]; }
      const e = topEigs(C, d, k); comps = e.vectors; vals = e.values;
    } else {
      const Gm = new Float64Array(n * n), R = (i) => Xc.subarray(i * d, (i + 1) * d);
      for (let i = 0; i < n; i++) for (let j = i; j < n; j++) { const v = dot(R(i), R(j)); Gm[i * n + j] = v; Gm[j * n + i] = v; }
      const e = topEigs(Gm, n, k);
      vals = e.values.map((l) => max(l, 0) / dn);
      comps = e.vectors.map((u, t) => { const v = new Float64Array(d), l = e.values[t]; if (l <= 1e-12 * (e.values[0] || 1)) return v; for (let i = 0; i < n; i++) { const ui = u[i]; if (ui === 0) continue; const o = i * d; for (let j = 0; j < d; j++) v[j] += ui * Xc[o + j]; } const nr = sqrt(dot(v, v)) || 1; for (let j = 0; j < d; j++) v[j] /= nr; return v; });
    }
    for (const v of comps) { let bi = 0; for (let j = 1; j < d; j++) if (abs(v[j]) > abs(v[bi])) bi = j; if (v[bi] < 0) for (let j = 0; j < d; j++) v[j] = -v[j]; }
    const scores = new Float64Array(n * k);
    for (let i = 0; i < n; i++) { const r = Xc.subarray(i * d, (i + 1) * d); for (let t = 0; t < k; t++) scores[i * k + t] = dot(r, comps[t]); }
    const project = (x) => comps.map((v) => { let s = 0; for (let j = 0; j < d; j++) s += (x[j] - mean[j]) * v[j]; return s; });
    return { k, n, d, mean, components: comps, var: vals, evr: vals.map((v) => (total > 0 ? v / total : 0)), S: vals.map((v) => sqrt(max(v, 0) * dn)), totalVar: total, scores: { data: scores, n, d: k }, project, transform: (Y) => mat(VEC.toArrays(Y).map(project)) };
  };

  /* ---------- t-SNE eksak dan metrik proyeksi ---------- */
  /**
   * VEC.tsne(X, {perplexity = 30, iters = 1000, metric = 'l2'|'cos', seed = 0, init = 'pca'|'random', lr = 'auto', exaggeration = 12, exagIters = 250})
   * t-SNE eksak gaya sklearn (≤ ±500 titik): P lewat pencarian biner perplexity (entropi ln perplexity, toleransi 1e-5), P_ij = (p_j|i + p_i|j)/Σ,
   * learning rate auto = max(N/12/4, 50), momentum 0,5 → 0,8 sesudah exagIters, gain delta-bar-delta (min 0,01), init PCA diskalakan std 1e-4.
   * Jarak masukan: l2 = Euclid kuadrat (seperti sklearn), cos = 1 − cosine. → {Y, n, iter, step(m = 1), run(), kl()}
   */
  VEC.tsne = (X, o = {}) => {
    const M = mat(X), n = M.n, metric = o.metric || 'l2', iters = o.iters || 1000, EX = o.exaggeration || 12, exagIters = o.exagIters == null ? 250 : o.exagIters;
    const perp = min(o.perplexity || 30, max(1, n - 1)), lr = o.lr && o.lr !== 'auto' ? o.lr : max(n / EX / 4, 50), EPS = 2.220446049250313e-16;
    const D = new Float64Array(n * n), U = metric === 'cos' ? VEC.normalizeRows(M) : M;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const v = metric === 'cos' ? max(0, 1 - dot(row(U, i), row(U, j))) : d2(row(M, i), row(M, j)); D[i * n + j] = v; D[j * n + i] = v; }
    const Pc = new Float64Array(n * n), target = log(perp);
    for (let i = 0; i < n; i++) {
      let beta = 1, lo = -Infinity, hi = Infinity, dmin = Infinity;
      for (let j = 0; j < n; j++) if (j !== i && D[i * n + j] < dmin) dmin = D[i * n + j];
      for (let it = 0; it < 100; it++) {
        let sum = 0; for (let j = 0; j < n; j++) { const p = j === i ? 0 : exp(-(D[i * n + j] - dmin) * beta); Pc[i * n + j] = p; sum += p; }
        if (sum === 0) sum = EPS;
        let sdp = 0; for (let j = 0; j < n; j++) { Pc[i * n + j] /= sum; sdp += (D[i * n + j] - dmin) * Pc[i * n + j]; }
        const diff = log(sum) + beta * sdp - target;
        if (abs(diff) <= 1e-5) break;
        if (diff > 0) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; } else { hi = beta; beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2; }
      }
    }
    const P = new Float64Array(n * n); let sP = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) { P[i * n + j] = Pc[i * n + j] + Pc[j * n + i]; sP += P[i * n + j]; }
    sP = max(sP / 2, EPS); // Σ atas pasangan (segitiga atas), seperti squareform sklearn
    for (let i = 0; i < n * n; i++) P[i] = max(P[i] / sP / 2, EPS);
    const Y = new Float64Array(n * 2), upd = new Float64Array(n * 2), gains = new Float64Array(n * 2).fill(1), grad = new Float64Array(n * 2), Wq = new Float64Array(n * n);
    if ((o.init || 'pca') === 'pca' && n > 2) { const p = VEC.pca(M, 2), sc = p.scores.data; let m0 = 0, v0 = 0; for (let i = 0; i < n; i++) m0 += sc[i * 2] / n; for (let i = 0; i < n; i++) v0 += (sc[i * 2] - m0) ** 2 / n; const sd = sqrt(v0) || 1; for (let i = 0; i < n * 2; i++) Y[i] = (sc[i] / sd) * 1e-4; }
    else { const r = VEC.rng(o.seed || 0); for (let i = 0; i < n * 2; i++) Y[i] = 1e-4 * r.normal(); }
    const T = { Y, n, iter: 0, lr };
    const qStep = () => { let S = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const dx = Y[i * 2] - Y[j * 2], dy = Y[i * 2 + 1] - Y[j * 2 + 1], w = 1 / (1 + dx * dx + dy * dy); Wq[i * n + j] = w; Wq[j * n + i] = w; S += 2 * w; } return S; };
    T.step = (m = 1) => {
      for (let s = 0; s < m; s++) {
        const ex = T.iter < exagIters ? EX : 1, mom = T.iter < exagIters ? 0.5 : 0.8, S = qStep();
        grad.fill(0);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { if (i === j) continue; const w = Wq[i * n + j], q = max(w / S, EPS), f = 4 * (ex * P[i * n + j] - q) * w; grad[i * 2] += f * (Y[i * 2] - Y[j * 2]); grad[i * 2 + 1] += f * (Y[i * 2 + 1] - Y[j * 2 + 1]); }
        for (let i = 0; i < n * 2; i++) { gains[i] = upd[i] * grad[i] < 0 ? gains[i] + 0.2 : gains[i] * 0.8; if (gains[i] < 0.01) gains[i] = 0.01; upd[i] = mom * upd[i] - lr * gains[i] * grad[i]; Y[i] += upd[i]; }
        T.iter++;
      }
      return T;
    };
    T.run = () => T.step(max(0, iters - T.iter));
    T.kl = () => { const S = qStep(); let kl = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) kl += P[i * n + j] * log(P[i * n + j] / max(Wq[i * n + j] / S, EPS)); return kl; };
    return T;
  };
  /** trustworthiness (definisi sklearn.manifold.trustworthiness, Euclid): 1 − 2/(n·k·(2n − 3k − 1)) Σ_i Σ_{j ∈ U_i} (r(i, j) − k) */
  VEC.trustworthiness = (X, Y, k = 5) => {
    const A = mat(X), B = mat(Y), n = A.n; let t = 0;
    for (let i = 0; i < n; i++) {
      const ra = [], rb = [];
      for (let j = 0; j < n; j++) if (j !== i) { ra.push({ j, s: d2(row(A, i), row(A, j)) }); rb.push({ j, s: d2(row(B, i), row(B, j)) }); }
      ra.sort((a, b) => a.s - b.s || a.j - b.j); rb.sort((a, b) => a.s - b.s || a.j - b.j);
      const rank = new Int32Array(n); ra.forEach((e, r) => { rank[e.j] = r + 1; });
      for (let q = 0; q < k; q++) { const r = rank[rb[q].j] - k; if (r > 0) t += r; }
    }
    return 1 - (t * 2) / (n * k * (2 * n - 3 * k - 1));
  };
  /** kemurnian kNN: rata-rata fraksi k tetangga (Euclid, tanpa diri sendiri) yang labelnya sama */
  VEC.purity = (Y, labels, k = 5) => {
    const B = mat(Y), n = B.n; let s = 0;
    for (let i = 0; i < n; i++) { const r = []; for (let j = 0; j < n; j++) if (j !== i) r.push({ j, d: d2(row(B, i), row(B, j)) }); r.sort((a, b) => a.d - b.d || a.j - b.j); for (let q = 0; q < k; q++) if (labels[r[q].j] === labels[i]) s++; }
    return s / (n * k);
  };

  /* ---------- k-means, RVQ, PQ ---------- */
  /**
   * VEC.kmeans(X, k, {iters = 20, init = 'spread'|'kmeans++'|matriks, seed = 0}) — Lloyd deterministik (R35 §7.2, R28 §7.4):
   * 'spread' = X[floor(j·N/k)]; tiap iterasi: tetapkan argmin jarak kuadrat ('<' ketat, seri → j terkecil), lalu centroid = rata-rata anggota
   * (dijumlah urut indeks; klaster kosong tetap). Iterasi tetap. idx = penugasan iterasi terakhir (sebelum update terakhir), seperti acuan R35.
   * → {C (matriks k × d), idx (Int32Array), inertia, history (inertia per iterasi), assign(X) → Int32Array dengan centroid akhir}
   */
  VEC.kmeans = (X, k, { iters = 20, init = 'spread', seed = 0 } = {}) => {
    const M = mat(X), { n, d } = M, C = new Float64Array(k * d), idx = new Int32Array(n), history = [];
    if (init === 'spread') for (let j = 0; j < k; j++) C.set(row(M, floor((j * n) / k)), j * d);
    else if (init === 'kmeans++') {
      const r = VEC.rng(seed), dm = new Float64Array(n).fill(Infinity);
      C.set(row(M, floor(r.uniform() * n)), 0);
      for (let j = 1; j < k; j++) { let S = 0; for (let i = 0; i < n; i++) { dm[i] = min(dm[i], d2(row(M, i), C.subarray((j - 1) * d, j * d))); S += dm[i]; } let u = r.uniform() * S, pick = n - 1; for (let i = 0; i < n; i++) { u -= dm[i]; if (u < 0) { pick = i; break; } } C.set(row(M, pick), j * d); }
    } else C.set(mat(init).data.subarray(0, k * d));
    const nearest = (x) => { let best = Infinity, bj = 0; for (let j = 0; j < k; j++) { let s = 0; const o = j * d; for (let t = 0; t < d; t++) { const v = x[t] - C[o + t]; s += v * v; } if (s < best) { best = s; bj = j; } } return [bj, best]; };
    for (let it = 0; it < iters; it++) {
      let inertia = 0;
      for (let i = 0; i < n; i++) { const [j, s] = nearest(row(M, i)); idx[i] = j; inertia += s; }
      history.push(inertia);
      const sum = new Float64Array(k * d), cnt = new Int32Array(k);
      for (let i = 0; i < n; i++) { const j = idx[i], o = i * d; cnt[j]++; for (let t = 0; t < d; t++) sum[j * d + t] += M.data[o + t]; }
      for (let j = 0; j < k; j++) if (cnt[j] > 0) for (let t = 0; t < d; t++) C[j * d + t] = sum[j * d + t] / cnt[j];
    }
    const assign = (Y) => { const B = mat(Y), out = new Int32Array(B.n); for (let i = 0; i < B.n; i++) out[i] = nearest(row(B, i))[0]; return out; };
    let inertia = 0; for (let i = 0; i < n; i++) inertia += d2(row(M, i), C.subarray(idx[i] * d, idx[i] * d + d));
    return { C: { data: C, n: k, d }, idx, inertia, history, assign, counts: Array.from({ length: k }, (_, j) => idx.filter((v) => v === j).length) };
  };
  /** VEC.rvq(X, k, tahap, {iters = 20}) — R35: R = X; tiap tahap kmeans(R, k), R = R − C[idx]; mse = rata-rata ‖R‖² → {stages: [{C, idx, mse}], mse0, recon} */
  VEC.rvq = (X, k, stages, { iters = 20 } = {}) => {
    const M = mat(X), { n, d } = M, R = Float64Array.from(M.data), msq = () => { let s = 0; for (let i = 0; i < n * d; i++) s += R[i] * R[i]; return s / n; }, out = { mse0: msq(), stages: [] };
    for (let s = 0; s < stages; s++) {
      const km = VEC.kmeans({ data: R.slice(), n, d }, k, { iters });
      for (let i = 0; i < n; i++) for (let t = 0; t < d; t++) R[i * d + t] -= km.C.data[km.idx[i] * d + t];
      out.stages.push({ C: km.C, idx: km.idx, mse: msq() });
    }
    out.residual = { data: R, n, d };
    out.recon = { data: M.data.map((v, i) => v - R[i]), n, d };
    return out;
  };
  /** Product Quantization (R28 §7.4): subruang j = dimensi j·d/m … ; codebook per subruang dengan VEC.kmeans 'spread' 25 iterasi; kode = centroid terdekat dengan codebook akhir */
  VEC.pq = {
    train(X, { m = 8, K = 16, iters = 25 } = {}) {
      const M = mat(X), dsub = M.d / m;
      if (!Number.isInteger(dsub)) throw new Error(`VEC.pq: m = ${m} tidak membagi d = ${M.d}`);
      const books = [];
      for (let j = 0; j < m; j++) { const sub = new Float64Array(M.n * dsub); for (let i = 0; i < M.n; i++) for (let t = 0; t < dsub; t++) sub[i * dsub + t] = M.data[i * M.d + j * dsub + t]; books.push(VEC.kmeans({ data: sub, n: M.n, d: dsub }, K, { iters }).C.data); }
      return { m, K, d: M.d, dsub, codebooks: books, bytesPerVector: (m * Math.log2(K)) / 8 };
    },
    encode(pq, X) {
      const M = mat(X), { m, K, dsub } = pq, codes = new Uint16Array(M.n * m);
      for (let i = 0; i < M.n; i++) for (let j = 0; j < m; j++) { const cb = pq.codebooks[j], o = i * M.d + j * dsub; let best = Infinity, bc = 0; for (let c = 0; c < K; c++) { let s = 0; for (let t = 0; t < dsub; t++) { const v = M.data[o + t] - cb[c * dsub + t]; s += v * v; } if (s < best) { best = s; bc = c; } } codes[i * m + j] = bc; }
      return codes;
    },
    decode(pq, codes) { const { m, dsub, d } = pq, n = codes.length / m, out = new Float64Array(n * d); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out.set(pq.codebooks[j].subarray(codes[i * m + j] * dsub, (codes[i * m + j] + 1) * dsub), i * d + j * dsub); return { data: out, n, d }; },
    /** tabel ADC: T[j·K + c] = q_j · centroid_{j,c} */
    table(pq, q) { const { m, K, dsub } = pq, T = new Float64Array(m * K); for (let j = 0; j < m; j++) for (let c = 0; c < K; c++) { let s = 0; for (let t = 0; t < dsub; t++) s += q[j * dsub + t] * pq.codebooks[j][c * dsub + t]; T[j * K + c] = s; } return T; },
    /** top-k skor ADC Σ_j T[j][kode_j] (urut menurun, seri → indeks kecil) */
    search(pq, codes, q, k = 10) { const T = VEC.pq.table(pq, q), { m, K } = pq, n = codes.length / m, out = []; for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < m; j++) s += T[j * K + codes[i * m + j]]; out.push({ i, s }); } return out.sort((a, b) => b.s - a.s || a.i - b.i).slice(0, k); },
    /** galat rekonstruksi rata-rata ‖x − x̂‖² */
    error(pq, X, codes) { const M = mat(X), R = VEC.pq.decode(pq, codes); let s = 0; for (let i = 0; i < M.n * M.d; i++) { const v = M.data[i] - R.data[i]; s += v * v; } return s / M.n; },
  };

  /* ---------- HNSW (R28 §7.3; paper Alg. 1, 2, 4, 5; acuan hnsw_kontrastif.py) ---------- */
  class Heap {
    constructor(above) { this.a = []; this.above = above; }
    get size() { return this.a.length; }
    peek() { return this.a[0]; }
    push(x) { const a = this.a; a.push(x); let i = a.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (!this.above(a[i], a[p])) break; [a[i], a[p]] = [a[p], a[i]]; i = p; } }
    pop() { const a = this.a, top = a[0], last = a.pop(); if (a.length) { a[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < a.length && this.above(a[l], a[m])) m = l; if (r < a.length && this.above(a[r], a[m])) m = r; if (m === i) break; [a[i], a[m]] = [a[m], a[i]]; i = m; } } return top; }
  }
  const nearer = (x, y) => x.d < y.d || (x.d === y.d && x.id < y.id), farther = (x, y) => x.d > y.d || (x.d === y.d && x.id > y.id);
  VEC.hnsw = {
    /**
     * VEC.hnsw.build(X, {M = 4, efConstruction = 32, seed = 7, select = 'heuristic'|'simple'}) → indeks
     * Jarak Euclid kuadrat; lapis ℓ = floor(−ln(1 − u)·m_L), m_L = 1/ln M, satu uniform() per sisip; Mmax = 2M di lapis 0, M di atas;
     * seleksi heuristik = Alg. 4 tanpa extendCandidates/keepPruned (terima e bila d(e, r) ≥ d(e, basis) untuk semua r terpilih).
     * indeks: {level, nb (nb[i][lc] = tetangga), ep, L, insert(x), search(q, {k = 5, ef = 16}) → {ids, dists, visited, trace: [[lc, [simpul dikeluarkan…]], …]}}
     */
    build(X, { M = 4, efConstruction = 32, seed = 7, select = 'heuristic' } = {}) {
      const P = [], level = [], nb = [], rng = VEC.rng(seed), mL = 1 / log(M), M0 = 2 * M, simple = select === 'simple' || select === 'sederhana';
      const ix = { M, efConstruction, level, nb, points: P, ep: null, L: -1, visited: 0 };
      const searchLayer = (q, eps, ef, lc, trace) => {
        const vis = new Set(eps), C = new Heap(nearer), W = new Heap(farther);
        for (const e of eps) { const de = d2(q, P[e]); C.push({ d: de, id: e }); W.push({ d: de, id: e }); }
        while (C.size) {
          const c = C.pop(); if (trace) trace.push(c.id);
          if (c.d > W.peek().d) break;
          for (const e of nb[c.id][lc]) { if (vis.has(e)) continue; vis.add(e); const de = d2(q, P[e]); if (W.size < ef || de < W.peek().d) { C.push({ d: de, id: e }); W.push({ d: de, id: e }); if (W.size > ef) W.pop(); } }
        }
        ix.visited += vis.size;
        return W.a.slice().sort((x, y) => x.d - y.d || x.id - y.id);
      };
      const choose = (cand, m) => { if (simple) return cand.slice(0, m).map((c) => c.id); const out = []; for (const c of cand) { if (out.length >= m) break; if (out.every((r) => d2(P[c.id], P[r]) >= c.d)) out.push(c.id); } return out; };
      ix.insert = (x) => {
        const i = P.length; P.push(x);
        const u = rng.uniform(), l = floor(-log(1 - u) * mL);
        level.push(l); nb.push(Array.from({ length: l + 1 }, () => []));
        if (ix.ep === null) { ix.ep = i; ix.L = l; return i; }
        ix.visited = 0; let eps = [ix.ep];
        for (let lc = ix.L; lc > l; lc--) eps = [searchLayer(x, eps, 1, lc)[0].id];
        for (let lc = min(ix.L, l); lc >= 0; lc--) {
          const W = searchLayer(x, eps, efConstruction, lc), nbrs = choose(W, M), mmax = lc === 0 ? M0 : M;
          nb[i][lc] = nbrs.slice();
          for (const e of nbrs) { nb[e][lc].push(i); if (nb[e][lc].length > mmax) { const xe = P[e]; nb[e][lc] = choose(nb[e][lc].map((t) => ({ d: d2(xe, P[t]), id: t })).sort((a, b) => a.d - b.d || a.id - b.id), mmax); } }
          eps = W.map((w) => w.id);
        }
        if (l > ix.L) { ix.ep = i; ix.L = l; }
        return i;
      };
      ix.search = (q, { k = 5, ef = 16 } = {}) => {
        ix.visited = 0; let eps = [ix.ep]; const trace = [];
        for (let lc = ix.L; lc > 0; lc--) { const t = [], W = searchLayer(q, eps, 1, lc, t); eps = [W[0].id]; trace.push([lc, t]); }
        const t = [], W = searchLayer(q, eps, max(ef, k), 0, t); trace.push([0, t]);
        return { ids: W.slice(0, k).map((w) => w.id), dists: W.slice(0, k).map((w) => w.d), visited: ix.visited, trace };
      };
      const Mx = mat(X); for (let i = 0; i < Mx.n; i++) ix.insert(Array.from(row(Mx, i)));
      return ix;
    },
    search: (ix, q, opts) => ix.search(q, opts),
    /** brute force: k indeks terdekat menurut (jarak kuadrat, indeks) */
    brute: (X, q, k = 5) => { const M = mat(X), o = []; for (let i = 0; i < M.n; i++) o.push({ i, d: d2(row(M, i), q) }); return o.sort((a, b) => a.d - b.d || a.i - b.i).slice(0, k).map((e) => e.i); },
  };

  /* ---------- word2vec SGNS mainan (R07 §7.4; port persis sgns_mini.py) ---------- */
  const sig = (z) => (z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z)));
  /**
   * VEC.sgns(kalimat, {dim = 2, window = 2, negatives = 5, lr0 = 0.05, epochs = 5, seed = 42, sample = 0, vocab, drop = ['.', '</s>', '<s>'], logEvery = 0.05})
   * vocab = daftar urutan kata (mis. TXT.mini.VOCAB; hanya kata yang muncul dipakai). Satu rng.uniform() per pilihan, urutan persis acuan R07.
   * → {vocab, V, U, counts, total, step() → {c, o, negs, loss, lr, progress} | null (satu pasangan), run(nPasangan), runAll(), curve, finished, purity(catOf, {k, metric})}
   */
  VEC.sgns = (sentences, o = {}) => {
    const dim = o.dim || 2, W = o.window || 2, K = o.negatives == null ? 5 : o.negatives, lr0 = o.lr0 || 0.05, epochs = o.epochs || 5, seed = o.seed == null ? 42 : o.seed, sample = o.sample || 0, logEvery = o.logEvery || 0.05;
    const drop = new Set(o.drop || ['.', '</s>', '<s>']), sents = sentences.map((s) => s.filter((t) => !drop.has(t)));
    const cnt = new Map(); for (const s of sents) for (const t of s) cnt.set(t, (cnt.get(t) || 0) + 1);
    const vocab = o.vocab ? o.vocab.filter((w) => cnt.has(w)) : Array.from(cnt.keys()), vid = new Map(vocab.map((w, i) => [w, i]));
    let total = 0; for (const v of cnt.values()) total += v;
    const r = VEC.rng(seed);
    const V = vocab.map(() => { const v = new Float64Array(dim); for (let t = 0; t < dim; t++) v[t] = (r.uniform() - 0.5) / dim; return v; });
    const U = vocab.map(() => new Float64Array(dim));
    const pw = vocab.map((w) => Math.pow(cnt.get(w), 0.75)); let Z = 0; for (const p of pw) Z += p;
    const cdf = []; let acc = 0; for (const p of pw) { acc += p / Z; cdf.push(acc); }
    const noise = () => { const u = r.uniform(); let lo = 0, hi = cdf.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (u < cdf[mid]) hi = mid; else lo = mid + 1; } return lo; };
    const keep = new Map(vocab.map((w) => { const f = cnt.get(w) / total; return [w, sample <= 0 ? 1 : min(1, ((sqrt(f / sample) + 1) * sample) / f)]; }));
    const nTotal = epochs * total, curve = [];
    let done = 0, Lacc = 0, Ln = 0, nextLog = logEvery, pairs = 0;
    const model = { vocab, V, U, counts: cnt, total, curve, finished: false, get pairs() { return pairs; }, get progress() { return done / nTotal; } };
    function* gen() {
      for (let ep = 0; ep < epochs; ep++) for (const s of sents) {
        const toks = []; for (const t of s) if (sample <= 0 || r.uniform() < keep.get(t)) toks.push(vid.get(t));
        for (let i = 0; i < toks.length; i++) {
          const c = toks[i], lr = lr0 * max(1e-4, 1 - done / nTotal); done++;
          const we = W - floor(r.uniform() * W);
          for (let j = max(0, i - we); j < min(toks.length, i + we + 1); j++) {
            if (j === i) continue;
            const ob = toks[j], vc = V[c], gv = new Float64Array(dim), uo = U[ob];
            let z = 0; for (let t = 0; t < dim; t++) z += uo[t] * vc[t];
            let s1 = sig(z), loss = -log(max(s1, 1e-300));
            const coef = s1 - 1;
            for (let t = 0; t < dim; t++) gv[t] += coef * uo[t];
            for (let t = 0; t < dim; t++) uo[t] -= lr * coef * vc[t];
            const negs = [];
            for (let kk = 0; kk < K; kk++) {
              const nn = noise(); if (nn === ob) continue;
              const un = U[nn]; z = 0; for (let t = 0; t < dim; t++) z += un[t] * vc[t];
              s1 = sig(z); loss += -log(max(1 - s1, 1e-300));
              for (let t = 0; t < dim; t++) gv[t] += s1 * un[t];
              for (let t = 0; t < dim; t++) un[t] -= lr * s1 * vc[t];
              negs.push(nn);
            }
            for (let t = 0; t < dim; t++) vc[t] -= lr * gv[t];
            Lacc += loss; Ln++; pairs++;
            yield { c, o: ob, center: vocab[c], context: vocab[ob], negs, loss, lr, progress: done / nTotal };
          }
          if (done / nTotal >= nextLog) { curve.push([done / nTotal, Lacc / max(1, Ln)]); Lacc = 0; Ln = 0; nextLog += logEvery; }
        }
      }
    }
    const it = gen();
    model.step = () => { const x = it.next(); if (x.done) { model.finished = true; return null; } return x.value; };
    model.run = (m) => { let last = null; for (let q = 0; q < m; q++) { const e = model.step(); if (!e) break; last = e; } return last; };
    model.runAll = () => { while (model.step()); return model; };
    model.vec = (w) => V[vid.get(w)];
    /** kemurnian kNN-k atas kata berkategori (acuan R07: cos/(‖a‖‖b‖ + 1e-12), seri → kata lebih besar dulu) */
    model.purity = (catOf, { k = 3, metric = 'cos' } = {}) => {
      const cat = typeof catOf === 'function' ? catOf : (w) => catOf[w], ws = vocab.filter((w) => cat(w));
      const cosf = (a, b) => dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)) + 1e-12);
      let pur = 0;
      for (const w of ws) {
        const sims = ws.filter((x) => x !== w).map((x) => ({ x, s: metric === 'cos' ? cosf(V[vid.get(w)], V[vid.get(x)]) : -sqrt(d2(V[vid.get(w)], V[vid.get(x)])) }));
        sims.sort((p, q) => q.s - p.s || (q.x > p.x ? 1 : q.x < p.x ? -1 : 0));
        for (let q = 0; q < k; q++) if (cat(sims[q].x) === cat(w)) pur++;
      }
      return pur / (k * ws.length);
    };
    return model;
  };
})();
