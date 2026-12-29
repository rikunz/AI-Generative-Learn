// Uji VEC (assets/js/lib/vec.js): R07 (PCA mainan, word2vec), R28 (HNSW, PQ korpus nyata), R35 (k-means/RVQ),
// paritas scikit-learn (PCA, trustworthiness) lewat vec_ref.py, dan uji sintetis knn/analogi/unpack/t-SNE.
// Jalankan dari akar proyek: node tools/lib-tests/vec_check.cjs
const fs = require('fs'), path = require('path'), { execFileSync } = require('child_process');
const G = require('./load.cjs')('txt', 'vec');
const { VEC, TXT } = G, ROOT = path.resolve(__dirname, '../..'), R = (p) => path.join(ROOT, p);
let fail = 0, nCheck = 0;
const ok = (cond, msg, extra) => { nCheck++; if (!cond) { fail++; console.log('  GAGAL:', msg, extra === undefined ? '' : JSON.stringify(extra).slice(0, 400)); } };
const near = (a, b, tol) => Math.abs(a - b) <= tol;
const eqArr = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const section = (name, fn) => { const t0 = Date.now(), f0 = fail; try { fn(); } catch (e) { fail++; console.log('  GAGAL (exception):', e.stack.split('\n').slice(0, 4).join(' | ')); } console.log(`${fail === f0 ? 'ok   ' : 'GAGAL'} ${name} (${Date.now() - t0} ms)`); };
const side = (f) => JSON.parse(fs.readFileSync(R('research/data/' + f), 'utf8'));
const r07 = side('R07-embedding-kata.json'), r28 = side('R28-embedding-vector-search.json'), r35 = side('R35-audio-omni.json');
const normals = (r, n, d) => Array.from({ length: n }, () => Array.from({ length: d }, () => r.normal()));
const absDot = (a, b) => Math.abs(a.reduce((s, v, i) => s + v * b[i], 0));
/** round(x, nd) Python: nilai biner eksak, seri ke genap (41,65 → 41,6 karena 41,6499…; 72,25 → 72,2) */
const pyRound = (x, nd) => {
  const [ip, fp] = Math.abs(x).toFixed(40).split('.'), rest = fp.slice(nd), half = '5'.padEnd(rest.length, '0');
  let n = BigInt(ip + fp.slice(0, nd)); if (rest > half || (rest === half && n % 2n === 1n)) n += 1n;
  return (x < 0 ? -1 : 1) * Number(n) / 10 ** nd;
};

let ref = null;
section('acuan Python (vec_ref.py, scikit-learn)', () => { ref = JSON.parse(execFileSync(R('.work/venv/Scripts/python.exe'), [path.join(__dirname, 'vec_ref.py')], { maxBuffer: 64 << 20, encoding: 'utf8' })); });

section('rng normal = rng.py (titik R35 dan R28)', () => {
  const r = VEC.rng(35), C = [[-2, -1], [2, -1], [0, 2]], pts = [];
  for (let i = 0; i < 5; i++) { const c = C[i % 3]; pts.push([c[0] + 0.7 * r.normal(), c[1] + 0.7 * r.normal()]); }
  r35.vektor_uji_rvq.data_lab.lima_titik_pertama.forEach((p, i) => ok(near(pts[i][0], p[0], 5e-10) && near(pts[i][1], p[1], 5e-10), 'R35 titik ' + i, pts[i]));
});

section('PCA: contoh mainan R07 dan paritas scikit-learn', () => {
  const T = r07.pca_toy, p = VEC.pca(T.P, 2);
  ok(eqArr(Array.from(p.mean), T.mean), 'mean', Array.from(p.mean));
  p.S.forEach((s, i) => ok(near(s, T.S[i], 1e-12), 'S ' + i, s));
  p.var.forEach((s, i) => ok(near(s, T.var[i], 1e-12) && near(p.evr[i], T.evr[i], 1e-12), 'var/evr ' + i));
  p.components.forEach((c, i) => ok(near(c[0], T.sk_components[i][0], 1e-12) && near(c[1], T.sk_components[i][1], 1e-12), 'komponen ' + i + ' (tanda)', Array.from(c)));
  T.sk_scores.forEach((s, i) => ok(near(p.scores.data[i * 2], s[0], 1e-12) && near(p.scores.data[i * 2 + 1], s[1], 1e-12), 'skor ' + i));
  const cmp = (nm, X, k, P) => {
    const q = VEC.pca(X, k);
    q.var.forEach((v, i) => ok(near(v, P.var[i], 1e-9 * Math.max(1, P.var[i])) && near(q.evr[i], P.evr[i], 1e-9), `${nm} var ${i}`, [v, P.var[i]]));
    q.components.forEach((c, i) => ok(Array.from(c).every((v, j) => near(v, P.components[i][j], 1e-7)), `${nm} komponen ${i} sama tanda`, [c[0], P.components[i][0]]));
    if (P.scores5) P.scores5.forEach((s, i) => ok(s.every((v, t) => near(q.scores.data[i * k + t], v, 1e-7)), `${nm} skor ${i}`));
  };
  const r = VEC.rng(11), X = normals(r, 120, 10); for (let i = 0; i < 120; i++) X[i][i % 4] += 4;
  cmp('kovarians 120×10', X, 3, ref.pca);
  cmp('Gram 12×40', normals(VEC.rng(12), 12, 40), 4, ref.pca_wide);
  const Xb = normals(VEC.rng(13), 500, 420); for (const x of Xb) { x[0] *= 6; x[1] *= 4; x[2] *= 3; }
  const t0 = Date.now(), qb = VEC.pca(Xb, 3); console.log(`  PCA 500×420 (iterasi subruang) ${Date.now() - t0} ms`);
  qb.var.forEach((v, i) => ok(near(v, ref.pca_big.var[i], 1e-6 * ref.pca_big.var[i]), 'subruang var ' + i, [v, ref.pca_big.var[i]]));
  qb.components.forEach((c, i) => ok(absDot(Array.from(c), ref.pca_big.components[i]) > 1 - 1e-8, 'subruang komponen ' + i));
});

section('k-means dan RVQ = acuan R35', () => {
  const V = r35.vektor_uji_rvq, dk = V.data_kecil, rv = VEC.rvq(dk.X, dk.k, 3);
  ok(rv.mse0 === dk.mse_tahap0, 'MSE tahap 0', rv.mse0);
  dk.tahap.forEach((t, s) => {
    const st = rv.stages[s];
    ok(near(st.mse, t.mse, 5e-7) && eqArr(Array.from(st.idx), t.idx), 'data kecil tahap ' + t.tahap, [st.mse, Array.from(st.idx)]);
    ok(t.codebook.every((c, j) => near(st.C.data[j * 2], c[0], 5e-7) && near(st.C.data[j * 2 + 1], c[1], 5e-7)), 'codebook kecil tahap ' + t.tahap, Array.from(st.C.data));
  });
  const r = VEC.rng(35), C = [[-2, -1], [2, -1], [0, 2]], X = [];
  for (let i = 0; i < 300; i++) { const c = C[i % 3]; X.push([c[0] + 0.7 * r.normal(), c[1] + 0.7 * r.normal()]); }
  for (const [k, curve] of Object.entries(V.data_lab.kurva_mse_per_k)) {
    const q = VEC.rvq(X, +k, curve.length);
    ok(near(q.mse0, V.data_lab.mse_tahap0, 5e-7), 'mse0');
    q.stages.forEach((st, s) => ok(near(st.mse, curve[s], 5e-7), `k ${k} tahap ${s + 1}`, [st.mse, curve[s]]));
    if (+k === 4) {
      [V.data_lab.k4_codebook_tahap1, V.data_lab.k4_codebook_tahap2].forEach((cb, s) => ok(cb.every((c, j) => near(q.stages[s].C.data[j * 2], c[0], 5e-7) && near(q.stages[s].C.data[j * 2 + 1], c[1], 5e-7)), 'k4 codebook tahap ' + (s + 1)));
      V.data_lab.k4_idx_5_titik.forEach((ids, s) => ok(eqArr(Array.from(q.stages[s].idx.slice(0, 5)), ids), 'k4 indeks 5 titik tahap ' + (s + 1)));
    }
  }
});

section('PQ pada korpus Arunika nyata (R28 uji_pq; toleransi galat ±0,003, recall ±0,02)', () => {
  const K = r28.korpus_mini_id;
  const dec = (b64, sc) => { const T = VEC.unpack({ q: b64, scale: sc, scaleDiv: 127, n: sc.length, d: 768 }); return { data: Float64Array.from(T.E), n: T.n, d: 768 }; };
  const Xp = dec(K.par_emb_int8_b64, K.par_emb_skala), Xq = dec(K.q_emb_int8_b64, K.q_emb_skala);
  ok(Xp.n === 300 && Xq.n === 60, 'ukuran korpus', [Xp.n, Xq.n]);
  const top = (q, M, k) => { const s = []; for (let i = 0; i < M.n; i++) s.push({ i, s: VEC.dot(q, VEC.row(M, i)) }); return s.sort((a, b) => b.s - a.s || a.i - b.i).slice(0, k).map((e) => e.i); };
  const exact = Array.from({ length: Xq.n }, (_, i) => top(VEC.row(Xq, i), Xp, 10));
  const want = new Map(r28.uji_pq.hasil.map((h) => [h.m + ',' + h.K, h]));
  for (const [m, K2] of [[8, 16], [8, 64], [16, 16], [32, 64], [96, 16]]) {
    const t0 = Date.now(), pq = VEC.pq.train(Xp, { m, K: K2 }), codes = VEC.pq.encode(pq, Xp), err = VEC.pq.error(pq, Xp, codes);
    let rec = 0; for (let i = 0; i < Xq.n; i++) { const got = VEC.pq.search(pq, codes, VEC.row(Xq, i), 10).map((e) => e.i); rec += got.filter((x) => exact[i].includes(x)).length / 10; }
    rec /= Xq.n; const h = want.get(m + ',' + K2);
    console.log(`  m ${m} K ${K2}: galat ${err.toFixed(4)} (acuan ${h.galat_rekonstruksi}), recall@10 ${rec.toFixed(4)} (acuan ${h.recall10_vs_eksak}), ${Date.now() - t0} ms`);
    ok(near(err, h.galat_rekonstruksi, 0.003) && near(rec, h.recall10_vs_eksak, 0.02), `m ${m} K ${K2}`);
    if (m === 8 && K2 === 16) { const kode = r28.uji_pq.kode_m8_K16_paragraf0_1; ok(eqArr(Array.from(codes.slice(0, 8)), kode[0]) && eqArr(Array.from(codes.slice(8, 16)), kode[1]), 'kode paragraf 0 dan 1', [Array.from(codes.slice(0, 16)), kode]); }
  }
  ok(VEC.pq.train(Xp, { m: 8, K: 16 }).bytesPerVector === 4, 'byte per vektor m 8 K 16 = 4');
});

const data3d = (N, nq, seed = 2028, ncl = 6) => {
  const r = VEC.rng(seed), cen = Array.from({ length: ncl }, () => [3 * r.normal(), 3 * r.normal(), 3 * r.normal()]), X = [], Q = [];
  for (let i = 0; i < N; i++) { const c = cen[i % ncl]; X.push([c[0] + 0.8 * r.normal(), c[1] + 0.8 * r.normal(), c[2] + 0.8 * r.normal()]); }
  for (let j = 0; j < nq; j++) { const c = cen[j % ncl]; Q.push([c[0] + r.normal(), c[1] + r.normal(), c[2] + r.normal()]); }
  return { X, Q };
};
section('HNSW = acuan R28 (uji_hnsw)', () => {
  const H = r28.uji_hnsw, { X, Q } = data3d(300, 20);
  H.data.titik_0_2.forEach((p, i) => ok(p.every((v, t) => near(X[i][t], v, 5e-7)), 'titik ' + i));
  ok(H.data.query_0.every((v, t) => near(Q[0][t], v, 5e-7)), 'query 0');
  const ix = VEC.hnsw.build(X, { M: 4, efConstruction: 32, seed: 7 });
  ok(eqArr(ix.level.slice(0, 10), H.M4_level_10_pertama), 'lapis 10 titik pertama', ix.level.slice(0, 10));
  const hist = {}; ix.level.forEach((l) => { hist[l] = (hist[l] || 0) + 1; });
  ok(JSON.stringify(hist) === JSON.stringify(H.M4_hist_level), 'histogram lapis', hist);
  ok(ix.ep === H.M4_entry_dan_L[0] && ix.L === H.M4_entry_dan_L[1], 'entry dan L', [ix.ep, ix.L]);
  ok(eqArr(ix.nb[0][0], H.M4_tetangga_l0_titik0), 'tetangga lapis 0 titik 0', ix.nb[0][0]);
  const s = ix.search(Q[0], { k: 5, ef: 16 }), want = H.M4_query0_ef16;
  ok(eqArr(s.ids, want.top5) && s.visited === want.dikunjungi && eqArr(VEC.hnsw.brute(X, Q[0], 5), want.brute_top5), 'query 0: top-5, dikunjungi 57, brute force', [s.ids, s.visited]);
  want.jejak_per_lapis.forEach(([lc, t], i) => ok(s.trace[i][0] === lc && eqArr(s.trace[i][1].slice(0, 12), t), 'jejak lapis ' + lc, s.trace[i]));
  for (const w of H.sweep) {
    const h = VEC.hnsw.build(X, { M: w.M, efConstruction: 32, seed: 7, select: w.seleksi === 'heuristik' ? 'heuristic' : 'simple' });
    let rec = 0, vis = 0; for (const q of Q) { const r = h.search(q, { k: 5, ef: w.ef }), bf = VEC.hnsw.brute(X, q, 5); rec += r.ids.filter((x) => bf.includes(x)).length / 5; vis += r.visited; }
    const deg = h.nb.reduce((a, n) => a + n[0].length, 0) / X.length;
    ok(near(rec / Q.length, w['recall@5'], 1e-9) && pyRound(vis / Q.length, 1) === w.dikunjungi_rata && pyRound(deg, 2) === w.derajat_l0_rata && h.L === w.lapis_maks, `sapuan ${w.seleksi} M ${w.M} ef ${w.ef}`, [rec / Q.length, vis / Q.length, deg, h.L]);
  }
  for (const w of H.skala || []) {
    const t0 = Date.now(), d = data3d(w.N, 50), h = VEC.hnsw.build(d.X, { M: 8, efConstruction: 32, seed: 7 }), tb = Date.now() - t0;
    let rec = 0, vis = 0; for (const q of d.Q) { const r = h.search(q, { k: 10, ef: 16 }), bf = VEC.hnsw.brute(d.X, q, 10); rec += r.ids.filter((x) => bf.includes(x)).length / 10; vis += r.visited; }
    console.log(`  skala N ${w.N}: bangun ${tb} ms, dikunjungi ${(vis / 50).toFixed(1)} (acuan ${w.dikunjungi_rata}), recall@10 ${(rec / 50).toFixed(3)}`);
    ok(near(rec / 50, w['recall@10'], 1e-9) && pyRound(vis / 50, 1) === w.dikunjungi_rata && h.L === w.lapis_maks, 'skala N ' + w.N);
  }
});

section('word2vec SGNS = acuan R07 (sgns_live)', () => {
  const S = r07.sgns_live, c = S.cfg;
  const m = VEC.sgns(TXT.mini.corpus(c.n_sent, c.corpus_seed), { vocab: TXT.mini.VOCAB, dim: c.dim, window: c.W, negatives: c.K, lr0: c.lr0, epochs: c.epochs, seed: c.seed, sample: c.sample });
  ok(m.vocab.length === S.vocab_size && m.total === S.tokens && eqArr(m.vocab.slice(0, 10), S.vocab_order_first10), 'vocab 76, 9.880 token, urutan', [m.vocab.length, m.total]);
  for (const [w, v] of Object.entries(S.init_first3)) ok(m.vec(w)[0] === v[0] && m.vec(w)[1] === v[1], 'init ' + w, Array.from(m.vec(w)));
  S.first_updates.forEach((f, i) => {
    const e = m.step();
    ok(e.center === f.center && e.context === f.context && near(e.loss, f.loss, 1e-15), `pasangan ${i + 1}: ${f.center} → ${f.context}`, [e.center, e.context, e.loss]);
    ok(near(m.V[e.c][0], f.V_c[0], 1e-15) && near(m.V[e.c][1], f.V_c[1], 1e-15) && near(m.U[e.o][0], f.U_o[0], 1e-15) && near(m.U[e.o][1], f.U_o[1], 1e-15), `V_c dan U_o sesudah pasangan ${i + 1}`);
  });
  const t0 = Date.now(); m.runAll(); console.log(`  ${m.pairs} pasangan dalam ${Date.now() - t0} ms`);
  ok(m.curve.length === S.curve.length, 'jumlah titik kurva', m.curve.length);
  let worst = 0; S.curve.forEach(([p, l], i) => { worst = Math.max(worst, Math.abs(m.curve[i][1] - l)); ok(near(m.curve[i][0], p, 6e-4), 'posisi kurva ' + p); });
  console.log(`  selisih maks kurva loss ${worst.toExponential(2)} (toleransi R07 ±0,02)`);
  ok(worst <= 0.02, 'kurva loss');
  const CAT = {}; [['nama', TXT.mini.NAMA], ['hewan', TXT.mini.HEWAN], ['benda', TXT.mini.BENDA], ['makanan', TXT.mini.MAKANAN], ['tempat', TXT.mini.TEMPAT], ['sifat', TXT.mini.SIFAT], ['angka', TXT.mini.ANGKA], ['kerja-transitif', TXT.mini.VT], ['kerja-intransitif', TXT.mini.VI], ['suara', Object.values(TXT.mini.SUARA)]].forEach(([nm, L]) => L.forEach((w) => { if (!(w in CAT)) CAT[w] = nm; }));
  const pur = m.purity(CAT, { k: 3 }); console.log(`  kemurnian kNN-3 cosine ${pur.toFixed(4)} (acuan ${S.purity_knn3_cos})`);
  ok(near(pur, S.purity_knn3_cos, 0.02), 'kemurnian');
  for (const [w, v] of Object.entries(S.final)) ok(near(m.vec(w)[0], v[0], 0.15) && near(m.vec(w)[1], v[1], 0.15), 'koordinat akhir ' + w, Array.from(m.vec(w)));
});

section('unpack, knn, analogi (sintetis)', () => {
  const words = ['man', 'woman', 'king', 'queen', 'apple', 'pear'], raw = [[1, 0, 0, 0.2], [1, 1, 0, 0.2], [1, 0, 1, 0.2], [1, 1, 1, 0.2], [0, 0, 0, -1], [0, 0.1, 0, -1]];
  const scale = raw.map((v) => Math.max(...v.map(Math.abs)) / 127), q = new Int8Array(raw.flatMap((v, i) => v.map((x) => Math.round(x / scale[i]))));
  const T = VEC.unpack({ n: 6, d: 4, words: words.join('\n'), q: Buffer.from(q.buffer).toString('base64'), scale: Buffer.from(new Float32Array(scale).buffer).toString('base64'), cat: { orang: [0, 1, 2, 3], buah: [4, 5] } });
  ok(T.n === 6 && T.d === 4 && T.id('queen') === 3 && T.find('KING')[0] === 2 && T.catOf[5] === 'buah', 'unpack metadata');
  ok(near(T.X[0], Math.fround(q[0] * Math.fround(scale[0])), 0) && near(VEC.norm(T.unit('pear')), 1, 1e-6), 'dekuantisasi dan normalisasi');
  const nn = VEC.knn(T, 'apple', 2, 'cos', { exclude: [T.id('apple')] }); ok(nn[0].word === 'pear', 'knn cos', nn);
  ok(VEC.knn(T, [1, 1, 1, 0.2], 1, 'l2')[0].word === 'queen', 'knn l2');
  const an = VEC.analogy(T, 'man', 'king', 'woman', { method: 'add' }); ok(an[0].word === 'queen', 'analogi 3CosAdd', an);
  const am = VEC.analogy(T, 'man', 'king', 'woman', { method: 'mul', k: 6 }), w0 = T.unit('queen'), cs = (x) => VEC.dot(w0, T.unit(x));
  ok(am[0].word === 'queen' && near(am[0].s, (((cs('king') + 1) / 2) * ((cs('woman') + 1) / 2)) / ((cs('man') + 1) / 2 + 0.001), 1e-12), 'analogi 3CosMul (rumus R07)', am[0]);
  ok(VEC.analogy(T, 'man', 'king', 'woman', { exclude: false, k: 6 }).length === 6, 'tanpa pengecualian');
  const r = VEC.rng(5), Xr = normals(r, 200, 8), qv = normals(r, 1, 8)[0], kn = VEC.knn(Xr, qv, 7, 'l2').map((e) => e.i);
  ok(eqArr(kn, VEC.hnsw.brute(Xr, qv, 7)), 'knn l2 = brute force');
});

section('t-SNE dan trustworthiness', () => {
  const r = VEC.rng(11), X = normals(r, 120, 10); for (let i = 0; i < 120; i++) X[i][i % 4] += 4;
  const Y = X.map((x) => [x[0], x[1]]), noise = normals(r, 120, 2); Y.forEach((y, i) => { y[0] += 0.3 * noise[i][0]; y[1] += 0.3 * noise[i][1]; });
  for (const k of [5, 10]) ok(near(VEC.trustworthiness(X, Y, k), ref.trust[k], 1e-12), 'trustworthiness = sklearn k ' + k, [VEC.trustworthiness(X, Y, k), ref.trust[k]]);
  const t0 = Date.now(), t = VEC.tsne(X, { perplexity: 30 }); t.step(250); const kl1 = t.kl(); t.run(); const kl2 = t.kl();
  const E = { data: t.Y, n: 120, d: 2 }, tw = VEC.trustworthiness(X, E, 10), pu = VEC.purity(E, X.map((_, i) => i % 4), 5);
  console.log(`  t-SNE 120 titik × 1000 iterasi ${Date.now() - t0} ms; KL ${kl1.toFixed(3)} → ${kl2.toFixed(3)}; trust ${tw.toFixed(3)}; kemurnian-5 ${pu.toFixed(3)}`);
  ok(kl2 < kl1 && tw >= 0.9 && pu >= 0.9 && t.iter === 1000, 't-SNE memisahkan 4 klaster');
  const tc = VEC.tsne(X, { perplexity: 10, metric: 'cos', iters: 500 }).run(); ok(VEC.trustworthiness(X, { data: tc.Y, n: 120, d: 2 }, 10) > 0.85, 't-SNE metrik cosine');
});

console.log(fail ? `\n${fail} dari ${nCheck} pemeriksaan GAGAL` : `\nsemua ${nCheck} pemeriksaan lolos`);
process.exitCode = fail ? 1 : 0;
