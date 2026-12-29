/* =========================================================================
   M41 — Interpretability I · labs.js
   Semua lab stories260K menjalankan model sungguhan di browser lewat LM (assets/js/lib/lm.js):
   lens, DLA, ablasi (nol / rata-rata korpus / resample), activation patching, probe + tugas kontrol, skor pola.
   GPT-2 small dan Pythia-14m hanya angka praterhitung (aset gpt2-induction, checkpoint-training).
   Vektor uji selftest berasal dari code/*.py (PyTorch, llm_mini.hooks) dan research/R41 §7.
   Catatan library (dilaporkan ke orchestrator): opts.ablate LM hanya mendukung rata-rata dari deret yang sama dan
   tidak punya resample; ablasi rata-rata korpus / resample di sini dibangun dari opts.patch per head secara bertingkat
   (satu forward per lapis yang diablasi). final_scale yang ditangkap LM = 1/s (kebalikan skala RMS).
   ========================================================================= */
(function () {
  'use strict';
  const D = 64, L = 5, H = 8, HS = 8;
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 3) => (v < 0 ? '−' : '') + Math.abs(+v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const sg = (v, d = 3) => (v >= 0 ? '+' : '−') + Math.abs(+v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const segVal = (seg) => seg.dataset.value || (seg.querySelector('button.on') || seg.querySelector('button')).dataset.value;
  const setSeg = (seg, v) => seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === v; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); if (on) seg.dataset.value = v; });
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const sm = (lg) => LM.sample.softmax(lg);

  /* ---------------- model, token, korpus uji R41 ---------------- */
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  const raw = (id) => model().tok.vocab[id];                              // potongan mentah (BOS = "\n<s>\n")
  const tk = (id) => (id === 1 ? '<s>' : raw(id).replace(/ /g, '␣').replace(/\n/g, '↵'));
  const row = (A, p, w = D) => A.subarray(p * w, (p + 1) * w);
  // Korpus uji R41 (sidecar korpus_uji_260k): 8 cerita orisinal bergaya TinyStories, ditulis agent riset (bukan cuplikan dataset)
  const KORPUS = [
    'Once upon a time, there was a little girl named Lily. She loved to play in the park with her red ball. One day, she saw a small dog under a tree. "Hello, dog," Lily said. "Do you want to play with me?" The dog wagged its tail and ran to her. They played all day. When the sun went down, Lily said, "I will come back tomorrow." The dog was very happy.',
    'Tim had a big blue car. He liked to drive it around his room. One day, his mom said, "Tim, it is time to clean up." Tim did not want to stop. "Can I play a little more?" he asked. Mom smiled and said, "Yes, but then you must help me." Tim played for a short time. Then he put his car away and helped his mom. She gave him a big hug.',
    'Sue and Ben went to the beach with their dad. The water was cold, but the sand was warm. Ben found a shiny shell. "Look, Sue!" he said. "This shell is so pretty." Sue wanted the shell too. "Can I have it?" she asked. Ben thought for a moment. "We can share it," he said. Sue was happy. They put the shell in a box and took it home.',
    'One day, a little bird could not fly. It sat on the ground and felt sad. A kind girl named Mia saw the bird. "Poor bird," she said. "I will help you." Mia gave the bird some water and a little bread. The bird ate and drank. After a while, it flapped its wings. "Thank you," the bird seemed to say. Then it flew up into the sky.',
    'Max wanted to bake a cake for his mom. He got eggs, milk, and flour. "This will be the best cake," Max said. But he made a big mess. Flour was everywhere! His mom came into the kitchen. "What happened here?" she asked. Max felt bad. "I wanted to make you a cake," he said. Mom laughed and said, "Let us make it together." They baked a yummy cake.',
    'There was a big tree in the garden. Every day, Lily and Tim sat under the tree and read books. One day, Tim said, "I want to climb the tree." Lily was scared. "Be careful, Tim," she said. Tim climbed up slowly. From the top, he could see the whole town. "It is so beautiful up here!" he said. Then he came down, and they read another book.',
    'Anna had a teddy bear named Bobo. She took Bobo everywhere. One day, she could not find him. "Where is Bobo?" Anna cried. Her dad helped her look. They looked under the bed and in the car. At last, Anna found Bobo in the garden. "There you are!" she said. She gave Bobo a big hug and never lost him again.',
    'The sun was shining, and the birds were singing. Tom and his friend Sam went to the lake. They wanted to catch a fish. Sam said, "I think we need a big net." Tom shook his head. "We just need to be patient," he said. They waited and waited. Then Tom felt a pull. "I got one!" he shouted. It was a small, happy fish. They let it go back into the water.',
  ];
  const LILY = 'Lily was very happy because', TIM = 'Tim was very happy because';
  // Δloss korpus satu head (nat), praterhitung code/ablasi_cpu.py = sidecar R41 ablasi_head_260k (urutan 0.0 … 4.7)
  const DLOSS = {
    zero: [0.0068, 0.00789, 0.00537, 0.01164, 0.00902, 0.0084, 0.00654, 0.01066, 0.00429, 0.00502, 0.01375, 0.01472, 0.01011, 0.0061, 0.00732, -0.0037, 0.00455, 0.00588, 0.00537, 0.01345, 0.00415, 0.0003, 0.03134, 0.00721, 0.02167, 0.01083, 0.00702, 0.01189, 0.00545, 0.01065, 0.0054, -0.00095, 0.0118, -0.00769, 0.035, 0.04739, 0.02188, 0.00716, 0.01939, 0.00812],
    mean: [0.00991, 0.02015, 0.00342, 0.00923, 0.00962, 0.00786, 0.00544, 0.00922, 0.00366, 0.00178, 0.01268, 0.01499, 0.00628, 0.00501, 0.00807, -0.00201, 0.00715, 0.00531, 0.00432, 0.01008, 0.00335, 0.00249, 0.02034, -0.0022, 0.0116, 0.00213, 0.00578, 0.00933, 0.00625, 0.00904, 0.0038, -0.0008, 0.00513, -0.00517, 0.03357, 0.04642, 0.01977, 0.00181, 0.01426, 0.01048],
    resample: [0.01721, 0.03374, 0.01893, 0.01287, 0.01339, 0.01793, 0.01178, 0.01043, 0.01224, 0.00344, 0.02426, 0.02785, 0.02074, 0.01884, 0.02776, 0.00341, 0.02082, 0.01358, 0.01103, 0.01494, 0.02163, 0.00758, 0.02199, 0.00383, 0.02572, 0.01127, 0.00438, 0.02957, 0.02112, 0.02783, 0.00235, 0.00097, 0.01688, -0.00289, 0.05075, 0.06485, 0.03107, 0.01061, 0.02925, 0.01751],
  };

  /* ---------------- penjadwal kerja per frame (dapat dibatalkan) ---------------- */
  function job(gen, { budget = 14, done, step } = {}) {
    let stop = false; const it = gen();
    const raf = typeof requestAnimationFrame !== 'undefined' ? requestAnimationFrame : (f) => setTimeout(f, 0);
    const tick = () => {
      if (stop) return;
      const t0 = performance.now();
      try { let r; do { r = it.next(); if (r.done) { if (done) done(r.value); return; } if (step && r.value !== undefined) step(r.value); } while (performance.now() - t0 < budget && !stop); }
      catch (e) { console.error('[m41] job', e); return; }
      raf(tick);
    };
    raf(tick);
    return { cancel() { stop = true; } };
  }

  /* ---------------- korpus: aktivasi bersih (dipakai ablasi, probe, selftest) ---------------- */
  let CORP = null;
  function* corpusGen() {
    const m = model(), out = { ids: [], z: [], pre: [], post: [], nll: 0, n: 0 };
    for (let s = 0; s < KORPUS.length; s++) {
      const ids = m.tok.encode(KORPUS[s]), r = m.run(ids, { capture: ['z', 'resid_pre', 'resid_post'] });
      for (let p = 0; p < ids.length - 1; p++) { out.nll -= Math.log(sm(r.at(p))[ids[p + 1]]); out.n++; }
      out.ids.push(ids); out.z.push(r.acts.z); out.pre.push(r.acts.resid_pre); out.post.push(r.acts.resid_post);
      yield (s + 1) / KORPUS.length;
    }
    // rata-rata z per lapis atas semua posisi 8 cerita (termasuk BOS), float64 → float32
    out.zmean = Array.from({ length: L }, (_, l) => { const acc = new Float64Array(D); let n = 0; out.z.forEach((zs, s) => { const T = out.ids[s].length; for (let p = 0; p < T; p++) { for (let i = 0; i < D; i++) acc[i] += zs[l][p * D + i]; n++; } }); return Float32Array.from(acc, (v) => v / n); });
    out.loss = out.nll / out.n;
    return out;
  }
  const corpusSync = () => { if (!CORP) { const it = corpusGen(); let r; while (!(r = it.next()).done); CORP = r.value; } return CORP; };
  const corpusAsync = (onProg, onDone) => { if (CORP) { onDone(CORP); return { cancel() {} }; } return job(corpusGen, { budget: 30, step: onProg, done: (v) => { CORP = CORP || v; onDone(CORP); } }); };

  /* ---------------- engine: ablasi head (nol native; rata-rata/resample lewat patch z bertingkat) ---------------- */
  // ctx: {cleanZ: [L Float32Array n·D] run bersih deret ini, zmean, src(l, p, h) → Float32Array(HS)}
  function runAblated(ids, set, mode, ctx, extra) {
    const m = model(), o = Object.assign({}, extra || {});
    if (!set.length) return m.run(ids, o);
    if (mode === 'zero') return m.run(ids, Object.assign(o, { ablate: set.map(({ l, h }) => ({ type: 'head', layer: l, head: h, mode: 'zero' })) }));
    const layers = [...new Set(set.map((s) => s.l))].sort((a, b) => a - b), patches = [];
    for (let k = 0; k < layers.length; k++) {
      const l = layers[k], zl = k === 0 ? ctx.cleanZ[l] : m.run(ids, { patch: patches, capture: ['z'] }).acts.z[l];
      const heads = set.filter((s) => s.l === l).map((s) => s.h);
      for (let p = 0; p < ids.length; p++) {
        const v = zl.slice(p * D, (p + 1) * D);
        for (const h of heads) v.set(mode === 'mean' ? ctx.zmean[l].subarray(h * HS, (h + 1) * HS) : ctx.src(l, p, h), h * HS);
        patches.push({ point: 'z', layer: l, pos: p, value: v });
      }
    }
    return m.run(ids, Object.assign(o, { patch: patches }));
  }
  const srcFromStory = (C, s) => (l, p, h) => { const T = C.ids[s].length, q = p % T; return C.z[s][l].subarray(q * D + h * HS, q * D + (h + 1) * HS); };
  const storyCtx = (C, s) => ({ cleanZ: C.z[s], zmean: C.zmean, src: srcFromStory(C, (s + 4) % 8) });
  function* corpusLossGen(set, mode) {
    const C = corpusSync(); let nll = 0, n = 0;
    for (let s = 0; s < C.ids.length; s++) {
      const ids = C.ids[s], r = runAblated(ids, set, mode, storyCtx(C, s));
      for (let p = 0; p < ids.length - 1; p++) { nll -= Math.log(sm(r.at(p))[ids[p + 1]]); n++; }
      yield (s + 1) / C.ids.length;
    }
    return nll / n;
  }
  const corpusLossSync = (set, mode) => { const it = corpusLossGen(set, mode); let r; while (!(r = it.next()).done); return r.value; };
  // konteks prompt: rata-rata = rata-rata korpus; resample = z cerita korpus ke-5 (indeks 4) di posisi yang sama
  const promptCtx = (ids) => { const C = corpusSync(); return { cleanZ: model().run(ids, { capture: ['z'] }).acts.z, zmean: C.zmean, src: srcFromStory(C, 4) }; };

  /* ---------------- engine: pola attention dari q, k yang ditangkap (urutan hitung sama dengan LM) ---------------- */
  function patternRow(acts, l, h, q) {
    const kvDim = model().cfg.kvDim, Q = acts.q[l], K = acts.k[l], qo = q * D + h * HS, ko = Math.floor(h / (H / model().cfg.KV)) * HS, sc = 1 / Math.sqrt(HS), out = new Float64Array(q + 1);
    let mx = -Infinity;
    for (let t = 0; t <= q; t++) { let s = 0; const kr = t * kvDim + ko; for (let i = 0; i < HS; i++) s += Q[qo + i] * K[kr + i]; s *= sc; out[t] = s; if (s > mx) mx = s; }
    let zs = 0; for (let t = 0; t <= q; t++) { out[t] = Math.exp(out[t] - mx); zs += out[t]; } for (let t = 0; t <= q; t++) out[t] /= zs;
    return out;
  }

  /* ---------------- engine: logit lens ---------------- */
  function lensData(ids) {
    const m = model(), r = m.run(ids, { capture: ['resid_pre', 'resid_post'] }), n = ids.length, pts = [r.acts.resid_pre[0]].concat(r.acts.resid_post);
    const fin = argmax(r.last()), benar = ids.slice(1).concat([fin]);
    const P = pts.map((A) => Array.from({ length: n }, (_, t) => sm(m.lens(row(A, t)))));
    const cell = P.map((ps, li) => ps.map((p, t) => ({ top: argmax(p), pTop: p[argmax(p)], pBenar: p[benar[t]], rank: Array.prototype.filter.call(p, (v) => v > p[benar[t]]).length + 1, li })));
    let maxdiff = 0; const lg = m.lens(row(pts[5], n - 1)), ll = r.last(); for (let i = 0; i < lg.length; i++) maxdiff = Math.max(maxdiff, Math.abs(lg[i] - ll[i]));
    return { ids, n, P, cell, benar, fin, maxdiff };
  }

  /* ---------------- engine: DLA dengan skala norm akhir beku ---------------- */
  function dlaData(ids, a, b) {
    const m = model(), W = m.W, r = m.run(ids, { capture: ['resid_pre', 'attn_out', 'mlp_out', 'z', 'final_scale'] }), n = ids.length, p = n - 1;
    const inv = r.acts.final_scale[p], u = new Float64Array(D);                     // final_scale LM = 1/s
    for (let i = 0; i < D; i++) u[i] = W.rmsFinal[i] * inv * (W.tok[a * D + i] - W.tok[b * D + i]);
    const dot = (v) => { let s = 0; for (let i = 0; i < D; i++) s += u[i] * v[i]; return s; };
    const comps = [{ k: 'emb', v: dot(row(r.acts.resid_pre[0], p)) }], heads = [];
    for (let l = 0; l < L; l++) {
      comps.push({ k: 'a' + l, v: dot(row(r.acts.attn_out[l], p)) }, { k: 'm' + l, v: dot(row(r.acts.mlp_out[l], p)) });
      const uw = new Float64Array(D), wo = W.wo, o = l * D * D;                      // uW_O: (u · W_O)[j]
      for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) uw[j] += u[i] * wo[o + i * D + j];
      const z = row(r.acts.z[l], p);
      heads.push(Array.from({ length: H }, (_, h) => { let s = 0; for (let j = h * HS; j < (h + 1) * HS; j++) s += uw[j] * z[j]; return s; }));
    }
    const ll = r.last();
    return { comps, heads, total: comps.reduce((s, c) => s + c.v, 0), ld: ll[a] - ll[b], s: 1 / inv };
  }

  /* ---------------- engine: patching ---------------- */
  const CAP_ALL = ['resid_pre', 'resid_post', 'z', 'attn_out', 'mlp_out', 'q', 'k'];
  function patchSetup(clean, corrupt, a, b) {
    const m = model(), ic = m.tok.encode(clean), ir = m.tok.encode(corrupt);
    if (ic.length !== ir.length) return { err: `Panjang token berbeda (${ic.length} lawan ${ir.length}). Pilih kata satu token, mis. " Lily" dan " Tim".` };
    const ta = m.tok.id(a), tb = m.tok.id(b);
    if (ta < 0 || tb < 0) return { err: `Token jawaban harus satu token: ${ta < 0 ? JSON.stringify(a) : JSON.stringify(b)} tidak ada di vocab. Coba dengan spasi depan.` };
    const rc = m.run(ic, { capture: CAP_ALL }), rr = m.run(ir, { capture: CAP_ALL });
    const LD = (lg) => lg[ta] - lg[tb], ldc = LD(rc.last()), ldr = LD(rr.last());
    if (Math.abs(ldc - ldr) < 1e-6) return { err: 'LD bersih = LD rusak: pasangan tidak berbeda, metrik tidak terdefinisi.' };
    return { ic, ir, ta, tb, rc, rr, ldc, ldr, LD, T: ic.length, beda: ic.map((v, i) => v !== ir[i]) };
  }
  // row: {point, layer} atau {head, layer, all}; dir 'denoise' (jalankan rusak, sumber bersih) | 'noise'
  function patchCell(S, rowDef, pos, dir) {
    const m = model(), tgtIds = dir === 'denoise' ? S.ir : S.ic, src = dir === 'denoise' ? S.rc : S.rr, own = dir === 'denoise' ? S.rr : S.rc;
    let patch;
    if (rowDef.head != null) {
      const l = rowDef.layer, h = rowDef.head, poss = rowDef.all ? Array.from({ length: S.T }, (_, i) => i) : [S.T - 1];
      patch = poss.map((p) => { const v = row(own.acts.z[l], p).slice(); v.set(row(src.acts.z[l], p).subarray(h * HS, (h + 1) * HS), h * HS); return { point: 'z', layer: l, pos: p, value: v }; });
    } else patch = [{ point: rowDef.point, layer: rowDef.layer, pos, value: row(src.acts[rowDef.point][rowDef.layer], pos).slice() }];
    const lg = m.run(tgtIds, { patch }).last(), ld = S.LD(lg);
    return { ld, norm: (ld - S.ldr) / (S.ldc - S.ldr), lg };
  }
  const RES_ROWS = [0, 1, 2, 3, 4].map((l) => ({ point: 'resid_pre', layer: l, label: l === 0 ? 'embed' : 'sebelum blok ' + l, short: l === 0 ? 'emb' : 'pre' + l })).concat([{ point: 'resid_post', layer: 4, label: 'sesudah blok 4', short: 'post4' }]);
  const KOMP_ROWS = [].concat(...[0, 1, 2, 3, 4].map((l) => [{ point: 'attn_out', layer: l, label: 'attn ' + l, short: 'attn' + l }, { point: 'mlp_out', layer: l, label: 'mlp ' + l, short: 'mlp' + l }]));

  /* ---------------- engine: probe linear (GD penuh, float64, deterministik) ---------------- */
  let PROBE = null;
  function probeData() {
    if (PROBE) return PROBE;
    const C = corpusSync(), feats = Array.from({ length: 6 }, () => []), y = [], tipe = [], story = [];
    C.ids.forEach((ids, s) => {
      let q = 0;
      ids.forEach((id, t) => {
        const pc = raw(id);
        if (t >= 1) {
          y.push(q % 2); tipe.push(id); story.push(s);
          const srcs = [C.pre[s][0]].concat(C.post[s]);
          srcs.forEach((A, pi) => { const v = row(A, t); let ss = 0; for (let i = 0; i < D; i++) ss += v[i] * v[i]; const r = Math.sqrt(ss / D + 1e-5); for (let i = 0; i < D; i++) feats[pi].push(v[i] / r); });
        }
        q += pc.split('"').length - 1;
      });
    });
    const n = y.length, tr = story.map((s) => s <= 5), nTr = tr.filter(Boolean).length;
    const X = feats.map((f) => Float64Array.from(f)), pos = y.filter((v, i) => tr[i] && v === 1).length, pPos = pos / nTr;
    const rc = LM.rng(41), ctrlOf = Array.from({ length: 512 }, () => (rc.uniform() < pPos ? 1 : 0)), yc = tipe.map((t) => ctrlOf[t]);
    const idxTr = [], idxTe = []; tr.forEach((v, i) => (v ? idxTr : idxTe).push(i));
    const yTe = idxTe.map((i) => y[i]), posTe = yTe.filter((v) => v).length;
    PROBE = { X, y, yc, tipe, story, n, idxTr, idxTe, pPos, ctrlOf, maj: Math.max(posTe, idxTe.length - posTe) / idxTe.length, posTe: posTe / idxTe.length };
    return PROBE;
  }
  function* probeTrainGen(pi, task, epochs = 500, lr = 1.0, lam = 1e-3, chunk = 25) {
    const P = probeData(), X = P.X[pi], Y = task === 'asli' ? P.y : P.yc, idx = P.idxTr, n = idx.length;
    const w = new Float64Array(D), g = new Float64Array(n), curve = [];
    let b = 0;
    for (let e = 0; e < epochs; e++) {
      let gb = 0, lossE = 0; const gw = new Float64Array(D);
      for (let k = 0; k < n; k++) { const i = idx[k], o = i * D; let z = b; for (let j = 0; j < D; j++) z += X[o + j] * w[j]; const p = 1 / (1 + Math.exp(-z)); g[k] = p - Y[i]; gb += g[k]; lossE -= Y[i] ? Math.log(Math.max(p, 1e-12)) : Math.log(Math.max(1 - p, 1e-12)); }
      for (let k = 0; k < n; k++) { const o = idx[k] * D, gk = g[k]; for (let j = 0; j < D; j++) gw[j] += X[o + j] * gk; }
      for (let j = 0; j < D; j++) w[j] -= lr * (gw[j] / n + lam * w[j]);
      b -= lr * (gb / n);
      curve.push(lossE / n);
      if ((e + 1) % chunk === 0) yield (e + 1) / epochs;
    }
    const acc = (list, Yv) => { let ok = 0; list.forEach((i) => { const o = i * D; let z = b; for (let j = 0; j < D; j++) z += X[o + j] * w[j]; ok += ((1 / (1 + Math.exp(-z)) > 0.5 ? 1 : 0) === Yv[i]) ? 1 : 0; }); return ok / list.length; };
    const pred = P.idxTe.map((i) => { const o = i * D; let z = b; for (let j = 0; j < D; j++) z += X[o + j] * w[j]; return 1 / (1 + Math.exp(-z)); });
    return { pi, task, w, b, curve, accTr: acc(idx, Y), accTe: acc(P.idxTe, Y), wn: Math.sqrt(w.reduce((s, v) => s + v * v, 0)), pred };
  }
  const probeSync = (pi, task) => { const it = probeTrainGen(pi, task); let r; while (!(r = it.next()).done); return r.value; };
  // rekaman Python (code/probe_kontrol.py --mlp 256, scikit-learn 1.10.0; sama dengan sidecar R41)
  const MLP_REK = { asli: [0.8416, 0.8137, 0.8323, 0.8913, 0.913, 0.9658], kontrol: [0.9969, 0.9876, 0.9286, 0.8944, 0.8975, 0.8789] };

  /* ---------------- engine: skor induction stories260K ---------------- */
  function* induction260kGen(n = 50, seed = 1948, nSeq = 8) {
    const m = model(), r = TXT.rng(seed), sum = { induction: [], prev: [], duplicate: [] };
    ['induction', 'prev', 'duplicate'].forEach((k) => { sum[k] = Array.from({ length: L }, () => new Float64Array(H)); });
    const loss = new Float64Array(2 * n), seqs = []; let pola0 = null;
    for (let s = 0; s < nSeq; s++) {
      const half = Array.from({ length: n }, () => r.int(259, 511)), ids = [1].concat(half, half); seqs.push(ids);
      const run = m.run(ids, { capture: ['q', 'k'] });
      for (let i = 0; i < 2 * n; i++) loss[i] -= Math.log(sm(run.at(i))[ids[i + 1]]) / nSeq;
      for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
        let si = 0, sd = 0, sp = 0;
        for (let q = 2; q <= 2 * n; q++) { const A = patternRow(run.acts, l, h, q); sp += A[q - 1]; if (q >= n + 1) { si += A[q - n + 1]; sd += A[q - n]; } }
        sum.induction[l][h] += si / n / nSeq; sum.duplicate[l][h] += sd / n / nSeq; sum.prev[l][h] += sp / (2 * n - 1) / nSeq;
      }
      if (s === 0) pola0 = run.acts;
      yield (s + 1) / nSeq;
    }
    let l1 = 0, l2 = 0; for (let i = 1; i < n; i++) l1 += loss[i] / (n - 1); for (let i = n; i < 2 * n; i++) l2 += loss[i] / n;
    return { n, seed, scores: sum, loss, l1, l2, seqs, acts0: pola0 };
  }
  const induction260kSync = (n, seed) => { const it = induction260kGen(n, seed); let r; while (!(r = it.next()).done); return r.value; };
  // aset GPT-2: pola segitiga bawah uint8 → matriks
  const gpt2 = () => VAI.assets['gpt2-induction'];
  function gpt2Pattern(name) {
    const a = gpt2(); if (!a || !a.pola[name]) return null;
    const bin = atob(a.pola[name]), T = a.T, M = []; let o = 0;
    for (let q = 0; q < T; q++) { const r = new Float64Array(T); for (let k = 0; k <= q; k++) r[k] = bin.charCodeAt(o++) / 255; M.push(r); }
    return M;
  }

  /* ---------------- gambar bersama ---------------- */
  const vir = (v) => Plot.rgb(Plot.cmap('viridis', Math.max(0, Math.min(1, v))));
  const lum = (v) => { const c = Plot.cmap('viridis', Math.max(0, Math.min(1, v))); return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]; };
  const hexRgb = (s) => { s = String(s).trim(); if (s.startsWith('#')) { const h = s.length === 4 ? s.slice(1).split('').map((c) => c + c).join('') : s.slice(1, 7); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; } const m = /rgba?\(([^)]+)\)/.exec(s); return m ? m[1].split(',').slice(0, 3).map((x) => +x) : [128, 128, 128]; };
  const mix = (a, b, t) => { const A = hexRgb(a), B = hexRgb(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(',')})`; };
  // skala divergen untuk pemulihan: 0 = latar panel, 1 = cyan, negatif = merah, > 1 sedikit lebih pekat
  const divColor = (v, th) => (v >= 0 ? mix(th.panel, th.cyan, Math.min(1.15, v) / 1.15) : mix(th.panel, th.red, Math.min(1, -v / 0.25)));
  const signColor = (v, mx, th) => (v >= 0 ? mix(th.panel, th.cyan, Math.min(1, v / mx)) : mix(th.panel, th.red, Math.min(1, -v / mx)));

  /* =====================================================================
     HERO — logit lens hidup untuk "Lily was very happy because"
     ===================================================================== */
  VAI.lab('hero-lens', (el) => {
    const cv = document.createElement('canvas'), cap = document.createElement('div');
    cv.setAttribute('aria-hidden', 'true'); el.appendChild(cv); cap.className = 'cap'; cap.textContent = 'logit lens dihitung langsung di browser · stories260K'; el.appendChild(cap);
    const m = model(), ids = m.tok.encode(LILY), r = m.run(ids, { capture: ['resid_pre', 'resid_post'] }), n = ids.length, she = m.tok.id(' she');
    const rows = [r.acts.resid_pre[0]].concat(r.acts.resid_post).map((A) => { const p = sm(m.lens(row(A, n - 1))), b = argmax(p); return { top: b, pTop: p[b], pShe: p[she] }; });
    const names = ['embed', 'blok 0', 'blok 1', 'blok 2', 'blok 3', 'blok 4'];
    const ctx = cv.getContext('2d'); let w = 0, h = 0, t0 = performance.now(), raf = 0;
    const draw = () => {
      const th = Plot.theme(), now = performance.now(), prog = Math.min(1, (now - t0) / 2600);
      ctx.save(); ctx.setTransform(Math.min(2, window.devicePixelRatio || 1), 0, 0, Math.min(2, window.devicePixelRatio || 1), 0, 0); ctx.clearRect(0, 0, w, h);
      const narrow = w < 420, top = 72, bot = h - 54, sx = narrow ? 64 : 92, gap = (bot - top) / 5;
      Plot.text(ctx, '"Lily was very happy because" → ?', 14, 22, { theme: th, size: narrow ? 12.5 : 14, weight: 700, color: th.ink });
      Plot.text(ctx, 'peluang ␣she di posisi akhir, dibaca di tiap lapis', 14, 38, { theme: th, size: 11.5, color: th.muted });
      ctx.strokeStyle = th.cyan; ctx.globalAlpha = 0.45; ctx.lineWidth = 7; ctx.lineCap = 'round'; ctx.beginPath(); ctx.moveTo(sx, bot + 8); ctx.lineTo(sx, top - 4); ctx.stroke(); ctx.globalAlpha = 1;
      const barX = sx + (narrow ? 70 : 96), barW = Math.max(40, w - barX - (narrow ? 50 : 64));
      rows.forEach((rw, i) => {
        const y = bot - i * gap, a = Math.max(0, Math.min(1, prog * 6.2 - i));
        Plot.text(ctx, names[i], sx - 14, y + 4, { theme: th, size: 11.5, align: 'right', color: th.muted });
        Plot.dot(ctx, sx, y, 6, a > 0 ? th.cyan : th.panel3 || th.line, th.bg);
        if (a <= 0) return;
        ctx.globalAlpha = a;
        const word = tk(rw.top), chipW = narrow ? 58 : 82, isShe = rw.top === she;
        ctx.fillStyle = isShe ? th.accent : th.panel2; Plot.rrect(ctx, sx + 12, y - 11, chipW, 22, 6); ctx.fill();
        Plot.text(ctx, Plot.fitText(ctx, [word, word.slice(0, 6) + '…'], chipW - 10, { theme: th, size: 12, mono: true }), sx + 12 + chipW / 2, y + 4, { theme: th, size: 12, mono: true, align: 'center', color: isShe ? th.bg : th.ink });
        ctx.fillStyle = th.panel2; Plot.rrect(ctx, barX, y - 6, barW, 12, 4); ctx.fill();
        ctx.fillStyle = th.accent; Plot.rrect(ctx, barX, y - 6, Math.max(1.5, barW * rw.pShe * a), 12, 4); ctx.fill();
        Plot.text(ctx, nf(rw.pShe, 3), barX + barW + 6, y + 4, { theme: th, size: 11.5, mono: true, color: th.ink2 });
        ctx.globalAlpha = 1;
      });
      ctx.restore();
      if (prog < 1) raf = requestAnimationFrame(draw);
    };
    const size = () => { const b = el.getBoundingClientRect(); w = b.width; h = b.height; const d = Math.min(2, window.devicePixelRatio || 1); cv.width = Math.round(w * d); cv.height = Math.round(h * d); draw(); };
    new ResizeObserver(size).observe(el); size();
    window.addEventListener('vai:theme', () => { cancelAnimationFrame(raf); draw(); });
  }, { eager: true });

  /* =====================================================================
     Lab: geometri residual 3D (V3 + VEC.pca)
     ===================================================================== */
  function geoData(ids, normalize) {
    const m = model(), r = m.run(ids, { capture: ['resid_pre', 'resid_post'] }), n = ids.length, pts = [r.acts.resid_pre[0]].concat(r.acts.resid_post);
    const X = [], norms = [0, 0, 0, 0, 0, 0], g = m.W.rmsFinal, fin = Array.from({ length: n }, (_, t) => argmax(r.at(t)));
    const rms = (v) => { let s = 0; for (let i = 0; i < D; i++) s += v[i] * v[i]; return Math.sqrt(s / D + 1e-5); };
    const cos = pts.map(() => new Float64Array(n));
    pts.forEach((A, li) => { for (let t = 0; t < n; t++) { const v = row(A, t), rr = rms(v); let nn = 0; for (let i = 0; i < D; i++) nn += v[i] * v[i]; norms[li] += Math.sqrt(nn) / n; X.push(Array.from(v, (x) => (normalize ? x / rr : x))); } });
    const target = (t) => fin[t];
    pts.forEach((A, li) => { for (let t = 0; t < n; t++) { const v = row(A, t), rr = rms(v), e = m.W.tok.subarray(target(t) * D, target(t) * D + D); let dp = 0, a2 = 0, b2 = 0; for (let i = 0; i < D; i++) { const x = (g[i] * v[i]) / rr; dp += x * e[i]; a2 += x * x; b2 += e[i] * e[i]; } cos[li][t] = dp / Math.sqrt(a2 * b2); } });
    const pca = VEC.pca(X, 3), sc = pca.scores.data, P = pts.map((_, li) => Array.from({ length: n }, (_, t) => [sc[(li * n + t) * 3], sc[(li * n + t) * 3 + 1], sc[(li * n + t) * 3 + 2]]));
    const tgtPt = (t) => { const e = Array.from(m.W.tok.subarray(target(t) * D, target(t) * D + D)), rr = rms(e); return pca.project(normalize ? e.map((x) => x / rr) : e); };
    return { ids, n, P, evr: pca.evr, norms, cos, fin, tgtPt };
  }
  VAI.lab('lab-geometri-residual-3d', (el) => {
    const { c, r } = kit(el), m = model();
    const v = V3.create(el.querySelector('.v3-host'), { height: 400, grid: false, camera: [6, 4, 8], help: 'Seret: putar · Scroll: zoom · Arahkan ke titik: nilai' });
    let G = null, sel = 0;
    const mini = Plot.mount(r('mini'), ({ ctx, w, h, theme: th }) => {
      if (!G) return;
      const half = w < 520 ? w : w / 2 - 8, two = w >= 520, n1 = 6, labs = ['emb', 'b0', 'b1', 'b2', 'b3', 'b4'];
      Plot.text(ctx, 'norma rata-rata (tanpa normalisasi)', 8, 14, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      const a1 = { x0: 26, x1: half - 10, y0: 26, y1: two ? h - 22 : h / 2 - 22 }, mx = Math.max(...G.norms), bw = (a1.x1 - a1.x0) / n1;
      G.norms.forEach((nv, i) => { const bh = ((a1.y1 - a1.y0 - 12) * nv) / mx; ctx.fillStyle = th.cyan; ctx.globalAlpha = 0.8; ctx.fillRect(a1.x0 + i * bw + 4, a1.y1 - bh, bw - 8, bh); ctx.globalAlpha = 1; Plot.text(ctx, nf(nv, 2), a1.x0 + i * bw + bw / 2, a1.y1 - bh - 3, { theme: th, size: 10, align: 'center', mono: true }); Plot.text(ctx, labs[i], a1.x0 + i * bw + bw / 2, a1.y1 + 13, { theme: th, size: 10.5, align: 'center' }); });
      const ox = two ? half + 16 : 0, oy = two ? 0 : h / 2;
      Plot.text(ctx, `cos(g⊙x̂, W_E[${tk(G.fin[sel])}]) · token ${tk(G.ids[sel])}`, ox + 8, oy + 14, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      const a2 = { x0: ox + 34, x1: (two ? w : w) - 12, y0: oy + 28, y1: oy + (two ? h : h / 2) - 22, w: 0, h: 0 }; a2.w = a2.x1 - a2.x0; a2.h = a2.y1 - a2.y0;
      const cs = G.cos.map((cc) => cc[sel]), lo = Math.min(0, ...cs), hi = Math.max(0.5, ...cs);
      const { sx, sy } = Plot.axes(ctx, a2, { x: [0, 5], y: [lo, hi], theme: th, xticks: [0, 1, 2, 3, 4, 5], xfmt: (x) => labs[x] || '', yticks: 3 });
      Plot.line(ctx, null, cs, sx, sy, { color: th.accent, width: 2.2 }); cs.forEach((cv, i) => Plot.dot(ctx, sx(i), sy(cv), 3.5, th.accent));
    }, { height: 170 });
    const build = () => {
      const lvl = +c('lvl').value, ids = G.ids, n = G.n, th = Plot.theme();
      r('lvl').textContent = ['embed', 'blok 0', 'blok 1', 'blok 2', 'blok 3', 'blok 4'][lvl];
      if (!v) return;
      v.clear();
      const T3 = v.THREE, box = new T3.Box3(), items = [];
      for (let t = 0; t < n; t++) {
        const col = vir(n === 1 ? 0.5 : t / (n - 1)), isSel = t === sel, path = [];
        for (let li = 0; li <= lvl; li++) {
          const p = G.P[li][t]; path.push(p); box.expandByPoint(new T3.Vector3(...p));
          items.push({ pos: p, color: isSel ? '--accent' : col, r: li === lvl ? (isSel ? 0.16 : 0.11) : 0.06, tip: `<b>${esc(tk(ids[t]))}</b> (posisi ${t}) · ${li === 0 ? 'embedding' : 'sesudah blok ' + (li - 1)}<br>cos ke W_E[${esc(tk(G.fin[t]))}] = ${nf(G.cos[li][t], 3)}` });
        }
        if (path.length > 1) v.tube(path, { radius: isSel ? 0.045 : 0.02, color: isSel ? '--accent' : col, opacity: isSel ? 1 : 0.6 });
        if ((n <= 12 && t > 0) || isSel) v.label(tk(ids[t]), [path[0][0], path[0][1] + 0.32, path[0][2]], { cls: 'plain small' });
      }
      v.spheres(items, { r: 0.08, onClick: (i) => { sel = Math.floor(i / (lvl + 1)); c('tok').value = String(sel); build(); info(); mini.redraw(); } });
      if (c('target').checked) {
        const tp = G.tgtPt(sel), end = G.P[lvl][sel]; box.expandByPoint(new T3.Vector3(...tp));
        v.sphere({ pos: tp, r: 0.13, color: '--yellow', tip: `arah token target <b>${esc(tk(G.fin[sel]))}</b> (baris W_E yang sama, diproyeksikan ke PC yang sama)` });
        v.line([end, tp], { color: '--yellow', dashed: true });
        v.label('target ' + tk(G.fin[sel]), [tp[0], tp[1] + 0.34, tp[2]], { cls: 'plain small' });
      }
      box.expandByScalar(0.25); v.fit(box, 0.72);
    };
    const info = () => {
      if (!G) return;
      const t = sel, cs = G.cos.map((cc) => cc[t]);
      r('info').innerHTML = `<h4>Token "${esc(tk(G.ids[t]))}" (posisi ${t})</h4><p class="m41-mini">Prediksi akhir model di posisi ini: <code>${esc(tk(G.fin[t]))}</code>. Cosine \\(g \\odot \\hat x\\) ke baris unembedding token itu per titik baca:</p><table class="m41-kv">${cs.map((cv, i) => `<tr><td>${i === 0 ? 'embedding' : 'sesudah blok ' + (i - 1)}</td><td>${nf(cv, 3)}</td></tr>`).join('')}</table>`;
      VAI.renderMath(r('info'));
    };
    const compute = () => {
      let ids = m.tok.encode(c('prompt').value || LILY);
      if (ids.length > 24) { ids = ids.slice(0, 24); VAI.toast('Prompt dipotong ke 24 token'); }
      G = geoData(ids, c('norm').checked);
      const sb = c('tok'); sb.innerHTML = ids.map((id, t) => `<option value="${t}">${t}: ${esc(tk(id))}</option>`).join('');
      sel = Math.min(sel, ids.length - 1); if (sel === 0 || sel >= ids.length) sel = ids.length - 1; sb.value = String(sel);
      const ev = G.evr.slice(0, 3), tot = ev.reduce((a, b) => a + b, 0);
      r('evr').textContent = `3 komponen utama menjelaskan ${nf(tot * 100, 1)}% variansi (${ev.map((x) => nf(x, 3)).join(' + ')}); sisanya tidak terlihat di layar.`;
      r('out').innerHTML = stat(nf(tot * 100, 1) + '%', 'variansi 3 PC', 'acc') + stat('×' + nf(G.norms[5] / G.norms[0], 1), 'pertumbuhan norma') + stat(nf(G.cos[5][ids.length - 1], 3), 'cos akhir ke target (posisi akhir)', 'cyan') + stat(G.n, 'token');
      mini.setHeight(mini.w < 520 ? 300 : 170); build(); info();
    };
    c('go').addEventListener('click', compute);
    c('prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter') compute(); });
    c('lvl').addEventListener('input', VAI.rafThrottle(build));
    c('tok').addEventListener('change', () => { sel = +c('tok').value; build(); info(); mini.redraw(); });
    c('norm').addEventListener('change', compute);
    c('target').addEventListener('change', build);
    compute();
  });

  /* =====================================================================
     Lab: logit lens
     ===================================================================== */
  VAI.lab('lab-logit-lens', (el) => {
    const { c, r } = kit(el), m = model(), names = ['embed', 'blok 0', 'blok 1', 'blok 2', 'blok 3', 'blok 4'];
    let S = null, selCol = 0, selRow = 5, geom = null;
    const cvT = r('tabel');
    const tab = Plot.mount(cvT, ({ ctx, w, theme: th }) => {
      if (!S) return;
      const hide = c('hide').checked, rowsIdx = hide ? [1, 2, 3, 4, 5] : [0, 1, 2, 3, 4, 5], mode = segVal(c('warna'));
      const lw = w < 560 ? 74 : 104, cw = Math.max(44, (w - lw - 6) / S.n), rh = 30, top = 30;
      geom = { lw, cw, rh, top, rowsIdx };
      S.ids.forEach((id, t) => { const x = lw + t * cw; Plot.text(ctx, Plot.fitText(ctx, [tk(id), tk(id).slice(0, 4) + '…'], cw - 4, { theme: th, size: 11.5, mono: true }), x + cw / 2, 18, { theme: th, size: 11.5, mono: true, align: 'center', color: t === selCol ? th.accent : th.ink2, weight: t === selCol ? 700 : 500 }); });
      rowsIdx.forEach((li, ri) => {
        const y = top + ri * rh;
        S.cell[li].forEach((ce, t) => {
          const x = lw + t * cw, val = mode === 'top' ? ce.pTop : ce.pBenar;
          ctx.fillStyle = vir(val); ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2);
          const s = tk(ce.top);
          Plot.text(ctx, Plot.fitText(ctx, [s, s.slice(0, 4) + '…'], cw - 6, { theme: th, size: 11.5, mono: true }), x + cw / 2, y + rh / 2 + 4, { theme: th, size: 11.5, mono: true, align: 'center', color: lum(val) > 140 ? '#111' : '#f4f4f4' });
        });
      });
      const H2 = rowsIdx.length * rh;
      ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.strokeRect(lw + selCol * cw + 1, top, cw - 2, H2);
      const ri = rowsIdx.indexOf(selRow); if (ri >= 0) { ctx.lineWidth = 3; ctx.strokeRect(lw + selCol * cw + 2, top + ri * rh + 2, cw - 4, rh - 4); }
      S.benar.forEach((id, t) => Plot.text(ctx, Plot.fitText(ctx, [tk(id), tk(id).slice(0, 4) + '…'], cw - 4, { theme: th, size: 10.5, mono: true }), lw + t * cw + cw / 2, top + H2 + 17, { theme: th, size: 10.5, mono: true, align: 'center', color: t === S.n - 1 ? th.accent : th.muted }));
      const sl = cvT.parentElement.scrollLeft;                                       // kolom label lengket
      ctx.fillStyle = th.bg; ctx.fillRect(sl, 0, lw - 2, top + H2 + 26);
      rowsIdx.forEach((li, ri) => Plot.text(ctx, li === 0 ? (w < 560 ? 'embed*' : 'embed (cermin)') : names[li], sl + lw - 6, top + ri * rh + rh / 2 + 4, { theme: th, size: 11, align: 'right', color: li === 0 ? th.red : th.ink2 }));
      Plot.text(ctx, 'token benar →', sl + lw - 6, top + H2 + 17, { theme: th, size: 10.5, align: 'right', color: th.muted });
    }, { height: 230 });
    const garis = Plot.mount(r('garis'), ({ ctx, w, h, theme: th }) => {
      if (!S) return;
      const a = Plot.area(w, h, { l: 44, r: 14, t: 26, b: 30 }), pb = S.cell.map((rw) => rw[selCol].pBenar), pt = S.cell.map((rw) => rw[selCol].pTop);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 5], y: [0, 1], theme: th, xticks: [0, 1, 2, 3, 4, 5], xfmt: (x) => ['emb', 'b0', 'b1', 'b2', 'b3', 'b4'][x] || '', yticks: [0, 0.25, 0.5, 0.75, 1] });
      Plot.line(ctx, null, pt, sx, sy, { color: th.cyan, width: 1.6, dash: [5, 4] });
      Plot.line(ctx, null, pb, sx, sy, { color: th.accent, width: 2.4 }); pb.forEach((v, i) => Plot.dot(ctx, sx(i), sy(v), 3.5, th.accent));
      Plot.legend(ctx, [{ label: `p(${tk(S.benar[selCol])}) = token benar`, color: th.accent }, { label: 'p token teratas', color: th.cyan, dash: [5, 4] }], a.x0 + 6, 14, th);
    }, { height: 190 });
    const info = () => {
      const ce = S.cell[selRow][selCol], p = S.P[selRow][selCol], top5 = LM.sample.top(p, 5);
      r('info').innerHTML = `<h4>${names[selRow]} · posisi ${selCol} "${esc(tk(S.ids[selCol]))}"</h4><p class="m41-mini">Token benar berikutnya: <code>${esc(tk(S.benar[selCol]))}</code>${selCol === S.n - 1 ? ' (prediksi akhir model)' : ''}, peringkat ${ce.rank}.</p><table class="m41-kv">${top5.map((t) => `<tr><td><code>${esc(tk(t.id))}</code></td><td>${nf(t.p, 3)}</td></tr>`).join('')}</table>`;
    };
    const run = (text) => {
      let ids = m.tok.encode(text);
      if (ids.length > 120) { ids = ids.slice(0, 120); VAI.toast('Prompt dipotong ke 120 token'); }
      S = lensData(ids); selCol = S.n - 1; selRow = 5;
      cvT.style.minWidth = Math.ceil((cvT.parentElement.clientWidth < 560 ? 74 : 104) + 44 * S.n + 6) + 'px';
      tab.setHeight(30 + 6 * 30 + 26); info(); garis.redraw();
      requestAnimationFrame(() => { cvT.parentElement.scrollLeft = cvT.parentElement.scrollWidth; });
      const embSame = S.cell[0].filter((ce, t) => ce.top === S.ids[t]).length;
      let first = -1; for (let li = 0; li < 6; li++) if (S.cell[li][S.n - 1].top === S.fin) { first = li; break; }
      const pFin = S.cell[5][S.n - 1].pBenar;
      r('out').innerHTML = stat(nf(pFin, 3), `p(${esc(tk(S.fin))}) di posisi akhir`, 'acc') + stat(first < 0 ? '–' : names[first], 'pertama kali jadi teratas') + stat(`${embSame}/${S.n}`, 'baris embed = token masukan', 'cyan') + stat(S.n, 'token');
    };
    cvT.parentElement.addEventListener('scroll', () => tab.redraw(), { passive: true });
    tab.canvas.addEventListener('click', (e) => {
      if (!S || !geom) return;
      const p = tab.pos(e), t = Math.floor((p.x - geom.lw) / geom.cw), ri = Math.floor((p.y - geom.top) / geom.rh);
      if (t < 0 || t >= S.n) return;
      selCol = t; if (ri >= 0 && ri < geom.rowsIdx.length) selRow = geom.rowsIdx[ri];
      tab.redraw(); garis.redraw(); info();
    });
    c('preset').addEventListener('change', () => { c('prompt').value = c('preset').value; run(c('preset').value); });
    c('go').addEventListener('click', () => run(c('prompt').value));
    c('prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(c('prompt').value); });
    c('warna').addEventListener('change', () => tab.redraw());
    c('hide').addEventListener('change', () => { if (c('hide').checked && selRow === 0) selRow = 1; tab.redraw(); info(); });
    run(c('prompt').value || LILY);
  });

  /* =====================================================================
     Lab: DLA
     ===================================================================== */
  const DLA_PRESET = [[LILY, ' she', ' he'], [TIM, ' she', ' he'], ['Once upon a time, there was a little kid named Lily. One day,', ' Lily', ' Tim']];
  VAI.lab('lab-dla', (el) => {
    const { c, r } = kit(el), m = model(); let R = null, label = '';
    const bars = Plot.mount(r('bars'), ({ ctx, w, h, theme: th }) => {
      if (!R) return;
      const a = { x0: 34, x1: w - 10, y0: 30, y1: h - 26 }, vals = R.comps.map((cc) => cc.v), mx = Math.max(0.5, ...vals.map(Math.abs)), lo0 = Math.min(0, ...vals), hi0 = Math.max(0, ...vals), pd = 0.14 * (hi0 - lo0 || 1), lo = lo0 - pd, hi = hi0 + pd;
      const sy = (v) => a.y0 + ((hi - v) / (hi - lo || 1)) * (a.y1 - a.y0), bw = (a.x1 - a.x0) / vals.length;
      Plot.text(ctx, Plot.fitText(ctx, [`DLA ke logit(${tk(R.ta)}) − logit(${tk(R.tb)}) · jumlah ${nf(R.total, 3)} = LD model ${nf(R.ld, 3)}`, `logit(${tk(R.ta)}) − logit(${tk(R.tb)}): jumlah ${nf(R.total, 3)} = LD ${nf(R.ld, 3)}`, `jumlah DLA ${nf(R.total, 3)} = LD ${nf(R.ld, 3)}`], w - 16, { theme: th, size: 12, weight: 650 }), 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.stroke();
      R.comps.forEach((cc, i) => {
        const x = a.x0 + i * bw + 3, y0 = sy(0), y1 = sy(cc.v);
        ctx.fillStyle = cc.k.startsWith('a') ? th.violet : cc.k.startsWith('m') ? th.green : th.cyan; ctx.globalAlpha = 0.85; ctx.fillRect(x, Math.min(y0, y1), bw - 6, Math.max(1, Math.abs(y1 - y0))); ctx.globalAlpha = 1;
        if (bw > 26) Plot.text(ctx, sg(cc.v, 2), x + (bw - 6) / 2, cc.v >= 0 ? y1 - 4 : y1 + 12, { theme: th, size: 10, align: 'center', mono: true });
        Plot.text(ctx, cc.k, x + (bw - 6) / 2, a.y1 + 16, { theme: th, size: 10.5, align: 'center' });
      });
      void mx;
    }, { height: 210 });
    const heads = Plot.mount(r('heads'), ({ ctx, w, h, theme: th }) => {
      if (!R) return;
      const lw = 58, top = 34, cw = (w - lw - 8) / H, rh = (h - top - 8) / L, mx = Math.max(0.3, ...R.heads.flat().map(Math.abs));
      Plot.text(ctx, 'DLA per head (W_O·z ke arah selisih)', 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      for (let hh = 0; hh < H; hh++) Plot.text(ctx, 'h' + hh, lw + hh * cw + cw / 2, top - 4, { theme: th, size: 10.5, align: 'center', mono: true });
      R.heads.forEach((rw, l) => {
        Plot.text(ctx, 'lapis ' + l, lw - 6, top + l * rh + rh / 2 + 4, { theme: th, size: 11, align: 'right' });
        rw.forEach((v, hh) => { const x = lw + hh * cw, y = top + l * rh; ctx.fillStyle = signColor(v, mx, th); ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2); if (cw > 40) Plot.text(ctx, sg(v, 2), x + cw / 2, y + rh / 2 + 4, { theme: th, size: cw > 52 ? 11 : 9.5, align: 'center', mono: true, color: th.ink }); });
      });
    }, { height: 200 });
    const compute = () => {
      const pv = c('preset').value; show(r('kustom'), pv === 'kustom');
      let prompt, a, b;
      if (pv === 'kustom') { prompt = c('prompt').value; a = c('ta').value; b = c('tb').value; } else [prompt, a, b] = DLA_PRESET[+pv];
      const ta = m.tok.id(a), tb = m.tok.id(b);
      if (ta < 0 || tb < 0) { r('info').innerHTML = `<p class="m41-mini">Token ${esc(JSON.stringify(ta < 0 ? a : b))} tidak ada sebagai satu token di vocab 512. Coba dengan spasi depan, mis. " she".</p>`; return; }
      const ids = m.tok.encode(prompt).slice(0, 256);
      R = Object.assign(dlaData(ids, ta, tb), { ta, tb }); label = prompt;
      const flat = []; R.heads.forEach((rw, l) => rw.forEach((v, hh) => flat.push([l + '.' + hh, v]))); flat.sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]));
      r('info').innerHTML = `<h4>Skala beku s = ${nf(R.s, 4)}</h4><p class="m41-mini">Prompt: "${esc(label)}". Lima head dengan |DLA| terbesar:</p><table class="m41-kv">${flat.slice(0, 5).map(([k, v]) => `<tr><td>head ${k}</td><td>${sg(v, 3)}</td></tr>`).join('')}</table>`;
      r('out').innerHTML = stat(nf(R.total, 5), 'jumlah 11 DLA', 'acc') + stat(nf(R.ld, 5), 'selisih logit model') + stat(nf(Math.abs(R.total - R.ld), 6), '|selisih|', 'cyan') + stat(flat[0][0] + ' ' + sg(flat[0][1], 2), 'head terbesar');
      bars.redraw(); heads.redraw();
    };
    c('preset').addEventListener('change', compute);
    c('go').addEventListener('click', compute);
    compute();
  });

  /* =====================================================================
     Lab: ablasi head
     ===================================================================== */
  VAI.lab('lab-ablasi-head', (el) => {
    const { c, r } = kit(el), m = model(), ids = m.tok.encode(LILY), she = m.tok.id(' she'), he = m.tok.id(' he');
    const sel = new Set(); let ready = false, busy = null, base = null, res = null, ldBg = {}, greedy = { clean: '', abl: '' }, geomK = null, token = 0;
    const clean = m.run(ids), pClean = sm(clean.last()), ldClean = clean.last()[she] - clean.last()[he];
    const setProg = (f) => { r('prog').firstElementChild.style.width = Math.round(f * 100) + '%'; };
    const kisi = Plot.mount(r('kisi'), ({ ctx, w, h, theme: th }) => {
      const mode = segVal(c('mode')), latar = segVal(c('latar')), lw = 40, top = 32, cw = (w - lw - 8) / H, rh = (h - top - 10) / L;
      geomK = { lw, top, cw, rh };
      const vals = latar === 'loss' ? DLOSS[mode] : ldBg[mode];
      Plot.text(ctx, latar === 'loss' ? `Δloss korpus satu head (${mode === 'zero' ? 'nol' : mode === 'mean' ? 'rata-rata' : 'resample'}), praterhitung` : (vals ? 'Δ LD she − he satu head, dihitung di browser' : 'Δ LD sedang dihitung…'), 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      for (let hh = 0; hh < H; hh++) Plot.text(ctx, 'h' + hh, lw + hh * cw + cw / 2, top - 4, { theme: th, size: 10.5, align: 'center', mono: true });
      for (let l = 0; l < L; l++) {
        Plot.text(ctx, 'L' + l, lw - 8, top + l * rh + rh / 2 + 4, { theme: th, size: 11, align: 'right', mono: true });
        for (let hh = 0; hh < H; hh++) {
          const x = lw + hh * cw, y = top + l * rh, v = vals ? vals[l * H + hh] : 0;
          ctx.fillStyle = latar === 'loss' ? vir(Math.max(0, v) / 0.065) : signColor(v, 1.2, th); ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2);
          if (vals && cw > 34) Plot.text(ctx, latar === 'loss' ? nf(v, 3) : sg(v, 2), x + cw / 2, y + rh / 2 + 4, { theme: th, size: cw > 52 ? 11 : 9.5, align: 'center', mono: true, color: latar === 'loss' ? (lum(Math.max(0, v) / 0.065) > 140 ? '#111' : '#f4f4f4') : th.ink });
          if (sel.has(l * H + hh)) { ctx.strokeStyle = th.accent; ctx.lineWidth = 3; ctx.strokeRect(x + 2.5, y + 2.5, cw - 5, rh - 5); }
        }
      }
    }, { height: 230 });
    const dist = Plot.mount(r('dist'), ({ ctx, w, h, theme: th }) => {
      const pa = res ? res.p : pClean, ids6 = [she, he]; LM.sample.top(pa, 8).forEach((t) => { if (!ids6.includes(t.id) && ids6.length < 6) ids6.push(t.id); });
      Plot.text(ctx, 'p(token berikutnya) sesudah "…happy because"', 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.legend(ctx, [{ label: 'model utuh', color: th.muted, mark: 'box' }, { label: 'sesudah ablasi', color: th.accent, mark: 'box' }], w < 460 ? 8 : w - 250, w < 460 ? 34 : 16, th);
      const top = w < 460 ? 44 : 30, lw = 70, bw = w - lw - 60, rh = (h - top - 6) / ids6.length;
      ids6.forEach((id, i) => {
        const y = top + i * rh; Plot.text(ctx, tk(id), lw - 8, y + rh / 2 + 4, { theme: th, size: 12, align: 'right', mono: true, color: th.ink2 });
        ctx.fillStyle = th.muted; ctx.globalAlpha = 0.45; ctx.fillRect(lw, y + 3, bw * pClean[id], rh / 2 - 3); ctx.globalAlpha = 0.9;
        ctx.fillStyle = th.accent; ctx.fillRect(lw, y + rh / 2, Math.max(1, bw * pa[id]), rh / 2 - 3); ctx.globalAlpha = 1;
        Plot.text(ctx, nf(pa[id], 3), lw + bw * Math.max(pa[id], pClean[id]) + 6, y + rh / 2 + 5, { theme: th, size: 11, mono: true });
      });
    }, { height: 200 });
    const greedyText = (set, mode) => {
      let seq = ids.slice();
      for (let k = 0; k < 20; k++) { const ctx = mode === 'zero' || !set.length ? null : promptCtx(seq); const lg = runAblated(seq, set, mode, ctx).last(); seq.push(argmax(lg)); }
      return m.tok.decode(seq.slice(ids.length));
    };
    const readout = () => {
      const C = CORP, setArr = [...sel];
      const loss = res ? res.loss : C ? C.loss : null, d = loss != null && C ? loss - C.loss : 0, p = res ? res.p : pClean, ld = res ? res.ld : ldClean, top = argmax(p);
      r('out').innerHTML = stat(loss == null ? '…' : nf(loss, 4), 'loss korpus (nat/token)', 'acc') + stat(loss == null ? '…' : `${sg(d, 4)} (${sg((100 * d) / C.loss, 1)}%)`, 'Δ terhadap model utuh') + stat(sg(ld, 3), 'LD she − he', ld < 0 ? 'bad' : 'cyan') + stat(`${esc(tk(top))} ${nf(p[top], 3)}`, 'token teratas') + stat(setArr.length ? setArr.map((i) => `${Math.floor(i / H)}.${i % H}`).join(', ') : '—', 'head diablasi');
      const g = res && res.greedy != null ? res.greedy : greedy.clean;
      r('info').innerHTML = `<h4>Teks greedy 20 token</h4><p class="m41-greedy">"…happy because<b>${esc(g)}</b>"</p><p class="m41-mini">Teks greedy hanya berubah bila token teratas berubah, jadi ablasi yang menurunkan p(␣she) dari 0,576 ke 0,340 tidak terlihat di teks. Lihat distribusi di kiri. ${segVal(c('mode')) === 'resample' ? 'Resample: z dari cerita korpus (i + 4) mod 8; untuk prompt ini dipakai cerita ke-5 di posisi yang sama.' : segVal(c('mode')) === 'mean' ? 'Rata-rata: z head atas 1.289 posisi korpus uji.' : ''}</p>`;
    };
    const computeBg = (mode) => {
      if (ldBg[mode] || !ready) return;
      const ctx = mode === 'zero' ? null : promptCtx(ids), out = [];
      for (let l = 0; l < L; l++) for (let hh = 0; hh < H; hh++) { const lg = runAblated(ids, [{ l, h: hh }], mode, ctx).last(); out.push(lg[she] - lg[he] - ldClean); }
      ldBg[mode] = out;
    };
    const recompute = () => {
      if (busy) busy.cancel();
      const mode = segVal(c('mode')), set = [...sel].map((i) => ({ l: Math.floor(i / H), h: i % H })), my = ++token;
      if (!set.length) { res = null; setProg(1); readout(); dist.redraw(); kisi.redraw(); return; }
      const lgP = runAblated(ids, set, mode, mode === 'zero' ? null : promptCtx(ids)).last(), p = sm(lgP);
      res = { p, ld: lgP[she] - lgP[he], loss: null, greedy: argmax(p) === argmax(pClean) ? greedy.clean : null };
      dist.redraw(); kisi.redraw(); readout(); setProg(0);
      busy = job(() => corpusLossGen(set, mode), { budget: 24, step: setProg, done: (loss) => { if (my !== token) return; res.loss = loss; setProg(1); if (res.greedy == null) res.greedy = greedyText(set, mode); readout(); } });
    };
    kisi.canvas.addEventListener('click', (e) => {
      if (!geomK) return;
      const p = kisi.pos(e), hh = Math.floor((p.x - geomK.lw) / geomK.cw), l = Math.floor((p.y - geomK.top) / geomK.rh);
      if (hh < 0 || hh >= H || l < 0 || l >= L) return;
      const k = l * H + hh; if (sel.has(k)) sel.delete(k); else sel.add(k);
      if (ready) recompute(); else kisi.redraw();
    });
    const preset = (arr) => { sel.clear(); arr.forEach((k) => sel.add(k)); if (ready) recompute(); else kisi.redraw(); };
    c('p42').addEventListener('click', () => preset([4 * H + 2, 4 * H + 0]));
    c('p4').addEventListener('click', () => preset([0, 1, 2, 3, 4, 5, 6, 7].map((hh) => 4 * H + hh)));
    c('reset').addEventListener('click', () => preset([]));
    c('mode').addEventListener('change', () => { if (segVal(c('latar')) === 'ld') computeBg(segVal(c('mode'))); kisi.redraw(); if (ready) recompute(); });
    c('latar').addEventListener('change', () => { computeBg(segVal(c('mode'))); kisi.redraw(); });
    greedy.clean = m.tok.decode(LM.generate(m, ids, { steps: 20, temperature: 0 }).ids.slice(ids.length));
    readout(); r('info').insertAdjacentHTML('afterbegin', '<p class="m41-mini" data-role="wait">Menyiapkan aktivasi korpus (8 cerita)…</p>');
    corpusAsync(setProg, () => { ready = true; base = CORP.loss; void base; computeBg('zero'); setProg(1); readout(); kisi.redraw(); if (sel.size) recompute(); });
  });

  /* =====================================================================
     Lab: activation patching
     ===================================================================== */
  const PAIRS = { A: [LILY, TIM, ' she', ' he'], B: ['Once upon a time, there was a little kid named Lily. One day,', 'Once upon a time, there was a little kid named Tim. One day,', ' Lily', ' Tim'] };
  VAI.lab('lab-patching', (el) => {
    const { c, r } = kit(el), m = model(); let S = null, grid = null, busy = null, selCell = null, geomP = null, err = '';
    const setProg = (f) => { r('prog').firstElementChild.style.width = Math.round(f * 100) + '%'; };
    const cvP = r('peta');
    const peta = Plot.mount(cvP, ({ ctx, w, h, theme: th }) => {
      if (err) { Plot.text(ctx, err, 10, 24, { theme: th, size: 12.5, color: th.red }); return; }
      if (!S || !grid) return;
      const gran = segVal(c('gran')), metrik = segVal(c('metrik')), val = (cell) => (cell == null ? null : metrik === 'norm' ? cell.norm : cell.ld);
      const lo = metrik === 'norm' ? null : Math.min(S.ldr, S.ldc), hi = metrik === 'norm' ? null : Math.max(S.ldr, S.ldc);
      const col = (v) => (v == null ? th.panel2 : metrik === 'norm' ? divColor(v, th) : divColor((v - lo) / (hi - lo || 1), th));
      if (gran === 'head') {
        const half = w >= 560 ? (w - 24) / 2 : w, two = w >= 560, lw = 30, top = 44;
        ['posisi akhir', 'semua posisi'].forEach((ttl, gi) => {
          const ox = two ? gi * (half + 24) : 0, oy = two ? 0 : gi * (h / 2), cw = (half - lw - 6) / H, rh = ((two ? h : h / 2) - top - 8) / L;
          Plot.text(ctx, `z per head, tambal di ${ttl}`, ox + 8, oy + 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
          for (let hh = 0; hh < H; hh++) Plot.text(ctx, 'h' + hh, ox + lw + hh * cw + cw / 2, oy + top - 6, { theme: th, size: 10.5, align: 'center', mono: true });
          for (let l = 0; l < L; l++) {
            Plot.text(ctx, 'L' + l, ox + lw - 6, oy + top + l * rh + rh / 2 + 4, { theme: th, size: 11, align: 'right', mono: true });
            for (let hh = 0; hh < H; hh++) {
              const cell = grid[gi][l * H + hh], v = val(cell), x = ox + lw + hh * cw, y = oy + top + l * rh;
              ctx.fillStyle = col(v); ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2);
              if (v != null && cw > 34) Plot.text(ctx, metrik === 'norm' ? nf(v, 2) : sg(v, 1), x + cw / 2, y + rh / 2 + 4, { theme: th, size: cw > 50 ? 11 : 9.5, align: 'center', mono: true, color: th.ink });
              if (selCell && selCell.g === gi && selCell.i === l * H + hh) { ctx.strokeStyle = th.accent; ctx.lineWidth = 3; ctx.strokeRect(x + 2, y + 2, cw - 4, rh - 4); }
            }
          }
          if (gi === 0) geomP = { gran, half, two, lw, top, cw, rh, hh: h };
        });
        return;
      }
      const rows = gran === 'resid' ? RES_ROWS : KOMP_ROWS, sempit = w < 460, lw = sempit ? 50 : w < 560 ? 92 : 112, cw = Math.max(sempit ? 18 : 30, (w - lw - 8) / S.T), top = 40, rh = (h - top - 8) / rows.length;
      geomP = { gran, lw, cw, top, rh, rows };
      S.ic.forEach((id, t) => {
        const x = lw + t * cw, fit = (s) => Plot.fitText(ctx, [s, s.slice(0, 4) + '…', s.slice(0, 2) + '…'], Math.max(cw - 3, 34), { theme: th, size: 11, mono: true });
        if (S.beda[t]) { Plot.text(ctx, fit(tk(S.ic[t])), x + cw / 2, 15, { theme: th, size: 11, mono: true, align: 'center', color: th.cyan, weight: 700 }); Plot.text(ctx, fit(tk(S.ir[t])), x + cw / 2, 29, { theme: th, size: 11, mono: true, align: 'center', color: th.red, weight: 700 }); ctx.fillStyle = th.accent; ctx.fillRect(x + 4, 33, cw - 8, 2); }
        else if (cw >= 30 || t === S.T - 1) Plot.text(ctx, fit(tk(id)), x + cw / 2, 22, { theme: th, size: 11, mono: true, align: 'center', color: th.ink2 });
      });
      let arrowRow = -1;
      rows.forEach((rd, ri) => {
        const y = top + ri * rh;
        for (let t = 0; t < S.T; t++) {
          const cell = grid[ri] && grid[ri][t], v = val(cell), x = lw + t * cw;
          ctx.fillStyle = col(v); ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2);
          if (v != null && cw > 40 && rh > 16) Plot.text(ctx, metrik === 'norm' ? nf(v, 2) : sg(v, 1), x + cw / 2, y + rh / 2 + 4, { theme: th, size: 10.5, align: 'center', mono: true, color: th.ink });
          if (selCell && selCell.ri === ri && selCell.t === t) { ctx.strokeStyle = th.accent; ctx.lineWidth = 3; ctx.strokeRect(x + 2, y + 2, cw - 4, rh - 4); }
        }
        const last = grid[ri] && grid[ri][S.T - 1];
        if (arrowRow < 0 && gran === 'resid' && last && (segVal(c('dir')) === 'denoise' ? last.norm >= 0.5 : last.norm <= 0.5)) arrowRow = ri;
      });
      const sl = cvP.parentElement.scrollLeft;                                         // kolom label lengket
      ctx.fillStyle = th.bg; ctx.fillRect(sl, 0, lw - 2, h);
      rows.forEach((rd, ri) => Plot.text(ctx, sempit ? rd.short : rd.label, sl + lw - 6, top + ri * rh + rh / 2 + 4, { theme: th, size: 11, align: 'right', color: th.ink2 }));
      if (arrowRow >= 0) {                                                             // panah saja; keterangan "informasi tiba" ada di caption (review M41: kotak teks dulu menutupi sel baris di atasnya)
        const x = lw + (S.T - 1) * cw, y = top + arrowRow * rh + rh / 2, ty = y - rh * 0.95;
        Plot.arrow(ctx, x - 6, ty - 3, x + 4, y - 4, th.yellow, 8, 2);
      }
    }, { height: 250 });
    const detail = Plot.mount(r('detail'), ({ ctx, w, h, theme: th }) => {
      if (!S || err) return;
      if (selCell && selCell.head != null) {
        const l = selCell.l, hh = selCell.head, A = patternRow(S.rc.acts, l, hh, S.T - 1), lw = 8, bw = (w - lw - 8) / S.T;
        Plot.text(ctx, `pola head ${l}.${hh} dari posisi akhir (run bersih)`, 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
        const top = 28, bh = h - top - 34;
        for (let t = 0; t < S.T; t++) { const x = lw + t * bw, hh2 = bh * A[t]; ctx.fillStyle = th.violet; ctx.globalAlpha = 0.85; ctx.fillRect(x + 2, top + bh - hh2, bw - 4, Math.max(1, hh2)); ctx.globalAlpha = 1; if (bw > 30) Plot.text(ctx, nf(A[t], 2), x + bw / 2, top + bh - hh2 - 3, { theme: th, size: 10, align: 'center', mono: true }); Plot.text(ctx, Plot.fitText(ctx, [tk(S.ic[t]), tk(S.ic[t]).slice(0, 3)], bw - 2, { theme: th, size: 10, mono: true }), x + bw / 2, h - 8, { theme: th, size: 10, align: 'center', mono: true }); }
        return;
      }
      const lgT = selCell ? selCell.lg : null, rows = [['bersih', sm(S.rc.last())], ['rusak', sm(S.rr.last())]].concat(lgT ? [['tambal', sm(lgT)]] : []);
      Plot.text(ctx, selCell ? `peluang ${tk(S.ta)} dan ${tk(S.tb)} (sel terpilih)` : `peluang ${tk(S.ta)} dan ${tk(S.tb)} · klik sel untuk run tambal`, 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      const top = 30, lw = 64, rh = (h - top - 6) / rows.length;
      ctx.save(); ctx.font = `500 11px ${th.mono}`; const tw = Math.max(...rows.map(([, p]) => ctx.measureText(`${tk(S.ta)} ${nf(p[S.ta], 3)} · ${tk(S.tb)} ${nf(p[S.tb], 3)}`).width)); ctx.restore();
      const bw = Math.max(30, w - lw - tw - 14);
      rows.forEach(([nm, p], i) => {
        const y = top + i * rh; Plot.text(ctx, nm, lw - 8, y + rh / 2 + 4, { theme: th, size: 12, align: 'right', color: th.ink2 });
        ctx.fillStyle = th.cyan; ctx.fillRect(lw, y + 3, bw * p[S.ta], rh / 2 - 4); ctx.fillStyle = th.red; ctx.fillRect(lw, y + rh / 2, bw * p[S.tb], rh / 2 - 4);
        Plot.text(ctx, `${tk(S.ta)} ${nf(p[S.ta], 3)} · ${tk(S.tb)} ${nf(p[S.tb], 3)}`, lw + bw * Math.max(p[S.ta], p[S.tb]) + 6, y + rh / 2 + 4, { theme: th, size: 11, mono: true });
      });
    }, { height: 170 });
    const readout = () => {
      if (!S) { r('out').innerHTML = ''; return; }
      const v = selCell ? (segVal(c('metrik')) === 'norm' ? nf(selCell.norm, 4) : sg(selCell.ld, 3)) : '—';
      r('out').innerHTML = stat(sg(S.ldc, 4), 'LD bersih', 'cyan') + stat(sg(S.ldr, 4), 'LD rusak', 'bad') + stat(v, selCell ? 'sel terpilih' : 'klik sel', 'acc') + stat(S.T, 'token per prompt');
    };
    const start = () => {
      if (busy) busy.cancel(); selCell = null; err = '';
      const pair = c('pair').value; show(r('kustom'), pair === 'kustom');
      let cl, co, a, b;
      if (pair === 'kustom') { cl = c('clean').value; co = c('corrupt').value; const parts = c('ab').value.split('|').map((s) => s.replace(/\s+$/, '').replace(/^\s+/, (x) => (x.length ? ' ' : ''))); a = parts[0] || ' she'; b = parts[1] || ' he'; } else [cl, co, a, b] = PAIRS[pair];
      const s = patchSetup(cl, co, a, b);
      if (s.err) { S = null; err = s.err; peta.redraw(); detail.redraw(); readout(); r('info').innerHTML = ''; return; }
      S = s;
      const gran = segVal(c('gran')), dir = segVal(c('dir'));
      { const cwW = cvP.parentElement.clientWidth, sp = cwW < 460; cvP.style.minWidth = gran === 'head' ? '' : Math.ceil((sp ? 50 : cwW < 560 ? 92 : 112) + (sp ? 18 : 30) * S.T + 8) + 'px'; }
      peta.setHeight(gran === 'resid' ? 40 + 6 * 32 + 8 : gran === 'komp' ? 40 + 10 * 24 + 8 : (cvP.parentElement.clientWidth >= 560 ? 44 + 5 * 30 + 8 : 2 * (44 + 5 * 28 + 8)));
      const cells = [];
      if (gran === 'head') { grid = [new Array(40).fill(null), new Array(40).fill(null)]; for (let gi = 0; gi < 2; gi++) for (let k = 0; k < 40; k++) cells.push([gi, k]); }
      else { const rows = gran === 'resid' ? RES_ROWS : KOMP_ROWS; grid = rows.map(() => new Array(S.T).fill(null)); rows.forEach((_, ri) => { for (let t = 0; t < S.T; t++) cells.push([ri, t]); }); }
      r('info').innerHTML = `<h4>${dir === 'denoise' ? 'Denoising' : 'Noising'}</h4><p class="m41-mini">${dir === 'denoise' ? 'Jalankan prompt rusak; tiap sel menambal satu aktivasi dari run bersih. Nilai 1 = perilaku bersih pulih penuh: titik itu cukup membawa informasinya.' : 'Jalankan prompt bersih; tiap sel menambal satu aktivasi dari run rusak. Nilai turun ke 0 = perilaku rusak: titik itu perlu.'} Rumus: (LD tambal − LD rusak) / (LD bersih − LD rusak).</p>`;
      readout(); detail.redraw();
      let done = 0;
      requestAnimationFrame(() => { cvP.parentElement.scrollLeft = cvP.parentElement.scrollWidth; });
      busy = job(function* () {
        for (const [i, j] of cells) {
          if (gran === 'head') grid[i][j] = patchCell(S, { layer: Math.floor(j / H), head: j % H, all: i === 1 }, null, dir);
          else grid[i][j] = patchCell(S, (gran === 'resid' ? RES_ROWS : KOMP_ROWS)[i], j, dir);
          done++; yield done / cells.length;
        }
      }, { budget: 12, step: (f) => { setProg(f); peta.redraw(); }, done: () => { setProg(1); peta.redraw(); } });
    };
    cvP.parentElement.addEventListener('scroll', () => peta.redraw(), { passive: true });
    cvP.addEventListener('click', (e) => {
      if (!S || !grid || !geomP) return;
      const p = peta.pos(e);
      if (geomP.gran === 'head') {
        const { half, two, lw, top, cw, rh } = geomP, gi = two ? (p.x > half + 12 ? 1 : 0) : p.y > peta.h / 2 ? 1 : 0, ox = two ? gi * (half + 24) : 0, oy = two ? 0 : gi * (peta.h / 2);
        const hh = Math.floor((p.x - ox - lw) / cw), l = Math.floor((p.y - oy - top) / rh);
        if (hh < 0 || hh >= H || l < 0 || l >= L || !grid[gi][l * H + hh]) return;
        const cell = grid[gi][l * H + hh]; selCell = Object.assign({ g: gi, i: l * H + hh, l, head: hh }, cell);
      } else {
        const t = Math.floor((p.x - geomP.lw) / geomP.cw), ri = Math.floor((p.y - geomP.top) / geomP.rh);
        if (t < 0 || t >= S.T || ri < 0 || ri >= geomP.rows.length || !grid[ri][t]) return;
        selCell = Object.assign({ ri, t }, grid[ri][t]);
      }
      peta.redraw(); detail.redraw(); readout();
      const top5 = LM.sample.top(sm(selCell.lg), 5), lab = selCell.head != null ? `z head ${selCell.l}.${selCell.head} (${selCell.g ? 'semua posisi' : 'posisi akhir'})` : `${geomP.rows[selCell.ri].label}, posisi ${selCell.t} "${tk(S.ic[selCell.t])}"`;
      r('info').innerHTML = `<h4>Run tambal: ${esc(lab)}</h4><p class="m41-mini">Pemulihan ${nf(selCell.norm, 4)}; LD ${sg(selCell.ld, 3)} (bersih ${sg(S.ldc, 3)}, rusak ${sg(S.ldr, 3)}). Lima token teratas run tambal:</p><table class="m41-kv">${top5.map((t) => `<tr><td><code>${esc(tk(t.id))}</code></td><td>${nf(t.p, 3)}</td></tr>`).join('')}</table>`;
    });
    c('pair').addEventListener('change', start);
    c('go').addEventListener('click', start);
    ['dir', 'gran'].forEach((k) => c(k).addEventListener('change', start));
    c('metrik').addEventListener('change', () => { peta.redraw(); readout(); });
    start();
  });

  /* =====================================================================
     Lab: probe linear + tugas kontrol (training live)
     ===================================================================== */
  VAI.lab('lab-probing', (el) => {
    const { c, r } = kit(el), names = ['embed', 'blok 0', 'blok 1', 'blok 2', 'blok 3', 'blok 4'];
    const hasil = { asli: new Array(6).fill(null), kontrol: new Array(6).fill(null) };
    let ready = false, queue = [], cur = null, running = false, paused = false, visible = true, curve = null, lastAsli = null;
    const setProg = (f) => { r('prog').firstElementChild.style.width = Math.round(f * 100) + '%'; };
    const batang = Plot.mount(r('batang'), ({ ctx, w, h, theme: th }) => {
      const mlp = segVal(c('probe')) === 'mlp', P = ready ? probeData() : null, a = Plot.area(w, h, { l: 78, r: 12, t: w < 520 ? 56 : 40, b: 52 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 6], y: [0.7, 1.0], theme: th, xticks: [], yticks: [0.7, 0.8, 0.9, 1.0] });
      void sx;
      Plot.text(ctx, mlp ? 'akurasi uji · probe MLP-256 (rekaman Python, scikit-learn)' : 'akurasi uji · probe linear (dilatih di browser)', 8, 14, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.legendWrap(ctx, [{ label: 'tugas asli', color: th.accent, mark: 'box' }, { label: 'tugas kontrol', color: th.violet, mark: 'box' }].concat(c('base').checked ? [{ label: 'baseline mayoritas', color: th.yellow, dash: [5, 4] }] : []), w < 520 ? 8 : a.x0 + 4, 32, w < 520 ? w - 16 : a.w, th);
      const bw = a.w / 6;
      for (let i = 0; i < 6; i++) {
        const va = mlp ? MLP_REK.asli[i] : hasil.asli[i] && hasil.asli[i].accTe, vk = mlp ? MLP_REK.kontrol[i] : hasil.kontrol[i] && hasil.kontrol[i].accTe, x = a.x0 + i * bw;
        [[va, th.accent, 0], [vk, th.violet, 1]].forEach(([v, col, k]) => { if (v == null) return; const y = sy(Math.max(0.7, v)); ctx.fillStyle = col; ctx.globalAlpha = 0.88; ctx.fillRect(x + bw * 0.14 + k * bw * 0.37, y, bw * 0.33, a.y1 - y); ctx.globalAlpha = 1; if (bw > 50) Plot.text(ctx, nf(v, 3), x + bw * 0.14 + k * bw * 0.37 + bw * 0.165, y - 3, { theme: th, size: 9.5, align: 'center', mono: true }); });
        if (+c('titik').value === i) { ctx.strokeStyle = th.line2; ctx.setLineDash([3, 3]); ctx.strokeRect(x + 2, a.y0, bw - 4, a.h); ctx.setLineDash([]); }
        Plot.text(ctx, w < 520 ? ['emb', 'b0', 'b1', 'b2', 'b3', 'b4'][i] : names[i], x + bw / 2, a.y1 + 15, { theme: th, size: 11, align: 'center' });
        if (va != null && vk != null) Plot.text(ctx, sg(va - vk, 3), x + bw / 2, a.y1 + 31, { theme: th, size: 10.5, align: 'center', mono: true, color: va - vk >= 0 ? th.green : th.red });
      }
      Plot.text(ctx, 'selektivitas →', a.x0 - 6, a.y1 + 31, { theme: th, size: 10, align: 'right', color: th.muted });
      if (!mlp && !hasil.asli.some(Boolean) && !hasil.kontrol.some(Boolean)) (ready ? (w < 520 ? ['Belum dilatih: tekan', '"Latih semua titik" (±5–10 detik)'] : ['Belum dilatih: tekan "Latih semua titik" (12 probe, ±5–10 detik) atau latih satu titik.']) : ['Menyiapkan aktivasi korpus…']).forEach((ln, k) => Plot.text(ctx, ln, a.x0 + a.w / 2, a.y0 + a.h * 0.3 + k * 16, { theme: th, size: 12, align: 'center', color: th.ink2 }));
      if (c('base').checked && P) { const y = sy(P.maj); ctx.strokeStyle = th.yellow; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(a.x0, y); ctx.lineTo(a.x1, y); ctx.stroke(); ctx.setLineDash([]); }
      Plot.text(ctx, 'sumbu y mulai 0,70', a.x1, a.y1 + 46, { theme: th, size: 10, align: 'right', color: th.muted });
    }, { height: 280 });
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, h, theme: th }) => {
      const a = Plot.area(w, h, { l: 44, r: 10, t: 24, b: 40 }), ys = curve ? curve.y : [], mx = ys.length ? Math.max(...ys) : 0.7;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 500], y: [0, Math.max(0.6, mx * 1.05)], theme: th, xticks: [0, 250, 500], yticks: 3, xlabel: 'epoch' });
      Plot.text(ctx, curve ? `loss latih · ${curve.label}` : 'loss latih (belum dilatih)', 8, 14, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      if (ys.length) Plot.line(ctx, ys.map((_, i) => i + 1), ys, sx, sy, { color: curve.task === 'asli' ? th.accent : th.violet, width: 2 });
    }, { height: 190 });
    const pita = Plot.mount(r('pita'), ({ ctx, w, h, theme: th }) => {
      if (!ready) { Plot.text(ctx, 'menyiapkan aktivasi…', 8, 18, { theme: th, size: 12 }); return; }
      const P = probeData(), te = P.idxTe.filter((i) => P.story[i] === 6), res = hasil.asli[+c('titik').value];
      Plot.text(ctx, res ? `cerita uji 1 · ${names[+c('titik').value]} · merah = salah` : 'cerita uji 1 · cyan = di dalam kutipan (label)', 8, 14, { theme: th, size: 11.5, weight: 650, color: th.ink2 });
      const toks = te.map((i) => { const k = P.idxTe.indexOf(i), pr = res ? res.pred[k] > 0.5 : null, lab = P.y[i] === 1; return { text: raw(P.tipe[i]), color: res && pr !== lab ? th.red : lab ? th.cyan : th.muted }; });
      const rr = Plot.tokens(ctx, toks, 8, 24, w - 16, { theme: th, size: 10.5, pad: 3, gap: 2, rowGap: 3, visibleSpace: false }), need = Math.ceil(rr.height) + 30;
      if (Math.abs(need - h) > 4) requestAnimationFrame(() => pita.setHeight(need));
    }, { height: 190 });
    const readout = () => {
      const i = +c('titik').value, mlp = segVal(c('probe')) === 'mlp', P = ready ? probeData() : null;
      const va = mlp ? MLP_REK.asli[i] : hasil.asli[i] && hasil.asli[i].accTe, vk = mlp ? MLP_REK.kontrol[i] : hasil.kontrol[i] && hasil.kontrol[i].accTe;
      r('out').innerHTML = stat(va == null ? '—' : nf(va, 3), 'akurasi uji · asli', 'acc') + stat(vk == null ? '—' : nf(vk, 3), 'akurasi uji · kontrol') + stat(va != null && vk != null ? sg(va - vk, 3) : '—', 'selektivitas', va != null && vk != null ? (va - vk >= 0 ? 'good' : 'bad') : '') + stat(P ? nf(P.maj, 3) : '…', 'baseline mayoritas uji', 'cyan') + stat(!mlp && hasil.asli[i] ? nf(hasil.asli[i].wn, 3) : '—', '‖w‖ probe asli');
    };
    const info = () => {
      const P = ready ? probeData() : null;
      r('info').innerHTML = `<h4>Uji kausal (rekaman Python)</h4><p class="m41-mini">Hapus arah beda-rata-rata "di dalam − di luar kutipan" dari residual sesudah blok 2 di semua posisi:</p><table class="m41-kv"><tr><td>loss penutup kutipan (25 token)</td><td>0,872 → 1,572</td></tr><tr><td>… bila arah acak dihapus</td><td>0,844</td></tr><tr><td>loss semua token</td><td>1,413 → 1,519</td></tr></table>${P ? `<p class="m41-mini">Data: ${P.n} token; latih ${P.idxTr.length} (positif ${nf(P.pPos, 4)}), uji ${P.idxTe.length} (positif ${nf(P.posTe, 4)}). Label kontrol: <code>LM.rng(41)</code>, tetap per ID token.</p>` : ''}`;
    };
    const pump = () => {
      if (cur || !queue.length || paused || !visible) return;
      const [pi, task] = queue.shift();
      curve = { y: [], task, label: `${task} · ${names[pi]}` }; running = true;
      const gen = probeTrainGen(pi, task); let resv = null;
      cur = job(function* () { let x; while (!(x = gen.next()).done) yield x.value; resv = x.value; }, { budget: 10, step: (f) => { setProg(f); curve.y = gen ? curve.y : curve.y; kurva.redraw(); }, done: () => { hasil[task][pi] = resv; curve.y = resv.curve; cur = null; running = queue.length > 0; if (task === 'asli') lastAsli = pi; batang.redraw(); kurva.redraw(); pita.redraw(); readout(); setProg(1); pump(); } });
      void lastAsli;
    };
    const enqueue = (list) => { if (!ready) { VAI.toast('Aktivasi korpus masih disiapkan'); return; } paused = false; c('jeda').textContent = 'Jeda'; queue.push(...list); pump(); };
    c('asli').addEventListener('click', () => enqueue([[+c('titik').value, 'asli']]));
    c('kontrol').addEventListener('click', () => enqueue([[+c('titik').value, 'kontrol']]));
    c('semua').addEventListener('click', () => { const l = []; for (let i = 0; i < 6; i++) { if (!hasil.asli[i]) l.push([i, 'asli']); if (!hasil.kontrol[i]) l.push([i, 'kontrol']); } enqueue(l); });
    c('jeda').addEventListener('click', () => { if (cur) { cur.cancel(); cur = null; } paused = !paused; c('jeda').textContent = paused ? 'Lanjutkan' : 'Jeda'; if (!paused) pump(); });
    c('ulang').addEventListener('click', () => { if (cur) cur.cancel(); cur = null; queue = []; paused = false; c('jeda').textContent = 'Jeda'; hasil.asli.fill(null); hasil.kontrol.fill(null); curve = null; setProg(0); batang.redraw(); kurva.redraw(); pita.redraw(); readout(); });
    c('titik').addEventListener('change', () => { batang.redraw(); pita.redraw(); readout(); });
    c('base').addEventListener('change', () => batang.redraw());
    c('probe').addEventListener('change', () => { const mlp = segVal(c('probe')) === 'mlp'; ['asli', 'kontrol', 'semua', 'jeda', 'ulang'].forEach((k) => show(c(k).closest('.btn-row'), !mlp)); batang.redraw(); readout(); });
    new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; if (!visible && cur) { cur.cancel(); cur = null; const lbl = curve && curve.label; if (lbl) { const pi = names.indexOf(lbl.split(' · ')[1]); queue.unshift([pi, curve.task]); } } else if (visible) pump(); }).observe(el);
    info(); readout();
    corpusAsync(setProg, () => { probeData(); ready = true; setProg(0); info(); readout(); batang.redraw(); pita.redraw(); });
    void running;
  });

  /* =====================================================================
     Lab: induction head
     ===================================================================== */
  VAI.lab('lab-induction', (el) => {
    const { c, r } = kit(el), ck = VAI.assets['checkpoint-training'], g2 = gpt2();
    let sel = { gpt2: [5, 5], '260k': [4, 0], pythia: [3, 3] }, R260 = null, busy = null, geomI = null;
    const setProg = () => {};
    const scoresOf = (mdl, kind) => {
      if (mdl === 'gpt2') return g2 ? g2[kind] : null;
      if (mdl === '260k') return R260 ? R260.scores[kind].map((a) => Array.from(a)) : null;
      const cp = ck.checkpoints[+c('ckpt').value], key = kind === 'prev' ? 'skor_prev_per_head' : 'skor_induksi_per_head';
      return Array.from({ length: 6 }, (_, l) => Array.from({ length: 4 }, (_, hh) => cp[key][l + '.' + hh]));
    };
    const kisi = Plot.mount(r('kisi'), ({ ctx, w, h, theme: th }) => {
      const mdl = segVal(c('model')), kind = mdl === 'pythia' && segVal(c('skor')) === 'duplicate' ? 'induction' : segVal(c('skor')), S = scoresOf(mdl, kind);
      Plot.text(ctx, `skor ${kind === 'prev' ? 'previous-token' : kind} per head${mdl === 'pythia' ? ' · langkah ' + ck.checkpoints[+c('ckpt').value].step.toLocaleString('id-ID') : ''}`, 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      if (!S) { Plot.text(ctx, 'menghitung…', 8, 40, { theme: th, size: 12 }); return; }
      const nL = S.length, nH = S[0].length, lw = 34, top = 34, cw = (w - lw - 6) / nH, rh = Math.min(30, (h - top - 8) / nL);
      geomI = { lw, top, cw, rh, nL, nH };
      for (let hh = 0; hh < nH; hh++) if (cw > 14 || hh % 2 === 0) Plot.text(ctx, String(hh), lw + hh * cw + cw / 2, top - 5, { theme: th, size: 10, align: 'center', mono: true });
      const [sl, shh] = sel[mdl];
      for (let l = 0; l < nL; l++) {
        Plot.text(ctx, String(l), lw - 6, top + l * rh + rh / 2 + 4, { theme: th, size: 10.5, align: 'right', mono: true });
        for (let hh = 0; hh < nH; hh++) { const v = S[l][hh], x = lw + hh * cw, y = top + l * rh; ctx.fillStyle = vir(v); ctx.fillRect(x + 1, y + 1, cw - 2, rh - 2); if (cw > 36 && rh > 16) Plot.text(ctx, nf(v, 2), x + cw / 2, y + rh / 2 + 4, { theme: th, size: 10, align: 'center', mono: true, color: lum(v) > 140 ? '#111' : '#f4f4f4' }); if (l === sl && hh === shh) { ctx.strokeStyle = th.accent; ctx.lineWidth = 2.5; ctx.strokeRect(x + 2, y + 2, cw - 4, rh - 4); } }
      }
      Plot.text(ctx, 'baris = lapis, kolom = head · klik sel', 8, top + nL * rh + 16, { theme: th, size: 10.5, color: th.muted });
    }, { height: 300 });
    const pola = Plot.mount(r('pola'), ({ ctx, w, h, theme: th }) => {
      const mdl = segVal(c('model'));
      if (mdl === 'pythia') {
        const a = Plot.area(w, h, { l: 40, r: 12, t: 30, b: 34 }), cps = ck.checkpoints.slice(1), xs = cps.map((cp) => Math.log10(cp.step)), y33 = cps.map((cp) => cp.skor_induksi_per_head['3.3']), ymax = cps.map((cp) => Math.max(...Object.values(cp.skor_induksi_per_head)));
        const { sx, sy } = Plot.axes(ctx, a, { x: [1, 5.3], y: [0, 1], theme: th, xticks: [1, 2, 3, 4, 5], xfmt: (v) => '10' + ['⁰', '¹', '²', '³', '⁴', '⁵'][v], yticks: [0, 0.5, 1], xlabel: 'langkah training (log)' });
        Plot.line(ctx, xs, ymax, sx, sy, { color: th.cyan, width: 1.4, dash: [4, 3] }); Plot.line(ctx, xs, y33, sx, sy, { color: th.accent, width: 2.2 });
        const ci = +c('ckpt').value; if (ci > 0) Plot.vline(ctx, a, sx(Math.log10(ck.checkpoints[ci].step)), th.yellow, [3, 3]);
        Plot.legend(ctx, [{ label: 'head 3.3', color: th.accent }, { label: 'maks 24 head', color: th.cyan, dash: [4, 3] }], a.x0 + 4, 16, th);
        return;
      }
      const [l, hh] = sel[mdl]; let M = null, n = 50, T = 101;
      if (mdl === 'gpt2') { M = gpt2Pattern(`${l}.${hh}`); n = g2.n; T = g2.T; }
      else if (R260) { n = R260.n; T = 2 * n + 1; M = []; for (let q = 0; q < T; q++) { const A = patternRow(R260.acts0, l, hh, q), rw = new Float64Array(T); rw.set(A); M.push(rw); } }
      Plot.text(ctx, `pola head ${l}.${hh}${mdl === 'gpt2' ? ' (GPT-2, sekuens pertama)' : ' (260K, sekuens pertama)'}`, 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      if (!M) { Plot.text(ctx, mdl === 'gpt2' ? 'Pola head ini tidak dikemas di aset (hanya 8 head:' : 'menghitung…', 8, 44, { theme: th, size: 11.5 }); if (mdl === 'gpt2') Plot.text(ctx, '5.5, 6.9, 7.10, 5.1, 7.2, 4.11, 3.0, 0.3).', 8, 62, { theme: th, size: 11.5 }); return; }
      const sz = Math.min(w - 50, h - 50), x0 = 36, y0 = 26, cs = sz / T;
      for (let q = 0; q < T; q++) for (let k = 0; k <= q; k++) { const v = M[q][k]; if (v < 0.004) continue; ctx.fillStyle = vir(Math.min(1, v * 1.4)); ctx.fillRect(x0 + k * cs, y0 + q * cs, Math.max(1, cs), Math.max(1, cs)); }
      ctx.strokeStyle = th.line2; ctx.strokeRect(x0, y0, sz, sz);
      ctx.strokeStyle = th.accent; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0 + 2 * cs, y0 + (n + 1) * cs); ctx.lineTo(x0 + (n + 1) * cs, y0 + 2 * n * cs + cs); ctx.stroke(); ctx.setLineDash([]);
      Plot.text(ctx, 'key →', x0 + sz - 30, y0 + sz + 14, { theme: th, size: 10.5, color: th.muted }); Plot.text(ctx, 'query ↓', 4, y0 + 10, { theme: th, size: 10.5, color: th.muted });
      Plot.text(ctx, `garis putus = offset −${n - 1}`, x0 + sz + 6 > w - 80 ? x0 : x0 + 4, y0 + sz + 28 > h ? h - 4 : y0 + sz + 28, { theme: th, size: 10.5, color: th.accent });
    }, { height: 300 });
    const lossC = Plot.mount(r('loss'), ({ ctx, w, h, theme: th }) => {
      const mdl = segVal(c('model')), a = Plot.area(w, h, { l: 44, r: 12, t: 30, b: 34 });
      let ys = null, n = 50;
      if (mdl === 'gpt2') ys = g2.per_pos_loss; else if (mdl === '260k') { if (R260) { ys = Array.from(R260.loss); n = R260.n; } } else ys = ck.checkpoints[+c('ckpt').value].loss_induksi_per_posisi;
      Plot.text(ctx, 'loss per posisi (nat) · rata-rata sekuens', 8, 16, { theme: th, size: 12, weight: 650, color: th.ink2 });
      if (!ys) return;
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, ys.length - 1], y: [0, Math.max(14, ...ys) * 1.05], theme: th, yticks: [0, 5, 10, 15], xlabel: 'indeks posisi (memprediksi token berikutnya)' });
      ctx.fillStyle = th.cyan; ctx.globalAlpha = 0.07; ctx.fillRect(sx(1), a.y0, sx(n - 1) - sx(1), a.h); ctx.fillStyle = th.accent; ctx.globalAlpha = 0.09; ctx.fillRect(sx(n), a.y0, sx(ys.length - 1) - sx(n), a.h); ctx.globalAlpha = 1;
      Plot.text(ctx, 'ulangan 1', sx(1) + 4, a.y1 - 6, { theme: th, size: 10.5, color: th.cyan }); Plot.text(ctx, 'ulangan 2', sx(n) + 4, a.y1 - 18, { theme: th, size: 10.5, color: th.accent });
      Plot.line(ctx, null, ys, sx, sy, { color: th.ink2, width: 1.6 });
    }, { height: 200 });
    const readout = () => {
      const mdl = segVal(c('model')), kind = segVal(c('skor')) === 'duplicate' && mdl === 'pythia' ? 'induction' : segVal(c('skor')), S = scoresOf(mdl, kind);
      let best = '—', bv = 0; if (S) S.forEach((rw, l) => rw.forEach((v, hh) => { if (v > bv) { bv = v; best = `${l}.${hh}`; } }));
      let l1 = null, l2 = null;
      if (mdl === 'gpt2') { l1 = g2.loss_rep1; l2 = g2.loss_rep2; } else if (mdl === '260k' && R260) { l1 = R260.l1; l2 = R260.l2; } else if (mdl === 'pythia') { const cp = ck.checkpoints[+c('ckpt').value]; l1 = cp.induksi_loss_ulangan1; l2 = cp.induksi_loss_ulangan2; }
      r('out').innerHTML = stat(S ? `${best} · ${nf(bv, 3)}` : '…', `skor ${kind === 'prev' ? 'previous-token' : kind} tertinggi`, 'acc') + stat(l1 == null ? '…' : nf(l1, 2), 'loss ulangan 1') + stat(l2 == null ? '…' : nf(l2, 2), 'loss ulangan 2', 'cyan') + (mdl === 'pythia' ? stat((ck.checkpoints[+c('ckpt').value].token_dilihat / 1e9).toLocaleString('id-ID', { maximumFractionDigits: 2 }) + ' miliar', 'token dilihat') : '');
      let html = '';
      if (mdl === 'gpt2') { const ab = []; g2.mean_ablation_drep2.forEach((rw, l) => rw.forEach((v, hh) => ab.push([`${l}.${hh}`, v]))); ab.sort((x, y) => y[1] - x[1]); const [sl, shh] = sel.gpt2; html = `<h4>GPT-2 small · head ${sl}.${shh}</h4><p class="m41-mini">induction ${nf(g2.induction[sl][shh], 3)} · previous ${nf(g2.prev[sl][shh], 3)} · duplicate ${nf(g2.duplicate[sl][shh], 3)} · efek ablasi rata-rata ${sg(g2.mean_ablation_drep2[sl][shh], 3)} nat.</p><p class="m41-mini">Ablasi rata-rata paling merusak (Δ loss ulangan 2):</p><table class="m41-kv">${ab.slice(0, 5).map(([k, v]) => `<tr><td>head ${k}</td><td>${sg(v, 3)}</td></tr>`).join('')}</table>`; }
      else if (mdl === '260k') html = `<h4>stories260K (dihitung sekarang)</h4><p class="m41-mini">BOS + ${R260 ? R260.n : '…'} token acak ID 259–511 (seed ${R260 ? R260.seed : '…'}) diulang dua kali, 8 sekuens. ln 512 = 6,24 nat: token acak lebih buruk dari tebakan seragam di kedua ulangan.</p>`;
      else { const cp = ck.checkpoints[+c('ckpt').value]; html = `<h4>Pythia-14m · langkah ${cp.step.toLocaleString('id-ID')}</h4><p class="m41-mini">head 3.3 = ${nf(cp.skor_induksi_per_head['3.3'], 3)}, previous-token terkuat ${cp.skor_prev_token_maks[0]} (${nf(cp.skor_prev_token_maks[1], 3)}). Aset M16 hanya memuat skor induction dan previous-token.</p>`; }
      r('info').innerHTML = html;
    };
    const mode = () => {
      const mdl = segVal(c('model'));
      show(r('ckpt'), mdl === 'pythia'); show(r('nwrap'), mdl === '260k'); show(r('seedwrap'), mdl === '260k');
      c('skor').querySelector('[data-value=duplicate]').style.display = mdl === 'pythia' ? 'none' : '';
      if (mdl === 'pythia' && segVal(c('skor')) === 'duplicate') setSeg(c('skor'), 'induction');
      kisi.setHeight(mdl === 'gpt2' ? 34 + 12 * 22 + 26 : mdl === '260k' ? 34 + 5 * 30 + 26 : 34 + 6 * 30 + 26);
      pola.setHeight(mdl === 'pythia' ? 230 : 300);
      if (mdl === '260k' && (!R260 || R260.n !== +c('n').value || R260.seed !== +c('seed').value)) { if (busy) busy.cancel(); R260 = null; busy = job(() => induction260kGen(+c('n').value, +c('seed').value), { budget: 14, step: setProg, done: (v) => { R260 = v; kisi.redraw(); pola.redraw(); lossC.redraw(); readout(); } }); }
      kisi.redraw(); pola.redraw(); lossC.redraw(); readout();
    };
    r('ckptOut').textContent = ck.checkpoints[+c('ckpt').value].step.toLocaleString('id-ID');
    c('ckpt').addEventListener('input', () => { r('ckptOut').textContent = ck.checkpoints[+c('ckpt').value].step.toLocaleString('id-ID'); kisi.redraw(); pola.redraw(); lossC.redraw(); readout(); });
    c('model').addEventListener('change', mode);
    c('skor').addEventListener('change', () => { kisi.redraw(); readout(); });
    c('n').addEventListener('change', mode); c('seed').addEventListener('change', mode);
    kisi.canvas.addEventListener('click', (e) => {
      if (!geomI) return;
      const p = kisi.pos(e), hh = Math.floor((p.x - geomI.lw) / geomI.cw), l = Math.floor((p.y - geomI.top) / geomI.rh);
      if (hh < 0 || hh >= geomI.nH || l < 0 || l >= geomI.nL) return;
      sel[segVal(c('model'))] = [l, hh]; kisi.redraw(); pola.redraw(); readout();
    });
    mode();
  });

  /* =====================================================================
     SELFTEST — vektor uji dari code/*.py (PyTorch + llm_mini.hooks) dan riset R41 §7
     ===================================================================== */
  (VAI.m41 = VAI.m41 || {}).selftest = () => {
    const out = [], row_ = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const m = model(), she = m.tok.id(' she'), he = m.tok.id(' he');
    // lab-logit-lens
    const SL = lensData(m.tok.encode(LILY)), so = lensData(m.tok.encode('Once upon a time'));
    const pShe = (li) => SL.P[li][SL.n - 1][she];
    row_('lab-logit-lens', 'p(␣she) posisi akhir sesudah blok 1 (Python 0,0498)', pShe(2), 0.0498, 0.002);
    row_('lab-logit-lens', 'p(␣she) sesudah blok 2 (0,2048)', pShe(3), 0.2048, 0.002);
    row_('lab-logit-lens', 'p(␣she) sesudah blok 4 = model (0,5756)', pShe(5), 0.5756, 0.002);
    row_('lab-logit-lens', 'peringkat ␣she di embedding (96)', SL.cell[0][SL.n - 1].rank, 96, 0);
    row_('lab-logit-lens', '"Once upon a time" p(,) sesudah blok 2 (0,6644)', so.P[3][so.n - 1][m.tok.id(',')], 0.6644, 0.002);
    row_('lab-logit-lens', 'lens blok 4 = logit model (maks |Δ|)', SL.maxdiff, 0, 1e-4);
    let same = 0, tot = 0; KORPUS.forEach((cr) => m.tok.encode(cr).forEach((id) => { tot++; if (argmax(m.lens(m.W.tok.subarray(id * D, id * D + D))) === id) same++; }));
    row_('lab-logit-lens', 'embed lens = token masukan di korpus (1.289/1.289)', same, 1289, 0);
    // lab-geometri-residual-3d
    const G = geoData(m.tok.encode(LILY), true);
    [0.1679, 0.1119, 0.1094].forEach((e, k) => row_('lab-geometri-residual-3d', `EVR PC${k + 1} (${String(e).replace('.', ',')})`, G.evr[k], e, 0.002));
    [3.0326, -0.6254, 1.1178].forEach((e, k) => row_('lab-geometri-residual-3d', `koordinat PC${k + 1} token akhir sesudah blok 4`, G.P[5][G.n - 1][k], e, 0.01));
    row_('lab-geometri-residual-3d', 'norma rata-rata embedding (1,961)', G.norms[0], 1.961, 0.002);
    row_('lab-geometri-residual-3d', 'norma rata-rata sesudah blok 4 (13,124)', G.norms[5], 13.124, 0.003);
    row_('lab-geometri-residual-3d', 'cos ke W_E[␣she] posisi akhir, embedding (0,1079)', G.cos[0][G.n - 1], 0.1079, 0.002);
    row_('lab-geometri-residual-3d', 'cos ke W_E[␣she] posisi akhir, blok 4 (0,3872)', G.cos[5][G.n - 1], 0.3872, 0.002);
    // lab-dla
    const R1 = dlaData(m.tok.encode(LILY), she, he), R2 = dlaData(m.tok.encode(TIM), she, he), R3 = dlaData(m.tok.encode(DLA_PRESET[2][0]), m.tok.id(' Lily'), m.tok.id(' Tim'));
    row_('lab-dla', 'jumlah DLA = LD model (|Δ|)', Math.abs(R1.total - R1.ld), 0, 1e-4);
    row_('lab-dla', 'jumlah DLA prompt Lily (1,42001)', R1.total, 1.42001, 2e-4);
    row_('lab-dla', 'attn lapis 4 (+2,3689)', R1.comps[9].v, 2.3689, 2e-3);
    row_('lab-dla', 'mlp lapis 4 (−1,1434)', R1.comps[10].v, -1.1434, 2e-3);
    row_('lab-dla', 'head 4.2 (+1,2388)', R1.heads[4][2], 1.2388, 2e-3);
    row_('lab-dla', 'skala beku s (1,5425)', R1.s, 1.5425, 1e-3);
    row_('lab-dla', 'jumlah DLA prompt Tim (−2,91582)', R2.total, -2.91582, 2e-4);
    row_('lab-dla', 'salin nama: attn lapis 2 (+1,8836)', R3.comps[5].v, 1.8836, 2e-3);
    // lab-ablasi-head
    const C = corpusSync();
    row_('lab-ablasi-head', 'loss korpus bersih (1,41325)', C.loss, 1.41325, 1e-4);
    row_('lab-ablasi-head', 'zmean lapis 4 head 2, elemen 0 (−0,137653)', C.zmean[4][2 * HS], -0.137653, 1e-4);
    row_('lab-ablasi-head', 'nol {4.3}: Δloss (+0,04739)', corpusLossSync([{ l: 4, h: 3 }], 'zero') - C.loss, 0.04739, 2e-4);
    row_('lab-ablasi-head', 'rata-rata {0.1}: Δloss (+0,02015)', corpusLossSync([{ l: 0, h: 1 }], 'mean') - C.loss, 0.02015, 2e-4);
    row_('lab-ablasi-head', 'resample {4.3}: Δloss (+0,06485)', corpusLossSync([{ l: 4, h: 3 }], 'resample') - C.loss, 0.06485, 2e-4);
    row_('lab-ablasi-head', 'rata-rata {0.1, 4.2} lintas lapis: Δloss (Python 0,05421)', corpusLossSync([{ l: 0, h: 1 }, { l: 4, h: 2 }], 'mean') - C.loss, 0.05421, 2e-4);
    row_('lab-ablasi-head', 'resample {0.1, 4.3} lintas lapis: Δloss (Python 0,09583)', corpusLossSync([{ l: 0, h: 1 }, { l: 4, h: 3 }], 'resample') - C.loss, 0.09583, 3e-4);
    const lid = m.tok.encode(LILY), z42 = runAblated(lid, [{ l: 4, h: 2 }], 'zero').last(), z420 = runAblated(lid, [{ l: 4, h: 2 }, { l: 4, h: 0 }], 'zero').last();
    row_('lab-ablasi-head', 'nol {4.2}: LD she − he (0,2418)', z42[she] - z42[he], 0.2418, 2e-3);
    row_('lab-ablasi-head', 'nol {4.2, 4.0}: LD (−0,6058)', z420[she] - z420[he], -0.6058, 2e-3);
    row_('lab-ablasi-head', 'nol {4.2, 4.0}: token teratas ␣he dengan p 0,3962', argmax(z420) === he ? sm(z420)[he] : 0, 0.3962, 2e-3);
    // lab-patching
    const S = patchSetup(...PAIRS.A), SB = patchSetup(...PAIRS.B), Sn = S;
    row_('lab-patching', 'LD bersih A (1,42001)', S.ldc, 1.42001, 2e-4);
    row_('lab-patching', 'LD rusak A (−2,91582)', S.ldr, -2.91582, 2e-4);
    row_('lab-patching', 'denoise resid_pre[3] posisi 1 (0,9572)', patchCell(S, RES_ROWS[3], 1, 'denoise').norm, 0.9572, 3e-3);
    row_('lab-patching', 'denoise resid_pre[3] posisi akhir (0,066)', patchCell(S, RES_ROWS[3], 9, 'denoise').norm, 0.066, 3e-3);
    row_('lab-patching', 'denoise attn_out[4] posisi akhir (0,9584)', patchCell(S, KOMP_ROWS[8], 9, 'denoise').norm, 0.9584, 3e-3);
    row_('lab-patching', 'denoise z head 4.2 posisi akhir (0,7128)', patchCell(S, { layer: 4, head: 2, all: false }, null, 'denoise').norm, 0.7128, 3e-3);
    row_('lab-patching', 'denoise z head 2.6 semua posisi (0,1334)', patchCell(S, { layer: 2, head: 6, all: true }, null, 'denoise').norm, 0.1334, 3e-3);
    row_('lab-patching', 'noise resid_pre[4] posisi 1 (0,0581)', patchCell(Sn, RES_ROWS[4], 1, 'noise').norm, 0.0581, 3e-3);
    row_('lab-patching', 'B: denoise resid_pre[3] posisi 13 (0,3221)', patchCell(SB, RES_ROWS[3], 13, 'denoise').norm, 0.3221, 3e-3);
    row_('lab-patching', 'B: denoise z head 2.6 semua posisi (0,7621)', patchCell(SB, { layer: 2, head: 6, all: true }, null, 'denoise').norm, 0.7621, 3e-3);
    row_('lab-patching', 'pola head 4.2 dari posisi akhir ke ␣Lily (0,8716)', patternRow(S.rc.acts, 4, 2, 9)[1], 0.8716, 2e-3);
    // lab-probing
    const P = probeData();
    row_('lab-probing', 'jumlah token (1.281)', P.n, 1281, 0);
    row_('lab-probing', 'token latih (959)', P.idxTr.length, 959, 0);
    row_('lab-probing', 'baseline mayoritas uji (0,8292)', P.maj, 0.8292, 1e-4);
    row_('lab-probing', 'label kontrol ID 0–19 = rekaman Python', P.ctrlOf.slice(0, 20).join('') === '00000000100000010000' ? 1 : 0, 1, 0);
    const pe = probeSync(0, 'asli'), pk = probeSync(0, 'kontrol'), p4 = probeSync(5, 'asli'), p4k = probeSync(5, 'kontrol'), p3 = probeSync(4, 'asli');
    row_('lab-probing', 'embedding: akurasi uji asli (0,8354)', pe.accTe, 0.8354, 0.0032);
    row_('lab-probing', 'embedding: akurasi uji kontrol (0,8975)', pk.accTe, 0.8975, 0.0032);
    row_('lab-probing', 'blok 3: akurasi uji asli (0,9224)', p3.accTe, 0.9224, 0.0032);
    row_('lab-probing', 'blok 4: akurasi uji asli (0,9255)', p4.accTe, 0.9255, 0.0032);
    row_('lab-probing', 'blok 4: akurasi uji kontrol (0,8292)', p4k.accTe, 0.8292, 0.0032);
    row_('lab-probing', 'blok 4: ‖w‖ probe asli (3,6405)', p4.wn, 3.6405, 0.01);
    row_('lab-probing', 'blok 4: bias probe asli (−2,7487)', p4.b, -2.7487, 0.01);
    // lab-induction
    const I = induction260kSync(50, 1948);
    row_('lab-induction', '260K sekuens pertama = [1, 329, 457, 491, 477, 269, …]', I.seqs[0].slice(0, 6).join(',') === '1,329,457,491,477,269' ? 1 : 0, 1, 0);
    row_('lab-induction', '260K skor induction maksimum (head 4.0: 0,0161)', Math.max(...I.scores.induction.map((a) => Math.max(...a))), 0.0161, 1e-3);
    row_('lab-induction', '260K previous-token head 3.6 (0,739)', I.scores.prev[3][6], 0.739, 2e-3);
    row_('lab-induction', '260K loss ulangan 1 (12,0664)', I.l1, 12.0664, 0.01);
    row_('lab-induction', '260K loss ulangan 2 (11,8467)', I.l2, 11.8467, 0.01);
    const A2 = gpt2();
    row_('lab-induction', 'GPT-2 aset: induction 5.5 (0,9408)', A2.induction[5][5], 0.9408, 1e-4);
    row_('lab-induction', 'GPT-2 aset: previous-token 4.11 (0,9886)', A2.prev[4][11], 0.9886, 1e-4);
    row_('lab-induction', 'GPT-2 aset: loss ulangan 2 (0,4239)', A2.loss_rep2, 0.4239, 1e-4);
    row_('lab-induction', 'GPT-2 pola 5.5: rata-rata diagonal −49 sekuens 1 ≈ skor (TL 0,9394)', (() => { const M = gpt2Pattern('5.5'); let s = 0; for (let q = 51; q <= 100; q++) s += M[q][q - 49]; return s / 50; })(), 0.9394, 0.004);
    const cps = VAI.assets['checkpoint-training'].checkpoints;
    row_('lab-induction', 'Pythia-14m head 3.3 langkah 2.000 (0,7653)', cps.find((x) => x.step === 2000).skor_induksi_per_head['3.3'], 0.7653, 1e-4);
    return out;
  };
})();
