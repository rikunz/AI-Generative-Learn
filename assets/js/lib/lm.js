/* ==========================================================================
   LM — Transformer mini di browser (classic script → window.LM)
   Kursus Generative AI Engineering. Diuji silang terhadap Python: tools/lib-tests/.

   const m = LM.load(VAI.weights['stories260k']);      // model gaya Llama (llama2.c)
   const ids = m.tok.encode('Once upon a time');        // [1, 403, 407, 261, 378]
   const r = m.run(ids, { capture: ['attn_pattern', 'resid_post'] });
   r.last()                                             // logit posisi terakhir (Float32Array V)
   const c = m.newCache(); m.step(ids[0], c); …          // generasi token demi token dengan KV cache
   LM.generate(m, 'Once upon a time', { steps: 40, temperature: 1, seed: 1948 });

   Konvensi: matriks bobot baris-utama (out × in) seperti llama2.c; RoPE pasangan bertetangga
   (elemen 2i dan 2i+1 diputar bersama); tokenizer = encode/decode llama2.c persis.
   ========================================================================== */
(function () {
  'use strict';
  const LM = (window.LM = {});
  const { sqrt, exp, cos, sin, pow, log, abs, max, min, floor, round, tanh, PI } = Math;
  const BOS = 1, EOS = 2;

  /* ---------- utilitas ---------- */
  const b64 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; };
  const enc = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
  const dec = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
  /** out[i] = Σ_j W[o + i·n + j]·x[j]  (W baris-utama d × n) */
  function matvec(out, W, o, x, n, d) {
    const n4 = n - (n & 3);
    for (let i = 0; i < d; i++) {
      const r = o + i * n; let s0 = 0, s1 = 0, s2 = 0, s3 = 0, j = 0;
      for (; j < n4; j += 4) { s0 += W[r + j] * x[j]; s1 += W[r + j + 1] * x[j + 1]; s2 += W[r + j + 2] * x[j + 2]; s3 += W[r + j + 3] * x[j + 3]; }
      let s = s0 + s1 + s2 + s3; for (; j < n; j++) s += W[r + j] * x[j];
      out[i] = s;
    }
    return out;
  }
  function rmsnorm(out, x, w, wo, n, eps) { let ss = 0; for (let i = 0; i < n; i++) ss += x[i] * x[i]; const sc = 1 / sqrt(ss / n + eps); for (let i = 0; i < n; i++) out[i] = w[wo + i] * (sc * x[i]); return sc; }
  function layernorm(out, x, w, b, o, n, eps) { let m = 0, v = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; const r = 1 / sqrt(v / n + eps); for (let i = 0; i < n; i++) out[i] = (x[i] - m) * r * w[o + i] + (b ? b[o + i] : 0); return r; }
  const silu = (x) => x / (1 + exp(-x));
  const geluTanh = (x) => 0.5 * x * (1 + tanh(sqrt(2 / PI) * (x + 0.044715 * x * x * x)));
  /** pembulatan half-to-even seperti torch.round */
  const rne = (x) => { const r = round(x); return abs(x % 1) === 0.5 ? 2 * round(x / 2) : r; };
  /** mulberry32 identik dengan IMG.rng / project/llm_mini/rng.py */
  LM.rng = (seed) => { let s = (seed >>> 0) || 0x9e3779b9; return { uniform() { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; } }; };

  /* ---------- tokenizer llama2.c (tok512.bin) ---------- */
  function makeTokenizer(buf, V) {
    const dv = new DataView(buf); let o = 4; // int32 max_token_length dilewati
    const vocab = new Array(V), scores = new Float32Array(V), map = new Map();
    for (let i = 0; i < V; i++) {
      scores[i] = dv.getFloat32(o, true); o += 4;
      const len = dv.getInt32(o, true); o += 4;
      const s = dec ? dec.decode(new Uint8Array(buf, o, len)) : String.fromCharCode.apply(null, new Uint8Array(buf, o, len));
      o += len; vocab[i] = s; if (!map.has(s)) map.set(s, i);
    }
    const byteOf = (id) => { const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(vocab[id]); return m ? parseInt(m[1], 16) : -1; };
    const tok = {
      vocab, scores, size: V, BOS, EOS,
      /** encode persis llama2.c: BOS, spasi dummy, karakter/fallback byte, lalu merge greedy berskor tertinggi */
      encode(text, { bos = true, eos = false } = {}) {
        const ids = [];
        if (bos) ids.push(BOS);
        if (text.length) ids.push(map.get(' '));
        for (const ch of text) {
          const id = map.get(ch);
          if (id !== undefined) ids.push(id);
          else { const bytes = enc ? enc.encode(ch) : [ch.charCodeAt(0) & 255]; for (const b of bytes) ids.push(b + 3); }
        }
        for (;;) {
          let best = -1e10, bid = -1, bi = -1;
          for (let i = (bos ? 1 : 0); i < ids.length - 1; i++) {
            const id = map.get(vocab[ids[i]] + vocab[ids[i + 1]]);
            if (id !== undefined && scores[id] > best) { best = scores[id]; bid = id; bi = i; }
          }
          if (bi < 0) break;
          ids.splice(bi, 2, bid);
        }
        if (eos) ids.push(EOS);
        return ids;
      },
      /** potongan teks satu token, aturan decode llama2.c (spasi awal dibuang sesudah BOS) */
      piece(prev, id) { let p = vocab[id]; if (prev === BOS && p[0] === ' ') p = p.slice(1); const b = byteOf(id); return b >= 0 ? String.fromCharCode(b) : p; },
      /** decode deret ID menjadi teks; token byte dirangkai lalu dibaca sebagai UTF-8; BOS/EOS dilewati */
      decode(ids) {
        const out = []; let prev = -1;
        for (const id of ids) {
          if (id === BOS || id === EOS) { prev = id; continue; }
          const b = byteOf(id);
          if (b >= 0) out.push(b);
          else { let p = vocab[id]; if (prev === BOS && p[0] === ' ') p = p.slice(1); const u = enc ? enc.encode(p) : p.split('').map((c) => c.charCodeAt(0)); for (const x of u) out.push(x); }
          prev = id;
        }
        return dec ? dec.decode(new Uint8Array(out)) : String.fromCharCode.apply(null, out);
      },
      /** token per token untuk visualisasi: [{id, text}] */
      tokens(ids) { let prev = -1; return ids.map((id) => { const t = id === BOS ? '<s>' : id === EOS ? '</s>' : tok.piece(prev, id); prev = id; return { id, text: t }; }); },
      id: (s) => (map.has(s) ? map.get(s) : -1),
    };
    return tok;
  }

  /* ---------- model ---------- */
  /**
   * LM.load(VAI.weights['stories260k']) — format llama2c-v0 (header 7×int32, bobot float32, tabel freq_cis lama).
   * Mengembalikan model gaya Llama dengan tokenizer.
   */
  LM.load = (asset) => {
    if (!asset || asset.format !== 'llama2c-v0') throw new Error('LM.load: aset bukan format llama2c-v0');
    const buf = b64(asset.bin), h = new Int32Array(buf, 0, 7);
    let [dim, hidden, L, H, KV, V, T] = h;
    const shared = V > 0; V = abs(V);
    const hs = dim / H, kvDim = (dim * KV) / H, f = new Float32Array(buf, 28);
    let o = 0; const take = (n) => { const a = f.subarray(o, o + n); o += n; return a; };
    const W = { tok: take(V * dim), rmsAtt: take(L * dim), wq: take(L * dim * dim), wk: take(L * dim * kvDim), wv: take(L * dim * kvDim), wo: take(L * dim * dim), rmsFfn: take(L * dim), w1: take(L * dim * hidden), w2: take(L * hidden * dim), w3: take(L * dim * hidden), rmsFinal: take(dim) };
    take((T * hs) / 2); take((T * hs) / 2); // freq_cis_real / freq_cis_imag (format lama; RoPE dihitung ulang)
    W.cls = shared ? W.tok : take(V * dim);
    const cfg = { arch: 'llama', dim, hidden, L, H, KV, V, T, hs, kvDim, shared, eps: 1e-5, theta: 10000 };
    const m = LM.build(cfg, W);
    m.tok = makeTokenizer(b64(asset.tok), V);
    m.meta = asset.meta || {};
    return m;
  };

  /**
   * LM.build(cfg, W) — model dari bobot mentah.
   * llama: W = {tok, rmsAtt, wq, wk, wv, wo, rmsFfn, w1, w2, w3, rmsFinal, cls}
   * gpt2 : W = {wte, wpe, ln1w, ln1b, wq, wk, wv, bq, bk, bv, wo, bo, ln2w, ln2b, wfc, bfc, wproj, bproj, lnfw, lnfb}  (lm_head = wte)
   */
  LM.build = (cfg, W) => {
    const { dim, L, H, V } = cfg;
    cfg.hs = cfg.hs || dim / H; cfg.KV = cfg.KV || H; cfg.kvDim = cfg.kvDim || (dim * cfg.KV) / H; cfg.eps = cfg.eps || 1e-5;
    const { hs, kvDim, KV } = cfg, hidden = cfg.hidden || 4 * dim, kvMul = H / KV, gpt2 = cfg.arch === 'gpt2', T = cfg.T;
    const nParams = Object.entries(W).reduce((s, [k, a]) => s + (k === 'cls' && cfg.shared ? 0 : a.length), 0);
    const ropeTab = new Float32Array(T * hs); // cos/sin per posisi untuk tiap pasangan
    if (!gpt2) for (let p = 0; p < T; p++) for (let i = 0; i < hs; i += 2) { const fr = 1 / pow(cfg.theta || 10000, i / hs), v = p * fr; ropeTab[p * hs + i] = cos(v); ropeTab[p * hs + i + 1] = sin(v); }
    // buffer kerja
    const x = new Float32Array(dim), xb = new Float32Array(dim), q = new Float32Array(dim), kk = new Float32Array(kvDim), vv = new Float32Array(kvDim), z = new Float32Array(dim), ao = new Float32Array(dim), h1 = new Float32Array(hidden), h3 = new Float32Array(hidden), ha = new Float32Array(hidden), mo = new Float32Array(dim);
    const att = new Float32Array(T);

    const model = { cfg: Object.assign(cfg, { nParams }), W };
    model.newCache = () => ({ pos: 0, k: Array.from({ length: L }, () => new Float32Array(T * kvDim)), v: Array.from({ length: L }, () => new Float32Array(T * kvDim)), macs: 0 });

    /** satu posisi (inti forward). ctl: {cap, ablate, patch, steer, means, pos} */
    function forwardPos(id, cache, ctl) {
      const pos = cache.pos; if (pos >= T) throw new Error(`LM: konteks penuh (${T} token)`);
      const cap = ctl && ctl.cap;
      let macs = 0;
      if (gpt2) { const e = id * dim, pe = pos * dim; for (let i = 0; i < dim; i++) x[i] = W.wte[e + i] + W.wpe[pe + i]; }
      else x.set(W.tok.subarray(id * dim, (id + 1) * dim));
      if (cap && cap.embed) cap.embed.set(x, pos * dim);
      for (let l = 0; l < L; l++) {
        if (ctl && ctl.patch) applyPatch(ctl.patch, 'resid_pre', l, pos, x);
        if (cap && cap.resid_pre) cap.resid_pre[l].set(x, pos * dim);
        // ---- attention
        if (gpt2) layernorm(xb, x, W.ln1w, W.ln1b, l * dim, dim, cfg.eps); else rmsnorm(xb, x, W.rmsAtt, l * dim, dim, cfg.eps);
        matvec(q, W.wq, l * dim * dim, xb, dim, dim); matvec(kk, W.wk, l * kvDim * dim, xb, dim, kvDim); matvec(vv, W.wv, l * kvDim * dim, xb, dim, kvDim);
        macs += dim * dim + 2 * dim * kvDim;
        if (gpt2) { for (let i = 0; i < dim; i++) q[i] += W.bq[l * dim + i]; for (let i = 0; i < kvDim; i++) { kk[i] += W.bk[l * kvDim + i]; vv[i] += W.bv[l * kvDim + i]; } }
        if (cap && cap.k_pre) cap.k_pre[l].set(kk, pos * kvDim);
        if (!gpt2) { // RoPE pasangan bertetangga (llama2.c)
          for (let i = 0; i < dim; i += 2) { const hd = i % hs, c = ropeTab[pos * hs + hd], s = ropeTab[pos * hs + hd + 1]; let a = q[i], b = q[i + 1]; q[i] = a * c - b * s; q[i + 1] = a * s + b * c; if (i < kvDim) { a = kk[i]; b = kk[i + 1]; kk[i] = a * c - b * s; kk[i + 1] = a * s + b * c; } }
        }
        if (cap && cap.q) cap.q[l].set(q, pos * dim);
        if (cap && cap.k) cap.k[l].set(kk, pos * kvDim);
        if (cap && cap.v) cap.v[l].set(vv, pos * kvDim);
        const Kc = cache.k[l], Vc = cache.v[l]; Kc.set(kk, pos * kvDim); Vc.set(vv, pos * kvDim);
        const sc = 1 / sqrt(hs);
        for (let hh = 0; hh < H; hh++) {
          const qo = hh * hs, ko = floor(hh / kvMul) * hs;
          let mx = -Infinity;
          for (let t = 0; t <= pos; t++) { let s = 0; const kr = t * kvDim + ko; for (let i = 0; i < hs; i++) s += q[qo + i] * Kc[kr + i]; s *= sc; att[t] = s; if (s > mx) mx = s; }
          let zs = 0; for (let t = 0; t <= pos; t++) { att[t] = exp(att[t] - mx); zs += att[t]; } for (let t = 0; t <= pos; t++) att[t] /= zs;
          if (cap && cap.attn_pattern) { const P = cap.attn_pattern[l][hh]; for (let t = 0; t <= pos; t++) P[pos * T + t] = att[t]; }
          for (let i = 0; i < hs; i++) { let s = 0; for (let t = 0; t <= pos; t++) s += att[t] * Vc[t * kvDim + ko + i]; z[qo + i] = s; }
          macs += 2 * (pos + 1) * hs;
        }
        if (ctl && ctl.ablate) applyAblate(ctl, 'head', l, z, pos);
        if (ctl && ctl.patch) applyPatch(ctl.patch, 'z', l, pos, z);
        if (cap && cap.z) cap.z[l].set(z, pos * dim);
        matvec(ao, W.wo, l * dim * dim, z, dim, dim); macs += dim * dim;
        if (gpt2) for (let i = 0; i < dim; i++) ao[i] += W.bo[l * dim + i];
        if (ctl && ctl.ablate) applyAblate(ctl, 'attn', l, ao, pos);
        if (ctl && ctl.patch) applyPatch(ctl.patch, 'attn_out', l, pos, ao);
        if (cap && cap.attn_out) cap.attn_out[l].set(ao, pos * dim);
        for (let i = 0; i < dim; i++) x[i] += ao[i];
        // ---- MLP
        if (gpt2) {
          layernorm(xb, x, W.ln2w, W.ln2b, l * dim, dim, cfg.eps);
          matvec(h1, W.wfc, l * hidden * dim, xb, dim, hidden); for (let i = 0; i < hidden; i++) h1[i] += W.bfc[l * hidden + i];
          if (cap && cap.mlp_pre) cap.mlp_pre[l].set(h1, pos * hidden);
          for (let i = 0; i < hidden; i++) ha[i] = geluTanh(h1[i]);
          macs += dim * hidden;
        } else {
          rmsnorm(xb, x, W.rmsFfn, l * dim, dim, cfg.eps);
          matvec(h1, W.w1, l * hidden * dim, xb, dim, hidden); matvec(h3, W.w3, l * hidden * dim, xb, dim, hidden);
          if (cap && cap.mlp_pre) cap.mlp_pre[l].set(h1, pos * hidden);
          for (let i = 0; i < hidden; i++) ha[i] = silu(h1[i]) * h3[i];
          macs += 2 * dim * hidden;
        }
        if (cap && cap.mlp_act) cap.mlp_act[l].set(ha, pos * hidden);
        if (gpt2) { matvec(mo, W.wproj, l * dim * hidden, ha, hidden, dim); for (let i = 0; i < dim; i++) mo[i] += W.bproj[l * dim + i]; }
        else matvec(mo, W.w2, l * dim * hidden, ha, hidden, dim);
        macs += hidden * dim;
        if (ctl && ctl.ablate) applyAblate(ctl, 'mlp', l, mo, pos);
        if (ctl && ctl.patch) applyPatch(ctl.patch, 'mlp_out', l, pos, mo);
        if (cap && cap.mlp_out) cap.mlp_out[l].set(mo, pos * dim);
        for (let i = 0; i < dim; i++) x[i] += mo[i];
        if (ctl && ctl.steer) for (const st of ctl.steer) if (st.layer === l && pos >= (st.start || 0)) for (let i = 0; i < dim; i++) x[i] += st.alpha * st.vec[i];
        if (ctl && ctl.patch) applyPatch(ctl.patch, 'resid_post', l, pos, x);
        if (cap && cap.resid_post) cap.resid_post[l].set(x, pos * dim);
      }
      const logits = new Float32Array(V);
      const fs = gpt2 ? layernorm(xb, x, W.lnfw, W.lnfb, 0, dim, cfg.eps) : rmsnorm(xb, x, W.rmsFinal, 0, dim, cfg.eps);
      if (cap && cap.final_scale) cap.final_scale[pos] = fs;
      if (cap && cap.final_norm) cap.final_norm.set(xb, pos * dim);
      matvec(logits, gpt2 ? W.wte : W.cls, 0, xb, dim, V); macs += dim * V;
      cache.pos++; cache.macs += macs;
      return logits;
    }
    function applyPatch(list, point, l, pos, vec) { for (const p of list) if (p.point === point && p.layer === l && p.pos === pos) vec.set(p.value); }
    function applyAblate(ctl, kind, l, vec, pos) {
      for (const a of ctl.ablate) {
        if (a.layer !== l) continue;
        if (kind === 'head' && a.type === 'head') { const o = a.head * hs; for (let i = 0; i < hs; i++) vec[o + i] = a.mode === 'mean' ? ctl.means.z[l][o + i] : 0; }
        else if (kind === a.type && (kind === 'attn' || kind === 'mlp')) { const mm = kind === 'attn' ? 'attn_out' : 'mlp_out'; for (let i = 0; i < dim; i++) vec[i] = a.mode === 'mean' ? ctl.means[mm][l][i] : 0; }
      }
    }

    const shapes = { embed: 'd', resid_pre: 'Ld', resid_post: 'Ld', q: 'Ld', k_pre: 'Lk', k: 'Lk', v: 'Lk', z: 'Ld', attn_out: 'Ld', mlp_pre: 'Lh', mlp_act: 'Lh', mlp_out: 'Ld', attn_pattern: 'LHTT', final_norm: 'd', final_scale: '1' };
    function allocCap(names, n) {
      const cap = {}, w = { d: dim, k: kvDim, h: hidden };
      for (const raw of names || []) {
        const name = String(raw).replace(/\[\d+\]$/, ''); const sh = shapes[name];
        if (!sh) throw new Error('LM: titik tangkap tidak dikenal: ' + raw);
        if (sh === 'd') cap[name] = new Float32Array(n * dim);
        else if (sh === '1') cap[name] = new Float32Array(n);
        else if (sh === 'LHTT') cap[name] = Array.from({ length: L }, () => Array.from({ length: H }, () => new Float32Array(T * T)));
        else cap[name] = Array.from({ length: L }, () => new Float32Array(n * w[sh[1]]));
      }
      return cap;
    }

    /**
     * model.run(ids, opts) — forward seluruh deret (posisi 0…n−1) dengan KV cache internal.
     * opts: {capture: ['resid_post', 'attn_pattern', …], ablate: [{type:'head'|'attn'|'mlp', layer, head?, mode:'zero'|'mean'}],
     *        patch: [{point:'resid_pre'|'resid_post'|'z'|'attn_out'|'mlp_out', layer, pos, value}], steer: {layer, vec, alpha, start}|[…]}
     * → {logits: Float32Array(n·V), acts, n, V, last(), at(pos), macs}
     * Catatan (QA M41, 26 Des 2026): capture 'final_scale' menyimpan 1/s (kebalikan skala RMS/LN, nilai kembali rmsnorm),
     *   bukan s seperti hook_scale TransformerLens. 'attn_pattern' dialokasikan L×H×T×T dengan T = konteks model (indeks
     *   P[pos·T + t]), bukan n×n. ablate mode 'mean' memakai rata-rata posisi dari jalan bersih deret yang sama (tanpa vektor
     *   rata-rata dari luar, tanpa mode resample); patch mengganti seluruh vektor (tanpa irisan per head). M41 punya pola
     *   patch z bertingkat yang eksak untuk ablasi rata-rata/resample per head (labs.js M41).
     *   steer {layer} ditambahkan di AKHIR blok layer (sesudah MLP, sebelum capture resid_post), jadi setara resid_pre[layer+1];
     *   resid_pre[0] tidak bisa disetir (QA M42: lab memakai layer = l − 1 untuk menyetir resid_pre[l]).
     */
    model.run = (ids, opts = {}) => {
      const n = ids.length; if (n > T) throw new Error(`LM.run: ${n} token melebihi konteks ${T}`);
      const ctl = { patch: opts.patch && [].concat(opts.patch), steer: opts.steer && [].concat(opts.steer), ablate: opts.ablate && [].concat(opts.ablate) };
      if (ctl.ablate && ctl.ablate.some((a) => a.mode === 'mean')) { // rata-rata dari jalan bersih pada deret yang sama
        const clean = model.run(ids, { capture: ['z', 'attn_out', 'mlp_out'] }), mean = (arr, w) => arr.map((a) => { const m = new Float32Array(w); for (let p = 0; p < n; p++) for (let i = 0; i < w; i++) m[i] += a[p * w + i] / n; return m; });
        ctl.means = { z: mean(clean.acts.z, dim), attn_out: mean(clean.acts.attn_out, dim), mlp_out: mean(clean.acts.mlp_out, dim) };
      }
      ctl.cap = allocCap(opts.capture, n);
      const cache = model.newCache(), logits = new Float32Array(n * V);
      for (let p = 0; p < n; p++) logits.set(forwardPos(ids[p], cache, ctl), p * V);
      return { logits, acts: ctl.cap, n, V, macs: cache.macs, last: () => logits.subarray((n - 1) * V, n * V), at: (p) => logits.subarray(p * V, (p + 1) * V) };
    };
    /** model.step(id, cache, opts) — satu token baru; cache dari model.newCache(); opts sama dengan run (steer, ablate mode 'zero', patch). */
    model.step = (id, cache, opts = {}) => forwardPos(id, cache, opts.steer || opts.ablate || opts.patch ? { steer: opts.steer && [].concat(opts.steer), ablate: opts.ablate && [].concat(opts.ablate), patch: opts.patch && [].concat(opts.patch) } : null);
    /** model.lens(resid) — logit lens: norm akhir + unembedding atas satu vektor residual */
    model.lens = (resid) => { const out = new Float32Array(V), t = new Float32Array(dim); if (gpt2) layernorm(t, resid, W.lnfw, W.lnfb, 0, dim, cfg.eps); else rmsnorm(t, resid, W.rmsFinal, 0, dim, cfg.eps); return matvec(out, gpt2 ? W.wte : W.cls, 0, t, dim, V); };
    /** tampilan bobot per layer: {name: {data, shape}} */
    model.layer = (l) => gpt2 ? {} : {
      rms_att: { data: W.rmsAtt.subarray(l * dim, (l + 1) * dim), shape: [dim] }, wq: { data: W.wq.subarray(l * dim * dim, (l + 1) * dim * dim), shape: [dim, dim] },
      wk: { data: W.wk.subarray(l * kvDim * dim, (l + 1) * kvDim * dim), shape: [kvDim, dim] }, wv: { data: W.wv.subarray(l * kvDim * dim, (l + 1) * kvDim * dim), shape: [kvDim, dim] },
      wo: { data: W.wo.subarray(l * dim * dim, (l + 1) * dim * dim), shape: [dim, dim] }, rms_ffn: { data: W.rmsFfn.subarray(l * dim, (l + 1) * dim), shape: [dim] },
      w1: { data: W.w1.subarray(l * hidden * dim, (l + 1) * hidden * dim), shape: [hidden, dim] }, w2: { data: W.w2.subarray(l * dim * hidden, (l + 1) * dim * hidden), shape: [dim, hidden] },
      w3: { data: W.w3.subarray(l * hidden * dim, (l + 1) * hidden * dim), shape: [hidden, dim] },
    };
    return model;
  };

  /** MAC (kali-tambah) memproses n token: dengan KV cache (tiap token sekali) atau tanpa cache (prefiks dihitung ulang tiap langkah). */
  LM.macs = (cfg, n, { cache = true } = {}) => {
    const { dim, kvDim, V, L, hs, H } = cfg, hidden = cfg.hidden || 4 * dim, mlp = cfg.arch === 'gpt2' ? 2 * dim * hidden : 3 * dim * hidden;
    const perTok = L * (2 * dim * dim + 2 * dim * kvDim + mlp) + dim * V, att = (p) => L * H * 2 * (p + 1) * hs;
    const prefix = (m) => { let s = 0; for (let p = 0; p < m; p++) s += perTok + att(p); return s; };
    if (cache) return prefix(n);
    let s = 0; for (let m = 1; m <= n; m++) s += prefix(m); return s;
  };

  /* ---------- sampling (normatif R26 §7.0) ---------- */
  const softmaxInPlace = (z) => { let m = -Infinity; for (let i = 0; i < z.length; i++) if (z[i] > m) m = z[i]; let s = 0; for (let i = 0; i < z.length; i++) { z[i] = z[i] === -Infinity ? 0 : exp(z[i] - m); s += z[i]; } for (let i = 0; i < z.length; i++) z[i] /= s; return z; };
  LM.sample = {
    /**
     * process(logits, opts, ctx) → Float64Array peluang.
     * opts: {bias:{id:b}|[[id,b]], repetitionPenalty, frequencyPenalty, presencePenalty, mask, temperature, topK, topP, minP}; ctx: ID konteks.
     */
    process(logits, o = {}, ctx = o.ctx || []) {
      const V = logits.length, z = Float64Array.from(logits);
      if (o.bias) for (const [t, b] of Array.isArray(o.bias) ? o.bias : Object.entries(o.bias)) z[+t] += b;
      const rep = o.repetitionPenalty == null ? 1 : o.repetitionPenalty;
      if (rep !== 1) for (const t of new Set(ctx)) z[t] = z[t] < 0 ? z[t] * rep : z[t] / rep;
      if (o.frequencyPenalty || o.presencePenalty) { const c = new Map(); for (const t of ctx) c.set(t, (c.get(t) || 0) + 1); for (const [t, n] of c) z[t] -= n * (o.frequencyPenalty || 0) + (o.presencePenalty || 0); }
      if (o.mask) for (let i = 0; i < V; i++) if (!o.mask[i]) z[i] = -Infinity;
      const T = o.temperature == null ? 1 : o.temperature;
      if (T === 0) { let a = 0; for (let i = 1; i < V; i++) if (z[i] > z[a]) a = i; const p = new Float64Array(V); p[a] = 1; return p; }
      if (T !== 1) for (let i = 0; i < V; i++) z[i] /= T;
      const k = o.topK || 0;
      if (k > 0 && k < V) { const s = Array.from(z).sort((a, b) => b - a), thr = s[k - 1]; for (let i = 0; i < V; i++) if (z[i] < thr) z[i] = -Infinity; }
      const tp = o.topP == null ? 1 : o.topP;
      if (tp < 1) {
        const p = softmaxInPlace(Float64Array.from(z)), idx = Array.from({ length: V }, (_, i) => i).sort((a, b) => z[a] - z[b] || a - b);
        let cum = 0; for (let r = 0; r < V; r++) { const i = idx[r]; cum += p[i]; if (cum <= 1 - tp && r < V - 1) z[i] = -Infinity; }
      }
      const mp = o.minP || 0;
      if (mp > 0) { const p = softmaxInPlace(Float64Array.from(z)); let a = 0, pm = 0; for (let i = 0; i < V; i++) if (p[i] > pm) { pm = p[i]; a = i; } for (let i = 0; i < V; i++) if (i !== a && p[i] < mp * pm) z[i] = -Infinity; }
      return softmaxInPlace(z);
    },
    /** pick(probs, rng|u): aturan c > u·S dengan tepat satu uniform per token */
    pick(probs, r) {
      const u = typeof r === 'number' ? r : r.uniform(); let S = 0; for (let i = 0; i < probs.length; i++) S += probs[i];
      const x = u * S; let c = 0, lastPos = 0; for (let i = 0; i < probs.length; i++) { if (probs[i] > 0) lastPos = i; c += probs[i]; if (c > x) return i; }
      return lastPos;
    },
    softmax: (logits, T = 1) => softmaxInPlace(Float64Array.from(logits, (v) => v / T)),
    /** k token teratas: [{id, p}] */
    top(probs, k = 10) { return Array.from(probs, (p, id) => ({ id, p })).sort((a, b) => b.p - a.p || a.id - b.id).slice(0, k); },
    entropy(probs) { let h = 0; for (const p of probs) if (p > 0) h -= p * log(p); return h; },
  };

  /**
   * LM.generate(model, prompt, opts) — generasi dengan KV cache.
   * opts: {steps=64, seed|rng, temperature, topK, topP, minP, repetitionPenalty, frequencyPenalty, presencePenalty, bias, mask,
   *        stopAtBos=true, steer, onStep(info)} → {ids, prompt: n, text, steps:[{id, p, logp, kept, entropy}]}
   * Konteks penalti = semua ID prompt (termasuk BOS) + token yang dihasilkan (sama dengan skrip acuan R26).
   */
  function* genIter(model, prompt, o) {
    const ids = typeof prompt === 'string' ? model.tok.encode(prompt) : prompt.slice();
    const rng = o.rng || LM.rng(o.seed == null ? 1 : o.seed), cache = model.newCache(), n0 = ids.length, steps = [];
    const steer = o.steer && [].concat(o.steer).map((s) => Object.assign({ start: n0 }, s));
    let logits = null;
    for (let i = 0; i < n0; i++) logits = model.step(ids[i], cache, { steer });
    for (let s = 0; s < (o.steps == null ? 64 : o.steps) && cache.pos < model.cfg.T; s++) {
      const raw = LM.sample.softmax(logits), pr = LM.sample.process(logits, o, ids), nxt = LM.sample.pick(pr, rng);
      const info = { id: nxt, p: pr[nxt], pRaw: raw[nxt], logp: log(raw[nxt]), kept: pr.reduce((a, v) => a + (v > 0 ? 1 : 0), 0), entropy: LM.sample.entropy(raw) };
      steps.push(info); if (o.onStep) o.onStep(info);
      yield info;
      if (nxt === BOS && o.stopAtBos !== false) break;
      ids.push(nxt); logits = model.step(nxt, cache, { steer });
    }
    return { ids, prompt: n0, text: model.tok ? model.tok.decode(ids.slice(n0)) : '', steps, macs: cache.macs };
  }
  LM.generate = (model, prompt, o = {}) => { const it = genIter(model, prompt, o); let r; while (!(r = it.next()).done); return r.value; };
  /**
   * LM.generateAsync(model, prompt, opts) — sama persis dengan LM.generate (urutan RNG dan hasil identik), tetapi dikerjakan
   * per potongan ≤ opts.budgetMs (default 12 ms) per frame agar interaksi tetap < 100 ms. → Promise hasil (null bila dibatalkan)
   * dengan .cancel(). opts.onStep(info) dipanggil tiap token (untuk animasi). Usul builder M01 (genChunked).
   */
  LM.generateAsync = (model, prompt, o = {}) => {
    const it = genIter(model, prompt, o), budget = o.budgetMs || 12, raf = typeof requestAnimationFrame !== 'undefined' ? requestAnimationFrame : (f) => setTimeout(f, 0);
    let cancelled = false;
    const tick = (resolve, reject) => {
      if (cancelled) { resolve(null); return; }
      const t0 = performance.now();
      try { let r; do { r = it.next(); if (r.done) { resolve(r.value); return; } } while (performance.now() - t0 < budget && !cancelled); } catch (e) { reject(e); return; }
      raf(() => tick(resolve, reject));
    };
    const promise = new Promise((res, rej) => tick(res, rej));
    promise.cancel = () => { cancelled = true; };
    return promise;
  };

  /** LM.beam(model, ids, {width=3, steps=8, lengthPenalty=0}) → beam akhir terurut [{ids, logp, score}] (penalti panjang gaya GNMT bila α > 0) */
  LM.beam = (model, ids, { width = 3, steps = 8, lengthPenalty = 0 } = {}) => {
    const lp = (n) => (lengthPenalty > 0 ? pow((5 + n) / 6, lengthPenalty) : 1);
    let beams = [{ ids: ids.slice(), logp: 0, done: false }];
    for (let s = 0; s < steps; s++) {
      const cand = [];
      for (const b of beams) {
        if (b.done) { cand.push(b); continue; }
        const pr = LM.sample.softmax(model.run(b.ids).last());
        for (const { id, p } of LM.sample.top(pr, width)) cand.push({ ids: b.ids.concat(id), logp: b.logp + log(p), done: id === BOS });
      }
      cand.forEach((c) => { c.score = c.logp / lp(c.ids.length - ids.length); });
      beams = cand.sort((a, b) => b.score - a.score).slice(0, width);
      if (beams.every((b) => b.done)) break;
    }
    return beams;
  };
  /** LM.tree(model, ids, {depth=3, branch=3}) → pohon {id, p, pPath, children} dari token teratas tiap langkah */
  LM.tree = (model, ids, { depth = 3, branch = 3 } = {}) => {
    const grow = (prefix, d, pPath) => {
      if (d === 0) return [];
      const pr = LM.sample.softmax(model.run(prefix).last());
      return LM.sample.top(pr, branch).map(({ id, p }) => ({ id, p, pPath: pPath * p, children: id === BOS ? [] : grow(prefix.concat(id), d - 1, pPath * p) }));
    };
    return { id: ids[ids.length - 1], p: 1, pPath: 1, children: grow(ids.slice(), depth, 1) };
  };

  /* ---------- kuantisasi bobot ---------- */
  /**
   * LM.quant(model, {bits=8, perChannel=true, scheme='sym'|'asym'|'ternary', target='linear'|'all', rounding='rne'})
   * → {model: salinan model dengan bobot terdekuantisasi, stats: [{name, bits, maxErr, rmse, relErr}]}
   * perChannel=false = satu skala per matriks per layer (bobot linear bertumpuk L layer dipotong per layer; tok/wte satu matriks).
   * asym: rentang selalu memuat 0 (lo ≤ 0 ≤ hi) dan titik nol dijepit ke [0, 2^bits − 1]. (Perbaikan QA M38, 26 Des 2026.)
   */
  LM.quant = (model, { bits = 8, perChannel = true, scheme = 'sym', target = 'linear', rounding = 'rne' } = {}) => {
    const cfg = model.cfg, W = {}, stats = [], rnd = rounding === 'rne' ? rne : round;
    const lin = cfg.arch === 'gpt2' ? ['wq', 'wk', 'wv', 'wo', 'wfc', 'wproj'] : ['wq', 'wk', 'wv', 'wo', 'w1', 'w2', 'w3'];
    const names = target === 'all' ? lin.concat(cfg.arch === 'gpt2' ? ['wte'] : ['tok']) : lin;
    const rowLen = (name) => { const { dim, kvDim } = cfg, hidden = cfg.hidden || 4 * dim; return { wq: dim, wk: dim, wv: dim, wo: dim, w1: dim, w3: dim, wfc: dim, w2: hidden, wproj: hidden, tok: dim, wte: dim }[name]; };
    for (const [k, a] of Object.entries(model.W)) W[k] = a;
    for (const name of names) {
      const src = model.W[name], out = new Float32Array(src.length), n = perChannel ? rowLen(name) : (name === 'tok' || name === 'wte' ? src.length : src.length / cfg.L);
      let se = 0, ss = 0, me = 0;
      for (let r = 0; r < src.length; r += n) {
        const row = src.subarray(r, r + n);
        if (scheme === 'ternary') { let s = 0; for (const v of row) s += abs(v); s = s / row.length || 1e-8; for (let i = 0; i < row.length; i++) out[r + i] = s * max(-1, min(1, rnd(row[i] / s))); }
        else if (scheme === 'asym') { let lo = 0, hi = 0; for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v; } const qmax = 2 ** bits - 1, s = (hi - lo) / qmax || 1e-8, zp = max(0, min(qmax, rnd(-lo / s))); for (let i = 0; i < row.length; i++) out[r + i] = s * (max(0, min(qmax, rnd(row[i] / s) + zp)) - zp); }
        else { let mx = 0; for (const v of row) mx = max(mx, abs(v)); const qmax = 2 ** (bits - 1) - 1, s = mx / qmax || 1e-8; for (let i = 0; i < row.length; i++) out[r + i] = s * max(-qmax, min(qmax, rnd(row[i] / s))); }
      }
      for (let i = 0; i < src.length; i++) { const e = out[i] - src[i]; se += e * e; ss += src[i] * src[i]; me = max(me, abs(e)); }
      W[name] = out; stats.push({ name, bits: scheme === 'ternary' ? 1.58 : bits, maxErr: me, rmse: sqrt(se / src.length), relErr: sqrt(se / (ss || 1)) });
    }
    if (cfg.shared && W.tok !== model.W.tok) W.cls = W.tok;
    const q = LM.build(Object.assign({}, cfg), W); q.tok = model.tok; q.meta = model.meta;
    return { model: q, stats };
  };

  /** perplexity model atas deret ID (rata-rata NLL token 1…n−1) */
  LM.perplexity = (model, ids) => { const r = model.run(ids); let nll = 0; for (let p = 0; p < ids.length - 1; p++) { const pr = LM.sample.softmax(r.at(p)); nll -= log(max(pr[ids[p + 1]], 1e-30)); } return exp(nll / (ids.length - 1)); };
})();
