/* =========================================================================
   M26 · Decoding, Sampling & Structured Output — lab interaktif
   hero-m26 · lab-sampling-playground · lab-pohon-generasi-3d · lab-penalti · lab-constrained · lab-speculative
   Semua angka dihitung di browser dengan model stories260K (assets/models/stories260k.js, LM) dan sampler normatif
   R26 §7.0 (LM.sample.process / LM.sample.pick, mulberry32). Draft bigram lab-speculative: data.js (labdata, sidecar R26).
   Vektor uji: research/R26-decoding-sampling.md §7 dan sidecar research/data/R26-decoding-sampling.json.
   ========================================================================= */
(function () {
  'use strict';
  const M26 = (VAI.m26 = VAI.m26 || {});
  const BOS = 1;

  /* ---------- utilitas tampilan ---------- */
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
  const nfx = (v, d = 4) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d }).replace('-', '−');
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const segSet = (seg, v) => { if (!seg) return; seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === v; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); }); seg.dataset.value = v || ''; };
  const reduced = () => typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const raf = (f) => (typeof requestAnimationFrame !== 'undefined' ? requestAnimationFrame(f) : setTimeout(f, 0));
  /** angka kecil: 0,0000 tidak informatif → tampilkan 2·10⁻⁵ */
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const small = (v, d = 4) => { if (v === 0) return '0'; if (Math.abs(v) >= 10 ** -d) return nf(v, d); const e = Math.floor(Math.log10(Math.abs(v))), mm = v / 10 ** e; return nf(mm, mm < 9.95 && Math.abs(mm - Math.round(mm)) > 0.05 ? 1 : 0).replace(/,0$/, '') + '·10' + String(e).split('').map((ch) => SUP[ch]).join(''); };
  M26.small = small;

  /* ---------- model dan token ---------- */
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  M26.model = model;
  const byteRe = /^<0x([0-9A-Fa-f]{2})>$/;
  /** string mentah token: potongan apa adanya (spasi depan ikut), token byte → karakter */
  const tokStr = (m, t) => { const v = m.tok.vocab[t], b = byteRe.exec(v); return b ? String.fromCharCode(parseInt(b[1], 16)) : v; };
  /** label tampilan token (JSON agar spasi terlihat) */
  const tokLab = (m, t) => (t === BOS ? '<s>' : JSON.stringify(tokStr(m, t)));
  M26.tokStr = tokStr;
  /** cache kecil seukuran kebutuhan (LM.step hanya menulis/membaca posisi ≤ pos) */
  const smallCache = (m, n) => { const kv = m.cfg.kvDim, L = m.cfg.L, len = Math.min(m.cfg.T, n) * kv; return { pos: 0, k: Array.from({ length: L }, () => new Float32Array(len)), v: Array.from({ length: L }, () => new Float32Array(len)), macs: 0 }; };
  const cloneCache = (c) => ({ pos: c.pos, k: c.k.map((a) => a.slice()), v: c.v.map((a) => a.slice()), macs: 0 });
  /** prefill: jalankan ids ke cache, kembalikan logit posisi terakhir */
  const prefill = (m, ids, cache) => { let lg = null; for (const t of ids) lg = m.step(t, cache); return lg; };
  /** encode prompt; > 500 token dipotong kiri (BOS dipertahankan) */
  const encodePrompt = (m, text, maxLen = 500) => { let ids = m.tok.encode(text || ''); let cut = false; if (ids.length > maxLen) { ids = [BOS].concat(ids.slice(ids.length - maxLen + 1)); cut = true; } return { ids, cut }; };
  M26.encodePrompt = encodePrompt;
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const H = (p) => LM.sample.entropy(p);
  const kept = (p) => { let n = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) n++; return n; };

  /* =====================================================================
     CORE 1 — sampling langkah demi langkah (lab-sampling-playground, hero)
     o: {temperature, topK, topP, minP, repetitionPenalty, …}; satu rng.uniform() per token (aturan pick R26 §7.0).
     Konteks penalti = semua ID prompt (termasuk BOS) + token yang dihasilkan, sama dengan LM.generate.
     ===================================================================== */
  /** generator: satu yield per token; hasil akhir lewat return (dipakai UI per frame dan sampleRun) */
  M26.sampleGen = function* (m, ids0, o, maxSteps, opt = {}) {
    const ids = ids0.slice(), n0 = ids.length, cache = m.newCache(), rng = LM.rng(o.seed == null ? 1 : o.seed), steps = [];
    const res = { ids, n0, steps, sumLp: 0, ppl: NaN, ended: false, text: '' };
    const fin = () => { const gen = ids.slice(n0), nLp = steps.filter((s) => !s.end).length; res.text = m.tok.decode(gen); res.ppl = nLp ? Math.exp(-res.sumLp / nLp) : NaN; return res; };
    let lg = prefill(m, ids, cache);
    for (let s = 0; s < maxSteps && cache.pos < m.cfg.T; s++) {
      const raw = LM.sample.softmax(lg), pr = LM.sample.process(lg, o, ids), u = rng.uniform(), id = LM.sample.pick(pr, u);
      const st = { id, u, pRaw: raw[id], p: pr[id], kept: kept(pr), Hraw: H(raw), Hproc: H(pr) };
      if (opt.keep) { st.raw = Float32Array.from(raw); st.pr = Float32Array.from(pr); }
      steps.push(st);
      if (id === BOS) { st.end = true; res.ended = true; fin(); yield res; break; }
      res.sumLp += Math.log(raw[id]); ids.push(id); lg = m.step(id, cache);
      fin(); yield res;
    }
    return fin();
  };
  M26.sampleRun = (m, ids0, o, maxSteps, opt = {}) => { const it = M26.sampleGen(m, ids0, o, maxSteps, opt); let r = it.next(), last = null; while (!r.done) { last = r.value; r = it.next(); } return r.value || last; };
  /** jalankan generator per potongan ≤ budget ms per frame; kembalikan {cancel} */
  const drive = (it, onChunk, onDone, budget = 12) => {
    let dead = false, last = null;
    const tick = () => {
      if (dead) return; const t0 = performance.now(); let r;
      do { r = it.next(); if (!r.done) last = r.value; } while (!r.done && performance.now() - t0 < budget);
      if (r.done) { const v = r.value || last; if (onChunk) onChunk(v, true); if (onDone) onDone(v); return; }
      if (onChunk) onChunk(last, false); raf(tick);
    };
    raf(tick);
    return { cancel() { dead = true; } };
  };

  /* =====================================================================
     CORE 2 — pohon lanjutan, beam ber-cache, jalur (lab-pohon-generasi-3d)
     DFS memakai SATU cache: sebelum melangkah ke anak di kedalaman d, cache.pos = n0 + d − 1. Attention hanya membaca
     posisi ≤ pos, jadi entri basi di belakang tidak pernah dipakai. Jumlah forward = jumlah simpul dalam.
     ===================================================================== */
  M26.tree = (m, ids, depth, branch) => {
    const n0 = ids.length, cache = smallCache(m, n0 + depth + 1), lg0 = prefill(m, ids, cache); let forwards = 0;
    const grow = (lg, d, cum, logp) => LM.sample.top(LM.sample.softmax(lg), branch).filter((e) => e.p > 0).map(({ id, p }) => {
      const nd = { id, p, cum: cum * p, logp: logp + Math.log(p), depth: d, kids: [] };
      if (d < depth && id !== BOS) { cache.pos = n0 + d - 1; const l2 = m.step(id, cache); forwards++; nd.kids = grow(l2, d + 1, nd.cum, nd.logp); }
      return nd;
    });
    const root = { id: ids[n0 - 1], p: 1, cum: 1, logp: 0, depth: 0, kids: grow(lg0, 1, 1, 0) };
    let mass = 0, leaves = 0; const walk = (nd) => { if (!nd.kids.length) { if (nd.depth > 0) { mass += nd.cum; leaves++; } return; } nd.kids.forEach(walk); }; walk(root);
    return { root, mass, leaves, forwards };
  };
  /** informasi per langkah sebuah jalur: [{id, p, cum, logp}] (p = peluang model asli) */
  M26.pathInfo = (m, ids, path) => {
    const cache = smallCache(m, ids.length + path.length + 1); let lg = prefill(m, ids, cache), cum = 1, logp = 0;
    return path.map((id) => { const p = LM.sample.softmax(lg)[id]; cum *= p; logp += Math.log(p); const r = { id, p, cum, logp }; if (id !== BOS) lg = m.step(id, cache); return r; });
  };
  /** beam search dengan cache per beam: skor Σ log p, kandidat = top-width per beam (cukup untuk top-width total). */
  M26.beam = (m, ids, width, steps) => {
    const n0 = ids.length, c0 = smallCache(m, n0 + steps + 1), lg0 = prefill(m, ids, c0); let scored = 0;
    let beams = [{ toks: [], logp: 0, lg: lg0, cache: c0, done: false }];
    for (let s = 0; s < steps; s++) {
      const cand = [];
      for (const b of beams) {
        if (b.done) { cand.push(b); continue; }
        const pr = LM.sample.softmax(b.lg); scored += pr.length;
        for (const { id, p } of LM.sample.top(pr, width)) cand.push({ parent: b, id, logp: b.logp + Math.log(p) });
      }
      cand.sort((a, b) => b.logp - a.logp);
      beams = cand.slice(0, width).map((c) => {
        if (!c.parent) return c;
        const toks = c.parent.toks.concat(c.id), done = c.id === BOS;
        if (done) return { toks, logp: c.logp, done: true };
        const cache = cloneCache(c.parent.cache), lg = m.step(c.id, cache);
        return { toks, logp: c.logp, lg, cache, done: false };
      });
      if (beams.every((b) => b.done)) break;
    }
    return { beams: beams.map((b) => ({ toks: b.toks, logp: b.logp })), scored };
  };
  /** greedy murni k langkah: {toks, logp} */
  M26.greedy = (m, ids, steps) => {
    const cache = smallCache(m, ids.length + steps + 1); let lg = prefill(m, ids, cache), logp = 0; const toks = [];
    for (let s = 0; s < steps; s++) { const pr = LM.sample.softmax(lg), id = argmax(pr); logp += Math.log(pr[id]); toks.push(id); if (id === BOS) break; lg = m.step(id, cache); }
    return { toks, logp };
  };
  /** satu jalur sampling (seed, T) sepanjang depth langkah */
  M26.samplePath = (m, ids, depth, T, seed) => {
    const cache = smallCache(m, ids.length + depth + 1), rng = LM.rng(seed); let lg = prefill(m, ids, cache); const toks = [];
    for (let s = 0; s < depth; s++) { const id = LM.sample.pick(LM.sample.process(lg, { temperature: T }), rng); toks.push(id); if (id === BOS) break; lg = m.step(id, cache); }
    return toks;
  };

  /* =====================================================================
     CORE 3 — penalti pengulangan (lab-penalti)
     kind: 'rep' (θ, multiplikatif) | 'freq' | 'pres' (aditif). window: 0 = seluruh konteks (transformers), 64 = repeat_last_n llama.cpp.
     ===================================================================== */
  const penOpts = (kind, val) => (kind === 'rep' ? { repetitionPenalty: val } : kind === 'freq' ? { frequencyPenalty: val } : { presencePenalty: val });
  M26.penOpts = penOpts;
  M26.penaltyGen = function* (m, ids0, cfg) {
    const { kind, val, window: win = 0, steps = 120, T = 0, seed = 1948, keepFirst = true } = cfg;
    const ids = ids0.slice(), n0 = ids.length, cache = m.newCache(), rng = LM.rng(seed), o = Object.assign({ temperature: T }, penOpts(kind, val));
    let lg = prefill(m, ids, cache); const first = keepFirst ? { z: Float32Array.from(lg), ctx: ids.slice() } : null;
    const res = () => { const out = ids.slice(n0); return { ids, n0, out, text: m.tok.decode(out), first, d4: M26.distinct(out, 4), ended: ended }; };
    let ended = false;
    for (let s = 0; s < steps && cache.pos < m.cfg.T; s++) {
      const ctx = win > 0 ? ids.slice(-win) : ids, pr = LM.sample.process(lg, o, ctx), id = LM.sample.pick(pr, rng);
      if (id === BOS) { ended = true; break; }
      ids.push(id); lg = m.step(id, cache);
      if (s % 8 === 7) yield null;
    }
    return res();
  };
  M26.penaltyRun = (m, ids0, cfg) => { const it = M26.penaltyGen(m, ids0, cfg); let r = it.next(); while (!r.done) r = it.next(); return r.value; };
  /** distinct-n = n-gram unik / jumlah n-gram */
  M26.distinct = (out, n = 4) => { const g = new Set(); let tot = 0; for (let i = 0; i + n <= out.length; i++) { g.add(out.slice(i, i + n).join(',')); tot++; } return tot ? g.size / tot : 1; };
  /** posisi token yang termasuk 4-gram yang muncul ≥ 2 kali */
  M26.loopMask = (out, n = 4) => { const cnt = new Map(); for (let i = 0; i + n <= out.length; i++) { const k = out.slice(i, i + n).join(','); cnt.set(k, (cnt.get(k) || 0) + 1); } const mask = new Uint8Array(out.length); for (let i = 0; i + n <= out.length; i++) if (cnt.get(out.slice(i, i + n).join(',')) > 1) for (let j = 0; j < n; j++) mask[i + j] = 1; return mask; };
  /** logit sesudah penalti (tanpa temperature) untuk diagram batang */
  M26.penalize = (z, ctx, kind, val) => { const o = penOpts(kind, val), zz = Float64Array.from(z); if (o.repetitionPenalty && o.repetitionPenalty !== 1) for (const t of new Set(ctx)) zz[t] = zz[t] < 0 ? zz[t] * o.repetitionPenalty : zz[t] / o.repetitionPenalty; if (o.frequencyPenalty || o.presencePenalty) { const c = new Map(); for (const t of ctx) c.set(t, (c.get(t) || 0) + 1); for (const [t, n] of c) zz[t] -= n * (o.frequencyPenalty || 0) + (o.presencePenalty || 0); } return zz; };

  /* =====================================================================
     CORE 4 — automaton kekangan (lab-constrained). DFA karakter: trans[q] = [[himpunanKarakter, q'], …]; final tanpa transisi keluar.
     Pemetaan vocabulary (R26 §7.4): str(t) = potongan apa adanya, token byte <0xNN> → chr(NN); token 0–2 dan token
     berkarakter non-ASCII tidak pernah sah; allowed[q][t] = run(q, str(t)) ≠ null; dihitung malas per keadaan.
     ===================================================================== */
  const DIG = '0123456789', AZ = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';
  const dfa = (trans, finals, extra) => Object.assign({ trans, finals: new Set(finals), step(q, ch) { for (const [cls, nx] of trans[q] || []) if (cls.includes(ch)) return nx; return null; }, run(q, s) { for (const ch of s) { q = this.step(q, ch); if (q == null) return null; } return q; } }, extra || {});
  M26.makeK1 = () => {
    const tr = {}; let nid = 1; const words = [' red', ' blue', ' green', ' pink'], ends = [];
    for (const w of words) { let q = 0; for (const ch of w) { let nx = null; for (const [cls, n] of tr[q] || []) if (cls === ch) nx = n; if (nx == null) { nx = nid++; (tr[q] = tr[q] || []).push([ch, nx]); } q = nx; } ends.push(q); }
    const dot = nid++; ends.forEach((e) => (tr[e] = tr[e] || []).push(['.', dot]));
    return dfa(tr, [dot], { id: 'K1', n: nid, words });
  };
  M26.makeK2 = () => dfa({ 0: [['0', 1], ['12', 2], ['3', 3]], 1: [['123456789', 4]], 2: [[DIG, 4]], 3: [['01', 4]], 4: [['-', 5]], 5: [['0', 6], ['1', 7]], 6: [['123456789', 8]], 7: [['012', 8]], 8: [['-', 9]], 9: [['2', 10]], 10: [['0', 11]], 11: [[DIG, 12]], 12: [[DIG, 13]] }, [13], { id: 'K2', n: 14 });
  M26.makeK3 = () => {
    const tr = {}, lit = (text, start) => { let q = start; for (let i = 0; i < text.length; i++) { const nx = q + 1; tr[q] = [[text[i], nx]]; q = nx; } return q; };
    const s = lit('{"nama": "', 0); tr[s] = [[AZ, 11]];
    for (let i = 0; i < 8; i++) { const ns = 11 + i; tr[ns] = [['"', 19]].concat(i < 7 ? [[AZ, ns + 1]] : []); }
    const s2 = lit(', "umur": ', 19); tr[s2] = [['123456789', 30]]; tr[30] = [['}', 32], [DIG, 31]]; tr[31] = [['}', 32]];
    return dfa(tr, [32], { id: 'K3', n: 33 });
  };
  /** mask token sah per keadaan (cache) untuk model 260K */
  M26.maskFor = (m, A) => {
    const cache = new Map(), V = m.cfg.V, strs = Array.from({ length: V }, (_, t) => tokStr(m, t));
    const okTok = strs.map((s, t) => t >= 3 && s.length > 0 && ![...s].some((ch) => ch.charCodeAt(0) > 127));
    return (q) => { if (cache.has(q)) return cache.get(q); const mk = new Uint8Array(V); if (!A.finals.has(q)) for (let t = 0; t < V; t++) if (okTok[t] && A.run(q, strs[t]) != null) mk[t] = 1; cache.set(q, mk); return mk; };
  };
  /**
   * generasi terkekang 260K. cfg: {A, prompt ids, greedy|T+seed, maxSteps, off (matikan kekangan)} → {ids, text, trace:[{q, nAllowed, mass, want, top:[[id,pm]], chosen, pRaw}], q}
   */
  M26.constrainedRun = (m, ids0, cfg) => {
    const { A, T = 0, seed = 1, maxSteps = 40, off = false } = cfg, mask = M26.maskFor(m, A), ids = ids0.slice(), cache = m.newCache(), rng = LM.rng(seed), V = m.cfg.V;
    let lg = prefill(m, ids, cache), q = 0; const trace = [], out = [];
    for (let s = 0; s < maxSteps && cache.pos < m.cfg.T; s++) {
      if (!off && A.finals.has(q)) break;
      const mk = mask(q), p = LM.sample.softmax(lg), want = argmax(lg);
      let mass = 0, nA = 0; for (let t = 0; t < V; t++) if (mk[t]) { mass += p[t]; nA++; }
      let pm; if (mass > 0) { pm = new Float64Array(V); for (let t = 0; t < V; t++) if (mk[t]) pm[t] = p[t] / mass; } else { pm = new Float64Array(V); for (let t = 0; t < V; t++) if (mk[t]) pm[t] = 1 / nA; }
      let id;
      if (off) id = T === 0 ? want : LM.sample.pick(LM.sample.process(lg, { temperature: T }), rng);
      else if (T === 0) id = argmax(pm);
      else { const z2 = Float64Array.from(lg); for (let t = 0; t < V; t++) if (!mk[t]) z2[t] = -Infinity; id = mass > 0 ? LM.sample.pick(LM.sample.process(z2, { temperature: T }), rng) : LM.sample.pick(pm, rng); }
      trace.push({ q, nAllowed: nA, mass, want, pm, p, chosen: id, pRaw: p[id], mask: mk });
      if (off && id === BOS) break;
      const q2 = off ? (q == null ? null : A.run(q, tokStr(m, id))) : A.run(q, tokStr(m, id));
      out.push(id); ids.push(id); q = q2; lg = m.step(id, cache);
      if (off && out.length >= (cfg.offSteps || 12)) break;
    }
    return { ids, out, text: out.map((t) => tokStr(m, t)).join(''), trace, q };
  };
  /** Bahasa Mini (token kata, distribusi eksak): pilihan tertutup lalu "." */
  M26.miniRun = (prefix, choices, cfg = {}) => {
    const V = TXT.mini.VOCAB, idOf = (w) => V.indexOf(w), allowedSets = [new Set(choices.map(idOf)), new Set([idOf('.')])], rng = LM.rng(cfg.seed || 1), T = cfg.T || 0, trace = [], words = prefix.slice();
    for (let q = 0; q < 2; q++) {
      const p = TXT.mini.nextDist(words), mk = new Uint8Array(V.length); allowedSets[q].forEach((t) => { mk[t] = 1; });
      let mass = 0; for (let t = 0; t < V.length; t++) if (mk[t]) mass += p[t];
      const pm = new Float64Array(V.length); for (let t = 0; t < V.length; t++) if (mk[t]) pm[t] = mass > 0 ? p[t] / mass : 1 / allowedSets[q].size;
      let id; if (T === 0) id = argmax(pm); else { const z = Array.from(pm, (v) => (v > 0 ? Math.log(v) : -Infinity)); id = LM.sample.pick(LM.sample.process(z, { temperature: T }), rng); }
      trace.push({ q, nAllowed: allowedSets[q].size, mass, want: argmax(p), pm, p, chosen: id, pRaw: p[id], mask: mk, uniform: !(mass > 0) });
      words.push(V[id]);
    }
    return { words, out: words.slice(prefix.length), trace };
  };

  /* =====================================================================
     CORE 5 — speculative decoding (lab-speculative), mereplikasi compute_d.py R26:
     sampling: k uniform untuk draft → 1 uniform per token draft yang dievaluasi → 1 uniform untuk resampling sisa/bonus.
     greedy: terima bila argmax target = token draft; tanpa RNG. Verifikasi = satu forward target atas k token (di sini
     dihitung berurutan dengan cache; "token per forward target" = token per verifikasi).
     ===================================================================== */
  let DRAFT = null;
  M26.draft = () => {
    if (DRAFT) return DRAFT;
    const D = (VAI.data && VAI.data.m26 && VAI.data.m26.labdata) || {}, V = 512, rows = new Map(), uni = new Float64Array(V).fill(1e-9);
    Object.entries(D.draft || {}).forEach(([prev, arr]) => { const q = new Float64Array(V); let s = 0; for (let i = 0; i < arr.length; i += 2) { q[arr[i]] = arr[i + 1]; s += arr[i + 1]; } let best = -1; for (let t = 0; t < V; t++) if (q[t] > 0 && (best < 0 || q[t] > q[best])) best = t; for (let t = 0; t < V; t++) q[t] /= s; rows.set(+prev, { q, best, n: s }); });
    const U = D.unigram || []; for (let i = 0; i < U.length; i += 2) uni[U[i]] += U[i + 1];
    let us = 0; for (let t = 0; t < V; t++) us += uni[t]; const uq = Float64Array.from(uni, (v) => v / us);
    DRAFT = { rows, uni: uq, uniBest: argmax(uni), q: (prev) => (rows.has(prev) ? rows.get(prev).q : uq), best: (prev) => (rows.has(prev) ? rows.get(prev).best : argmax(uni)), has: (prev) => rows.has(prev) };
    return DRAFT;
  };
  /** prompt lookup: kemunculan terakhir 2 token terakhir di konteks → usulkan ≤ k token sesudahnya */
  M26.lookup = (ctx, k) => { const n = ctx.length; if (n < 3) return []; const a = ctx[n - 2], b = ctx[n - 1]; for (let i = n - 3; i >= 1; i--) if (ctx[i - 1] === a && ctx[i] === b) return ctx.slice(i + 1, Math.min(n, i + 1 + k)); return []; };
  M26.specRun = (m, ids0, cfg) => { const it = M26.specGen(m, ids0, cfg); let r = it.next(); while (!r.done) r = it.next(); return r.value; };
  M26.specGen = function* (m, ids0, cfg) {
    const { k = 4, T = 1, seed = 100, mode = 'sampling', draft = 'bigram', nNew = 60 } = cfg, greedy = mode === 'greedy', D = M26.draft(), V = m.cfg.V;
    const ids = ids0.slice(), n0 = ids.length, cache = m.newCache(), rng = LM.rng(seed); let z = prefill(m, ids, cache);
    let produced = 0, calls = 0, acc = 0, evald = 0; const iters = [];
    while (produced < nNew && cache.pos + k + 1 < m.cfg.T) {
      if (iters.length) yield null;
      const base = cache.pos, d = [], qs = [];
      if (draft === 'lookup') { M26.lookup(ids, k).forEach((x) => { const q = new Float64Array(V); q[x] = 1; d.push(x); qs.push(q); }); }
      else { let prev = ids[ids.length - 1]; for (let j = 0; j < k; j++) { let x, q = null; if (greedy) x = D.best(prev); else { q = D.q(prev); x = LM.sample.pick(q, rng.uniform()); } d.push(x); qs.push(q); prev = x; } }
      const zs = [z]; for (const x of d) zs.push(m.step(x, cache));
      calls++;
      const it = { draft: d, res: [], ps: [], qs, y: -1, kind: 'bonus' }; let nOk = 0, y = -1;
      for (let j = 0; j < d.length; j++) {
        const x = d[j]; evald++;
        if (greedy) { const a = argmax(zs[j]); it.ps.push(LM.sample.softmax(zs[j])); if (a === x) { nOk++; it.res.push({ ok: true }); continue; } y = a; it.res.push({ ok: false }); it.kind = 'ganti'; break; }
        const pt = LM.sample.process(zs[j], { temperature: T }), ratio = Math.min(1, pt[x] / Math.max(qs[j][x], 1e-300)), u = rng.uniform(); it.ps.push(pt);
        if (u < ratio) { nOk++; it.res.push({ ok: true, ratio, u }); continue; }
        const rr = new Float64Array(V); let s = 0; for (let t = 0; t < V; t++) { rr[t] = Math.max(pt[t] - qs[j][t], 0); s += rr[t]; } for (let t = 0; t < V; t++) rr[t] /= s;
        y = LM.sample.pick(rr, rng.uniform()); it.res.push({ ok: false, ratio, u }); it.kind = 'ganti'; break;
      }
      if (y < 0) { const zl = zs[d.length]; y = greedy ? argmax(zl) : LM.sample.pick(LM.sample.process(zl, { temperature: T }), rng.uniform()); it.kind = d.length ? 'bonus' : 'biasa'; }
      acc += nOk; it.y = y; it.nOk = nOk; iters.push(it);
      const nw = d.slice(0, nOk).concat(y); nw.forEach((t) => ids.push(t)); produced += nw.length;
      cache.pos = base + nOk; z = m.step(y, cache);
    }
    const gen = ids.slice(n0);
    return { ids, n0, iters, produced, calls, accepted: acc, evaluated: evald, alpha: evald ? acc / evald : 0, tpv: calls ? produced / calls : 0, text: m.tok.decode(gen.slice(0, nNew)), gen };
  };
  /** harapan token per verifikasi untuk α konstan */
  M26.expTok = (a, k) => (a >= 1 ? k + 1 : (1 - Math.pow(a, k + 1)) / (1 - a));
  /** distribusi keluaran eksak satu posisi: q·min(1, p/q) + (1 − β)·(p − q)₊/Σ(p − q)₊ */
  M26.specDist = (p, q) => { const n = p.length, out = new Float64Array(n); let beta = 0, rs = 0; for (let i = 0; i < n; i++) { beta += Math.min(p[i], q[i]); rs += Math.max(0, p[i] - q[i]); } for (let i = 0; i < n; i++) out[i] = (q[i] > 0 ? q[i] * Math.min(1, p[i] / q[i]) : 0) + (rs > 0 ? (1 - beta) * Math.max(0, p[i] - q[i]) / rs : 0); return { out, beta }; };

  M26.PROMPTS_SPEC = ['Once upon a time', 'Lily and Ben were', 'Tom had a red ball', 'One day, a little bird', 'The sun was shining'];

  /* =====================================================================
     HERO — satu model, tiga aturan: greedy, T = 1, T = 2 pada prompt yang sama; seed berganti tiap putaran
     ===================================================================== */
  VAI.lab('hero-m26', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: model stories260K menulis lanjutan "Once upon a time" tiga kali dengan aturan berbeda (greedy, temperature 1, temperature 2). Greedy selalu sama; T = 1 berganti cerita tiap seed; T = 2 kacau.');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'stories260K di browser · bobot sama, hanya aturan pemilihan yang berbeda'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), m = model(), ids = m.tok.encode('Once upon a time'), N = 40;
    const LANES = [{ lab: 'Greedy · T = 0', o: { temperature: 0 } }, { lab: 'Sampling · T = 1,0', o: { temperature: 1 } }, { lab: 'Sampling · T = 2,0', o: { temperature: 2 } }];
    let w = 400, h = 320, seed = 1948, runs = [null, null, null], prevGreedy = null, same = null, shown = 0, phase = 'gen', lane = 0, tLast = 0, hold = 0, visible = true;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw(); };
    const pieces = (r) => { const out = []; let prev = ids[ids.length - 1]; for (const s of r.steps) { if (s.end) break; out.push({ t: m.tok.piece(prev, s.id), p: s.pRaw }); prev = s.id; } return out; };
    const draw = () => {
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const pad = 14, fs = w < 420 ? 11.5 : 12.5, capH = (cap.offsetHeight || 22) + 10;
      Plot.text(ctx, Plot.fitText(ctx, ['Prompt: "Once upon a time" · tiga aturan pemilihan', 'Prompt: "Once upon a time"'], w - 2 * pad, { size: fs + 1.5, weight: 700, theme: th }), pad, 24, { theme: th, size: fs + 1.5, weight: 700, color: th.ink });
      const top = 38, laneH = (h - top - capH - 6) / 3;
      LANES.forEach((L, k) => {
        const y0 = top + k * laneH, r = runs[k];
        ctx.fillStyle = th.panel2; Plot.rrect(ctx, pad - 4, y0 + 2, w - 2 * pad + 8, laneH - 6, 8); ctx.fill();
        Plot.text(ctx, L.lab, pad + 4, y0 + 18, { theme: th, size: fs, weight: 700, color: k === 0 ? th.orange : k === 1 ? th.accent : th.red });
        const tag = k === 0 && same != null ? (same ? 'identik dengan putaran lalu ✓' : 'berbeda') : 'seed ' + seed;
        Plot.text(ctx, tag, w - pad - 4, y0 + 18, { theme: th, size: fs - 1, color: th.muted, align: 'right' });
        if (!r) return;
        ctx.save(); ctx.font = `500 ${fs}px ${th.mono}`; ctx.textBaseline = 'middle';
        const lh = fs + 7, maxY = y0 + laneH - 10, xL = pad + 4, xR = w - pad - 4; let x = xL, y = y0 + 22 + lh / 2;
        // kelompokkan token menjadi kata (token baru berawalan spasi/baris baru memulai kata) supaya baris tidak patah di tengah kata
        const words = []; pieces(r).slice(0, shown).forEach((pc) => { const nl = pc.t.includes('\n'); if (!words.length || /^[\s]/.test(pc.t) || nl) words.push({ parts: [], nl }); words[words.length - 1].parts.push(pc); });
        let full = false;
        for (const wd of words) {
          if (wd.nl) { x = xL; y += lh; }
          const segs = wd.parts.map((pc) => ({ s: pc.t.replace(/\n/g, ''), p: pc.p })).filter((q) => q.s), ww = segs.reduce((a, q) => a + ctx.measureText(q.s).width, 0);
          if (x + ww > xR && x > xL) { x = xL; y += lh; }
          if (y > maxY) { full = true; break; }
          for (const q of segs) { const tw = ctx.measureText(q.s).width; ctx.globalAlpha = 0.1 + 0.5 * q.p; ctx.fillStyle = th.accent; ctx.fillRect(x, y - lh / 2 + 2, tw, lh - 4); ctx.globalAlpha = 1; ctx.fillStyle = th.ink; ctx.fillText(q.s, x, y); x += tw; }
        }
        if (full) { ctx.fillStyle = th.muted; ctx.fillText('…', Math.min(x + 2, xR - 8), Math.min(y - lh, maxY)); }
        ctx.restore();
      });
    };
    const genLane = (k) => { runs[k] = M26.sampleRun(m, ids, Object.assign({ seed }, LANES[k].o), N); };
    const loop = (now) => {
      if (!visible) return;
      if (phase === 'gen') { genLane(lane); lane++; if (lane === 3) { const g = runs[0].text; same = prevGreedy == null ? null : g === prevGreedy; prevGreedy = g; lane = 0; phase = 'reveal'; shown = 0; tLast = now; } }
      else if (phase === 'reveal') { if (now - tLast > 65) { shown++; tLast = now; draw(); } if (shown >= N) { phase = 'hold'; hold = now; } }
      else if (phase === 'hold' && now - hold > 2600) { seed++; phase = 'gen'; }
      raf(loop);
    };
    new ResizeObserver(size).observe(el);
    size();
    if (reduced()) { [0, 1, 2].forEach(genLane); shown = N; draw(); return; }
    new IntersectionObserver((e) => { const v = e[e.length - 1].isIntersecting; if (v && !visible) { visible = true; raf(loop); } else if (!v) visible = false; }).observe(el);
    raf(loop);
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Sampling Playground (R26 §7.1): dua diagram batang (asli vs sesudah prosesor), teks berwarna, lima kali
     ===================================================================== */
  const PRESETS = { murni: { T: 1, k: 0, p: 1, mp: 0 }, greedy: { T: 0, k: 0, p: 1, mp: 0 }, kreatif: { T: 1, k: 0, p: 0.95, mp: 0 }, minp: { T: 1.5, k: 0, p: 1, mp: 0.1 }, kacau: { T: 2, k: 0, p: 1, mp: 0 } };
  VAI.lab('lab-sampling-playground', (el) => {
    const { c, r } = kit(el), m = model();
    let run = null, sel = 0, job = null, stepIt = null, stepKey = '', fiveRes = null, five = null, cutWarn = false;
    const opts = () => ({ temperature: +c('T').value, topK: +c('k').value, topP: +c('p').value, minP: +c('mp').value, seed: Math.max(0, Math.round(+c('seed').value || 0)) });
    const nMax = () => Math.max(16, Math.min(200, Math.round(+c('n').value || 120)));
    const key = () => JSON.stringify([c('prompt').value, opts(), nMax()]);
    const plot = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!run || !run.steps.length) { Plot.text(ctx, 'tekan Jalankan atau Langkah', 10, 22, { theme, size: 12.5 }); return; }
      const s = run.steps[Math.min(sel, run.steps.length - 1)], raw = s.raw, pr = s.pr, narrow = w < 600, n = narrow ? 10 : 20;
      const order = Array.from(raw.keys()).sort((a, b) => raw[b] - raw[a] || a - b).slice(0, n);
      if (!order.includes(s.id)) order.push(s.id);
      let mx = 0; order.forEach((t) => { mx = Math.max(mx, raw[t], pr[t]); });
      const prevTok = run.ids[run.n0 + sel - 1] != null ? run.ids[run.n0 + sel - 1] : run.ids[run.n0 - 1];
      const lab = (t) => { const p = t === BOS ? '<s>' : m.tok.piece(prevTok, t); return JSON.stringify(p).slice(0, 12); };
      const head = `langkah ${sel + 1}: terpilih ${lab(s.id)} · u = ${nf(s.u, 4)} · tersisa ${nfx(s.kept, 0)} token`;
      Plot.text(ctx, Plot.fitText(ctx, [head, `langkah ${sel + 1}: ${lab(s.id)} · tersisa ${s.kept}`], w - 16, { size: 12, weight: 650, theme }), 8, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      const rowH = narrow ? 17 : 15, gap = 3, top = 44, half = narrow ? w : (w - 20) / 2, lw = Math.min(96, half * 0.34);
      const panel = (x0, y0, vals, title, kind) => {
        Plot.text(ctx, title, x0 + 6, y0 - 8, { theme, size: 11.5, weight: 650, color: theme.ink2 });
        const bw = Math.max(20, half - lw - 64);
        order.forEach((t, i) => {
          const y = y0 + i * (rowH + gap), v = vals[t], isSel = t === s.id;
          Plot.text(ctx, lab(t), x0 + lw - 6, y + rowH / 2 + 4, { theme, size: 11, mono: true, align: 'right', color: isSel ? theme.ink : theme.ink2 });
          const bwid = (bw * v) / (mx || 1);
          if (kind === 'pr' && v === 0) { ctx.save(); ctx.setLineDash([3, 2]); ctx.strokeStyle = theme.muted; ctx.strokeRect(x0 + lw + 0.5, y + 2.5, Math.max(6, (bw * raw[t]) / (mx || 1)), rowH - 5); ctx.restore(); Plot.text(ctx, 'dibuang', x0 + lw + Math.max(6, (bw * raw[t]) / (mx || 1)) + 6, y + rowH / 2 + 4, { theme, size: 10.5, color: theme.muted }); return; }
          ctx.save(); ctx.globalAlpha = 0.9; ctx.fillStyle = isSel ? theme.orange : kind === 'raw' ? theme.muted : theme.accent; Plot.rrect(ctx, x0 + lw, y + 2, Math.max(1, bwid), rowH - 4, 3); ctx.fill(); ctx.restore();
          Plot.text(ctx, small(v, 4), x0 + lw + Math.max(1, bwid) + 5, y + rowH / 2 + 4, { theme, size: 10.5, mono: true, color: theme.ink2 });
        });
        let out = 0; for (let t = 0; t < vals.length; t++) if (!order.includes(t)) out += vals[t];
        Plot.text(ctx, `massa di luar daftar: ${small(out, 4)}`, x0 + 6, y0 + order.length * (rowH + gap) + 12, { theme, size: 10.5, color: theme.muted });
      };
      panel(0, top, raw, 'sebelum prosesor (model asli)', 'raw');
      if (narrow) panel(0, top + order.length * (rowH + gap) + 50, pr, 'sesudah prosesor', 'pr');
      else panel(half + 20, top, pr, 'sesudah prosesor', 'pr');
    }, { height: 400 });
    const fitHeight = () => { const narrow = plot.w < 600, n = (narrow ? 10 : 20) + 1, rowH = narrow ? 17 : 15, one = n * (rowH + 3) + 26; const hh = narrow ? 44 + 2 * one + 30 : 44 + one + 6; if (Math.abs(hh - plot.h) > 2) plot.setHeight(hh); else plot.redraw(); };
    const showText = () => {
      if (!run) { r('text').innerHTML = ''; return; }
      const parts = []; for (let i = 1; i < run.n0; i++) parts.push(`<span class="pr">${esc(m.tok.piece(run.ids[i - 1], run.ids[i]))}</span>`);
      run.steps.forEach((s, k) => {
        if (s.end) { parts.push(`<span data-k="${k}" class="end${k === sel ? ' sel' : ''}" title="BOS terpilih: model mengakhiri cerita">⏎ akhir cerita</span>`); return; }
        const prev = run.ids[run.n0 + k - 1], t = m.tok.piece(prev, s.id), a = Math.round(8 + 55 * s.pRaw);
        parts.push(`<span data-k="${k}" class="${k === sel ? 'sel' : ''}" style="background:color-mix(in srgb, var(--accent) ${a}%, transparent)" title="langkah ${k + 1}: p asli ${nf(s.pRaw, 4)} · sesudah ${nf(s.p, 4)}">${esc(t)}</span>`);
      });
      r('text').innerHTML = (cutWarn ? '<span class="pr">[prompt dipotong kiri ke 500 token] </span>' : '') + parts.join('');
    };
    const readout = () => {
      if (!run || !run.steps.length) { r('out').innerHTML = ''; return; }
      const s = run.steps[Math.min(sel, run.steps.length - 1)], gen = run.steps.filter((x) => !x.end).length, mk = run.steps.reduce((a, x) => a + x.kept, 0) / run.steps.length;
      r('out').innerHTML = stat(nfx(gen, 0) + (run.ended ? ' + akhir' : ''), 'token dibangkitkan', 'acc')
        + stat(`${nf(s.Hraw, 3)} → ${nf(s.Hproc, 3)}`, `entropi langkah ${sel + 1} (nat): asli → sesudah`)
        + stat(nfx(s.kept, 0), `token tersisa langkah ${sel + 1} (rata-rata ${nfx(mk, 1)})`, 'cyan')
        + stat(`${small(s.pRaw, 4)} → ${small(s.p, 4)}`, `p token terpilih: asli → sesudah · logprob asli ${nf(Math.log(s.pRaw), 3)}`)
        + stat(gen ? `${nf(run.sumLp, 2)} · ${nf(run.ppl, 2)}` : '—', 'Σ logprob · PPL teks (distribusi asli model)');
    };
    const render = () => { fitHeight(); showText(); readout(); };
    const stopJob = () => { if (job) { job.cancel(); job = null; } };
    const start = () => {
      stopJob(); stepIt = null; const enc = M26.encodePrompt(m, c('prompt').value); cutWarn = enc.cut;
      if (sel >= nMax()) sel = 0;
      job = drive(M26.sampleGen(m, enc.ids, opts(), nMax(), { keep: true }), (v) => { run = v; if (sel >= run.steps.length) sel = Math.max(0, Math.min(sel, run.steps.length - 1)); render(); }, () => { job = null; });
    };
    const stepOnce = () => {
      stopJob();
      if (!stepIt || stepKey !== key()) { const enc = M26.encodePrompt(m, c('prompt').value); cutWarn = enc.cut; stepIt = M26.sampleGen(m, enc.ids, opts(), nMax(), { keep: true }); stepKey = key(); run = null; }
      const nx = stepIt.next(); if (nx.done) { VAI.toast(run && run.ended ? 'Model sudah mengakhiri cerita (BOS).' : 'Batas maks token tercapai.'); return; }
      run = nx.value; sel = run.steps.length - 1; render();
    };
    const runFive = () => {
      if (five) five.cancel(); const o = opts(), s0 = o.seed, enc = M26.encodePrompt(m, c('prompt').value), n = Math.min(nMax(), 60); fiveRes = [];
      const it = (function* () { for (let i = 0; i < 5; i++) { const g = M26.sampleGen(m, enc.ids, Object.assign({}, o, { seed: s0 + i }), n); let x = g.next(), last = null; while (!x.done) { last = x.value; yield null; x = g.next(); } fiveRes.push({ seed: s0 + i, text: (x.value || last).text }); yield null; } })();
      r('five').innerHTML = '<div><b>…</b>menghitung lima jalan</div>';
      five = drive(it, () => { r('five').innerHTML = fiveRes.map((f) => `<div><b>seed ${f.seed}</b>${esc(f.text.replace(/\n/g, ' ↵ '))}</div>`).join('') || '<div><b>…</b>menghitung</div>'; }, () => { five = null; });
    };
    const applyPreset = (name) => { const p = PRESETS[name]; if (!p) return; c('T').value = p.T; c('k').value = p.k; c('p').value = p.p; c('mp').value = p.mp; VAI.refreshControls(el); start(); };
    c('preset').addEventListener('change', () => applyPreset(segVal(c('preset'))));
    r('text').addEventListener('click', (e) => { const s = e.target.closest('[data-k]'); if (!s || !run) return; sel = +s.dataset.k; render(); });
    c('run').addEventListener('click', start);
    c('step').addEventListener('click', stepOnce);
    c('five').addEventListener('click', runFive);
    c('reset').addEventListener('click', () => { c('prompt').value = 'Once upon a time'; c('seed').value = 1948; c('n').value = 120; segSet(c('preset'), 'murni'); sel = 0; r('five').innerHTML = ''; applyPreset('murni'); });
    const deb = VAI.debounce(() => start(), 180);
    el.querySelectorAll('input[type=range]').forEach((inp) => inp.addEventListener('input', () => { segSet(c('preset'), ''); deb(); }));
    ['seed', 'n'].forEach((n) => c(n).addEventListener('change', start));
    c('prompt').addEventListener('change', () => { sel = 0; start(); });
    window.addEventListener('vai:theme', () => { if (run) showText(); });
    segSet(c('preset'), 'murni');
    start();
  });

  /* =====================================================================
     LAB 2 — Pohon kemungkinan 3D (R26 §7.2). Tata letak kerucut: kedalaman di sumbu x; saudara disebar pada bidang y–z
     (sudut dari urutan daun, jari-jari tumbuh dengan kedalaman). Jalur: greedy (oranye), beam horizon 10 (biru), sampling (hijau).
     ===================================================================== */
  M26.fmtBig = (x) => { if (x < 1e6) return nfx(x, 0); const e = Math.floor(Math.log10(x)), mm = x / 10 ** e; return nf(mm, 2) + '·10' + String(e).split('').map((ch) => SUP[ch]).join(''); };
  VAI.lab('lab-pohon-generasi-3d', (el) => {
    const { c, r } = kit(el), m = model(), host = el.querySelector('.v3-host');
    const narrow = () => host.clientWidth < 560;
    const v = V3.create(host, { height: host.clientWidth < 560 ? 360 : 450, grid: false, camera: [3, 1.5, 12], help: 'Seret: putar · Scroll: zoom · Klik simpul: lanjutkan dari sana' });
    let base = null, prefix = [], st = null, job = 0;
    const promptIds = () => M26.encodePrompt(m, c('prompt').value || 'Lily and Ben were', 400).ids;
    const pieceOf = (prev, t) => (t === BOS ? '<s>' : m.tok.piece(prev, t));
    const compute = () => {
      const d = +c('d').value, b = +c('b').value, w = +c('w').value, T = +c('T').value, seed = Math.max(0, Math.round(+c('seed').value || 0));
      if (!base) base = promptIds();
      const ids = base.concat(prefix);
      const tr = M26.tree(m, ids, d, b);
      const bm = M26.beam(m, ids, w, 10), g10 = M26.greedy(m, ids, 10), sp = M26.samplePath(m, ids, d, T, seed);
      const paths = { greedy: g10.toks.slice(0, d), beam: bm.beams[0].toks.slice(0, d), sample: sp };
      const info = { greedy: M26.pathInfo(m, ids, paths.greedy), beam: M26.pathInfo(m, ids, paths.beam), sample: M26.pathInfo(m, ids, paths.sample) };
      st = { d, b, w, T, seed, ids, tr, bm, g10, paths, info };
      draw(); readout();
    };
    const draw = () => {
      if (!v || !st) return;
      v.clear();
      const THREE = v.THREE, { tr, d, paths, ids } = st, root = tr.root;
      // simpul tambahan dari jalur yang keluar dari b cabang teratas
      const ensure = (path, tag) => { let nd = root; path.forEach((id, i) => { let k = nd.kids.find((x) => x.id === id); if (!k) { const pi = st.info[tag][i]; k = { id, p: pi.p, cum: pi.cum, logp: pi.logp, depth: i + 1, kids: [], extra: true }; nd.kids.push(k); } k.on = k.on || {}; k.on[tag] = true; nd = k; }); };
      ['greedy', 'beam', 'sample'].forEach((tg) => ensure(paths[tg], tg));
      // urutan daun → sudut
      const leaves = []; const collect = (nd) => { if (!nd.kids.length) { if (nd !== root) leaves.push(nd); return; } nd.kids.forEach(collect); }; collect(root);
      const nL = Math.max(1, leaves.length), TH = (75 * Math.PI) / 180;
      leaves.forEach((lf, i) => { lf.th = nL === 1 ? 0 : -TH + (2 * TH * i) / (nL - 1); });
      const setTh = (nd) => { if (!nd.kids.length) return nd.th || 0; const a = nd.kids.map(setTh); nd.th = a.reduce((s, x) => s + x, 0) / a.length; return nd.th; }; setTh(root);
      const Rmax = Math.min(5.5, Math.max(1.6, ((nL - 1) * 0.32) / (2 * Math.sin(TH)))), dr = Rmax / d, dx = Math.max(2.6, (1.35 * 2 * Rmax * Math.sin(TH)) / d);
      const pos = (nd) => { const R = nd.depth * dr; return [nd.depth * dx, R * Math.sin(nd.th), -R * (1 - Math.cos(nd.th)) * 0.9]; };
      const spacing = (2 * Rmax * Math.sin(TH)) / Math.max(1, nL - 1);
      const COL = { greedy: '--orange', beam: '--cyan', sample: '--green' }, items = [], meta = [], thin = [], showLab = (nd) => nd.depth <= 1 || (nd.on && (nd.on.greedy || nd.on.beam || nd.on.sample));
      const prevTok = (nd, par) => (par ? par.id : ids[ids.length - 1]);
      const labelPts = [];
      const walk = (nd, par) => {
        nd.pos = pos(nd);
        const onTag = nd.on ? (nd.on.greedy ? 'greedy' : nd.on.beam ? 'beam' : nd.on.sample ? 'sample' : null) : null;
        const lim = nd.depth === 0 ? 0.24 : Math.max(0.035, Math.min(0.2, (nd.depth === d ? spacing : spacing * 2) * 0.42));
        const rad = nd.depth === 0 ? 0.24 : lim * (0.35 + 0.65 * Math.sqrt(nd.p));
        const txt = nd.depth === 0 ? '…' + m.tok.decode(ids).slice(narrow() ? -6 : -18) : pieceOf(prevTok(nd, par), nd.id);
        const tip = nd.depth === 0 ? `<b>Akar</b><br>prefiks: <code>${esc(m.tok.decode(ids).slice(-60))}</code>` : `<b>${esc(JSON.stringify(txt))}</b> (kedalaman ${nd.depth}${nd.extra ? ', di luar ' + st.b + ' cabang teratas' : ''})<br>p = ${small(nd.p, 4)} · peluang jalur = ${small(nd.cum, 4)}<br>Σ log p jalur = ${nf(nd.logp, 3)}${nd.id === BOS ? '<br>BOS: akhir cerita' : '<br>klik: lanjutkan dari simpul ini'}`;
        items.push({ pos: nd.pos, r: rad, color: nd.depth === 0 ? '--accent' : onTag ? COL[onTag] : nd.extra ? '--faint' : '--muted', tip }); meta.push(nd);
        if (showLab(nd) && (!narrow() || nd.depth === 0 || onTag)) { const lp = [nd.pos[0], nd.pos[1] + rad + 0.24, nd.pos[2]]; v.label(nd.depth === 0 ? txt : narrow() ? JSON.stringify(txt) : `${JSON.stringify(txt)} ${nf(nd.p, 3)}`, lp, { cls: 'small' }); labelPts.push(lp); }
        nd.kids.forEach((k) => {
          k.posTmp = pos(k);
          const big = k.p >= 0.02 && thin.length + items.length < 4000;
          if (big) v.tube([nd.pos, k.posTmp], { radius: 0.008 + 0.05 * k.p, color: k.extra ? '--faint' : '--line-2', opacity: 0.9, segments: 6 });
          else thin.push(nd.pos, k.posTmp);
          ['greedy', 'beam', 'sample'].forEach((tg, j) => { if (k.on && k.on[tg]) { const off = (j - 1) * 0.07; v.tube([[nd.pos[0], nd.pos[1], nd.pos[2] + off], [k.posTmp[0], k.posTmp[1], k.posTmp[2] + off]], { radius: 0.035, color: COL[tg], opacity: 0.95, segments: 6 }); } });
          walk(k, nd);
        });
      };
      walk(root, null);
      if (thin.length) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(thin.flat()), 3)); v.root.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: v.col('--line-2'), transparent: true, opacity: 0.7 }))); }
      v.spheres(items, { onClick: (i) => { const nd = meta[i]; if (!nd || nd.depth === 0 || nd.id === BOS) return; const path = []; let cur = nd; const parentOf = new Map(); const mapPar = (p) => p.kids.forEach((k) => { parentOf.set(k, p); mapPar(k); }); mapPar(root); while (cur && cur !== root) { path.unshift(cur.id); cur = parentOf.get(cur); } if (base.length + prefix.length + path.length > 480) { VAI.toast('Prefiks terlalu panjang'); return; } prefix = prefix.concat(path); compute(); } });
      const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
      items.map((it) => it.pos).concat(labelPts).forEach((q) => q.forEach((x, i) => { mn[i] = Math.min(mn[i], x); mx[i] = Math.max(mx[i], x); }));
      v.fit(new THREE.Box3(new THREE.Vector3(mn[0] - (narrow() ? 1.2 : 0.9), mn[1] - 0.4, mn[2] - 0.3), new THREE.Vector3(mx[0] + (narrow() ? 0.9 : 1.4), mx[1] + 0.5, mx[2] + 0.3)), 1.02, [0.22, 0.26, 1]);
    };
    const readout = () => {
      const { tr, d, b, w, info, bm, g10, ids } = st, lp = (k) => (info[k].length ? nf(info[k][info[k].length - 1].logp, 3) : '—');
      const txt = (toks) => esc(JSON.stringify(m.tok.decode(toks)));
      r('out').innerHTML = stat(nf(tr.mass, 4), `massa tercakup ${nfx(tr.leaves, 0)} daun (Σ peluang jalur)`, 'acc')
        + stat(`${lp('greedy')} · ${lp('beam')} · ${lp('sample')}`, `Σ log p ${d} langkah: greedy · beam · sampling`)
        + stat(`${nf(g10.logp, 3)} vs ${nf(bm.beams[0].logp, 3)}`, `10 langkah: greedy vs beam ${w}`, 'cyan')
        + stat(`${M26.fmtBig(Math.pow(512, d))} vs ${nfx(d * w * 512, 0)}`, `barisan ${d} token (512^${d}) vs kandidat dinilai beam (n·b·V)`)
        + stat(`${M26.fmtBig(Math.pow(512, 10))} vs ${nfx(bm.scored, 0)}`, `10 token: menyeluruh vs dinilai beam ${w}`);
      r('info').innerHTML = `<h4>10 langkah dari prefiks ini</h4><table><tr><td style="color:var(--orange)">greedy</td><td><code>${txt(g10.toks)}</code></td></tr><tr><td style="color:var(--cyan)">beam ${w}</td><td><code>${txt(bm.beams[0].toks)}</code></td></tr></table><p class="small muted mb0">${prefix.length ? 'Prefiks diperpanjang ' + prefix.length + ' token dari prompt (klik simpul). ' : ''}Pohon: ${nfx(tr.forwards, 0)} forward dengan satu KV cache.</p>`;
    };
    const deb = VAI.debounce(() => compute(), 150);
    el.querySelectorAll('input[type=range]').forEach((inp) => inp.addEventListener('input', deb));
    c('seed').addEventListener('change', compute);
    c('prompt').addEventListener('change', () => { base = null; prefix = []; compute(); });
    c('root').addEventListener('click', () => { prefix = []; compute(); });
    window.addEventListener('vai:theme', () => draw());
    if (!v) { r('info').innerHTML = '<p class="small mb0">WebGL tidak tersedia; readout di bawah tetap dihitung.</p>'; }
    compute();
  });

  /* =====================================================================
     LAB 3 — Penalti pengulangan (R26 §7.3): teks bersorot 4-gram berulang, logit langkah 1 sebelum/sesudah,
     kurva distinct-4 (sapuan) dan p(" B") pada prompt nama tokoh terhadap kekuatan penalti.
     ===================================================================== */
  const NAME_PROMPT = 'Lily and Ben were friends. One day, Lily and', B_ID = 368;
  const SWEEP = { rep: [1, 1.1, 1.2, 1.3, 1.5, 2], freq: [0, 0.25, 0.5, 1, 1.5, 2], pres: [0, 0.25, 0.5, 1, 1.5, 2] };
  VAI.lab('lab-penalti', (el) => {
    const { c, r } = kit(el), m = model();
    let res = null, job = null, sweepJob = null, sweep = null, zName = null, nameIds = null;
    const kind = () => segVal(c('kind')) || 'rep';
    const val = () => (kind() === 'rep' ? +c('rep').value : +c('add').value);
    const cfg = () => ({ kind: kind(), val: val(), window: +c('win').value, steps: +c('n').value, T: c('mode').value === 'sample' ? 1 : 0, seed: 1948 });
    const pB = (k, v) => { if (!zName) { nameIds = m.tok.encode(NAME_PROMPT); zName = m.run(nameIds).last(); } return LM.sample.process(zName, penOpts(k, v), nameIds)[B_ID]; };
    const barsP = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!res || !res.first) return;
      const { z, ctx: cx } = res.first, k = kind(), v = val(), zp = M26.penalize(z, cfg().window > 0 ? cx.slice(-cfg().window) : cx, k, v), inCtx = new Set(cfg().window > 0 ? cx.slice(-cfg().window) : cx);
      const top = Array.from(z.keys()).sort((a, b) => z[b] - z[a]).slice(0, 10), prev = cx[cx.length - 1];
      const after = Array.from(zp.keys()).sort((a, b) => zp[b] - zp[a]);
      Plot.text(ctx, Plot.fitText(ctx, ['langkah 1: 10 logit teratas, sebelum (abu) → sesudah penalti (merah muda)', 'langkah 1: logit sebelum → sesudah'], w - 12, { size: 11.5, weight: 650, theme }), 6, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const lw = 62, x0 = lw, x1 = w - 104, lo =Math.min(...top.map((t) => Math.min(z[t], zp[t]))) - 1, hi = Math.max(...top.map((t) => z[t])) + 0.3, sx = (q) => x0 + ((q - lo) / (hi - lo)) * (x1 - x0), rowH = 21;
      top.forEach((t, i) => {
        const y = 26 + i * rowH, lab = JSON.stringify(m.tok.piece(prev, t)).slice(0, 9);
        Plot.text(ctx, lab, lw - 5, y + 13, { theme, size: 10.5, mono: true, align: 'right', color: inCtx.has(t) ? theme.ink : theme.ink2 });
        ctx.fillStyle = theme.muted; ctx.globalAlpha = 0.45; ctx.fillRect(x0, y + 2, sx(z[t]) - x0, 7); ctx.globalAlpha = 0.9;
        ctx.fillStyle = theme.accent; ctx.fillRect(x0, y + 10, Math.max(1, sx(zp[t]) - x0), 7); ctx.globalAlpha = 1;
        if (inCtx.has(t)) { ctx.save(); ctx.beginPath(); ctx.rect(x0, y + 10, Math.max(1, sx(zp[t]) - x0), 7); ctx.clip(); ctx.strokeStyle = theme.bg; ctx.lineWidth = 1.2; for (let q = x0 - 10; q < sx(zp[t]); q += 5) { ctx.beginPath(); ctx.moveTo(q, y + 17); ctx.lineTo(q + 7, y + 10); ctx.stroke(); } ctx.restore(); }
        Plot.text(ctx, `${nf(z[t], 2)}→${nf(zp[t], 2)}`, sx(Math.max(z[t], zp[t])) + 3, y + 13, { theme, size: 9.5, mono: true, color: theme.muted });
        Plot.text(ctx, '#' + (after.indexOf(t) + 1), w - 4, y + 13, { theme, size: 9.5, mono: true, align: 'right', color: inCtx.has(t) ? theme.accent : theme.muted });
      });
      Plot.text(ctx, Plot.fitText(ctx, ['garis miring = token ada di konteks · #n = peringkat sesudah penalti', 'miring = ada di konteks · #n = peringkat baru'], w - 12, { size: 10, theme }), 6, 26 + 10 * rowH + 10, { theme, size: 10, color: theme.muted });
    }, { height: 262 });
    const curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      const k = kind(), xs = SWEEP[k], v = val(), xr = [xs[0], xs[xs.length - 1]];
      const items = [{ label: 'p(" B") nama tokoh', color: theme.cyan }, { label: 'distinct-4 (sapuan)', color: theme.accent, mark: 'dot' }];
      const rows = Plot.legendRows(ctx, items, w - 60, theme).length, a = Plot.area(w, h, { l: 40, r: 12, t: 14 + rows * 16, b: 34 });
      const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: [0, 1.05], xlabel: k === 'rep' ? 'θ' : 'α', yticks: [0, 0.25, 0.5, 0.75, 1], theme });
      Plot.legendWrap(ctx, items, a.x0 + 4, 14, w - 60, theme);
      const gx = [], gy = []; for (let i = 0; i <= 40; i++) { const q = xr[0] + ((xr[1] - xr[0]) * i) / 40; gx.push(q); gy.push(pB(k, q)); }
      Plot.line(ctx, gx, gy, sx, sy, { color: theme.cyan, width: 2, clip: a });
      if (sweep && sweep.kind === k && sweep.pts.length) { Plot.line(ctx, sweep.pts.map((p) => p[0]), sweep.pts.map((p) => p[1]), sx, sy, { color: theme.accent, width: 1.6, dash: [4, 3], clip: a }); sweep.pts.forEach((p) => Plot.dot(ctx, sx(p[0]), sy(p[1]), 3.5, theme.accent)); }
      else Plot.text(ctx, 'klik "Sapu 6 nilai"', a.x1 - 8, a.y1 - 8, { theme, size: 11, color: theme.muted, align: 'right' });
      Plot.vline(ctx, a, sx(v), theme.ink2, [3, 3]);
      if (res) Plot.dot(ctx, sx(v), sy(res.d4), 5, theme.accent, theme.ink);
      Plot.dot(ctx, sx(v), sy(pB(k, v)), 5, theme.cyan, theme.ink);
    }, { height: 262 });
    const showText = () => {
      if (!res) return; const mk = M26.loopMask(res.out), parts = [];
      for (let i = 1; i < res.n0; i++) parts.push(`<span class="pr">${esc(m.tok.piece(res.ids[i - 1], res.ids[i]))}</span>`);
      res.out.forEach((t, k) => { const s = esc(m.tok.piece(res.ids[res.n0 + k - 1], t)); parts.push(mk[k] ? `<span class="loop">${s}</span>` : `<span>${s}</span>`); });
      if (res.ended) parts.push('<span class="end"> ⏎ akhir cerita</span>');
      r('text').innerHTML = parts.join('');
    };
    const readout = () => {
      if (!res) return; const k = kind(), v = val(), mk = M26.loopMask(res.out), nl = mk.reduce((a, b) => a + b, 0), I = m.tok.id(' I'), f = res.first, ctxW = cfg().window > 0 ? f.ctx.slice(-cfg().window) : f.ctx;
      const zI = f.z[I], zpI = M26.penalize(f.z, ctxW, k, v)[I];
      r('out').innerHTML = stat(nf(res.d4, 3), 'distinct-4 (4-gram unik / semua)', res.d4 > 0.999 ? 'good' : 'acc') + stat(nfx(nl, 0), 'token dalam 4-gram berulang', nl ? 'bad' : 'good')
        + stat(small(pB(k, v), 4), `p(" B") pada "…One day, Lily and" (${k === 'rep' ? 'θ' : 'α'} = ${nf(v, 2)})`, 'cyan')
        + stat(`${nf(zI, 3)} → ${nf(zpI, 3)}`, 'logit " I" di langkah 1') + stat(nfx(res.out.length, 0), 'token dihasilkan');
    };
    const run = () => {
      if (job) job.cancel(); show(r('w-rep'), kind() === 'rep'); show(r('w-add'), kind() !== 'rep');
      const ids = M26.encodePrompt(m, c('prompt').value || ' ', 400).ids;
      job = drive(M26.penaltyGen(m, ids, cfg()), (v, done) => { if (!done || !v) return; res = v; showText(); readout(); barsP.redraw(); curveP.redraw(); }, () => { job = null; });
    };
    const doSweep = () => {
      if (sweepJob) sweepJob.cancel(); const k = kind(), base = cfg(), ids = M26.encodePrompt(m, c('prompt').value || ' ', 400).ids; sweep = { kind: k, pts: [] };
      const it = (function* () { for (const x of SWEEP[k]) { const g = M26.penaltyGen(m, ids, Object.assign({}, base, { kind: k, val: x })); let q = g.next(); while (!q.done) { yield null; q = g.next(); } sweep.pts.push([x, q.value.d4]); yield null; } })();
      sweepJob = drive(it, () => curveP.redraw(), () => { sweepJob = null; curveP.redraw(); });
    };
    const deb = VAI.debounce(run, 160);
    ['rep', 'add', 'n'].forEach((n) => c(n).addEventListener('input', deb));
    ['win', 'mode'].forEach((n) => c(n).addEventListener('change', () => { sweep = null; run(); }));
    c('kind').addEventListener('change', () => { sweep = null; run(); });
    c('prompt').addEventListener('change', () => { sweep = null; run(); });
    c('sweep').addEventListener('click', doSweep);
    run();
  });

  /* =====================================================================
     LAB 4 — Decoding terkekang (R26 §7.4): graf automaton, grid 512 token, batang asli vs sesudah mask, massa sah.
     ===================================================================== */
  const CLS_LABEL = (cls) => ({ '0123456789': '0–9', '123456789': '1–9', '012': '0–2', '12': '1–2', '01': '0–1', [AZ]: 'A–z', ' ': '␣' }[cls] || cls);
  const LAYOUT = {
    K1: { cols: 8, rows: 4, pos: { 0: [0, 1.5], 1: [1, 1.5], 2: [2, 0], 3: [3, 0], 4: [4, 0], 5: [2, 1], 6: [3, 1], 7: [4, 1], 8: [5, 1], 9: [2, 2], 10: [3, 2], 11: [4, 2], 12: [5, 2], 13: [6, 2], 14: [2, 3], 15: [3, 3], 16: [4, 3], 17: [5, 3], 18: [7, 1.5] } },
    K2: { cols: 11, rows: 3, pos: { 0: [0, 1], 1: [1, 0], 2: [1, 1], 3: [1, 2], 4: [2, 1], 5: [3, 1], 6: [4, 0.5], 7: [4, 1.5], 8: [5, 1], 9: [6, 1], 10: [7, 1], 11: [8, 1], 12: [9, 1], 13: [10, 1] } },
    K3: { cols: 11, rows: 4, pos: (() => { const p = {}; for (let i = 0; i <= 10; i++) p[i] = [i, 0]; for (let i = 0; i < 8; i++) p[11 + i] = [i + 1.5, 1]; for (let i = 0; i <= 10; i++) p[19 + i] = [i, 2]; p[30] = [3, 3]; p[31] = [4.5, 3]; p[32] = [6, 3]; return p; })() },
    MINI: { cols: 3, rows: 1, pos: { 0: [0, 0], 1: [1, 0], 2: [2, 0] } },
  };
  const PROMPT_K = { K1: "Lily's favorite color was", K2: 'The party was on', K3: 'Lily was five years old. Her data:', MINI: 'hewan budi adalah' };
  VAI.lab('lab-constrained', (el) => {
    const { c, r } = kit(el), m = model();
    let res = null, shown = 0, sel = 0, A = null, hoverTok = -1;
    const which = () => c('k').value, isMini = () => which() === 'MINI';
    const automaton = () => (which() === 'K1' ? M26.makeK1() : which() === 'K2' ? M26.makeK2() : M26.makeK3());
    const miniChoices = () => (c('set').value === 'ka' ? ['kucing', 'ayam'] : TXT.mini.HEWAN.slice());
    const strOf = (t) => (isMini() ? TXT.mini.VOCAB[t] : tokStr(m, t));
    const compute = () => {
      const T = +c('mode').value, seed = Math.max(0, Math.round(+c('seed').value || 0)), off = c('off').checked;
      show(r('w-seed'), T > 0); show(r('w-mini'), isMini());
      if (isMini()) {
        let words = (c('prompt').value || '').trim().split(/\s+/).filter(Boolean); const bad = words.filter((w) => !TXT.mini.VOCAB.includes(w));
        if (bad.length || !words.length) { VAI.toast('Kata di luar vocabulary Bahasa Mini: ' + bad.join(', ')); words = PROMPT_K.MINI.split(' '); c('prompt').value = PROMPT_K.MINI; }
        A = { id: 'MINI', n: 3, finals: new Set([2]) };
        if (off) { const out = [], trace = [], w2 = words.slice(), rng = LM.rng(seed); for (let q = 0; q < 2; q++) { const p = TXT.mini.nextDist(w2); let id; if (T === 0) id = argmax(p); else id = LM.sample.pick(p, rng); trace.push({ q, nAllowed: 88, mass: 1, want: argmax(p), pm: p, p, chosen: id, pRaw: p[id], mask: new Uint8Array(88).fill(1) }); out.push(id); w2.push(TXT.mini.VOCAB[id]); } res = { out, trace, words, off: true, mini: true }; }
        else { const mr = M26.miniRun(words, miniChoices(), { T, seed }); res = { out: mr.trace.map((t) => t.chosen), trace: mr.trace, words, mini: true, choices: miniChoices() }; }
      } else {
        A = automaton(); const ids = M26.encodePrompt(m, c('prompt').value || ' ', 400).ids;
        const rr = M26.constrainedRun(m, ids, { A, T, seed, maxSteps: 40, off, offSteps: 14 });
        res = Object.assign(rr, { off, prompt: ids });
        // keadaan sesudah tiap langkah (untuk mode mati: sampai automaton mati)
        let q = 0; res.states = [0]; res.out.forEach((t) => { q = q == null ? null : A.run(q, tokStr(m, t)); res.states.push(q); });
      }
      shown = res.trace.length; sel = Math.min(sel, Math.max(0, shown - 1)); render();
    };
    const stateAt = (k) => (res.mini ? Math.min(k, 2) : res.states[k]);
    const dfaP = Plot.mount(r('dfa'), ({ ctx, w, h, theme }) => {
      if (!res || !A) return;
      const L = LAYOUT[A.id], pad = 22, colW = (w - 2 * pad) / Math.max(1, L.cols - 1 || 1), rowH = L.rows > 1 ? (h - 46) / (L.rows - 1 + 0.6) : 0, rad = Math.max(8, Math.min(14, colW * 0.3));
      const P = (q) => { const [cx, cy] = L.pos[q]; return [pad + (L.cols > 1 ? cx * colW : (w - 2 * pad) / 2), 30 + (L.rows > 1 ? cy * rowH : (h - 40) / 2)]; };
      const cur = shown === 0 ? 0 : res.trace[Math.min(sel, res.trace.length - 1)].q, visited = new Set();
      if (shown > 0) for (let k = 0; k <= Math.min(sel + 1, shown); k++) { const s = stateAt(k); if (s != null) visited.add(s); } else visited.add(0);
      const title = res.off ? `kekangan mati: automaton ${cur == null ? 'MATI (format dilanggar)' : 'di keadaan ' + cur}` : `keadaan aktif: ${cur}${A.finals.has(cur) ? ' (final)' : ''} · ${A.n} keadaan`;
      Plot.text(ctx, title, 8, 15, { theme, size: 11.5, weight: 650, color: res.off && cur == null ? theme.red : theme.ink2 });
      const edges = [];
      if (A.id === 'MINI') edges.push([0, 1, res.choices ? res.choices.length + ' kata' : 'HEWAN'], [1, 2, '.']);
      else Object.entries(A.trans).forEach(([q, arr]) => arr.forEach(([cls, nx]) => edges.push([+q, nx, CLS_LABEL(cls)])));
      ctx.save(); ctx.font = `500 ${Math.max(9, Math.min(11, colW * 0.24))}px ${theme.mono}`; ctx.textAlign = 'center';
      const drawn = new Set();
      edges.forEach(([a, b, lab]) => {
        if (!L.pos[a] || !L.pos[b]) return; const [x1, y1] = P(a), [x2, y2] = P(b), dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1, ux = dx / d, uy = dy / d;
        const on = visited.has(a) && visited.has(b) && !res.off, skip = A.id === 'K3' && a >= 11 && a <= 18 && b === 19;
        ctx.strokeStyle = on ? theme.cyan : theme.line2; ctx.globalAlpha = skip ? 0.35 : 1; ctx.lineWidth = on ? 1.8 : 1;
        ctx.beginPath(); ctx.moveTo(x1 + ux * rad, y1 + uy * rad); ctx.lineTo(x2 - ux * (rad + 2), y2 - uy * (rad + 2)); ctx.stroke(); ctx.globalAlpha = 1;
        const key = a + '>' + b; if (skip && a !== 18) return; if (drawn.has(key)) return; drawn.add(key);
        ctx.fillStyle = on ? theme.ink : theme.muted; ctx.fillText(skip ? '"' : lab, (x1 + x2) / 2 - uy * 8, (y1 + y2) / 2 + ux * 0 - 4);
      });
      Object.keys(L.pos).forEach((qs) => {
        const q = +qs, [x, y] = P(q), act = q === cur;
        ctx.beginPath(); ctx.arc(x, y, rad, 0, 2 * Math.PI); ctx.fillStyle = act ? theme.accent : visited.has(q) ? theme.panel2 : theme.panel; ctx.fill();
        ctx.lineWidth = act ? 2.5 : visited.has(q) ? 1.8 : 1; ctx.strokeStyle = act ? theme.accent : visited.has(q) ? theme.cyan : theme.line2; ctx.stroke();
        if (A.finals.has(q)) { ctx.beginPath(); ctx.arc(x, y, rad - 3, 0, 2 * Math.PI); ctx.stroke(); }
        ctx.fillStyle = act ? (theme.dark ? '#1c0512' : '#fff') : theme.ink2; ctx.textBaseline = 'middle'; ctx.fillText(String(q), x, y + 0.5); ctx.textBaseline = 'alphabetic';
      });
      ctx.restore();
    }, { height: 200 });
    const gridP = Plot.mount(r('grid'), ({ ctx, w, theme }) => {
      if (!res || !res.trace.length) return; const t = res.trace[Math.min(sel, res.trace.length - 1)], V = t.p.length, cols = V === 512 ? 32 : 11, rows = Math.ceil(V / cols);
      const cs = Math.min(18, Math.floor((w - 16) / cols)), x0 = Math.floor((w - cs * cols) / 2), y0 = 24, showAll = c('all').checked;
      let nA = 0; for (let i = 0; i < V; i++) if (t.mask[i]) nA++;
      Plot.text(ctx, Plot.fitText(ctx, [`langkah ${sel + 1}: ${nA} dari ${V} token sah${res.off ? ' (kekangan mati)' : ''}`, `${nA}/${V} sah`], w - 12, { size: 11.5, weight: 650, theme }), 6, 15, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      for (let i = 0; i < V; i++) {
        const x = x0 + (i % cols) * cs, y = y0 + Math.floor(i / cols) * cs, okk = t.mask[i] && !res.off;
        ctx.fillStyle = okk && (showAll || i === t.chosen) ? theme.accent : theme.panel2; ctx.globalAlpha = okk && (showAll || i === t.chosen) ? 0.9 : 1; ctx.fillRect(x + 0.5, y + 0.5, cs - 1, cs - 1); ctx.globalAlpha = 1;
        if (i === t.chosen) { ctx.strokeStyle = theme.orange; ctx.lineWidth = 2; ctx.strokeRect(x + 1, y + 1, cs - 2, cs - 2); }
        if (i === t.want && i !== t.chosen) { ctx.strokeStyle = theme.red; ctx.lineWidth = 1.5; ctx.strokeRect(x + 1, y + 1, cs - 2, cs - 2); }
      }
      const yy = y0 + rows * cs + 14;
      Plot.text(ctx, Plot.fitText(ctx, hoverTok >= 0 ? [`#${hoverTok} ${JSON.stringify(strOf(hoverTok))} · p asli ${small(t.p[hoverTok], 4)} · ${t.mask[hoverTok] ? 'sah' : 'tidak sah'}`] : ['oranye = terpilih · merah = pilihan model tanpa kekangan · arahkan kursor ke sel', 'oranye = terpilih · merah = pilihan tanpa kekangan', 'oranye terpilih · merah tanpa kekangan'], w - 12, { size: 10.5, theme }), 6, yy, { theme, size: 10.5, color: theme.muted });
      gridP.cell = (px, py) => { const cc = Math.floor((px - x0) / cs), rr = Math.floor((py - y0) / cs); return cc >= 0 && cc < cols && rr >= 0 && rr < rows && rr * cols + cc < V ? rr * cols + cc : -1; };
    }, { height: 200 });
    const barsP = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!res || !res.trace.length) return; const t = res.trace[Math.min(sel, res.trace.length - 1)], V = t.p.length;
      const cand = Array.from({ length: V }, (_, i) => i).filter((i) => t.mask[i] && !res.off).sort((a, b) => t.pm[b] - t.pm[a] || a - b).slice(0, 5), rowsL = [];
      if (!cand.includes(t.want) || res.off) rowsL.push({ id: t.want, raw: t.p[t.want], pm: res.off ? t.p[t.want] : 0, bad: !res.off });
      cand.forEach((i) => rowsL.push({ id: i, raw: t.p[i], pm: t.pm[i] }));
      Plot.text(ctx, Plot.fitText(ctx, res.off ? ['kekangan mati: peluang asli model'] : ['abu = peluang asli · merah muda = sesudah mask + renormalisasi', 'abu = asli · merah muda = sesudah mask', 'abu asli · merah muda dimask'], w - 12, { size: 11, weight: 650, theme }), 6, 15, { theme, size: 11, weight: 650, color: theme.ink2 });
      const lw = 78, bw = Math.max(30, w - lw - 70), rowH = 26;
      rowsL.forEach((q, i) => {
        const y = 26 + i * rowH; Plot.text(ctx, (JSON.stringify(strOf(q.id)) + (q.bad ? ' ✗' : '')).slice(0, 12), lw - 6, y + 14, { theme, size: 10.5, mono: true, align: 'right', color: q.id === t.chosen ? theme.orange : q.bad ? theme.red : theme.ink2 });
        ctx.fillStyle = theme.muted; ctx.globalAlpha = 0.55; ctx.fillRect(lw, y + 3, Math.max(1, bw * q.raw), 8); ctx.globalAlpha = 0.9;
        if (!q.bad) { ctx.fillStyle = q.id === t.chosen ? theme.orange : theme.accent; ctx.fillRect(lw, y + 12, Math.max(1, bw * q.pm), 8); }
        ctx.globalAlpha = 1;
        Plot.text(ctx, `${small(q.raw, 4)}${q.bad ? ' tidak sah' : ' → ' + small(q.pm, 4)}`, lw + Math.max(bw * Math.max(q.raw, q.bad ? 0 : q.pm), 1) + 5, y + 15, { theme, size: 10, mono: true, color: theme.muted });
      });
    }, { height: 190 });
    const showText = () => {
      if (!res) return; const parts = [];
      if (res.mini) parts.push(`<span class="pr">${esc(res.words.join(' '))}</span>`); else for (let i = 1; i < res.prompt.length; i++) parts.push(`<span class="pr">${esc(m.tok.piece(res.prompt[i - 1], res.prompt[i]))}</span>`);
      res.out.slice(0, shown).forEach((t, k) => { const s = res.mini ? ' ' + TXT.mini.VOCAB[t] : tokStr(m, t), mass = res.trace[k].mass; parts.push(`<span data-k="${k}" class="chip${k === sel ? ' sel' : ''}" style="background:${mass < 0.01 && !res.off ? 'var(--red-soft)' : 'var(--accent-soft)'}" title="langkah ${k + 1}: massa sah ${small(mass, 4)}">${esc(s).replace(/\n/g, '↵')}</span>`); });
      if (!res.off && !res.mini && res.q != null && A.finals.has(res.q) && shown === res.trace.length) parts.push('<span class="end"> ✓ final</span>');
      r('text').innerHTML = parts.join('');
    };
    const readout = () => {
      if (!res || !res.trace.length) { r('out').innerHTML = ''; return; }
      const t = res.trace[Math.min(sel, res.trace.length - 1)], minMass = shown ? Math.min(...res.trace.slice(0, shown).map((x) => x.mass)) : NaN, text =res.mini ? res.out.slice(0, shown).map((i) => TXT.mini.VOCAB[i]).join(' ') : res.out.slice(0, shown).map((i) => tokStr(m, i)).join('');
      r('out').innerHTML = stat(esc(JSON.stringify(text).slice(0, 46)), res.off ? 'tanpa kekangan' : 'keluaran terkekang', 'acc') + stat(small(t.mass, 4), `massa sah langkah ${sel + 1}`, t.mass < 0.01 ? 'bad' : 'good') + stat(nfx(t.nAllowed, 0), `token sah langkah ${sel + 1}`, 'cyan') + stat(shown ? small(minMass, 4) : '—', 'massa sah terkecil (langkah yang tampil)') + stat(esc(JSON.stringify(strOf(t.want))), `pilihan model tanpa kekangan, langkah ${sel + 1}`);
      const warn = res.off ? '' : t.uniform ? `Massa sah = 0 di langkah ${sel + 1}: model eksak memberi peluang 0 untuk semua pilihan yang diizinkan. Renormalisasi akan membagi nol, jadi lab memakai distribusi seragam atas token sah. Formatnya tetap benar; faktanya salah.` : t.mass < 0.01 ? `Massa sah ${small(t.mass, 4)} (&lt; 0,01): model tidak ingin menulis ini. Format dipaksa oleh mask; token terpilih hanya "yang paling tidak mustahil".` : '';
      r('warn').innerHTML = warn;
    };
    const render = () => { showText(); readout(); dfaP.setHeight(isMini() ? 90 : (LAYOUT[A.id].rows > 3 ? 220 : 180)); const cols = res.trace.length && res.trace[0].p.length === 512 ? 32 : 11; const cs = Math.min(18, Math.floor((gridP.w - 16) / cols)); gridP.setHeight(24 + Math.ceil((res.trace.length ? res.trace[0].p.length : 512) / cols) * cs + 26); barsP.setHeight(34 + 6 * 26); };
    r('text').addEventListener('click', (e) => { const s = e.target.closest('[data-k]'); if (!s) return; sel = +s.dataset.k; render(); });
    r('grid').addEventListener('mousemove', (e) => { if (!gridP.cell) return; const p = gridP.pos(e), id = gridP.cell(p.x, p.y); if (id !== hoverTok) { hoverTok = id; gridP.redraw(); } });
    r('grid').addEventListener('mouseleave', () => { hoverTok = -1; gridP.redraw(); });
    c('k').addEventListener('change', () => { c('prompt').value = PROMPT_K[which()]; sel = 0; compute(); });
    ['mode', 'set', 'off', 'all'].forEach((n) => c(n).addEventListener('change', () => { if (n === 'all') { gridP.redraw(); return; } sel = 0; compute(); }));
    c('seed').addEventListener('change', compute);
    c('prompt').addEventListener('change', () => { sel = 0; compute(); });
    c('run').addEventListener('click', () => { compute(); shown = res.trace.length; render(); });
    c('step').addEventListener('click', () => { if (!res) compute(); if (shown >= res.trace.length) { shown = 0; } shown++; sel = shown - 1; render(); });
    c('reset').addEventListener('click', () => { if (!res) compute(); shown = 0; sel = 0; render(); });
    compute();
  });

  /* =====================================================================
     LAB 5 — Speculative decoding (R26 §7.5): linimasa iterasi, panel p/q per token, kurva E[#](k) untuk α terukur.
     ===================================================================== */
  VAI.lab('lab-speculative', (el) => {
    const { c, r } = kit(el), m = model();
    let res = null, job = null, avgJob = null, avg = null, selIt = 0, selJ = 0, boxes = [];
    const cfg = () => ({ k: +c('k').value, mode: c('mode').value, T: +c('T').value, draft: c('draft').value, seed: Math.max(0, Math.round(+c('seed').value || 0)), nNew: 60 });
    const vis = (t) => { const s = tokStr(m, t); return s.replace(/ /g, '·').replace(/\n/g, '↵') || '∅'; };
    const COLS = (th) => ({ ok: th.green, tolak: th.red, buang: th.faint, ganti: th.orange, bonus: th.cyan, biasa: th.violet });
    const chipsOf = (it) => { const out = []; it.draft.forEach((t, j) => out.push({ t, st: j < it.nOk ? 'ok' : j === it.nOk && it.kind === 'ganti' ? 'tolak' : 'buang', j })); out.push({ t: it.y, st: it.kind, j: it.draft.length }); return out; };
    const tlP = Plot.mount(r('tl'), ({ ctx, w, h, theme }) => {
      if (!res) { Plot.text(ctx, 'menghitung…', 10, 20, { theme, size: 12 }); return; }
      const col = COLS(theme), size = w < 560 ? 11 : 12; ctx.save(); ctx.font = `500 ${size}px ${theme.mono}`; ctx.textBaseline = 'middle';
      Plot.text(ctx, Plot.fitText(ctx, [`${res.calls} verifikasi · ${res.produced} token · tiap kelompok = satu forward target`, `${res.calls} verifikasi · ${res.produced} token`], w - 12, { size: 11.5, weight: 650, theme }), 6, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      let x = 6, y = 28; const ch = size + 10, gapG = 10; boxes = [];
      res.iters.forEach((it, i) => {
        const chips = chipsOf(it), ws = chips.map((q) => Math.max(14, ctx.measureText(vis(q.t)).width + 8)), tot = ws.reduce((a, b) => a + b + 2, 0);
        if (x + tot > w - 6 && x > 6) { x = 6; y += ch + 8; }
        chips.forEach((q, j) => {
          const cw = ws[j], isSel = i === selIt && q.j === selJ, cc = col[q.st];
          ctx.globalAlpha = q.st === 'buang' ? 0.35 : 0.28; ctx.fillStyle = cc; Plot.rrect(ctx, x, y, cw, ch, 4); ctx.fill(); ctx.globalAlpha = 1;
          ctx.strokeStyle = isSel ? theme.ink : cc; ctx.lineWidth = isSel ? 2 : 1; Plot.rrect(ctx, x + 0.5, y + 0.5, cw - 1, ch - 1, 4); ctx.stroke();
          ctx.fillStyle = q.st === 'buang' ? theme.muted : theme.ink; ctx.textAlign = 'center'; ctx.fillText(vis(q.t), x + cw / 2, y + ch / 2 + 0.5);
          if (q.st === 'buang') { ctx.strokeStyle = theme.muted; ctx.beginPath(); ctx.moveTo(x + 3, y + ch / 2); ctx.lineTo(x + cw - 3, y + ch / 2); ctx.stroke(); }
          boxes.push({ x, y, w: cw, h: ch, i, j: q.j }); x += cw + 2;
        });
        x += gapG; ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x - gapG / 2 - 1, y + 2); ctx.lineTo(x - gapG / 2 - 1, y + ch - 2); ctx.stroke();
      });
      ctx.restore();
      const need = y + ch + 12; if (Math.abs(need - h) > 2) raf(() => tlP.setHeight(need));
    }, { height: 160 });
    r('tl').addEventListener('click', (e) => { const p = tlP.pos(e), b = boxes.find((q) => p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + q.h); if (!b) return; selIt = b.i; selJ = b.j; tlP.redraw(); pqP.redraw(); });
    const pqP = Plot.mount(r('pq'), ({ ctx, w, theme }) => {
      if (!res || !res.iters[selIt]) return; const it = res.iters[selIt], j = Math.min(selJ, it.draft.length), isDraft = j < it.draft.length;
      const p = it.ps[Math.min(j, it.ps.length - 1)], q = isDraft ? it.qs[j] : null, x = isDraft ? it.draft[j] : it.y, rr = isDraft ? it.res[j] : null;
      if (!c('pq').checked) { Plot.text(ctx, 'panel p/q disembunyikan', 8, 20, { theme, size: 12 }); return; }
      if (!p) { Plot.text(ctx, `token ${vis(x)}: ${it.kind === 'biasa' ? 'tanpa draft (langkah biasa)' : it.kind === 'bonus' ? 'token bonus dari p' : 'pengganti'}`, 8, 20, { theme, size: 12 }); return; }
      const title = isDraft ? (rr && rr.ratio != null ? `draft ${vis(x)}: min(1, p/q) = ${nf(rr.ratio, 4)} · u = ${nf(rr.u, 4)} → ${rr.ok ? 'diterima' : 'ditolak'}` : `draft ${vis(x)} (greedy): ${rr && rr.ok ? 'argmax target = draft → diterima' : 'argmax target ≠ draft → ditolak'}`) : `${it.kind === 'ganti' ? 'pengganti dari (p − q)₊' : it.kind === 'bonus' ? 'token bonus dari p' : 'langkah biasa'}: ${vis(x)}`;
      Plot.text(ctx, Plot.fitText(ctx, [title, title.slice(0, 48) + '…'], w - 12, { size: 11.5, weight: 650, theme }), 6, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      const pv = c('mode').value === 'greedy' ? LM.sample.softmax(Array.from(p, (v) => Math.log(Math.max(v, 1e-300)))) : p;
      const ids = Array.from(pv.keys()).sort((a, b) => Math.max(pv[b], q ? q[b] : 0) - Math.max(pv[a], q ? q[a] : 0)).slice(0, 7); if (!ids.includes(x)) ids.push(x);
      const lw = 70, bw = Math.max(30, w - lw - 96), rowH = 25; let mx = 0; ids.forEach((t) => { mx = Math.max(mx, pv[t], q ? q[t] : 0); });
      ids.forEach((t, i) => {
        const y = 26 + i * rowH; Plot.text(ctx, vis(t).slice(0, 9), lw - 6, y + 14, { theme, size: 10.5, mono: true, align: 'right', color: t === x ? theme.orange : theme.ink2 });
        ctx.fillStyle = theme.accent; ctx.globalAlpha = 0.85; ctx.fillRect(lw, y + 3, Math.max(1, (bw * pv[t]) / mx), 8);
        if (q) { ctx.fillStyle = theme.muted; ctx.fillRect(lw, y + 12, Math.max(1, (bw * q[t]) / mx), 8); } ctx.globalAlpha = 1;
        const lab = `p ${small(pv[t], 3)}${q ? ' · q ' + small(q[t], 3) : ''}`; ctx.save(); ctx.font = `500 10px ${theme.mono}`; const tw = ctx.measureText(lab).width; ctx.restore();
        const lx = Math.min(lw + Math.max(1, (bw * Math.max(pv[t], q ? q[t] : 0)) / mx) + 5, w - 4 - tw);
        if (lx < lw + (bw * Math.max(pv[t], q ? q[t] : 0)) / mx) { ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = theme.bg; ctx.fillRect(lx - 3, y + 6, tw + 6, 13); ctx.restore(); }
        Plot.text(ctx, lab, lx, y + 15, { theme, size: 10, mono: true, color: theme.muted });
      });
      Plot.text(ctx, q ? 'merah muda = p (target) · abu = q (draft)' : 'merah muda = p (target)', 6, 26 + ids.length * rowH + 10, { theme, size: 10.5, color: theme.muted });
    }, { height: 250 });
    const curveP = Plot.mount(r('curve'), ({ ctx, w, h, theme }) => {
      if (!res) return; const a = Math.min(0.995, res.alpha), kk = +c('k').value, items = [{ label: `E[#] untuk α = ${nf(a, 3)}`, color: theme.accent }, { label: 'asimtot 1/(1 − α)', color: theme.muted, dash: [4, 3] }, { label: 'terukur', color: theme.cyan, mark: 'dot' }];
      const rows = Plot.legendRows(ctx, items, w - 50, theme).length, ar = Plot.area(w, h, { l: 38, r: 10, t: 14 + rows * 16, b: 32 }), top = Math.max(2.2, 1 / (1 - a) + 0.3, res.tpv + 0.3);
      const { sx, sy } = Plot.axes(ctx, ar, { x: [1, 8], y: [1, top], xlabel: 'k (token draft)', xticks: [1, 2, 3, 4, 5, 6, 7, 8], theme });
      Plot.legendWrap(ctx, items, ar.x0 + 4, 14, w - 50, theme);
      const xs = [1, 2, 3, 4, 5, 6, 7, 8]; Plot.line(ctx, xs, xs.map((k) => M26.expTok(a, k)), sx, sy, { color: theme.accent, width: 2, clip: ar });
      Plot.line(ctx, [1, 8], [1 / (1 - a), 1 / (1 - a)], sx, sy, { color: theme.muted, dash: [4, 3], width: 1.4, clip: ar });
      Plot.dot(ctx, sx(kk), sy(res.tpv), 5.5, theme.cyan, theme.ink);
    }, { height: 250 });
    const readout = () => {
      if (!res) return; const kk = +c('k').value, a = res.alpha;
      r('out').innerHTML = stat(nf(res.tpv, 3), 'token per forward target (= per verifikasi)', 'acc') + stat(nf(a, 3), `α empiris (${res.accepted} diterima / ${res.evaluated} dievaluasi)`, 'cyan')
        + stat(nf(M26.expTok(Math.min(a, 0.999), kk), 3), `teori (1 − α^${kk + 1})/(1 − α)`) + stat(a < 1 ? nf(1 / (1 - a), 2) : '∞', 'asimtot 1/(1 − α)') + stat(`${res.calls}`, `verifikasi untuk ${res.produced} token`)
        + (avg ? stat(`${nf(avg.tpv, 3)} · α ${nf(avg.alpha, 3)}`, `rata-rata 5 prompt (seed ${avg.seed}–${avg.seed + 4}, ${avg.mode}, k ${avg.k})`, 'good') : '');
    };
    const run = () => {
      if (job) job.cancel(); show(r('w-T'), c('mode').value !== 'greedy');
      const ids = m.tok.encode(c('prompt').value);
      job = drive(M26.specGen(m, ids, cfg()), (v, done) => { if (!done || !v) return; res = v; const first = res.iters.findIndex((it) => it.kind === 'ganti'); selIt = Math.max(0, first); selJ = first >= 0 ? res.iters[first].nOk : 0; tlP.redraw(); pqP.redraw(); curveP.redraw(); readout(); }, () => { job = null; });
    };
    const runAvg = () => {
      if (avgJob) avgJob.cancel(); const base = cfg(), list = [];
      const it = (function* () { for (let i = 0; i < 5; i++) { const g = M26.specGen(m, m.tok.encode(M26.PROMPTS_SPEC[i]), Object.assign({}, base, { seed: base.seed + i })); let q = g.next(); while (!q.done) { yield null; q = g.next(); } list.push(q.value); yield null; } })();
      r('out').insertAdjacentHTML('beforeend', '<div class="stat"><b>…</b><span>menghitung rata-rata 5 prompt</span></div>');
      avgJob = drive(it, null, () => { avgJob = null; avg = { tpv: list.reduce((s, x) => s + x.tpv, 0) / 5, alpha: list.reduce((s, x) => s + x.alpha, 0) / 5, seed: base.seed, mode: base.mode === 'greedy' ? 'greedy' : 'T ' + nf(base.T, 2), k: base.k }; readout(); });
    };
    const deb = VAI.debounce(() => { avg = null; run(); }, 160);
    ['k', 'T'].forEach((n) => c(n).addEventListener('input', deb));
    ['prompt', 'mode', 'draft', 'seed'].forEach((n) => c(n).addEventListener('change', () => { avg = null; run(); }));
    c('pq').addEventListener('change', () => pqP.redraw());
    c('avg').addEventListener('click', runAvg);
    run();
  });

  /* ===================================================================== LAB UI berikutnya ===================================================================== */

  /* ---------- selftest: nilai acuan dari riset R26 §7 / sidecar, bukan dari kode lab ---------- */
  M26.selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    const out = [], m = model(), enc = (s) => m.tok.encode(s);
    // ---- lab-sampling-playground: enam vektor paritas JS ↔ Python (R26 §7.1) + 8 token
    const V26 = [
      ['Once upon a time', 1948, { temperature: 1 }, [432, 383, 286, 261, 268, 420, 327, 416, 280, 294], 0.2781669179],
      ['Once upon a time', 1948, { temperature: 0.8, topK: 20 }, [432, 383, 286, 261, 268, 420, 327, 416, 298, 315], 0.2781669179],
      ['Once upon a time', 7, { temperature: 1, topP: 0.9 }, [432, 383, 286, 261, 376, 298, 315, 421, 395, 317], 0.0117047532],
      ['Lily and Ben were', 42, { temperature: 1.2, minP: 0.1 }, [337, 299, 335, 265, 315, 267, 422, 419, 426, 342], 0.6011037519],
      ['Lily and Ben were', 1, { temperature: 0 }, [337, 299, 322, 265, 282, 295, 433, 426, 342, 397], null],
      ['Tom had a red ball', 3, { temperature: 0.7, topK: 40, topP: 0.95, minP: 0.05, repetitionPenalty: 1.1 }, [426, 346, 397, 355, 267, 337, 335, 345, 267, 422], 0.7202267838],
    ];
    V26.forEach(([p, seed, o, exp, u0], i) => { const r = M26.sampleRun(m, enc(p), Object.assign({ seed }, o), 10); out.push(row('lab-sampling-playground', `vektor ${i + 1} (${p}, seed ${seed}): 10 ID pertama`, r.steps.map((s) => s.id).join(' '), exp.join(' '))); if (u0 != null) out.push(row('lab-sampling-playground', `vektor ${i + 1}: uniform pertama`, r.steps[0].u, u0, 1e-9)); });
    const r1 = M26.sampleRun(m, enc('Once upon a time'), { seed: 1948, temperature: 1 }, 40);
    out.push(row('lab-sampling-playground', 'vektor 1: teks 40 langkah', r1.text, ', there was a brown cat named Tiny. Tiny loved to eat golf. One day, they saw a small boat'));
    const z8 = [14.06, 13.48, 12.52, 12.41, 11.99, 11.38, 11.34, 10.97], p8 = LM.sample.process(z8, { temperature: 0.7, topK: 5, topP: 0.8 });
    out.push(row('lab-sampling-playground', '8 token: T 0,7 → top-k 5 → top-p 0,8: p(" play")', p8[0], 0.6961, 5e-5), row('lab-sampling-playground', '8 token: p(" t")', p8[1], 0.3039, 5e-5));
    const zOnce = m.run(enc('Once upon a time')).last(), zLily = m.run(enc('Lily and Ben were')).last();
    out.push(row('lab-sampling-playground', 'min-p 0,1 "Once upon a time" → 1 token', kept(LM.sample.process(zOnce, { minP: 0.1 })), 1, 0), row('lab-sampling-playground', 'min-p 0,1 "Lily and Ben were" → 5 token', kept(LM.sample.process(zLily, { minP: 0.1 })), 5, 0));
    const lpIds = enc('Once upon a time, there was a little girl named Lily.'), lpRun = m.run(lpIds); let lpSum = 0; for (let p = 0; p < lpIds.length - 1; p++) lpSum += Math.log(LM.sample.softmax(lpRun.at(p))[lpIds[p + 1]]);
    out.push(row('lab-sampling-playground', 'logprob kalimat "…girl named Lily." Σ = −1,5021 (s-logprobs)', lpSum, -1.5021, 2e-3), row('lab-sampling-playground', 'PPL kalimat itu = 1,105', Math.exp(-lpSum / (lpIds.length - 1)), 1.105, 2e-3));
    out.push(row('lab-sampling-playground', 'T 1,5: min-p 0,1 → 10 token (datar)', kept(LM.sample.process(zLily, { temperature: 1.5, minP: 0.1 })), 10, 0), row('lab-sampling-playground', 'T 1,5: top-p 0,9 → 32 token (datar)', kept(LM.sample.process(zLily, { temperature: 1.5, topP: 0.9 })), 32, 0));
    // ---- lab-pohon-generasi-3d (R26 §7.2)
    const tr = M26.tree(m, enc('Lily and Ben were'), 3, 3), L1 = tr.root.kids;
    out.push(row('lab-pohon-generasi-3d', 'tingkat 1: p(" play")', L1[0].p, 0.3593, 1e-3), row('lab-pohon-generasi-3d', 'tingkat 1: p(" t")', L1[1].p, 0.2007, 1e-3), row('lab-pohon-generasi-3d', 'tingkat 2: p("ing" | " play")', L1[0].kids[0].p, 0.9964, 1e-3), row('lab-pohon-generasi-3d', 'tingkat 2: p("w" | " t")', L1[1].kids[0].p, 0.7791, 1e-3));
    out.push(row('lab-pohon-generasi-3d', 'massa 27 daun (d 3, b 3)', tr.mass, 0.5531, 1e-3));
    const g10 = M26.greedy(m, enc('Lily and Ben were'), 10), b10 = M26.beam(m, enc('Lily and Ben were'), 3, 10);
    out.push(row('lab-pohon-generasi-3d', 'greedy 10 langkah Σ log p', g10.logp, -3.7964, 1e-3), row('lab-pohon-generasi-3d', 'beam 3 teks', m.tok.decode(b10.beams[0].toks), ' twins who liked to'), row('lab-pohon-generasi-3d', 'beam 3 Σ log p', b10.beams[0].logp, -3.2745, 1e-3));
    const lb = LM.beam(m, enc('Lily and Ben were'), { width: 3, steps: 10 });
    out.push(row('lab-pohon-generasi-3d', 'beam ber-cache = LM.beam (Σ log p)', b10.beams[0].logp, lb[0].logp, 1e-9), row('lab-pohon-generasi-3d', 'kandidat dinilai beam 3 (R26: 14.336)', b10.scored, 14336, 0));
    const bOnce = M26.beam(m, enc('Once upon a time'), 3, 10);
    out.push(row('lab-pohon-generasi-3d', 'beam 3 "Once upon a time" Σ log p (= greedy)', bOnce.beams[0].logp, -1.1576, 1e-3));
    // ---- lab-penalti (R26 §7.3)
    const LOOP = 'Lily said, "I like it. I like it. I like it.', lp = enc(LOOP);
    const g120 = M26.penaltyRun(m, lp, { kind: 'rep', val: 1.0, steps: 120 });
    out.push(row('lab-penalti', 'θ 1,0, 120 token: distinct-4', g120.d4, 0.752, 1e-3), row('lab-penalti', 'θ 1,0: "They did not know what to do." ×3', (g120.text.match(/They did not know what to do\./g) || []).length >= 3 ? 1 : 0, 1, 0));
    out.push(row('lab-penalti', 'θ 1,1, 80 token: distinct-4', M26.penaltyRun(m, lp, { kind: 'rep', val: 1.1, steps: 80 }).d4, 0.987, 1e-3), row('lab-penalti', 'θ 1,3, 80 token: distinct-4', M26.penaltyRun(m, lp, { kind: 'rep', val: 1.3, steps: 80 }).d4, 1.0, 1e-3));
    const zl = m.run(lp).last(), zp = M26.penalize(zl, lp, 'rep', 1.3), I = m.tok.id(' I');
    out.push(row('lab-penalti', 'langkah 1: logit " I" 14,706 → θ 1,3: 11,312', zp[I], 11.312, 2e-3), row('lab-penalti', 'langkah 1: p(\'"\') θ 1,3 = 0,4879', LM.sample.softmax(zp)[m.tok.id('"')], 0.4879, 1e-3));
    const nm = enc('Lily and Ben were friends. One day, Lily and'), zn = m.run(nm).last();
    [[1.0, 0.8386], [1.1, 0.5291], [1.3, 0.0897], [1.5, 0.0161], [2.0, 0.0009]].forEach(([th, e]) => out.push(row('lab-penalti', `p(" B") θ ${th}`, LM.sample.process(zn, { repetitionPenalty: th }, nm)[368], e, 2e-4)));
    out.push(row('lab-penalti', 'logit negatif dikali θ: −2 · 2 = −4', M26.penalize([-2, 0], [0], 'rep', 2)[0], -4, 0), row('lab-penalti', 'logit positif dibagi θ: 3 / 2 = 1,5', M26.penalize([3, 0], [0], 'rep', 2)[0], 1.5, 0));
    // ---- lab-constrained (R26 §7.4)
    const K1 = M26.constrainedRun(m, enc("Lily's favorite color was"), { A: M26.makeK1() }), K2 = M26.constrainedRun(m, enc('The party was on'), { A: M26.makeK2() }), K3 = M26.constrainedRun(m, enc('Lily was five years old. Her data:'), { A: M26.makeK3() });
    out.push(row('lab-constrained', 'K1 → " green."', K1.text, ' green.'), row('lab-constrained', 'K1 ids', K1.out.join(' '), '298 420 411 411 416 426'), row('lab-constrained', 'K1 langkah 0: token sah', K1.trace[0].nAllowed, 6, 0), row('lab-constrained', 'K1 langkah 0: massa sah', K1.trace[0].mass, 0.132, 1e-3), row('lab-constrained', 'K1 langkah 0: renormal " g"', K1.trace[0].pm[298], 0.3612, 1e-3));
    out.push(row('lab-constrained', 'K2 → "30-05-2000"', K2.text, '30-05-2000'), row('lab-constrained', 'K2 langkah 0: token sah', K2.trace[0].nAllowed, 8, 0), row('lab-constrained', 'K2 langkah 0: renormal "3"', K2.trace[0].pm[472], 0.4948, 1e-3));
    out.push(row('lab-constrained', 'K3 → struktur', K3.text, '{"nama": "Yes", "umur": 30}'), row('lab-constrained', 'K3 token pertama <0x7B> (id 126, satu-satunya)', K3.trace[0].nAllowed === 1 && K3.out[0] === 126 ? 1 : 0, 1, 0));
    out.push(row('lab-constrained', 'K3 sampling T 1, seed 7', M26.constrainedRun(m, enc('Lily was five years old. Her data:'), { A: M26.makeK3(), T: 1, seed: 7 }).text, '{"nama": "Yesouldm", "umur": 30}'));
    const mini = M26.miniRun(['hewan', 'budi', 'adalah'], ['kucing', 'ayam']);
    out.push(row('lab-constrained', 'Bahasa Mini {kucing, ayam}: massa sah = 0', mini.trace[0].mass, 0, 0), row('lab-constrained', 'Bahasa Mini tanpa batas: anjing p = 1', TXT.mini.nextDist(['hewan', 'budi', 'adalah'])[TXT.mini.VOCAB.indexOf('anjing')], 1, 1e-12));
    // ---- lab-speculative (R26 §7.5)
    const gs = M26.specRun(m, enc('Once upon a time'), { k: 4, mode: 'greedy' }), gp = M26.greedy(m, enc('Once upon a time'), 64);
    out.push(row('lab-speculative', 'greedy speculative k 4 = greedy biasa (60 token)', gs.text, m.tok.decode(gp.toks.slice(0, 60))));
    const d3 = M26.specDist([0.5, 0.3, 0.2], [0.2, 0.6, 0.2]);
    out.push(row('lab-speculative', 'contoh 3 token: β = 0,7', d3.beta, 0.7, 1e-12), row('lab-speculative', 'distribusi keluaran = p (maks selisih)', Math.max(...[0.5, 0.3, 0.2].map((v, i) => Math.abs(d3.out[i] - v))), 0, 1e-12));
    out.push(row('lab-speculative', 'rumus α 0,7 k 4 → 2,773', M26.expTok(0.7, 4), 2.773, 1e-3), row('lab-speculative', 'rumus α 0,9 k 4 → 4,095', M26.expTok(0.9, 4), 4.095, 1e-3));
    const avg = (mode, k) => M26.PROMPTS_SPEC.reduce((s, p, i) => s + M26.specRun(m, enc(p), { k, mode, T: 1, seed: 100 + i }).tpv, 0) / 5;
    out.push(row('lab-speculative', 'rata-rata 5 prompt greedy k 4: 1,673 token/verifikasi', avg('greedy', 4), 1.673, 0.01), row('lab-speculative', 'rata-rata 5 prompt sampling T 1 k 4: 1,502', avg('sampling', 4), 1.502, 0.02));
    return out;
  };
})();
