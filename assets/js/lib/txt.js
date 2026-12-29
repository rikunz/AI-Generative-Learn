/* ==========================================================================
   TXT — teks, token, dan language model klasik (classic script → window.TXT)
   Kursus Generative AI Engineering. Diuji silang terhadap Python: tools/lib-tests/txt_check.cjs.

   TXT.softmax([2, 1, 0], 0.7) · TXT.entropy(p) · TXT.kl(p, q) · TXT.utf8('kafé 🙂')
   TXT.mini.corpus(3, 1) · TXT.mini.nextDist(['budi', 'makan']) · TXT.mini.qa(5, 22)
   const lm = TXT.ngram(3, { smoothing: 'kn' }).fit(TXT.mini.corpus(2000, 1)); lm.perplexity(…)
   const tr = TXT.bpe.trainer(teks); tr.step(); …    TXT.bpe.train(teks, { merges: 50 })
   const tk = TXT.tok.load(VAI.assets['tok-gpt2']); tk.encode('Halo dunia')
   TXT.bleu('The cat sleeps.', ['The black cat is sleeping in the kitchen.'])
   ========================================================================== */
(function () {
  'use strict';
  const TXT = (window.TXT = {});
  const { log, exp, max, min, floor, sqrt, abs } = Math;
  const enc = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
  const dec = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
  const utf8Bytes = (s) => (enc ? enc.encode(s) : Uint8Array.from(unescape(encodeURIComponent(s)), (c) => c.charCodeAt(0)));
  const utf8Text = (u) => (dec ? dec.decode(u) : decodeURIComponent(escape(String.fromCharCode.apply(null, u))));
  /** mulberry32 identik dengan IMG.rng / LM.rng / project/llm_mini/rng.py */
  const rngOf = (seed) => { let s = (seed >>> 0) || 0x9e3779b9; const uniform = () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return { uniform, int: (a, b) => a + floor(uniform() * (b - a + 1)) }; };
  TXT.rng = rngOf;

  /* ---------- teori informasi ---------- */
  /** softmax stabil (dikurangi maksimum); T = temperature */
  TXT.softmax = (z, T = 1) => { let m = -Infinity; for (const v of z) if (v / T > m) m = v / T; const p = Float64Array.from(z, (v) => (v === -Infinity ? 0 : exp(v / T - m))); let s = 0; for (const v of p) s += v; for (let i = 0; i < p.length; i++) p[i] /= s; return p; };
  TXT.softmaxNaive = (z, T = 1) => { const e = z.map((v) => exp(v / T)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  TXT.logsumexp = (z) => { let m = -Infinity; for (const v of z) if (v > m) m = v; if (m === -Infinity) return -Infinity; let s = 0; for (const v of z) s += exp(v - m); return m + log(s); };
  /** entropy H(p); base e (nat) default, base 2 → bit */
  TXT.entropy = (p, base = Math.E) => { let h = 0; for (const v of p) if (v > 0) h -= v * log(v); return h / log(base); };
  TXT.crossEntropy = (p, q, base = Math.E) => { let h = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * (q[i] > 0 ? log(q[i]) : -Infinity); return h / log(base); };
  TXT.kl = (p, q, base = Math.E) => { let d = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) d += p[i] * (q[i] > 0 ? log(p[i] / q[i]) : Infinity); return d / log(base); };
  TXT.perplexity = (nllMean) => exp(nllMean);

  /* ---------- Unicode ---------- */
  /** TXT.utf8(str) → {chars:[{ch, cp, hex, bytes}], graphemes (null bila Intl.Segmenter tidak ada), codePoints, utf16, bytes, hex, nfc, nfd, nfkc} */
  TXT.utf8 = (str) => {
    const chars = Array.from(str).map((ch) => { const cp = ch.codePointAt(0); return { ch, cp, hex: 'U+' + cp.toString(16).toUpperCase().padStart(4, '0'), bytes: Array.from(utf8Bytes(ch)) }; });
    const norm = (f) => (str.normalize ? str.normalize(f) : str), all = utf8Bytes(str);
    const graphemes = typeof Intl !== 'undefined' && Intl.Segmenter ? Array.from(new Intl.Segmenter(undefined, { granularity: 'grapheme' }).segment(str)).length : null;
    return { chars, graphemes, codePoints: chars.length, utf16: str.length, bytes: all.length, hex: Array.from(all, (b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' '), nfc: norm('NFC'), nfd: norm('NFD'), nfkc: norm('NFKC') };
  };

  /* ---------- inflate (gzip/zlib/raw DEFLATE), sinkron ---------- */
  const LB = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258], LE = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
  const DB = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577], DE = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
  const CLO = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  function huff(lens, n) { const count = new Uint16Array(16), offs = new Uint16Array(16), sym = new Uint16Array(n); for (let i = 0; i < n; i++) count[lens[i]]++; count[0] = 0; for (let i = 1; i < 16; i++) offs[i] = offs[i - 1] + count[i - 1]; for (let i = 0; i < n; i++) if (lens[i]) sym[offs[lens[i]]++] = i; return { count, sym }; }
  let FIX = null;
  function inflateRaw(d, p0) {
    let p = p0, bb = 0, bc = 0, out = new Uint8Array(max(1024, d.length * 3)), op = 0;
    const bits = (n) => { while (bc < n) { if (p >= d.length) throw new Error('inflate: data terpotong'); bb |= d[p++] << bc; bc += 8; } const v = bb & ((1 << n) - 1); bb >>>= n; bc -= n; return v; };
    const room = (n) => { if (op + n > out.length) { const o = new Uint8Array(max(out.length * 2, op + n)); o.set(out); out = o; } };
    const decode = (t) => { let code = 0, first = 0, index = 0; for (let len = 1; len < 16; len++) { code |= bits(1); const c = t.count[len]; if (code - c < first) return t.sym[index + (code - first)]; index += c; first += c; first <<= 1; code <<= 1; } throw new Error('inflate: kode Huffman rusak'); };
    let last;
    do {
      last = bits(1); const type = bits(2);
      if (type === 0) { bb = 0; bc = 0; const len = d[p] | (d[p + 1] << 8); p += 4; room(len); out.set(d.subarray(p, p + len), op); op += len; p += len; continue; }
      let lt, dt;
      if (type === 1) { if (!FIX) { const l = new Uint8Array(288); l.fill(8, 0, 144); l.fill(9, 144, 256); l.fill(7, 256, 280); l.fill(8, 280, 288); FIX = [huff(l, 288), huff(new Uint8Array(30).fill(5), 30)]; } [lt, dt] = FIX; }
      else if (type === 2) {
        const hl = bits(5) + 257, hd = bits(5) + 1, hc = bits(4) + 4, cl = new Uint8Array(19);
        for (let i = 0; i < hc; i++) cl[CLO[i]] = bits(3);
        const ct = huff(cl, 19), lens = new Uint8Array(hl + hd);
        for (let i = 0; i < hl + hd;) { const s = decode(ct); if (s < 16) lens[i++] = s; else { let rep, val = 0; if (s === 16) { val = lens[i - 1]; rep = 3 + bits(2); } else if (s === 17) rep = 3 + bits(3); else rep = 11 + bits(7); while (rep--) lens[i++] = val; } }
        lt = huff(lens.subarray(0, hl), hl); dt = huff(lens.subarray(hl), hd);
      } else throw new Error('inflate: tipe blok tidak valid');
      for (;;) { const s = decode(lt); if (s < 256) { room(1); out[op++] = s; } else if (s === 256) break; else { const i = s - 257, len = LB[i] + bits(LE[i]), ds = decode(dt), dist = DB[ds] + bits(DE[ds]); room(len); for (let k = 0; k < len; k++, op++) out[op] = out[op - dist]; } }
    } while (!last);
    return out.subarray(0, op);
  }
  /** TXT.gunzip(Uint8Array) → Uint8Array (gzip; zlib dan raw DEFLATE juga diterima) */
  TXT.gunzip = (u) => {
    if (u[0] === 0x1f && u[1] === 0x8b) { const fl = u[3]; let p = 10; if (fl & 4) p += 2 + (u[p] | (u[p + 1] << 8)); if (fl & 8) while (u[p++]); if (fl & 16) while (u[p++]); if (fl & 2) p += 2; return inflateRaw(u, p); }
    if ((u[0] & 15) === 8 && ((u[0] << 8) | u[1]) % 31 === 0) return inflateRaw(u, 2);
    return inflateRaw(u, 0);
  };
  const b64u8 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(i); return u; };

  /* ---------- tokenizer nyata (tiktoken: BPE berbasis peringkat byte) ---------- */
  const PAT = {
    r50k_base: "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
    o200k_base: ["[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
      "\\p{N}{1,3}", " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*", "\\s*[\\r\\n]+", "\\s+(?!\\S)", "\\s+"].join('|'),
  };
  const SPECIALS = { r50k_base: { '<|endoftext|>': 50256 }, o200k_base: { '<|endoftext|>': 199999, '<|endofprompt|>': 200018 } };
  TXT.tok = {
    PAT,
    /**
     * TXT.tok.load({name: 'r50k_base'|'o200k_base', b64: gzip(base64)}) — format aset: n panjang (uint8) lalu byte token bersambung urut peringkat.
     * → {name, n, encode(text, {allowSpecial}), decode(ids), tokens(ids), bytesOf(id)}
     */
    load(asset) {
      if (!asset) throw new Error('TXT.tok.load: aset tokenizer tidak ada (muat skrip asetnya dulu)');
      const ALIAS = { 'tok-gpt2': 'r50k_base', gpt2: 'r50k_base', 'tok-modern': 'o200k_base' };
      const raw = asset.raw || TXT.gunzip(b64u8(asset.b64 || asset.data)), nm = asset.encoding || asset.name || 'r50k_base', name = ALIAS[nm] || nm;
      if (!PAT[name] && !asset.pattern && !asset.pat) throw new Error('TXT.tok.load: encoding tidak dikenal: ' + nm); /* pat atau pattern sama-sama diterima, seperti baris RegExp di bawah (laporan builder M22) */
      let n = 0, sum = 0; while (n + sum < raw.length) { sum += raw[n]; n++; }
      if (n + sum !== raw.length) throw new Error('TXT.tok.load: format aset tidak cocok');
      const rank = new Map(), toks = new Array(n); let off = n;
      for (let i = 0; i < n; i++) { const t = raw.subarray(off, off + raw[i]); off += raw[i]; toks[i] = t; rank.set(String.fromCharCode.apply(null, t), i); }
      const re = new RegExp(asset.pat || asset.pattern || PAT[name], 'gu'), specials = Object.assign({}, SPECIALS[name] || {}, asset.special || asset.specials || {}), specById = new Map(Object.entries(specials).map(([k, v]) => [v, k]));
      const bpe = (bytes) => {
        const whole = String.fromCharCode.apply(null, bytes); if (rank.has(whole)) return [rank.get(whole)];
        const parts = Array.from(whole);
        while (parts.length > 1) { let best = Infinity, bi = -1; for (let i = 0; i < parts.length - 1; i++) { const r = rank.get(parts[i] + parts[i + 1]); if (r !== undefined && r < best) { best = r; bi = i; } } if (bi < 0) break; parts.splice(bi, 2, parts[bi] + parts[bi + 1]); }
        return parts.map((q) => rank.get(q));
      };
      const encPlain = (text, out) => { for (const m of text.matchAll(re)) for (const id of bpe(utf8Bytes(m[0]))) out.push(id); return out; };
      return {
        name, n, rank, specials,
        encode(text, { allowSpecial = false } = {}) {
          const out = [];
          if (!allowSpecial) return encPlain(text, out);
          const keys = Object.keys(specials).map((k) => k.replace(/[|\\{}()[\]^$+*?.]/g, '\\$&'));
          if (!keys.length) return encPlain(text, out);
          let last = 0; for (const m of text.matchAll(new RegExp(keys.join('|'), 'g'))) { encPlain(text.slice(last, m.index), out); out.push(specials[m[0]]); last = m.index + m[0].length; }
          return encPlain(text.slice(last), out);
        },
        bytesOf: (id) => (specById.has(id) ? utf8Bytes(specById.get(id)) : toks[id]),
        decode(ids) { const parts = ids.map((id) => (specById.has(id) ? utf8Bytes(specById.get(id)) : toks[id])), len = parts.reduce((a, b) => a + b.length, 0), u = new Uint8Array(len); let o = 0; for (const q of parts) { u.set(q, o); o += q.length; } return utf8Text(u); },
        tokens(ids) { return ids.map((id) => { const b = specById.has(id) ? utf8Bytes(specById.get(id)) : toks[id]; let text; try { text = dec ? new TextDecoder('utf-8', { fatal: true }).decode(b) : utf8Text(b); } catch (e) { text = null; } return { id, bytes: Array.from(b), text }; }); },
      };
    },
  };

  /* ---------- BPE dari nol (meniru tokenizers 0.23.3 BpeTrainer) ---------- */
  const B2U = (() => { const bs = []; for (let b = 33; b <= 126; b++) bs.push(b); for (let b = 161; b <= 172; b++) bs.push(b); for (let b = 174; b <= 255; b++) bs.push(b); const cs = bs.slice(); let n = 0; for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; } const m = new Array(256); bs.forEach((b, i) => { m[b] = String.fromCharCode(cs[i]); }); return m; })();
  const U2B = new Map(B2U.map((c, b) => [c, b]));
  const BASE = B2U.slice().sort((a, b) => a.charCodeAt(0) - b.charCodeAt(0)); // ID 0..255 = urut code point ('!' = 0, 'Ġ' = 220)
  const GPT2RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  TXT.bpe = {
    BASE, B2U,
    /** pra-tokenisasi gaya GPT-2 + pemetaan byte→Unicode; → daftar kata (string karakter byte-level) */
    pretokenize: (text) => Array.from(text.matchAll(GPT2RE), (m) => Array.from(utf8Bytes(m[0]), (b) => B2U[b]).join('')),
    /**
     * TXT.bpe.trainer(teks, {byteLevel=true}) → {step(), merges, vocab, trace, encode(text), decode(ids), stats()}
     * step(): satu merge (hitungan terbanyak; seri → (ID kiri, ID kanan) terkecil); null bila tidak ada pasangan.
     */
    trainer(text, { byteLevel = true } = {}) {
      const vocab = byteLevel ? BASE.slice() : Array.from(new Set(Array.from(text))).sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
      const id = new Map(vocab.map((t, i) => [t, i]));
      const wordsRaw = byteLevel ? TXT.bpe.pretokenize(text) : Array.from(text.matchAll(GPT2RE), (m) => m[0]);
      const freq = new Map(); for (const w of wordsRaw) freq.set(w, (freq.get(w) || 0) + 1);
      const words = Array.from(freq, ([w, f]) => ({ s: Array.from(w, (c) => id.get(c)), f }));
      const merges = [], mergeIds = [], trace = [];
      const tokensNow = () => words.reduce((a, w) => a + w.s.length * w.f, 0), bytes = wordsRaw.reduce((a, w) => a + Array.from(w).length, 0);
      const tr = {
        vocab, merges, mergeIds, trace, byteLevel,
        step() {
          const cnt = new Map();
          for (const w of words) for (let i = 0; i < w.s.length - 1; i++) { const k = w.s[i] * 1048576 + w.s[i + 1]; cnt.set(k, (cnt.get(k) || 0) + w.f); }
          let bk = -1, bc = 0; for (const [k, c] of cnt) if (c > bc || (c === bc && k < bk)) { bc = c; bk = k; }
          if (bk < 0) return null;
          const a = floor(bk / 1048576), b = bk % 1048576, nid = vocab.length, ties = Array.from(cnt.values()).filter((c) => c === bc).length;
          vocab.push(vocab[a] + vocab[b]); id.set(vocab[nid], nid); merges.push([a, b]); mergeIds.push(nid);
          for (const w of words) { const s = w.s, o = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { o.push(nid); i++; } else o.push(s[i]); } w.s = o; }
          const info = { step: merges.length, pair: [vocab[a], vocab[b]], ids: [a, b], count: bc, newId: nid, new: vocab[nid], ties, tokens: tokensNow(), bytes, ratio: bytes / tokensNow() };
          trace.push(info); return info;
        },
        /** encode teks baru dengan merge hasil training (pasangan berperingkat terbaik lebih dulu) */
        encode(t) {
          const rank = new Map(merges.map(([a, b], r) => [a * 1048576 + b, r])), out = [];
          for (const w of byteLevel ? TXT.bpe.pretokenize(t) : Array.from(t.matchAll(GPT2RE), (m) => m[0])) {
            let s = Array.from(w, (c) => (id.has(c) ? id.get(c) : -1));
            for (;;) { let best = Infinity, bi = -1; for (let i = 0; i < s.length - 1; i++) { const r = rank.get(s[i] * 1048576 + s[i + 1]); if (r !== undefined && r < best) { best = r; bi = i; } } if (bi < 0) break; const [a, b] = merges[best], nid = mergeIds[best], o = []; for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { o.push(nid); i++; } else o.push(s[i]); } s = o; }
            out.push(...s);
          }
          return out;
        },
        decode(ids) { const str = ids.map((i) => vocab[i]).join(''); return byteLevel ? utf8Text(Uint8Array.from(Array.from(str), (c) => U2B.get(c))) : str; },
        stats: () => ({ merges: merges.length, vocab: vocab.length, tokens: tokensNow(), bytes, ratio: bytes / tokensNow() }),
      };
      return tr;
    },
    /** TXT.bpe.train(teks, {merges, byteLevel}) → objek trainer yang sudah menjalankan `merges` langkah (masih bisa step() lagi) */
    train(text, { merges = 50, byteLevel = true } = {}) { const tr = TXT.bpe.trainer(text, { byteLevel }); for (let i = 0; i < merges; i++) if (!tr.step()) break; return tr; },
    encode: (model, text) => model.encode(text),
    decode: (model, ids) => model.decode(ids),
  };

  /* ---------- language model n-gram (konvensi R03 ngram_lm.py) ---------- */
  const SEP = '\u0001', BOS_T = '<s>', EOS_T = '</s>';
  /**
   * TXT.ngram(n, {smoothing: 'kn'|'addk'|'mle', k=1, d=0.75, level: 'word'|'char'})
   * .fit(kalimat, vocab?) · .prob(w, ctx) · .nextDist(ctx) → {tokens, p} · .perplexity(kalimat) · .sample(rng, maxLen) · .stats()
   * Padding: <s>×(n−1) … </s>; <s> tidak pernah diprediksi; KN terinterpolasi dengan continuation count dan 1/V di orde 1.
   */
  TXT.ngram = (n, { smoothing = 'kn', k = 1, d = 0.75, level = 'word' } = {}) => {
    const lm = { n, smoothing, k, d, level };
    const toks = (s) => (level === 'char' && typeof s === 'string' ? Array.from(s) : s);
    const pad = (s) => Array(n - 1).fill(BOS_T).concat(toks(s), [EOS_T]);
    const key = (a) => a.join(SEP);
    let c, cc, tot, typ, ctot, ctyp;
    const totals = (tab, orders) => { const T = Array.from({ length: n + 1 }, () => new Map()), Y = Array.from({ length: n + 1 }, () => new Map()); for (const kk of orders) for (const [g, v] of tab[kk]) { const cx = g.lastIndexOf(SEP) < 0 ? '' : g.slice(0, g.lastIndexOf(SEP)); T[kk].set(cx, (T[kk].get(cx) || 0) + v); Y[kk].set(cx, (Y[kk].get(cx) || 0) + 1); } return [T, Y]; };
    lm.fit = (sents, vocab) => {
      c = Array.from({ length: n + 1 }, () => new Map());
      for (const s of sents) { const t = pad(s); for (let kk = 1; kk <= n; kk++) for (let i = 0; i + kk <= t.length; i++) { if (t[i + kk - 1] === BOS_T) continue; const g = key(t.slice(i, i + kk)); c[kk].set(g, (c[kk].get(g) || 0) + 1); } }
      const seen = new Set(Array.from(c[1].keys())); (vocab || []).forEach((v) => seen.add(v)); seen.delete(BOS_T);
      lm.vocab = Array.from(seen).sort(); lm.V = lm.vocab.length;
      [tot, typ] = totals(c, Array.from({ length: n }, (_, i) => i + 1));
      cc = Array.from({ length: n + 1 }, () => new Map());
      for (let kk = 2; kk <= n; kk++) for (const g of c[kk].keys()) { const sub = g.slice(g.indexOf(SEP) + 1); cc[kk - 1].set(sub, (cc[kk - 1].get(sub) || 0) + 1); }
      [ctot, ctyp] = totals(cc, Array.from({ length: n - 1 }, (_, i) => i + 1));
      return lm;
    };
    // lm.smoothing, lm.k, lm.d dibaca saat dipanggil: slider lab boleh mengubahnya tanpa fit ulang
    const kn = (w, ctx, top) => {
      const kk = ctx.length + 1, cx = key(ctx), g = ctx.length ? cx + SEP + w : w, dd = lm.d;
      const cnt = (top ? c : cc)[kk].get(g) || 0, T = (top ? tot : ctot)[kk].get(cx) || 0, Y = (top ? typ : ctyp)[kk].get(cx) || 0;
      if (kk === 1) return max(cnt - dd, 0) / T + (dd * Y) / T / lm.V;
      if (T === 0) return kn(w, ctx.slice(1), false);
      return max(cnt - dd, 0) / T + ((dd * Y) / T) * kn(w, ctx.slice(1), false);
    };
    lm.prob = (w, ctx = []) => {
      const cx = n > 1 ? Array(n - 1).fill(BOS_T).concat(toks(ctx)).slice(-(n - 1)) : []; // konteks pendek dipad <s> di kiri
      const T = tot[n].get(key(cx)) || 0, cnt = c[n].get(cx.length ? key(cx) + SEP + w : w) || 0;
      if (lm.smoothing === 'mle') return T ? cnt / T : 0;
      if (lm.smoothing === 'addk') return (cnt + lm.k) / (T + lm.k * lm.V);
      return kn(w, cx, true);
    };
    lm.nextDist = (ctx = []) => { const p = Float64Array.from(lm.vocab, (w) => lm.prob(w, ctx)); return { tokens: lm.vocab, p }; };
    lm.perplexity = (sents) => { let nll = 0, N = 0; for (const s of sents) { const t = pad(s); for (let i = n - 1; i < t.length; i++) { const p = lm.prob(t[i], n > 1 ? t.slice(i - n + 1, i) : []); if (p === 0) return Infinity; nll -= log(p); N++; } } return exp(nll / N); };
    lm.sample = (rng, maxLen = 30) => { const hist = Array(n - 1).fill(BOS_T), out = []; for (let i = 0; i < maxLen; i++) { const { p } = lm.nextDist(hist); let S = 0; for (const v of p) S += v; const x = rng.uniform() * S; let acc = 0, j = 0; for (; j < p.length; j++) { acc += p[j]; if (acc > x) break; } const w = lm.vocab[min(j, p.length - 1)]; if (w === EOS_T) break; out.push(w); hist.push(w); } return out; };
    lm.stats = () => ({ order: n, contexts: tot[n].size, ngrams: c[n].size, possibleContexts: Math.pow(lm.V, n - 1), V: lm.V });
    lm.count = (gram) => c[gram.length].get(key(gram)) || 0;
    return lm;
  };

  /* ---------- Bahasa Mini v1 (kembar project/llm_mini/bahasa_mini.py; FOUNDATION-SPEC §4) ---------- */
  TXT.mini = (() => {
    const NAMA_DUNIA = ['budi', 'sari', 'made', 'ucok', 'dewi', 'agus'], NAMA = NAMA_DUNIA.concat(['rina', 'joko']);
    const HEWAN = ['kucing', 'anjing', 'ayam', 'burung', 'ikan', 'kambing'], BENDA = ['buku', 'bola', 'kursi', 'meja', 'pintu', 'kunci', 'sepeda', 'payung'];
    const MAKANAN = ['nasi', 'roti', 'pisang', 'sate', 'ikan'], TEMPAT = ['pasar', 'sekolah', 'dapur', 'taman', 'rumah', 'sawah'];
    const SIFAT = ['besar', 'kecil', 'merah', 'hitam', 'putih', 'tua', 'baru'], WARNA = ['merah', 'hitam', 'putih'];
    const ANGKA = ['nol', 'satu', 'dua', 'tiga', 'empat', 'lima', 'enam', 'tujuh', 'delapan', 'sembilan'];
    const VT = ['makan', 'membaca', 'membeli', 'mengejar', 'membuka', 'melihat'], VI = ['tidur', 'lari', 'duduk', 'pergi'];
    const SUARA = { kucing: 'mengeong', anjing: 'menggonggong', ayam: 'berkokok', burung: 'berkicau', kambing: 'mengembik' }, SUARA_K = Object.keys(SUARA);
    const FUNGSI = ['yang', 'itu', 'di', 'ke', 'dan', 'sangat', 'tidak', 'dia', 'lalu', 'karena', 'adalah', 'berwarna', 'tinggal', 'hewan', 'tambah', 'sama', 'dengan', 'siapa', 'apa', 'mana'];
    const words = []; [NAMA, HEWAN, BENDA, MAKANAN, TEMPAT, SIFAT, ANGKA, VT, VI, Object.values(SUARA), FUNGSI].forEach((g) => g.forEach((w) => { if (!words.includes(w)) words.push(w); }));
    const VOCAB = ['<s>', '</s>', '.', '?'].concat(words), VOCAB_CHAT = VOCAB.concat(['<|user|>', '<|asisten|>', '<|akhir|>']), STOI = new Map(VOCAB_CHAT.map((t, i) => [t, i]));
    const OBJ = { makan: MAKANAN, membaca: ['buku'], membeli: BENDA.concat(MAKANAN), mengejar: HEWAN.concat(['bola']), membuka: ['pintu'], melihat: HEWAN.concat(BENDA, MAKANAN) };
    const COCOK = { buku: ['membaca', 'melihat'], pintu: ['membuka', 'melihat'], bola: ['mengejar', 'melihat'] };
    const PP = { pergi: [['ke'], [1.0]], tidur: [['di', null], [0.6, 0.4]], duduk: [['di', null], [0.6, 0.4]], lari: [['di', 'ke', null], [0.3, 0.3, 0.4]] };
    const PAIRS = []; for (let a = 0; a < 10; a++) for (let b = 0; b < 10; b++) if (a + b <= 9) PAIRS.push([a, b]);
    const TPL_W = [0.28, 0.17, 0.15, 0.15, 0.15, 0.10], P_SIFAT = 0.3, P_ITU = 0.2, P_LOC = 0.3, NH = NAMA.concat(HEWAN), T6 = [0, 1, 2, 3, 4, 5];
    const WORLD = (() => { const r = rngOf(1948), w = {}; for (const nm of NAMA_DUNIA) w[nm] = { hewan: HEWAN[r.int(0, 5)], warna: WARNA[r.int(0, 2)], tempat: TEMPAT[r.int(0, 5)] }; return w; })();
    const fn = (ch, e, itu = true) => { const t = [ch.choice(e)]; if (ch.bern(P_SIFAT)) t.push(ch.choice(SIFAT)); if (itu && ch.bern(P_ITU)) t.push('itu'); return t; };
    const subjNH = (ch) => { const e = ch.choice(NH); if (NAMA.includes(e)) return [e]; const t = [e]; if (ch.bern(P_SIFAT)) t.push(ch.choice(SIFAT)); if (ch.bern(P_ITU)) t.push('itu'); return t; };
    const TPL = [
      (ch) => { const v = ch.choice(VT), s = v === 'mengejar' ? subjNH(ch) : [ch.choice(NAMA)], o = fn(ch, OBJ[v]), l = ch.bern(P_LOC) ? ['di', ch.choice(TEMPAT)] : []; return s.concat([v], o, l, ['.']); },
      (ch) => { const s = subjNH(ch), v = ch.choice(VI), [op, ws] = PP[v], pr = ch.choice(op, ws), l = pr ? [pr, ch.choice(TEMPAT)] : []; return s.concat([v], l, ['.']); },
      (ch) => { const h = ch.choice(SUARA_K), v = ch.choice(['makan', 'mengejar', 'melihat']); return [h, 'yang', v].concat(fn(ch, OBJ[v], false), ['itu', SUARA[h], '.']); },
      (ch) => { const nm = ch.choice(NAMA), b = ch.choice(BENDA), v = ch.choice(COCOK[b] || ['melihat']); return [nm, 'membeli', b, '.', 'dia', v, b, 'itu', '.']; },
      (ch) => { const f = ch.choice([1, 2, 3]), nm = ch.choice(NAMA_DUNIA), w = WORLD[nm]; return f === 1 ? ['hewan', nm, 'adalah', w.hewan, '.'] : f === 2 ? [w.hewan, nm, 'berwarna', w.warna, '.'] : [nm, 'tinggal', 'di', w.tempat, '.']; },
      (ch) => { const [a, b] = ch.choice(PAIRS); return [ANGKA[a], 'tambah', ANGKA[b], 'sama', 'dengan', ANGKA[a + b], '.']; },
    ];
    const sentence = (ch) => { const kk = ch.choice(T6, TPL_W); ch.tpl = kk + 1; return TPL[kk](ch); };
    const sampler = (r) => ({ tpl: 0, choice(opts, ws) { const u = r.uniform(); if (!ws) return opts[floor(u * opts.length)]; let acc = 0; for (let i = 0; i < opts.length; i++) { acc += ws[i]; if (u < acc) return opts[i]; } return opts[opts.length - 1]; }, bern(p) { return r.uniform() < p; } });
    const replayer = (forced) => ({ tpl: 0, trace: [], p: 1, choice(opts, ws) { const i = this.trace.length, k = i < forced.length ? forced[i] : 0; this.p *= ws ? ws[k] : 1 / opts.length; this.trace.push(opts.length); return opts[k]; }, bern(p) { return this.choice([true, false], [p, 1 - p]); } });
    let LANG = null;
    /** enumerasi seluruh bahasa (lazy, ±0,5–2 detik sekali): kalimat terurut leksikografis untuk kueri prefiks */
    const lang = () => {
      if (LANG) return LANG;
      const map = new Map(), stack = [[]], tplMass = [0, 0, 0, 0, 0, 0];
      while (stack.length) {
        const forced = stack.pop(), ch = replayer(forced), t = sentence(ch);
        for (let dd = forced.length; dd < ch.trace.length; dd++) for (let alt = 1; alt < ch.trace[dd]; alt++) { const pre = forced.slice(); for (let j = forced.length; j < dd; j++) pre.push(0); pre.push(alt); stack.push(pre); }
        if (ch.p > 0) { const kx = t.join(' '); const e = map.get(kx); if (e) e.p += ch.p; else map.set(kx, { ids: t.map((w) => STOI.get(w)).concat([1]), p: ch.p }); tplMass[ch.tpl - 1] += ch.p; }
      }
      const arr = Array.from(map.values()).sort((a, b) => { const L = min(a.ids.length, b.ids.length); for (let i = 0; i < L; i++) if (a.ids[i] !== b.ids[i]) return a.ids[i] - b.ids[i]; return a.ids.length - b.ids.length; });
      LANG = { sent: arr, tplMass, size: arr.length };
      return LANG;
    };
    const NDC = new Map(); let SET = null; // cache nextDist untuk prefiks pendek (banyak kalimat cocok) + peta kalimat → peluang
    const sentMap = () => { if (!SET) { SET = new Map(); for (const st of lang().sent) SET.set(st.ids.slice(0, -1).join(','), st.p); } return SET; };
    const cmpPrefix = (ids, pre) => { for (let i = 0; i < pre.length; i++) { if (i >= ids.length) return -1; if (ids[i] !== pre[i]) return ids[i] - pre[i]; } return 0; };
    const toIds = (prefix) => { const a = Array.from(prefix || []).map((t) => (typeof t === 'number' ? t : STOI.get(t))); return a[0] === 0 ? a.slice(1) : a; };
    const mini = {
      version: 'v1', VOCAB, VOCAB_CHAT, vocab: VOCAB, vocabChat: VOCAB_CHAT, world: WORLD, NAMA, NAMA_DUNIA, HEWAN, BENDA, MAKANAN, TEMPAT, SIFAT, WARNA, ANGKA, VT, VI, SUARA, FUNGSI, PAIRS, TPL_W,
      /** satu kalimat (token, tanpa <s>/</s>) dari rng (objek dengan uniform()) */
      sample(r) { return sentence(sampler(r)); },
      /** n kalimat dari satu rng(seed) bersama; identik per token dengan bahasa_mini.corpus(n, seed) */
      corpus(n, seed) { const r = rngOf(seed), out = []; for (let i = 0; i < n; i++) out.push(sentence(sampler(r))); return out; },
      /** distribusi eksak token berikutnya: Float64Array(88) menurut VOCAB (prefix boleh token atau ID, boleh diawali <s>) */
      nextDist(prefix) {
        const L = lang(), pre = toIds(prefix), S = L.sent, ck = pre.join(','); let lo = 0, hi = S.length;
        if (NDC.has(ck)) return NDC.get(ck).slice();
        { let a = 0, b = S.length; while (a < b) { const m = (a + b) >> 1; if (cmpPrefix(S[m].ids, pre) < 0) a = m + 1; else b = m; } lo = a; }
        { let a = lo, b = S.length; while (a < b) { const m = (a + b) >> 1; if (cmpPrefix(S[m].ids, pre) <= 0) a = m + 1; else b = m; } hi = a; }
        const out = new Float64Array(VOCAB.length); let base = 0;
        for (let i = lo; i < hi; i++) { const s = S[i]; if (s.ids.length <= pre.length) continue; out[s.ids[pre.length]] += s.p; base += s.p; }
        if (base > 0) for (let i = 0; i < out.length; i++) out[i] /= base;
        if (hi - lo > 500) NDC.set(ck, out.slice());
        return out;
      },
      /** apakah deret token (tanpa </s>) adalah kalimat lengkap Bahasa Mini v1 — O(1) sesudah enumerasi pertama */
      has(tokens) { const ids = toIds(tokens).filter((x) => x !== 1); return sentMap().has(ids.join(',')); },
      /** peluang eksak satu kalimat lengkap (0 bila bukan kalimat bahasa) */
      prob(tokens) { const ids = toIds(tokens).filter((x) => x !== 1); return sentMap().get(ids.join(',')) || 0; },
      /** {token: p} hanya untuk p > 0 */
      nextDistMap(prefix) { const p = mini.nextDist(prefix), o = {}; p.forEach((v, i) => { if (v > 0) o[VOCAB[i]] = v; }); return o; },
      /** log P(token…) sebagai deret kejadian (sertakan '</s>' untuk kalimat lengkap); −Infinity bila mustahil */
      logprob(tokens) { const pre = []; let lp = 0; for (const t of tokens) { const id = typeof t === 'number' ? t : STOI.get(t), p = mini.nextDist(pre)[id] || 0; if (!(p > 0)) return -Infinity; lp += log(p); pre.push(id); } return lp; },
      /** entropy rate eksak v1 (praterhitung, diverifikasi uji); exact() menghitung ulang dari enumerasi */
      entropyRate() { return { nats: 1.071977, bits: 1.546536, perplexity: 2.921149, version: 'v1' }; },
      exact() { const L = lang(); let h = 0, nt = 0; for (const s of L.sent) { h -= s.p * log(s.p); nt += s.p * s.ids.length; } return { nats: h / nt, bits: h / nt / Math.LN2, sentenceNats: h, tokensPerSentence: nt, sentences: L.size, tplMass: L.tplMass }; },
      language: lang,
      encode: (tokens) => tokens.map((t) => STOI.get(t)),
      decode: (ids) => ids.map((i) => VOCAB_CHAT[i]),
      /** format aliran training: '… </s> … </s>' tanpa <s> */
      stream(sents) { const out = []; for (const s of sents) { for (const t of s) out.push(STOI.get(t)); out.push(1); } return out; },
      /** format percakapan v1 (R22 §7.3): n percakapan, tiap percakapan [[tanya, jawab], …] */
      qa(n, seed) {
        const r = rngOf(seed), ch = sampler(r), out = [], J = ['A', 'B', 'C', 'D', 'E', 'F'], JW = [0.2, 0.15, 0.15, 0.15, 0.15, 0.2], QV = ['makan', 'membaca', 'membeli', 'membuka', 'melihat'];
        const tj = () => {
          const j = ch.choice(J, JW);
          if (j === 'A') { const nm = ch.choice(NAMA), b = ch.choice(BENDA); return [[nm, 'membeli', b, '.', 'siapa', 'yang', 'membeli', b, '?'], [nm, '.']]; }
          if (j === 'B' || j === 'C' || j === 'D') { const nm = ch.choice(NAMA_DUNIA), w = WORLD[nm]; if (j === 'B') return [['hewan', nm, 'apa', '?'], ['hewan', nm, 'adalah', w.hewan, '.']]; if (j === 'C') return [[nm, 'tinggal', 'di', 'mana', '?'], [nm, 'tinggal', 'di', w.tempat, '.']]; return [[w.hewan, nm, 'berwarna', 'apa', '?'], [w.hewan, nm, 'berwarna', w.warna, '.']]; }
          if (j === 'E') { const [a, b] = ch.choice(PAIRS); return [[ANGKA[a], 'tambah', ANGKA[b], 'sama', 'dengan', 'apa', '?'], [ANGKA[a], 'tambah', ANGKA[b], 'sama', 'dengan', ANGKA[a + b], '.']]; }
          const v = ch.choice(QV), nm = ch.choice(NAMA), o = ch.choice(OBJ[v]); return [[nm, v, o, '.', nm, v, 'apa', '?'], [nm, v, o, '.']];
        };
        for (let i = 0; i < n; i++) { const kk = r.uniform() < 0.3 ? 2 : 1, conv = []; for (let j = 0; j < kk; j++) conv.push(tj()); out.push(conv); }
        return out;
      },
      /** {ids, mask}: mask 1 pada kata jawaban dan <|akhir|> */
      renderChat(conv) { const ids = [], mask = []; for (const [q, a] of conv) { const part = ['<|user|>'].concat(q, ['<|asisten|>']); part.forEach((t) => { ids.push(STOI.get(t)); mask.push(0); }); a.concat(['<|akhir|>']).forEach((t) => { ids.push(STOI.get(t)); mask.push(1); }); } return { ids, mask }; },
    };
    return mini;
  })();

  /* ---------- statistik teks & retrieval ---------- */
  /** TXT.zipf(token) → {types, ranked:[{w, f}], slope, intercept, coverage(k)} (fit garis log-log kuadrat terkecil) */
  TXT.zipf = (tokens) => {
    const f = new Map(); for (const t of tokens) f.set(t, (f.get(t) || 0) + 1);
    const ranked = Array.from(f, ([w, c]) => ({ w, f: c })).sort((a, b) => b.f - a.f || (a.w < b.w ? -1 : 1)), N = tokens.length;
    let sx = 0, sy = 0, sxx = 0, sxy = 0; ranked.forEach((r, i) => { const x = log(i + 1), y = log(r.f); sx += x; sy += y; sxx += x * x; sxy += x * y; });
    const m = ranked.length, slope = (m * sxy - sx * sy) / (m * sxx - sx * sx || 1), intercept = (sy - slope * sx) / m;
    return { types: m, tokens: N, ranked, slope, intercept, coverage: (k) => ranked.slice(0, k).reduce((a, r) => a + r.f, 0) / N };
  };
  /** token retrieval kursus (R28): huruf kecil, deret [\p{L}\p{N}_] minimal 2 karakter (setara regex bawaan bm25s (?u)\b\w\w+\b, tanpa stopword) */
  TXT.words = (s, minLen = 2) => (s.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || []).filter((w) => w.length >= minLen);
  /**
   * TXT.bm25(dokumen, {k1=1.5, b=0.75, variant='lucene'|'robertson', tokenize=TXT.words}) → {scores(query), search(query, k), idf, avgdl, N, docs}
   * Rumus resmi kursus (R28 §2.9, identik bm25s 0.3.17 method='lucene'): Σ idf·f/(f + k1(1 − b + b·|D|/avgdl)), idf = ln(1 + (N − df + 0,5)/(df + 0,5)).
   * 'robertson' mengalikan pecahan tf dengan (k1 + 1): skor 2,5× pada k1 = 1,5, peringkat sama. Token query berulang dihitung berulang (seperti bm25s).
   */
  TXT.bm25 = (docs, { k1 = 1.5, b = 0.75, variant = 'lucene', tokenize = TXT.words } = {}) => {
    const D = docs.map((d) => tokenize(d)), N = D.length, avgdl = D.reduce((a, d) => a + d.length, 0) / max(N, 1), df = new Map(), plus = variant === 'robertson' ? k1 + 1 : 1;
    const tf = D.map((d) => { const m = new Map(); for (const w of d) m.set(w, (m.get(w) || 0) + 1); for (const w of m.keys()) df.set(w, (df.get(w) || 0) + 1); return m; });
    const idf = (w) => { const n = df.get(w) || 0; return n ? log(1 + (N - n + 0.5) / (n + 0.5)) : 0; };
    const scores = (q, { unique = false } = {}) => { let qs = tokenize(q); if (unique) qs = Array.from(new Set(qs)); return D.map((d, i) => qs.reduce((s, w) => { const f = tf[i].get(w) || 0; return f ? s + (idf(w) * f * plus) / (f + k1 * (1 - b + (b * d.length) / avgdl)) : s; }, 0)); };
    return { N, avgdl, docs: D, idf, scores, search: (q, k = 5) => scores(q).map((s, i) => ({ i, s })).sort((a, b) => b.s - a.s || a.i - b.i).slice(0, k) };
  };
  /** Reciprocal Rank Fusion (R28): skor Σ 1/(k + peringkat), peringkat mulai 1; seri → id terkecil */
  TXT.rrf = (lists, k = 60) => { const sc = new Map(); for (const l of lists) l.forEach((d, r) => sc.set(d, (sc.get(d) || 0) + 1 / (k + r + 1))); return Array.from(sc.keys()).sort((a, b) => sc.get(b) - sc.get(a) || (a < b ? -1 : a > b ? 1 : 0)).map((d) => ({ id: d, score: sc.get(d) })); };
  /** shingle karakter atau kata */
  TXT.shingles = (text, { k = 5, level = 'char' } = {}) => { const s = new Set(); if (level === 'word') { const w = TXT.words(text, 1); for (let i = 0; i + k <= w.length; i++) s.add(w.slice(i, i + k).join(' ')); } else { const t = text.toLowerCase().replace(/\s+/g, ' '); for (let i = 0; i + k <= t.length; i++) s.add(t.slice(i, i + k)); } return s; };
  TXT.jaccard = (A, B) => { let inter = 0; for (const x of A) if (B.has(x)) inter++; const uni = A.size + B.size - inter; return uni ? inter / uni : 1; };
  const murmur = (str, seed) => { let h = seed >>> 0; for (let i = 0; i < str.length; i++) { let k = str.charCodeAt(i); k = Math.imul(k, 0xcc9e2d51); k = (k << 15) | (k >>> 17); k = Math.imul(k, 0x1b873593); h ^= k; h = (h << 13) | (h >>> 19); h = (Math.imul(h, 5) + 0xe6546b64) | 0; } h ^= str.length; h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16; return h >>> 0; };
  /** TXT.minhash(shingles, k=64, {seed}) → Uint32Array tanda tangan (k fungsi hash murmur3 ber-seed; bukan skema datasketch) */
  TXT.minhash = (shingles, k = 64, { seed = 1 } = {}) => { const sig = new Uint32Array(k).fill(0xffffffff); for (const s of shingles) for (let i = 0; i < k; i++) { const h = murmur(s, seed * 1000003 + i * 7919); if (h < sig[i]) sig[i] = h; } return sig; };
  TXT.minhashSim = (a, b) => { let e = 0; for (let i = 0; i < a.length; i++) if (a[i] === b[i]) e++; return e / a.length; };
  /** LSH b pita × r baris: peluang kandidat = 1 − (1 − s^r)^b; bands(sig) → kunci per pita */
  TXT.lsh = { prob: (s, b, r) => 1 - Math.pow(1 - Math.pow(s, r), b), bands: (sig, b, r) => Array.from({ length: b }, (_, i) => i + ':' + Array.from(sig.subarray(i * r, (i + 1) * r)).join(',')) };

  /* ---------- BLEU (semantik sacreBLEU 2.6.0) ---------- */
  const tok13a = (line) => {
    line = line.replace(/<skipped>/g, '').replace(/-\n/g, '').replace(/\n/g, ' ');
    if (line.includes('&')) line = line.replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>');
    line = ' ' + line + ' ';
    line = line.replace(/([\{-\~\[-\` -\&\(-\+\:-\@\/])/g, ' $1 ').replace(/([^0-9])([\.,])/g, '$1 $2 ').replace(/([\.,])([^0-9])/g, ' $1 $2').replace(/([0-9])(-)/g, '$1 $2 ');
    return line.split(/\s+/).filter(Boolean);
  };
  TXT.tok13a = tok13a;
  const ngramCounts = (toks, n) => { const m = new Map(); for (let k = 1; k <= n; k++) for (let i = 0; i + k <= toks.length; i++) { const g = toks.slice(i, i + k).join(' '); m.set(g, (m.get(g) || 0) + 1); } return m; };
  function bleuStats(hyp, refs, o) {
    const tk = (s) => { s = o.lowercase ? s.toLowerCase() : s; return o.tokenize === 'none' ? s.split(/\s+/).filter(Boolean) : tok13a(s); };
    const h = tk(hyp), R = refs.map(tk), hc = ngramCounts(h, o.maxN), maxRef = new Map();
    for (const r of R) for (const [g, c] of ngramCounts(r, o.maxN)) maxRef.set(g, max(maxRef.get(g) || 0, c));
    const correct = new Array(o.maxN).fill(0), total = new Array(o.maxN).fill(0);
    for (const [g, c] of hc) { const nn = g.split(' ').length; total[nn - 1] += c; correct[nn - 1] += min(c, maxRef.get(g) || 0); }
    let refLen = null, diff = Infinity; for (const r of R) { const dd = abs(r.length - h.length); if (dd < diff || (dd === diff && r.length < refLen)) { diff = dd; refLen = r.length; } }
    return { correct, total, sysLen: h.length, refLen, hypTokens: h, refTokens: R };
  }
  function bleuScore(st, o) {
    const { correct, total, sysLen, refLen } = st, N = o.maxN;
    const bp = sysLen < refLen ? (sysLen > 0 ? exp(1 - refLen / sysLen) : 0) : 1, prec = new Array(N).fill(0);
    if (!correct.some((c) => c > 0)) return { score: 0, bp, precisions: prec, effOrder: N };
    let smooth = 1, eff = N; const cor = correct.slice(), tot = total.slice();
    for (let nn = 1; nn <= N; nn++) {
      if (o.smooth === 'add-k' && nn > 1) { cor[nn - 1] += o.smoothValue; tot[nn - 1] += o.smoothValue; }
      if (tot[nn - 1] === 0) break;
      if (o.effectiveOrder) eff = nn;
      if (cor[nn - 1] === 0) { if (o.smooth === 'exp') { smooth *= 2; prec[nn - 1] = 100 / (smooth * tot[nn - 1]); } else if (o.smooth === 'floor') prec[nn - 1] = (100 * o.smoothValue) / tot[nn - 1]; }
      else prec[nn - 1] = (100 * cor[nn - 1]) / tot[nn - 1];
    }
    const lg = (p) => (p === 0 ? -9999999999 : log(p));
    return { score: bp * exp(prec.slice(0, eff).reduce((a, p) => a + lg(p), 0) / eff), bp, precisions: prec, effOrder: eff };
  }
  /**
   * TXT.bleu(kandidat, referensi[], {maxN=4, lowercase=false, tokenize='13a'|'none', smooth='exp'|'floor'|'add-k'|'none', smoothValue, effectiveOrder, corpus=false})
   * Mode kalimat (default): effectiveOrder = true seperti sacrebleu.sentence_bleu. Mode korpus: kandidat = string[], referensi = string[][] (per kalimat).
   * → {score, bp, precisions, correct, total, sysLen, refLen, signature}
   */
  TXT.bleu = (cand, refs, opts = {}) => {
    const o = Object.assign({ maxN: 4, lowercase: false, tokenize: '13a', smooth: 'exp', corpus: false }, opts);
    if (o.smoothValue == null) o.smoothValue = o.smooth === 'floor' ? 0.1 : o.smooth === 'add-k' ? 1 : 0;
    if (o.effectiveOrder == null) o.effectiveOrder = !o.corpus;
    let st;
    if (o.corpus) { const S = cand.map((c, i) => bleuStats(c, refs[i], o)); st = { correct: new Array(o.maxN).fill(0), total: new Array(o.maxN).fill(0), sysLen: 0, refLen: 0 }; for (const s of S) { s.correct.forEach((v, i) => { st.correct[i] += v; st.total[i] += s.total[i]; }); st.sysLen += s.sysLen; st.refLen += s.refLen; } }
    else st = bleuStats(cand, refs, o);
    const r = bleuScore(st, o), nrefs = o.corpus ? (refs[0] || []).length : refs.length;
    return Object.assign({}, st, r, { signature: `nrefs:${nrefs}|case:${o.lowercase ? 'lc' : 'mixed'}|eff:${o.effectiveOrder ? 'yes' : 'no'}|tok:${o.tokenize}|smooth:${o.smooth}|version:2.6.0` });
  };
})();
