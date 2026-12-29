// Uji TXT (assets/js/lib/txt.js): paritas dengan Python (project/llm_mini/bahasa_mini.py lewat txt_ref.py)
// dan vektor riset R03 (n-gram), R06 (UTF-8, BPE, tokenizer nyata), R09 (BLEU), R28/R29 (BM25, RRF).
// Jalankan dari akar proyek: node tools/lib-tests/txt_check.cjs
const fs = require('fs'), path = require('path'), zlib = require('zlib'), { execFileSync } = require('child_process');
const G = require('./load.cjs')('txt');
const TXT = G.TXT, ROOT = path.resolve(__dirname, '../..');
const R = (p) => path.join(ROOT, p);
let fail = 0, nCheck = 0;
const ok = (cond, msg, extra) => { nCheck++; if (!cond) { fail++; console.log('  GAGAL:', msg, extra === undefined ? '' : JSON.stringify(extra).slice(0, 400)); } };
const near = (a, b, tol) => Math.abs(a - b) <= tol;
const eqArr = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const section = (name, fn) => { const t0 = Date.now(), f0 = fail; try { fn(); } catch (e) { fail++; console.log('  GAGAL (exception):', e.stack.split('\n').slice(0, 3).join(' | ')); } console.log(`${fail === f0 ? 'ok   ' : 'GAGAL'} ${name} (${Date.now() - t0} ms)`); };
const r06 = JSON.parse(fs.readFileSync(R('research/data/R06-tokenisasi.json'), 'utf8'));
const r09 = JSON.parse(fs.readFileSync(R('research/data/R09-seq2seq-attention.json'), 'utf8'));

// ---- acuan Python
const PY = R('.work/venv/Scripts/python.exe');
let ref = null;
section('acuan Python (txt_ref.py)', () => { ref = JSON.parse(execFileSync(PY, [path.join(__dirname, 'txt_ref.py')], { maxBuffer: 64 << 20, encoding: 'utf8' })); ok(!!ref, 'txt_ref.py tidak menghasilkan JSON'); });

section('rng = project/llm_mini/rng.py', () => {
  const r = TXT.rng(42), got = [0, 1, 2, 3, 4].map(() => r.uniform()).concat([0, 1, 2, 3, 4].map(() => r.int(0, 9)));
  got.forEach((v, i) => ok(v === ref.rng42[i], `rng42[${i}]`, [v, ref.rng42[i]]));
});

section('softmax, entropy, KL, logsumexp', () => {
  const p = TXT.softmax([2, 1, 0]);
  [0.665241, 0.244728, 0.090031].forEach((v, i) => ok(near(p[i], v, 5e-7), 'softmax', [p[i], v]));
  ok(near(TXT.entropy([0.25, 0.25, 0.25, 0.25]), Math.log(4), 1e-12), 'entropy uniform');
  ok(near(TXT.entropy([0.5, 0.5], 2), 1, 1e-12), 'entropy bit');
  ok(TXT.kl([0.3, 0.7], [0.3, 0.7]) === 0, 'KL(p,p) = 0');
  ok(near(TXT.crossEntropy([0.5, 0.5], [0.5, 0.5]), Math.log(2), 1e-12), 'cross entropy');
  ok(near(TXT.logsumexp([1000, 1000]), 1000 + Math.log(2), 1e-9), 'logsumexp stabil');
  const q = TXT.softmax([1000, 0, -Infinity]); ok(q[0] === 1 && q[2] === 0, 'softmax stabil dan -Infinity', Array.from(q));
  const t = TXT.softmax([2, 1, 0], 0.5); ok(near(t[0], Math.exp(4) / (Math.exp(4) + Math.exp(2) + 1), 1e-12), 'softmax temperature');
});

section('UTF-8 (R06 utf8_vektor)', () => {
  for (const v of r06.utf8_vektor.vektor) {
    const u = TXT.utf8(v.text);
    ok(eqArr(u.chars.map((c) => c.hex), v.codepoints), 'code point ' + v.text, u.chars.map((c) => c.hex));
    ok(u.hex === v.utf8, 'byte ' + v.text, [u.hex, v.utf8]);
    ok(u.bytes === v.n_bytes && u.codePoints === v.py_len && u.utf16 === v.utf16_units, 'jumlah ' + v.text);
    ok(eqArr(Array.from(u.nfc, (c) => TXT.utf8(c).chars[0].hex), v.NFC) && eqArr(Array.from(u.nfd, (c) => TXT.utf8(c).chars[0].hex), v.NFD) && u.nfkc === v.NFKC, 'normalisasi ' + v.text);
  }
  const fam = TXT.utf8('\u{1F468}\u200D\u{1F469}\u200D\u{1F467}');
  ok(fam.graphemes === 1 && fam.codePoints === 5 && fam.bytes === 18 && fam.utf16 === 8, 'emoji keluarga 1/5/18/8', [fam.graphemes, fam.codePoints, fam.bytes, fam.utf16]);
  ok(TXT.utf8('e\u0301').graphemes === 1, 'grapheme e + U+0301');
});

section('gunzip / inflate (tersimpan, Huffman tetap, dinamis)', () => {
  const rnd = TXT.rng(7), bin = Buffer.from(Array.from({ length: 70000 }, () => Math.floor(rnd.uniform() * 256)));
  const txt = Buffer.from('ibu membacakan cerita. '.repeat(3000) + 'kafé 🙂 ꦲ', 'utf8');
  const cases = [['gzip teks', zlib.gzipSync(txt, { level: 9 }), txt], ['gzip biner', zlib.gzipSync(bin), bin], ['raw level 0', zlib.deflateRawSync(txt, { level: 0 }), txt],
    ['raw pendek (Huffman tetap)', zlib.deflateRawSync(Buffer.from('abc abc abc')), Buffer.from('abc abc abc')], ['zlib', zlib.deflateSync(txt), txt], ['kosong', zlib.gzipSync(Buffer.alloc(0)), Buffer.alloc(0)]];
  for (const [nm, z, plain] of cases) { const got = TXT.gunzip(new Uint8Array(z)); ok(got.length === plain.length && Buffer.from(got).equals(plain), nm, [got.length, plain.length]); }
});

// ---- tokenizer nyata: aset modul (bila sudah dibangun M06) atau keluaran riset M06
const tokSrc = (aset, nama) => {
  const fa = R(`assets/models/${aset}.js`);
  if (fs.existsSync(fa)) { G.VAI = G.VAI || { assets: {}, weights: {} }; G.VAI.assets = G.VAI.assets || {}; require('vm').runInThisContext(fs.readFileSync(fa, 'utf8')); if (G.VAI.assets[aset]) return { src: fa, asset: G.VAI.assets[aset] }; }
  const fg = R(`.work/scratch/riset-M06/out/js/${nama}.bin.gz`);
  if (fs.existsSync(fg)) return { src: fg, asset: { name: nama, b64: fs.readFileSync(fg).toString('base64') }, gz: fs.readFileSync(fg) };
  return null;
};
const toks = {};
section('tokenizer nyata: muat (r50k, o200k)', () => {
  for (const [aset, nama, n] of [['tok-gpt2', 'r50k_base', 50256], ['tok-modern', 'o200k_base', 199998]]) {
    const s = tokSrc(aset, nama);
    if (!s) { console.log(`  lewati ${nama}: aset belum ada`); continue; }
    const t0 = Date.now(); toks[nama] = TXT.tok.load(s.asset);
    console.log(`  ${nama}: ${toks[nama].n} token, muat ${Date.now() - t0} ms (${path.relative(ROOT, s.src)})`);
    ok(toks[nama].n === n, 'jumlah token ' + nama, toks[nama].n);
    if (s.gz) ok(Buffer.from(TXT.gunzip(new Uint8Array(s.gz))).equals(zlib.gunzipSync(s.gz)), 'gunzip = zlib ' + nama);
  }
});
section('tokenizer nyata: vektor GPT-2 R06 dan special token', () => {
  const g = toks.r50k_base, o = toks.o200k_base;
  if (g) for (const v of r06.gpt2_vektor_uji.vektor) { const ids = g.encode(v.text); ok(eqArr(ids, v.ids), 'r50k ' + JSON.stringify(v.text), ids); ok(g.decode(ids) === v.text, 'decode r50k ' + v.text); }
  if (g) { ok(eqArr(g.encode('Selamat pagi, Indonesia!'), [48767, 321, 265, 279, 18013, 11, 16256, 0]), 'r50k Selamat pagi (R06 §7.3)'); ok(eqArr(g.encode('<|endoftext|>', { allowSpecial: true }), [50256]), 'r50k special'); }
  if (o) {
    ok(eqArr(o.encode('Selamat pagi, Indonesia!'), [28059, 16873, 154622, 11, 24664, 0]), 'o200k Selamat pagi (R06 §7.3)', o.encode('Selamat pagi, Indonesia!'));
    ok(eqArr(o.encode('<|endoftext|>', { allowSpecial: true }), [199999]), 'o200k special diizinkan');
    ok(o.encode('<|endoftext|>').length === 7, 'o200k special sebagai teks biasa = 7 token (R06)', o.encode('<|endoftext|>'));
    const tk = o.tokens(o.encode('kafé 🙂')); ok(tk.every((t) => Array.isArray(t.bytes)), 'tokens() memberi byte');
  }
  if (g) { const ids = g.encode('🇮🇩'); ok(ids.length === 6 && g.tokens(ids).some((t) => t.text === null), 'bendera = 6 token GPT-2, ada potongan UTF-8 tak lengkap', ids); }
});
section('tokenizer nyata: 1.513 baris 10 bahasa (vectors.json riset M06)', () => {
  const f = R('.work/scratch/riset-M06/out/js/vectors.json');
  if (!fs.existsSync(f)) { console.log('  lewati: vectors.json tidak ada'); return; }
  const V = JSON.parse(fs.readFileSync(f, 'utf8'));
  for (const nama of ['r50k_base', 'o200k_base']) {
    const t = toks[nama]; if (!t) continue;
    let bad = 0, first = null, n = 0; const t0 = Date.now();
    V.lines.forEach((s, i) => { const got = t.encode(s); n += got.length; if (!eqArr(got, V.expected[nama][i])) { bad++; first = first || { s, got, exp: V.expected[nama][i] }; } else if (t.decode(got) !== s) { bad++; first = first || { s, decode: t.decode(got) }; } });
    console.log(`  ${nama}: ${V.lines.length} baris, ${n} token, ${Date.now() - t0} ms, beda ${bad}`);
    ok(bad === 0, 'paritas ' + nama, first);
  }
});

section('BPE dari nol: korpus mini imbuhan (R06 korpus_mini_bpe)', () => {
  const K = r06.korpus_mini_bpe, tr = TXT.bpe.trainer(K.teks);
  ok(tr.stats().bytes === 236 && tr.stats().tokens === 236, 'awal 236 byte = 236 token', tr.stats());
  K.jejak.forEach((j) => {
    const s = tr.step();
    ok(s && eqArr(s.pair, j.pair) && s.count === j.count && s.newId === j.new_id && s.ties === j.ties && s.tokens === j.tokens_after && near(s.ratio, j.ratio, 1e-12), 'langkah ' + j.step, [s, j]);
  });
  ok(near(tr.stats().ratio, 1.475, 1e-12), 'rasio akhir 1,4750', tr.stats().ratio);
  ok(eqArr(tr.merges.map(([a, b]) => tr.vocab[a] + '|' + tr.vocab[b]), K.merges.map((m) => m.join('|'))), '10 merge');
  for (const v of K.vektorUji) { const ids = tr.encode(v.teks); ok(eqArr(ids, v.ids), 'encode ' + JSON.stringify(v.teks), ids); ok(tr.decode(ids) === v.teks, 'decode ' + v.teks); }
  ok(eqArr(TXT.bpe.encode(tr, K.encodeKata.teks), K.encodeKata.ids), 'encodeKata');
});
section('BPE dari nol: Bahasa Mini corpus(300, 1) (R06 bahasa_mini_bpe)', () => {
  const B = r06.bahasa_mini_bpe, text = TXT.mini.corpus(300, 1).map((s) => s.join(' ')).join(' ');
  ok(text.length === B.chars, 'panjang teks', text.length);
  const tr = TXT.bpe.trainer(text), ratio = { 0: tr.stats().ratio };
  let m = 0, at30 = null;
  for (;;) { const s = tr.step(); if (!s) break; m++; ratio[m] = s.ratio; if (m === 30) at30 = TXT.bpe.train(text, { merges: 30 }); }
  ok(eqArr(tr.merges.slice(0, 30).map(([a, b]) => tr.vocab[a] + '|' + tr.vocab[b]), B.merges_first30.map((x) => x.join('|'))), '30 merge pertama');
  for (const [k, v] of Object.entries(B.ratio_by_merges)) ok(near(ratio[k], v, 5e-7), 'rasio pada ' + k + ' merge', [ratio[k], v]);
  ok(m === B.n_merges_until_saturation && tr.stats().tokens === B.tokens_saturated && tr.vocab.length === 480, 'jenuh 224 merge, 1.827 token, vocab 480', [m, tr.stats().tokens, tr.vocab.length]);
  for (const v of B.vec30) { const ids = at30.encode(v.text); ok(eqArr(ids, v.ids), '30 merge: ' + v.text, ids); ok(eqArr(ids.map((i) => at30.vocab[i]), v.tokens), 'token ' + v.text); }
});

section('Bahasa Mini = bahasa_mini.py', () => {
  const M = TXT.mini;
  ok(eqArr(M.VOCAB_CHAT, ref.vocab) && M.VOCAB.length === 88, 'vocab 88/91');
  ok(JSON.stringify(M.world) === JSON.stringify(ref.world), 'tabel dunia', M.world);
  const t0 = Date.now(), c = M.corpus(20000, 1), dt = Date.now() - t0;
  let bad = -1; for (let i = 0; i < c.length; i++) if (c[i].join(' ') !== ref.corpus_20000_1[i]) { bad = i; break; }
  ok(bad < 0, 'corpus(20000, 1) identik per token', bad >= 0 ? [bad, c[bad].join(' '), ref.corpus_20000_1[bad]] : undefined);
  ok(c.reduce((a, s) => a + s.length + 1, 0) === ref.predicted_tokens_20000_1 && ref.predicted_tokens_20000_1 === 142615, 'token terprediksi 142.615');
  console.log(`  corpus(20000) ${dt} ms`);
  ok(JSON.stringify(M.corpus(3, 1)) === JSON.stringify(ref.corpus_3_1), 'corpus(3, 1)');
  ok(JSON.stringify(M.sample(TXT.rng(9))) === JSON.stringify(ref.sample_9), 'sample(rng(9))');
  ok(eqArr(M.stream(M.corpus(3, 1)), ref.stream_3_1), 'stream tanpa <s>');
  ok(JSON.stringify(M.qa(1000, 7)) === JSON.stringify(ref.qa_1000_7), 'qa(1000, 7) identik');
  M.qa(5, 22).forEach((conv, i) => { const r = M.renderChat(conv); ok(eqArr(r.ids, ref.qa_5_22_render[i][0]) && eqArr(r.mask, ref.qa_5_22_render[i][1]), 'renderChat qa(5,22)[' + i + ']'); });
  ok(eqArr(M.renderChat(M.qa(5, 22)[2]).ids, [88, 4, 55, 19, 2, 85, 68, 55, 19, 3, 89, 4, 2, 90]), 'vektor FOUNDATION-SPEC qa(5,22)[2]');
  const t1 = Date.now(), L = M.language(); console.log(`  enumerasi ${L.size} kalimat ${Date.now() - t1} ms`);
  ok(L.size === ref.language_size && L.size === 120377, 'jumlah kalimat 120.377', L.size);
  L.tplMass.forEach((v, i) => ok(near(v, ref.tplmass[i], 1e-12), 'massa templat ' + (i + 1), [v, ref.tplmass[i]]));
  let worst = 0;
  for (const [pre, dist] of ref.next_dist) {
    const p = M.nextDist(pre), keys = Object.keys(dist);
    const supp = M.VOCAB.filter((w, i) => p[i] > 0);
    ok(eqArr(supp.slice().sort(), keys.slice().sort()), 'support nextDist ' + pre.join(' '), [supp, keys]);
    for (const w of keys) worst = Math.max(worst, Math.abs(p[M.VOCAB.indexOf(w)] - dist[w]));
  }
  ok(worst < 1e-12, 'nextDist eksak (selisih maks ' + worst.toExponential(2) + ')');
  ok(near(M.nextDistMap(['budi', 'makan']).nasi, 0.2, 1e-12), 'budi makan → 0,2 tiap makanan');
  for (const [s, lp] of ref.logprob) { const g = M.logprob(s); ok(lp === null ? g === -Infinity : near(g, lp, 1e-9), 'logprob ' + s.join(' '), [g, lp]); }
  const ex = M.exact(), er = M.entropyRate();
  ok(near(ex.nats, ref.entropy_rate.nats, 1e-12) && near(ex.bits, ref.entropy_rate.bits, 1e-12) && near(ex.sentenceNats, ref.entropy_rate.sentence_nats, 1e-9), 'entropy rate eksak = Python', [ex.nats, ref.entropy_rate.nats]);
  ok(er.nats === Number(ex.nats.toFixed(6)) && er.bits === Number(ex.bits.toFixed(6)) && er.perplexity === Number(Math.exp(er.nats).toFixed(6)) && er.version === 'v1', 'konstanta entropyRate() konsisten', [er, ex.nats, ex.bits]);
});

section('n-gram = R03 (train corpus(20000,1), uji corpus(2000,2), V = 87)', () => {
  const train = TXT.mini.corpus(20000, 1), test = TXT.mini.corpus(2000, 2);
  const REF = { kn: [39.297, 4.583, 3.572, 3.396, 3.245], 'add-1': [39.298, 4.768, 4.377, 5.343, 6.668], 'add-0.1': [39.296, 4.594, 3.674, 3.804, 4.199], 'add-0.01': [39.296, 4.576, 3.588, 3.603, 3.767] };
  for (let n = 1; n <= 5; n++) {
    const lm = TXT.ngram(n, { smoothing: 'kn', d: 0.75 }).fit(train, TXT.mini.VOCAB);
    if (n === 1) ok(lm.V === 87, 'V = 87', lm.V);
    const got = { kn: lm.perplexity(test) };
    for (const k of [1, 0.1, 0.01]) { lm.smoothing = 'addk'; lm.k = k; got['add-' + k] = lm.perplexity(test); }
    for (const [nm, arr] of Object.entries(REF)) ok(near(got[nm], arr[n - 1], 6e-4), `PPL ${nm} orde ${n}`, [got[nm], arr[n - 1]]);
    lm.smoothing = 'kn';
    for (const ctx of [[], ['budi'], ['kucing', 'yang', 'makan'], ['zzz', 'qqq']]) { const s = lm.nextDist(ctx).p.reduce((a, b) => a + b, 0); ok(near(s, 1, 1e-9), `KN orde ${n} Σp = 1 untuk ${ctx.join(' ') || '<awal>'}`, s); }
  }
  const mle = TXT.ngram(2, { smoothing: 'mle' }).fit(train, TXT.mini.VOCAB);
  ok(mle.perplexity([['dia', 'tidur', '.']]) === Infinity, 'MLE: bigram tak terlihat → PPL tak hingga');
  const s = TXT.ngram(3).fit(train, TXT.mini.VOCAB).sample(TXT.rng(3), 30); ok(Array.isArray(s) && s.length > 0, 'sample');
});

section('BLEU = sacreBLEU 2.6.0 (R09 bleu_uji)', () => {
  for (const k of r09.bleu_uji.kasus) {
    const b = TXT.bleu(k.hyp, k.refs, { maxN: k.n });
    ok(near(b.score, k.bleu, 5e-5), k.nama + ' skor', [b.score, k.bleu]);
    if (k.counts) ok(eqArr(b.correct, k.counts) && eqArr(b.total, k.totals), k.nama + ' hitungan', [b.correct, b.total]);
    if (k.bp !== undefined) ok(near(b.bp, k.bp, 5e-5), k.nama + ' BP', b.bp);
    if (k.len) ok(b.sysLen === k.len[0] && b.refLen === k.len[1], k.nama + ' panjang');
  }
  const c = TXT.bleu(['The cat sleeps.', 'They went to the beach yesterday.'], [['The black cat is sleeping in the kitchen.'], ['They went to the beach yesterday.']], { corpus: true });
  ok(c.signature === 'nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0' && c.sysLen === 11 && c.refLen === 16, 'mode korpus: signature dan panjang', [c.signature, c.sysLen, c.refLen]);
  ok(eqArr(TXT.tok13a('Harga Rp1.500,00 naik 3-4 kali.'), ['Harga', 'Rp1.500,00', 'naik', '3', '-', '4', 'kali', '.']), 'tokenisasi 13a angka', TXT.tok13a('Harga Rp1.500,00 naik 3-4 kali.'));
});

section('BM25 dan RRF (R28 §2.9, R29 §4.2)', () => {
  const D = ['Kucing hitam tidur di atas kasur.', 'Anjing dan kucing bermain di taman kota.', 'Harga kasur baru di toko itu sangat mahal.'];
  const b = TXT.bm25(D); ok(b.avgdl === 7, 'avgdl 7');
  b.scores('kucing kasur').forEach((s, i) => ok(near(s, [0.401835, 0.188001, 0.176646][i], 5e-7), 'R28 D' + (i + 1), s));
  const tok29 = (s) => s.toLowerCase().match(/[0-9a-zà-ÿ]+/g) || [], D29 = ['denda keterlambatan rp500 per buku per hari', 'buku koleksi umum dipinjam 14 hari', 'denda e-book tidak ada'];
  TXT.bm25(D29, { tokenize: tok29 }).scores('denda buku', { unique: true }).forEach((s, i) => ok(near(s, [0.34977, 0.188001, 0.203245][i], 5e-7), 'R29 lucene ' + i, s));
  TXT.bm25(D29, { tokenize: tok29, variant: 'robertson' }).scores('denda buku', { unique: true }).forEach((s, i) => ok(near(s, [0.874425, 0.470004, 0.508112][i], 5e-7), 'R29 robertson ' + i, s));
  ok(eqArr(TXT.rrf([['d3', 'd1', 'd2'], ['d1', 'd4', 'd3']]).map((x) => x.id), ['d1', 'd3', 'd4', 'd2']), 'RRF R28');
  ok(b.search('kucing kasur', 2)[0].i === 0, 'search');
});

section('Zipf, MinHash, LSH', () => {
  const z = TXT.zipf(TXT.mini.corpus(2000, 1).flat()); // Bahasa Mini: 77 jenis, kemiringan ±−0,76 (lebih landai dari bahasa alami)
  ok(z.slope < 0 && z.coverage(z.types) === 1 && z.ranked[0].f >= z.ranked[1].f, 'zipf', [z.slope, z.types]);
  const l2 = Math.log(2), l3 = Math.log(3), zz = TXT.zipf(['a', 'a', 'a', 'a', 'b', 'b', 'c']); // f = 4, 2, 1 pada peringkat 1, 2, 3
  ok(near(zz.slope, (3 * l2 * l2 - (l2 + l3) * 3 * l2) / (3 * (l2 * l2 + l3 * l3) - (l2 + l3) ** 2), 1e-12), 'zipf: kemiringan kuadrat terkecil log-log', zz.slope);
  const A = TXT.shingles('budi membeli buku baru di pasar kemarin sore', { k: 3 }), B = TXT.shingles('budi membeli buku lama di pasar kemarin pagi', { k: 3 });
  const j = TXT.jaccard(A, B), est = TXT.minhashSim(TXT.minhash(A, 256), TXT.minhash(B, 256));
  ok(near(est, j, 0.1), 'MinHash ≈ Jaccard', [est, j]);
  ok(TXT.minhashSim(TXT.minhash(A, 64), TXT.minhash(A, 64)) === 1, 'MinHash identik = 1');
  ok(near(TXT.lsh.prob(0.8, 20, 5), 1 - Math.pow(1 - Math.pow(0.8, 5), 20), 1e-15) && TXT.lsh.bands(TXT.minhash(A, 20), 4, 5).length === 4, 'LSH');
});

console.log(fail ? `\n${fail} dari ${nCheck} pemeriksaan GAGAL` : `\nsemua ${nCheck} pemeriksaan lolos`);
process.exitCode = fail ? 1 : 0;
