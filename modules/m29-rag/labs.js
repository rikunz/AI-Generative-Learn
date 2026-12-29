/* =========================================================================
   M29 · Retrieval-Augmented Generation — lab interaktif
   hero-m29 · lab-pipeline-rag-3d · lab-chunking · lab-rerank · lab-cek-dukungan · lab-rag-vs-panjang
   Sumber angka: BM25, chunking, RRF, pemeriksa dukungan, dan biaya dihitung di browser; skor dense granite-97m,
   logit reranker mmarco, dan 10 jawaban Qwen2.5-0.5B dari aset assets/models/rag-praterhitung.js
   (code/rerank_cpu.py + run riset R29). Fungsi teks identik dengan project/llm_mini/rag.py (R29 §7).
   Vektor uji: research/R29-rag.md §7 + keluaran code/*.py.
   ========================================================================= */
(function () {
  'use strict';
  const M29 = (VAI.m29 = VAI.m29 || {});
  const A = VAI.assets['rag-praterhitung'];
  const KM = VAI.assets['korpus-mini-id'];
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const usd = (v) => { if (!isFinite(v)) return '—'; const a = Math.abs(v); if (a >= 100) return 'US$' + nf(v, 0); if (a >= 1) return 'US$' + nf(v, 2); if (a === 0) return 'US$0'; return 'US$' + Number(v.toPrecision(3)).toLocaleString('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 8 }); };
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const r4 = (x) => Math.round(x * 1e4) / 1e4;
  /** potong teks dengan "…" agar muat di maxW px (font sama dengan Plot.text) */
  const clip = (ctx, s, maxW, o) => { const t = o.theme || Plot.theme(); ctx.save(); ctx.font = `${o.weight || 500} ${o.size || 12}px ${o.mono ? t.mono : t.font}`; let lo = 0, hi = s.length; if (ctx.measureText(s).width <= maxW) { ctx.restore(); return s; } while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (ctx.measureText(s.slice(0, mid) + '…').width <= maxW) lo = mid; else hi = mid - 1; } ctx.restore(); return s.slice(0, lo).trimEnd() + '…'; };
  if (!A) { console.error('[m29] aset rag-praterhitung tidak termuat'); return; }

  /* =====================================================================
     INTI (identik dengan rag.py dan resep pengukuran R29 §7)
     ===================================================================== */
  const TOKRE = /[0-9a-zà-ÿ]+/g;
  const tokBM25 = (s) => String(s).toLowerCase().match(TOKRE) || [];
  const STOP = new Set('yang dan di ke dari untuk dengan pada adalah itu ini atau juga bila oleh dalam secara akan sebagai para setiap'.split(' '));
  const konten = (s) => tokBM25(s).filter((t) => !STOP.has(t));
  const angka = (s) => new Set((String(s).match(/\d+(?:[.,]\d+)*/g) || []).map((n) => n.replace(/[.,]/g, '')));
  const CITE = /\s*\[([A-Z]\d\d-\d\d)\]/g;
  const ABST = /tidak (ada|disebut) di dokumen|dokumen tidak menyebut/i;
  const pecah = (s) => String(s).trim().split(/(?<=[.!?\]])\s+(?=[A-Z])/).filter(Boolean);
  const docPlain = (t) => t.trim().split('\n').map((l) => l.replace(/^#+\s*/, '')).filter((l) => l.trim()).join(' ').replace(/\s+/g, ' ').trim();
  const TPK = A.meta.statistik.token_per_kata_o200k; // 1,7566 token o200k per kata (korpus ini)
  const wc = (s) => String(s).split(' ').filter(Boolean).length;
  /** BM25 resep R29: faktor (k1+1) (varian 'robertson' TXT.bm25), token [0-9a-zà-ÿ]+, suku query unik */
  const bm25Index = (texts) => { const bm = TXT.bm25(texts, { k1: 1.5, b: 0.75, variant: 'robertson', tokenize: tokBM25 }); bm.q = (q) => bm.scores(q, { unique: true }); return bm; };
  const urut = (sc) => sc.map((_, i) => i).sort((a, b) => sc[b] - sc[a] || a - b); // skor menurun, seri -> indeks kecil
  const CH = A.chunks, CID = CH.map((c) => c.id), CIX = Object.fromEntries(CID.map((id, i) => [id, i])), CTX = Object.fromEntries(CH.map((c) => [c.id, c.text]));
  const DOCS = A.dokumen, DATE = Object.fromEntries(DOCS.map((d) => [d.id, d.tanggal]));
  const QS = A.pertanyaan, QIX = Object.fromEntries(QS.map((q, i) => [q.id, i]));
  const KAND = A.kandidat; // per pertanyaan: chunk_relevan, kandidat RRF top-20, urutan_rerank, logit (gabungan 20 teratas BM25/dense/RRF)
  const BM = bm25Index(CH.map((c) => c.text));
  const bmCache = new Map();
  const bmQ = (q) => { if (!bmCache.has(q)) bmCache.set(q, BM.q(q)); return bmCache.get(q); };

  /** daftar urutan untuk satu pertanyaan uji: bm25 (live), dense (aset), hybrid = RRF(k=60) atas keduanya */
  const orders = (qi) => {
    const bm = bmQ(QS[qi].q), dn = A.dense[qi], rb = urut(bm), rd = urut(dn);
    const fused = TXT.rrf([rb.slice(0, 50), rd.slice(0, 50)], 60);
    return { bm, dn, rb, rd, rf: fused.map((e) => e.id), rfs: Object.fromEntries(fused.map((e) => [e.id, e.score])) };
  };
  const logitOf = (qi, i) => { const v = KAND[qi].logit[CID[i]]; return v == null ? null : v; };
  /** urutkan ulang kandidat dengan logit (seri -> indeks chunk kecil, aturan run riset); kandidat tanpa logit di belakang */
  const rerank = (qi, cand) => { const has = cand.filter((i) => logitOf(qi, i) != null), no = cand.filter((i) => logitOf(qi, i) == null); return has.sort((a, b) => logitOf(qi, b) - logitOf(qi, a) || a - b).concat(no); };
  const relSet = (qi) => new Set(KAND[qi].chunk_relevan.map((id) => CIX[id]));
  const spanCover = (qi, ids) => { const q = QS[qi]; return q.bukti.map((b) => ids.some((i) => CH[i].text.includes(b))); };

  /** satu kalimat: label pemeriksa dukungan (R29 §7.4 + aturan abstain) */
  const cekKalimat = (kal, CHT, konteks, th) => {
    const sitasi = Array.from(kal.matchAll(/\[([A-Z]\d\d-\d\d)\]/g), (m) => m[1]), bersih = kal.replace(CITE, '').trim();
    const row = { kalimat: kal, bersih, sitasi, chunk: null, rec: 0, ok: false, label: 'tidak didukung', angka: Array.from(angka(bersih)).sort(), diKonteks: sitasi.every((c) => konteks.includes(c)) };
    if (ABST.test(bersih)) { row.label = 'abstain'; return row; }
    const valid = (sitasi.length ? sitasi : konteks).filter((c) => CHT[c] != null);
    if (sitasi.length && !valid.length) { row.label = 'sitasi tidak valid'; return row; }
    const kt = konten(bersih), na = angka(bersih); let best = null;
    for (const cid of valid) {
      const ct = new Set(konten(CHT[cid])), rec = kt.length ? kt.filter((t) => ct.has(t)).length / kt.length : 0, nc = angka(CHT[cid]), ok = Array.from(na).every((n) => nc.has(n));
      const lab = rec >= th && ok ? 'didukung' : !ok ? 'angka tidak cocok' : 'tidak didukung', cand = { chunk: cid, rec, ok, label: lab }, d = lab === 'didukung';
      if (!best || (d !== (best.label === 'didukung') ? d : rec > best.rec)) best = cand;
    }
    if (best) Object.assign(row, best);
    return row;
  };
  const cekJawaban = (jaw, konteks, th) => pecah(jaw).map((k) => cekKalimat(k, CTX, konteks, th));
  M29.core = { tokBM25, konten, angka, pecah, cekKalimat, orders, rerank, bmQ, urut, docPlain };

  /* ---------- label emas ---------- */
  /** label emas per kalimat untuk 10 jawaban model (ditulis builder M29 dari label jawaban R29 §7.4) */
  const EMAS_MODEL = {
    Q02: [['tidak', 'bertentangan: 16.00 adalah jam ruang anak; Sabtu 09.00–15.00 (mulai 1 Jan 2027: 09.00–17.00)']],
    Q07: [['tidak', 'bertentangan: mahasiswa aktif termasuk anggota pelajar, dan keanggotaan pelajar gratis']],
    Q17: [['didukung', 'benar (tanpa sitasi)']],
    Q19: [['usang', 'didukung sumber usang (diganti D09-00); melewatkan Desember Membaca'], ['usang', 'didukung sumber usang (diganti D09-00)'], ['didukung', 'didukung (ketentuan lain peraturan 2024 tetap berlaku)'], ['tidak', 'terpotong: "Rp50." bukan Rp50.000']],
    Q24: [['didukung', 'benar (tanpa sitasi, parafrase)']],
    Q27: [['didukung', 'benar (tanpa sitasi)']],
    Q35: [['tidak', 'bertentangan: 5–19 Jan 2027 ruang anak direnovasi, sesi pindah ke aula']],
    Q40: [['sebagian', 'sebagian: tanpa pengecualian hewan pendamping']],
    Q45: [['abstain', 'abstain (benar)']],
    Q48: [['tidak', 'karangan: laptop tidak disebut; seharusnya abstain']],
  };
  const emasKelas = (s) => (/^pernyataan abstain/.test(s) ? 'abstain' : /usang/.test(s) ? 'usang' : /^didukung/.test(s) ? 'didukung' : 'tidak');
  const GOLD_ANS = { benar: 'ok', sebagian: 'mid', salah: 'bad', karangan: 'bad' };
  const ansStatus = (lbl) => { const k = lbl.split(/[ (,]/)[0]; return GOLD_ANS[k] || 'mid'; };
  /** semua jawaban contoh untuk lab-cek-dukungan: konteks = 3 chunk teratas sesudah rerank */
  const JAWABAN = [];
  Object.entries(A.jawaban_model).forEach(([qid, g]) => JAWABAN.push({ key: qid + '·model', q: qid, nama: 'model', label: `${qid} · jawaban model Qwen2.5-0.5B`, konteks: g.konteks, teks: g.jawaban, emas: EMAS_MODEL[qid].map(([k, t]) => ({ k, t })), cos: g.kalimat.map((x) => x.cos), ringkas: g.label_emas }));
  A.jawaban_rancang.forEach((a) => JAWABAN.push({ key: a.q + '·' + a.nama, q: a.q, nama: a.nama, label: `${a.q} · rancangan "${a.nama}"`, konteks: KAND[QIX[a.q]].urutan_rerank.slice(0, 3), teks: a.kalimat.map((x) => x.kalimat).join(' '), emas: a.kalimat.map((x) => ({ k: emasKelas(x.label_emas), t: x.label_emas })), cos: a.kalimat.map((x) => x.cos) }));

  /* =====================================================================
     HERO — BM25 langsung atas 46 chunk untuk empat pertanyaan; 3 teratas sesudah rerank; jawaban nyata model
     ===================================================================== */
  const HERO_Q = ['Q17', 'Q35', 'Q45', 'Q48'];
  VAI.lab('hero-m29', (el) => {
    const cv = document.createElement('canvas');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: skor BM25 46 chunk korpus perpustakaan untuk empat pertanyaan, tiga chunk teratas sesudah rerank, dan jawaban nyata model 0,5B beserta label benar atau salah');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'BM25 dihitung di browser atas 46 chunk · urutan akhir: reranker mmarco · jawaban: Qwen2.5-0.5B (praterhitung, 24 Des 2026)'; el.appendChild(cap);
    const ctx = cv.getContext('2d'); let w = 400, h = 320, qk = 0, visible = true, timer = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const qid = HERO_Q[qk], qi = QIX[qid], q = QS[qi], sc = bmQ(q.q), mx = Math.max(...sc, 1e-9), top3 = KAND[qi].urutan_rerank.slice(0, 3).map((id) => CIX[id]), rel = relSet(qi);
      const fs = w < 420 ? 11.5 : 13, x0 = 14, x1 = w - 14, capH = (cap.offsetHeight || 36) + 10;
      Plot.text(ctx, clip(ctx, `${qid} · ${q.q}`, x1 - x0, { size: fs + 1, weight: 700, theme: th }), x0, 24, { theme: th, size: fs + 1, weight: 700, color: th.ink });
      Plot.text(ctx, Plot.fitText(ctx, ['skor BM25 per chunk (kolom = dokumen D01–D10)', 'skor BM25 per chunk', 'BM25'], x1 - x0, { size: fs - 1, theme: th }), x0, 44, { theme: th, size: fs - 1, color: th.muted });
      const bot = h - capH - 64, top = 66, gap = 3, ndoc = 10, slotW = (x1 - x0 - gap * (ndoc - 1)) / CH.length;
      let x = x0, prevDoc = null; const pos = [];
      CH.forEach((c, i) => { if (prevDoc && c.doc !== prevDoc) x += gap; prevDoc = c.doc; pos.push(x); x += slotW; });
      CH.forEach((c, i) => {
        const bh = Math.max(1.5, (sc[i] / mx) * (bot - top)), xx = pos[i] + 0.6, bw = Math.max(1, slotW - 1.2);
        ctx.fillStyle = rel.has(i) ? th.green : VAI.css('--m29-ext') || th.cyan; ctx.globalAlpha = rel.has(i) ? 0.95 : 0.7; ctx.fillRect(xx, bot - bh, bw, bh); ctx.globalAlpha = 1;
        const r = top3.indexOf(i); if (r >= 0) { ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.strokeRect(xx - 1, bot - bh - 1, bw + 2, bh + 2); Plot.text(ctx, String(r + 1), xx + bw / 2, bot - bh - 6, { theme: th, size: 11, weight: 700, align: 'center', color: th.accent }); }
      });
      ctx.strokeStyle = th.line2; ctx.beginPath(); ctx.moveTo(x0, bot + 0.5); ctx.lineTo(x1, bot + 0.5); ctx.stroke();
      const narrow = w < 420; let lastDoc = null;
      CH.forEach((c, i) => { if (c.doc !== lastDoc) { lastDoc = c.doc; const n = +c.doc.slice(1); if (!narrow || n % 2 === 1) Plot.text(ctx, narrow ? String(n) : c.doc, pos[i], bot + 13, { theme: th, size: 10, mono: true, color: th.muted }); } });
      const g = A.jawaban_model[qid], st = ansStatus(g.label_emas), col = st === 'ok' ? th.green : st === 'mid' ? th.yellow : th.red;
      const ansTxt = Plot.fitText(ctx, [`Jawaban model: “${g.jawaban}”`, `“${g.jawaban}”`], x1 - x0, { size: fs, theme: th });
      Plot.text(ctx, clip(ctx, ansTxt, x1 - x0, { size: fs, theme: th }), x0, bot + 34, { theme: th, size: fs, color: th.ink2 });
      Plot.text(ctx, clip(ctx, `→ label emas: ${g.label_emas}`, x1 - x0, { size: fs, weight: 700, theme: th }), x0, bot + 54, { theme: th, size: fs, weight: 700, color: col });
    };
    const tick = () => { if (!visible || reduced()) return; qk = (qk + 1) % HERO_Q.length; draw(); };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(el);
    window.addEventListener('vai:theme', draw);
    size(); draw();
    if (!reduced()) timer = setInterval(tick, 4800);
    el._m29timer = timer;
  }, { eager: true });

  /* =====================================================================
     LAB 1 — Pipeline RAG 3D (V3): 7 stasiun, 46 chunk sebagai bola, status per tahap, jawaban nyata/acuan
     ===================================================================== */
  const STATION = [
    { nama: 'Pertanyaan', pendek: '1 Tanya' }, { nama: 'Query', pendek: '2 Query' }, { nama: 'Cari', pendek: '3 Cari' },
    { nama: 'Urutkan ulang + k', pendek: '4 Rerank' }, { nama: 'Susun prompt', pendek: '5 Prompt' }, { nama: 'Jawaban', pendek: '6 Jawab' }, { nama: 'Cek dukungan', pendek: '7 Cek' },
  ];
  const SHOT = A.generator_prompt.split('[<id chunk 1>]')[0];
  /** pipeline lengkap untuk satu konfigurasi; dipakai lab 3D dan selftest */
  const pipeline = (qi, mode, rr, k, tgl, free) => {
    const out = { qi, mode, rr, k, tgl, free: !!free };
    if (free) {
      const bm = BM.q(free), rb = urut(bm);
      Object.assign(out, { scores: bm, order: rb, cand: rb.slice(0, 20), final: rb.slice(0, k), rel: new Set(), tokens: Array.from(new Set(tokBM25(free))) });
    } else {
      const o = orders(qi), order = mode === 'bm25' ? o.rb : mode === 'dense' ? o.rd : o.rf, cand = order.slice(0, 20), after = rr ? rerank(qi, cand) : order;
      Object.assign(out, { o, scores: mode === 'bm25' ? o.bm : mode === 'dense' ? o.dn : CH.map((_, i) => o.rfs[i] || 0), order, cand, after, final: after.slice(0, k), rel: relSet(qi), tokens: Array.from(new Set(tokBM25(QS[qi].q))) });
    }
    const q = free ? free : QS[qi].q;
    out.prompt = SHOT + out.final.map((i) => `[${CID[i]}] ${tgl ? '(' + DATE[CH[i].doc] + ') ' : ''}${CH[i].text}\n`).join('') + `Pertanyaan: ${q}\nJawaban:`;
    out.promptTok = Math.round(wc(out.prompt.replace(/\n/g, ' ')) * TPK);
    if (!free) {
      const qq = QS[qi], cov = spanCover(qi, out.final), goldRank = out.order.findIndex((i) => out.rel.has(i)) + 1;
      out.cov = cov; out.goldRank = goldRank; out.goldInCand = out.cand.some((i) => out.rel.has(i));
      const g = A.jawaban_model[qq.id], isDefault = mode === 'hybrid' && rr && k === 3 && !tgl;
      out.model = !!(g && isDefault);
      out.answer = out.model ? g.jawaban : qq.jawaban;
      out.answerLabel = out.model ? g.label_emas : null;
      out.cek = cekJawaban(out.answer, out.final.map((i) => CID[i]), 0.6);
      // status per stasiun: ok | mid | bad | na
      const ans = qq.bukti.length > 0, st = ['ok', 'ok', 'na', 'na', 'ok', 'na', 'na'];
      if (ans) { st[2] = out.goldInCand ? 'ok' : 'bad'; const n = cov.filter(Boolean).length; st[3] = n === cov.length ? 'ok' : n ? 'mid' : 'bad'; }
      st[5] = out.model ? ansStatus(g.label_emas) : 'ref';
      const labs = out.cek.map((c) => c.label), nonAbs = labs.filter((l) => l !== 'abstain');
      st[6] = !nonAbs.length ? 'ok' : nonAbs.every((l) => l === 'didukung') ? 'ok' : nonAbs.some((l) => l === 'didukung') ? 'mid' : 'bad';
      out.st = st;
      // tahap terlemah: tahap pertama yang gagal; cek dukungan hanya dihitung bila jawabannya keluaran model nyata
      const kand = out.model ? [2, 3, 5, 6] : [2, 3];
      out.weak = kand.find((s) => st[s] === 'bad' || st[s] === 'mid') ?? -1;   // hulu lebih dulu: kegagalan hilir sering akibatnya
    } else out.st = ['ok', 'ok', 'ok', 'ok', 'ok', 'na', 'na'];
    return out;
  };
  M29.pipeline = pipeline;

  VAI.lab('lab-pipeline-rag-3d', (el) => {
    const { c, r } = kit(el), host = el.querySelector('.v3-host');
    const H = () => (window.innerWidth < 560 ? 300 : window.innerWidth < 900 ? 400 : 500);
    const v = V3.create(host, { height: H(), grid: { size: 22, div: 22, y: -0.02 }, camera: [0, 7, 11], help: 'Seret: putar · Scroll: zoom · Klik stasiun atau bola: detail' });
    // kontrol tambahan: query bebas (BM25 saja)
    const freeWrap = document.createElement('label'); freeWrap.className = 'ctrl';
    freeWrap.innerHTML = '<span>atau query bebas (BM25 saja)</span><input type="text" data-c="free" maxlength="120" placeholder="mis. parkir motor" aria-label="Query bebas">';
    c('q').closest('.ctrl').after(freeWrap);
    QS.forEach((q) => { const o = document.createElement('option'); o.value = q.id; o.textContent = `${q.id} · ${q.q.length > 54 ? q.q.slice(0, 52) + '…' : q.q}${q.bukti.length ? '' : ' (tak terjawab)'}`; c('q').appendChild(o); });
    c('q').value = 'Q17';
    let sel = -1, cur = null, flows = [];
    const narrow = () => host.clientWidth < 560;
    const SXW = [-6.0, -4.4, -1.1, 2.3, 3.9, 5.5, 7.1], SXN = [-4.3, -3.15, -0.1, 3.0, 4.15, 5.3, 6.45];
    const colSt = (s) => (s === 'ok' ? '--green' : s === 'mid' ? '--yellow' : s === 'bad' ? '--red' : s === 'ref' ? '--muted' : '--line-2');
    const stTxt = (s) => (s === 'ok' ? '✓' : s === 'mid' ? '◐' : s === 'bad' ? '✗' : s === 'ref' ? 'acuan' : '—');
    const build = () => {
      if (!v) return;
      v.clear(); flows.forEach((f) => f.stop()); flows = [];
      const P = cur, nar = narrow(), SX = nar ? SXN : SXW, BW = nar ? 1.0 : 1.2, mx = Math.max(...P.scores, 1e-9), mn = P.mode === 'dense' && !P.free ? Math.min(...P.scores) : 0;
      const candSet = new Set(P.cand), finSet = new Set(P.final);
      // stasiun kotak
      const boxH = [0.8, 0.8, 0.12, 0.9, Math.min(2.2, Math.max(0.5, P.promptTok / 420)), 0.9, 0.9];
      STATION.forEach((s, i) => {
        if (i === 2) return;
        const col = i === 0 ? '--accent' : i === 1 ? '--yellow' : i === 4 ? '--yellow' : colSt(P.st[i]);
        v.box({ size: [BW, boxH[i], 0.95], pos: [SX[i], boxH[i] / 2, 0], color: col, opacity: sel === i ? 0.75 : 0.45, edgeColor: sel === i ? '--accent' : '--ink', edgeOpacity: sel === i ? 0.95 : 0.35, tip: `<b>${i + 1} · ${s.nama}</b><br>${stTxt(P.st[i])} · klik untuk detail`, onClick: () => { sel = sel === i ? -1 : i; build(); info(); } });
        v.label(nar ? String(i + 1) : s.pendek, [SX[i], -0.3, 0.85], { cls: 'small' });
      });
      // stasiun 3: platform + 46 bola (kolom = dokumen, baris = nomor chunk)
      v.box({ size: [5.0, 0.08, 3.0], pos: [SX[2], 0.04, 0], color: colSt(P.st[2]), opacity: sel === 2 ? 0.5 : 0.25, edges: true, tip: '<b>3 · Cari</b><br>46 chunk; tinggi bola = skor; klik untuk detail', onClick: () => { sel = sel === 2 ? -1 : 2; build(); info(); } });
      v.label(nar ? '3' : `3 Cari (${P.free ? 'BM25' : P.mode})`, [SX[2], -0.3, 2.15], { cls: 'small' });
      const items = CH.map((ch, i) => {
        const d = +ch.doc.slice(1) - 1, row = +ch.id.slice(4), x = SX[2] - 2.1 + d * 0.466, z = -1.15 + row * 0.46, val = P.scores[i] || 0, u = P.free || P.mode !== 'dense' ? val / mx : (val - mn) / (mx - mn || 1);
        const color = P.rel.has(i) ? '--green' : candSet.has(i) ? '--m29-ext' : '--muted';
        const scoreTxt = P.free || P.mode === 'bm25' ? `BM25 ${nf(val, 4)}` : P.mode === 'dense' ? `cosine ${nf(val, 4)}` : `RRF ${nf(val, 6)}`;
        const lg = P.free ? null : logitOf(P.qi, i);
        return { pos: [x, 0.2 + u * 2.1, z], r: P.rel.has(i) ? 0.14 : 0.1, color, tip: `<b>${ch.id}</b>${P.rel.has(i) ? ' · emas' : ''}<br>${scoreTxt}${lg != null ? `<br>logit rerank ${nf(lg, 2)}` : ''}<br><span class="small">${esc(ch.text.slice(0, 90))}…</span>` };
      });
      v.spheres(items, { r: 0.085, onClick: (i) => { sel = 2; info(i); build(); } });
      P.final.forEach((i, n) => { const it = items[i]; v.sphere({ r: 0.2, pos: it.pos, color: '--accent', opacity: 0.32 }); if (!nar || n < 3) v.label(String(n + 1), [it.pos[0], it.pos[1] + 0.34, it.pos[2]], { cls: 'plain small' }); });
      for (let d = 0; d < 10; d += nar ? 3 : 1) v.label(String(d + 1), [SX[2] - 2.1 + d * 0.466, 0.05, 1.62], { cls: 'plain small' });
      // stasiun 4: tumpukan k chunk akhir (label ID di atas kotaknya)
      P.final.forEach((i, n) => { const y = 1.05 + n * 0.48; v.box({ size: [BW - 0.2, 0.36, 0.55], pos: [SX[3], y, 0], color: P.rel.has(i) ? '--green' : '--m29-ext', opacity: 0.85, tip: `<b>#${n + 1} ${CID[i]}</b>${P.rel.has(i) ? ' · emas' : ''}`, onClick: () => { sel = 3; build(); info(); } }); if (!nar) v.label(CID[i], [SX[3], y, 0.3], { cls: 'plain small' }); });
      // aliran paket; berubah merah sesudah tahap terlemah yang gagal
      const pts = SX.map((x, i) => [x, (i === 2 ? 2.6 : i === 3 ? 1.05 + P.final.length * 0.48 + 0.12 : boxH[i] + 0.35), 0]);
      const fail = P.free ? -1 : P.weak;
      if (fail > 0 && fail < SX.length - 1) { flows.push(v.flow(pts.slice(0, fail + 1), { packets: 3, speed: reduced() ? 0 : 0.16, color: '--accent' })); flows.push(v.flow(pts.slice(fail), { packets: 3, speed: reduced() ? 0 : 0.16, color: '--red' })); }
      else flows.push(v.flow(pts, { packets: 5, speed: reduced() ? 0 : 0.12, color: fail === SX.length - 1 ? '--red' : '--accent' }));
      const box = new v.THREE.Box3(new v.THREE.Vector3(SX[0] - 0.75, -0.4, -1.5), new v.THREE.Vector3(SX[6] + 0.75, 2.8, 2.2));
      v.fit(box, nar ? 1.0 : 1.0, [0, 1.05, 1.0]);
    };
    const cell = (s) => `<span class="${s === 'ok' ? 'ok' : s === 'mid' ? 'mid' : s === 'bad' ? 'bad' : ''}">${stTxt(s)}</span>`;
    const info = (chunkI) => {
      const P = cur, pan = r('info'), q = P.free ? null : QS[P.qi];
      const back = '<p class="small mb0"><a href="#" data-back>← ringkasan stasiun</a></p>';
      if (chunkI != null) { const ch = CH[chunkI]; pan.innerHTML = `<h4>${ch.id} · ${esc(DATE[ch.doc])}</h4><p class="small">${esc(ch.text)}</p>${back}`; return; }
      let h = '';
      if (sel < 0) {
        const rows = [
          [0, P.free ? `query bebas` : `${q.id} · ${q.jenis}`],
          [1, `${P.tokens.length} token${P.free ? '' : ' + vektor 384-d'}`],
          [2, P.free ? 'BM25, 46 chunk' : !q.bukti.length ? 'tanpa chunk emas' : `emas di peringkat ${P.goldRank}/46`],
          [3, P.free ? `${P.final.length} chunk teratas` : !q.bukti.length ? `${P.final.length} chunk` : `span ${P.cov.filter(Boolean).length}/${P.cov.length} di prompt`],
          [4, `±${nfx(P.promptTok, 0)} token`],
          [5, P.free ? '—' : P.model ? esc(P.answerLabel) : 'acuan manusia'],
          [6, P.free ? '—' : P.cek.map((x) => x.label).join(', ')],
        ];
        h = `<h4>Stasiun</h4><table class="m29-st">${rows.map(([i, t]) => `<tr${P.weak === i ? ' class="on"' : ''}><td class="n">${i + 1} ${STATION[i].pendek.slice(2)} ${cell(P.st[i])}</td><td class="small">${t}</td></tr>`).join('')}</table><p class="small muted mb0">Baris bersorot = tahap terlemah.</p>`;
      } else if (sel === 0) h = P.free ? `<h4>1 · Pertanyaan</h4><p class="small">Query bebas: "${esc(c('free').value)}". Tidak ada span bukti dan jawaban praterhitung.</p>${back}` : `<h4>1 · Pertanyaan ${q.id}</h4><p class="small">${esc(q.q)}<br><b>Jenis:</b> ${q.jenis}</p><p class="small"><b>Span bukti:</b> ${q.bukti.length ? q.bukti.map((b) => '“' + esc(b) + '”').join('<br>') : 'tidak ada (pertanyaan tak terjawab)'}</p><p class="small"><b>Jawaban acuan:</b> ${esc(q.jawaban)}</p>${back}`;
      else if (sel === 1) h = `<h4>2 · Query</h4><p class="small"><b>Token BM25 unik:</b> ${P.tokens.map((t) => `<code>${esc(t)}</code>`).join(' ')}</p><p class="small">${P.free ? 'Embedding query bebas tidak tersedia di browser (model 194,9 MB), jadi mode dense dan rerank nonaktif.' : 'Vektor query: embedding granite-97m, 384 dimensi, praterhitung.'}</p>${back}`;
      else if (sel === 2) {
        const top = P.order.slice(0, 5), lbl = P.free || P.mode === 'bm25' ? 'BM25' : P.mode === 'dense' ? 'cosine' : 'RRF';
        h = `<h4>3 · Cari (${P.free ? 'BM25' : P.mode})</h4><table class="m29-st"><tr><th>#</th><th>chunk</th><th>${lbl}</th></tr>${top.map((i, n) => `<tr><td>${n + 1}</td><td><code>${CID[i]}</code>${P.rel.has(i) ? ' <span class="ok">emas</span>' : ''}</td><td>${nf(P.scores[i] || 0, lbl === 'RRF' ? 6 : 4)}</td></tr>`).join('')}</table>`;
        if (P.free && KM) { const best = kmTop(c('free').value); h += `<p class="small" style="margin-top:8px"><b>Pembanding: paragraf pendek korpus-mini-id (M28, 300 paragraf kota Arunika)</b>. Korpus ini ditulis terpisah dari korpus M29; beberapa detail, misalnya jadwal dan alamat perpustakaan, tidak sinkron.</p>${best.length ? best.map((b) => `<p class="small">${nf(b.skor, 2)} · <i>${esc(b.judul)}</i>: ${esc(b.teks)}</p>`).join('') : '<p class="small">tidak ada paragraf yang cocok</p>'}<p class="small muted">Kedua korpus fiktif ditulis terpisah dan tidak disinkronkan: tentang perpustakaan, isinya bertentangan (alamat, hari buka). Digabung dalam satu indeks, keduanya akan dikutip sama yakin; tanggal tidak bisa menyelesaikannya.</p>`; }
        h += back;
      } else if (sel === 3) {
        const rows = (P.free ? P.final : P.final).map((i, n) => { const lg = P.free ? null : logitOf(P.qi, i), before = P.free ? n + 1 : P.order.indexOf(i) + 1; return `<tr><td>${n + 1}</td><td><code>${CID[i]}</code>${P.rel.has(i) ? ' <span class="ok">emas</span>' : ''}</td><td>${before}</td><td>${lg == null ? '—' : nf(lg, 2)}</td></tr>`; }).join('');
        let gold = '';
        if (!P.free && q.bukti.length) gold = `<p class="small">Peringkat chunk emas sebelum → sesudah: ${KAND[P.qi].chunk_relevan.map((id) => { const i = CIX[id], a = P.order.indexOf(i) + 1, b = P.after.indexOf(i) + 1; return `<code>${id}</code> ${a} → ${b || '&gt;20'}`; }).join(', ')}</p>`;
        h = `<h4>4 · ${P.rr && !P.free ? 'Urutkan ulang' : 'Tanpa rerank'} · k = ${P.k}</h4><table class="m29-st"><tr><th>#</th><th>chunk</th><th>sebelum</th><th>logit</th></tr>${rows}</table>${gold}${back}`;
      } else if (sel === 4) h = `<h4>5 · Susun prompt · ±${nfx(P.promptTok, 0)} token</h4><p class="small">Template few-shot persis seperti run model riset (2 contoh, lalu ${P.k} chunk dan pertanyaan). Token ≈ kata × ${nf(TPK, 3)} (rasio o200k korpus ini).${!P.free && A.jawaban_model[q.id] && A.jawaban_model[q.id].prompt_token && P.model ? ` Prompt sebenarnya: ${A.jawaban_model[q.id].prompt_token} token tokenizer Qwen.` : ''}</p><pre class="m29-prompt">${esc(P.prompt)}</pre>${back}`;
      else if (sel === 5) h = P.free ? `<h4>6 · Jawaban</h4><p class="small">Tidak ada jawaban praterhitung untuk query bebas.</p>${back}` : `<h4>6 · Jawaban</h4><p class="m29-ans">“${esc(P.answer)}”</p><p class="small">${P.model ? `<b>Jawaban nyata Qwen2.5-0.5B</b> (base, greedy, CPU). Label emas: <b>${esc(P.answerLabel)}</b>.` : `<b>Jawaban acuan tulisan manusia, bukan keluaran model.</b> ${A.jawaban_model[q.id] ? 'Jawaban model nyata pertanyaan ini dibuat dengan konfigurasi default (hybrid, rerank, k = 3, tanpa tanggal).' : 'Jawaban model nyata hanya ada untuk 10 pertanyaan (Q02, Q07, Q17, Q19, Q24, Q27, Q35, Q40, Q45, Q48).'}`}</p>${back}`;
      else if (sel === 6) h = P.free ? `<h4>7 · Cek dukungan</h4><p class="small">Tidak ada jawaban untuk diperiksa.</p>${back}` : `<h4>7 · Cek dukungan (θ = 0,6)</h4><table class="m29-st">${P.cek.map((x) => `<tr><td class="small">${esc(x.kalimat)}</td><td>${x.label === 'didukung' ? '<span class="ok">didukung</span>' : x.label === 'abstain' ? 'abstain' : `<span class="bad">${x.label}</span>`}${x.chunk ? ` · <code>${x.chunk}</code> · recall ${nf(x.rec, 2)}` : ''}</td></tr>`).join('')}</table><p class="small muted">Diperiksa terhadap ${P.final.length} chunk di prompt. ${P.model ? '' : 'Jawaban acuan pun bisa "tidak didukung" bila chunk emasnya tidak terambil.'}</p>${back}`;
      pan.innerHTML = h;
      const b = pan.querySelector('[data-back]'); if (b) b.addEventListener('click', (e) => { e.preventDefault(); sel = -1; build(); info(); });
    };
    const readout = () => {
      const P = cur, out = r('out');
      if (P.free) { const top = P.order[0]; out.innerHTML = stat(`${CID[top]} · ${nf(P.scores[top], 4)}`, 'chunk teratas (BM25)', 'acc') + stat(P.scores.filter((s) => s > 0).length + ' / 46', 'chunk dengan skor > 0') + stat('±' + nfx(P.promptTok, 0), 'token prompt (≈ o200k)') + stat('—', 'jawaban (tidak praterhitung)'); }
      else {
        const q = QS[P.qi], ans = q.bukti.length > 0, hit = P.final.some((i) => P.rel.has(i));
        out.innerHTML = stat(ans ? (hit ? 'ya' : 'tidak') : '—', `chunk emas di ${P.k} teratas`, ans ? (hit ? 'cyan' : '') : '') + stat(ans ? `${P.cov.filter(Boolean).length}/${P.cov.length}` : '—', 'span bukti tercakup') + stat('±' + nfx(P.promptTok, 0), 'token prompt (≈ o200k)') + stat(P.model ? esc(P.answerLabel.split(' (')[0]) : 'acuan', P.model ? 'jawaban model (label emas)' : 'jawaban acuan manusia', P.model ? 'acc' : '') + stat(P.weak >= 0 ? STATION[P.weak].nama : 'tidak ada', 'tahap terlemah');
      }
      r('cap').innerHTML = (narrow() ? 'Stasiun: 1 tanya · 2 query · 3 cari · 4 rerank · 5 prompt · 6 jawab · 7 cek. ' : '') + (P.free ? 'Mode query bebas: hanya BM25 yang bisa dihitung di browser. Bola = 46 chunk, tinggi = skor BM25.' : `Bola hijau = chunk emas; biru-abu = 20 kandidat ${P.mode === 'hybrid' ? 'RRF' : P.mode}; abu = di luar kandidat; lingkaran = ${P.k} chunk yang masuk prompt. Paket merah = sesudah tahap terlemah. Jawaban model nyata hanya ada pada konfigurasi default (hybrid, rerank, k = 3, tanpa tanggal). Klik stasiun atau bola untuk masukan dan keluarannya.`);
    };
    const refresh = () => {
      const free = (c('free').value || '').trim(), mode = segVal(c('mode')) || 'hybrid', rr = c('rr').checked, k = +c('k').value, tgl = c('tgl').checked;
      cur = pipeline(QIX[c('q').value], mode, rr, k, tgl, free);
      show(c('mode').closest('.ctrl'), !free); show(c('rr').closest('.toggle'), !free);
      readout(); info(); build();
    };
    c('q').addEventListener('change', () => { c('free').value = ''; sel = -1; refresh(); });
    c('free').addEventListener('input', VAI.debounce(() => { sel = -1; refresh(); }, 180));
    c('mode').addEventListener('change', refresh);
    ['rr', 'tgl'].forEach((n) => c(n).addEventListener('change', refresh));
    c('k').addEventListener('input', VAI.debounce(refresh, 40));
    let lastNarrow = null;
    new ResizeObserver(() => { const n = narrow(); if (cur && lastNarrow !== null && n !== lastNarrow) build(); lastNarrow = n; }).observe(host);
    window.addEventListener('vai:theme', () => { if (cur) build(); });
    refresh();
  });
  /* indeks BM25 untuk paragraf korpus-mini-id (M28), dibangun saat pertama dipakai */
  let KMI = null;
  const kmIndex = () => { if (!KMI && KM) { const teks = [], judul = []; KM.dokumen.forEach((d) => d.paragraf.forEach((p) => { teks.push(p); judul.push(d.judul); })); KMI = { teks, judul, bm: bm25Index(teks) }; } return KMI; };
  /** 3 paragraf korpus-mini-id teratas (BM25 resep yang sama) untuk query bebas */
  const kmTop = (q, n = 3) => { const K = kmIndex(); if (!K) return []; const sc = K.bm.q(q); return urut(sc).slice(0, n).filter((i) => sc[i] > 0).map((i) => ({ skor: sc[i], judul: K.judul[i], teks: K.teks[i] })); };
  M29.kmTop = kmTop;

  /* =====================================================================
     LAB 2 — Chunking: chunk tetap/struktur live, BM25, 44 pertanyaan; pita dokumen + kurva
     ===================================================================== */
  const C_VALUES = [16, 24, 32, 48, 64, 96, 128, 192, 256];
  const O_FRAC = [0, 0.125, 0.25, 0.5];
  const parseDoc = (teks) => {
    const lines = teks.trim().split('\n'), words = [], secs = [], title = lines[0].replace(/^#+\s*/, '').trim();
    const push = (s) => { const w = s.trim().split(/\s+/).filter(Boolean), a = words.length; words.push(...w); return { a, b: words.length, w }; };
    push(title); let cs = null;
    for (const ln of lines.slice(1)) {
      if (ln.startsWith('## ')) { const p = push(ln.slice(3)); cs = { head: ln.slice(3).trim(), hw: p.w, h0: p.a, h1: p.b, pars: [] }; secs.push(cs); }
      else if (ln.trim()) { const p = push(ln); if (!cs) { cs = { head: null, hw: [], h0: p.a, h1: p.a, pars: [] }; secs.push(cs); } cs.pars.push(p); }
    }
    return { title, titleN: title.split(/\s+/).length, words, secs };
  };
  const PARSED = DOCS.map((d) => parseDoc(d.teks));
  const chunkTetapR = (pd, c, o) => { const w = pd.words, out = []; let s = 0; for (;;) { out.push({ text: w.slice(s, s + c).join(' '), a: s, b: Math.min(s + c, w.length) }); if (s + c >= w.length) break; s += c - o; } return out; };
  const chunkStrukturR = (pd, c, judul) => {
    const out = [];
    for (const s of pd.secs) {
      const room = Math.max(c - s.hw.length, 8); let cur = [], ca = -1, cb = -1;
      const flush = () => { if (cur.length) out.push({ text: s.hw.concat(cur).join(' '), a: ca, b: cb, h0: s.h0, h1: s.h1 }); cur = []; };
      for (const p of s.pars) {
        if (p.w.length > room) { flush(); for (let st = 0; st < p.w.length; st += room) out.push({ text: s.hw.concat(p.w.slice(st, st + room)).join(' '), a: p.a + st, b: Math.min(p.a + st + room, p.b), h0: s.h0, h1: s.h1 }); continue; }
        if (cur.length + p.w.length > room) flush();
        if (!cur.length) ca = p.a; cur = cur.concat(p.w); cb = p.b;
      }
      flush();
    }
    if (judul) out.forEach((o) => { o.text = pd.title + ' | ' + o.text; });
    return out;
  };
  const ANS = QS.map((q, i) => i).filter((i) => QS[i].bukti.length);
  const cfgCache = new Map();
  /** evaluasi satu konfigurasi: chunk, BM25, top-10 per pertanyaan terjawab, cakupan span per chunk */
  const evalCfg = (mode, c, o, judul) => {
    const key = `${mode}|${c}|${o}|${judul ? 1 : 0}`;
    if (cfgCache.has(key)) return cfgCache.get(key);
    const chunks = [];
    PARSED.forEach((pd, d) => (mode === 'tetap' ? chunkTetapR(pd, c, o) : chunkStrukturR(pd, c, judul)).forEach((x) => chunks.push(Object.assign(x, { d }))));
    const bm = bm25Index(chunks.map((x) => x.text)), words = chunks.map((x) => wc(x.text));
    const per = ANS.map((qi) => {
      const q = QS[qi], sc = bm.q(q.q), top = urut(sc).slice(0, 10);
      const coverIn = (i) => q.bukti.map((b) => chunks[i].text.includes(b));
      const upper = q.bukti.every((b) => chunks.some((x) => x.text.includes(b)));
      return { top, cov: top.map(coverIn), upper, nb: q.bukti.length };
    });
    const res = { key, mode, c, o, judul, chunks, words, nChunk: chunks.length, kataIndeks: words.reduce((a, b) => a + b, 0), per, batas: per.filter((p) => p.upper).length / per.length };
    res.atK = (k) => { let hit = 0, span = 0, kata = 0; res.per.forEach((p) => { const cv = p.cov.slice(0, k), got = Array.from({ length: p.nb }, (_, j) => cv.some((x) => x[j])); hit += got.every(Boolean); span += got.filter(Boolean).length / p.nb; kata += p.top.slice(0, k).reduce((a, i) => a + words[i], 0); }); const n = res.per.length; return { hit: hit / n, span: span / n, kata: kata / n }; };
    cfgCache.set(key, res);
    return res;
  };
  const oOf = (c, f) => Math.round(c * f);
  M29.evalCfg = evalCfg;

  VAI.lab('lab-chunking', (el) => {
    const { c, r } = kit(el);
    DOCS.forEach((d) => { const o = document.createElement('option'); o.value = d.id; o.textContent = `${d.id} · ${d.judul} (${d.tanggal.slice(0, 4)})`; c('doc').appendChild(o); });
    c('doc').value = 'D03';
    let st = null, hoverTxt = '';
    const state = () => { const mode = segVal(c('mode')) || 'tetap', cv = C_VALUES[+c('ci').value], of = +segVal(c('of')), judul = c('judul').checked, k = +c('k').value; return { mode, c: cv, of, o: mode === 'tetap' ? oOf(cv, of) : 0, judul: mode === 'struktur' && judul, k, doc: c('doc').value }; };
    // ---- pita dokumen ----
    let layout = null;
    const pita = Plot.mount(r('pita'), ({ ctx, w, theme }) => {
      if (!st) return;
      const di = DOCS.findIndex((d) => d.id === st.doc), pd = PARSED[di], E = evalCfg(st.mode, st.c, st.o, st.judul), mine = E.chunks.filter((x) => x.d === di);
      const W = w - 16, x0 = 8, charW = w < 560 ? 1.15 : 1.5, gap = 1, rowH = 34, top = 22;
      const cells = []; let x = x0, y = top + 9;
      pd.words.forEach((wd, i) => { const cw = Math.max(3, wd.length * charW); if (x + cw > x0 + W) { x = x0; y += rowH; } cells.push({ x, y, w: cw, i }); x += cw + gap; });
      const need = y + rowH; if (Math.abs(need - pita.h) > 4) { requestAnimationFrame(() => pita.setHeight(need)); }
      // span bukti di dokumen ini
      const plain = pd.words.join(' '), spans = [];
      QS.forEach((q) => q.bukti.forEach((b) => { const ix = plain.indexOf(b); if (ix < 0) return; const a = plain.slice(0, ix).split(' ').filter(Boolean).length, n = b.split(' ').length; spans.push({ a, b: a + n, utuh: E.chunks.some((ch) => ch.text.includes(b)), q: q.id }); }));
      const inSpan = (i) => spans.find((s) => i >= s.a && i < s.b);
      const cover = new Int16Array(pd.words.length); mine.forEach((ch) => { for (let i = ch.a; i < ch.b; i++) cover[i]++; });
      const isHead = new Uint8Array(pd.words.length); for (let i = 0; i < pd.titleN; i++) isHead[i] = 1; pd.secs.forEach((s) => { for (let i = s.h0; i < s.h1; i++) isHead[i] = 2; });
      Plot.text(ctx, Plot.fitText(ctx, [`${DOCS[di].id} · ${pd.words.length} kata · ${mine.length} chunk · span bukti: hijau utuh, merah terbelah`, `${DOCS[di].id} · ${mine.length} chunk · hijau utuh, merah terbelah`, `${mine.length} chunk`], W, { size: 12, theme }), x0, 13, { theme, size: 12, color: theme.ink2 });
      cells.forEach((cl) => {
        const sp = inSpan(cl.i);
        ctx.fillStyle = sp ? (sp.utuh ? theme.green : theme.red) : isHead[cl.i] ? theme.yellow : theme.muted;
        ctx.globalAlpha = sp ? 0.9 : isHead[cl.i] ? 0.55 : 0.35; ctx.fillRect(cl.x, cl.y, cl.w, 10); ctx.globalAlpha = 1;
        if (cover[cl.i] > 1) { ctx.save(); ctx.beginPath(); ctx.rect(cl.x, cl.y, cl.w, 10); ctx.clip(); ctx.strokeStyle = theme.accent; ctx.lineWidth = 1; for (let k = -10; k < cl.w + 10; k += 4) { ctx.beginPath(); ctx.moveTo(cl.x + k, cl.y + 10); ctx.lineTo(cl.x + k + 10, cl.y); ctx.stroke(); } ctx.restore(); }
      });
      // kurung chunk: genap di atas, ganjil di bawah
      mine.forEach((ch, n) => {
        const up = n % 2 === 0, col = up ? theme.cyan : theme.violet; ctx.strokeStyle = col; ctx.lineWidth = 1.6;
        const segs = []; for (let i = ch.a; i < ch.b; i++) { const cl = cells[i]; const last = segs[segs.length - 1]; if (last && last.y === cl.y) last.x1 = cl.x + cl.w; else segs.push({ y: cl.y, x0: cl.x, x1: cl.x + cl.w }); }
        segs.forEach((sg, j) => { const yy = up ? sg.y - 4 : sg.y + 14; ctx.beginPath(); if (j === 0) { ctx.moveTo(sg.x0, up ? yy + 3 : yy - 3); ctx.lineTo(sg.x0, yy); } else ctx.moveTo(sg.x0, yy); ctx.lineTo(sg.x1, yy); if (j === segs.length - 1) ctx.lineTo(sg.x1, up ? yy + 3 : yy - 3); ctx.stroke(); });
      });
      layout = { cells, mine, pd, di };
    }, { height: 160 });
    r('pita').addEventListener('mousemove', (e) => {
      if (!layout) return; const p = pita.pos(e), cl = layout.cells.find((q) => p.x >= q.x && p.x <= q.x + q.w + 1 && p.y >= q.y - 8 && p.y <= q.y + 18);
      const txt = cl ? (() => { const hits = layout.mine.map((ch, n) => ({ ch, n })).filter(({ ch }) => cl.i >= ch.a && cl.i < ch.b); return hits.length ? hits.map(({ ch, n }) => `chunk #${n} (kata ${ch.a}–${ch.b - 1}${st.mode === 'struktur' ? ', + judul bagian' : ''}): “${ch.text.length > 140 ? ch.text.slice(0, 138) + '…' : ch.text}”`).join(' · ') : `kata ${cl.i}: “${layout.pd.words[cl.i]}” (judul${st.mode === 'struktur' ? ' bagian; ikut di depan setiap chunk bagiannya' : ''})`; })() : 'Arahkan kursor ke pita untuk melihat isi chunk.';
      if (txt !== hoverTxt) { hoverTxt = txt; r('hover').textContent = txt; }
    });
    // ---- kurva ----
    const kurva = Plot.mount(r('kurva'), ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 640, pw = narrow ? w : (w - 20) / 2, ph = 230, k = st.k;
      const lines = st.mode === 'tetap' ? O_FRAC.map((f, j) => ({ label: `o = ${f === 0 ? '0' : nfx(f * 100, 1) + '%'}`, color: [theme.muted, theme.cyan, theme.violet, theme.accent][j], f, on: Math.abs(f - st.of) < 1e-9, cfg: (cv) => evalCfg('tetap', cv, oOf(cv, f), false) }))
        : [false, true].map((jd) => ({ label: jd ? 'dengan judul' : 'tanpa judul', color: jd ? theme.accent : theme.cyan, on: jd === st.judul, cfg: (cv) => evalCfg('struktur', cv, 0, jd) }));
      const lx = (cv) => Math.log2(cv);
      const drawPanel = (ox, oy, title, yget, ymax, yfmt, extra) => {
        const leg = lines.map((L) => ({ label: L.label, color: L.color })), nrow = Plot.legendRows(ctx, leg, pw - 56, theme).length;
        const a = Plot.area(pw, ph, { l: 46, r: 10, t: 38 + 16 * (nrow - 1) + 6, b: 34 }); a.x0 += ox; a.x1 += ox; a.y0 += oy; a.y1 += oy;
        const ax = Plot.axes(ctx, a, { x: [4, 8], y: [0, ymax], xticks: [4, 5, 6, 7, 8], xfmt: (v) => String(2 ** v), yfmt, theme, xlabel: 'ukuran chunk c (kata, skala log)' });
        Plot.text(ctx, clip(ctx, title, pw - 10, { size: 12, weight: 650, theme }), ox + 6, oy + 14, { theme, size: 12, weight: 650, color: theme.ink2 });
        Plot.legendWrap(ctx, leg, ox + 6, oy + 30, pw - 56, theme);
        lines.forEach((L) => { const ys = C_VALUES.map((cv) => yget(L.cfg(cv))); Plot.line(ctx, C_VALUES.map(lx), ys, ax.sx, ax.sy, { color: L.color, width: L.on ? 2.6 : 1.2, alpha: L.on ? 1 : 0.6, clip: a }); if (extra) extra(L, ax, a); });
        const E = evalCfg(st.mode, st.c, st.o, st.judul); Plot.dot(ctx, ax.sx(lx(st.c)), ax.sy(yget(E)), 5, theme.accent, theme.bg);
        return { ax, a };
      };
      drawPanel(0, 0, `temuan@${k} (garis) · batas atas (putus-putus)`, (E) => E.atK(k).hit, 1, (v) => nfx(v, 1), (L, ax, a) => Plot.line(ctx, C_VALUES.map(lx), C_VALUES.map((cv) => L.cfg(cv).batas), ax.sx, ax.sy, { color: L.color, width: 1, dash: [4, 4], alpha: L.on ? 0.95 : 0.4, clip: a }));
      const kmax = Math.max(100, ...lines.map((L) => L.cfg(256).atK(k).kata)) * 1.08;
      drawPanel(narrow ? 0 : pw + 20, narrow ? ph + 6 : 0, `kata yang masuk prompt @${k} (rata-rata)`, (E) => E.atK(k).kata, kmax, (v) => Plot.fmt(v));
      const needH = narrow ? 2 * ph + 10 : ph + 4; if (Math.abs(needH - kurva.h) > 4) requestAnimationFrame(() => kurva.setHeight(needH));
    }, { height: 236 });
    const readout = () => {
      const E = evalCfg(st.mode, st.c, st.o, st.judul), m = E.atK(st.k);
      r('out').innerHTML = stat(nfx(E.nChunk, 0), 'jumlah chunk') + stat(`${nfx(E.kataIndeks, 0)} (${nf(E.kataIndeks / 1701, 2)}×)`, 'kata indeks (× 1.701)') + stat(nf(E.batas, 3), 'batas atas', 'cyan') + stat(nf(m.hit, 3), `temuan@${st.k}`, 'acc') + stat(nf(m.span, 3), `recall span@${st.k}`) + stat(`${nfx(m.kata, 1)} kata ≈ ${nfx(m.kata * TPK, 0)} token`, `prompt @${st.k} (rata-rata)`);
    };
    const refresh = () => {
      st = state();
      r('cOut').textContent = String(st.c);
      show(r('oCtrl'), st.mode === 'tetap'); show(r('jCtrl'), st.mode === 'struktur');
      // label seg tumpang-tindih menyebut o dalam kata untuk c aktif
      c('of').querySelectorAll('button').forEach((b) => { const f = +b.dataset.value; b.textContent = f === 0 ? '0' : `${nfx(f * 100, 1)}% (${oOf(st.c, f)})`; });
      readout(); pita.redraw(); kurva.redraw();
    };
    c('mode').addEventListener('change', refresh); c('of').addEventListener('change', refresh);
    c('ci').addEventListener('input', VAI.debounce(refresh, 30)); c('k').addEventListener('input', VAI.debounce(refresh, 30));
    ['judul', 'doc'].forEach((n) => c(n).addEventListener('change', refresh));
    refresh();
  });

  /* =====================================================================
     LAB 3 — Rerank: slope chart sebelum/sesudah, agregat 44 pertanyaan, ambang abstain
     ===================================================================== */
  const candOf = (qi, src, n) => { const o = orders(qi); return (src === 'bm25' ? o.rb : src === 'dense' ? o.rd : o.rf).slice(0, n); };
  const aggRerank = (src, n) => {
    let b1 = 0, b3 = 0, bm = 0, a1 = 0, a3 = 0, am = 0;
    ANS.forEach((qi) => {
      const rel = relSet(qi), before = candOf(qi, src, 20), cand = before.slice(0, n), after = rerank(qi, cand).concat(before.slice(n));
      const fr = (L) => { const k = L.findIndex((i) => rel.has(i)); return k < 0 ? null : k + 1; }, rb = fr(before), ra = fr(after);
      b1 += rb === 1; b3 += rb != null && rb <= 3; bm += rb ? 1 / rb : 0; a1 += ra === 1; a3 += ra != null && ra <= 3; am += ra ? 1 / ra : 0;
    });
    const N = ANS.length; return { b1: b1 / N, b3: b3 / N, bm: bm / N, a1: a1 / N, a3: a3 / N, am: am / N };
  };
  const maxLogit = (qi, src, n) => Math.max(...candOf(qi, src, n).map((i) => logitOf(qi, i)));
  const abstainCounts = (t, src, n) => { let sa = 0, ba = 0; QS.forEach((q, qi) => { const m = maxLogit(qi, src, n); if (m < t) { if (q.bukti.length) sa++; else ba++; } }); return { sa, ba }; };
  M29.aggRerank = aggRerank; M29.abstainCounts = abstainCounts;

  VAI.lab('lab-rerank', (el) => {
    const { c, r } = kit(el);
    QS.forEach((q) => { const o = document.createElement('option'); o.value = q.id; o.textContent = `${q.id} · ${q.q.length > 54 ? q.q.slice(0, 52) + '…' : q.q}${q.bukti.length ? '' : ' (tak terjawab)'}`; c('q').appendChild(o); });
    c('q').value = 'Q08';
    let st = null, layout = null, hoverTxt = '';
    const slope = Plot.mount(r('slope'), ({ ctx, w, theme }) => {
      if (!st) return;
      const { qi, src, n } = st, rel = relSet(qi), before = candOf(qi, src, n), after = rerank(qi, before), rowH = n > 10 ? 19 : 24, top = 34, narrow = w < 520;
      const xl = narrow ? 86 : 140, xr = w - (narrow ? 92 : 170);
      Plot.text(ctx, `sebelum (${src === 'rrf' ? 'RRF' : src})`, xl, 16, { theme, size: 12, weight: 650, color: theme.ink2, align: 'right' });
      Plot.text(ctx, narrow ? 'sesudah' : 'sesudah rerank · logit', xr, 16, { theme, size: 12, weight: 650, color: theme.ink2 });
      const yOf = (k) => top + k * rowH + rowH / 2;
      const rowsOut = [];
      before.forEach((i, k) => { const j = after.indexOf(i), rl = rel.has(i); ctx.strokeStyle = rl ? theme.green : theme.muted; ctx.globalAlpha = rl ? 0.95 : 0.4; ctx.lineWidth = rl ? 2.4 : 1.1; ctx.beginPath(); ctx.moveTo(xl + 6, yOf(k)); ctx.bezierCurveTo((xl + xr) / 2, yOf(k), (xl + xr) / 2, yOf(j), xr - 6, yOf(j)); ctx.stroke(); ctx.globalAlpha = 1; });
      before.forEach((i, k) => { const rl = rel.has(i); Plot.text(ctx, `${k + 1}. ${CID[i]}`, xl, yOf(k) + 4, { theme, size: 11.5, mono: true, align: 'right', color: rl ? theme.green : theme.ink2, weight: rl ? 700 : 500 }); rowsOut.push({ y: yOf(k), i, side: 'L' }); });
      after.forEach((i, k) => { const rl = rel.has(i), lg = logitOf(qi, i); Plot.text(ctx, narrow ? `${k + 1}. ${CID[i]}` : `${k + 1}. ${CID[i]}  ${nf(lg, 2)}`, xr, yOf(k) + 4, { theme, size: 11.5, mono: true, color: rl ? theme.green : theme.ink2, weight: rl ? 700 : 500 }); rowsOut.push({ y: yOf(k), i, side: 'R' }); });
      layout = { rows: rowsOut, rowH };
      const need = top + n * rowH + 10; if (Math.abs(need - slope.h) > 4) requestAnimationFrame(() => slope.setHeight(need));
    }, { height: 420 });
    r('slope').addEventListener('mousemove', (e) => { if (!layout) return; const p = slope.pos(e), row = layout.rows.find((q) => Math.abs(q.y - p.y) < layout.rowH / 2 && (q.side === 'L' ? p.x < slope.w / 2 : p.x >= slope.w / 2)); const txt = row ? `${CID[row.i]} (${DATE[CH[row.i].doc]}): ${CH[row.i].text}` : 'Arahkan kursor ke sebuah baris untuk membaca chunk-nya.'; if (txt !== hoverTxt) { hoverTxt = txt; r('hover').textContent = txt; } });
    const hist = Plot.mount(r('hist'), ({ ctx, w, theme }) => {
      if (!st) return;
      const a = Plot.area(w, 150, { l: 16, r: 16, t: 38, b: 34 }), ax = Plot.axes(ctx, a, { x: [-11, 11], y: [0, 3], yticks: [], theme, xlabel: 'logit reranker tertinggi di antara kandidat', grid: false });
      Plot.text(ctx, clip(ctx, 'tiap titik = satu pertanyaan: biru = terjawab (44), jingga = tak terjawab (6)', w - 20, { size: 12, theme }), a.x0, 14, { theme, size: 12, color: theme.ink2 });
      const pts = QS.map((q, qi) => ({ qi, m: maxLogit(qi, st.src, st.n), ans: q.bukti.length > 0 })).sort((x, y) => x.m - y.m);
      const lane = { true: [], false: [] };
      pts.forEach((p) => { const L = lane[p.ans]; let y = p.ans ? 1.0 : 2.2; for (const prev of L) if (Math.abs(ax.sx(prev.m) - ax.sx(p.m)) < 6) y = Math.max(y, prev.y + (p.ans ? 0.32 : 0.32)); p.y = Math.min(y, p.ans ? 2.0 : 2.9); L.push(p); Plot.dot(ctx, ax.sx(p.m), ax.sy(p.y), p.qi === st.qi ? 5 : 3.5, p.ans ? theme.cyan : theme.orange, p.qi === st.qi ? theme.ink : null); });
      ctx.save(); ctx.fillStyle = theme.red; ctx.globalAlpha = 0.07; ctx.fillRect(a.x0, a.y0, ax.sx(st.t) - a.x0, a.h); ctx.restore();
      Plot.vline(ctx, a, ax.sx(st.t), theme.red, [5, 4]);
      Plot.text(ctx, `t = ${nfx(st.t, 1)} · abstain di kiri garis`, Math.max(a.x0, Math.min(ax.sx(st.t) + 6, a.x1 - 160)), a.y0 - 6, { theme, size: 11.5, color: theme.red });
    }, { height: 150 });
    const refresh = () => {
      st = { qi: QIX[c('q').value], src: segVal(c('src')) || 'rrf', n: +segVal(c('n')) || 20, t: +c('t').value };
      const q = QS[st.qi], rel = relSet(st.qi), before = candOf(st.qi, st.src, st.n), after = rerank(st.qi, before);
      const fr = (L) => { const k = L.findIndex((i) => rel.has(i)); return k < 0 ? null : k + 1; };
      const g = aggRerank(st.src, st.n), ab = abstainCounts(st.t, st.src, st.n), top = after[0];
      r('agg').innerHTML = `<h4>Agregat 44 pertanyaan terjawab</h4><table class="m29-st"><tr><th></th><th>sebelum</th><th>sesudah</th></tr><tr><td>hit@1</td><td>${nf(g.b1, 3)}</td><td>${nf(g.a1, 3)}</td></tr><tr><td>hit@3</td><td>${nf(g.b3, 3)}</td><td>${nf(g.a3, 3)}</td></tr><tr><td>MRR@20</td><td>${nf(g.bm, 3)}</td><td>${nf(g.am, 3)}</td></tr></table><p class="small muted mb0">Kandidat = ${st.n} teratas ${st.src === 'rrf' ? 'RRF(BM25, dense)' : st.src === 'bm25' ? 'BM25 global' : 'dense global'}; sisanya (sampai 20) tetap di belakang dalam urutan semula.</p>`;
      r('out').innerHTML = stat(q.bukti.length ? `${fr(before) || '>' + st.n} → ${fr(after) || '>' + st.n}` : '—', 'peringkat chunk relevan pertama', 'acc') + stat(`${CID[top]} · ${nf(logitOf(st.qi, top), 2)}`, 'teratas sesudah rerank (logit)') + stat(`${nf(g.b1, 3)} → ${nf(g.a1, 3)}`, 'hit@1, 44 pertanyaan', 'cyan') + stat(`${ab.sa}/44 · ${ab.ba}/6`, `salah-abstain · benar-abstain (t = ${nfx(st.t, 1)})`);
      slope.redraw(); hist.redraw();
    };
    c('q').addEventListener('change', refresh); c('src').addEventListener('change', refresh); c('n').addEventListener('change', refresh);
    c('t').addEventListener('input', VAI.debounce(refresh, 30));
    refresh();
  });

  /* =====================================================================
     LAB 4 — Cek dukungan: kalimat ↔ chunk, label heuristik vs emas vs cosine; sebaran 31 kalimat
     ===================================================================== */
  const EMAS_TXT = { didukung: 'emas: didukung', usang: 'emas: didukung sumber usang', sebagian: 'emas: sebagian', tidak: 'emas: tidak didukung', abstain: 'emas: abstain' };
  const EMAS_CLS = { didukung: 'ok', usang: 'mid', sebagian: 'mid', tidak: 'bad', abstain: '' };
  const goldSupported = (k) => k === 'didukung' || k === 'usang' || k === 'sebagian';
  /** semua kalimat dari 20 jawaban, dengan label heuristik pada theta */
  const allRows = (th) => { const out = []; JAWABAN.forEach((J) => { const rows = cekJawaban(J.teks, J.konteks, th); rows.forEach((row, j) => out.push({ J, j, row, emas: J.emas[j], cos: row.chunk ? J.cos[j][CIX[row.chunk]] : null })); }); return out; };
  M29.allRows = allRows; M29.JAWABAN = JAWABAN;

  VAI.lab('lab-cek-dukungan', (el) => {
    const { c, r } = kit(el);
    JAWABAN.forEach((J) => { const o = document.createElement('option'); o.value = J.key; o.textContent = J.label; c('ans').appendChild(o); });
    c('ans').value = 'Q45·halusinasi';
    let st = null, selK = 0;
    /** pecah teks mentah menjadi kata dan sela, beri kelas per kata, lalu escape tiap potongan (aman untuk entitas HTML) */
    const WORDRE = /[0-9A-Za-zÀ-ÿ]+(?:[.,][0-9]+)*/g;
    const markup = (s, cls) => { let out = '', last = 0; for (const m of String(s).matchAll(WORDRE)) { out += esc(s.slice(last, m.index)); const k = cls(m[0]); out += k ? `<span class="${k}">${esc(m[0])}</span>` : esc(m[0]); last = m.index + m[0].length; } return out + esc(s.slice(last)); };
    const highlight = (s, other, showTok) => {
      if (!showTok) return esc(s);
      const ot = new Set(konten(other)), nums = angka(other);
      const numOf = (m) => (m.match(/\d+(?:[.,]\d+)*/) || [''])[0].replace(/[.,]/g, '');
      return markup(s, (m) => { if (/\d/.test(m)) return 'm29-num ' + (nums.has(numOf(m)) ? 'm29-tok-ok' : 'm29-tok-no'); const t = m.toLowerCase(); if (STOP.has(t)) return ''; const toks = tokBM25(m); return toks.length && toks.every((x) => ot.has(x)) ? 'm29-tok-ok' : 'm29-tok-no'; });
    };
    const scatter = Plot.mount(r('scatter'), ({ ctx, w, theme }) => {
      if (!st) return;
      const legItems = [{ label: 'emas didukung', color: theme.green, mark: 'dot' }, { label: 'emas sumber usang/sebagian', color: theme.yellow, mark: 'dot' }, { label: 'emas tidak didukung', color: theme.red, mark: 'dot' }], legRows = Plot.legendRows(ctx, legItems, w - 60, theme).length;
      const a = Plot.area(w, 250 + 16 * (legRows - 1), { l: 50, r: 14, t: 30 + 16 * legRows, b: 40 }), ax = Plot.axes(ctx, a, { x: [0, 1.04], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1], y: [0.74, 1.0], theme, xlabel: 'recall konten (pemeriksa heuristik)', ylabel: 'cosine kalimat–chunk', yfmt: (v) => nfx(v, 2), xfmt: (v) => nfx(v, 1) });
      const nrow = Plot.legendWrap(ctx, legItems, 10, 14, w - 60, theme);
      Plot.text(ctx, clip(ctx, 'lingkaran kosong = angka tidak cocok · bertepi = jawaban terpilih', w - 20, { size: 11, theme }), 10, 14 + nrow * 16, { theme, size: 11, color: theme.muted });
      const needH = 250 + 16 * (legRows - 1); if (Math.abs(needH - scatter.h) > 4) requestAnimationFrame(() => scatter.setHeight(needH));
      Plot.vline(ctx, a, ax.sx(st.th), theme.accent, [5, 4]);
      Plot.text(ctx, `θ = ${nf(st.th, 2)}`, Math.min(ax.sx(st.th) + 5, a.x1 - 50), a.y1 - 8, { theme, size: 11.5, color: theme.accent });
      st.rows.forEach((x) => { if (x.row.label === 'abstain' || x.cos == null) return; const col = x.emas.k === 'didukung' ? theme.green : x.emas.k === 'tidak' ? theme.red : theme.yellow, mine = x.J.key === st.J.key, px = ax.sx(x.row.rec), py = ax.sy(Math.max(0.745, x.cos)); ctx.beginPath(); ctx.arc(px, py, mine ? 6 : 4.2, 0, Math.PI * 2); if (x.row.ok) { ctx.fillStyle = col; ctx.globalAlpha = mine ? 1 : 0.7; ctx.fill(); ctx.globalAlpha = 1; } else { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke(); } if (mine) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(px, py, 8, 0, Math.PI * 2); ctx.stroke(); } });
    }, { height: 250 });
    const refresh = () => {
      const J = JAWABAN.find((x) => x.key === c('ans').value), th = +c('th').value, showTok = c('tok').checked, showCos = c('cos').checked;
      const rows = cekJawaban(J.teks, J.konteks, th);
      st = { J, th, rows: allRows(th) };
      if (selK >= rows.length) selK = 0;
      const lblCls = (l) => (l === 'didukung' ? 'ok' : l === 'abstain' ? '' : 'bad');
      r('kal').innerHTML = rows.map((x, j) => {
        const em = J.emas[j], agree = x.label === 'abstain' ? em.k === 'abstain' : (x.label === 'didukung') === goldSupported(em.k), cos = x.chunk ? J.cos[j][CIX[x.chunk]] : null;
        const chunkTxt = x.chunk ? CTX[x.chunk] : '';
        return `<div class="m29-sent${j === selK ? ' on' : ''}" data-j="${j}"><div class="k">${highlight(x.bersih, chunkTxt, showTok)} ${x.sitasi.map((s) => `<span class="m29-chip ${x.diKonteks ? 'ext' : 'mid'}" title="${x.diKonteks ? 'sitasi ke chunk di prompt' : 'sitasi ke chunk di luar prompt'}">${s}</span>`).join(' ')}${!x.sitasi.length && x.label !== 'abstain' ? ' <span class="m29-chip" title="tanpa sitasi: diperiksa terhadap semua chunk di prompt">tanpa sitasi</span>' : ''}</div><div class="lbl"><span class="m29-chip ${lblCls(x.label)}">heuristik: ${x.label}</span><span class="m29-chip ${EMAS_CLS[em.k]}" title="${esc(em.t)}">${EMAS_TXT[em.k]}</span>${agree ? '' : '<span class="m29-chip bad" title="heuristik dan label emas tidak sepakat">!</span>'}</div><div class="meta">${x.chunk ? `→ ${x.chunk} · recall ${nf(x.rec, 2)} · angka ${x.angka.length ? (x.ok ? 'cocok' : 'TIDAK cocok') : '—'}${showCos && cos != null ? ` · cosine ${nf(cos, 3)}` : ''}` : x.label === 'abstain' ? 'kalimat abstain: tidak diperiksa' : x.label}${em.t && em.k !== x.label ? ` · ${esc(em.t)}` : ''}</div></div>`;
      }).join('');
      r('kal').querySelectorAll('.m29-sent').forEach((d) => d.addEventListener('click', () => { selK = +d.dataset.j; refresh(); }));
      const x = rows[selK], cid = x && x.chunk;
      r('chunk').innerHTML = cid ? `<b class="h">[${cid}] ${esc(DATE[CH[CIX[cid]].doc])}</b> ${highlightChunk(CTX[cid], x.bersih, showTok)}${J.konteks.includes(cid) ? '' : '<p class="small" style="margin:6px 0 0"><span class="m29-chip mid">di luar prompt</span> chunk ini tidak termasuk 3 chunk konteks pertanyaan.</p>'}` : '<span class="muted small">Kalimat ini tidak dirujuk ke chunk (abstain atau sitasi tidak valid).</span>';
      const nonAbs = rows.map((y, j) => ({ y, e: J.emas[j] })).filter((z) => z.y.label !== 'abstain' && z.e.k !== 'abstain');
      const fh = nonAbs.length ? nonAbs.filter((z) => z.y.label === 'didukung').length / nonAbs.length : null, fe = nonAbs.length ? nonAbs.filter((z) => goldSupported(z.e.k)).length / nonAbs.length : null;
      const all = st.rows.filter((z) => z.row.label !== 'abstain' && z.emas.k !== 'abstain'), agreeAll = all.filter((z) => (z.row.label === 'didukung') === goldSupported(z.emas.k)).length;
      r('info').innerHTML = `<h4>Konteks pertanyaan ${J.q}</h4><p class="small">${J.konteks.map((k) => `<code>${k}</code>`).join(' ')} (3 chunk teratas sesudah rerank)</p>${J.ringkas ? `<p class="small"><b>Label emas jawaban:</b> ${esc(J.ringkas)}</p>` : ''}<p class="small muted mb0">Hijau = token kalimat ada di chunk; merah = tidak ada; kotak kuning = angka.</p>`;
      r('out').innerHTML = stat(fh == null ? '—' : nf(fh, 2), 'faithfulness heuristik (jawaban ini)', 'acc') + stat(fe == null ? '—' : nf(fe, 2), 'faithfulness emas (jawaban ini)', 'cyan') + stat(`${agreeAll}/${all.length}`, `heuristik = emas (semua kalimat, θ = ${nf(th, 2)})`) + stat(rows.filter((y) => y.label !== 'abstain' && y.sitasi.length).length + '/' + rows.length, 'kalimat bersitasi');
      scatter.redraw();
    };
    const highlightChunk = (chunk, kal, on) => { if (!on) return esc(chunk); const kt = new Set(konten(kal)), nums = angka(kal); return markup(chunk, (m) => { if (/\d/.test(m)) return nums.has((m.match(/\d+(?:[.,]\d+)*/) || [''])[0].replace(/[.,]/g, '')) ? 'm29-num m29-tok-ok' : ''; const toks = tokBM25(m); return toks.length && toks.some((x) => kt.has(x) && !STOP.has(x)) ? 'm29-tok-ok' : ''; }); };
    c('ans').addEventListener('change', () => { selK = 0; refresh(); });
    c('th').addEventListener('input', VAI.debounce(refresh, 30));
    ['tok', 'cos'].forEach((n) => c(n).addEventListener('change', refresh));
    refresh();
  });

  /* =====================================================================
     LAB 5 — RAG vs konteks panjang: kalkulator biaya (harga 24 Des 2026), titik impas, latensi berlabel
     ===================================================================== */
  const HM = A.harga.model;
  const MODELS = Object.keys(HM).filter((m) => m !== 'text-embedding-3-small');
  const D_VALUES = [1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000, 75000, 100000, 150000, 200000, 272000, 300000, 400000, 500000, 600000, 800000, 922000, 1000000, 1200000, 1500000, 1800000, 2000000];
  const Q_VALUES = [1, 2, 3, 5, 10, 14, 17, 30, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000, 50000, 100000];
  const L_VALUES = [0.1, 0.2, 0.5, 1, 2, 5, 12, 30, 60, 120, 300, 600];
  const vendor = (m) => (m.startsWith('claude') ? 'anthropic' : m.startsWith('gpt') ? 'openai' : 'google');
  const LIMIT = (m) => (vendor(m) === 'anthropic' ? 1e6 : vendor(m) === 'openai' ? 922000 : m === 'gemini-4-carbon' ? 1e6 : null);
  const TTL_H = { anthropic: { pendek: 5 / 60, panjang: 1 }, openai: { pendek: 0.5, panjang: 12 }, google: { pendek: 5 / 60, panjang: 5 / 60 } };
  const SS = 500, QQ = 50, AA = 300, PE = 0.02;
  /** harga per token untuk satu permintaan; tarif konteks panjang berlaku untuk SELURUH permintaan bila prompt > ambang */
  const tarif = (m, prompt, ttl) => {
    let h = HM[m]; if (h.ambang_konteks_panjang && prompt > h.ambang_konteks_panjang) h = Object.assign({}, h, h.panjang);
    const v = vendor(m), w = v === 'anthropic' ? (ttl === 'panjang' ? h.cache_tulis_1j : h.cache_tulis_5m) : v === 'openai' ? (ttl === 'panjang' ? h.cache_tulis_12j : h.cache_tulis_30m) : h.input;
    return { in: h.input / 1e6, w: w / 1e6, r: h.cache_baca / 1e6, out: h.output / 1e6, panjang: !!(HM[m].ambang_konteks_panjang && prompt > HM[m].ambang_konteks_panjang) };
  };
  /** biaya dua pendekatan; h = peluang cache masih hangat untuk pertanyaan berikutnya */
  const biaya = (m, D, Q, o) => {
    const k = o.k || 5, cc = o.c || 400, ttl = o.ttl || 'pendek', h = o.h == null ? 1 : o.h;
    const pr = tarif(m, SS + QQ + k * cc, ttl), ragPer = (SS + QQ + k * cc) * pr.in + AA * pr.out, ragIdx = D * PE / 1e6;
    const lim = LIMIT(m), fits = !lim || SS + D + QQ <= lim, pl = tarif(m, SS + D + QQ, ttl);
    const first = (SS + D) * pl.w + QQ * pl.in + AA * pl.out, warm = (SS + D) * pl.r + QQ * pl.in + AA * pl.out, marg = h * warm + (1 - h) * first;
    const rag = (n) => ragIdx + n * ragPer, lc = (n) => (n <= 0 ? 0 : first + (n - 1) * marg);
    let qs = null; if (fits && marg < ragPer) { for (let n = 1; n <= 100000; n++) if (lc(n) < rag(n)) { qs = n; break; } } else if (fits && lc(1) < rag(1)) qs = 1;
    return { ragPer, ragIdx, ragTot: rag(Q), first, warm, marg, lcTot: lc(Q), fits, qs, panjang: pl.panjang, rag, lc, lim };
  };
  const dStar = (m, k, cc) => (k * cc * HM[m].input) / HM[m].cache_baca;
  M29.biaya = biaya; M29.dStar = dStar;

  VAI.lab('lab-rag-vs-panjang', (el) => {
    const { c, r } = kit(el);
    MODELS.forEach((m) => { const o = document.createElement('option'); o.value = m; o.textContent = m; c('model').appendChild(o); });
    c('model').value = 'claude-sonnet-5-6';
    let st = null;
    const plotKum = Plot.mount(r('kum'), ({ ctx, w, theme }) => {
      if (!st) return;
      const B = st.B, a = Plot.area(w, 250, { l: 64, r: 14, t: 40, b: 40 }), qs = []; for (let e = 0; e <= 50; e++) qs.push(Math.round(10 ** (e / 10)));
      const vals = qs.flatMap((n) => [B.rag(n), B.fits ? B.lc(n) : NaN]).filter((x) => isFinite(x) && x > 0), lo = Math.max(1e-6, Math.min(...vals) * 0.7), hi = Math.max(...vals) * 1.4;
      const ax = Plot.axes(ctx, a, { x: [1, 1e5], y: [lo, hi], xlog: true, ylog: true, theme, xlabel: 'jumlah pertanyaan Q (log)', ylabel: 'biaya kumulatif (US$)', yfmt: (v) => Plot.fmt(v) });
      Plot.legend(ctx, [{ label: 'RAG', color: theme.cyan }, { label: B.fits ? 'konteks panjang + cache' : 'konteks panjang: tidak muat', color: theme.accent }], a.x0, 16, theme);
      Plot.line(ctx, qs, qs.map((n) => B.rag(n)), ax.sx, ax.sy, { color: theme.cyan, width: 2.2, clip: a });
      if (B.fits) Plot.line(ctx, qs, qs.map((n) => B.lc(n)), ax.sx, ax.sy, { color: theme.accent, width: 2.2, clip: a });
      Plot.vline(ctx, a, ax.sx(st.Q), theme.muted, [3, 4]);
      if (B.qs) { const x = ax.sx(B.qs), y = ax.sy(B.lc(B.qs)); Plot.dot(ctx, x, y, 5, theme.yellow, theme.bg); Plot.text(ctx, `Q* = ${nfx(B.qs, 0)}`, Math.min(x + 7, a.x1 - 60), Math.max(a.y0 + 12, y - 8), { theme, size: 11.5, weight: 650, color: theme.yellow }); }
    }, { height: 250 });
    const plotD = Plot.mount(r('perD'), ({ ctx, w, theme }) => {
      if (!st) return;
      const a = Plot.area(w, 250, { l: 64, r: 14, t: 40, b: 40 }), ds = []; for (let e = 30; e <= 63; e++) ds.push(Math.round(10 ** (e / 10)));
      const pts = ds.map((D) => { const B = biaya(st.m, D, st.Q, st.o); return { D, rag: B.ragTot / st.Q, lc: B.fits ? B.lcTot / st.Q : NaN }; });
      const vals = pts.flatMap((p) => [p.rag, p.lc]).filter((x) => isFinite(x) && x > 0), lo = Math.min(...vals) * 0.6, hi = Math.max(...vals) * 1.6;
      const ax = Plot.axes(ctx, a, { x: [1e3, 2e6], y: [lo, hi], xlog: true, ylog: true, theme, xlabel: 'ukuran korpus D (token, log)', ylabel: `biaya per pertanyaan (Q = ${nfx(st.Q, 0)})`, yfmt: (v) => Plot.fmt(v) });
      const thr = HM[st.m].ambang_konteks_panjang, lim = LIMIT(st.m);
      if (thr) { const x = ax.sx(Math.max(1e3, thr - SS - QQ)); ctx.save(); ctx.fillStyle = theme.yellow; ctx.globalAlpha = 0.1; ctx.fillRect(x, a.y0, a.x1 - x, a.h); ctx.restore(); Plot.text(ctx, w < 520 ? 'tarif panjang' : `tarif konteks panjang (> ${nfx(thr, 0)} token)`, x + 4, a.y0 + 12, { theme, size: 11, color: theme.yellow }); }
      if (lim) { const x = ax.sx(lim - SS - QQ); ctx.save(); ctx.fillStyle = theme.red; ctx.globalAlpha = 0.12; ctx.fillRect(x, a.y0, a.x1 - x, a.h); ctx.restore(); Plot.text(ctx, 'tidak muat', Math.min(x + 4, a.x1 - 58), a.y1 - 6, { theme, size: 11, color: theme.red }); }
      Plot.line(ctx, pts.map((p) => p.D), pts.map((p) => p.rag), ax.sx, ax.sy, { color: theme.cyan, width: 2.2, clip: a });
      const seg = []; pts.forEach((p) => { if (isFinite(p.lc)) seg.push(p); }); Plot.line(ctx, seg.map((p) => p.D), seg.map((p) => p.lc), ax.sx, ax.sy, { color: theme.accent, width: 2.2, clip: a });
      const ds2 = dStar(st.m, st.o.k, st.o.c); if (ds2 >= 1e3 && ds2 <= 2e6) { Plot.vline(ctx, a, ax.sx(ds2), theme.green, [5, 4]); Plot.text(ctx, `D* = ${nfx(ds2, 0)}`, Math.min(ax.sx(ds2) + 4, a.x1 - 90), a.y1 - 8, { theme, size: 11.5, color: theme.green }); }
      Plot.vline(ctx, a, ax.sx(st.D), theme.muted, [3, 4]);
      Plot.legend(ctx, [{ label: 'RAG', color: theme.cyan }, { label: 'konteks panjang + cache', color: theme.accent }], a.x0, 16, theme);
    }, { height: 250 });
    const refresh = () => {
      const m = c('model').value, D = D_VALUES[+c('di').value], Q = Q_VALUES[+c('qi').value], warmAlways = c('warm').checked, lam = L_VALUES[+c('li').value], v = vendor(m);
      const ttl = v === 'google' ? 'pendek' : segVal(c('ttl')) || 'pendek', tau = TTL_H[v][ttl], h = warmAlways ? 1 : 1 - Math.exp(-lam * tau);
      const o = { k: +c('k').value, c: +c('c').value, ttl, h };
      st = { m, D, Q, o, B: biaya(m, D, Q, o) };
      r('dOut').textContent = nfx(D, 0); r('qOut').textContent = nfx(Q, 0); r('lamOut').textContent = nfx(lam, 1);
      r('ccOut').textContent = nfx(+c('c').value, 0); r('pfOut').textContent = nfx(+c('pf').value, 0);
      show(r('lamCtrl'), !warmAlways); show(r('ttlCtrl'), !warmAlways && v !== 'google');
      const B = st.B, pf = +c('pf').value, sp = +c('sp').value, tr = +c('tr').value;
      const latR = tr + (SS + QQ + o.k * o.c) / pf, latCold = (SS + D + QQ) / pf, latWarm = (SS + D) / (pf * sp) + QQ / pf;
      const ds2 = dStar(m, o.k, o.c);
      r('out').innerHTML = stat(usd(B.ragTot), `RAG total (${usd(B.ragPer)}/tanya + indeks ${usd(B.ragIdx)})`, 'cyan') + stat(B.fits ? usd(B.lcTot) : 'tidak muat', B.fits ? `konteks panjang total (pertama ${usd(B.first)}, hangat ${usd(B.warm)}${B.panjang ? ', tarif panjang' : ''})` : `prompt > batas ${nfx(B.lim, 0)} token`, 'acc') + stat(B.fits ? (B.qs ? `Q* = ${nfx(B.qs, 0)}` : 'tidak pernah') : '—', 'konteks panjang lebih murah mulai') + stat(nfx(ds2, 0), 'D* = k·c·p_in/p_r (token)') + stat(warmAlways ? '100%' : nfx(h * 100, 1) + '%', 'peluang cache hangat') + stat(`${nf(latR, 2)} · ${nf(latCold, 1)} / ${nf(latWarm, 2)} dtk`, 'latensi RAG · LC dingin / hangat (asumsi)');
      const src = r('src'); const note = v === 'google' ? '; Gemini 4: cache implisit saja (tulis = harga input), mulai 12 Jan 2027 tulis cache 1,25× (belum dihitung)' : v === 'openai' ? '; OpenAI: di atas 272.000 token input, tarif Long untuk semua token permintaan' : m === 'claude-haiku-5-5' ? '; Haiku 5.5: tarif lebih tinggi bila prompt > 100.000 token' : '; Claude 4.6+ (selain Haiku 5.5): tarif standar sampai 1M';
      src.innerHTML = `<span class="sd-k">Sumber</span> ${esc(src.dataset.sumber + note)} <span class="sd-k">Tanggal</span> ${esc(src.dataset.tanggal)}`;
      plotKum.redraw(); plotD.redraw();
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') { const t = e.target; if (t.dataset.c === 'k') setOut(t, String(t.value)); } refresh(); }, 30));
    el.addEventListener('change', refresh);
    refresh();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R29 §7 dan keluaran code/*.py (bukan dari kode lab ini)
     ===================================================================== */
  M29.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // lab-pipeline-rag-3d (R29 §7.1)
    const q17 = bmQ(QS[QIX.Q17].q), o17 = urut(q17);
    row('lab-pipeline-rag-3d', 'token unik Q17', Array.from(new Set(tokBM25(QS[QIX.Q17].q))).sort().join(','), 'berapa,buku,denda,hari,ini,keterlambatan,per,saat');
    row('lab-pipeline-rag-3d', 'BM25 Q17 #1 D09-00 = 13,0056', q17[CIX['D09-00']], 13.0056, 1e-4);
    row('lab-pipeline-rag-3d', 'BM25 Q17 #2 D03-02 = 11,5041 / #3 D09-01', q17[CIX['D03-02']] + (CID[o17[2]] === 'D09-01' ? 0 : 99), 11.5041, 1e-4);
    row('lab-pipeline-rag-3d', 'BM25 Lucene (÷2,5) D09-00 = 5,2023', q17[CIX['D09-00']] / 2.5, 5.2023, 1e-4);
    row('lab-pipeline-rag-3d', 'BM25 Q25 D04-03 = 17,0053', bmQ(QS[QIX.Q25].q)[CIX['D04-03']], 17.0053, 1e-4);
    const pm = BM.q('parkir motor');
    row('lab-pipeline-rag-3d', '"parkir motor": D05-05 = 5,7206, chunk lain 0', pm[CIX['D05-05']] + pm.filter((s, i) => i !== CIX['D05-05'] && s !== 0).length, 5.7206, 1e-4);
    row('lab-pipeline-rag-3d', 'avgdl = 42,3913', BM.avgdl, 42.3913, 1e-4);
    row('lab-pipeline-rag-3d', 'idf("denda") = 1,7101; idf("perpustakaan") = 0,6515', BM.idf('denda') * 10 + BM.idf('perpustakaan'), 17.101 + 0.6515, 1e-3);
    let sameRRF = 0; QS.forEach((q, qi) => { if (orders(qi).rf.slice(0, 20).map((i) => CID[i]).join() === KAND[qi].kandidat.map((k) => k.chunk).join()) sameRRF++; });
    row('lab-pipeline-rag-3d', 'RRF live = 20 kandidat aset (50 pertanyaan)', sameRRF, 50, 0);
    const p7 = pipeline(QIX.Q07, 'hybrid', true, 3, false);
    row('lab-pipeline-rag-3d', 'Q07 hybrid+rerank k=3 → D02-02,D06-04,D02-01', p7.final.map((i) => CID[i]).join(','), 'D02-02,D06-04,D02-01');
    row('lab-pipeline-rag-3d', 'Q07: D02-00 RRF #2 → rerank #14', p7.order.indexOf(CIX['D02-00']) * 100 + p7.after.indexOf(CIX['D02-00']), 1 * 100 + 13, 0);
    row('lab-pipeline-rag-3d', 'Q35 k=3 → D06-01,D09-02,D06-00 (span 2/2)', pipeline(QIX.Q35, 'hybrid', true, 3, false).final.map((i) => CID[i]).join(','), 'D06-01,D09-02,D06-00');
    // lab-chunking (R29 §7.2)
    let E = evalCfg('tetap', 16, 0, false), m = E.atK(3);
    row('lab-chunking', 'tetap 16/0: 111 chunk, 1.701 kata', E.nChunk * 10000 + E.kataIndeks, 1111701, 0);
    row('lab-chunking', 'tetap 16/0: batas 0,2727, temuan@3 0,2045', r4(E.batas) + r4(m.hit), 0.2727 + 0.2045, 1e-4);
    row('lab-chunking', 'tetap 16/0: kata prompt @3 = 47,1', m.kata, 47.1, 0.05);
    E = evalCfg('tetap', 32, 0, false);
    row('lab-chunking', 'tetap 32/0: 58 chunk, batas 0,7273', E.nChunk + r4(E.batas), 58.7273, 1e-4);
    row('lab-chunking', 'tetap 32/0: temuan@1/@3/@5 = 0,5909/0,6364/0,6591', r4(E.atK(1).hit) + r4(E.atK(3).hit) + r4(E.atK(5).hit), 0.5909 + 0.6364 + 0.6591, 1e-4);
    E = evalCfg('tetap', 32, 16, false);
    row('lab-chunking', 'tetap 32/16: 101 chunk, 3.157 kata, batas 1, @3 0,8864', E.nChunk * 1e4 + E.kataIndeks + E.batas + r4(E.atK(3).hit), 1013157 + 1 + 0.8864, 1e-4);
    E = evalCfg('tetap', 64, 16, false);
    row('lab-chunking', 'tetap 64/16: 37 chunk, 2.133 kata, @3 0,9091, @5 1', E.nChunk * 1e4 + E.kataIndeks + r4(E.atK(3).hit) + E.atK(5).hit, 372133 + 0.9091 + 1, 1e-4);
    row('lab-chunking', 'tetap 64/16: kata prompt @3 = 180,0', E.atK(3).kata, 180.0, 0.05);
    E = evalCfg('struktur', 64, 0, false);
    row('lab-chunking', 'struktur 64: 46 chunk, 1.649 kata, @3 0,9091', E.nChunk * 1e4 + E.kataIndeks + r4(E.atK(3).hit), 461649 + 0.9091, 1e-4);
    row('lab-chunking', 'struktur 64: kata prompt @3 = 114,5', E.atK(3).kata, 114.5, 0.05);
    E = evalCfg('struktur', 64, 0, true);
    row('lab-chunking', 'struktur 64 + judul: 1.945 kata, kata prompt 134,3', E.kataIndeks + E.atK(3).kata, 1945 + 134.3, 0.05);
    row('lab-chunking', 'struktur 64 + judul = 46 chunk acuan aset', E.chunks.map((x) => x.text).join('\n') === CH.map((x) => x.text).join('\n') ? 1 : 0, 1, 0);
    E = evalCfg('tetap', 256, 0, false);
    row('lab-chunking', 'tetap 256: 10 chunk, @3 1,0, kata prompt 527,9', E.nChunk + E.atK(3).hit + E.atK(3).kata, 10 + 1 + 527.9, 0.05);
    let gridOk = 0; A.grid.forEach((g) => { const md = g.mode.startsWith('struktur') ? 'struktur' : 'tetap', ee = evalCfg(md, g.c, g.o, g.mode.endsWith('judul')); if (ee.nChunk === g.n_chunk && ee.kataIndeks === g.kata_indeks && Math.abs(r4(ee.batas) - g.batas_atas) < 1e-4 && [1, 3, 5].every((k) => Math.abs(r4(ee.atK(k).hit) - g.bm25[k].hit) < 1e-4 && Math.abs(ee.atK(k).kata - g.bm25[k].kata_prompt_rata2) < 0.051)) gridOk++; });
    row('lab-chunking', `grid riset cocok (${A.grid.length} konfigurasi)`, gridOk, A.grid.length, 0);
    // lab-rerank (R29 §7.3)
    const g = aggRerank('rrf', 20);
    row('lab-rerank', 'RRF hit@1/hit@3/MRR = 0,8409/1/0,9167', r4(g.b1) + g.b3 + r4(g.bm), 0.8409 + 1 + 0.9167, 1e-4);
    row('lab-rerank', 'rerank hit@1/hit@3/MRR = 0,8864/1/0,9394', r4(g.a1) + g.a3 + r4(g.am), 0.8864 + 1 + 0.9394, 1e-4);
    const gb = aggRerank('bm25', 20), gd = aggRerank('dense', 20);
    row('lab-rerank', 'BM25 0,8409/0,9318/0,9023; dense 0,7727/0,9545/0,8625', r4(gb.b1) + r4(gb.b3) + r4(gb.bm) + r4(gd.b1) + r4(gd.b3) + r4(gd.bm), 0.8409 + 0.9318 + 0.9023 + 0.7727 + 0.9545 + 0.8625, 1e-3);
    const fr = (qid) => { const qi = QIX[qid], rel = relSet(qi), b = candOf(qi, 'rrf', 20), a = rerank(qi, b); return (b.findIndex((i) => rel.has(i)) + 1) * 10 + (a.findIndex((i) => rel.has(i)) + 1); };
    row('lab-rerank', 'Q08 2 → 1; Q24 1 → 3; Q17 2 → 2', fr('Q08') * 10000 + fr('Q24') * 100 + fr('Q17'), 21 * 10000 + 13 * 100 + 22, 0);
    [[-2, 4, 1], [0, 10, 2], [2, 16, 5], [4, 22, 6]].forEach(([t, sa, ba]) => { const ab = abstainCounts(t, 'rrf', 20); row('lab-rerank', `ambang t = ${t}: ${sa}/44, ${ba}/6`, ab.sa * 10 + ab.ba, sa * 10 + ba, 0); });
    row('lab-rerank', 'max logit Q45 = 3,184; Q48 = −4,279', maxLogit(QIX.Q45, 'rrf', 20) - maxLogit(QIX.Q48, 'rrf', 20), 3.184 + 4.279, 2e-3);
    // lab-cek-dukungan (R29 §7.4)
    const k1 = cekKalimat('Ya, perpustakaan menyediakan parkir sepeda motor gratis di halaman depan [D05-05].', CTX, ['D05-05', 'D04-03', 'D08-03'], 0.6);
    row('lab-cek-dukungan', 'parkir motor: recall 0,7778, didukung', r4(k1.rec), 0.7778, 1e-4);
    row('lab-cek-dukungan', 'parkir motor: label', k1.label, 'didukung');
    const k2 = cekKalimat('Mahasiswa membayar Rp20.000 per tahun [D02-02].', CTX, ['D02-02'], 0.6);
    row('lab-cek-dukungan', 'Rp20.000: recall 0,6667, didukung', r4(k2.rec) + (k2.label === 'didukung' ? 0 : 9), 0.6667, 1e-4);
    const k3 = cekKalimat('Pada 13 Januari 2027 sesi Dongeng Anak diadakan di aula karena ruang anak sedang direnovasi [D09-02].', CTX, ['D06-01', 'D09-02', 'D06-00'], 0.6);
    row('lab-cek-dukungan', '13 Januari: recall 0,6923, angka tidak cocok', r4(k3.rec), 0.6923, 1e-4);
    row('lab-cek-dukungan', '13 Januari: label', k3.label, 'angka tidak cocok');
    const k4 = cekKalimat('Denda dapat dihapus bila anggota menyumbangkan satu buku baru [D07-01].', CTX, ['D03-02', 'D09-00', 'D03-01'], 0.6);
    row('lab-cek-dukungan', 'sitasi palsu D07-01: recall 0,25, tidak didukung, di luar konteks', r4(k4.rec) + (k4.label === 'tidak didukung' && !k4.diKonteks ? 0 : 9), 0.25, 1e-4);
    const k5 = cekKalimat('Jam perpustakaan buka pada hari Sabtu adalah 09.00 sampai 16.00 [D01-02].', CTX, ['D01-02', 'D01-03', 'D09-03'], 0.6);
    row('lab-cek-dukungan', 'model Q02: recall 1, didukung', k5.rec + (k5.label === 'didukung' ? 0 : 9), 1, 1e-9);
    const k6 = cekKalimat('Perpustakaan tidak meminjamkan laptop kepada pengunjung.', CTX, ['D04-01', 'D10-00', 'D08-02'], 0.6);
    row('lab-cek-dukungan', 'model Q48: recall 0,3333, tidak didukung', r4(k6.rec) + (k6.label === 'tidak didukung' ? 0 : 9), 0.3333, 1e-4);
    const rr = allRows(0.6).filter((x) => x.J.nama !== 'model'), gs = rr.filter((x) => x.emas.k === 'didukung'), gn = rr.filter((x) => x.emas.k === 'tidak');
    row('lab-cek-dukungan', '18 kalimat rancangan: 8/10 emas-didukung lolos, 3/5 tak didukung tertangkap', gs.filter((x) => x.row.label === 'didukung').length * 10 + gn.filter((x) => x.row.label !== 'didukung').length, 83, 0);
    row('lab-cek-dukungan', 'cosine kalimat halusinasi vs D05-05 = 0,9278', JAWABAN.find((J) => J.key === 'Q45·halusinasi').cos[0][CIX['D05-05']], 0.9278, 1e-4);
    // lab-rag-vs-panjang (R29 §7.5, code/biaya_rag_lc.py)
    const b1 = biaya('claude-sonnet-5-6', 20000, 100, {});
    row('lab-rag-vs-panjang', 'Sonnet D 20.000: RAG/tanya 0,0081, total 0,8104', b1.ragPer * 1e4 + b1.ragTot, 81 + 0.8104, 1e-6);
    row('lab-rag-vs-panjang', 'Sonnet D 20.000: LC pertama 0,05435, hangat 0,00515, total 0,5642, Q* 17', b1.first + b1.warm + r4(b1.lcTot) + b1.qs, 0.05435 + 0.00515 + 0.5642 + 17, 1e-6);
    const b2 = biaya('claude-sonnet-5-6', 50000, 100, {});
    row('lab-rag-vs-panjang', 'Sonnet D 50.000: hangat 0,00815, Q* tidak pernah, total 0,9362', b2.warm + (b2.qs == null ? 0 : 99) + r4(b2.lcTot), 0.00815 + 0.9362, 1e-6);
    const b3 = biaya('claude-sonnet-5-6', 800000, 100, {});
    row('lab-rag-vs-panjang', 'Sonnet D 800.000: RAG 0,826, LC 10,2362', r4(b3.ragTot) + r4(b3.lcTot), 0.826 + 10.2362, 1e-6);
    const b4 = biaya('claude-haiku-5-5', 200000, 100, {});
    row('lab-rag-vs-panjang', 'Haiku D 200.000 (tarif panjang): pertama 0,1260875, hangat 0,0108', b4.first + b4.warm, 0.1260875 + 0.0108, 1e-7);
    const b5 = biaya('gpt-6.2-sol', 800000, 100, {});
    row('lab-rag-vs-panjang', 'Sol D 800.000 (Long): pertama 4,0072, hangat 0,1648, total 20,3224', b5.first + b5.warm + r4(b5.lcTot), 4.0072 + 0.1648 + 20.3224, 1e-6);
    row('lab-rag-vs-panjang', 'Neon D 20.000: Q* 14; D* Sonnet 40.000; D* Haiku 20.000', biaya('gemini-4-neon', 20000, 100, {}).qs * 1e10 + dStar('claude-sonnet-5-6', 5, 400) * 1e5 + dStar('claude-haiku-5-5', 5, 400), 14e10 + 40000e5 + 20000, 1e-3);
    row('lab-rag-vs-panjang', 'peluang hangat λ 2/jam TTL 5 mnt = 0,1535; 12/jam = 0,6321', r4(1 - Math.exp(-2 / 12)) + r4(1 - Math.exp(-1)), 0.1535 + 0.6321, 1e-4);
    row('lab-rag-vs-panjang', 'Haiku D 90.000 / 110.000: LC pertama 0,011468 / 0,069837', biaya('claude-haiku-5-5', 90000, 1, {}).first + biaya('claude-haiku-5-5', 110000, 1, {}).first, 0.011468 + 0.069837, 2e-6);
    return out;
  };
})();
