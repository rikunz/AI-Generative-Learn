/* =========================================================================
   M34 · Vision–Language Models — lab interaktif
   hero-m34 · lab-patch-token · lab-kemiripan-gambar-teks · lab-projector-3d · lab-anggaran-gambar · lab-atensi-lintas-modal
   · m34-tabel-konfig (tabel config.json dari aset konfig-model)
   Sumber angka: kalkulator token yang menyalin processor resmi transformers 5.27.1 dan dokumen vendor (port JavaScript
   dari code/patchify.py), aset nyata assets/models/vlm-artefak.js (inferensi CPU SmolVLM-256M dan CLIP LAION ViT-B/32,
   dibuat code/vlm_cpu.py + kontrastif_cpu.py + buat_aset.py), dan aset konfig-model (config.json resmi).
   Vektor uji: riset R34 §7 + keluaran skrip modul (lihat VAI.m34.selftest).
   ========================================================================= */
(function () {
  'use strict';
  const M34 = (VAI.m34 = VAI.m34 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  const ni = (v) => Number(Math.round(v)).toLocaleString('id-ID', { maximumFractionDigits: 0 });
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const setOut = (input, text) => { const o = input && input.parentElement && input.parentElement.querySelector(':scope > output'); if (o) o.textContent = text; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const usd = (v) => (v == null ? '—' : '$' + nf(v, v < 0.1 ? 4 : 2));
  /** token BPE mentah (Ġ = spasi, Ċ = baris baru) atau teks hasil decode → teks tampil dengan spasi terlihat */
  const vis = (s) => String(s).replace(/Ġ/g, ' ').replace(/Ċ/g, '\n').replace(/\uFFFD/g, '⟨byte⟩').replace(/ /g, '·').replace(/\n/g, '↵') || '∅';
  const cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

  /* ---------------- aset vlm-artefak (didekode sekali) ---------------- */
  let ART = null;
  const b64u8 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u; };
  const art = () => {
    if (ART) return ART;
    const R = VAI.assets['vlm-artefak'];
    if (!R) throw new Error('aset vlm-artefak belum dimuat');
    const S = R.smol, C = R.clip;
    ART = {
      R, S, C,
      att8: b64u8(S.atensi.u8), attScale: new Float32Array(b64u8(S.atensi.skala).buffer), attShape: S.atensi.shape,
      massaImg: new Uint16Array(b64u8(S.massa_gambar).buffer), massaPertama: new Uint16Array(b64u8(S.massa_pertama).buffer),
      lensSas: new Uint16Array(b64u8(S.lens_sasaran.u16).buffer),
      clipImg: new Float32Array(b64u8(C.img).buffer), clipTxt: new Float32Array(b64u8(C.txt).buffer), dim: C.dim,
    };
    return ART;
  };
  M34.art = art;
  const IMG = {};
  /** HTMLImageElement dari data URL aset; cb dipanggil saat siap */
  const withImg = (name, cb) => {
    const A = art();
    let im = IMG[name];
    if (!im) { im = new Image(); im.src = A.R.gambar[name]; IMG[name] = im; }
    if (im.complete && im.naturalWidth) cb(im); else im.addEventListener('load', () => cb(im), { once: true });
    return im;
  };
  /** rata-rata warna sel gw × gh dari gambar (sumber: seluruh gambar atau persegi crop) */
  const cellColors = (im, gw, gh, crop) => {
    const k = Math.max(1, Math.min(4, Math.floor(1024 / Math.max(gw, gh)))), cw = Math.max(1, gw * k), chh = Math.max(1, gh * k);
    const cv = document.createElement('canvas'); cv.width = cw; cv.height = chh;
    const g = cv.getContext('2d');
    const sw = im.naturalWidth || im.width, sh = im.naturalHeight || im.height, c = crop || [0, 0, sw, sh];
    g.drawImage(im, c[0], c[1], c[2], c[3], 0, 0, cw, chh);
    const d = g.getImageData(0, 0, cw, chh).data, out = new Array(gw * gh);
    for (let r = 0; r < gh; r++) for (let q = 0; q < gw; q++) {
      let R = 0, G = 0, B = 0;
      for (let y = r * k; y < (r + 1) * k; y++) for (let x = q * k; x < (q + 1) * k; x++) { const i = 4 * (y * cw + x); R += d[i]; G += d[i + 1]; B += d[i + 2]; }
      const n = k * k; out[r * gw + q] = `rgb(${Math.round(R / n)},${Math.round(G / n)},${Math.round(B / n)})`;
    }
    return out;
  };

  /* =====================================================================
     Kalkulator token (port code/patchify.py; aturan processor resmi transformers 5.27.1 + dokumen vendor)
     ===================================================================== */
  /** round() Python 3: setengah ke genap */
  const pyRound = (x) => { const f = Math.floor(x), d = x - f; if (d > 0.5) return f + 1; if (d < 0.5) return f; return f % 2 === 0 ? f : f + 1; };
  const T = (M34.tok = {
    pyRound,
    nPatch: (H, W, p) => Math.floor(H / p) * Math.floor(W / p),
    nToken: (H, W, p, m) => Math.floor(H / (p * m)) * Math.floor(W / (p * m)),
    smartResize(h, w, f = 32, mn = 65536, mx = 16777216) {
      if (Math.max(h, w) / Math.min(h, w) > 200) return null;
      let hb = pyRound(h / f) * f, wb = pyRound(w / f) * f;
      if (hb * wb > mx) { const b = Math.sqrt((h * w) / mx); hb = Math.max(f, Math.floor(h / b / f) * f); wb = Math.max(f, Math.floor(w / b / f) * f); }
      else if (hb * wb < mn) { const b = Math.sqrt(mn / (h * w)); hb = Math.ceil((h * b) / f) * f; wb = Math.ceil((w * b) / f) * f; }
      return [hb, wb];
    },
    qwen(w, h) { const r = T.smartResize(h, w); if (!r) return { err: 'rasio aspek > 200: processor resmi menolak (ValueError)' }; return { W: r[1], H: r[0], p: 16, m: 2, patch: (r[0] / 16) * (r[1] / 16), tok: (r[0] / 32) * (r[1] / 32) }; },
    gemma(w, h, budget = 280) {
      const p = 16, k = 3, maxP = budget * k * k, target = maxP * p * p, f = Math.sqrt(target / (h * w)), side = k * p;
      let th = Math.floor((f * h) / side) * side, tw = Math.floor((f * w) / side) * side;
      if (th === 0 && tw === 0) return { err: 'resize ke 0 × 0' };
      const maxSide = Math.floor(maxP / (k * k)) * side;
      let warn = '';
      if (th === 0) { th = side; tw = Math.min(Math.floor(w / h) * side, maxSide); warn = 'sisi pendek dipaksa 48 px'; }
      else if (tw === 0) { tw = side; th = Math.min(Math.floor(h / w) * side, maxSide); warn = 'sisi pendek dipaksa 48 px'; }
      if (th * tw > target) return { err: 'melebihi anggaran patch (processor resmi menolak)' };
      return { W: tw, H: th, p, m: k, patch: (th / p) * (tw / p), tok: ((th / p) * (tw / p)) / 9, warn };
    },
    smol(w, h, split = true) {
      if (!split) return { W: 512, H: 512, p: 16, m: 4, patch: 1024, tok: 64, ubin: 1, rows: 0, cols: 0 };
      const ar = w / h; let W, H;
      if (w >= h) { W = 2048; H = Math.trunc(2048 / ar); H += H % 2; } else { H = 2048; W = Math.trunc(2048 * ar); W += W % 2; }
      H = Math.max(H, 1); W = Math.max(W, 1);
      const ar2 = W / H; let W2, H2;
      if (W >= H) { W2 = Math.ceil(W / 512) * 512; H2 = Math.ceil(Math.trunc(W2 / ar2) / 512) * 512; }
      else { H2 = Math.ceil(H / 512) * 512; W2 = Math.ceil(Math.trunc(H2 * ar2) / 512) * 512; }
      let rows = 0, cols = 0, ubin = 1;
      if (H2 > 512 || W2 > 512) { rows = H2 / 512; cols = W2 / 512; ubin = rows * cols + 1; }
      return { W: W2, H: H2, p: 16, m: 4, rows, cols, ubin, patch: ubin * 1024, tok: ubin * 64 };
    },
    pixtral(w, h) {
      const L = 1540, unit = 28, ratio = Math.max(h / L, w / L);
      if (ratio > 1) { h = Math.floor(h / ratio); w = Math.floor(w / ratio); }
      const H2 = (Math.floor((h - 1) / unit) + 1) * unit, W2 = (Math.floor((w - 1) / unit) + 1) * unit, ht = H2 / unit, wt = W2 / unit;
      return { W: W2, H: H2, p: 14, m: 2, patch: (H2 / 14) * (W2 / 14), tok: ht * wt + ht, fitur: ht * wt, baris: ht };
    },
    clip(p = 32) { const g = 224 / p; return { W: 224, H: 224, p, m: 1, patch: g * g, tok: g * g + 1 }; },
    manual(w, h, p, m) { return { W: w, H: h, p, m, patch: T.nPatch(h, w, p), tok: T.nToken(h, w, p, m) }; },
    claudeRaw: (w, h) => Math.ceil(w / 28) * Math.ceil(h / 28),
    claudeResize(w, h, edge, budget) {
      const fits = (a, b) => Math.ceil(a / 28) * 28 <= edge && Math.ceil(b / 28) * 28 <= edge && T.claudeRaw(a, b) <= budget;
      if (fits(w, h)) return [w, h];
      if (h > w) { const r = T.claudeResize(h, w, edge, budget); return [r[1], r[0]]; }
      const ar = w / h; let lo = 1, hi = w;
      while (lo + 1 < hi) { const mid = Math.floor((lo + hi) / 2); if (fits(mid, Math.max(pyRound(mid / ar), 1))) lo = mid; else hi = mid; }
      return [lo, Math.max(pyRound(lo / ar), 1)];
    },
    claude(w, h, tier) { const [e, b] = tier === 'tinggi' ? [2576, 4784] : [1568, 1568], r = T.claudeResize(w, h, e, b); return { W: r[0], H: r[1], tok: T.claudeRaw(r[0], r[1]) }; },
    openai(w, h, budget = 2500, maxdim = 65535, mult = 1.2) {
      if (Math.max(w, h) > maxdim) { const s = maxdim / Math.max(w, h); w = Math.trunc(w * s); h = Math.trunc(h * s); }
      let patch = Math.ceil(w / 32) * Math.ceil(h / 32), rw = w, rh = h;
      if (patch > budget) {
        const sf = Math.sqrt((32 * 32 * budget) / (w * h)), adj = sf * Math.min(Math.floor((w * sf) / 32) / ((w * sf) / 32), Math.floor((h * sf) / 32) / ((h * sf) / 32));
        rw = Math.trunc(w * adj); rh = Math.trunc(h * adj); patch = Math.ceil(rw / 32) * Math.ceil(rh / 32);
      }
      return { W: rw, H: rh, patch, tok: Math.ceil(patch * mult) };
    },
    GEMINI_IMG: { default: 1120, low: 280, medium: 560, high: 1120, ultra_high: 2240 },
    GEMINI_FRAME: { default: 70, low: 70, medium: 70, high: 280, ultra_high: 70 },
    video: (fps, detik, perFrame, k = 1) => (fps * detik * perFrame) / k,
  });
  const TOK_PER_KATA = 1.46;

  /* =====================================================================
     HERO — rumah_matahari: 1.024 patch → 64 token → disisipkan → "sun" melihat sel (0,6) (data nyata SmolVLM)
     ===================================================================== */
  VAI.lab('hero-m34', (el) => {
    const A = art(), cv = document.createElement('canvas'), ctx = cv.getContext('2d');
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Animasi: gambar rumah dan matahari dipotong 1.024 patch, diringkas menjadi 64 token gambar, disisipkan ke deretan teks; kata sun paling memperhatikan sel di dekat matahari');
    el.appendChild(cv);
    let w = 400, h = 320, stage = 0, visible = true, im = null, col = null;
    // peta attention "sun" (posisi kata), rata-rata 30 layer x 9 head — sama dengan lab-atensi-lintas-modal
    const peta = attMap(A, A.S.query.indexOf(92), -1, -1), pk = argmax(peta);
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      if (!im) return;
      const th = Plot.theme(); ctx.clearRect(0, 0, w, h);
      const wide = w >= 520, pad = 14, side = Math.max(90, Math.min(wide ? h - 70 : w * 0.5, wide ? w * 0.42 : h - 150));
      const x0 = pad, y0 = 40;
      const judul = ['1 gambar = 1.024 patch 16 × 16', 'pixel shuffle 4 × 4 → 64 token', '64 soft token disisipkan di tempat <image>', 'kata "sun" memperhatikan sel (0,6)'][stage];
      Plot.text(ctx, judul, pad, 24, { theme: th, size: w < 420 ? 12.5 : 14, weight: 700, color: th.ink });
      ctx.drawImage(im, x0, y0, side, side);
      const c8 = side / 8, c32 = side / 32;
      ctx.save();
      if (stage === 0) { ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 0.6; ctx.beginPath(); for (let k = 0; k <= 32; k++) { ctx.moveTo(x0 + k * c32, y0); ctx.lineTo(x0 + k * c32, y0 + side); ctx.moveTo(x0, y0 + k * c32); ctx.lineTo(x0 + side, y0 + k * c32); } ctx.stroke(); }
      if (stage >= 1) { ctx.strokeStyle = 'rgba(17,17,17,0.8)'; ctx.lineWidth = 1.4; ctx.beginPath(); for (let k = 0; k <= 8; k++) { ctx.moveTo(x0 + k * c8, y0); ctx.lineTo(x0 + k * c8, y0 + side); ctx.moveTo(x0, y0 + k * c8); ctx.lineTo(x0 + side, y0 + k * c8); } ctx.stroke(); }
      if (stage === 3) { const mx = Math.max(...peta); for (let k = 0; k < 64; k++) { ctx.fillStyle = th.accent; ctx.globalAlpha = 0.65 * (peta[k] / mx); ctx.fillRect(x0 + (k % 8) * c8, y0 + Math.floor(k / 8) * c8, c8, c8); } ctx.globalAlpha = 1; ctx.strokeStyle = th.accent; ctx.lineWidth = 2.5; ctx.strokeRect(x0 + (pk % 8) * c8 + 1, y0 + Math.floor(pk / 8) * c8 + 1, c8 - 2, c8 - 2); }
      ctx.restore();
      const info = [['512 × 512 piksel', 'patch 16 × 16 px', '32 × 32 = 1.024 patch', '768 angka per patch'], ['blok 4 × 4 patch → 1 token', '8 × 8 = 64 token', 'Linear 12.288 → 576'], ['64 soft token gambar', 'menggantikan <image>', 'prompt + jawaban = 94 token'], ['kata "sun" → sel (0,6)', 'sel itu 28% matahari', 'peta: rata-rata 30 layer × 9 head']][stage];
      if (!wide || stage === 0) { const ix = wide ? x0 + side + 22 : x0 + side + 14, iw = w - ix - pad; info.forEach((t, i) => Plot.text(ctx, Plot.fitText(ctx, [t, cut(t, 18)], iw, { size: 12, theme: th }), ix, y0 + 14 + i * 19, { theme: th, size: 12, weight: i === 0 ? 650 : 500, color: i === 0 ? th.ink : th.ink2 })); }
      // pita 64 token
      const rx = wide ? x0 + side + 22 : pad, ry = wide ? y0 : y0 + side + 16, rw = wide ? w - rx - pad : w - 2 * pad;
      if (stage >= 1) {
        const n = 64, cols = wide ? 16 : 32, sq = Math.max(5, Math.min(14, Math.floor((rw - (cols - 1) * 2) / cols)));
        for (let k = 0; k < n; k++) { ctx.fillStyle = col[k]; ctx.fillRect(rx + (k % cols) * (sq + 2), ry + Math.floor(k / cols) * (sq + 2), sq, sq); if (stage === 3 && k === pk) { ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.strokeRect(rx + (k % cols) * (sq + 2) - 1, ry + Math.floor(k / cols) * (sq + 2) - 1, sq + 2, sq + 2); } }
        const rows = Math.ceil(n / cols), yy = ry + rows * (sq + 2) + 16;
        Plot.text(ctx, '64 vektor × 576 dimensi', rx, yy, { theme: th, size: 12, mono: true, color: th.cyan });
        if (stage >= 2) {
          const toks = [['User:', 'y'], ['<image>×64', 'c'], ['Describe this image…', 'y'], ['Assistant:', 'y'], ['…a house and the', 'y'], ['sun', 'a']];
          let tx = rx, ty = yy + 22; ctx.font = `500 11.5px ${th.mono}`;
          toks.forEach(([s, k]) => { const tw = ctx.measureText(s).width + 10; if (tx + tw > rx + rw) { tx = rx; ty += 24; } const cc = k === 'c' ? th.cyan : k === 'a' ? th.accent : th.yellow; ctx.globalAlpha = 0.2; ctx.fillStyle = cc; Plot.rrect(ctx, tx, ty - 14, tw, 20, 4); ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = cc; ctx.lineWidth = stage === 3 && k === 'a' ? 2 : 1; Plot.rrect(ctx, tx + 0.5, ty - 13.5, tw - 1, 19, 4); ctx.stroke(); ctx.fillStyle = th.ink; ctx.fillText(s, tx + 5, ty); tx += tw + 5; });
        }
      }
      const foot = ['p = 16 px · 32 × 32 kisi · encoder ViT 12 layer', 'SmolVLM-256M: 64 token tanpa ubin, 1.088 dengan ubin', 'dimensi sama dengan kata, norma ±47 kali lebih besar', `massa attention ke gambar hanya ${nf(0.0973, 4)} (±10%)`][stage];
      Plot.text(ctx, foot, pad, h - 10, { theme: th, size: 11.5, color: th.muted });
    };
    const next = () => { if (!visible || reduced()) return; stage = (stage + 1) % 4; draw(); };
    withImg('rumah_matahari', (img) => { im = img; col = cellColors(img, 8, 8); size(); draw(); });
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; }).observe(el);
    window.addEventListener('vai:theme', draw);
    if (reduced()) stage = 3;
    setInterval(next, 2800);
  }, { eager: true });

  /* =====================================================================
     LAB 34.1 — Gambar → Patch → Token
     ===================================================================== */
  const KONFIG = () => { const K = VAI.assets['konfig-model']; return K ? K.paket_konfigurasi.model : []; };
  /** p dan m dibaca dari config.json resmi di aset konfig-model (fallback ke nilai riset bila aset tidak ada) */
  const cfgVision = (id) => { const m = KONFIG().find((x) => x.id === id); return m && m.config && m.config.vision_config ? { vc: m.config.vision_config, top: m.config, repo: m.repo } : null; };
  M34.hitungSkema = (preset, w, h, o = {}) => {
    switch (preset) {
      case 'qwen': return T.qwen(w, h);
      case 'smol1': return T.smol(w, h, true);
      case 'smol0': return T.smol(w, h, false);
      case 'gemma': return T.gemma(w, h, o.budget || 280);
      case 'pixtral': return T.pixtral(w, h);
      case 'clip32': return T.clip(32);
      default: return T.manual(w, h, o.p || 16, o.m || 2);
    }
  };
  VAI.lab('lab-patch-token', (el) => {
    const { c, r } = kit(el);
    const st = { img: 'rumah_matahari', up: null, upW: 0, upH: 0, im: null, res: null };
    const qcfg = cfgVision('qwen3.5-397b-a17b'), gcfg = cfgVision('gemma-4-e2b-it'), pcfg = cfgVision('mistral-large-4');
    const cfgNote = {
      qwen: qcfg ? `config.json ${qcfg.repo}: patch_size ${qcfg.vc.patch_size}, spatial_merge_size ${qcfg.vc.spatial_merge_size}` : '',
      gemma: gcfg ? `config.json ${gcfg.repo}: patch_size ${gcfg.vc.patch_size}, pooling_kernel_size ${gcfg.vc.pooling_kernel_size}` : '',
      pixtral: pcfg ? `config.json ${pcfg.repo}: patch_size ${pcfg.vc.patch_size}, spatial_merge_size ${pcfg.top.spatial_merge_size}` : '',
    };
    let pImg = null, pPita = null;
    const dims = () => {
      if (st.img === 'unggah' && st.up && c('size').value === 'asli') return [st.upW, st.upH];
      const v = c('size').value;
      if (v === 'kustom') return [+c('w').value, +c('h').value];
      if (v === 'asli') return [st.upW || 512, st.upH || 512];
      const [a, b] = v.split('x').map(Number); return [a, b];
    };
    /** layout gambar terproses: daftar kotak tampil {x, y, w, h, kind: 'utama'|'global', W, H, grid} */
    pImg = Plot.mount(r('img'), ({ ctx, w, theme }) => {
      if (!st.res || !st.im) return;
      const R = st.res, th = theme;
      if (R.err) { Plot.text(ctx, R.err, 12, 30, { theme: th, size: 13, color: th.red }); return; }
      const narrow = w < 560, maxH = narrow ? 300 : 420, preset = st.preset;
      const srcW = st.im.naturalWidth || st.im.width, srcH = st.im.naturalHeight || st.im.height;
      const drawBox = (x, y, dw, dh, Wp, Hp, p, unit, opt = {}) => {
        ctx.save();
        if (opt.crop) ctx.drawImage(st.im, opt.crop[0], opt.crop[1], opt.crop[2], opt.crop[3], x, y, dw, dh); else ctx.drawImage(st.im, 0, 0, srcW, srcH, x, y, dw, dh);
        const sP = (p * dw) / Wp, sT = (unit * dw) / Wp;
        if (sP >= 3) { ctx.strokeStyle = 'rgba(255,255,255,0.45)'; ctx.lineWidth = 0.6; ctx.beginPath(); for (let gx = 0; gx <= Wp + 0.01; gx += p) { const X = x + (gx * dw) / Wp; ctx.moveTo(X, y); ctx.lineTo(X, y + dh); } for (let gy = 0; gy <= Hp + 0.01; gy += p) { const Y = y + (gy * dh) / Hp; ctx.moveTo(x, Y); ctx.lineTo(x + dw, Y); } ctx.stroke(); }
        if (sT >= 4) { ctx.strokeStyle = th.accent; ctx.globalAlpha = sT >= 12 ? 1 : 0.75; ctx.lineWidth = sT >= 12 ? 1.6 : 0.8; ctx.beginPath(); const nX = Math.floor(Wp / unit), nY = Math.floor(Hp / unit); for (let k = 0; k <= nX; k++) { const X = x + (k * unit * dw) / Wp; ctx.moveTo(X, y); ctx.lineTo(X, y + (nY * unit * dh) / Hp); } for (let k = 0; k <= nY; k++) { const Y = y + (k * unit * dh) / Hp; ctx.moveTo(x, Y); ctx.lineTo(x + (nX * unit * dw) / Wp, Y); } ctx.stroke(); ctx.globalAlpha = 1; }
        if (opt.sisa) { const ux = (Math.floor(Wp / unit) * unit * dw) / Wp, uy = (Math.floor(Hp / unit) * unit * dh) / Hp; ctx.fillStyle = th.red; ctx.globalAlpha = 0.28; if (ux < dw - 0.5) ctx.fillRect(x + ux, y, dw - ux, dh); if (uy < dh - 0.5) ctx.fillRect(x, y + uy, ux, dh - uy); ctx.globalAlpha = 1; }
        if (opt.baris) { ctx.fillStyle = th.muted; ctx.font = `600 ${Math.max(8, Math.min(12, sT * 0.8))}px ${th.mono}`; ctx.textAlign = 'left'; const nY = Hp / unit; if (sT >= 6) for (let k = 0; k < nY; k++) ctx.fillText('↵', x + dw + 3, y + ((k + 0.75) * unit * dh) / Hp); }
        if (c('order').checked && sT >= 16) { ctx.font = `600 ${Math.min(11, sT * 0.36)}px ${th.mono}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; const nX = Math.floor(Wp / unit), nY = Math.floor(Hp / unit); for (let k = 0; k < nX * nY; k++) { const X = x + (((k % nX) + 0.5) * unit * dw) / Wp, Y = y + ((Math.floor(k / nX) + 0.5) * unit * dh) / Hp; ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(0,0,0,0.75)'; ctx.strokeText(String(k + (opt.offset || 0)), X, Y); ctx.fillStyle = '#fff'; ctx.fillText(String(k + (opt.offset || 0)), X, Y); } }
        ctx.strokeStyle = th.line2; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, dw - 1, dh - 1);
        ctx.restore();
      };
      const pad = 8, top = 22;
      if (preset === 'smol1' && R.ubin > 1) {
        const gW = narrow ? 0 : 116, availW = w - 2 * pad - gW - (gW ? 18 : 0), s = Math.min(availW / R.W, (maxH - (narrow ? 120 : 0)) / R.H), dw = R.W * s, dh = R.H * s;
        drawBox(pad, top, dw, dh, R.W, R.H, 16, 64, {});
        ctx.save(); ctx.strokeStyle = th.yellow; ctx.lineWidth = 2.4; ctx.beginPath(); for (let k = 0; k <= R.cols; k++) { const X = pad + (k * 512 * dw) / R.W; ctx.moveTo(X, top); ctx.lineTo(X, top + dh); } for (let k = 0; k <= R.rows; k++) { const Y = top + (k * 512 * dh) / R.H; ctx.moveTo(pad, Y); ctx.lineTo(pad + dw, Y); } ctx.stroke(); ctx.restore();
        Plot.text(ctx, `${R.cols} × ${R.rows} ubin 512 px (garis kuning) · ${R.W} × ${R.H} px`, pad, 15, { theme: th, size: 12, color: th.ink2 });
        const gs = narrow ? 96 : gW, gx = narrow ? pad : pad + dw + 18, gy = narrow ? top + dh + 26 : top + 18;
        drawBox(gx, gy, gs, gs, 512, 512, 16, 64, { offset: (R.ubin - 1) * 64 });
        Plot.text(ctx, 'global', gx, gy - 6, { theme: th, size: 11.5, color: th.ink2 });
        Plot.text(ctx, '512² · 64 token', gx, gy + gs + 14, { theme: th, size: 11, color: th.muted });
        const need = narrow ? Math.ceil(top + dh + 26 + gs + 24) : Math.ceil(Math.max(top + dh, gy + gs + 18) + 8);
        if (Math.abs(need - pImg.h) > 2) requestAnimationFrame(() => pImg.setHeight(need));
        return;
      }
      let crop = null, unit = R.p * R.m;
      if (preset === 'clip32') { const sq = Math.min(srcW, srcH); crop = [(srcW - sq) / 2, (srcH - sq) / 2, sq, sq]; unit = R.p; }
      const extra = preset === 'pixtral' ? 16 : 0, s = Math.min((w - 2 * pad - extra) / R.W, maxH / R.H), dw = Math.max(8, R.W * s), dh = Math.max(8, R.H * s);
      drawBox(pad, top, dw, dh, R.W, R.H, R.p, unit, { crop, sisa: preset === 'manual', baris: preset === 'pixtral' });
      const ket = preset === 'clip32' ? `dipotong tengah lalu 224 × 224 px · ${224 / R.p} × ${224 / R.p} patch + [CLS]` : preset === 'manual' ? `${R.W} × ${R.H} px tanpa resize · merah = piksel sisa yang terbuang` : preset === 'smol0' ? 'diregangkan ke 512 × 512 px · 8 × 8 token' : `${ni(R.W)} × ${ni(R.H)} px sesudah resize`;
      Plot.text(ctx, ket, pad, 15, { theme: th, size: 12, color: th.ink2 });
      if ((R.p * dw) / R.W < 3) Plot.text(ctx, 'kisi patch terlalu rapat untuk digambar', pad + 4, top + dh - 6, { theme: th, size: 11, color: '#fff' });
      const need = Math.ceil(top + dh + 8);
      if (Math.abs(need - pImg.h) > 2) requestAnimationFrame(() => pImg.setHeight(need));
    }, { height: 300 });
    pPita = Plot.mount(r('pita'), ({ ctx, w, theme }) => {
      if (!st.res || !st.im || st.res.err) return;
      const th = theme, list = st.pita || [], N = list.length, maxShow = 2048, n = Math.min(N, maxShow);
      const sq = N <= 400 ? 11 : N <= 1200 ? 8 : 6, gap = 1, cols = Math.max(8, Math.floor((w - 16) / (sq + gap)));
      Plot.text(ctx, `pita token: ${ni(st.res.tok)} token${N > maxShow ? ` (ditampilkan ${ni(maxShow)})` : ''}`, 8, 15, { theme: th, size: 12, color: th.ink2 });
      for (let k = 0; k < n; k++) { const it = list[k], x = 8 + (k % cols) * (sq + gap), y = 24 + Math.floor(k / cols) * (sq + gap); ctx.fillStyle = it.c; ctx.fillRect(x, y, sq, sq); if (it.k) { ctx.strokeStyle = it.k === 'cls' ? th.accent : th.muted; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, sq - 1, sq - 1); } }
      const rows = Math.ceil(n / cols), yEnd = 24 + rows * (sq + gap);
      if (N > maxShow) Plot.text(ctx, `+${ni(N - maxShow)} token lagi`, 8, yEnd + 14, { theme: th, size: 12, color: th.accent, weight: 650 });
      const need = Math.ceil(yEnd + (N > maxShow ? 22 : 8));
      if (Math.abs(need - pPita.h) > 2) requestAnimationFrame(() => pPita.setHeight(need));
    }, { height: 90 });
    /** pita token: warna rata-rata wilayah tiap token, urutan seperti yang dibaca LLM */
    const buatPita = (R, preset) => {
      const im = st.im, out = [];
      if (R.err) return out;
      if (preset === 'smol1' && R.ubin > 1) {
        const gw = R.W / 64, gh = R.H / 64, cc = cellColors(im, gw, gh);
        for (let tr = 0; tr < R.rows; tr++) for (let tc = 0; tc < R.cols; tc++) for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) out.push({ c: cc[(tr * 8 + y) * gw + tc * 8 + x] });
        cellColors(im, 8, 8).forEach((cl) => out.push({ c: cl, k: 'g' }));
        return out;
      }
      if (preset === 'clip32') { const sw = im.naturalWidth, sh = im.naturalHeight, sq = Math.min(sw, sh), g = 224 / R.p; out.push({ c: 'rgba(0,0,0,0)', k: 'cls' }); cellColors(im, g, g, [(sw - sq) / 2, (sh - sq) / 2, sq, sq]).forEach((cl) => out.push({ c: cl })); return out; }
      const unit = R.p * R.m, gw = Math.floor(R.W / unit), gh = Math.floor(R.H / unit);
      if (!gw || !gh) return out;
      const sw = im.naturalWidth, sh = im.naturalHeight, crop = preset === 'manual' ? [0, 0, (gw * unit * sw) / R.W, (gh * unit * sh) / R.H] : null;
      const cc = cellColors(im, gw, gh, crop);
      for (let y = 0; y < gh; y++) { for (let x = 0; x < gw; x++) out.push({ c: cc[y * gw + x] }); if (preset === 'pixtral') out.push({ c: 'rgba(0,0,0,0)', k: 'brk' }); }
      return out;
    };
    const compute = () => {
      if (!st.im) return;
      const preset = c('preset').value, [w, h] = dims();
      st.preset = preset;
      show(r('upbox'), c('img').value === 'unggah');
      show(r('budgetbox'), preset === 'gemma');
      show(r('pbox'), preset === 'manual'); show(r('mbox'), preset === 'manual');
      show(r('wbox'), c('size').value === 'kustom'); show(r('hbox'), c('size').value === 'kustom');
      setOut(c('w'), ni(+c('w').value) + ' px'); setOut(c('h'), ni(+c('h').value) + ' px'); setOut(c('p'), c('p').value + ' px');
      const R = M34.hitungSkema(preset, w, h, { budget: +c('budget').value, p: +c('p').value, m: +segVal(c('m')) || 2 });
      st.res = R; st.pita = buatPita(R, preset);
      pImg.redraw(); pPita.redraw();
      if (R.err) { r('out').innerHTML = stat('—', 'token') + `<p class="small muted mb0" style="flex-basis:100%">${esc(R.err)}</p>`; return; }
      const skala = preset === 'clip32' ? 224 / Math.min(w, h) : preset === 'smol0' ? null : preset === 'manual' ? 1 : Math.sqrt((R.W * R.H) / (w * h));
      const skalaTxt = skala == null ? 'diregangkan ke 512²' : R.W === w && R.H === h ? 'tanpa resize' : Math.abs(skala - 1) < 0.02 ? 'dibulatkan ke kelipatan ' + (preset === 'gemma' ? 48 : R.p * R.m) : (skala > 1 ? 'diperbesar ×' : 'diperkecil ×') + nfx(skala, 2) + (preset === 'clip32' ? ', sisi pendek' : ', setara luas');
      const extra = preset === 'smol1' ? (R.ubin > 1 ? `${R.cols * R.rows} ubin + 1 global` : '1 gambar') : preset === 'pixtral' ? `${ni(R.fitur)} fitur + ${R.baris} token baris` : preset === 'clip32' ? `${R.patch} patch + 1 [CLS]` : preset === 'gemma' ? `anggaran ${ni(+c('budget').value)}` : `p = ${R.p}, m = ${R.m}`;
      r('out').innerHTML = stat(ni(R.patch), 'patch sebelum digabung') + stat(ni(R.tok), 'token gambar ke LLM', 'acc') + stat('±' + ni(R.tok / TOK_PER_KATA), 'setara kata Indonesia', 'cyan') + stat(`${ni(R.W)} × ${ni(R.H)}`, `px sesudah proses (${skalaTxt})`) + stat(extra, 'rincian') +
        `<p class="small muted mb0" style="flex-basis:100%">Gambar asli ${ni(w)} × ${ni(h)} px. ${cfgNote[preset] ? esc(cfgNote[preset]) + '. ' : ''}${R.warn ? esc(R.warn) + '. ' : ''}Setara kata = token ÷ 1,46 (tokenizer Qwen3.5, teks Indonesia NTREX).</p>`;
    };
    const loadImg = () => {
      const v = c('img').value;
      st.img = v;
      if (v === 'unggah') { if (st.up) { st.im = st.up; compute(); } else { show(r('upbox'), true); } return; }
      withImg(v, (im) => { st.im = im; compute(); });
    };
    c('file').addEventListener('change', () => {
      const f = c('file').files && c('file').files[0]; if (!f) return;
      const fr = new FileReader();
      fr.onload = () => { const im = new Image(); im.onload = () => { st.up = im; st.upW = im.naturalWidth; st.upH = im.naturalHeight; let o = c('size').querySelector('option[value=asli]'); if (!o) { o = document.createElement('option'); o.value = 'asli'; c('size').appendChild(o); } o.textContent = `asli: ${im.naturalWidth} × ${im.naturalHeight}`; c('size').value = 'asli'; st.im = im; compute(); }; im.onerror = () => VAI.toast('Berkas tidak bisa dibaca sebagai gambar.'); im.src = fr.result; };
      fr.readAsDataURL(f);
    });
    c('img').addEventListener('change', loadImg);
    el.addEventListener('change', (e) => { if (e.target !== c('img') && e.target !== c('file')) compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 30));
    show(r('upbox'), false);
    loadImg();
  });

  /* =====================================================================
     LAB 34.2 — Matriks kemiripan gambar–teks (CLIP LAION ViT-B/32, vektor nyata)
     ===================================================================== */
  const NAMA_GAMBAR = ['lingkaran_merah', 'kotak_biru', 'segitiga_hijau', 'rumah_matahari', 'tujuh_titik', 'teks_halo', 'grafik_batang'];
  /** label benar per gambar (indeks bank label): caption Inggris + Indonesia, ditambah warna/bentuk yang tepat */
  const BENAR = [[0, 7, 18, 22, 26], [1, 8, 19, 23, 27], [2, 9, 20, 24, 28], [3, 10], [4, 11, 19, 23, 26], [5, 12], [6, 13, 21, 25]];
  const PRESET_LABEL = { inggris: [0, 1, 2, 3, 4, 5, 6], indonesia: [7, 8, 9, 10, 11, 12, 13], campur: [...Array(18).keys()], warna: [18, 19, 20, 21], bentuk: [26, 27, 28] };
  M34.cosClip = () => { const A = art(), d = A.dim, nT = A.C.labels.length, S = []; for (let i = 0; i < 7; i++) { const row = new Float64Array(nT); for (let j = 0; j < nT; j++) { let s = 0; for (let k = 0; k < d; k++) s += A.clipImg[i * d + k] * A.clipTxt[j * d + k]; row[j] = s; } S.push(row); } return S; };
  const softmaxRow = (z) => { const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  const sigm = (x) => 1 / (1 + Math.exp(-x));
  M34.zeroShot = (S, aktif, s = 100) => S.map((row, i) => { const p = softmaxRow(aktif.map((j) => s * row[j])); let b = 0; for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k; return { i, p, arg: aktif[b], benar: BENAR[i].includes(aktif[b]), adaBenar: aktif.some((j) => BENAR[i].includes(j)) }; });
  VAI.lab('lab-kemiripan-gambar-teks', (el) => {
    const { c, r } = kit(el), A = art(), L = A.C.labels, S = M34.cosClip(), grp = A.C.kelompok;
    const st = { aktif: PRESET_LABEL.inggris.slice(), row: 3, cell: null };
    let pM = null, pB = null, geo = null;
    const thumbs = {}; NAMA_GAMBAR.forEach((n) => withImg(n, (im) => { thumbs[n] = im; if (pM) pM.redraw(); }));
    const GRUP = [['inggris', 'Caption Inggris'], ['indonesia', 'Caption Indonesia'], ['pengecoh', 'Pengecoh'], ['warna_en', 'Warna (Inggris)'], ['warna_id', 'Warna (Indonesia)'], ['bentuk', 'Bentuk']];
    r('chips').innerHTML = GRUP.map(([g, judul]) => `<div class="m34-grp">${judul}</div>` + L.slice(grp[g][0], grp[g][1]).map((lab, k) => `<label data-j="${grp[g][0] + k}"><input type="checkbox" data-lab="${grp[g][0] + k}">${esc(lab)}</label>`).join('')).join('');
    r('chips').style.display = 'block';
    const syncChips = () => { r('chips').querySelectorAll('label[data-j]').forEach((lb) => { const j = +lb.dataset.j, on = st.aktif.includes(j); lb.classList.toggle('on', on); lb.querySelector('input').checked = on; }); };
    pM = Plot.mount(r('mat'), ({ ctx, w, theme }) => {
      const th = theme, K = st.aktif.length, mode = segVal(c('mode')), t = +c('t').value, b = +c('b').value;
      if (!K) { Plot.text(ctx, 'Pilih minimal satu label.', 12, 30, { theme: th, size: 13, color: th.muted }); geo = null; return; }
      const thW = 46, x0 = 8 + thW, ls = w < 480 ? 10 : 11;
      ctx.save(); ctx.font = `500 ${ls}px ${th.mono}`; const maxLab = Math.max(...st.aktif.map((j) => ctx.measureText(cut(L[j], 20)).width)); ctx.restore();
      const cw0 = Math.min(90, (w - x0 - 8) / K), rot = cw0 < maxLab + 6, cw = rot ? Math.max(12, Math.min(90, (w - x0 - 6 - 0.71 * maxLab) / K + 0.5 * cw0 / K)) : cw0, labH = rot ? Math.min(118, Math.ceil(maxLab * 0.72 + 14)) : 18, y0 = labH + 6, rh = Math.max(26, Math.min(40, cw * 0.9));
      const val = (i, j) => (mode === 'sigmoid' ? sigm(t * S[i][j] + b) : S[i][j]);
      let mn = Infinity, mx = -Infinity; for (let i = 0; i < 7; i++) for (const j of st.aktif) { const v = val(i, j); mn = Math.min(mn, v); mx = Math.max(mx, v); }
      if (mode === 'sigmoid') { mn = 0; mx = 1; }
      for (let i = 0; i < 7; i++) {
        const y = y0 + i * rh, im = thumbs[NAMA_GAMBAR[i]];
        if (im) ctx.drawImage(im, 8, y + 2, Math.min(thW - 8, rh - 4), Math.min(thW - 8, rh - 4));
        let best = st.aktif[0]; for (const j of st.aktif) if (S[i][j] > S[i][best]) best = j;
        st.aktif.forEach((j, q) => {
          const v = val(i, j), u = (v - mn) / (mx - mn || 1), x = x0 + q * cw;
          ctx.fillStyle = Plot.rgb(Plot.cmap('viridis', Math.max(0, Math.min(1, u)))); ctx.fillRect(x, y, Math.ceil(cw), Math.ceil(rh));
          if (cw >= 36) Plot.text(ctx, mode === 'sigmoid' ? nf(v, 3) : nf(v, 3), x + cw / 2, y + rh / 2 + 4, { theme: th, size: 10.5, align: 'center', mono: true, color: u > 0.6 ? '#111' : '#f5f5f5' });
          if (j === best) { ctx.strokeStyle = BENAR[i].includes(j) ? th.green : th.red; ctx.lineWidth = 2.2; ctx.strokeRect(x + 1.5, y + 1.5, cw - 3, rh - 3); }
          if (st.cell && st.cell[0] === i && st.cell[1] === j) { ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.setLineDash([3, 2]); ctx.strokeRect(x + 3.5, y + 3.5, cw - 7, rh - 7); ctx.setLineDash([]); }
        });
        if (i === st.row) { ctx.strokeStyle = th.accent; ctx.lineWidth = 1.5; ctx.strokeRect(6.5, y + 0.5, thW - 3, rh - 1); }
      }
      ctx.save(); ctx.font = `500 ${ls}px ${th.mono}`; ctx.fillStyle = th.ink2;
      st.aktif.forEach((j, q) => { const x = x0 + q * cw + cw / 2; if (rot) { ctx.save(); ctx.translate(x - 2, y0 - 5); ctx.rotate(-Math.PI / 4); ctx.textAlign = 'left'; ctx.fillText(cut(L[j], 20), 0, 0); ctx.restore(); } else { ctx.textAlign = 'center'; ctx.fillText(cut(L[j], 20), x, y0 - 6); } });
      ctx.restore();
      geo = { x0, y0, cw, rh };
      const need = Math.ceil(y0 + 7 * rh + 8);
      if (pM && Math.abs(need - pM.h) > 2) requestAnimationFrame(() => pM.setHeight(need));
    }, { height: 330 });
    pB = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      const th = theme, K = st.aktif.length; if (!K) return;
      const mode = segVal(c('mode')), s = +c('s').value, t = +c('t').value, b = +c('b').value, i = st.row;
      const vals = mode === 'sigmoid' ? st.aktif.map((j) => sigm(t * S[i][j] + b)) : softmaxRow(st.aktif.map((j) => s * S[i][j]));
      const items = st.aktif.map((j, q) => ({ label: cut(L[j], w < 480 ? 14 : 22), value: vals[q], color: BENAR[i].includes(j) ? th.green : th.violet })).sort((a, b2) => b2.value - a.value).slice(0, 7);
      Plot.text(ctx, `${mode === 'sigmoid' ? 'σ(t·S + b) per label (tidak berjumlah 1)' : `peluang zero-shot, skala s = ${s}`} · ${NAMA_GAMBAR[i]}`, 8, 15, { theme: th, size: 12, weight: 650, color: th.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w - 4, y0: 24, y1: 24 + items.length * 24 }, items, { max: 1, labelW: w < 480 ? 112 : 170, rowH: 20, gap: 4, fmt: (v) => nf(v, 3), theme: th });
      const need = 30 + items.length * 24 + 6;
      if (pB && Math.abs(need - pB.h) > 2) requestAnimationFrame(() => pB.setHeight(need));
    }, { height: 200 });
    const info = () => {
      if (!st.cell) { r('info').innerHTML = `<p class="small muted mb0">Klik sel heatmap untuk rinciannya. Klik gambar di kiri untuk memilih baris batang peluang. Bingkai hijau = argmax benar, merah = salah.</p>`; return; }
      const [i, j] = st.cell, s = +c('s').value, t = +c('t').value, b = +c('b').value, p = softmaxRow(st.aktif.map((q) => s * S[i][q]))[st.aktif.indexOf(j)];
      r('info').innerHTML = `<h4>${esc(NAMA_GAMBAR[i])} × "${esc(L[j])}"</h4><table class="m34-nb"><tr><td>cosine S</td><td class="n">${nf(S[i][j], 4)}</td></tr><tr><td>logit s·S (s = ${s})</td><td class="n">${nf(s * S[i][j], 2)}</td></tr><tr><td>peluang softmax baris</td><td class="n">${p == null || isNaN(p) ? '—' : nf(p, 4)}</td></tr><tr><td>σ(t·S + b), t = ${t}, b = ${nfx(b, 1)}</td><td class="n">${nf(sigm(t * S[i][j] + b), 4)}</td></tr><tr><td>label benar untuk gambar ini?</td><td class="n">${BENAR[i].includes(j) ? 'ya' : 'tidak'}</td></tr></table>`;
    };
    const compute = () => {
      const mode = segVal(c('mode'));
      show(r('sbox'), mode === 'softmax'); show(r('tbox'), mode === 'sigmoid'); show(r('bbox'), mode === 'sigmoid');
      setOut(c('b'), nfx(+c('b').value, 1)); setOut(c('s'), c('s').value); setOut(c('t'), c('t').value);
      syncChips(); pM.redraw(); pB.redraw(); info();
      const K = st.aktif.length;
      if (!K) { r('out').innerHTML = stat('—', 'akurasi zero-shot') + stat('0', 'label aktif'); return; }
      const zs = M34.zeroShot(S, st.aktif, +c('s').value), dinilai = zs.filter((z) => z.adaBenar), benar = dinilai.filter((z) => z.benar).length;
      let html = stat(dinilai.length ? `${benar}/${dinilai.length}` : '—', `akurasi zero-shot (gambar yang punya label benar)`, 'acc') + stat(K, 'label aktif');
      if (mode === 'sigmoid') { const t = +c('t').value, b = +c('b').value; let n5 = 0; for (let i = 0; i < 7; i++) for (const j of st.aktif) if (sigm(t * S[i][j] + b) > 0.5) n5++; html += stat(`${n5}/${7 * K}`, 'sel dengan σ > 0,5', 'cyan'); }
      else { const pb = dinilai.map((z) => Math.max(...st.aktif.map((j, q) => (BENAR[z.i].includes(j) ? z.p[q] : 0)))); html += stat(pb.length ? nf(pb.reduce((a, b) => a + b, 0) / pb.length, 3) : '—', 'rata-rata p(label benar terbaik)', 'cyan'); }
      const salah = zs.filter((z) => z.adaBenar && !z.benar).map((z) => `${NAMA_GAMBAR[z.i]} → "${L[z.arg]}"`);
      html += `<p class="small muted mb0" style="flex-basis:100%">${K === 1 ? 'Zero-shot butuh minimal dua pilihan: dengan satu label peluangnya selalu 1. ' : ''}${salah.length ? 'Salah: ' + esc(salah.join('; ')) + '. ' : ''}${mode === 'sigmoid' ? 'Mode sigmoid adalah ilustrasi: model ini dilatih dengan loss softmax (CLIP), bukan sigmoid.' : 'logit_scale model = 100; cosine diagonal kecil (modality gap), tetapi peringkatnya yang menentukan.'}</p>`;
      r('out').innerHTML = html;
    };
    r('mat').addEventListener('click', (e) => {
      if (!geo) return; const p = pM.pos(e), q = Math.floor((p.x - geo.x0) / geo.cw), i = Math.floor((p.y - geo.y0) / geo.rh);
      if (i >= 0 && i < 7 && p.x < geo.x0) { st.row = i; st.cell = null; compute(); return; }
      if (i >= 0 && i < 7 && q >= 0 && q < st.aktif.length) { st.cell = [i, st.aktif[q]]; st.row = i; compute(); }
    });
    r('chips').addEventListener('change', (e) => { const j = +e.target.dataset.lab; if (isNaN(j)) return; if (e.target.checked) { if (!st.aktif.includes(j)) st.aktif.push(j); } else st.aktif = st.aktif.filter((x) => x !== j); st.aktif.sort((a, b) => a - b); if (st.cell && !st.aktif.includes(st.cell[1])) st.cell = null; compute(); });
    el.addEventListener('change', (e) => { if (e.target === c('preset')) { st.aktif = PRESET_LABEL[segVal(c('preset'))].slice(); st.cell = null; } if (e.target.closest && e.target.closest('[data-role=chips]')) return; compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 20));
    compute();
  });

  /* =====================================================================
     LAB 34.3 — Dua modalitas, satu ruang (3D): PCA praterhitung SmolVLM, 31 layer
     ===================================================================== */
  const WARNA_PETA = { sun: [0], Sun: [1], door: [2], house: [3], roof: [4], grass: [5], sky: [6], Sky: [7] };
  /** peluang logit lens kata sasaran di sel k pada layer L (gabungan varian huruf besar/kecil) */
  M34.lensP = (L, k, kata) => { const A = art(), idx = WARNA_PETA[kata], n = A.S.sasaran.length; let s = 0; idx.forEach((j) => { s += A.lensSas[(L * 64 + k) * n + j] / 65535; }); return s; };
  M34.lensPRaw = (L, k, j) => { const A = art(); return A.lensSas[(L * 64 + k) * A.S.sasaran.length + j] / 65535; };
  const komp = (A, k) => A.S.wilayah.map((nm, q) => (A.S.komposisi[k][q] ? `${nm} ${A.S.komposisi[k][q]}%` : '')).filter(Boolean).join(', ');
  VAI.lab('lab-projector-3d', (el) => {
    const { c, r } = kit(el), A = art(), S = A.S;
    const host = el.querySelector('.v3-host'), narrow = () => (host.clientWidth || 400) < 560;
    const v = V3.create(host, { height: narrow() ? 380 : 600, camera: [3.2, 2.2, 3.6], grid: false, help: 'Seret: putar · Scroll: zoom · Klik titik cyan: pilih token gambar' });
    const st = { L: 0, mode: 'dinormalisasi', sel: 14, sph: null, labels: [], box: null };
    const teks = S.token.slice(S.posisi_teks[0], S.posisi_teks[1] + 1);
    const KATA_LABEL0 = [' house', ' sun', ' door', ' roof', ' grass', ' the'];
    const mean0 = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    const view = () => {
      const key = st.L === 0 ? `0_${st.mode}` : `${st.L}_dinormalisasi`, P = S.pca[key];
      const pts = P.xyz, n = pts.length; let s2 = 0; const mu = [0, 0, 0];
      pts.forEach((p) => { for (let j = 0; j < 3; j++) mu[j] += p[j] / n; });
      pts.forEach((p) => { for (let j = 0; j < 3; j++) s2 += (p[j] - mu[j]) ** 2; });
      const sc = 1.7 / Math.sqrt(s2 / n / 3 || 1);
      return { P, key, xyz: pts.map((p) => [(p[0] - mu[0]) * sc, (p[1] - mu[1]) * sc, (p[2] - mu[2]) * sc]), cmp: st.L === 0 ? S.kata : teks.map((t) => t.replace(/Ġ/g, ' ').replace(/Ċ/g, '\n')) };
    };
    const thumbIm = { im: null };
    let pT = null, pK = null;
    pT = Plot.mount(r('thumb'), ({ ctx, w, theme }) => {
      if (!thumbIm.im) return;
      const th = theme, side = Math.min(w - 4, 240), x0 = (w - side) / 2, y0 = 4, cs = side / 8, peta = c('peta').value;
      ctx.drawImage(thumbIm.im, x0, y0, side, side);
      const vals = []; for (let k = 0; k < 64; k++) vals.push(peta === 'norma' ? S.norma_gambar[k] : M34.lensP(st.L, k, peta));
      const mx = Math.max(...vals), mn = peta === 'norma' ? Math.min(...vals) : 0;
      const den = peta === 'norma' ? mx - mn || 1 : Math.max(mx, 0.05);   // peta peluang: skala absolut minimal 0,05 agar derau kecil tidak menyala
      for (let k = 0; k < 64; k++) { ctx.fillStyle = th.accent; ctx.globalAlpha = 0.72 * Math.min(1, (vals[k] - mn) / den); ctx.fillRect(x0 + (k % 8) * cs, y0 + Math.floor(k / 8) * cs, cs, cs); }
      ctx.globalAlpha = 1; ctx.strokeStyle = 'rgba(17,17,17,0.7)'; ctx.lineWidth = 1; ctx.beginPath(); for (let k = 0; k <= 8; k++) { ctx.moveTo(x0 + k * cs, y0); ctx.lineTo(x0 + k * cs, y0 + side); ctx.moveTo(x0, y0 + k * cs); ctx.lineTo(x0 + side, y0 + k * cs); } ctx.stroke();
      ctx.strokeStyle = th.cyan; ctx.lineWidth = 3; ctx.strokeRect(x0 + (st.sel % 8) * cs + 1.5, y0 + Math.floor(st.sel / 8) * cs + 1.5, cs - 3, cs - 3);
      Plot.text(ctx, peta === 'norma' ? `norma ${nf(mn, 1)}–${nf(mx, 1)}` : `maks ${nf(mx, 4)} di sel (${Math.floor(vals.indexOf(mx) / 8)},${vals.indexOf(mx) % 8}) · layer ${st.L}`, x0, y0 + side + 14, { theme: th, size: 11, color: th.muted });
      if (pT) pT.geo = { x0, y0, cs };
    }, { height: 264 });
    pK = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      const th = theme, PL = S.per_layer, leg = [{ label: 'cos gambar–teks', color: th.accent }, { label: 'teks–teks', color: th.yellow, dash: [5, 3] }, { label: 'gambar–gambar', color: th.cyan, dash: [2, 3] }], nRow = Plot.legendRows(ctx, leg, w - 56, th).length, a = Plot.area(w, h, { l: 44, r: 12, t: 12 + 16 * nRow, b: 30 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, 30], y: [-0.1, 0.8], theme: th, xlabel: 'layer', xticks: [0, 5, 10, 15, 20, 25, 30], yticks: [0, 0.2, 0.4, 0.6, 0.8] });
      const xs = PL.map((q) => q[0]);
      Plot.line(ctx, xs, PL.map((q) => q[3]), sx, sy, { color: th.accent, width: 2.2 });
      Plot.line(ctx, xs, PL.map((q) => q[4]), sx, sy, { color: th.yellow, width: 1.6, dash: [5, 3] });
      Plot.line(ctx, xs, PL.map((q) => q[5]), sx, sy, { color: th.cyan, width: 1.6, dash: [2, 3] });
      Plot.vline(ctx, a, sx(st.L), th.ink2, [3, 3]);
      Plot.legendWrap(ctx, leg, a.x0 + 4, 14, w - 56, th);
    }, { height: 190 });
    const clearLabels = () => { st.labels.forEach((l) => l.remove()); st.labels = []; };
    const build = () => {
      const V = view(); st.V = V;
      if (v) {
        const mentah = st.L === 0 && st.mode === 'mentah', nmax = Math.max(...S.norma_gambar);
        const items = V.xyz.map((p, i) => {
          if (i < 64) { const nr = S.norma_gambar[i]; return { pos: p, color: i === st.sel ? '--accent' : '--cyan', r: (mentah ? 0.035 + 0.08 * (nr / nmax) : 0.06) * (i === st.sel ? 1.7 : 1), tip: `<b>token gambar ${i}</b> · sel (${Math.floor(i / 8)},${i % 8})<br>${esc(komp(A, i))}${st.L === 0 ? `<br>norma ${nf(nr, 1)}` : ''}` }; }
          const j = i - 64, lab = V.cmp[j]; return { pos: p, color: '--yellow', r: 0.055, tip: `<b>${st.L === 0 ? 'kata kamus' : 'token prompt'}</b> "${esc(vis(lab))}"${st.L === 0 ? `<br>norma ${nf(S.norma_kata[j], 2)}` : ''}` };
        });
        if (st.sph) st.sph.update(items); else st.sph = v.spheres(items, { onClick: (i) => { if (i < 64) { st.sel = i; refresh(); } } });
        clearLabels();
        if (c('label').checked) {
          V.cmp.forEach((lab, j) => { const show0 = st.L === 0 ? KATA_LABEL0.includes(lab) : [' house', ' sun', ' image', 'Describe', '.'].includes(lab) && V.cmp.indexOf(lab) === j; if (!show0) return; const p = V.xyz[64 + j]; st.labels.push(v.label(vis(lab).replace(/^·/, ''), [p[0], p[1] + 0.2, p[2]], { cls: 'plain small' })); });
        }
        const ps = V.xyz[st.sel]; st.labels.push(v.label(`sel (${Math.floor(st.sel / 8)},${st.sel % 8})`, [ps[0], ps[1] + 0.32, ps[2]], { cls: 'small' }));
      }
      r('legend').innerHTML = `<span><i style="background:var(--cyan)"></i>64 token gambar</span><span><i style="background:var(--yellow)"></i>${st.L === 0 ? '30 embedding kata kamus' : '24 token teks prompt'}</span><span><i style="background:var(--accent)"></i>token terpilih</span>`;
    };
    const fitAll = () => { if (!v || !st.V) return; const T3 = v.THREE, b = new T3.Box3(); st.V.xyz.forEach((p) => b.expandByPoint(new T3.Vector3(p[0], p[1] + 0.3, p[2]))); v.fit(b, 1.05); };
    const fitWords = () => { if (!v || !st.V) return; const T3 = v.THREE, b = new T3.Box3(); st.V.xyz.slice(64).forEach((p) => b.expandByPoint(new T3.Vector3(p[0], p[1], p[2]))); const sz = b.getSize(new T3.Vector3()), m = Math.max(sz.x, sz.y, sz.z, 0.02); b.expandByScalar(m * 0.35); v.fit(b, 1.1); };
    const infoHtml = () => {
      const k = st.sel, L = st.L, lens = S.lens[L][k], lp = S.lens_p[L][k];
      let h = `<h4>Token gambar ${k} · sel (${Math.floor(k / 8)},${k % 8})</h4><p class="small muted" style="margin:0 0 6px">${esc(komp(A, k))}</p>`;
      if (L === 0) {
        h += `<table class="m34-nb"><tr><td>norma</td><td class="n">${nf(S.norma_gambar[k], 2)}</td></tr><tr><td colspan="2"><b>3 terdekat dari 49.280 kata (cosine)</b></td></tr>${S.cos_vocab_top5[k].slice(0, 3).map(([t, cs]) => `<tr><td><span class="m34-tok">${esc(vis(t))}</span></td><td class="n">${nf(cs, 4)}</td></tr>`).join('')}<tr><td colspan="2"><b>3 terdekat dari 30 kata kamus</b></td></tr>${S.cos_kata_top5[k].slice(0, 3).map(([t, cs]) => `<tr><td><span class="m34-tok">${esc(vis(t))}</span></td><td class="n">${nf(cs, 4)}</td></tr>`).join('')}</table>`;
      }
      const peta = c('peta').value;
      h += `<table class="m34-nb" style="margin-top:6px"><tr><td>logit lens layer ${L} (top-1)</td><td class="n"><span class="m34-tok">${esc(vis(lens))}</span> ${nf(lp, 3)}</td></tr>${peta !== 'norma' ? `<tr><td>peluang "${esc(' ' + peta)}" di sel ini</td><td class="n">${nf(M34.lensP(L, k, peta), 4)}</td></tr>` : ''}</table>`;
      return h;
    };
    const refresh = () => {
      st.L = +c('layer').value; st.mode = segVal(c('mode')) || 'dinormalisasi';
      show(r('modebox'), st.L === 0); show(c('zoom'), st.L === 0 && st.mode === 'mentah');
      setOut(c('layer'), st.L === 0 ? '0 (masukan)' : st.L === 30 ? '30 (sesudah norm akhir)' : String(st.L));
      build(); pT.redraw(); pK.redraw();
      r('info').innerHTML = infoHtml();
      const PL = S.per_layer[st.L], P = st.V.P, nKata = S.norma_kata.reduce((a, b) => a + b, 0) / S.norma_kata.length;
      let nIsi = 0; S.lens[st.L].forEach((t) => { if (/^\s*(sun|house|door|roof|grass|sky|yellow)\s*$/i.test(t)) nIsi++; });
      r('out').innerHTML = stat(st.L === 0 ? `${nf(mean0(S.norma_gambar), 1)} vs ${nf(S.norma_vocab[0], 2)}` : `${nf(PL[1], 1)} vs ${nf(PL[2], 1)}`, st.L === 0 ? 'norma rata-rata gambar vs embedding vocabulary' : 'norma rata-rata gambar vs teks prompt', 'acc') +
        stat(nf(PL[3], 3), 'cos rata-rata gambar–teks (layer ini)', 'cyan') +
        stat(nf(P.jarak_pusat, 3), `jarak pusat klaster (PCA ${st.L === 0 ? st.mode : 'dinormalisasi'})`) +
        stat(P.ev.map((x) => nf(x, 3)).join(' · '), 'rasio varians 3 PC') +
        stat(`${nIsi}/64`, 'sel yang top-1 logit lens-nya kata isi') +
        `<p class="small muted mb0" style="flex-basis:100%">${st.L === 0 ? `Norma rata-rata 30 kata kamus: ${nf(nKata, 2)}. Sebaran gambar ${nf(P.sebaran_gambar, 3)} vs kata ${nf(P.sebaran_pembanding, 3)}. Cosine token gambar ke vocabulary: maksimum per token rata-rata ${nf(S.statistik.cos_vocab_maks_rata2, 4)}, maksimum global ${nf(S.statistik.cos_vocab_maks_global, 4)}.` : 'Layer 1–30: hidden state posisi gambar dan 24 posisi teks sesudah gambar, dinormalisasi lalu PCA.'} PCA praterhitung (numpy); tanda sumbu tidak bermakna.</p>`;
    };
    r('thumb').addEventListener('click', (e) => { const g = pT.geo; if (!g) return; const p = pT.pos(e), q = Math.floor((p.x - g.x0) / g.cs), rr = Math.floor((p.y - g.y0) / g.cs); if (q >= 0 && q < 8 && rr >= 0 && rr < 8) { st.sel = rr * 8 + q; refresh(); } });
    c('zoom').addEventListener('click', fitWords);
    c('fit').addEventListener('click', fitAll);
    el.addEventListener('change', (e) => { if (e.target === c('zoom') || e.target === c('fit')) return; const prevL = st.L, prevMode = st.mode; refresh(); if (st.L !== prevL || st.mode !== prevMode) fitAll(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target === c('layer')) { refresh(); fitAll(); } }, 40));
    window.addEventListener('vai:theme', () => { pT.redraw(); pK.redraw(); });
    withImg('rumah_matahari', (im) => { thumbIm.im = im; pT.redraw(); });
    refresh(); fitAll();
  });

  /* =====================================================================
     LAB 34.4 — Anggaran token gambar & video (aturan resmi + harga snapshot 24 Des 2026)
     ===================================================================== */
  const TEKS_PROMPT = 500;
  const MODEL4 = {
    opus: { nama: 'Claude Opus 5.6', aturan: 'claude-tinggi', harga: 4, konteks: 1000000, maxImg: 600, video: 'frame' },
    haiku: { nama: 'Claude Haiku 4.5', aturan: 'claude-standar', harga: 1, konteks: 200000, maxImg: 100, video: 'frame' },
    astra: { nama: 'GPT-6.3 Astra', aturan: 'openai', harga: 8, konteks: 1050000, video: 'frame' },
    carbon: { nama: 'Gemini Carbon', aturan: 'gemini', harga: 4, konteks: 1000000, video: 'gemini' },
    helium: { nama: 'Gemini Helium', aturan: 'gemini', harga: 1.5, konteks: null, video: 'gemini' },
    qwen: { nama: 'Qwen3.5-0.8B', aturan: 'qwen', harga: null, konteks: 262144, video: 'qwen' },
    gemma: { nama: 'Gemma 4 E2B', aturan: 'gemma', harga: null, konteks: 131072, video: 'gemma' },
    smol: { nama: 'SmolVLM-256M', aturan: 'smol', harga: null, konteks: 8192, video: 'smol' },
  };
  M34.MODEL4 = MODEL4;
  /** token satu gambar w × h untuk model id (mr = media_resolution Gemini) */
  M34.tokGambar = (id, w, h, mr = 'default') => {
    const a = MODEL4[id].aturan;
    if (a === 'claude-tinggi') return T.claude(w, h, 'tinggi').tok;
    if (a === 'claude-standar') return T.claude(w, h, 'standar').tok;
    if (a === 'openai') return T.openai(w, h).tok;
    if (a === 'gemini') return T.GEMINI_IMG[mr];
    if (a === 'qwen') { const q = T.qwen(w, h); return q.err ? NaN : q.tok; }
    if (a === 'gemma') return T.gemma(w, h, 280).tok;
    return T.smol(w, h, true).tok;
  };
  /** token video untuk model id; kembalikan {tok, perFrame, frames, k, ket} */
  M34.tokVideo = (id, dur, fps, fw, fh, mr = 'default', k = 2) => {
    const v = MODEL4[id].video;
    if (!dur) return { tok: 0, perFrame: 0, frames: 0, k: 1, ket: '' };
    if (v === 'gemini') { const pf = T.GEMINI_FRAME[mr]; return { tok: T.video(fps, dur, pf), perFrame: pf, frames: fps * dur, k: 1, ket: `${pf} token per frame (${mr === 'high' ? 'high' : 'default/low/medium'})` }; }
    if (v === 'qwen') { const pf = T.qwen(fw, fh).tok; return { tok: T.video(fps, dur, pf, k), perFrame: pf, frames: fps * dur, k, ket: `${pf} token per frame ${fw} × ${fh}, kompresi temporal ${k}` }; }
    if (v === 'gemma') return { tok: 32 * 70, perFrame: 70, frames: 32, k: 1, ket: 'processor default: 32 frame × 70 soft token, apa pun durasinya' };
    if (v === 'smol') return { tok: T.video(fps, dur, 64), perFrame: 64, frames: fps * dur, k: 1, ket: '64 token per frame (tanpa ubin)' };
    const pf = M34.tokGambar(id, fw, fh); return { tok: T.video(fps, dur, pf), perFrame: pf, frames: fps * dur, k: 1, ket: `frame dikirim sebagai gambar: ${pf} token per frame ${fw} × ${fh}` };
  };
  VAI.lab('lab-anggaran-gambar', (el) => {
    const { c, r } = kit(el);
    // kontrol kompresi temporal (Qwen3.5 = 2; nilai lain = eksperimen) disisipkan di bawah resolusi frame
    const kbox = document.createElement('div'); kbox.className = 'ctrl'; kbox.dataset.role = 'kbox';
    kbox.innerHTML = '<span>Kompresi temporal k (Qwen3.5 = 2)</span><div class="seg" data-c="k"><button type="button" data-value="1">1</button><button type="button" data-value="2" class="on">2</button><button type="button" data-value="4">4</button></div>';
    r('framebox').after(kbox); VAI.refreshControls(kbox);
    let pB = null, st = null;
    pB = Plot.mount(r('bar'), ({ ctx, w, theme }) => {
      if (!st) return;
      const th = theme, M = MODEL4[st.id], segs = [['teks prompt', st.teks, th.yellow], ['gambar', st.img, th.cyan], ['video', st.vid, th.violet], ['audio', st.aud, th.green]];
      const total = st.total, kon = M.konteks, maxV = Math.max(total, kon || 0) * 1.08 || 1, x0 = 10, x1 = w - 10, y = 40, hh = 30, sx = (v) => x0 + ((x1 - x0) * v) / maxV;
      Plot.text(ctx, `${M.nama}: ${ni(total)} token${kon ? ` · ${nf((100 * total) / kon, 1)}% konteks` : ''}`, x0, 20, { theme: th, size: 13, weight: 700, color: total > (kon || Infinity) ? th.red : th.ink });
      let acc = 0; segs.forEach(([, v, cl]) => { if (v <= 0) return; ctx.fillStyle = cl; ctx.globalAlpha = 0.85; ctx.fillRect(sx(acc), y, Math.max(1, sx(acc + v) - sx(acc)), hh); acc += v; }); ctx.globalAlpha = 1;
      ctx.strokeStyle = th.line2; ctx.strokeRect(x0 + 0.5, y + 0.5, x1 - x0 - 1, hh - 1);
      if (kon) { const kx = sx(kon); ctx.strokeStyle = th.red; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(kx, y - 8); ctx.lineTo(kx, y + hh + 8); ctx.stroke(); Plot.text(ctx, `konteks ${ni(kon)}`, Math.min(kx, x1 - 4), y + hh + 22, { theme: th, size: 11.5, align: kx > w * 0.6 ? 'right' : 'left', color: th.red }); }
      else Plot.text(ctx, 'jendela konteks model ini tidak dimuat', x0, y + hh + 22, { theme: th, size: 11.5, color: th.muted });
      const rows = Plot.legendWrap(ctx, segs.map(([lab, v, cl]) => ({ label: `${lab} ${ni(v)}`, color: cl, mark: 'box' })), x0, y + hh + 44, x1 - x0, th);
      const need = Math.ceil(y + hh + 50 + rows * 16);
      if (Math.abs(need - pB.h) > 2) requestAnimationFrame(() => pB.setHeight(need));
    }, { height: 140 });
    const compute = () => {
      const id = c('model').value, M = MODEL4[id], n = +c('n').value, [w, h] = c('size').value.split('x').map(Number), dur = +c('dur').value, fps = +c('fps').value, [fw, fh] = c('frame').value.split('x').map(Number), mr = c('mr').value, k = +segVal(c('k')) || 2, audio = c('audio').checked;
      const isG = M.aturan === 'gemini';
      show(r('mrbox'), isG); show(r('audiobox'), isG); show(r('framebox'), M.video === 'qwen' || M.video === 'frame'); show(r('kbox'), M.video === 'qwen');
      setOut(c('n'), ni(n)); setOut(c('dur'), dur >= 60 ? `${ni(dur)} dtk (${nfx(dur / 60, 1)} mnt)` : `${ni(dur)} dtk`);
      const per = M34.tokGambar(id, w, h, mr), V = M34.tokVideo(id, dur, fps, fw, fh, mr, k), aud = isG && audio ? 25 * dur : 0;
      st = { id, teks: TEKS_PROMPT, img: n * per, vid: V.tok, aud, total: TEKS_PROMPT + n * per + V.tok + aud };
      pB.redraw();
      const biaya = M.harga != null ? (st.total * M.harga) / 1e6 : null;
      const warn = [];
      if (M.maxImg && n > M.maxImg) warn.push(`melebihi batas ${M.maxImg} gambar per permintaan`);
      if (M.konteks && st.total > M.konteks) warn.push('melebihi jendela konteks');
      r('out').innerHTML = stat(ni(st.total), 'token per permintaan', st.total > (M.konteks || Infinity) ? 'bad' : 'acc') + stat(ni(per), `token per gambar ${w} × ${h}`, 'cyan') + stat(ni(V.tok), 'token video') + stat(M.konteks ? nf((100 * st.total) / M.konteks, 1) + '%' : '—', 'porsi jendela konteks') + stat(usd(biaya), 'biaya input per permintaan') +
        `<p class="small muted mb0" style="flex-basis:100%">${warn.length ? `<b style="color:var(--red)">Peringatan: ${esc(warn.join('; '))}.</b> ` : ''}${dur ? esc(V.ket) + '. ' : ''}${M.aturan === 'gemini' && mr === 'ultra_high' ? 'ultra_high hanya untuk gambar per item; frame video memakai nilai default. ' : ''}Hanya biaya input; mutu dan protokol vendor tidak setara.</p>`;
      // tabel perbandingan semua skema untuk input yang sama
      const lebarT = r('tabel').clientWidth || 600, sempit = lebarT < 540, sangat = lebarT < 400;
      const baris = Object.keys(MODEL4).map((m) => {
        const Mm = MODEL4[m], p = M34.tokGambar(m, w, h, Mm.aturan === 'gemini' ? mr : 'default'), Vv = M34.tokVideo(m, dur, fps, fw, fh, Mm.aturan === 'gemini' ? mr : 'default', m === 'qwen' ? k : 2), au = Mm.aturan === 'gemini' && audio ? 25 * dur : 0, tot = TEKS_PROMPT + n * p + Vv.tok + au;
        const b = Mm.harga != null ? (tot * Mm.harga) / 1e6 : null, b1000 = Mm.harga != null ? (1000 * p * Mm.harga) / 1e6 : null, over = Mm.konteks && tot > Mm.konteks;
        return `<tr class="${m === id ? 'sel' : ''}"><td>${esc(Mm.nama)}</td><td class="n">${ni(p)}</td>${sempit ? '' : `<td class="n">${ni(Vv.tok)}</td>`}<td class="n">${ni(tot)}</td><td class="n"${over ? ' style="color:var(--red)"' : ''}>${Mm.konteks ? nf((100 * tot) / Mm.konteks, 1) + '%' : '—'}</td>${sangat ? '' : `<td class="n">${usd(b)}</td>`}${sempit ? '' : `<td class="n">${usd(b1000)}</td>`}</tr>`;
      }).join('');
      r('tabel').innerHTML = `<table class="m34-tabel kecil"><thead><tr><th>Skema</th><th class="n">${sangat ? 'tok/ gbr' : 'token/ gambar'}</th>${sempit ? '' : '<th class="n">video</th>'}<th class="n">total</th><th class="n">% konteks</th>${sangat ? '' : '<th class="n">biaya</th>'}${sempit ? '' : '<th class="n">/1.000 gambar</th>'}</tr></thead><tbody>${baris}</tbody></table>`;
      r('info').innerHTML = `<h4>${esc(M.nama)}</h4><p class="small" style="margin:0 0 6px">Aturan: ${{ 'claude-tinggi': '⌈w/28⌉·⌈h/28⌉, ≤ 2.576 px', 'claude-standar': '⌈w/28⌉·⌈h/28⌉, ≤ 1.568 px', openai: 'patch 32, ≤ 2.500 patch, × 1,2', gemini: 'tetap per media_resolution', qwen: 'smart_resize, p 16, 2 × 2', gemma: 'anggaran 280, pooling 3 × 3', smol: 'ubin 512 + global' }[M.aturan]}</p><table class="m34-nb"><tr><td>harga input / 1 juta</td><td class="n">${M.harga != null ? '$' + nfx(M.harga, 2) : 'self-host'}</td></tr><tr><td>jendela konteks</td><td class="n">${M.konteks ? ni(M.konteks) : 'tidak dimuat'}</td></tr>${M.maxImg ? `<tr><td>maks gambar/permintaan</td><td class="n">${M.maxImg}</td></tr>` : ''}</table>`;
    };
    el.addEventListener('change', compute);
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 20));
    compute();
  });

  /* =====================================================================
     LAB 34.5 — Kata ini melihat bagian mana? (attention eager SmolVLM, 30 layer × 9 head, uint8 per baris)
     ===================================================================== */
  /** peta attention 64 sel untuk baris query q (indeks di A.S.query), layer L (−1 = rata-rata), head hd (−1 = rata-rata) */
  function attMap(A, q, L, hd) {
    const [, NL, NH, K] = A.attShape, out = new Float64Array(K), Ls = L < 0 ? [...Array(NL).keys()] : [L], Hs = hd < 0 ? [...Array(NH).keys()] : [hd];
    for (const l of Ls) for (const h of Hs) { const row = (q * NL + l) * NH + h, sc = A.attScale[row] / 255, off = row * K; for (let k = 0; k < K; k++) out[k] += A.att8[off + k] * sc; }
    const n = Ls.length * Hs.length; for (let k = 0; k < K; k++) out[k] /= n;
    return out;
  }
  function massa(A, arr, q, L, hd) { const [, NL, NH] = A.attShape, Ls = L < 0 ? [...Array(NL).keys()] : [L], Hs = hd < 0 ? [...Array(NH).keys()] : [hd]; let s = 0; for (const l of Ls) for (const h of Hs) s += arr[(q * NL + l) * NH + h] / 65535; return s / (Ls.length * Hs.length); }
  function argmax(a) { let b = 0; for (let k = 1; k < a.length; k++) if (a[k] > a[b]) b = k; return b; }
  function top3(a) { return Array.from(a.keys()).sort((x, y) => a[y] - a[x] || x - y).slice(0, 3); }
  M34.attMap = attMap; M34.massa = massa; M34.top3 = top3;
  VAI.lab('lab-atensi-lintas-modal', (el) => {
    const { c, r } = kit(el), A = art(), S = A.S, Q = S.query, kataPos = Q.slice(1);
    c('kata').innerHTML = kataPos.map((p, i) => `<button type="button" data-value="${p}"${p === 92 ? ' class="on" aria-pressed="true"' : ''}>${esc(S.token[p].replace(/Ġ/g, ''))}</button>`).join('');
    c('kata').dataset.value = '92';
    c('layer').innerHTML = '<option value="-1">rata-rata 30 layer</option>' + [...Array(30).keys()].map((l) => `<option value="${l}">layer ${l}</option>`).join('');
    c('head').innerHTML = '<option value="-1">rata-rata 9 head</option>' + [...Array(9).keys()].map((h) => `<option value="${h}">head ${h}</option>`).join('');
    VAI.refreshControls(el);
    let pI = null, pM = null, st = null, im = null;
    pI = Plot.mount(r('img'), ({ ctx, w, theme }) => {
      if (!st || !im) return;
      const th = theme, side = Math.min(w - 16, 440), x0 = (w - side) / 2, y0 = 8, cs = side / 8, op = +c('op').value, mx = Math.max(...st.peta);
      ctx.drawImage(im, x0, y0, side, side);
      for (let k = 0; k < 64; k++) { const u = st.peta[k] / (mx || 1), cc = Plot.cmap('magma', u); ctx.fillStyle = Plot.rgb(cc); ctx.globalAlpha = op * (0.15 + 0.85 * u); ctx.fillRect(x0 + (k % 8) * cs, y0 + Math.floor(k / 8) * cs, cs, cs); }
      ctx.globalAlpha = 1; ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.lineWidth = 1; ctx.beginPath(); for (let k = 0; k <= 8; k++) { ctx.moveTo(x0 + k * cs, y0); ctx.lineTo(x0 + k * cs, y0 + side); ctx.moveTo(x0, y0 + k * cs); ctx.lineTo(x0 + side, y0 + k * cs); } ctx.stroke();
      st.t3.forEach((k, i) => { ctx.strokeStyle = i === 0 ? th.accent : th.cyan; ctx.lineWidth = i === 0 ? 3 : 1.8; ctx.setLineDash(i === 0 ? [] : [4, 3]); ctx.strokeRect(x0 + (k % 8) * cs + 1.5, y0 + Math.floor(k / 8) * cs + 1.5, cs - 3, cs - 3); ctx.setLineDash([]); });
      const lens = +segVal(c('lens'));
      if (lens) { ctx.font = `600 ${Math.max(8, Math.min(11, cs * 0.22))}px ${th.mono}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; for (let k = 0; k < 64; k++) { const t = vis(S.lens[lens][k]), X = x0 + (k % 8 + 0.5) * cs, Y = y0 + (Math.floor(k / 8) + 0.5) * cs, isi = /^\s*(sun|sky|house|door|roof|grass|yellow)\s*$/i.test(S.lens[lens][k]); ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(0,0,0,0.8)'; ctx.strokeText(cut(t, 7), X, Y); ctx.fillStyle = isi ? '#ffe066' : '#ffffff'; ctx.fillText(cut(t, 7), X, Y); } }
      const need = Math.ceil(y0 + side + 8);
      if (Math.abs(need - pI.h) > 2) requestAnimationFrame(() => pI.setHeight(need));
    }, { height: 440 });
    pM = Plot.mount(r('massa'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const th = theme, leg = [{ label: 'massa ke 64 token gambar', color: th.cyan, mark: 'box' }, { label: 'massa ke token pertama', color: th.muted, mark: 'box' }], nRow = Plot.legendRows(ctx, leg, w - 54, th).length, a = Plot.area(w, h, { l: 44, r: 10, t: 12 + 16 * nRow, b: 30 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.5, 29.5], y: [0, 1], theme: th, xlabel: 'layer', xticks: [0, 5, 10, 15, 20, 25, 29], yticks: [0, 0.25, 0.5, 0.75, 1] });
      const bw = Math.max(2, (a.w / 30) * 0.42);
      for (let l = 0; l < 30; l++) { const mi = massa(A, A.massaImg, st.q, l, st.hd), mp = massa(A, A.massaPertama, st.q, l, st.hd); ctx.fillStyle = th.cyan; ctx.globalAlpha = st.L < 0 || st.L === l ? 0.9 : 0.35; ctx.fillRect(sx(l) - bw, sy(mi), bw, sy(0) - sy(mi)); ctx.fillStyle = th.muted; ctx.fillRect(sx(l), sy(mp), bw, sy(0) - sy(mp)); }
      ctx.globalAlpha = 1;
      Plot.legendWrap(ctx, leg, a.x0 + 4, 14, w - 54, th);
    }, { height: 200 });
    const compute = () => {
      const pos = +segVal(c('kata')) || 92, mode = segVal(c('posisi')), qpos = mode === 'prediktor' ? pos - 1 : pos, q = Q.indexOf(qpos), L = +c('layer').value, hd = +c('head').value;
      setOut(c('op'), nf(+c('op').value, 2));
      const peta = attMap(A, q, L, hd), t3 = top3(peta), mi = massa(A, A.massaImg, q, L, hd), mp = massa(A, A.massaPertama, q, L, hd);
      st = { peta, t3, q, L, hd };
      pI.redraw(); pM.redraw();
      const k0 = t3[0], kata = S.token[pos].replace(/Ġ/g, ''), qtok = S.token[qpos].replace(/Ġ/g, ' ').trim();
      r('out').innerHTML = stat(`(${Math.floor(k0 / 8)},${k0 % 8})`, `sel puncak · ${esc(komp(A, k0))}`, 'acc') + stat(t3.join(', '), 'tiga sel teratas (indeks)') + stat(nf(mi, 4), 'massa attention ke 64 token gambar', 'cyan') + stat(nf(mp, 4), 'massa ke token pertama') + stat(nf(Math.max(...peta), 4), 'nilai sel puncak (skala asli)') + stat(nf(Math.max(...peta) / (peta.reduce((x, y) => x + y, 0) / 64 || 1), 2), 'maks ÷ rata-rata sel (ketajaman peta)') +
        `<p class="small muted mb0" style="flex-basis:100%">Query: posisi ${qpos} ("${esc(qtok)}") ${mode === 'prediktor' ? `yang memprediksi kata "${esc(kata)}"` : `= kata "${esc(kata)}" sendiri`}; ${L < 0 ? 'rata-rata 30 layer' : 'layer ' + L}, ${hd < 0 ? 'rata-rata 9 head' : 'head ' + hd}. Warna dinormalisasi ke maksimum peta.</p>`;
      r('info').innerHTML = `<h4>Tiga sel teratas</h4><table class="m34-nb">${t3.map((k, i) => `<tr><td>${i + 1}. sel (${Math.floor(k / 8)},${k % 8})</td><td class="n">${nf(peta[k], 4)}</td></tr><tr><td colspan="2" class="small muted">${esc(komp(A, k))}</td></tr>`).join('')}</table>`;
    };
    el.addEventListener('change', compute);
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 20));
    withImg('rumah_matahari', (img) => { im = img; pI.redraw(); });
    compute();
  });

  /* =====================================================================
     Tabel config.json dari aset konfig-model (bagian Peta VLM)
     ===================================================================== */
  VAI.lab('m34-tabel-konfig', (el) => {
    const M = KONFIG().filter((m) => m.config && m.config.vision_config);
    if (!M.length) { el.innerHTML = '<p class="muted small" style="padding:10px 14px;margin:0">Aset konfig-model tidak dimuat.</p>'; return; }
    const rowsH = M.map((m) => {
      const c = m.config, vc = c.vision_config, tc = c.text_config || {};
      const L = vc.depth || vc.num_hidden_layers || vc.vt_num_hidden_layers, d = vc.hidden_size || vc.vt_hidden_size;
      const itc = vc.img_token_compression_config || {};
      const gab = vc.spatial_merge_size ? `gabung ${vc.spatial_merge_size} × ${vc.spatial_merge_size}` : itc.spatial_merge_size ? `gabung ${itc.spatial_merge_size} × ${itc.spatial_merge_size}` : vc.merge_kernel_size ? `gabung ${vc.merge_kernel_size.join(' × ')}` : vc.pooling_kernel_size ? `pooling ${vc.pooling_kernel_size} × ${vc.pooling_kernel_size}` : vc.downsample_ratio ? `downsample ${vc.downsample_ratio}` : c.spatial_merge_size ? `gabung ${c.spatial_merge_size} × ${c.spatial_merge_size}` : '—';
      const rp = tc.rope_parameters || {}, pos = rp.mrope_section ? `M-RoPE [${rp.mrope_section.join(', ')}]${rp.mrope_interleaved ? ' interleaved' : ''}` : vc.rope_parameters && vc.rope_parameters.rope_type === 'axial' ? 'RoPE aksial (encoder)' : vc.rope_mode ? `RoPE ${vc.rope_mode} (encoder)` : '—';
      return `<tr><td>${esc(m.repo)}<br><span class="small muted" style="font-family:var(--font-mono);font-size:11px;overflow-wrap:anywhere">${esc((c.architectures || [''])[0])}</span></td><td class="n">${L || '—'} × ${d ? ni(d) : '—'}</td><td class="n">${vc.patch_size}</td><td>${gab}</td><td>${pos}</td><td class="n"><code>${esc(String(m.sha || '').slice(0, 8))}</code></td></tr>`;
    }).join('');
    el.innerHTML = `<table class="m34-tabel"><thead><tr><th>Repo · kelas</th><th class="n">Encoder (layer × dim)</th><th class="n">Patch</th><th>Penggabungan</th><th>Posisi</th><th class="n">Revisi</th></tr></thead><tbody>${rowsH}</tbody></table><p class="src-date" data-sumber="config.json resmi (raw/main) di aset konfig-model, ${M.length} dari ${KONFIG().length} checkpoint punya vision_config" data-tanggal="diunduh 24 Des 2026"></p>`;
    VAI.enhance(el);
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R34 §7 dan keluaran skrip modul (code/*.py), bukan dari kode lab
     ===================================================================== */
  M34.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const eq = (lab, name, cond) => row(lab, name, cond ? 1 : 0, 1, 0);
    // ---- lab-patch-token (R34 §7.1; Pixtral dikoreksi builder: logika PixtralProcessor, unit 28 px)
    const P = 'lab-patch-token';
    row(P, 'manual 512² p16 → 1.024 patch', T.nPatch(512, 512, 16), 1024, 0);
    row(P, 'manual 512² p16 m2 → 256 token', T.nToken(512, 512, 16, 2), 256, 0);
    [[1920, 1080, 2040, 1088], [300, 200, 70, 224], [200, 200, 64, 256], [3840, 2160, 8160, 2176], [2000, 1500, 2914, 1504]].forEach(([w, h, tok, hh]) => { const q = T.qwen(w, h); row(P, `qwen ${w}×${h} → ${tok} (tinggi ${hh})`, q.tok * 10000 + q.H, tok * 10000 + hh, 0); });
    [[280, 512, 512, 256], [280, 1024, 768, 266], [280, 1920, 1080, 264], [280, 300, 200, 260], [1120, 512, 512, 1089], [1120, 1920, 1080, 1100], [70, 512, 512, 64]].forEach(([b, w, h, tok]) => row(P, `gemma4 anggaran ${b} ${w}×${h} → ${tok}`, T.gemma(w, h, b).tok, tok, 0));
    [[512, 512, 1088], [1024, 768, 832], [2048, 2048, 1088], [300, 200, 832]].forEach(([w, h, tok]) => row(P, `smolvlm ubin ${w}×${h} → ${tok}`, T.smol(w, h, true).tok, tok, 0));
    row(P, 'smolvlm tanpa ubin → 64', T.smol(1920, 1080, false).tok, 64, 0);
    [[512, 512, 380, 532], [1920, 1080, 1736, 868], [1024, 768, 1064, 784], [300, 200, 96, 224]].forEach(([w, h, tok, hh]) => { const q = T.pixtral(w, h); row(P, `pixtral ${w}×${h} → ${tok} (koreksi builder)`, q.tok * 10000 + q.H, tok * 10000 + hh, 0); });
    row(P, 'clip p32 → 50', T.clip(32).tok, 50, 0); row(P, 'clip p16 → 197', T.clip(16).tok, 197, 0);
    row(P, 'pyRound(32,5) = 32 (setengah ke genap)', pyRound(32.5), 32, 0);
    // ---- lab-kemiripan-gambar-teks (R34 §7.3)
    const K2 = 'lab-kemiripan-gambar-teks', S = M34.cosClip(), diag = [0.36, 0.362, 0.387, 0.335, 0.394, 0.417, 0.341];
    diag.forEach((v, i) => row(K2, `cosine diagonal Inggris ${NAMA_GAMBAR[i]} = ${v}`, S[i][i], v, 0.0006));
    const zEN = M34.zeroShot(S, PRESET_LABEL.inggris), zID = M34.zeroShot(S, PRESET_LABEL.indonesia), zMix = M34.zeroShot(S, PRESET_LABEL.campur);
    row(K2, 'preset Inggris 7/7', zEN.filter((z) => z.benar).length, 7, 0);
    row(K2, 'p(benar) Inggris minimum ≥ 0,999', Math.min(...zEN.map((z) => z.p[z.i])), 1, 0.001);
    row(K2, 'preset Indonesia 5/7', zID.filter((z) => z.benar).length, 5, 0);
    eq(K2, 'Indonesia: rumah_matahari → "lingkaran merah", tujuh_titik → "kotak biru"', zID[3].arg === 7 && zID[4].arg === 8);
    [0.998, 0.886, 0.99, 0.138, 0.036, 1, 1].forEach((v, i) => row(K2, `p(benar) Indonesia ${NAMA_GAMBAR[i]} = ${v}`, zID[i].p[i], v, 0.0015));
    eq(K2, 'campur 18 label: argmax = caption Inggris ketujuh gambar', zMix.every((z, i) => z.arg === i));
    row(K2, 'S(teks_halo, "the text HALO 2026") = 0,417', S[5][5], 0.417, 0.0006);
    row(K2, 'S(teks_halo, "tulisan HALO 2026") = 0,375', S[5][12], 0.375, 0.0006);
    row(K2, 'S(lingkaran_merah, "a cat") = 0,181', S[0][14], 0.181, 0.0006);
    row(K2, 'logit_scale aset = 100', art().C.logit_scale, 100, 1e-3);
    const ul = art().C.uji_loss.R28_mainan;
    row(K2, 'loss CLIP mainan s = 1 (0,775906)', ul.softmax_s1[2], 0.775906, 1e-6); row(K2, 'loss SigLIP mainan t = 10, b = −10 (2,166461)', ul['sigmoid_t10_b-10'], 2.166461, 1e-6);
    // ---- lab-projector-3d (R34 §7.2 + koreksi logit lens builder)
    const P3 = 'lab-projector-3d', Sm = art().S, nrm = Sm.norma_gambar, mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    row(P3, 'norma token gambar rata-rata 146,636', mean(nrm), 146.636, 0.002);
    row(P3, 'norma token gambar min 84,296', Math.min(...nrm), 84.296, 0.002); row(P3, 'norma token gambar maks 289,217', Math.max(...nrm), 289.217, 0.002);
    row(P3, 'norma embedding vocabulary rata-rata 3,103', Sm.norma_vocab[0], 3.103, 0.001);
    row(P3, 'cosine maks token gambar → vocabulary, rata-rata 0,1580', Sm.statistik.cos_vocab_maks_rata2, 0.158, 0.0002); row(P3, 'cosine maks global 0,1876', Sm.statistik.cos_vocab_maks_global, 0.1876, 0.0001);
    [[0, 0.3453, 0.1125, 0.0916, 114.337], ['n', 0.2707, 0.0901, 0.0554, 0.909]].forEach(([md, a, b, cc, jp]) => { const q = Sm.pca[md === 0 ? '0_mentah' : '0_dinormalisasi']; row(P3, `PCA layer 0 ${md === 0 ? 'mentah' : 'dinormalisasi'}: rasio varians PC1 ${a}`, q.ev[0], a, 1e-4); row(P3, `… PC2 + PC3 = ${b} + ${cc}`, q.ev[1] + q.ev[2], b + cc, 2e-4); row(P3, `… jarak pusat ${jp}`, q.jarak_pusat, jp, 0.002); });
    [[0, -0.0093], [5, 0.3766], [10, 0.4203], [15, 0.3317], [20, 0.3266], [25, 0.401], [30, 0.1422]].forEach(([L, v]) => row(P3, `cos rata-rata gambar–teks layer ${L} = ${v}`, Sm.per_layer[L][3], v, 1e-4));
    eq(P3, 'logit lens L28: sel 21 " Sun", sel 1 " Sky" (koreksi builder)', Sm.lens[28][21] === ' Sun' && Sm.lens[28][1] === ' Sky');
    eq(P3, 'logit lens L30 = logit model: hanya sel 21 terbaca " Sun"', Sm.hs30_pasca_norm && Sm.lens[30].filter((t) => /sun/i.test(t)).length === 1 && / Sun/.test(Sm.lens[30][21]));
    const doorL28 = [...Array(64).keys()].map((k) => M34.lensPRaw(28, k, 2));
    row(P3, 'peluang " door" layer 28 memuncak di sel 43 (pintu)', argmax(doorL28), 43, 0); row(P3, '… dengan nilai 0,1565', Math.max(...doorL28), 0.1565, 2e-4);
    const sunL28 = [...Array(64).keys()].map((k) => M34.lensPRaw(28, k, 0));
    row(P3, 'peluang " sun" layer 28 memuncak di sel 14 (97% matahari)', argmax(sunL28), 14, 0);
    // ---- lab-anggaran-gambar (R34 §7.5)
    const B = 'lab-anggaran-gambar';
    [[200, 200, 64], [1000, 1000, 1296], [1920, 1080, 1560], [1075, 1520, 1551], [4096, 512, 392]].forEach(([w, h, tok]) => row(B, `Claude standar ${w}×${h} → ${tok}`, T.claude(w, h, 'standar').tok, tok, 0));
    row(B, 'Claude standar 1920×1080 di-resize ke 1456 × 819', T.claude(1920, 1080, 'standar').W * 10000 + T.claude(1920, 1080, 'standar').H, 1456 * 10000 + 819, 0);
    [[1920, 1080, 2691], [2000, 1500, 3888], [3840, 2160, 4784], [2048, 2048, 4761]].forEach(([w, h, tok]) => row(B, `Claude resolusi tinggi ${w}×${h} → ${tok}`, T.claude(w, h, 'tinggi').tok, tok, 0));
    [[1000, 1000, 1229], [2048, 2048, 3000], [4096, 512, 2458], [1920, 1080, 2448], [3840, 2160, 2931]].forEach(([w, h, tok]) => row(B, `GPT-6.3 Astra high ${w}×${h} → ${tok}`, T.openai(w, h).tok, tok, 0));
    const biaya = (id) => (1000 * M34.tokGambar(id, 1920, 1080) * MODEL4[id].harga) / 1e6;
    row(B, 'biaya 1.000 gambar Full HD Opus 5.6 = 10,764', biaya('opus'), 10.764, 1e-9); row(B, '… Haiku 4.5 (standar) = 1,56', biaya('haiku'), 1.56, 1e-9); row(B, '… GPT-6.3 Astra = 19,584', biaya('astra'), 19.584, 1e-9);
    row(B, '… Gemini Carbon = 4,48', biaya('carbon'), 4.48, 1e-9); row(B, '… Gemini Helium = 1,68', biaya('helium'), 1.68, 1e-9);
    row(B, 'contoh resmi Anthropic: 1.000 × 1000² di Opus 5.6 = 5,184', (1000 * T.claude(1000, 1000, 'tinggi').tok * 4) / 1e6, 5.184, 1e-9);
    row(B, 'video Gemini 60 dtk 1 fps × 70 = 4.200', M34.tokVideo('carbon', 60, 1, 0, 0).tok, 4200, 0); row(B, 'video Gemini high = 16.800', M34.tokVideo('carbon', 60, 1, 0, 0, 'high').tok, 16800, 0);
    row(B, 'video Qwen3.5 2 fps 448² ÷ 2 = 11.760', M34.tokVideo('qwen', 60, 2, 448, 448).tok, 11760, 0); row(B, 'video Qwen3.5 2 fps 1280×720 ÷ 2 = 52.800', M34.tokVideo('qwen', 60, 2, 1280, 720).tok, 52800, 0);
    row(B, 'video Gemma 4 default 32 frame × 70 = 2.240', M34.tokVideo('gemma', 60, 1, 0, 0).tok, 2240, 0); row(B, 'video SmolVLM 1 fps tanpa ubin = 3.840', M34.tokVideo('smol', 60, 1, 0, 0).tok, 3840, 0);
    row(B, '600 gambar Full HD Claude standar = 936.000 (93,6% dari 1 juta)', 600 * T.claude(1920, 1080, 'standar').tok, 936000, 0);
    // ---- lab-atensi-lintas-modal (R34 §7.4)
    const AT = 'lab-atensi-lintas-modal', A = art(), Qs = A.S.query;
    [[92, 'sun kata', 0.0973, 6, [6, 22, 63]], [91, 'sun prediktor', 0.0955, 6, [6, 22, 23]], [89, 'house kata', 0.1041, 36, [36, 7, 38]], [88, 'house prediktor', 0.1194, 32, [32, 36, 7]]].forEach(([pos, nm, m, pk, t3]) => {
      const q = Qs.indexOf(pos), peta = attMap(A, q, -1, -1);
      row(AT, `${nm} (posisi ${pos}): massa ke gambar ${m}`, massa(A, A.massaImg, q, -1, -1), m, 1e-4);
      row(AT, `${nm}: sel puncak ${pk}`, argmax(peta), pk, 0);
      eq(AT, `${nm}: tiga teratas [${t3.join(', ')}]`, top3(peta).join(',') === t3.join(','));
    });
    eq(AT, 'posisi gambar 5..68, attention (13 query, 30 layer, 9 head, 64 sel)', A.S.posisi_gambar.join(',') === '5,68' && A.attShape.join(',') === '13,30,9,64');
    return out;
  };
})();
