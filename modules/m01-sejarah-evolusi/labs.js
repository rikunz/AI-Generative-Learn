/* =========================================================================
   M01 · Sejarah & Evolusi AI Generatif Teks — lab interaktif.
   Data: VAI.data.m01.lab (dikemas dari sidecar riset R01 oleh code/bangun_linimasa.py --js),
         VAI.weights['stories260k'] (model 260K, MIT), VAI.assets['korpus260k'] (300 cerita, MIT).
   Lab: hero-linimasa, lab-rel-waktu-3d, lab-tiga-generator, lab-silsilah, lab-paradigma, lab-grafik-skala.
   Selftest: VAI.m01.selftest() → [{lab, name, got, exp, tol, pass}] (vektor uji R01 §7).
   ========================================================================= */
(function () {
  'use strict';
  const L = () => VAI.data.m01.lab;
  // tahun desimal eksak (sidecar menyimpan t terbulatkan 4 desimal): tahun + (bulan − 0,5)/12; tanpa bulan → tengah tahun
  (function fixT() { const d = VAI.data.m01 && VAI.data.m01.lab; if (d && !d._t) { d.tonggak.forEach((x) => { x.t = x.tahun + (x.bulan ? (x.bulan - 0.5) / 12 : 0.5); }); d._t = true; } })();
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 0) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const nfa = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const BULAN = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des'];

  /* ---------- garis keturunan: warna (variabel tema) + bentuk (c = bola, s = kubus) ---------- */
  const GARIS = ['simbolik', 'statistik', 'representasi', 'arsitektur', 'pretraining', 'posttraining', 'agent', 'multimodal', 'efisiensi'];
  const GCOL = { simbolik: '--muted', statistik: '--yellow', representasi: '--cyan', arsitektur: '--violet', pretraining: '--orange', posttraining: '--accent', agent: '--syn-fn', multimodal: '--red', efisiensi: '--green' };
  const GSHAPE = { simbolik: 's', statistik: 'c', representasi: 'c', arsitektur: 's', pretraining: 'c', posttraining: 'c', agent: 's', multimodal: 's', efisiensi: 'c' };
  const GSHORT = { simbolik: 'aturan', statistik: 'statistik', representasi: 'representasi', arsitektur: 'arsitektur', pretraining: 'pretraining', posttraining: 'post-training', agent: 'agent & tool', multimodal: 'multimodal', efisiensi: 'efisiensi' };
  const ERA = [['s-era-simbolik-statistik', 1948, 2001, '1948–2000'], ['s-era-neural', 2001, 2017, '2001–2016'], ['s-era-transformer', 2017, 2020, '2017–2019'], ['s-era-llm', 2020, 2024, '2020–2023'], ['s-era-reasoning-agent', 2024, 2027, '2024–2026']];
  const col = (v) => VAI.css(v) || '#999';

  /* ---------- skala rel (R01 §7.1) ---------- */
  const T0 = 1948, T1 = 2027, RL = 100, ZS = 7; // ZS = jarak antar-jalur di rel 3D
  const xLin = (t) => (RL * (t - T0)) / (T1 - T0);
  const xLens = (t, tau = 3) => RL * (1 - Math.log(1 + (T1 - Math.min(t, T1 - 0.001)) / tau) / Math.log(1 + (T1 - T0) / tau));
  const tgl = (r) => (r.bulan ? BULAN[r.bulan - 1] + ' ' : '') + r.tahun;
  const modLinks = (codes) => (codes || []).map((code) => { const m = (window.VAI_CURRICULUM && VAI_CURRICULUM.modules || []).find((x) => x.code === code); return m ? `<a href="${VAI.modHref(m)}">${code}</a>` : `<span>${code}</span>`; }).join('');
  const kartu = (r) => r ? `<h4>${esc(r.nama)}</h4><div class="m1-meta">${tgl(r)} · ${esc(r.penulis_org)}<br>${esc(r.venue)}</div><p><b>Gagasan:</b> ${esc(r.gagasan)}</p><p><b>Dampak:</b> ${esc(r.dampak)}</p><p class="small"><a href="${esc(r.url)}" target="_blank" rel="noopener">Sumber primer</a> · garis: ${GSHORT[r.garis]}${r.leluhur ? ' · leluhur (sebelum 1948)' : ''}</p><div class="m1-chips">${modLinks(r.modul)}</div>` : '<p class="muted">Klik sebuah tonggak.</p>';
  const laneBoxes = (host, on, onChange) => {
    host.innerHTML = GARIS.map((g) => `<label><input type="checkbox" value="${g}" ${on.has(g) ? 'checked' : ''}><i class="m1-sw ${GSHAPE[g]}" style="background:var(${GCOL[g]})"></i>${GSHORT[g]}</label>`).join('');
    host.addEventListener('change', (e) => { const i = e.target.closest('input'); if (!i) return; if (i.checked) on.add(i.value); else on.delete(i.value); onChange(); });
    return () => host.querySelectorAll('input').forEach((i) => { i.checked = on.has(i.value); });
  };
  const NAMA_PENDEK = { markov1913: 'Markov 1913', moe1991: 'MoE 1991', moe2017: 'MoE 2017', nplm2003: 'NPLM 2003', harris1954: 'Harris 1954', jelinek1976: 'Jelinek 1976', backprop1986: 'backprop 1986', dartmouth1955: 'Dartmouth 1955', eliza1966: 'ELIZA 1966', shannon1951: 'Shannon 1951', shannon1948: 'Shannon 1948', ibmsmt1990: 'SMT IBM 1990', rosenblatt1958: 'perceptron 1958', minsky1969: 'Perceptrons 1969', lstm1997: 'LSTM 1997', alexnet2012: 'AlexNet 2012', bleu2002: 'BLEU 2002', kneserney1995: 'Kneser–Ney 1995', rnnlm2010: 'RNNLM 2010', alpac1966: 'ALPAC 1966', shrdlu1972: 'SHRDLU 1972', flash2022: 'FlashAttention 2022', daile2015: 'Dai & Le 2015', ulmfit2018: 'ULMFiT 2018', mamba2023: 'Mamba 2023', clip2021: 'CLIP 2021', dsa2025: 'DSA 2025', kimik2_2025: 'Kimi K2 2025', mhc2025: 'mHC 2025' };
  const pendek = (r) => esc(NAMA_PENDEK[r.id] || ((r.nama.split(/[:(]/)[0].trim().slice(0, 22)) + ' ' + r.tahun));
  const gapsOf = (rows) => { const ts = rows.filter((r) => !r.leluhur).slice().sort((a, b) => a.t - b.t); let best = null; for (let i = 1; i < ts.length; i++) { const g = ts[i].t - ts[i - 1].t; if (!best || g > best.g + 1e-9) best = { g, a: ts[i - 1], b: ts[i] }; } return best; };

  /* =====================================================================
     Hero — 109 tonggak muncul sepanjang rel lensa; tempat pengetahuan berpindah
     ===================================================================== */
  VAI.lab('hero-linimasa', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Animasi: 109 tonggak 1913–2026 muncul pada rel skala lensa, sembilan garis keturunan; penanda di bawah menunjukkan tempat pengetahuan disimpan'); el.appendChild(cv);
    const ctx = cv.getContext('2d'), rows = L().tonggak, reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.width = w + 'px'; cv.style.height = h + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const STAGE = [[1948, 'aturan'], [1976, 'hitungan'], [2003, 'bobot'], [2024, 'bobot + RL + tool']];
    const DUR = 11, HOLD = 2.6;
    const draw = () => {
      const th = Plot.theme(), mono = th.mono, narrow = w < 420;
      const u = reduce ? 1 : Math.min(1, (clock % (DUR + HOLD)) / DUR);
      const xs = u * 100, curT = u >= 1 ? 2026.99 : T1 - (Math.exp((1 - u) * Math.log(1 + (T1 - T0) / 3)) - 1) * 3; // invers lensa
      ctx.clearRect(0, 0, w, h);
      const padL = narrow ? 14 : 92, padR = 16, top = 70, bottom = h - 66, rowH = (bottom - top) / GARIS.length;
      const X = (x) => padL + 14 + ((w - padL - padR - 14) * x) / 100;
      ctx.font = `600 12px ${th.font}`; ctx.fillStyle = th.muted; ctx.textBaseline = 'alphabetic';
      ctx.fillText('109 tonggak · skala lensa τ = 3', 14, 22);
      ctx.font = `700 ${narrow ? 26 : 32}px ${mono}`; ctx.fillStyle = th.ink; ctx.textAlign = 'right';
      ctx.fillText(String(Math.floor(curT)), w - 14, 34); ctx.textAlign = 'left';
      let shown = 0;
      GARIS.forEach((g, k) => {
        const y = top + (k + 0.5) * rowH;
        ctx.strokeStyle = th.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(0), y); ctx.lineTo(X(100), y); ctx.stroke();
        if (!narrow) { ctx.font = `500 11px ${th.font}`; ctx.fillStyle = th.muted; ctx.textAlign = 'right'; ctx.fillText(GSHORT[g], padL - 4, y + 4); ctx.textAlign = 'left'; }
      });
      const tick = (yr) => { const x = X(xLens(yr)); ctx.strokeStyle = th.line; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(x, top - 4); ctx.lineTo(x, bottom); ctx.stroke(); ctx.setLineDash([]); ctx.font = `500 10px ${mono}`; ctx.fillStyle = th.faint; ctx.textAlign = 'center'; ctx.fillText(String(yr), x, top - 8); ctx.textAlign = 'left'; };
      let lastTx = -99; [1950, 1970, 1990, 2000, 2010, 2017, 2020, 2023, 2026].forEach((yr) => { const x = X(xLens(yr)); if (x - lastTx >= 34 || (yr === 2026 && x - lastTx >= 30)) { tick(yr); lastTx = x; } });
      rows.forEach((r) => {
        const k = GARIS.indexOf(r.garis), y = top + (k + 0.5) * rowH;
        const on = r.leluhur ? true : r.t <= curT;
        if (!on) return; shown++;
        const x = r.leluhur ? padL + 4 : X(xLens(r.t)), c = col(GCOL[r.garis]), rr = narrow ? 3 : 3.6;
        ctx.fillStyle = c; ctx.globalAlpha = r.t > curT - 1.2 && !r.leluhur ? 1 : 0.8;
        if (GSHAPE[r.garis] === 's') ctx.fillRect(x - rr, y - rr, 2 * rr, 2 * rr); else { ctx.beginPath(); ctx.arc(x, y, rr, 0, 6.2832); ctx.fill(); }
        ctx.globalAlpha = 1;
      });
      const sx = X(xs); ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(sx, top - 2); ctx.lineTo(sx, bottom + 2); ctx.stroke(); ctx.lineWidth = 1;
      ctx.font = `600 12px ${th.font}`; ctx.fillStyle = th.ink2; ctx.fillText(`tonggak: ${shown} / ${rows.length}`, 14, 42);
      // tempat pengetahuan
      const yb = h - 34, gw = (w - 28) / 4; let act = 0; STAGE.forEach(([yr], i) => { if (curT >= yr) act = i; });
      ctx.font = `600 10.5px ${th.font}`; ctx.fillStyle = th.muted; ctx.fillText('pengetahuan disimpan di:', 14, yb - 10);
      STAGE.forEach(([, lab], i) => {
        const x = 14 + i * gw, on = i === act; ctx.fillStyle = on ? th.accent : th.panel2; ctx.globalAlpha = on ? 0.22 : 1; Plot.rrect(ctx, x, yb, gw - 6, 24, 6); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = on ? th.accent : th.line2; Plot.rrect(ctx, x + 0.5, yb + 0.5, gw - 7, 23, 6); ctx.stroke();
        ctx.fillStyle = on ? th.ink : th.muted; ctx.font = `${on ? 700 : 500} ${narrow ? 10 : 11.5}px ${th.font}`; ctx.textAlign = 'center'; ctx.fillText(Plot.fitText(ctx, [lab, lab.replace(' + tool', '+…')], gw - 12, { size: narrow ? 10 : 11.5, theme: th }), x + (gw - 6) / 2, yb + 16); ctx.textAlign = 'left';
      });
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Rel Waktu 1948–2026 (3D): V3 + kartu + jeda + batang per dekade
     ===================================================================== */
  VAI.lab('lab-rel-waktu-3d', (el) => {
    const { c, r } = kit(el), rows = L().tonggak, byId = Object.fromEntries(rows.map((x) => [x.id, x]));
    const st = { skala: 'lensa', tau: 3, era: '', q: '', on: new Set(GARIS), sel: 'transformer2017', play: null };
    const host = el.querySelector('.v3-host');
    const narrowHost = host.clientWidth < 560;
    const v = V3.create(host, { height: narrowHost ? 330 : 440, camera: [46, 62, 70], target: [46, 0, 17], grid: false, help: 'Seret: putar · Scroll: zoom · Klik bola/kubus: kartu tonggak' });
    let fallback = null;
    if (!v) { fallback = document.createElement('div'); fallback.className = 'table-wrap'; host.after(fallback); }
    const xOf = (t) => (st.skala === 'lensa' ? xLens(t, st.tau) : xLin(t));
    const visible = () => rows.filter((x) => st.on.has(x.garis));
    const match = (x) => { const q = st.q.trim().toLowerCase(); return !q || (x.nama + ' ' + x.penulis_org + ' ' + x.id).toLowerCase().includes(q); };
    let fitted = false, lastScale = '', posMap = {};
    const build = () => {
      if (!v) return;
      v.clear(); posMap = {};
      const narrow = host.clientWidth < 560, vis = visible();
      // jangkar tak terlihat: kotak pembatas fit ikut mencakup label jalur di kiri
      v.box({ size: [130, 0.01, 1], pos: [39, -0.2, 4 * ZS], opacity: 0, edges: false, color: '--bg', depthWrite: false });
      // pita era di lantai
      ERA.forEach(([id, a, b, lab], i) => {
        const x0 = xOf(a), x1 = xOf(Math.min(b, 2026.999)), on = st.era === id;
        v.box({ size: [Math.max(0.2, x1 - x0), 0.05, 8 * ZS + 6], pos: [(x0 + x1) / 2, -0.06, 4 * ZS], color: on ? '--accent' : i % 2 ? '--line-2' : '--line', opacity: on ? 0.28 : 0.5, edges: false });
        if ((!narrow && x1 - x0 >= 6) || on) v.label(lab, [(x0 + x1) / 2, 0, i % 2 ? -8 : -11.5], { cls: 'plain small' }); // pita sempit (mode linear) tanpa label agar tidak bertumpuk
      });
      // label tahun (dijarangkan menurut jarak di rel)
      let lastX = -99; const minGap = narrow ? 13 : 7;
      [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2015, 2017, 2020, 2022, 2024, 2026].forEach((yr) => { const x = xOf(yr + 0.5); if (x - lastX >= minGap) { v.label(String(yr), [x, 0, 8 * ZS + 5.5], { cls: 'plain small' }); lastX = x; } });
      // jalur per garis
      GARIS.forEach((g, k) => {
        if (!st.on.has(g)) return;
        const z = k * ZS;
        v.tube([[0, 0, z], [50, 0, z], [100, 0, z]], { color: GCOL[g], opacity: 0.55, radius: 0.09, segments: 8 }); // rel per garis keturunan
        if (!narrow) v.label(GSHORT[g], [-17, 0.4, z], { cls: 'plain small' });
      });
      // tonggak: susun bertingkat bila berdekatan di rel
      GARIS.forEach((g, k) => {
        if (!st.on.has(g)) return;
        const lane = vis.filter((x) => x.garis === g && !x.leluhur).sort((a, b) => a.t - b.t), placed = [];
        lane.forEach((m) => {
          const x = xOf(m.t); let lev = 0; while (placed.some((p) => p.lev === lev && Math.abs(p.x - x) < 1.45)) lev++;
          placed.push({ x, lev }); posMap[m.id] = [x, 0.75 + lev * 1.45, k * ZS];
          const dim = (st.era && m.bagian !== st.era) || !match(m), sel = m.id === st.sel;
          const o = { pos: [x, 0.75 + lev * 1.45, k * ZS], color: GCOL[g], opacity: dim ? 0.16 : 1, tip: `<b>${esc(m.nama)}</b><br>${tgl(m)} · ${esc(GSHORT[g])}`, onClick: () => select(m.id) };
          const mesh = GSHAPE[g] === 's' ? v.box(Object.assign({ size: sel ? [1.6, 1.6, 1.6] : [1.15, 1.15, 1.15], edges: false }, o)) : v.sphere(Object.assign({ r: sel ? 0.95 : 0.66 }, o));
          const cut = narrow ? 18 : 34;
          if (sel || (!narrow && st.q.trim() && match(m))) v.label(`${m.nama.length > cut ? m.nama.slice(0, cut - 1) + '…' : m.nama} · ${m.tahun}`, null, { follow: mesh, offset: [0, 1.6, 0], cls: sel ? '' : 'small' });
          else if (!narrow && (m.id === 'alpac1966' || m.id === 'lighthill1973')) v.label(m.id === 'alpac1966' ? '❄ ALPAC 1966' : '❄ Lighthill 1973', null, { follow: mesh, offset: m.id === 'alpac1966' ? [0, 1.2, -2.6] : [0, 1.2, 2.8], cls: 'plain small' });
        });
      });
      // leluhur Markov 1913
      const mk = byId.markov1913;
      if (st.on.has('statistik')) {
        const z = GARIS.indexOf('statistik') * ZS, dim = (st.era && mk.bagian !== st.era) || !match(mk);
        const s = v.sphere({ r: st.sel === mk.id ? 0.95 : 0.66, pos: [-4, 0.75, z], color: '--yellow', opacity: dim ? 0.16 : 1, tip: `<b>${esc(mk.nama)}</b><br>1913 · leluhur, satu-satunya sebelum 1948`, onClick: () => select(mk.id) });
        v.line([[-4, 0.75, z], [0, 0, z]], { color: '--yellow', dashed: true, opacity: 0.8 });
        if (!narrow || st.sel === mk.id) v.label(narrow ? 'Markov 1913' : 'leluhur · 1913', null, { follow: s, offset: [0, 0.6, -2.1], cls: 'plain small' });
      }
      if (!fitted || lastScale !== st.skala + st.tau) { v.fit(null, 1.0, narrow ? [0, 2.6, 1] : [0, 1.6, 1]); fitted = true; lastScale = st.skala + st.tau; }
    };
    const dek = Plot.mount(r('dekade'), ({ ctx, w, h, theme }) => {
      const vis = visible(), cnt = {}; vis.forEach((x) => { const d = Math.floor(x.tahun / 10) * 10; cnt[d] = (cnt[d] || 0) + 1; });
      const decs = [1910, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020], mx = Math.max(1, ...decs.map((d) => cnt[d] || 0));
      const a = Plot.area(w, h, { l: 10, r: 10, t: 22, b: 22 }), bw = a.w / decs.length;
      Plot.text(ctx, 'tonggak per dekade (garis yang tampil)', a.x0, 13, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      decs.forEach((d, i) => { const n = cnt[d] || 0, bh = (a.h - 12) * (n / mx), x = a.x0 + i * bw; ctx.fillStyle = d >= 2010 ? theme.accent : theme.cyan; ctx.globalAlpha = 0.85; ctx.fillRect(x + bw * 0.15, a.y1 - bh, bw * 0.7, bh); ctx.globalAlpha = 1; Plot.text(ctx, String(n), x + bw / 2, a.y1 - bh - 3, { theme, size: 10.5, align: 'center', mono: true, color: theme.ink2 }); Plot.text(ctx, (w < 480 ? "'" + String(d).slice(2) : d + 'an'), x + bw / 2, a.y1 + 14, { theme, size: 10, align: 'center', mono: true }); });
    }, { height: 132 });
    const readout = () => {
      const vis = visible(), g = gapsOf(vis), tr = byId.transformer2017, since = vis.filter((x) => x.tahun >= 2017).length;
      r('out').innerHTML = stat(`${vis.length} / ${rows.length}`, 'tonggak tampil', 'acc') +
        stat(g ? nf(g.g, 1) + ' th' : '—', g ? `jeda terpanjang: ${pendek(g.a)} → ${pendek(g.b)}` : 'jeda terpanjang') +
        stat(`${since} / ${vis.length}`, 'tonggak sejak 2017', 'cyan') +
        stat(nf(xOf(tr.t), 1) + '%', `posisi Transformer 2017 di rel (${st.skala}${st.skala === 'lensa' ? ', τ = ' + st.tau : ''})`);
      if (fallback) fallback.innerHTML = `<table><thead><tr><th>Tahun</th><th>Tonggak</th><th>Garis</th></tr></thead><tbody>${vis.slice().sort((a, b) => a.t - b.t).map((x) => `<tr><td>${tgl(x)}</td><td>${esc(x.nama)}</td><td>${GSHORT[x.garis]}</td></tr>`).join('')}</tbody></table>`;
    };
    const select = (id) => { st.sel = id; r('kartu').innerHTML = kartu(byId[id]); build(); };
    const refresh = () => { build(); dek.redraw(); readout(); };
    const syncLanes = laneBoxes(r('lanes'), st.on, refresh);
    c('skala').addEventListener('change', (e) => { st.skala = e.detail.value; r('tau-wrap').style.display = st.skala === 'lensa' ? '' : 'none'; refresh(); });
    c('tau').addEventListener('input', VAI.debounce(() => { st.tau = +c('tau').value; refresh(); }, 60));
    c('era').addEventListener('change', () => { st.era = c('era').value; refresh(); });
    c('cari').addEventListener('input', VAI.debounce(() => { st.q = c('cari').value; const hit = rows.find((x) => match(x)); if (st.q.trim() && hit) { st.sel = hit.id; r('kartu').innerHTML = kartu(hit); } refresh(); }, 160));
    c('semua').addEventListener('click', () => { GARIS.forEach((g) => st.on.add(g)); syncLanes(); refresh(); });
    c('awal').addEventListener('click', () => { if (v) v.reset(); });
    // "Putar 80 tahun": kamera menyusuri rel; berhenti sendiri saat lab keluar layar (loop V3 berhenti)
    let stopPlay = null;
    c('putar').addEventListener('click', () => {
      if (!v) return;
      if (stopPlay) { stopPlay(); return; }
      let u = 0; const DUR = 14, home = v.camera.position.clone(), tgt = v.controls.target.clone();
      c('putar').textContent = 'Hentikan';
      const playLb = v.label('', [0, 0, 0], {}); playLb.visible = false;
      const ordered = visible().filter((x) => !x.leluhur).sort((a, b) => a.t - b.t); let lastId = null;
      const off = v.onFrame((dt) => {
        u = Math.min(1, u + dt / DUR); const x = u * 100;
        v.camera.position.set(x - 10, 22, 8 * ZS + 26); v.controls.target.set(x + 8, 0, 4 * ZS);
        const passed = ordered.filter((m) => xOf(m.t) <= x + 2); const cur = passed[passed.length - 1];
        if (cur && cur.id !== lastId) { lastId = cur.id; r('kartu').innerHTML = kartu(cur); const q = posMap[cur.id]; if (q) { playLb.pos.set(q[0], q[1] + 1.6, q[2]); playLb.set(`${cur.nama.length > 34 ? cur.nama.slice(0, 33) + '…' : cur.nama} · ${cur.tahun}`); playLb.visible = true; } }
        if (u >= 1) stopPlay();
      });
      stopPlay = () => { off(); playLb.remove(); stopPlay = null; c('putar').textContent = 'Putar 80 tahun'; v.camera.position.copy(home); v.controls.target.copy(tgt); v.controls.update(); };
    });
    window.addEventListener('vai:theme', () => build()); // warna mesh dibaca ulang dari tema
    r('kartu').innerHTML = kartu(byId[st.sel]);
    refresh();
  });

  /* =====================================================================
     Lab 2 — ELIZA vs N-gram vs Model 260K (2D, aset nyata)
     ===================================================================== */
  // ---- ELIZA: port persis code/eliza_mini.py (aturan dari sidecar eliza_aturan) ----
  const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  function makeEliza() {
    const E = L().eliza, REF = E.refleksi, KU = new Set(E.stop_ku), MU = new Set(E.stop_mu);
    const norm = (t) => t.toLowerCase().replace(/[^a-z0-9\- ]+/g, ' ').replace(/\s+/g, ' ').trim();
    const isPoss = (w) => w.length > 3 && w.endsWith('ku') && !KU.has(w);
    const reflect = (f) => f.split(/\s+/).filter(Boolean).map((w) => (Object.prototype.hasOwnProperty.call(REF, w) ? REF[w] : isPoss(w) ? w.slice(0, -2) + 'mu' : w.length > 3 && w.endsWith('mu') && !MU.has(w) ? w.slice(0, -2) + 'ku' : w)).join(' ');
    const patRegex = (p) => { const parts = p.split(' '), stars = parts.map((t, i) => (t === '*' || t === '#' ? i : -1)).filter((i) => i >= 0), last = stars[stars.length - 1]; return new RegExp('^' + parts.map((t, i) => (t === '*' ? (i === last ? '(.*)' : '(.*?)') : t === '#' ? (i === last ? '(.+)' : '(.+?)') : '\\b(?:' + t.split('|').map(reEsc).join('|') + ')\\b')).join('\\s*') + '$'); };
    const RULES = E.aturan.map((a) => ({ id: a.id, kws: a.kata_kunci, rank: a.peringkat, dec: a.dekomposisi.map((d) => ({ rx: patRegex(d.pola), t: d.templat })), mem: a.memori || null }));
    const fmt = (tpl, caps) => tpl.replace(/\{(\d+)\}/g, (_, d) => (caps[+d - 1] != null ? caps[+d - 1] : ''));
    const kwPos = (s, kws) => {
      if (kws.length === 1 && kws[0] === '@POSS') { const ws = s.split(' ').filter(Boolean); for (let i = 0; i < ws.length; i++) if (isPoss(ws[i])) return i; return null; }
      let best = null; kws.forEach((k) => { const m = new RegExp('\\b' + reEsc(k) + '\\b').exec(s); if (m) { const pos = s.slice(0, m.index).split(/\s+/).filter(Boolean).length; best = best == null ? pos : Math.min(best, pos); } }); return best;
    };
    const st = { turn: {}, memory: [], dturn: 0 };
    return {
      rules: RULES.length,
      respond(text) {
        const s = norm(text), cands = [];
        RULES.forEach((ru, idx) => { const pos = kwPos(s, ru.kws); if (pos != null) cands.push([-ru.rank, pos, idx]); });
        cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
        for (const [, , idx] of cands) {
          const ru = RULES[idx];
          for (let di = 0; di < ru.dec.length; di++) {
            const m = ru.dec[di].rx.exec(s); if (!m) continue;
            const caps = m.slice(1).map((g) => reflect((g || '').trim())), key = ru.id + '/' + di, k = st.turn[key] || 0; st.turn[key] = k + 1;
            let out = ru.dec[di].t[k % ru.dec[di].t.length];
            if (ru.mem) st.memory.push(fmt(ru.mem[0], caps));
            if (out.includes('{')) out = fmt(out, caps);
            return [out.charAt(0).toUpperCase() + out.slice(1), key];
          }
        }
        if (st.memory.length) return [st.memory.shift(), 'memori'];
        const out = E.default[st.dturn % E.default.length]; st.dturn++; return [out, 'default'];
      },
    };
  }
  // ---- n-gram kata dari korpus260k (port code/ngram_korpus.py), cache per orde ----
  const kata = (t) => t.toLowerCase().match(/[a-z']+|[.,!?"]/g) || [];
  const NG = {};
  function ngram(N) {
    if (NG[N]) return NG[N];
    const K = VAI.assets && VAI.assets.korpus260k; if (!K) return null;
    const w = []; K.cerita.forEach((s) => { w.push('<s>'); kata(s).forEach((x) => w.push(x)); w.push('</s>'); });
    const ctx = []; for (let k = 0; k < N; k++) ctx.push(new Map());
    for (let i = 0; i < w.length; i++) for (let k = 0; k < N; k++) { if (i - k < 0) break; const key = w.slice(i - k, i).join('\u0001'); let m = ctx[k].get(key); if (!m) { m = new Map(); ctx[k].set(key, m); } m.set(w[i], (m.get(w[i]) || 0) + 1); }
    const uniq = []; for (let n = 1; n <= Math.max(N, 3); n++) { const s = new Set(); for (let i = 0; i + n <= w.length; i++) s.add(w.slice(i, i + n).join('\u0001')); uniq.push(s.size); }
    return (NG[N] = { N, w, ctx, uniq });
  }
  const ngDist = (lm, hist) => { for (let k = lm.N - 1; k >= 1; k--) { if (hist.length < k) continue; const m = lm.ctx[k].get(hist.slice(-k).join('\u0001')); if (m) return { k, m }; } return { k: 0, m: lm.ctx[0].get('') }; };
  const ngBest = (m) => { let bw = null, bn = -1; for (const [x, n] of m) if (n > bn || (n === bn && x < bw)) { bw = x; bn = n; } return bw; };
  function ngGen(lm, prompt, n, T, seed) {
    const ws = ['<s>', ...kata(prompt)], out = [], rng = LM.rng(seed);
    for (let s = 0; s < n; s++) {
      const { k, m } = ngDist(lm, ws); let x;
      if (!T) x = ngBest(m);
      else { const items = [...m].sort((a, b) => (a[0] < b[0] ? -1 : 1)), p = items.map(([, c0]) => Math.pow(c0, 1 / T)); x = items[LM.sample.pick(p, rng)][0]; }
      if (x === '</s>') break;
      ws.push(x); out.push({ w: x, k });
    }
    return { prompt: ws.slice(1, ws.length - out.length), out };
  }
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  let genToken = 0;
  /** Generasi 260K per potongan waktu (≤ 12 ms per frame), dibatalkan bila run baru dimulai. Loop = LM.generate (process → pick, berhenti di BOS). */
  function genChunked(m, prompt, o, done) {
    const my = ++genToken, ids = m.tok.encode(prompt), rng = LM.rng(o.seed == null ? 1 : o.seed), cache = m.newCache(), n0 = ids.length, steps = [];
    let logits = null, s = 0, busy = 0; const t0 = performance.now();
    for (let i = 0; i < n0; i++) logits = m.step(ids[i], cache);
    busy += performance.now() - t0;
    const work = () => {
      if (my !== genToken) return;
      const ta = performance.now(), tEnd = ta + 12;
      while (s < o.steps && cache.pos < m.cfg.T && performance.now() < tEnd) {
        const raw = LM.sample.softmax(logits), pr = LM.sample.process(logits, { temperature: o.temperature }, ids), nxt = LM.sample.pick(pr, rng);
        steps.push({ id: nxt, pRaw: raw[nxt] }); s++;
        if (nxt === 1) { s = o.steps; break; }
        ids.push(nxt); logits = m.step(nxt, cache);
      }
      busy += performance.now() - ta;
      if (s < o.steps && cache.pos < m.cfg.T) requestAnimationFrame(work); else done({ ids, prompt: n0, steps, ms: busy });
    };
    work();
  }
  const PRESET = [['Halo, saya merasa sedih hari ini.', 'Once upon a time'], ['Pacarku menyuruhku ke sini.', 'One day, Lily went to the park'], ['Saya punya kucing hitam.', 'Tom had a red ball']];
  VAI.lab('lab-tiga-generator', (el) => {
    const { c, r } = kit(el);
    let eliza = makeEliza(), lastRule = '—', chat = [], lastLM = null;
    const top5P = Plot.mount(r('top5'), ({ ctx, w, theme }) => {
      if (!lastLM) return;
      Plot.text(ctx, 'peluang token pertama sesudah prompt (top-5)', 6, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      Plot.hbars(ctx, { x0: 0, x1: w, y0: 24, y1: 24 + 5 * 24 }, lastLM.top5, { max: 1, labelW: Math.min(96, w * 0.3), rowH: 20, gap: 4, fmt: (x) => nf(x, 3), theme, highlight: 0 });
    }, { height: 150 });
    const drawChat = () => { r('chat').innerHTML = chat.map((m) => (m.u ? `<div class="m1-msg u">${esc(m.t)}</div>` : `<div class="m1-msg e">${esc(m.t)} <code>[${esc(m.rule)}]</code></div>`)).join('') || '<p class="muted small">Ketik kalimat berbahasa Indonesia lalu Kirim.</p>'; r('chat').scrollTop = r('chat').scrollHeight; };
    const sendEliza = (text) => { if (!text.trim()) return; const [out, rule] = eliza.respond(text); lastRule = rule; chat.push({ u: true, t: text }, { u: false, t: out, rule }); if (chat.length > 16) chat = chat.slice(-16); drawChat(); readout(); };
    const run = () => {
      const T = +c('T').value, n = +c('n').value, N = +c('orde').dataset.value, seed = +c('seed').value, prompt = c('en').value.trim() || 'Once upon a time';
      r('seed-wrap').style.display = T > 0 ? '' : 'none';
      // n-gram
      const lm = ngram(N);
      if (!lm) { r('ngram').innerHTML = '<p class="m1-warn">Aset <code>korpus260k</code> belum ada (status aset-belum-ada): kolom n-gram tidak bisa dihitung.</p>'; r('ngram-mem').textContent = ''; }
      else {
        const g = ngGen(lm, prompt, n, T, seed); let alt = 0;
        r('ngram').innerHTML = g.prompt.map((x) => `<span class="m1-tk p">${esc(x)}</span>`).join(' ') + ' ' + g.out.map((o) => { const cls = o.k === lm.N - 1 ? 'g' + (alt++ % 2 ? ' alt' : '') : o.k === 0 ? 'b1' : 'b2'; return `<span class="m1-tk ${cls}" title="${o.k + 1}-gram">${esc(o.w)}</span>`; }).join(' ');
        const full = g.out.filter((o) => o.k === lm.N - 1).length;
        lastNg = { full, total: g.out.length, uni: g.out.filter((o) => o.k === 0).length };
        const names = ['unigram', 'bigram', 'trigram', '4-gram'];
        r('ngram-mem').innerHTML = 'Pengetahuan: ' + [...Array(N).keys()].reverse().map((k) => `<b>${nf(lm.uniq[k])}</b> ${names[k]}`).join(' + ') + ` unik dari ${nf(lm.w.length)} kata.`;
        r('ngram-sub').innerHTML = `dilatih di browser dari 300 cerita aset <code>korpus260k</code> · orde ${N}`;
      }
      // model 260K: generasi dipecah per frame (≤ 12 ms per potongan) dan bisa dibatalkan; semantik sama dengan LM.generate
      const m = model(), ids = m.tok.encode(prompt);
      const pr = LM.sample.softmax(m.run(ids).last()), order = LM.sample.top(pr, 5), last = ids[ids.length - 1];
      // peringatan bahasa: kata prompt yang tak pernah muncul di korpus cerita, token byte (karakter non-ASCII), dan karakter per token
      const bytes = ids.filter((id) => id >= 3 && id < 259).length, voc = ngram(3) ? ngram(3).ctx[0].get('') : null, pw = kata(prompt), unk = voc ? pw.filter((x) => !voc.has(x)).length : 0, cpt = prompt.length / Math.max(1, ids.length - 1);
      const warn = bytes > 0 || (pw.length && unk / pw.length >= 0.5);
      r('lm-warn').style.display = warn ? '' : 'none';
      r('lm-warn').textContent = warn ? `Model ini hanya mengenal cerita anak berbahasa Inggris (vocabulary 512 token): ${unk} dari ${pw.length} kata prompt tidak pernah muncul di korpus ceritanya, dan prompt terpecah menjadi ${ids.length - 1} token kecil (${nf(cpt, 1)} karakter per token; "Once upon a time" = 4,0)${bytes ? `, ${bytes} di antaranya token byte untuk karakter non-ASCII` : ''}. Keluarannya tidak bermakna.` : '';
      r('lm').innerHTML = '<span class="muted small">membangkitkan…</span>';
      genChunked(m, prompt, { steps: n, temperature: T, seed }, (gen) => {
        let alt2 = 0;
        const pieces = gen.ids.map((id, k) => ({ id, txt: k === 0 ? '' : m.tok.piece(gen.ids[k - 1], id), gen: k >= gen.prompt }));
        r('lm').innerHTML = `<span style="white-space:pre-wrap">${pieces.slice(1).map((p) => `<span class="m1-tk ${p.gen ? 'g' + (alt2++ % 2 ? ' alt' : '') : 'p'}" title="id ${p.id}">${esc(p.txt)}</span>`).join('')}</span>`;
        lastLM = { top5: order.map((o) => ({ label: JSON.stringify(m.tok.piece(last, o.id)), value: o.p })), p1: gen.steps.length ? gen.steps[0].pRaw : 0, n: gen.steps.length, ms: gen.ms };
        top5P.redraw(); readout();
      });
    };
    let lastNg = null;
    const readout = () => {
      r('out').innerHTML = stat(esc(lastRule), 'aturan ELIZA terakhir', 'acc') +
        stat(lastNg ? (lastNg.total ? nf((100 * lastNg.full) / lastNg.total, 0) + '%' : '—') : '—', lastNg ? `kata n-gram dari konteks penuh (${lastNg.uni} mundur ke unigram)` : 'kata n-gram dari konteks penuh') +
        stat(lastLM ? nf(lastLM.p1, 3) : '—', 'p(token pertama) model 260K', 'cyan') +
        stat(lastLM ? nf(lastLM.n) : '—', 'token baru model 260K') +
        stat(lastLM ? nf(lastLM.ms, 0) + ' ms' : '—', 'waktu generasi 260K (di browser)');
    };
    c('kirim').addEventListener('click', () => { sendEliza(c('masuk').value); c('masuk').value = ''; });
    c('masuk').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); c('kirim').click(); } });
    c('ulang').addEventListener('click', () => { eliza = makeEliza(); chat = []; lastRule = '—'; drawChat(); readout(); });
    c('preset').addEventListener('change', () => { const [id, en] = PRESET[+c('preset').value]; c('en').value = en; sendEliza(id); run(); });
    c('gen').addEventListener('click', run);
    c('en').addEventListener('change', run);
    c('orde').addEventListener('change', run);
    ['T', 'n', 'seed'].forEach((k) => c(k).addEventListener('input', VAI.debounce(run, 120)));
    sendEliza(PRESET[0][0]);
    run();
  });

  /* =====================================================================
     Lab 3 — Graf Silsilah Gagasan (2D)
     ===================================================================== */
  function graph() {
    const rows = L().tonggak, E = L().silsilah, par = {}, ch = {};
    rows.forEach((x) => { par[x.id] = []; ch[x.id] = []; });
    E.forEach((e) => { par[e.ke].push(e); ch[e.dari].push(e); });
    const walk = (id, nb, key) => { const seen = new Set(), stck = [id]; while (stck.length) { const n = stck.pop(); nb[n].forEach((e) => { const x = e[key]; if (!seen.has(x)) { seen.add(x); stck.push(x); } }); } return seen; };
    const memo = {}; const lp = (id) => (memo[id] != null ? memo[id] : (memo[id] = par[id].length ? 1 + Math.max(...par[id].map((e) => lp(e.dari))) : 0));
    const byId = Object.fromEntries(rows.map((x) => [x.id, x]));
    return { rows, E, par, ch, byId, anc: (id) => walk(id, par, 'dari'), desc: (id) => walk(id, ch, 'ke'), lp,
      info(id) { const a = [...walk(id, par, 'dari')], root = a.length ? a.reduce((m, x) => (byId[x].t < byId[m].t ? x : m), a[0]) : null; return { n: a.length, root, span: root ? byId[id].tahun - byId[root].tahun : 0, lp: lp(id), desc: walk(id, ch, 'ke').size }; } };
  }
  VAI.lab('lab-silsilah', (el) => {
    const { c, r } = kit(el), G = graph(), st = { sel: 'transformer2017', on: new Set(GARIS), lintas: true, kutipan: false, hover: null };
    const sel = c('node');
    const eraOf = (x) => ERA.find(([id]) => id === x.bagian);
    sel.innerHTML = ERA.map(([id, , , lab]) => `<optgroup label="${lab}">${G.rows.filter((x) => x.bagian === id).sort((a, b) => a.t - b.t).map((x) => `<option value="${x.id}">${x.tahun} · ${esc(x.nama.length > 48 ? x.nama.slice(0, 47) + '…' : x.nama)}</option>`).join('')}</optgroup>`).join('');
    sel.value = st.sel;
    let layout = null;
    const plot = Plot.mount(r('graf'), ({ ctx, w, h, theme }) => {
      const narrow = w < 560, labW = narrow ? 62 : 100, a = { x0: labW + 18, x1: w - 10, y0: 30, y1: h - 34 }, rowH = (a.y1 - a.y0) / GARIS.length, rad = narrow ? 3.6 : 4.4;
      const X = (t) => a.x0 + ((a.x1 - a.x0) * xLens(t)) / 100;
      // posisi node + susun bertingkat di dalam baris
      const pos = {};
      GARIS.forEach((g, k) => {
        const yc = a.y0 + (k + 0.5) * rowH, lane = G.rows.filter((x) => x.garis === g).sort((p, q) => p.t - q.t), placed = [];
        lane.forEach((m) => { const x = m.leluhur ? labW + 6 : X(m.t); let lev = 0; while (placed.some((p) => p.lev === lev && Math.abs(p.x - x) < 2 * rad + 2.5)) lev++; placed.push({ x, lev }); const off = [0, -1, 1, -2, 2, -3, 3][Math.min(lev, 6)] * (rad + 2.2); pos[m.id] = [x, yc + Math.max(-rowH / 2 + rad, Math.min(rowH / 2 - rad, off))]; });
      });
      // grid baris + label
      GARIS.forEach((g, k) => { const y = a.y0 + (k + 0.5) * rowH; ctx.strokeStyle = theme.line; ctx.globalAlpha = st.on.has(g) ? 1 : 0.35; ctx.beginPath(); ctx.moveTo(labW + 2, y); ctx.lineTo(a.x1, y); ctx.stroke(); ctx.globalAlpha = 1; Plot.text(ctx, GSHORT[g], labW - 2, y + 4, { theme, size: narrow ? 9.5 : 11, align: 'right', color: st.on.has(g) ? theme.ink2 : theme.faint }); });
      (narrow ? [1970, 2000, 2017, 2026] : [1970, 1990, 2000, 2010, 2017, 2020, 2023, 2026]).forEach((yr) => { const x = X(yr); ctx.strokeStyle = theme.line; ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(x, a.y0 - 4); ctx.lineTo(x, a.y1); ctx.stroke(); ctx.setLineDash([]); Plot.text(ctx, String(yr), x, a.y0 - 10, { theme, size: 10, align: 'center', mono: true }); });
      Plot.text(ctx, '1913', labW + 6, a.y0 - 10, { theme, size: 10, align: 'center', mono: true, color: theme.yellow });
      // himpunan sorotan
      const anc = G.anc(st.sel), desc = G.desc(st.sel);
      const nodeVis = (id) => st.on.has(G.byId[id].garis);
      const edgeVis = (e) => { if (st.kutipan && e.jenis === 'konseptual') return false; const a1 = nodeVis(e.dari), b1 = nodeVis(e.ke); return (a1 && b1) || (st.lintas && (a1 || b1)); };
      const shownE = G.E.filter(edgeVis), shownN = new Set(G.rows.filter((x) => nodeVis(x.id)).map((x) => x.id)); shownE.forEach((e) => { shownN.add(e.dari); shownN.add(e.ke); });
      // sisi
      shownE.forEach((e) => {
        const [x1, y1] = pos[e.dari], [x2, y2] = pos[e.ke], inA = (anc.has(e.dari) || e.dari === st.sel) && (anc.has(e.ke) || e.ke === st.sel), inD = (desc.has(e.ke) || e.ke === st.sel) && (desc.has(e.dari) || e.dari === st.sel);
        ctx.strokeStyle = inA ? theme.violet : inD ? theme.green : theme.muted; ctx.globalAlpha = inA || inD ? 0.95 : 0.28; ctx.lineWidth = inA || inD ? 1.8 : 1; ctx.setLineDash(e.jenis === 'konseptual' ? [4, 3] : []);
        const mx = (x1 + x2) / 2; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.bezierCurveTo(mx, y1, mx, y2, x2, y2); ctx.stroke();
        ctx.setLineDash([]); ctx.globalAlpha = 1; ctx.lineWidth = 1;
      });
      // node
      const deg = (id) => G.par[id].length + G.ch[id].length;
      G.rows.forEach((x) => {
        if (!shownN.has(x.id) && x.id !== st.sel) return;
        const [px, py] = pos[x.id], own = nodeVis(x.id), isSel = x.id === st.sel, inA = anc.has(x.id), inD = desc.has(x.id);
        ctx.globalAlpha = own || isSel ? 1 : 0.45;
        ctx.fillStyle = deg(x.id) ? col(GCOL[x.garis]) : theme.faint;
        if (GSHAPE[x.garis] === 's') ctx.fillRect(px - rad, py - rad, 2 * rad, 2 * rad); else { ctx.beginPath(); ctx.arc(px, py, rad, 0, 6.2832); ctx.fill(); }
        if (inA || inD || isSel) { ctx.strokeStyle = isSel ? theme.ink : inA ? theme.violet : theme.green; ctx.lineWidth = isSel ? 2.4 : 2; ctx.beginPath(); ctx.arc(px, py, rad + 3, 0, 6.2832); ctx.stroke(); ctx.lineWidth = 1; }
        ctx.globalAlpha = 1;
      });
      const s = G.byId[st.sel], [sx, sy] = pos[st.sel];
      Plot.text(ctx, `${s.nama.length > 30 ? s.nama.slice(0, 29) + '…' : s.nama} · ${s.tahun}`, Math.min(Math.max(sx, a.x0 + 70), a.x1 - 70), sy - rad - 7, { theme, size: 11.5, weight: 700, align: 'center', color: theme.ink });
      if (!shownE.length) Plot.text(ctx, st.lintas ? 'Tidak ada sisi untuk garis yang dipilih.' : 'Tidak ada sisi di dalam garis ini; nyalakan "sisi lintas garis".', (a.x0 + a.x1) / 2, a.y1 + 22, { theme, size: 12, align: 'center', color: theme.orange });
      else Plot.legendWrap(ctx, [{ label: 'leluhur', color: theme.violet }, { label: 'keturunan', color: theme.green }, { label: 'konseptual', color: theme.muted, dash: [4, 3] }], narrow ? 8 : a.x0, a.y1 + 22, w - (narrow ? 16 : a.x0 + 8), theme);
      layout = { pos, rad, shownN, nEdges: shownE.length };
    }, { height: 480 });
    const pick = (e) => { if (!layout) return null; const p = plot.pos(e); let best = null, bd = 12; for (const id of Object.keys(layout.pos)) { if (!layout.shownN.has(id) && id !== st.sel) continue; const [x, y] = layout.pos[id], d = Math.hypot(x - p.x, y - p.y); if (d < bd) { bd = d; best = id; } } return { id: best, p }; };
    const tip = r('tip');
    r('graf').addEventListener('mousemove', (e) => { const h = pick(e); if (h && h.id) { const x = G.byId[h.id]; tip.innerHTML = `<b>${esc(x.nama)}</b><br>${tgl(x)} · ${GSHORT[x.garis]} · ${G.par[h.id].length} masuk, ${G.ch[h.id].length} keluar`; tip.style.display = 'block'; const stage = r('graf').parentElement.getBoundingClientRect(), cr = r('graf').getBoundingClientRect(); tip.style.left = Math.min(cr.left - stage.left + h.p.x + 12, stage.width - 250) + 'px'; tip.style.top = (cr.top - stage.top + h.p.y + 12) + 'px'; r('graf').style.cursor = 'pointer'; } else { tip.style.display = 'none'; r('graf').style.cursor = ''; } });
    r('graf').addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    r('graf').addEventListener('click', (e) => { const h = pick(e); if (h && h.id) { st.sel = h.id; sel.value = h.id; update(); } });
    const update = () => {
      const s = G.byId[st.sel], f = G.info(st.sel);
      plot.redraw();
      requestAnimationFrame(() => {
        r('out').innerHTML = stat(nf(f.n), 'jumlah leluhur', 'acc') + stat(f.root ? pendek(G.byId[f.root]) : '—', 'leluhur tertua') + stat(f.root ? nf(f.span) + ' th' : '—', 'rentang tahun') + stat(nf(f.lp) + ' sisi', 'jalur terpanjang ke tonggak ini', 'cyan') + stat(nf(f.desc), 'jumlah keturunan') + stat(layout ? nf(layout.nEdges) : '—', 'sisi tampil');
      });
      const li = (e, dir) => { const o = G.byId[dir === 'in' ? e.dari : e.ke]; return `<li>${dir === 'in' ? '← ' : '→ '}<b>${esc(o.nama.slice(0, 44))}</b> (${o.tahun})${e.jenis === 'konseptual' ? ' <i>konseptual</i>' : ''}: ${esc(e.alasan)} <a href="${esc(e.sumber_url)}" target="_blank" rel="noopener">sumber</a></li>`; };
      r('info').innerHTML = `<h4>${esc(s.nama)}</h4><div class="small muted">${tgl(s)} · ${GSHORT[s.garis]} · era ${esc((eraOf(s) || [])[3] || '')}</div>${G.par[s.id].length ? `<p class="small mb0"><b>Dipengaruhi oleh</b></p><ul class="small">${G.par[s.id].map((e) => li(e, 'in')).join('')}</ul>` : '<p class="small">Tidak punya leluhur langsung di dataset ini.</p>'}${G.ch[s.id].length ? `<p class="small mb0"><b>Memengaruhi</b></p><ul class="small">${G.ch[s.id].map((e) => li(e, 'out')).join('')}</ul>` : ''}`;
    };
    const syncLanes = laneBoxes(r('lanes'), st.on, update);
    sel.addEventListener('change', () => { st.sel = sel.value; update(); });
    c('lintas').addEventListener('change', () => { st.lintas = c('lintas').checked; update(); });
    c('kutipan').addEventListener('change', () => { st.kutipan = c('kutipan').checked; update(); });
    c('reset').addEventListener('click', () => { st.sel = 'transformer2017'; sel.value = st.sel; GARIS.forEach((g) => st.on.add(g)); syncLanes(); c('lintas').checked = st.lintas = true; c('kutipan').checked = st.kutipan = false; update(); });
    update();
  });

  /* =====================================================================
     Lab 4 — Satu Tugas, Tujuh Era (2D)
     ===================================================================== */
  const ASAL = { tangan: ['--muted', 'buatan tangan', true], data: ['--yellow', 'dari hitungan data', false], dipelajari: ['--green', 'dipelajari', false], eksternal: ['--cyan', 'eksternal (tool)', false] };
  const porsi = (era) => { const k = era.komponen, inM = k.filter((x) => x.lokasi === 'model'), lrn = (arr) => arr.filter((x) => x.asal === 'dipelajari' || x.asal === 'data').length; return { n: k.length, all: lrn(k) / k.length, model: inM.length ? lrn(inM) / inM.length : 0, sekitar: k.length - inM.length }; };
  VAI.lab('lab-paradigma', (el) => {
    const { c, r } = kit(el), P = L().pipeline, byId = Object.fromEntries(L().tonggak.map((x) => [x.id, x]));
    let boxes = [], hover = null;
    const wrap = (ctx, text, maxW) => { const words = text.split(' '), lines = []; let cur = ''; words.forEach((w0) => { const t = cur ? cur + ' ' + w0 : w0; if (ctx.measureText(t).width > maxW && cur) { lines.push(cur); cur = w0; } else cur = t; }); if (cur) lines.push(cur); return lines; };
    const drawBox = (ctx, b, theme, faded) => {
      const [cv, , hatch] = ASAL[b.k.asal] || ASAL.tangan, cc = col(cv);
      ctx.save(); ctx.globalAlpha = faded ? 0.35 : 1;
      ctx.fillStyle = cc; ctx.globalAlpha = (faded ? 0.35 : 1) * 0.18; Plot.rrect(ctx, b.x, b.y, b.w, b.h, 8); ctx.fill(); ctx.globalAlpha = faded ? 0.35 : 1;
      if (hatch) { ctx.save(); Plot.rrect(ctx, b.x, b.y, b.w, b.h, 8); ctx.clip(); ctx.strokeStyle = cc; ctx.globalAlpha = (faded ? 0.35 : 1) * 0.35; for (let s = -b.h; s < b.w; s += 7) { ctx.beginPath(); ctx.moveTo(b.x + s, b.y + b.h); ctx.lineTo(b.x + s + b.h, b.y); ctx.stroke(); } ctx.restore(); }
      ctx.strokeStyle = cc; ctx.lineWidth = hover === b ? 2.4 : 1.3; if (faded) ctx.setLineDash([4, 3]); Plot.rrect(ctx, b.x + 0.5, b.y + 0.5, b.w - 1, b.h - 1, 8); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = theme.ink; ctx.font = `600 11.5px ${theme.font}`; ctx.textAlign = 'center';
      const lines = wrap(ctx, (faded ? '✕ ' : '') + b.k.nama, b.w - 12).slice(0, 4), lh = 14, y0 = b.y + b.h / 2 - ((lines.length - 1) * lh) / 2 + 4;
      lines.forEach((ln, i) => ctx.fillText(ln, b.x + b.w / 2, y0 + i * lh)); ctx.textAlign = 'left'; ctx.restore();
    };
    const pipa = Plot.mount(r('pipa'), ({ ctx, w, h, theme }) => {
      const k = +c('era').value, era = P[k - 1], prev = P[k - 2], cmp = c('banding').checked && prev, narrow = w < 620;
      const inM = era.komponen.filter((x) => x.lokasi === 'model'), outM = era.komponen.filter((x) => x.lokasi !== 'model');
      boxes = [];
      Plot.text(ctx, `${era.id} · ${era.nama} (${era.periode})`, 8, 16, { theme, size: 13, weight: 700, color: theme.ink });
      // legenda asal
      const leg = Object.entries(ASAL).map(([, [cv, lab]]) => ({ label: lab, color: col(cv), mark: 'box' }));
      const legRows = Plot.legendWrap(ctx, leg, 8, 36, w - 16, theme);
      let top = 36 + 16 * legRows;
      if (cmp) {
        const lost = era.hilang; Plot.text(ctx, 'hilang dibanding ' + prev.id + ':', 8, top + 8, { theme, size: 11, color: theme.muted }); top += 14;
        const lw = narrow ? w - 16 : (w - 16 - 10 * (lost.length - 1)) / Math.max(1, lost.length);
        lost.forEach((t, i) => { const b = { x: narrow ? 8 : 8 + i * (lw + 10), y: narrow ? top + i * 40 : top, w: lw, h: 34, k: { nama: t, asal: 'tangan', fungsi: 'komponen era sebelumnya yang tidak lagi dipakai', lokasi: '—' }, lost: true }; drawBox(ctx, b, theme, true); });
        top += narrow ? lost.length * 40 + 6 : 42;
      }
      if (!narrow) {
        const fw = w * (outM.length ? 0.72 : 0.98), fx = 8, fy = top + 6, fh = 104, gap = 16, bw = (fw - 24 - gap * (inM.length - 1)) / inM.length;
        ctx.strokeStyle = theme.line2; ctx.setLineDash([5, 4]); Plot.rrect(ctx, fx, fy, fw, fh, 12); ctx.stroke(); ctx.setLineDash([]);
        Plot.text(ctx, 'model', fx + 10, fy + 15, { theme, size: 11, weight: 650, color: theme.muted });
        inM.forEach((kk, i) => { const b = { x: fx + 12 + i * (bw + gap), y: fy + 24, w: bw, h: 66, k: kk }; boxes.push(b); drawBox(ctx, b, theme); if (i) Plot.arrow(ctx, b.x - gap + 2, b.y + 33, b.x - 2, b.y + 33, theme.muted, 6, 1.3); });
        const ox = fx + fw + 18, ow = w - ox - 8;
        outM.forEach((kk, i) => { const b = { x: ox, y: fy + 4 + i * 52, w: ow, h: 44, k: kk }; boxes.push(b); drawBox(ctx, b, theme); });
        if (outM.length) { Plot.arrow(ctx, fx + fw + 2, fy + fh / 2, ox - 3, fy + fh / 2, theme.muted, 6, 1.3); Plot.text(ctx, 'di sekitar model', ox, fy - 2, { theme, size: 11, weight: 650, color: theme.muted }); }
        const need = fy + Math.max(fh, outM.length * 52) + 12; if (Math.abs(need - h) > 4) requestAnimationFrame(() => pipa.setHeight(need));
      } else {
        const fx = 8, fy = top + 6, fw = w - 16, bh = 40, gap = 8, fh = 26 + inM.length * (bh + gap);
        ctx.strokeStyle = theme.line2; ctx.setLineDash([5, 4]); Plot.rrect(ctx, fx, fy, fw, fh, 12); ctx.stroke(); ctx.setLineDash([]);
        Plot.text(ctx, 'model', fx + 10, fy + 15, { theme, size: 11, weight: 650, color: theme.muted });
        inM.forEach((kk, i) => { const b = { x: fx + 10, y: fy + 22 + i * (bh + gap), w: fw - 20, h: bh, k: kk }; boxes.push(b); drawBox(ctx, b, theme); });
        let y = fy + fh + 18; if (outM.length) Plot.text(ctx, 'di sekitar model', fx, y, { theme, size: 11, weight: 650, color: theme.muted });
        outM.forEach((kk, i) => { const b = { x: fx, y: y + 8 + i * (bh + gap), w: fw, h: bh, k: kk }; boxes.push(b); drawBox(ctx, b, theme); });
        const need = outM.length ? y + 8 + outM.length * (bh + gap) + 8 : fy + fh + 10; if (Math.abs(need - h) > 4) requestAnimationFrame(() => pipa.setHeight(need));
      }
    }, { height: 250 });
    const porsiP = Plot.mount(r('porsi'), ({ ctx, w, h, theme }) => {
      const legI = [{ label: 'dipelajari di dalam model', color: theme.green, mark: 'box' }, { label: 'dipelajari keseluruhan', color: theme.accent }, { label: 'komponen di sekitar model (kotak abu)', color: theme.muted, mark: 'box' }], legR = Plot.legendRows(ctx, legI, w - 48, theme).length;
      const k = +c('era').value, a = Plot.area(w, h, { l: 40, r: 12, t: 18 + 16 * legR, b: 40 }), { sx, sy } = Plot.axes(ctx, a, { x: [0.5, 7.5], y: [0, 1], xticks: [1, 2, 3, 4, 5, 6, 7], yticks: [0, 0.25, 0.5, 0.75, 1], xfmt: (v) => 'P' + v, yfmt: (v) => nfa(v, 2), theme, grid: true });
      const ps = P.map(porsi), bw = (a.w / 7) * 0.5;
      ps.forEach((p, i) => { const x = sx(i + 1); ctx.fillStyle = theme.green; ctx.globalAlpha = i + 1 === k ? 0.95 : 0.45; ctx.fillRect(x - bw / 2, sy(p.model), bw, a.y1 - sy(p.model)); ctx.globalAlpha = 1; if (i + 1 === k) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.strokeRect(x - bw / 2 - 1.5, sy(p.model) - 1.5, bw + 3, a.y1 - sy(p.model) + 1.5); ctx.lineWidth = 1; } for (let q = 0; q < p.sekitar; q++) { ctx.fillStyle = theme.muted; ctx.fillRect(x - 9 + q * 10, a.y1 + 20, 8, 8); } });
      Plot.line(ctx, ps.map((_, i) => i + 1), ps.map((p) => p.all), sx, sy, { color: theme.accent, width: 2 });
      ps.forEach((p, i) => Plot.dot(ctx, sx(i + 1), sy(p.all), 3.6, theme.accent));
      Plot.legendWrap(ctx, legI, a.x0, 14, w - 48, theme);
      const need = 230 + 16 * (legR - 1); if (Math.abs(need - h) > 2) requestAnimationFrame(() => porsiP.setHeight(need));
    }, { height: 230 });
    const info = (b) => {
      const k = +c('era').value, era = P[k - 1];
      if (b) { r('info').innerHTML = `<h4>${esc(b.k.nama)}</h4><p class="small mb0"><b>Fungsi:</b> ${esc(b.k.fungsi)}<br><b>Asal:</b> ${esc((ASAL[b.k.asal] || [])[1] || b.k.asal)} · <b>Lokasi:</b> ${b.k.lokasi === 'model' ? 'di dalam model' : b.k.lokasi === 'sekitar' ? 'di sekitar model' : '—'}</p>`; return; }
      r('info').innerHTML = `<h4>${era.id} · ${esc(era.nama)}</h4><p class="small"><b>Pelajaran:</b> ${esc(era.pelajaran)}</p><p class="small mb0"><b>Tonggak contoh:</b> ${era.contoh.map((id) => byId[id] ? `${esc(byId[id].nama.split(':')[0])} (${byId[id].tahun})` : id).join(', ')}</p>`;
    };
    const update = () => {
      const k = +c('era').value, p = porsi(P[k - 1]);
      pipa.redraw(); porsiP.redraw(); info(null);
      r('out').innerHTML = stat(nf(p.model, 3), 'porsi dipelajari di dalam model', 'acc') + stat(nf(p.all, 2), 'porsi dipelajari keseluruhan') + stat(nf(p.sekitar), 'komponen di sekitar model', 'cyan') + stat(nf(p.n), 'komponen');
    };
    const hit = (e) => { const p = pipa.pos(e); return boxes.find((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h) || null; };
    r('pipa').addEventListener('mousemove', (e) => { const b = hit(e); if (b !== hover) { hover = b; info(b); pipa.redraw(); } r('pipa').style.cursor = b ? 'help' : ''; });
    r('pipa').addEventListener('mouseleave', () => { if (hover) { hover = null; info(null); pipa.redraw(); } });
    r('pipa').addEventListener('click', (e) => { const b = hit(e); hover = b; info(b); pipa.redraw(); });
    c('era').addEventListener('input', update);
    c('banding').addEventListener('change', update);
    update();
  });

  /* =====================================================================
     Lab 5 — Empat Kurva Skala (2D)
     ===================================================================== */
  const ty = (s) => { const [y, m] = s.split('-').map(Number); return y + (m - 0.5) / 12; };
  const EPOCH = [ // pihak ketiga: Epoch AI, MMLU ≥ 86, harga campuran input:output 3:1 (R01 §5.1, §15.4)
    { tanggal: '2023-03', model: 'GPT-4-0314 (kemampuan setara GPT-4)', nilai: 37.5, kondisi: 'campuran 3:1 dari $30/$60; baris ini tidak terlihat di potongan tabel yang dibaca verifikator, tetapi konsisten dengan harga list', keyakinan: 'sedang' },
    { tanggal: '2023-11', model: 'GPT-4 Turbo (kemampuan setara GPT-4)', nilai: 15.0, kondisi: 'harga campuran 3:1, tabel Epoch AI', keyakinan: 'tinggi' },
    { tanggal: '2024-05', model: 'GPT-4o (kemampuan setara GPT-4)', nilai: 7.5, kondisi: 'harga campuran 3:1, tabel Epoch AI', keyakinan: 'tinggi' },
    { tanggal: '2025-02', model: 'Gemini 2.0 Flash (kemampuan setara GPT-4)', nilai: 0.18, kondisi: 'harga campuran 3:1, tabel Epoch AI', keyakinan: 'tinggi' },
  ].map((p) => Object.assign({ sumber_url: 'https://epoch.ai/data-insights/llm-inference-price-trends', seri: 'Kemampuan setara GPT-4 (Epoch AI)' }, p));
  const SERI = { 'OpenAI flagship': '--accent', 'OpenAI hemat': '--orange', 'Anthropic Opus': '--violet', 'Anthropic tier teratas': '--cyan', Google: '--green', 'Kemampuan setara GPT-4 (Epoch AI)': '--yellow' };
  const kp = (p) => p.tanggal + '|' + p.model;
  const fit = (pts) => { const n = pts.length; if (n < 2) return null; let sx = 0, sy = 0, sxx = 0, sxy = 0; pts.forEach(([x, y]) => { sx += x; sy += y; sxx += x * x; sxy += x * y; }); const b = (n * sxy - sx * sy) / (n * sxx - sx * sx); return { b, a: (sy - b * sx) / n, g: Math.pow(10, b), dbl: b > 0 ? Math.log10(2) / b : null }; };
  const fmtVal = (v, kind) => { if (kind === 'harga') return '$' + nfa(v, v < 1 ? 2 : 2); if (kind === 'konteks') return nf(v) + ' token'; if (v >= 1e12) return nfa(v / 1e12, 2) + 'T'; if (v >= 1e9) return nfa(v / 1e9, v >= 1e11 ? 0 : 1) + 'B'; if (v >= 1e6) return nfa(v / 1e6, 0) + 'M'; return nf(v); };
  function seriesFor(st) {
    const K = L().kurva, kind = st.kurva, R = st.rentang === 'all' ? null : st.rentang.split('-').map(Number);
    const inR = (p) => !R || (+p.tanggal.slice(0, 4) >= R[0] && +p.tanggal.slice(0, 4) <= R[1]);
    if (kind === 'harga') {
      const all = K.harga.map((p) => Object.assign({}, p, { v: p.nilai[st.io] })).concat(EPOCH.map((p) => Object.assign({}, p, { v: p.nilai })));
      return Object.keys(SERI).filter((s) => st.seri.has(s)).map((s) => ({ name: s, color: SERI[s], pts: all.filter((p) => p.seri === s && inR(p)) })).filter((s) => s.pts.length);
    }
    const pts = K[kind].filter(inR).map((p) => Object.assign({}, p, { v: kind === 'parameter' && st.aktif && p.aktif ? p.aktif : p.nilai, moe: !!p.aktif }));
    return [{ name: kind, color: kind === 'parameter' ? '--violet' : kind === 'konteks' ? '--cyan' : '--orange', pts }];
  }
  VAI.lab('lab-grafik-skala', (el) => {
    const { c, r } = kit(el), st = { kurva: 'parameter', log: true, rentang: 'all', aktif: false, io: 'out', seri: new Set(['OpenAI flagship', 'OpenAI hemat', 'Kemampuan setara GPT-4 (Epoch AI)']), dua: false, picked: [] };
    let geo = null, ready = false;
    r('seri').innerHTML = Object.keys(SERI).map((s) => `<label><input type="checkbox" value="${esc(s)}" ${st.seri.has(s) ? 'checked' : ''}><i class="m1-sw c" style="background:var(${SERI[s]})"></i>${esc(s.replace(' (Epoch AI)', ' · Epoch AI'))}</label>`).join('');
    const plot = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      if (!ready) return;
      const S = seriesFor(st), pts = S.flatMap((s) => s.pts.map((p) => Object.assign(p, { color: col(s.color), sname: s.name }))), narrow = w < 560;
      const a = Plot.area(w, h, { l: narrow ? 50 : 62, r: 14, t: 30, b: 40 });
      if (!pts.length) { Plot.text(ctx, 'Tidak ada titik pada rentang/seri ini.', w / 2, h / 2, { theme, align: 'center', size: 13 }); geo = null; return; }
      const ts = pts.map((p) => ty(p.tanggal)), vs = pts.map((p) => p.v);
      const xr = [Math.floor(Math.min(...ts) - 0.3), Math.ceil(Math.max(...ts) + 0.3)];
      let yr = st.log ? [Math.pow(10, Math.floor(Math.log10(Math.min(...vs)))), Math.pow(10, Math.ceil(Math.log10(Math.max(...vs)) + 0.05))] : [0, Math.max(...vs) * 1.1];
      const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: yr, ylog: st.log, xfmt: (v) => String(v), yfmt: (v) => (st.kurva === 'harga' ? '$' + Plot.fmt(v) : st.kurva === 'konteks' ? Plot.fmt(v) : fmtVal(v, st.kurva)), xticks: Math.max(2, Math.floor(a.w / (narrow ? 70 : 80))), theme, xthin: true });
      // tren per seri
      const trends = [];
      S.forEach((s) => { const f = fit(s.pts.map((p) => [ty(p.tanggal), Math.log10(p.v)])); if (!f) return; trends.push({ s, f }); const t0 = Math.min(...s.pts.map((p) => ty(p.tanggal))), t1 = Math.max(...s.pts.map((p) => ty(p.tanggal))); ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip(); ctx.strokeStyle = col(s.color); ctx.setLineDash([6, 4]); ctx.lineWidth = 1.4; ctx.globalAlpha = 0.85; ctx.beginPath(); const N = 30; for (let i = 0; i <= N; i++) { const t = t0 + ((t1 - t0) * i) / N, yy = sy(Math.pow(10, f.a + f.b * t)); if (i) ctx.lineTo(sx(t), yy); else ctx.moveTo(sx(t), yy); } ctx.stroke(); ctx.restore(); });
      // garis dua titik
      if (st.dua && st.picked.length === 2) { const [p, q] = st.picked; ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(sx(ty(p.tanggal)), sy(p.v)); ctx.lineTo(sx(ty(q.tanggal)), sy(q.v)); ctx.stroke(); ctx.lineWidth = 1; }
      // titik (+ geser horizontal untuk tanggal kembar)
      const seen = {}, geom = [], lbl = [];
      pts.forEach((p) => {
        const key = p.tanggal + '|' + p.sname, kx = (seen[key] = (seen[key] || 0) + 1) - 1, x = sx(ty(p.tanggal)) + kx * 7, y = sy(p.v), hollow = p.keyakinan === 'sedang' || p.tanggal > '2026-12';
        ctx.lineWidth = 1.8; ctx.strokeStyle = p.color; ctx.fillStyle = hollow ? theme.bg : p.color;
        if (p.moe) { ctx.beginPath(); ctx.moveTo(x, y - 6); ctx.lineTo(x + 6, y); ctx.lineTo(x, y + 6); ctx.lineTo(x - 6, y); ctx.closePath(); ctx.fill(); ctx.stroke(); }
        else { ctx.beginPath(); ctx.arc(x, y, 4.6, 0, 6.2832); ctx.fill(); ctx.stroke(); }
        if (st.picked.some((q) => kp(q) === kp(p))) { ctx.strokeStyle = theme.ink; ctx.beginPath(); ctx.arc(x, y, 8.5, 0, 6.2832); ctx.stroke(); }
        ctx.lineWidth = 1; geom.push({ x, y, p });
      });
      // label: coba kanan, kiri, bawah, atas; lewati bila menabrak label lain, titik lain, atau tepi
      ctx.save(); ctx.font = `500 10.5px ${theme.font}`;
      const free = (rx, ry, tw, self) => rx > a.x0 + 2 && rx + tw < a.x1 + 2 && ry - 10 > a.y0 + (st.kurva === 'parameter' || st.kurva === 'harga' ? 16 : 2) && ry < a.y1 - 2 && !lbl.some((q) => Math.abs(q[1] - ry) < 12 && rx < q[0] + q[2] + 4 && q[0] < rx + tw + 4) && !geom.some((o) => o !== self && o.x > rx - 6 && o.x < rx + tw + 6 && o.y > ry - 15 && o.y < ry + 5);
      geom.slice().sort((g1, g2) => (g2.p.keyakinan === 'tinggi') - (g1.p.keyakinan === 'tinggi')).forEach((g) => {
        if (narrow && st.kurva === 'harga') return;
        const name = g.p.model.replace(' (kemampuan setara GPT-4)', '').replace(' (peluncuran)', '') + (g.p.tanggal > '2026-12' ? ' (terjadwal)' : ''), tw = ctx.measureText(name).width;
        const cand = [[g.x + 8, g.y - 6], [g.x - 8 - tw, g.y - 6], [g.x + 8, g.y + 15], [g.x - tw / 2, g.y - 11], [g.x - tw / 2, g.y + 19]];
        const ok = cand.find(([rx, ry]) => free(rx, ry, tw, g));
        if (ok) { lbl.push([ok[0], ok[1], tw]); Plot.text(ctx, name, ok[0], ok[1], { theme, size: 10.5, color: theme.ink2 }); }
      });
      ctx.restore();
      if (st.kurva === 'parameter') Plot.text(ctx, Plot.fitText(ctx, ['GPT-4/5/6, Claude, Gemini: ukuran tidak dipublikasikan', 'Model tertutup: ukuran tidak dipublikasikan', 'Model tertutup: tidak dipublikasikan'], a.w - 12, { size: 11, theme }), a.x0 + 6, a.y0 + 12, { theme, size: 11, color: theme.orange });
      if (st.kurva === 'harga') { const io = st.io === 'out' ? 'output' : 'input'; Plot.text(ctx, Plot.fitText(ctx, [`USD per 1 juta token ${io} (Epoch: harga campuran 3:1)`, `USD/1M token ${io}; Epoch: campuran 3:1`, `USD/1M ${io}`], a.w - 12, { size: 11, theme }), a.x0 + 6, a.y0 + 12, { theme, size: 11, color: theme.muted }); }
      const ylabel = { parameter: st.aktif ? 'parameter aktif per token' : 'parameter (total)', token_training: 'token training', konteks: 'panjang konteks (token)', harga: 'USD / 1M token' }[st.kurva];
      Plot.text(ctx, ylabel, a.x0, a.y0 - 12, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      geo = { geom, trends, S }; el._geo = () => geo; // kait QA (probe): posisi titik di kanvas
      readout();
    }, { height: 400 });
    const readout = () => {
      if (!geo) { r('out').innerHTML = ''; return; }
      let html = '';
      const S = geo.S;
      if (st.kurva !== 'harga') {
        const t = geo.trends[0], pts = S[0].pts.slice().sort((p, q) => ty(p.tanggal) - ty(q.tanggal));
        html += stat(nf(pts.length), 'titik') + stat(t ? '×' + nfa(t.f.g, 3) + '/th' : '—', 'tren (least squares log₁₀)', 'acc') + stat(t ? (t.f.dbl ? nfa(t.f.dbl, 3) + ' th' : 'turun') : '—', 'waktu penggandaan') + stat(pts.length > 1 ? '×' + nfa(pts[pts.length - 1].v / pts[0].v, pts[pts.length - 1].v / pts[0].v < 10 ? 2 : 0) : '—', `${esc(pts[0].model)} → ${esc(pts[pts.length - 1].model)}`, 'cyan');
      } else {
        geo.trends.forEach(({ s, f }) => { html += stat('×' + nfa(f.g, 3) + '/th', `${esc(s.name)} (${s.pts.length} titik)`, s.name.startsWith('Kemampuan') ? 'good' : ''); });
        S.filter((s) => s.pts.length < 2).forEach((s) => { html += stat('—', `${esc(s.name)}: ${s.pts.length} titik, tidak ada tren`); });
      }
      if (st.dua) {
        if (st.picked.length === 2) { const [p, q] = st.picked.slice().sort((x, y) => ty(x.tanggal) - ty(y.tanggal)), dt = ty(q.tanggal) - ty(p.tanggal); html += stat(dt > 0 ? '×' + nfa(Math.pow(q.v / p.v, 1 / dt), 3) + '/th' : 'tanggal sama', `dua titik: ${esc(p.model)} → ${esc(q.model)}, kelipatan ×${nfa(q.v / p.v, q.v / p.v < 10 ? 3 : 0)}`, 'good'); }
        else html += stat(`${st.picked.length}/2`, 'klik dua titik di grafik');
      }
      r('out').innerHTML = html;
    };
    const near = (e) => { if (!geo) return null; const p = plot.pos(e); let best = null, bd = 13; geo.geom.forEach((g) => { const d = Math.hypot(g.x - p.x, g.y - p.y); if (d < bd) { bd = d; best = g; } }); return best ? Object.assign({ m: p }, best) : null; };
    const detail = (p) => { const kind = st.kurva, val = kind === 'harga' ? (p.nilai && p.nilai.in != null ? `$${nfa(p.nilai.in, 2)} / $${nfa(p.nilai.out, 2)} (in/out)` : '$' + nfa(p.v, 2) + ' (campuran 3:1)') : fmtVal(p.v, kind) + (kind === 'parameter' && p.aktif ? ` (total ${fmtVal(p.nilai, kind)}, aktif ${fmtVal(p.aktif, kind)})` : ''); const extra = p.model.startsWith('GPT (GPT-1)') ? ' Makalah GPT-1 sendiri tidak mencantumkan total parameter (FACTS §3).' : ''; return `<b>${esc(p.model)}</b> · ${BULAN[+p.tanggal.slice(5) - 1]} ${p.tanggal.slice(0, 4)}<br>${val}<br><span class="small">${esc(p.kondisi)}${extra}</span><br><span class="small">keyakinan: ${esc(p.keyakinan)}${p.seri ? ' · seri: ' + esc(p.seri) : ''}</span>`; };
    const tip = r('tip');
    r('plot').addEventListener('mousemove', (e) => { const g = near(e); if (g) { tip.innerHTML = detail(g.p); tip.style.display = 'block'; const stage = r('plot').parentElement.getBoundingClientRect(), cr = r('plot').getBoundingClientRect(); tip.style.left = Math.max(4, Math.min(cr.left - stage.left + g.x + 12, stage.width - 310)) + 'px'; tip.style.top = (cr.top - stage.top + g.y + 12) + 'px'; r('plot').style.cursor = 'pointer'; } else { tip.style.display = 'none'; r('plot').style.cursor = ''; } });
    r('plot').addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    r('plot').addEventListener('click', (e) => { const g = near(e); if (!g) return; if (st.dua) { if (st.picked.length >= 2) st.picked = []; if (!st.picked.some((q) => kp(q) === kp(g.p))) st.picked.push(g.p); plot.redraw(); } r('info').innerHTML = detail(g.p) + `<p class="small mb0"><a href="${esc(g.p.sumber_url)}" target="_blank" rel="noopener">Buka sumber</a></p>`; });
    const sync = () => { const p = st.kurva === 'parameter', hg = st.kurva === 'harga'; r('aktif-wrap').style.display = p ? '' : 'none'; r('io-wrap').style.display = hg ? '' : 'none'; r('seri-wrap').style.display = hg ? '' : 'none'; };
    const redo = () => { st.picked = []; sync(); plot.redraw(); r('info').innerHTML = '<p class="small mb0">Arahkan kursor ke titik untuk sumber dan kondisinya; klik untuk menyimpan rinciannya di sini.</p>'; };
    c('kurva').addEventListener('change', (e) => { st.kurva = e.detail.value; redo(); });
    c('sumbu').addEventListener('change', (e) => { st.log = e.detail.value === 'log'; plot.redraw(); });
    c('rentang').addEventListener('change', () => { st.rentang = c('rentang').value; redo(); });
    c('aktif').addEventListener('change', () => { st.aktif = c('aktif').checked; redo(); });
    c('io').addEventListener('change', (e) => { st.io = e.detail.value; redo(); });
    r('seri').addEventListener('change', (e) => { const i = e.target.closest('input'); if (!i) return; if (i.checked) st.seri.add(i.value); else st.seri.delete(i.value); redo(); });
    c('dua').addEventListener('change', () => { st.dua = c('dua').checked; st.picked = []; plot.redraw(); });
    ready = true;
    redo();
  });

  /* ---------- selftest: nilai acuan dari riset R01 §7 (Python), bukan dari kode lab ini ---------- */
  (VAI.m01 = VAI.m01 || {}).selftest = () => {
    const row = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    const out = [], rows = L().tonggak, by = Object.fromEntries(rows.map((x) => [x.id, x]));
    // Lab 1 — rel waktu
    out.push(row('lab-rel-waktu-3d', 'x_linear transformer2017 (87,922)', xLin(by.transformer2017.t), 87.922, 5e-4),
      row('lab-rel-waktu-3d', 'x_lensa τ=3 transformer2017 (56,759)', xLens(by.transformer2017.t), 56.759, 5e-4),
      row('lab-rel-waktu-3d', 'x_lensa τ=3 r1_2025 (84,811)', xLens(by.r1_2025.t), 84.811, 5e-4),
      row('lab-rel-waktu-3d', 'x_lensa τ=3 opus56_2026 (99,583)', xLens(by.opus56_2026.t), 99.583, 5e-4),
      row('lab-rel-waktu-3d', 'jumlah tonggak = 109', rows.length, 109, 0),
      row('lab-rel-waktu-3d', 'tonggak sejak 2017 = 75', rows.filter((x) => x.tahun >= 2017).length, 75, 0),
      row('lab-rel-waktu-3d', 'jeda terpanjang 10,5 th (jelinek1976 → backprop1986)', (() => { const g = gapsOf(rows); return g.a.id === 'jelinek1976' && g.b.id === 'backprop1986' ? g.g : -1; })(), 10.5, 1e-3),
      row('lab-rel-waktu-3d', 'garis arsitektur = 18 tonggak', rows.filter((x) => x.garis === 'arsitektur').length, 18, 0));
    // Lab 2 — tiga generator
    const E = makeEliza(), V = L().eliza.vektor_uji; let ok = 0, n = 0;
    Object.values(V).forEach((dialog) => { const e = makeEliza(); dialog.forEach((t) => { const [o, rule] = e.respond(t.masuk); n++; if (o === t.keluar && rule === t.aturan) ok++; }); });
    out.push(row('lab-tiga-generator', 'ELIZA: vektor uji cocok (15/15)', ok, 15, 0), row('lab-tiga-generator', 'ELIZA: jumlah aturan = 33', E.rules, 33, 0));
    const m = model(), TP = L().generator.token_prompt;
    out.push(row('lab-tiga-generator', 'tokenizer "Tom had a red ball"', m.tok.encode('Tom had a red ball').join(','), TP['Tom had a red ball'].join(','), 0),
      row('lab-tiga-generator', 'tokenizer "One day, Lily went to the park"', m.tok.encode('One day, Lily went to the park').join(','), TP['One day, Lily went to the park'].join(','), 0));
    const ids = m.tok.encode('Once upon a time'), pr = LM.sample.softmax(m.run(ids).last());
    out.push(row('lab-tiga-generator', '260K p(",") sesudah "Once upon a time" (0,9688)', pr[m.tok.id(',')], 0.9688, 0.002), row('lab-tiga-generator', '260K p(" there") (0,0287)', pr[m.tok.id(' there')], 0.0287, 0.002));
    const g96 = LM.generate(m, 'Once upon a time', { steps: 96 - ids.length + 1, temperature: 0 });
    out.push(row('lab-tiga-generator', '260K greedy 96 langkah = teks riset', m.tok.decode(g96.ids), L().generator.greedy_260k['Once upon a time'], 0));
    const lm3 = ngram(3);
    if (lm3) {
      out.push(row('lab-tiga-generator', 'korpus: 300 cerita', VAI.assets.korpus260k.cerita.length, 300, 0),
        row('lab-tiga-generator', 'korpus: 129.361 karakter', VAI.assets.korpus260k.cerita.join('\n\n').length, 129361, 0),
        row('lab-tiga-generator', 'n-gram: 31.558 kata', lm3.w.length, 31558, 0),
        row('lab-tiga-generator', 'n-gram: trigram unik 19.625', lm3.uniq[2], 19625, 0),
        row('lab-tiga-generator', 'n-gram: bigram unik 10.642', lm3.uniq[1], 10642, 0),
        row('lab-tiga-generator', 'n-gram: unigram unik 2.164', lm3.uniq[0], 2164, 0));
      const d = ngDist(lm3, ['once', 'upon']).m, tot = [...d.values()].reduce((a, b) => a + b, 0);
      out.push(row('lab-tiga-generator', 'P(a | once upon) = 0,9819', d.get('a') / tot, 0.9819, 5e-5));
      Object.entries(L().generator.ngram_greedy).forEach(([p, exp]) => { const g = ngGen(lm3, p, 30, 0, 1); out.push(row('lab-tiga-generator', `greedy trigram "${p}"`, [...g.prompt, ...g.out.map((o) => o.w)].join(' '), exp, 0)); });
    } else out.push(row('lab-tiga-generator', 'aset korpus260k tersedia', 0, 1, 0));
    // Lab 3 — silsilah
    const G = graph();
    [['transformer2017', 7, 'markov1913', 104, 6], ['r1_2025', 19, 'markov1913', 112, 11], ['chatgpt2022', 18, 'markov1913', 109, 11], ['word2vec2013', 3, 'harris1954', 59, 2], ['engram2026', 2, 'markov1913', 113, 2], ['qwen4_2026', 2, 'mamba2023', 3, 2]].forEach(([id, na, root, span, lp]) => {
      const f = G.info(id); out.push(row('lab-silsilah', `${id}: ${na} leluhur, tertua ${root}, ${span} th, jalur ${lp}`, f.n === na && f.root === root && f.span === span && f.lp === lp ? 1 : 0, 1, 0));
    });
    out.push(row('lab-silsilah', 'sisi lintas garis = 17', G.E.filter((e) => G.byId[e.dari].garis !== G.byId[e.ke].garis).length, 17, 0), row('lab-silsilah', 'sisi konseptual = 5', G.E.filter((e) => e.jenis === 'konseptual').length, 5, 0), row('lab-silsilah', 'sisi di dalam garis arsitektur = 11', G.E.filter((e) => G.byId[e.dari].garis === 'arsitektur' && G.byId[e.ke].garis === 'arsitektur').length, 11, 0));
    // Lab 4 — paradigma (porsi dihitung ulang dari komponen)
    const EXP = [[0, 0, 0], [0.25, 0.333, 1], [0.6, 0.75, 1], [0.8, 1, 1], [0.8, 1, 1], [0.6, 1, 2], [0.6, 1, 2]];
    L().pipeline.forEach((era, i) => { const p = porsi(era); out.push(row('lab-paradigma', `${era.id}: porsi ${EXP[i][0]} / dalam model ${EXP[i][1]} / sekitar ${EXP[i][2]}`, Math.abs(p.all - EXP[i][0]) < 1e-3 && Math.abs(p.model - EXP[i][1]) < 1e-3 && p.sekitar === EXP[i][2] ? 1 : 0, 1, 0)); });
    // Lab 5 — kurva skala (tren least squares pada log10, R01 §7.4)
    const K = L().kurva, tr = (pts) => fit(pts.map((p) => [ty(p.tanggal), Math.log10(p.v)]));
    const P = K.parameter.map((p) => Object.assign({ v: p.nilai }, p));
    out.push(row('lab-grafik-skala', 'parameter 15 titik: ×2,806/th', tr(P).g, 2.806, 5e-4),
      row('lab-grafik-skala', 'parameter: penggandaan 0,672 th', tr(P).dbl, 0.672, 5e-4),
      row('lab-grafik-skala', 'parameter 2018–2022: ×6,482/th', tr(P.filter((p) => +p.tanggal.slice(0, 4) >= 2018 && +p.tanggal.slice(0, 4) <= 2022)).g, 6.482, 5e-4),
      row('lab-grafik-skala', 'parameter aktif 2020–2026: ×0,841/th', tr(K.parameter.filter((p) => +p.tanggal.slice(0, 4) >= 2020).map((p) => Object.assign({}, p, { v: p.aktif || p.nilai }))).g, 0.841, 5e-4),
      row('lab-grafik-skala', 'token training 8 titik: ×2,291/th', tr(K.token_training.map((p) => Object.assign({ v: p.nilai }, p))).g, 2.291, 5e-4),
      row('lab-grafik-skala', 'konteks 14 titik: ×2,628/th', tr(K.konteks.map((p) => Object.assign({ v: p.nilai }, p))).g, 2.628, 5e-4),
      row('lab-grafik-skala', 'harga output OpenAI flagship (11 titik): ×0,986/th', tr(K.harga.filter((p) => p.seri === 'OpenAI flagship').map((p) => Object.assign({}, p, { v: p.nilai.out }))).g, 0.986, 5e-4),
      row('lab-grafik-skala', 'dua titik GPT-1 → GPT-3: ×45,3/th', Math.pow(175e9 / 117e6, 1 / (ty('2020-05') - ty('2018-06'))), 45.336, 5e-3),
      row('lab-grafik-skala', 'dua titik konteks GPT-1 → DeepSeek-V4: ×2,647/th', Math.pow(1048576 / 512, 1 / (ty('2026-04') - ty('2018-06'))), 2.647, 5e-4),
      row('lab-grafik-skala', 'log10 GPT-3 = 11,243', Math.log10(175e9), 11.243, 5e-4));
    return out;
  };
})();
