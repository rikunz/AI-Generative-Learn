/* =========================================================================
   labs.js — M33 Harness Engineering: Agent untuk Tugas Panjang
   hero-m33 · lab-topologi-agent-3d · lab-pohon-konteks · lab-checkpoint-resume · lab-antrean-jalur · lab-biaya-per-tugas
   Sumber angka: dihitung di browser (rumus R33 §2.2/§2.5/§2.10, SIM.lanes = port project/llm_mini/harness.py),
   aset nyata assets/models/log-swarm-kursus.js (log tiga kursus), dan snapshot harga 24 Des 2026 (sidecar R33 harga_snapshot).
   Vektor uji: research/data/R33-harness-agent.json (vektor_uji_*), dicek di VAI.m33.selftest().
   ========================================================================= */
(function () {
  'use strict';
  const M33 = (VAI.m33 = VAI.m33 || {});
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: 0 }).replace('-', '−');
  const nfx = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d }).replace('-', '−');
  const usd = (v) => { const a = Math.abs(v); return '$' + Number(v).toLocaleString('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: a < 10 ? 3 : 2 }); };
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const show = (node, on) => { if (node) node.style.display = on ? '' : 'none'; };
  const segVal = (seg) => (seg && seg.dataset.value) || '';
  const setSeg = (seg, value) => { if (!seg) return; seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === value; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = value; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const LOGA = () => (VAI.assets && VAI.assets['log-swarm-kursus']) || null;

  /* ===================================================================== tooltip kanvas (dipakai lab 2D) */
  const makeTip = (stage) => {
    stage.style.position = 'relative';
    const t = document.createElement('div');
    t.style.cssText = 'position:absolute;display:none;pointer-events:none;z-index:5;max-width:280px;padding:7px 9px;border-radius:8px;font-size:12.5px;line-height:1.4;background:var(--panel-2);color:var(--ink);border:1px solid var(--line-2);box-shadow:var(--shadow)';
    stage.appendChild(t);
    return {
      show(html, x, y) { t.innerHTML = html; t.style.display = 'block'; const W = stage.clientWidth, tw = t.offsetWidth; t.style.left = Math.max(4, Math.min(W - tw - 4, x + 12)) + 'px'; t.style.top = y + 14 + 'px'; },
      hide() { t.style.display = 'none'; },
    };
  };

  /* =====================================================================
     1. MODEL TOPOLOGI (R33 §2.2, §7.1) — waktu, pesan, konteks puncak, dan jadwal animasi
     ===================================================================== */
  const P0 = { K: 8, w: 10, c: 30000, r: 1500, b: 1000, S: 10000, h: 1, p: 3, pp: 3, s: 5, L: 4, G: 2, window: 200000 };
  const TOPOS = ['satu', 'pipeline', 'fanout', 'orkestrator', 'hierarki'];
  const TNAME = { satu: 'Satu agent', pipeline: 'Pipeline', fanout: 'Fan-out', orkestrator: 'Orkestrator', hierarki: 'Hierarki' };
  const groupSizes = (K, G) => { const g = Math.max(1, Math.min(G, K)), base = Math.floor(K / g), ex = K % g; return Array.from({ length: g }, (_, i) => base + (i < ex ? 1 : 0)); };
  /** topo(nama, P, berantai) → {T, msgs, agents, peaks[], maxPeak, sumPeak, over, terms} */
  const topo = (name, P, chain) => {
    const { K, w, c, r, b, S, h, p, pp, s, L, G } = P;
    const work = (n, Lx) => (chain ? n * w : Math.ceil(n / Math.max(1, Lx)) * w);
    let T, msgs, peaks, terms;
    if (name === 'satu') { T = K * w + s; msgs = 0; peaks = [S + K * c]; terms = [['kerja ' + K + '×' + w, K * w], ['sintesis', s]]; }
    else if (name === 'pipeline') { T = K * w + (K - 1) * h + s; msgs = K - 1; peaks = Array(K).fill(S + r + c); terms = [['kerja ' + K + '×' + w, K * w], ['serah terima ' + (K - 1) + '×' + nf(h), (K - 1) * h], ['sintesis', s]]; }
    else if (name === 'fanout') { const wk = work(K, L); T = wk + K * h + s; msgs = 2 * K; peaks = Array(K).fill(b + c).concat([S + K * r]); terms = [[chain ? 'kerja berurutan ' + K + '×' + w : 'kerja ⌈' + K + '/' + L + '⌉×' + w, wk], ['baca laporan ' + K + '×' + nf(h), K * h], ['sintesis', s]]; }
    else if (name === 'orkestrator') { const wk = work(K, L); T = p + K * h + wk + K * h + s; msgs = 2 * K; peaks = [S + K * (b + r)].concat(Array(K).fill(b + c)); terms = [['rencana', p], ['brief ' + K + '×' + nf(h), K * h], [chain ? 'kerja berurutan ' + K + '×' + w : 'kerja ⌈' + K + '/' + L + '⌉×' + w, wk], ['laporan ' + K + '×' + nf(h), K * h], ['sintesis', s]]; }
    else {
      const gs = groupSizes(K, G), g = gs.length, Ls = Math.max(1, Math.floor(L / g));
      const subs = gs.map((k) => pp + k * h + work(k, Ls) + k * h + s), sub = chain ? subs.reduce((a, x) => a + x, 0) : Math.max(...subs);
      T = p + g * h + sub + g * h + s; msgs = 2 * g + 2 * K;
      peaks = [S + g * (b + r)].concat(gs.map((k) => S + b + k * (b + r)), Array(K).fill(b + c));
      terms = [['rencana', p], ['brief ' + g + '×' + nf(h), g * h], [chain ? 'kelompok berurutan' : 'kelompok paralel (maks)', sub], ['laporan ' + g + '×' + nf(h), g * h], ['sintesis', s]];
    }
    const maxPeak = Math.max(...peaks), sumPeak = peaks.reduce((a, x) => a + x, 0);
    return { name, chain, T, msgs, agents: peaks.length, peaks, maxPeak, sumPeak, over: maxPeak > P.window, terms };
  };
  M33.topo = topo;

  /** Jadwal animasi dalam menit model: work[id] = [[t0,t1],…], msgs = [{from,to,t0,t1,kind}], nodes */
  const schedule = (name, P, chain) => {
    const { K, w, h, p, pp, s, L, G } = P, work = {}, msgs = [], add = (id, a, b) => (work[id] = work[id] || []).push([a, b]);
    const batches = (ids, t0, Lx) => { let end = t0; ids.forEach((id, i) => { const j = chain ? i : Math.floor(i / Math.max(1, Lx)); add(id, t0 + j * w, t0 + (j + 1) * w); end = Math.max(end, t0 + (j + 1) * w); }); return end; };
    const W = Array.from({ length: K }, (_, i) => 'w' + i);
    if (name === 'satu') { W.forEach((id, i) => add(id, i * w, (i + 1) * w)); add('lead', 0, K * w + s); }
    else if (name === 'pipeline') {
      W.forEach((id, i) => { const a = i * (w + h); add(id, a, a + w); if (i < K - 1) msgs.push({ from: id, to: W[i + 1], t0: a + w, t1: a + w + Math.max(h, 0.25), kind: 'lapor' }); });
      const end = K * w + (K - 1) * h; add(W[K - 1], end, end + s);
    } else if (name === 'fanout') {
      W.forEach((id) => msgs.push({ from: 'skrip', to: id, t0: 0, t1: Math.min(0.6, w / 3), kind: 'brief' }));
      const t1 = batches(W, 0, L); W.forEach((id, i) => msgs.push({ from: id, to: 'lead', t0: t1 + i * h, t1: t1 + (i + 1) * h || t1 + 0.25, kind: 'lapor' }));
      add('lead', t1 + K * h, t1 + K * h + s);
    } else if (name === 'orkestrator') {
      add('lead', 0, p); W.forEach((id, i) => { msgs.push({ from: 'lead', to: id, t0: p + i * h, t1: p + (i + 1) * h || p + 0.25, kind: 'brief' }); }); add('lead', p, p + K * h);
      const t0 = p + K * h, t1 = batches(W, t0, L); W.forEach((id, i) => msgs.push({ from: id, to: 'lead', t0: t1 + i * h, t1: t1 + (i + 1) * h || t1 + 0.25, kind: 'lapor' }));
      add('lead', t1, t1 + K * h + s);
    } else {
      const gs = groupSizes(K, G), g = gs.length, Ls = Math.max(1, Math.floor(L / g));
      add('lead', 0, p + g * h);
      gs.forEach((_, gi) => msgs.push({ from: 'lead', to: 'g' + gi, t0: p + gi * h, t1: p + (gi + 1) * h || p + 0.25, kind: 'brief' }));
      let tg = p + g * h, endAll = tg, off = 0;
      gs.forEach((k, gi) => {
        const ids = W.slice(off, off + k); off += k;
        const a = tg; add('g' + gi, a, a + pp + k * h);
        ids.forEach((id, i) => msgs.push({ from: 'g' + gi, to: id, t0: a + pp + i * h, t1: a + pp + (i + 1) * h || a + pp + 0.25, kind: 'brief' }));
        const wt0 = a + pp + k * h, wt1 = batches(ids, wt0, Ls);
        ids.forEach((id, i) => msgs.push({ from: id, to: 'g' + gi, t0: wt1 + i * h, t1: wt1 + (i + 1) * h || wt1 + 0.25, kind: 'lapor' }));
        add('g' + gi, wt1, wt1 + k * h + s); const end = wt1 + k * h + s; endAll = Math.max(endAll, end);
        if (chain) tg = end;
      });
      gs.forEach((_, gi) => msgs.push({ from: 'g' + gi, to: 'lead', t0: endAll + gi * h, t1: endAll + (gi + 1) * h || endAll + 0.25, kind: 'lapor' }));
      add('lead', endAll, endAll + g * h + s);
    }
    return { work, msgs };
  };

  /* ===================================================================== Lab 33.1 — Topologi multi-agent (3D) */
  VAI.lab('lab-topologi-agent-3d', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: 360, camera: [6, 5, 8], grid: { size: 12, div: 12, y: -0.2 }, help: 'Seret: putar · Scroll: zoom · Arahkan ke bola: konteks agent' });
    let st = null, nodes = new Map(), packets = [], cubes = [], playing = false, t = -1, speed = 15, frameOff = null;
    const P = () => ({ ...P0, K: +c('K').value, h: +c('h').value, L: +c('L').value, G: +c('G').value });
    const rad = (peak) => 0.12 + 0.42 * Math.sqrt(peak / P0.window);
    // ----- grafik batang perbandingan
    let bars = null;
    bars = Plot.mount(r('bars'), ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 560, lw = narrow ? 82 : 104, x0 = lw, x1 = w - (narrow ? 70 : 132), top = 28, rh = 26;
      const mx = Math.max(...st.all.map((o) => Math.max(o.ind.T, o.ch.T))) * 1.04, sx = (v2) => x0 + ((x1 - x0) * v2) / mx;
      Plot.text(ctx, Plot.fitText(ctx, ['Waktu total (menit), parameter sama untuk kelima topologi', 'Waktu total (menit)'], w - 12, { size: 12, weight: 650, theme }), 6, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      st.all.forEach((o, i) => {
        const y = top + i * (rh + 6), cur = st.chain ? o.ch : o.ind, oth = st.chain ? o.ind : o.ch, sel = o.name === st.name;
        Plot.text(ctx, TNAME[o.name], x0 - 8, y + rh / 2 + 4, { theme, size: 12, align: 'right', color: sel ? theme.ink : theme.ink2, weight: sel ? 700 : 500 });
        ctx.save(); ctx.strokeStyle = theme.muted; ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2; Plot.rrect(ctx, x0, y + 4, sx(oth.T) - x0, rh - 8, 3); ctx.stroke(); ctx.restore();
        ctx.save(); ctx.globalAlpha = sel ? 0.95 : 0.6; ctx.fillStyle = sel ? theme.accent : theme.cyan; Plot.rrect(ctx, x0, y + 6, sx(cur.T) - x0, rh - 12, 3); ctx.fill(); ctx.restore();
        const lab = narrow ? nf(cur.T, 1) : `${nf(cur.T, 1)} · ${st.chain ? 'independen' : 'berantai'} ${nf(oth.T, 1)}`;
        Plot.text(ctx, lab, Math.max(sx(cur.T), sx(oth.T)) + 6, y + rh / 2 + 4, { theme, size: 11.5, mono: true, color: sel ? theme.ink : theme.muted });
      });
      const xr = sx(st.all[0].ind.T), yb = top + 5 * (rh + 6);
      ctx.save(); ctx.strokeStyle = theme.red; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(xr, top - 4); ctx.lineTo(xr, yb - 2); ctx.stroke(); ctx.restore();
      Plot.text(ctx, `satu agent ${nf(st.all[0].ind.T, 1)}`, Math.min(xr + 4, w - 96), yb + 10, { theme, size: 11, color: theme.red });
    }, { height: 214 });
    // ----- pembangunan scene 3D
    const build = () => {
      if (!v) return;
      v.clear(); nodes = new Map(); packets = []; cubes = [];
      const { name, chain, res, sch, P: Pp } = st, K = Pp.K, labPts = [], th = v.THREE;
      const node = (id, pos, peak, color, tip, label) => { const over = peak > Pp.window, m = v.sphere({ r: rad(peak), pos, color: over ? '--red' : color, tip: `${tip}<br>konteks puncak <code>${nf(peak, 0)}</code> token${over ? ' <b>(melewati jendela 200.000)</b>' : ''}` }); nodes.set(id, { m, pos, base: over ? '--red' : color }); if (label) { v.label(label, [pos[0], pos[1] + rad(peak) + 0.32, pos[2]], { cls: 'small' }); labPts.push([pos[0], pos[1] + rad(peak) + 0.6, pos[2]]); } labPts.push(pos); return m; };
      const edge = (a, b, col) => v.line([a, b], { color: col || '--muted', opacity: 0.45 });
      const ring = (n, R, y, cx = 0, cz = 0, a0 = 0) => Array.from({ length: n }, (_, i) => { const a = a0 + (2 * Math.PI * i) / n; return [cx + R * Math.cos(a), y, cz + R * Math.sin(a)]; });
      const wTip = (i) => `<b>Subagent ${i + 1}</b><br>brief ${nf(Pp.b, 0)} + keluaran tool ${nf(Pp.c, 0)} token<br>kerja ${Pp.w} menit`;
      if (name === 'satu') {
        const pos = [0, 1.3, 0]; node('lead', pos, res.peaks[0], '--accent', `<b>Satu agent</b><br>semua keluaran tool menumpuk: ${nf(Pp.S, 0)} + ${K} × ${nf(Pp.c, 0)}`, 'satu agent');
        const R = Math.max(1.8, K * 0.2);
        ring(K, R, 0.25).forEach((q, i) => { const m = v.box({ size: [0.28, 0.28, 0.28], pos: q, color: '--muted', opacity: 0.9, tip: `<b>Subtugas ${i + 1}</b><br>${Pp.w} menit, ${nf(Pp.c, 0)} token keluaran tool` }); cubes.push(m); edge(q, pos); labPts.push(q); });
        const loopPts = Array.from({ length: 41 }, (_, i) => { const a = (2 * Math.PI * i) / 40; return [0.95 * Math.cos(a), 1.3, 0.95 * Math.sin(a)]; }); v.line(loopPts, { color: '--accent', dashed: true, opacity: 0.6 });
      } else if (name === 'pipeline') {
        const gap = Math.min(1.1, 9 / K); const pts = Array.from({ length: K }, (_, i) => [(i - (K - 1) / 2) * gap, 0.9 + 0.35 * Math.sin(i * 0.9), 0]);
        pts.forEach((q, i) => node('w' + i, q, res.peaks[i], '--cyan', `<b>Tahap ${i + 1}</b><br>konteks: dasar ${nf(Pp.S, 0)} + laporan tahap sebelumnya ${nf(Pp.r, 0)} + keluaran tool ${nf(Pp.c, 0)}`, i === 0 ? 'tahap 1' : i === K - 1 ? 'tahap ' + K : null));
        for (let i = 0; i < K - 1; i++) edge(pts[i], pts[i + 1], '--muted');
      } else if (name === 'fanout') {
        const gapW = Math.min(1.0, 9 / K), sk = [0, 3.0, 0], syn = [0, 0.25, 0];
        v.box({ size: [1.0, 0.36, 0.5], pos: sk, color: '--yellow', opacity: 0.9, tip: '<b>Skrip</b><br>kode biasa, bukan LLM: membagi subtugas tanpa biaya koordinasi', label: 'skrip' }); nodes.set('skrip', { m: null, pos: sk }); labPts.push([0, 3.5, 0]);
        const ws = Array.from({ length: K }, (_, i) => [(i - (K - 1) / 2) * gapW, 1.6, 0.25 * Math.cos(i * 1.3)]); ws.forEach((q, i) => { node('w' + i, q, res.peaks[i], '--cyan', wTip(i)); edge(sk, q); edge(q, syn, '--green'); });
        node('lead', syn, res.peaks[K], '--accent', `<b>Agent sintesis</b><br>dasar ${nf(Pp.S, 0)} + ${K} laporan × ${nf(Pp.r, 0)}`, 'sintesis');
      } else if (name === 'orkestrator') {
        const R = Math.max(1.7, K * 0.25), lead = [0, 2.7, 0];
        node('lead', lead, res.peaks[0], '--accent', `<b>Orchestrator</b><br>dasar ${nf(Pp.S, 0)} + ${K} × (brief ${nf(Pp.b, 0)} + laporan ${nf(Pp.r, 0)})`, 'orchestrator');
        ring(K, R, 0.5).forEach((q, i) => { node('w' + i, q, res.peaks[1 + i], '--cyan', wTip(i)); edge(lead, q); });
      } else {
        const gs = groupSizes(K, Pp.G), g = gs.length, lead = [0, 3.3, 0], Rg = g === 1 ? 0 : 1.4 + 0.45 * g;
        node('lead', lead, res.peaks[0], '--accent', `<b>Orchestrator utama</b><br>dasar ${nf(Pp.S, 0)} + ${g} × (brief + laporan)`, 'lead');
        const gp = ring(g, Rg, 1.9, 0, 0, Math.PI / 2 + (g === 2 ? Math.PI / 2 : 0)); let off = 0;
        gs.forEach((k, gi) => {
          const q = gp[gi]; node('g' + gi, q, res.peaks[1 + gi], '--violet', `<b>Sub-orchestrator ${gi + 1}</b><br>${k} pekerja; konteks: dasar + brief + ${k} × (brief + laporan)`, g <= 2 ? 'sub ' + (gi + 1) : null); edge(lead, q);
          ring(k, 0.55 + 0.11 * k, 0.45, q[0], q[2], gi).forEach((wq, j) => { node('w' + (off + j), wq, res.peaks[1 + g + off + j], '--cyan', wTip(off + j)); edge(q, wq); });
          off += k;
        });
      }
      sch.msgs.forEach((m) => { const pk = v.sphere({ r: 0.11, pos: [0, -5, 0], color: m.kind === 'brief' ? '--cyan' : '--green' }); pk.visible = false; packets.push({ m, pk }); });
      const box = new th.Box3(); labPts.forEach((q) => box.expandByPoint(new th.Vector3(q[0], q[1], q[2]))); box.expandByScalar(0.3);
      v.fit(box, 1.04);
      paint();
    };
    const colObj = (name) => v.col(name);
    const paint = () => {
      if (!v || !st) return;
      const idle = t < 0, sch = st.sch;
      nodes.forEach((nd, id) => {
        if (!nd.m) return;
        const iv = sch.work[id] || [];
        let col = nd.base;
        if (!idle && iv.length) { const on = iv.some(([a, b]) => t >= a && t < b); if (on) col = '--yellow'; else if (t < iv[0][0] && id[0] === 'w') col = '--muted'; }
        if (nd.cur !== col) { nd.m.material.color.copy(colObj(col)); nd.cur = col; }
      });
      if (st.name === 'satu') {
        const K = st.P.K, w = st.P.w, done = idle ? K : Math.max(0, Math.min(K, Math.floor(t / w)));
        cubes.forEach((m, i) => { const act = !idle && t >= i * w && t < (i + 1) * w; m.material.color.copy(colObj(i < done ? '--green' : act ? '--yellow' : '--muted')); });
        const lead = nodes.get('lead'); if (lead && lead.m) { const ctxTok = st.P.S + done * st.P.c, rr = rad(ctxTok) / rad(st.res.peaks[0]); lead.m.scale.setScalar(Math.max(0.35, rr)); const working = !idle && t < K * w + st.P.s; lead.m.material.color.copy(colObj(ctxTok > st.P.window ? '--red' : working ? '--yellow' : '--accent')); lead.cur = null; }
      }
      packets.forEach(({ m, pk }) => {
        const on = !idle && t >= m.t0 && t <= m.t1 && m.t1 > m.t0; pk.visible = on; if (!on) return;
        const a = nodes.get(m.from).pos, b = nodes.get(m.to).pos, u = (t - m.t0) / (m.t1 - m.t0);
        pk.position.set(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u);
      });
      const tt = r('out').querySelector('[data-t]'); if (tt) tt.textContent = idle ? '—' : nf(Math.min(t, st.res.T), 1);
    };
    if (v) frameOff = v.onFrame((dt) => { if (!playing || !st) return; t += dt * speed; if (t >= st.res.T + 0.5) { t = st.res.T + 0.5; playing = false; c('run').textContent = 'Jalankan'; } paint(); });
    const compute = (rebuild = true) => {
      const name = segVal(c('topo')) || 'orkestrator', chain = c('chain').checked, Pp = P();
      if (Pp.G > Pp.K) Pp.G = Pp.K;
      const all = TOPOS.map((n) => ({ name: n, ind: topo(n, Pp, false), ch: topo(n, Pp, true) })), res = topo(name, Pp, chain), base = topo('satu', Pp, chain);
      st = { name, chain, P: Pp, all, res, sch: schedule(name, Pp, chain) };
      show(el.querySelector('[data-only="hierarki"]'), name === 'hierarki');
      bars.redraw();
      const sp = base.T / res.T, rel = Math.abs(sp - 1) < 1e-9 ? '1,00× (sama)' : sp > 1 ? `${nfx(sp, 2)}× lebih cepat` : `${nfx(sp, 2)}× (lebih lambat)`;
      r('out').innerHTML = stat(`${nf(res.T, 1)} mnt`, `waktu total ${TNAME[name].toLowerCase()}${chain ? ' (berantai)' : ''}`, 'acc') + stat(rel, `vs satu agent (${nf(base.T, 1)} mnt)`, sp >= 1 ? 'cyan' : 'bad') + stat(nf(res.msgs, 0), 'pesan koordinasi') + stat(nf(res.agents, 0), 'agent') + stat(`${nf(res.maxPeak, 0)}`, res.over ? 'konteks puncak: melewati jendela!' : 'konteks puncak terbesar (token)', res.over ? 'bad' : '') + stat(nf(res.sumPeak, 0), 'Σ konteks puncak (token)') + stat('<span data-t>—</span>', 'menit animasi');
      const tl = res.terms.map(([n, x]) => `${esc(n)} <code>${nf(x, 1)}</code>`).join(' + ');
      const uniq = []; res.peaks.forEach((x) => { const u = uniq.find((q) => q[0] === x); if (u) u[1]++; else uniq.push([x, 1]); });
      r('info').innerHTML = `<h4>Rincian waktu</h4><p class="small mb0">${tl} = <b>${nf(res.T, 1)} menit</b></p><h4>Konteks puncak per agent</h4><p class="small mb0">${uniq.map(([x, n]) => `${n} × <code>${nf(x, 0)}</code>`).join(' · ')} token</p><p class="small muted mb0">w = ${P0.w} menit, c = ${nf(P0.c, 0)}, b = ${nf(P0.b, 0)}, r = ${nf(P0.r, 0)}, S = ${nf(P0.S, 0)}, p = p′ = ${P0.p}, s = ${P0.s}; jendela ${nf(P0.window, 0)} token.</p>`;
      speed = Math.max(15, res.T / 9);
      if (rebuild) { playing = false; t = -1; c('run').textContent = 'Jalankan'; build(); }
    };
    const play = () => { if (!st) return; if (reduced()) { t = st.res.T; paint(); return; } t = 0; playing = true; c('run').textContent = 'Jalankan ulang'; };
    c('run').addEventListener('click', play);
    c('reset').addEventListener('click', () => { c('K').value = 8; c('h').value = 1; c('L').value = 4; c('G').value = 2; c('chain').checked = false; setSeg(c('topo'), 'orkestrator'); VAI.refreshControls(el); compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 60));
    el.addEventListener('change', (e) => { if (e.target === c('chain') || e.target === c('topo') || e.target.closest('.seg')) compute(); });
    compute();
    if (v) play();
  });

  /* =====================================================================
     2. POHON KONTEKS (R33 §7.3) — himpunan fakta dan field laporan
     ===================================================================== */
  const FACTS = [
    ['F1', 'tanggal riset 24 Des 2026', 'menulis lineup model dari ingatan (usang)'],
    ['F2', 'kode dan judul modul', 'mengerjakan modul yang salah'],
    ['F3', 'path spesifikasi modul', 'melewatkan lab/gambar wajib'],
    ['F4', 'satu-satunya berkas keluaran', 'menulis atau menimpa berkas lain'],
    ['F5', 'larangan spawn agent', 'meluncurkan agent tambahan, melampaui batas paralel'],
    ['F6', 'kebijakan kode saja, tanpa training', 'menjalankan training (dilarang)'],
    ['F7', 'kepemilikan istilah (OWNERSHIP)', 'glosarium ganda antarmodul'],
    ['F8', 'batas mesin bersama (RAM, slot torch)', 'proses raksasa menghabiskan RAM'],
    ['F9', 'skema laporan balik', 'laporan prosa yang sulit diproses orchestrator'],
    ['F10', 'fakta lintas modul final (FACTS.md)', 'meriset ulang atau bertentangan dengan fakta final'],
  ];
  const SHORT = { F1: 'tanggal', F2: 'kode modul', F3: 'spesifikasi', F4: 'berkas keluaran', F5: 'jangan spawn', F6: 'tanpa training', F7: 'kepemilikan', F8: 'batas mesin', F9: 'skema laporan', F10: 'fakta final' };
  const NEEDS = { riset: ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10'], builder: ['F2', 'F3', 'F4', 'F5', 'F7', 'F8', 'F9', 'F10'], verifikasi: ['F1', 'F2', 'F4', 'F5', 'F9', 'F10'] };
  const FIELDS = [
    ['status', 'orchestrator tidak bisa membedakan parsial dari final'],
    ['lint_ok', 'lolos atau tidaknya pemeriksaan bentuk tidak diketahui'],
    ['key_findings', 'temuan penting terkubur di prosa'],
    ['uncertain', 'keraguan subagent hilang: orchestrator merasa semuanya pasti'],
    ['spec_corrections', 'koreksi spesifikasi tidak sampai ke rencana'],
    ['facts_for_FACTS', 'fakta lintas modul tidak terkumpul'],
  ];
  const ALLF = FACTS.map((f) => f[0]), ALLR = FIELDS.map((f) => f[0]);
  const CTX_PRESETS = {
    minimal: { role: 'riset', brief: ['F2', 'F3', 'F4'], rep: ALLR },
    lengkap: { role: 'riset', brief: ALLF, rep: ALLR },
    prosa: { role: 'riset', brief: ALLF, rep: [] },
    tanggal: { role: 'riset', brief: ALLF.filter((f) => f !== 'F1'), rep: ALLR },
    builder: { role: 'builder', brief: ALLF.filter((f) => f !== 'F7'), rep: ALLR.filter((f) => f !== 'uncertain') },
  };
  /** konteksSkor(peran, brief, laporan) → {missing, lost, score} */
  const ctxScore = (role, brief, rep) => { const B = new Set(brief), R = new Set(rep), missing = NEEDS[role].filter((f) => !B.has(f)), lost = ALLR.filter((f) => !R.has(f)); return { missing, lost, score: missing.length + lost.length }; };
  M33.ctxScore = ctxScore;
  const briefText = (role, brief, rep) => {
    const B = new Set(brief), L = [];
    L.push(role === 'builder' ? 'Kamu builder untuk SATU modul kursus "Generative AI Engineering".' : role === 'verifikasi' ? 'Kamu agent verifikasi untuk SATU catatan riset.' : 'Kamu agent riset untuk SATU modul kursus "Generative AI Engineering".');
    if (B.has('F1')) L.push('Hari ini 24 Desember 2026.');
    if (B.has('F2')) L.push(role === 'builder' ? 'TUGAS: bangun halaman M33 "Harness Engineering: Agent untuk Tugas Panjang".' : role === 'verifikasi' ? 'TUGAS: verifikasi klaim berisiko di catatan riset M33.' : 'TUGAS: riset M33 "Harness Engineering: Agent untuk Tugas Panjang".');
    if (B.has('F3')) L.push('SPESIFIKASI (mengikat): _swarm/curriculum/M33-harness-agent.md');
    if (B.has('F4')) L.push(role === 'builder' ? 'TULIS HANYA: modules/m33-harness-agent/* dan berkas proyek milik M33.' : 'KELUARAN: hanya research/R33-harness-agent.md (+ sidecar JSON).');
    if (B.has('F5')) L.push('Jangan spawn agent lain.');
    if (B.has('F6')) L.push('Langkah training ditulis sebagai kode, tidak dijalankan.');
    if (B.has('F7')) L.push('Istilah dan kartu fungsi milik modul lain hanya ditautkan (_swarm/OWNERSHIP.md).');
    if (B.has('F8')) L.push('Proses Python ≤ 2 GB dan ≤ 3 menit; paling banyak 2 proses torch.');
    if (B.has('F10')) L.push('FAKTA FINAL: _swarm/FACTS.md (jangan diriset ulang).');
    if (B.has('F9')) L.push(rep.length ? 'LAPORAN BALIK (JSON): ' + rep.join(', ') + '.' : 'LAPORAN BALIK: bebas (prosa).');
    if (!B.has('F2') && !B.has('F3') && !B.has('F4')) L.push('(tugas tidak disebut)');
    return L.join('\n');
  };

  /* ===================================================================== Lab 33.2 — Siapa melihat apa (2D) */
  VAI.lab('lab-pohon-konteks', (el) => {
    const { c, r } = kit(el), stage = el.querySelector('.lab-stage'), tip = makeTip(stage);
    let role = 'riset', brief = new Set(CTX_PRESETS.minimal.brief), rep = new Set(ALLR), hits = [], showBrief = false, p = null;
    const draw = ({ ctx, w, h, theme }) => {
      hits = [];
      const res = ctxScore(role, [...brief], [...rep]), need = new Set(NEEDS[role]);
      const cols = w >= 640 ? 5 : w >= 430 ? 3 : 2, gap = 8, cw = (w - 16 - (cols - 1) * gap) / cols, chH = 26;
      const chip = (x, y, text, sty, info) => {
        ctx.save(); ctx.lineWidth = 1.4;
        const col = { on: theme.cyan, off: theme.muted, ok: theme.green, gray: theme.muted, bad: theme.red }[sty];
        ctx.fillStyle = col; ctx.globalAlpha = sty === 'off' ? 0.06 : sty === 'gray' ? 0.12 : 0.18; Plot.rrect(ctx, x, y, cw, chH, 6); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = col; if (sty === 'off') ctx.setLineDash([4, 3]); Plot.rrect(ctx, x + 0.5, y + 0.5, cw - 1, chH - 1, 6); ctx.stroke(); ctx.restore();
        const pre = sty === 'ok' ? '✓ ' : sty === 'bad' ? '✕ ' : '';
        Plot.text(ctx, Plot.fitText(ctx, [pre + text, pre + text.split(' ').slice(0, 3).join(' ') + '…', pre + text.split(' ')[0]], cw - 12, { size: 11.5, theme }), x + 6, y + chH / 2 + 4, { theme, size: 11.5, color: sty === 'off' ? theme.muted : sty === 'bad' ? theme.red : theme.ink });
        hits.push({ x, y, w: cw, h: chH, ...info });
      };
      const grid = (items, y0) => { items.forEach((it, i) => chip(8 + (i % cols) * (cw + gap), y0 + Math.floor(i / cols) * (chH + 6), it.text, it.sty, it.info)); return y0 + Math.ceil(items.length / cols) * (chH + 6); };
      const band = (y, hh, color) => { ctx.save(); ctx.fillStyle = color; ctx.globalAlpha = 0.07; Plot.rrect(ctx, 2, y, w - 4, hh, 10); ctx.fill(); ctx.restore(); };
      // 1. kepala orchestrator
      let y = 6;
      const yA = y, fitT = (arr, mw, sz = 12, wt = 650) => Plot.fitText(ctx, arr, mw, { size: sz, weight: wt, theme });
      Plot.text(ctx, fitT(['Orchestrator tahu 10 fakta (klik untuk memasukkan ke brief)', 'Orchestrator tahu 10 fakta (klik = ke brief)', 'Orchestrator tahu 10 fakta'], w - 16), 8, y + 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      y = grid(FACTS.map(([id, txt, ak]) => ({ text: `${id} ${SHORT[id]}`, sty: brief.has(id) ? 'on' : 'off', info: { kind: 'fact', id, tip: `<b>${id}</b> ${esc(txt)}<br>${brief.has(id) ? 'ikut brief' : 'tidak ditulis di brief'}${need.has(id) ? '' : ` · tidak dibutuhkan peran ${role}`}<br><span class="muted">bila tidak sampai: ${esc(ak)}</span>` } })), y + 24);
      band(yA, y - yA + 2, theme.accent);
      // panah brief
      Plot.arrow(ctx, w / 2, y + 2, w / 2, y + 26, theme.cyan, 8, 2);
      Plot.text(ctx, fitT([`brief → subagent ${role}`, 'brief'], w / 2 - 18, 11.5, 500), w / 2 + 10, y + 19, { theme, size: 11.5, color: theme.cyan });
      y += 32;
      // 2. yang diterima subagent
      const yB = y; Plot.text(ctx, fitT([`Subagent ${role} hanya tahu isi brief (${res.missing.length} fakta yang dibutuhkan tidak sampai)`, `Subagent ${role}: ${res.missing.length} fakta dibutuhkan tidak sampai`, `${res.missing.length} fakta tidak sampai`], w - 16), 8, y + 14, { theme, size: 12, weight: 650, color: res.missing.length ? theme.red : theme.ink2 });
      const recv = ALLF.filter((f) => brief.has(f) || need.has(f)).map((id) => { const f = FACTS.find((q) => q[0] === id), got = brief.has(id), nd = need.has(id); return { text: `${id} ${SHORT[id]}`, sty: got && nd ? 'ok' : got ? 'gray' : 'bad', info: { kind: 'fact', id, tip: got ? `<b>${id}</b> ${esc(f[1])}<br>sampai${nd ? ' dan dibutuhkan' : ', tetapi peran ini tidak membutuhkannya'}` : `<b>${id} ${esc(f[1])}: tidak sampai</b><br>akibat yang mungkin: ${esc(f[2])}` } }; });
      y = grid(recv, y + 24);
      const msg = res.missing.length ? `Laporan subagent: "status: final" · yakin. Tidak ada yang memberi tahu orchestrator bahwa ${res.missing.length} fakta ditebak.` : 'Laporan subagent: "status: final" · fakta yang dibutuhkan semua tersedia.';
      const msg2 = res.missing.length ? `Laporan: "status: final" · yakin (${res.missing.length} fakta ditebak)` : 'Laporan: "status: final" · fakta lengkap';
      Plot.text(ctx, Plot.fitText(ctx, [msg, msg2, '"status: final"'], w - 16, { size: 11.5, theme }), 8, y + 14, { theme, size: 11.5, color: res.missing.length ? theme.red : theme.green });
      y += 22; band(yB, y - yB + 2, theme.cyan);
      // panah laporan
      Plot.arrow(ctx, w / 2, y + 26, w / 2, y + 2, theme.green, 8, 2);
      Plot.text(ctx, fitT(['laporan balik → orchestrator (klik field)', 'laporan balik → orchestrator', 'laporan balik'], w / 2 - 18, 11.5, 500), w / 2 + 10, y + 19, { theme, size: 11.5, color: theme.green });
      y += 32;
      const yC = y; Plot.text(ctx, `Field laporan balik (${res.lost.length} dari 6 hilang)`, 8, y + 14, { theme, size: 12, weight: 650, color: res.lost.length ? theme.red : theme.ink2 });
      y = grid(FIELDS.map(([id, ak]) => ({ text: id, sty: rep.has(id) ? 'ok' : 'bad', info: { kind: 'field', id, tip: rep.has(id) ? `<b>${id}</b> ada di skema laporan` : `<b>${id} hilang</b><br>${esc(ak)}` } })), y + 24);
      band(yC, y - yC + 2, theme.green);
      const need2 = y + 6; if (Math.abs(need2 - h) > 2) requestAnimationFrame(() => p && p.setHeight(need2));
    };
    p = Plot.mount(r('tree'), draw, { height: 520 });
    const cv = r('tree');
    const hitAt = (e) => { const q = p.pos(e); return hits.find((b) => q.x >= b.x && q.x <= b.x + b.w && q.y >= b.y && q.y <= b.y + b.h); };
    cv.addEventListener('mousemove', (e) => { const hb = hitAt(e); cv.style.cursor = hb ? 'pointer' : ''; if (hb) { const q = p.pos(e); tip.show(hb.tip, q.x, q.y); } else tip.hide(); });
    cv.addEventListener('mouseleave', () => tip.hide());
    cv.addEventListener('click', (e) => { const hb = hitAt(e); if (!hb) return; const S = hb.kind === 'fact' ? brief : rep; if (S.has(hb.id)) S.delete(hb.id); else S.add(hb.id); c('preset').value = 'kustom'; update(); });
    const update = () => {
      const res = ctxScore(role, [...brief], [...rep]);
      p.redraw();
      r('out').innerHTML = stat(nf(res.score, 0), 'skor risiko = fakta hilang + field hilang', res.score ? 'bad' : 'acc') + stat(`${res.missing.length} / ${NEEDS[role].length}`, `fakta dibutuhkan peran ${role} yang tidak sampai`, res.missing.length ? 'bad' : '') + stat(`${res.lost.length} / 6`, 'field laporan balik yang hilang', res.lost.length ? 'bad' : '') + stat(`${brief.size} / 10`, 'fakta yang ditulis di brief', 'cyan') + stat('"final"', 'status yang dilaporkan subagent (selalu)');
      const ak = res.missing.map((f) => `<li><b>${f}</b>: ${esc(FACTS.find((q) => q[0] === f)[2])}</li>`).join(''), ab = res.lost.map((f) => `<li><code>${f}</code>: ${esc(FIELDS.find((q) => q[0] === f)[1])}</li>`).join('');
      r('info').innerHTML = (showBrief ? `<h4>Brief yang terkirim</h4><pre class="code-out" style="white-space:pre-wrap;font-size:12px;margin:0 0 8px">${esc(briefText(role, [...brief], [...rep]))}</pre>` : '') + `<h4>Perkiraan perilaku subagent <span class="badge">ilustrasi</span></h4>${ak ? `<ul class="small mb0">${ak}</ul>` : '<p class="small mb0">Semua fakta yang dibutuhkan peran ini sampai.</p>'}<h4>Yang hilang dalam perjalanan balik</h4>${ab ? `<ul class="small mb0">${ab}</ul>` : '<p class="small mb0">Semua field laporan ada.</p>'}`;
    };
    const applyPreset = (k) => { const pr = CTX_PRESETS[k]; if (!pr) return; role = pr.role; setSeg(c('role'), role); brief = new Set(pr.brief); rep = new Set(pr.rep); update(); };
    c('preset').addEventListener('change', () => applyPreset(c('preset').value));
    c('role').addEventListener('change', () => { role = segVal(c('role')); update(); });
    c('show').addEventListener('click', () => { showBrief = !showBrief; c('show').textContent = showBrief ? 'Sembunyikan brief' : 'Lihat brief yang terkirim'; update(); });
    c('all').addEventListener('click', () => { brief = new Set(ALLF); rep = new Set(ALLR); c('preset').value = 'kustom'; update(); });
    c('none').addEventListener('click', () => { brief = new Set(); rep = new Set(); c('preset').value = 'kustom'; update(); });
    applyPreset('minimal');
  });

  /* =====================================================================
     3. CHECKPOINT & RESUME (R33 §7.4) — sama dengan ckpt_sim labvectors.py, ditambah segmen untuk digambar
     ===================================================================== */
  /** ckpt(D, k, gangguan, strategi 'akhir'|'bertahap', r, r0) → {finish, lost, recov, restarts, entries, segs, saves} */
  const ckpt = (D, k, ints, strat, rI = 1.5, rE = 0.5) => {
    const seg = D / k, inc = strat === 'bertahap', segs = [], saves = [];
    let t = 0, saved = 0, lost = 0, recov = 0, restarts = 0, entries = 1, lastRec = null;
    const markSaves = (tStart, from, to) => { if (!inc) return; for (let m = Math.floor(from / seg + 1e-12) + 1; m * seg <= to + 1e-9; m++) saves.push(tStart + (m * seg - from)); };
    for (const ti of ints.slice().sort((a, b) => a - b)) {
      if (ti < t) { const ov = inc ? rI : rE; if (lastRec) lastRec.t1 = ti; lastRec = { t0: ti, t1: ti + ov, type: 'recov' }; segs.push(lastRec); recov += ti + ov - t; t = ti + ov; restarts++; if (!inc) entries++; continue; }
      if (t + (D - saved) <= ti) break;
      const worked = ti - t;
      if (inc) { const ns = seg * Math.floor((saved + worked) / seg + 1e-12); if (ns > saved) segs.push({ t0: t, t1: t + (ns - saved), type: 'save' }); markSaves(t, saved, ns); segs.push({ t0: t + (ns - saved), t1: ti, type: 'lost' }); lost += saved + worked - ns; saved = ns; }
      else { segs.push({ t0: t, t1: ti, type: 'lost' }); lost += worked; saved = 0; entries++; }
      const ov = inc ? rI : rE; lastRec = { t0: ti, t1: ti + ov, type: 'recov' }; segs.push(lastRec); recov += ov; t = ti + ov; restarts++;
    }
    const finish = t + (D - saved); segs.push({ t0: t, t1: finish, type: 'save' }); markSaves(t, saved, D); if (!inc) saves.push(finish);
    return { finish, lost, recov, restarts, entries: inc ? 1 : entries, segs, saves };
  };
  /** gangguan Poisson: t += −ln(1 − u)/λ, u = SIM.rng(seed).uniform(), dibulatkan 6 desimal (labvectors.py) */
  const poisson = (seed, lam, horizon) => { const g = SIM.rng(seed); let t = 0; const out = []; for (;;) { t += -Math.log(1 - g.uniform()) / lam; if (t > horizon) return out; out.push(Math.round(t * 1e6) / 1e6); } };
  M33.ckpt = ckpt; M33.poisson = poisson;

  /* ===================================================================== Lab 33.3 — Terputus di tengah jalan (2D) */
  VAI.lab('lab-checkpoint-resume', (el) => {
    const { c, r } = kit(el);
    let ints = [21], st = null, p = null, geo = null;
    const draw = ({ ctx, w, theme }) => {
      if (!st) return;
      const narrow = w < 560, lw = narrow ? 0 : 150, x0 = lw + 8, x1 = w - 12, top = narrow ? 22 : 16, rowH = 30, gap = narrow ? 44 : 30;
      const xmax = Math.max(st.A.finish, st.B.finish, st.D + 4, ...st.ints.filter((q) => q < st.H).map((q) => q + 2)) * 1.04, sx = (v2) => x0 + ((x1 - x0) * Math.min(v2, xmax)) / xmax;
      geo = { x0, x1, xmax, rows: [] };
      const row = (res, i, label) => {
        const y = top + i * (rowH + gap) + (narrow ? 14 : 0);
        geo.rows.push([y, y + rowH]);
        Plot.text(ctx, label, narrow ? x0 : 8, narrow ? y - 6 : y + rowH / 2 + 4, { theme, size: 12, weight: 650, color: theme.ink2 });
        ctx.save(); ctx.fillStyle = theme.panel2; Plot.rrect(ctx, x0, y, x1 - x0, rowH, 6); ctx.fill(); ctx.restore();
        res.segs.forEach((s) => { const a = sx(s.t0), b = sx(s.t1); if (b - a < 0.3) return; ctx.save(); ctx.fillStyle = s.type === 'save' ? theme.green : s.type === 'lost' ? theme.red : theme.muted; ctx.globalAlpha = s.type === 'recov' ? 0.55 : 0.8; ctx.fillRect(a, y + 4, b - a, rowH - 8); ctx.restore(); });
        res.saves.forEach((q) => { const x = sx(q); ctx.save(); ctx.strokeStyle = theme.ink; ctx.globalAlpha = 0.45; ctx.beginPath(); ctx.moveTo(x, y + 2); ctx.lineTo(x, y + rowH - 2); ctx.stroke(); ctx.restore(); });
        const xf = sx(res.finish); ctx.save(); ctx.fillStyle = theme.ink; ctx.beginPath(); ctx.arc(xf, y + rowH / 2, 4, 0, 6.283); ctx.fill(); ctx.restore();
        const ftxt = res.finish > st.H ? `≥ ${nf(res.finish, 2)}` : nf(res.finish, 2);
        Plot.text(ctx, `selesai ${ftxt}`, Math.min(xf + 6, x1 - 84), y + rowH + 13, { theme, size: 11, mono: true, color: theme.ink });
      };
      row(st.A, 0, 'Tulis di akhir'); row(st.B, 1, 'Tulis bertahap');
      const yA = top + (narrow ? 14 : 0) - 6, yB = top + (rowH + gap) + rowH + (narrow ? 14 : 0) + 4;
      st.ints.forEach((q) => { if (q > xmax) return; const x = sx(q); ctx.save(); ctx.strokeStyle = theme.red; ctx.lineWidth = 1.6; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, yA + 6); ctx.lineTo(x, yB); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = theme.red; ctx.beginPath(); ctx.moveTo(x - 4, yA - 4); ctx.lineTo(x + 2, yA - 4); ctx.lineTo(x - 1, yA + 1); ctx.lineTo(x + 4, yA + 1); ctx.lineTo(x - 3, yA + 9); ctx.lineTo(x, yA + 3); ctx.lineTo(x - 4, yA + 3); ctx.closePath(); ctx.fill(); ctx.restore(); });
      const ya = yB + 22; ctx.save(); ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x0, ya); ctx.lineTo(x1, ya); ctx.stroke(); ctx.restore();
      Plot.ticks(0, xmax, narrow ? 4 : 8).forEach((tk) => { const x = sx(tk); Plot.text(ctx, nf(tk, 0), x, ya + 14, { theme, size: 10.5, mono: true, align: 'center' }); });
      Plot.text(ctx, 'menit', x1, ya + 28, { theme, size: 10.5, align: 'right' });
    };
    p = Plot.mount(r('tl'), draw, { height: 190 });
    const compute = () => {
      const D = +c('D').value, k = +c('k').value, rI = +c('r').value, rE = +c('r0').value, mode = segVal(c('mode')) || 'klik';
      const H = Math.max(200, 6 * D), lam = 1 / +c('lam').value;
      const list = mode === 'acak' ? poisson(+c('seed').value, lam, H) : ints.slice();
      st = { D, k, H, ints: list, A: ckpt(D, k, list, 'akhir', rI, rE), B: ckpt(D, k, list, 'bertahap', rI, rE), mode };
      el.querySelectorAll('[data-only]').forEach((n) => show(n, n.dataset.only === mode));
      const narrow = (p && p.w < 560); p.setHeight(narrow ? 210 : 176);
      const grp = (res, lbl, cls) => stat(res.finish > H ? '≥ ' + nf(res.finish, 2) : nf(res.finish, 2), `${lbl}: selesai menit`, cls) + stat(nf(res.lost, 2), `${lbl}: kerja hilang (menit)`, res.lost > 0.001 ? 'bad' : '') + stat(`${nf(res.recov, 2)} · ${res.restarts}×`, `${lbl}: pemulihan (menit) · mulai ulang`) + stat(nf(res.entries, 0), `${lbl}: entri LOG`, res.entries > 1 ? 'bad' : '');
      let extra = '';
      if (mode === 'acak') { const e1 = (Math.exp(lam * D) - 1) / lam, ek = (k * (Math.exp((lam * D) / k) - 1)) / lam; extra = stat(nf(e1, 2), 'harapan teoretis tulis di akhir (tanpa biaya pulih)', 'cyan') + stat(nf(ek, 2), `harapan teoretis ${k} titik simpan`, 'cyan') + stat(nf(list.length, 0), `gangguan sampai menit ${nf(H, 0)}`); }
      r('out').innerHTML = grp(st.A, 'Akhir', 'acc') + grp(st.B, 'Bertahap', 'acc') + extra;
    };
    r('tl').addEventListener('click', (e) => {
      if (!st || st.mode !== 'klik' || !geo) return;
      const q = p.pos(e); if (q.x < geo.x0 || q.x > geo.x1) return;
      const tm = Math.round((((q.x - geo.x0) / (geo.x1 - geo.x0)) * geo.xmax) * 2) / 2;
      const near = ints.findIndex((x) => Math.abs(x - tm) <= Math.max(0.6, geo.xmax / 120));
      if (near >= 0) ints.splice(near, 1); else ints.push(tm);
      compute();
    });
    const setInts = (a) => { ints = a; setSeg(c('mode'), 'klik'); compute(); };
    c('p21').addEventListener('click', () => setInts([21])); c('p2140').addEventListener('click', () => setInts([21, 40])); c('p102030').addEventListener('click', () => setInts([10, 20, 30])); c('clear').addEventListener('click', () => setInts([]));
    el.addEventListener('input', VAI.debounce(compute, 30));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     4. ANTREAN JALUR (R33 §7.2) — SIM.lanes, preset dari log
     ===================================================================== */
  const LANE_PRESETS = {
    riset: { N: 8, L: 4, d1: 30, d2: 25, stop: 3, names: ['riset', 'verifikasi'], lim: false },
    build2: { N: 8, L: 2, d1: 140, d2: 40, stop: 2, names: ['build', 'review'], lim: false },
    build4: { N: 8, L: 4, d1: 140, d2: 40, stop: 2, names: ['build', 'review'], lim: false },
    limit: { N: 8, L: 4, d1: 30, d2: 25, stop: 3, names: ['riset', 'verifikasi'], lim: true, B: 150, W: 300, pol: 'fail' },
    sweep: { N: 16, L: 4, d1: 30, d2: 25, stop: 3, names: ['riset', 'verifikasi'], lim: true, B: 400, W: 300, pol: 'wait' },
  };
  const lanePreset = (k) => {
    if (LANE_PRESETS[k]) return LANE_PRESETS[k];
    const A = LOGA(); if (!A) return null;
    if (/^r\d$/.test(k)) { const row = A.riset_aigen.find((x) => x.gelombang === +k[1]); return row && { N: row.N, L: 4, d1: 30, d2: 25, stop: 3, names: ['riset', 'verifikasi'], lim: false, obs: row.menit, obsTxt: `riset gelombang ${row.gelombang} (${row.modul.replace('-', '–')})` }; }
    if (/^b\d$/.test(k)) { const row = A.build_aigen.find((x) => x.gelombang === +k[1]); return row && { N: row.N, L: 4, d1: 140, d2: 40, stop: 2, names: ['build', 'review'], lim: false, obs: row.menit, obsTxt: `build gelombang ${row.gelombang} (${row.modul.replace('-', '–')})` }; }
    return null;
  };
  /** agent tiruan dengan durasi tahap 1 diambil dari log (bootstrap); gagal: Rng(seed).uniform() ≥ failRate */
  const bootAgent = (stages, seed, rate, list) => { const rnd = SIM.rng(seed).uniform, by = Object.fromEntries(stages.map((s) => [s.name, s])); return (stage, code, attempt) => { const s = by[stage]; let m = s.minutes; if (stage === stages[0].name && list && list.length) m = list[Math.floor(rnd() * list.length)]; if (attempt > 1) m /= 2; const ok = rnd() >= (s.failRate || 0); return { ok, minutes: m, rate, status: ok ? 'final' : 'parsial' }; }; };
  const runLanes = (q, Lx) => {
    const stages = [{ name: q.names[0], minutes: q.d1, failRate: q.f1 / 100 }]; if (q.d2 > 0) stages.push({ name: q.names[1], minutes: q.d2, failRate: q.f2 / 100 });
    const A = LOGA(), list = q.boot && A ? (q.names[0] === 'build' ? A.build_ai_voice.baris : A.riset_ai_voice.baris).map((x) => x.menit) : null;
    return SIM.lanes({ N: q.N, lanes: Lx, stages, stopAfterFails: q.stop, retryOnce: q.retry, limit: q.lim ? { budget: q.B, window: q.W, policy: q.pol } : null, seed: q.seed, rate: q.rho, agent: list ? bootAgent(stages, q.seed, q.rho, list) : undefined });
  };

  /* ===================================================================== Lab 33.4 — Simulator antrean jalur (2D) */
  VAI.lab('lab-antrean-jalur', (el) => {
    const { c, r } = kit(el), stage = el.querySelector('.lab-stage'), tip = makeTip(stage);
    let st = null, gantt = null, sweep = null, ghits = [], names = ['riset', 'verifikasi'], cur = lanePreset('riset');
    const q = () => ({ N: +c('N').value, L: +c('L').value, d1: +c('d1').value, d2: +c('d2').value, f1: +c('f1').value, f2: +c('f2').value, stop: +c('stop').value, lim: c('lim').checked, B: +c('B').value, W: +c('W').value, pol: segVal(c('pol')) || 'fail', rho: +c('rho').value, seed: +c('seed').value, retry: c('retry').checked, boot: c('boot').checked, names });
    gantt = Plot.mount(r('gantt'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      ghits = [];
      const rep = st.rep, L = rep.lanes, lw = 22, x0 = lw + 6, x1 = w - 10, top = st.q.lim && rep.limitHits.length ? 38 : 24, rowH = L <= 6 ? 24 : L <= 10 ? 18 : 13, gap = 4;
      const xmax = Math.max(rep.makespan, 1) * 1.03, sx = (v2) => x0 + ((x1 - x0) * v2) / xmax, yEnd = top + L * (rowH + gap);
      Plot.text(ctx, Plot.fitText(ctx, [`${st.q.N} modul · ${L} jalur · ${names[0]} ${st.q.d1}${st.q.d2 > 0 ? ' + ' + names[1] + ' ' + st.q.d2 : ''} menit${st.q.boot ? ' (tahap 1 dari log)' : ''}`, `${st.q.N} modul · ${L} jalur`], w - 10, { size: 12, weight: 650, theme }), 6, 15, { theme, size: 12, weight: 650, color: theme.ink2 });
      // jeda (kebijakan tunggu): semua jalur berhenti dari limit sampai reset
      if (st.q.lim && st.q.pol === 'wait') rep.limitHits.forEach((hT) => { const rs = (Math.floor(hT / st.q.W + 1e-9) + 1) * st.q.W; ctx.save(); ctx.fillStyle = theme.muted; ctx.globalAlpha = 0.18; ctx.fillRect(sx(hT), top - 4, sx(rs) - sx(hT), yEnd - top + 4); ctx.restore(); });
      for (let k = 0; k < L; k++) Plot.text(ctx, String.fromCharCode(65 + k), lw - 4, top + k * (rowH + gap) + rowH / 2 + 4, { theme, size: 11, align: 'right', mono: true });
      const stageIdx = (s) => (s === names[0] ? 0 : 1);
      rep.runs.forEach((run) => {
        const k = run.lane.charCodeAt(0) - 65, y = top + k * (rowH + gap), a = sx(run.begin), b = sx(run.end), si = stageIdx(run.stage);
        const col = run.ok === false ? theme.red : si === 0 ? theme.cyan : theme.green;
        if (b - a < 1.5) { ctx.save(); ctx.strokeStyle = theme.red; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(a, y + 2); ctx.lineTo(a, y + rowH - 2); ctx.stroke(); ctx.restore(); }
        else {
          ctx.save(); ctx.fillStyle = col; ctx.globalAlpha = run.ok === false ? 0.35 : 0.78; Plot.rrect(ctx, a + 0.5, y, b - a - 1, rowH, 3); ctx.fill();
          if (run.attempt > 1 || run.ok === false) { ctx.globalAlpha = 0.5; ctx.strokeStyle = run.ok === false ? theme.red : theme.ink; ctx.beginPath(); for (let xx = a - rowH; xx < b; xx += 6) { ctx.moveTo(Math.max(a, xx), y + Math.max(0, a - xx)); ctx.lineTo(Math.min(b, xx + rowH), y + rowH - Math.max(0, xx + rowH - b)); } ctx.save(); ctx.beginPath(); ctx.rect(a, y, b - a, rowH); ctx.clip(); ctx.stroke(); ctx.restore(); }
          ctx.restore();
          if (b - a > 34 && rowH >= 16) Plot.text(ctx, run.code, (a + b) / 2, y + rowH / 2 + 4, { theme, size: 10.5, mono: true, align: 'center', color: theme.ink });
        }
        ghits.push({ x: a, y, w: Math.max(3, b - a), h: rowH, tip: `<b>${run.code}</b> · ${esc(run.stage)}${run.attempt > 1 ? ' (percobaan 2)' : ''}<br>menit ${nf(run.begin, 2)} → ${nf(run.end, 2)}${run.waited ? `, termasuk menunggu ${nf(run.waited, 1)}` : ''}<br>${run.ok === false ? '<b>gagal</b>: ' + esc(run.status || '') : esc(run.status || 'berjalan')}` });
      });
      if (st.q.lim) {
        for (let tw = st.q.W; tw < xmax; tw += st.q.W) { const x = sx(tw); ctx.save(); ctx.strokeStyle = theme.ink2; ctx.globalAlpha = 0.5; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(x, top - 6); ctx.lineTo(x, yEnd); ctx.stroke(); ctx.restore(); }
        rep.limitHits.forEach((hT) => { const x = sx(hT); ctx.save(); ctx.strokeStyle = theme.red; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, top - 6); ctx.lineTo(x, yEnd); ctx.stroke(); ctx.restore(); Plot.text(ctx, `limit ${nf(hT, 2)}`, Math.min(x + 3, w - 70), top - 7, { theme, size: 10.5, color: theme.red }); });
      }
      ctx.save(); ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x0, yEnd + 2); ctx.lineTo(x1, yEnd + 2); ctx.stroke(); ctx.restore();
      Plot.ticks(0, xmax, w < 520 ? 4 : 8).forEach((tk) => Plot.text(ctx, nf(tk, 0), sx(tk), yEnd + 16, { theme, size: 10.5, mono: true, align: 'center' }));
      Plot.text(ctx, 'menit', x1, yEnd + 30, { theme, size: 10.5, align: 'right' });
      const need = yEnd + 36; if (Math.abs(need - h) > 2) requestAnimationFrame(() => gantt && gantt.setHeight(need));
    }, { height: 170 });
    sweep = Plot.mount(r('sweep'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const a = Plot.area(w, h, { l: 52, r: 14, t: 30, b: 34 }), ys = st.sweep.map((o) => o.makespan).concat(st.sweep.map((o) => o.formula));
      const { sx, sy } = Plot.axes(ctx, a, { x: [1, 16], y: [0, Math.max(...ys) * 1.08], xticks: [1, 2, 4, 6, 8, 10, 12, 14, 16], xlabel: 'jalur L', ylabel: 'menit', theme });
      Plot.line(ctx, st.sweep.map((o) => o.L), st.sweep.map((o) => o.formula), sx, sy, { color: theme.muted, dash: [5, 4], width: 1.4, clip: a });
      Plot.line(ctx, st.sweep.map((o) => o.L), st.sweep.map((o) => o.makespan), sx, sy, { color: theme.accent, width: 2, clip: a });
      st.sweep.forEach((o) => { const x = sx(o.L), y = sy(o.makespan); if (o.halted) { ctx.save(); ctx.strokeStyle = theme.red; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4); ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4); ctx.stroke(); ctx.restore(); } else Plot.dot(ctx, x, y, o.L === st.q.L ? 5 : 3, o.L === st.q.L ? theme.accent : theme.ink2); });
      const curO = st.sweep.find((o) => o.L === st.q.L); if (curO) Plot.text(ctx, `${nf(curO.makespan, 2)} mnt`, Math.min(sx(curO.L) + 8, w - 80), sy(curO.makespan) - 8, { theme, size: 11, mono: true, color: theme.accent });
      const items = [{ label: 'simulasi', color: theme.accent }, { label: 'rumus tanpa limit', color: theme.muted, dash: [5, 4] }].concat(st.sweep.some((o) => o.halted) ? [{ label: 'run berhenti (gagal)', color: theme.red, mark: 'dot' }] : []);
      Plot.legendWrap(ctx, items, a.x0 + 4, 14, a.w - 8, theme);
    }, { height: 210 });
    const cv = r('gantt');
    cv.addEventListener('mousemove', (e) => { const p0 = gantt.pos(e), hb = ghits.find((b) => p0.x >= b.x && p0.x <= b.x + b.w && p0.y >= b.y && p0.y <= b.y + b.h); if (hb) tip.show(hb.tip, p0.x, p0.y); else tip.hide(); });
    cv.addEventListener('mouseleave', () => tip.hide());
    let sweepKey = '', sweepRes = null;
    const compute = () => {
      const qq = q(), rep = runLanes(qq, qq.L), formula = Math.ceil(qq.N / Math.max(1, Math.min(qq.L, qq.N))) * (qq.d1 + qq.d2);
      const key = JSON.stringify({ ...qq, L: 0 });
      if (key !== sweepKey) { sweepKey = key; sweepRes = Array.from({ length: 16 }, (_, i) => { const L2 = i + 1, rr = runLanes(qq, L2); return { L: L2, makespan: rr.makespan, halted: rr.halted, formula: Math.ceil(qq.N / Math.min(L2, qq.N)) * (qq.d1 + qq.d2) }; }); }
      st = { q: qq, rep, sweep: sweepRes };
      show(el.querySelector('[data-only="lim"]'), qq.lim); el.querySelectorAll('[data-only="lim"]').forEach((n) => show(n, qq.lim));
      gantt.redraw(); sweep.redraw();
      const cap = rep.lanes * rep.makespan, idlePct = cap > 0 ? rep.idle / cap : 0, jam = rep.makespan >= 120 ? ` (${nf(rep.makespan / 60, 2)} jam)` : '';
      const obs = cur && cur.obs != null && cur.N === qq.N && cur.L === qq.L ? stat(`${nf(cur.obs, 0)} mnt`, `teramati di LOG: ${esc(cur.obsTxt)}`, 'cyan') : '';
      r('out').innerHTML = stat(`${nf(rep.makespan, 2)} mnt${jam}`, rep.halted ? 'run berhenti pada (makespan)' : 'makespan simulasi', rep.halted ? 'bad' : 'acc') + obs + stat(`${nf(formula, 2)} mnt`, `rumus ⌈N/L⌉(d + d₂) tanpa gagal dan limit`) + stat(nf(rep.busy, 2), 'menit-jalur terpakai') + stat(`${nf(rep.idle, 2)} (${nf(idlePct * 100, 1)}%)`, 'menit-jalur menganggur') + stat(`${rep.finished.length} / ${qq.N}`, 'modul selesai', rep.finished.length < qq.N ? 'bad' : '') + stat(rep.halted ? 'ya' : 'tidak', `antrean dihentikan (≥ ${qq.stop} gagal beruntun)`, rep.halted ? 'bad' : '') + stat(rep.limitHits.length ? rep.limitHits.map((x) => nf(x, 2)).join('; ') : '—', 'batas pemakaian tercapai pada menit', rep.limitHits.length ? 'bad' : '');
      const lines = rep.log, shown = lines.length > 16 ? lines.slice(0, 7).concat([`… ${lines.length - 14} baris lagi …`], lines.slice(-7)) : lines;
      r('log').innerHTML = `<h4>Log run (format harness.py)</h4><pre class="m33-log">${esc(shown.join('\n'))}</pre>`;
    };
    const apply = (k) => {
      const pr = lanePreset(k); if (!pr) return; cur = pr; names = pr.names;
      c('N').value = pr.N; c('L').value = pr.L; c('d1').value = pr.d1; c('d2').value = pr.d2; c('stop').value = pr.stop; c('f1').value = 0; c('f2').value = 0; c('seed').value = 1; c('rho').value = 1; c('retry').checked = true; c('boot').checked = false;
      c('lim').checked = !!pr.lim; if (pr.lim) { c('B').value = pr.B; c('W').value = pr.W; setSeg(c('pol'), pr.pol); }
      VAI.refreshControls(el); compute();
    };
    c('preset').addEventListener('change', () => apply(c('preset').value));
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 60));
    el.addEventListener('change', (e) => { if (e.target === c('preset')) return; if (e.target.type !== 'range') compute(); });
    apply('riset');
  });

  /* =====================================================================
     5. BIAYA PER TUGAS (R33 §2.10, §7.5) — harga daftar 24 Des 2026 (sidecar harga_snapshot)
     ===================================================================== */
  const PRICE = {
    fable: { label: 'Claude Fable 5.2', pin: 8, pout: 40, c: 0.025 },
    opus: { label: 'Claude Opus 5.6', pin: 4, pout: 20, c: 0.05 },
    sonnet: { label: 'Claude Sonnet 5.6', pin: 2, pout: 10, c: 0.05 },
    haiku: { label: 'Claude Haiku 5.5 (prompt ≤ 100K)', pin: 0.1, pout: 0.5, c: 0.1 },
    haikuL: { label: 'Claude Haiku 5.5 (prompt > 100K)', pin: 0.5, pout: 2.5, c: 0.1 },
    astra: { label: 'GPT-6.3 Astra (≤ 272K)', pin: 8, pout: 40, c: 0.05 },
    sol: { label: 'GPT-6.2 Sol (≤ 272K)', pin: 2, pout: 10, c: 0.05 },
    luna: { label: 'GPT-6 Luna (≤ 272K)', pin: 0.1, pout: 0.5, c: 0.1 },
  };
  const W_CACHE = 1.25;
  const ORCH = (m) => ({ name: 'orchestrator', n: 1, model: m || 'opus', I: 600000, O: 20000, h: 0.85, w: 0.05 });
  const SUBS = (m, n = 4) => ({ name: 'subagent', n, model: m, I: 900000, O: 25000, h: 0.8, w: 0.08 });
  const COST_PRESETS = {
    resmi: { label: 'Resmi: Opus 5.6 50k/15k + 1 jam sesi', roles: [{ name: 'agent', n: 1, model: 'opus', I: 50000, O: 15000, h: 0, w: 0 }], jam: 1, search: 0 },
    resmiC: { label: 'Resmi: idem, 40k baca cache', roles: [{ name: 'agent', n: 1, model: 'opus', I: 50000, O: 15000, h: 0.8, w: 0 }], jam: 1, search: 0 },
    fable: { label: 'Satu Fable 5.2 (3 juta / 60 ribu)', roles: [{ name: 'agent', n: 1, model: 'fable', I: 3000000, O: 60000, h: 0.85, w: 0.05 }], jam: 0, search: 0 },
    opus: { label: 'Satu Opus 5.6 (3 juta / 60 ribu)', roles: [{ name: 'agent', n: 1, model: 'opus', I: 3000000, O: 60000, h: 0.85, w: 0.05 }], jam: 0, search: 0 },
    o4o: { label: 'Opus + 4 Opus', roles: [ORCH(), SUBS('opus')], jam: 0, search: 0 },
    o4s: { label: 'Opus + 4 Sonnet 5.6', roles: [ORCH(), SUBS('sonnet')], jam: 0, search: 0 },
    o4h: { label: 'Opus + 4 Haiku 5.5 (≤ 100K)', roles: [ORCH(), SUBS('haiku')], jam: 0, search: 0 },
    o4hL: { label: 'Opus + 4 Haiku 5.5 (> 100K)', roles: [ORCH(), SUBS('haikuL')], jam: 0, search: 0 },
    o4oN: { label: 'Opus + 4 Opus tanpa cache', roles: [{ ...ORCH(), h: 0, w: 0 }, { ...SUBS('opus'), h: 0, w: 0 }], jam: 0, search: 0 },
    a4l: { label: 'GPT-6.3 Astra + 4 GPT-6 Luna', roles: [ORCH('astra'), SUBS('luna')], jam: 0, search: 0 },
    o4sR: { label: 'Opus + 4 Sonnet + 2 jam runtime + 200 search', roles: [ORCH(), SUBS('sonnet')], jam: 2, search: 200 },
  };
  /** biaya(konfig) → {total, parts: {unc, wr, rd, out, run, srch}, roles: [{…, cost, per}], Itot} */
  const costOf = (cfg) => {
    const parts = { unc: 0, wr: 0, rd: 0, out: 0, run: 0.08 * (cfg.jam || 0), srch: 0.01 * (cfg.search || 0) }, roles = [];
    let Itot = 0;
    cfg.roles.forEach((ro) => {
      const pr = PRICE[ro.model], h = Math.max(0, ro.h || 0), w = Math.max(0, Math.min(ro.w || 0, 1 - h)), n = ro.n;
      const unc = (ro.I * (1 - h - w) * pr.pin) / 1e6, wr = (ro.I * w * W_CACHE * pr.pin) / 1e6, rd = (ro.I * h * pr.c * pr.pin) / 1e6, out = (ro.O * pr.pout) / 1e6, per = unc + wr + rd + out;
      parts.unc += n * unc; parts.wr += n * wr; parts.rd += n * rd; parts.out += n * out; Itot += n * ro.I;
      roles.push({ ...ro, per, cost: n * per });
    });
    const total = parts.unc + parts.wr + parts.rd + parts.out + parts.run + parts.srch;
    return { total, parts, roles, Itot };
  };
  M33.costOf = costOf; M33.COST_PRESETS = COST_PRESETS;

  /* ===================================================================== Lab 33.5 — Biaya per tugas (2D) */
  VAI.lab('lab-biaya-per-tugas', (el) => {
    const { c, r } = kit(el), stage = el.querySelector('.lab-stage'), tip = makeTip(stage);
    let st = null, p = null, hits = [];
    const opts = Object.entries(COST_PRESETS).map(([k, v2]) => `<option value="${k}">${esc(v2.label)}</option>`).join('');
    c('A').innerHTML = opts; c('B').innerHTML = opts + '<option value="kustom">Kustom (setel di bawah)</option>';
    c('A').value = 'opus'; c('B').value = 'o4s';
    const mopts = Object.entries(PRICE).map(([k, v2]) => `<option value="${k}">${esc(v2.label)}</option>`).join('');
    c('mo').innerHTML = mopts; c('ms').innerHTML = mopts; c('mo').value = 'opus'; c('ms').value = 'sonnet';
    const custom = () => { const h = +c('h').value; return { label: 'Kustom', roles: [ORCH(c('mo').value), { name: 'subagent', n: +c('n').value, model: c('ms').value, I: +c('I').value * 1000, O: 25000, h, w: Math.min(0.08, 1 - h) }], jam: +c('jam').value, search: 0 }; };
    const PARTS = [['unc', 'masuk tanpa cache', 'cyan'], ['wr', 'tulis cache', 'yellow'], ['rd', 'baca cache', 'violet'], ['out', 'keluar', 'accent'], ['run', 'runtime sesi', 'green'], ['srch', 'web search', 'orange']];
    p = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      hits = [];
      const items = PARTS.map(([, lbl, col]) => ({ label: lbl, color: theme[col], mark: 'box' })), legN = Plot.legendRows(ctx, items, w - 16, theme).length;
      Plot.legendWrap(ctx, items, 8, 16, w - 16, theme);
      const top = 16 + legN * 16 + 14, x0 = 8, x1 = w - (w < 520 ? 66 : 84), mx = Math.max(st.A.total, st.B.total) * 1.02 || 1, sx = (v2) => ((x1 - x0) * v2) / mx;
      [['A', st.A, st.labA], ['B', st.B, st.labB]].forEach(([nm, cst, lab], i) => {
        const y = top + i * 60 + 16, bh = 26;
        Plot.text(ctx, Plot.fitText(ctx, [`${nm} · ${lab}`, `${nm} · ${lab.slice(0, 30)}…`, nm], w - 16, { size: 12, weight: 650, theme }), 8, y - 6, { theme, size: 12, weight: 650, color: theme.ink2 });
        let x = x0;
        PARTS.forEach(([k, lbl, col]) => { const ww = sx(cst.parts[k]); if (ww <= 0) return; ctx.save(); ctx.fillStyle = theme[col]; ctx.globalAlpha = 0.85; ctx.fillRect(x, y, Math.max(0.5, ww), bh); ctx.restore(); hits.push({ x, y, w: Math.max(3, ww), h: bh, tip: `<b>${nm}: ${lbl}</b><br>${usd(cst.parts[k])} (${nf((100 * cst.parts[k]) / cst.total, 1)}% dari ${usd(cst.total)})` }); x += ww; });
        Plot.text(ctx, usd(cst.total), x + 6, y + bh / 2 + 4, { theme, size: 12, weight: 700, mono: true, color: theme.ink });
      });
      const need = top + 2 * 60 + 12; if (Math.abs(need - h) > 2) requestAnimationFrame(() => p && p.setHeight(need));
    }, { height: 170 });
    const cv = r('bars');
    cv.addEventListener('mousemove', (e) => { const q0 = p.pos(e), hb = hits.find((b) => q0.x >= b.x && q0.x <= b.x + b.w && q0.y >= b.y && q0.y <= b.y + b.h); if (hb) tip.show(hb.tip, q0.x, q0.y); else tip.hide(); });
    cv.addEventListener('mouseleave', () => tip.hide());
    const compute = () => {
      const kB = c('B').value, cfgA = COST_PRESETS[c('A').value], cfgB = kB === 'kustom' ? custom() : COST_PRESETS[kB];
      el.querySelectorAll('[data-only="kustom"]').forEach((n) => show(n, kB === 'kustom'));
      const A = costOf(cfgA), B = costOf(cfgB);
      st = { A, B, labA: cfgA.label, labB: kB === 'kustom' ? `Kustom: ${PRICE[c('mo').value].label.replace('Claude ', '')} + ${c('n').value} × ${PRICE[c('ms').value].label.replace('Claude ', '')}` : cfgB.label };
      p.redraw();
      const ratio = B.total / A.total;
      r('out').innerHTML = stat(usd(A.total), 'biaya per tugas A', 'cyan') + stat(usd(B.total), 'biaya per tugas B', 'acc') + stat(`${nfx(ratio, 2)}×`, 'B dibanding A', ratio > 1 ? 'bad' : '') + stat(usd(100 * B.total), 'B per 100 tugas') + stat(`${nf(B.Itot / 1e6, 2)} juta`, 'token masuk total B');
      const row = (ro) => `<tr><td>${ro.n} × ${esc(ro.name)}</td><td>${esc(PRICE[ro.model].label)}</td><td><code>${usd(ro.per)}</code></td><td><code>${usd(ro.cost)}</code></td></tr>`;
      r('info').innerHTML = `<h4>Rincian B per peran</h4><div class="table-wrap"><table class="small"><thead><tr><th>Peran</th><th>Model</th><th>per agent</th><th>jumlah</th></tr></thead><tbody>${B.roles.map(row).join('')}${B.parts.run ? `<tr><td colspan="3">runtime ${cfgB.jam} jam × $0,08</td><td><code>${usd(B.parts.run)}</code></td></tr>` : ''}${B.parts.srch ? `<tr><td colspan="3">${cfgB.search} web search × $0,01</td><td><code>${usd(B.parts.srch)}</code></td></tr>` : ''}</tbody></table></div><p class="small muted mb0">Asumsi token ilustratif: orchestrator 600 ribu masuk / 20 ribu keluar (baca cache 85%, tulis 5%); subagent 900 ribu / 25 ribu (baca 80%, tulis 8%); tulis cache 5 menit 1,25×.</p>`;
    };
    el.addEventListener('input', VAI.debounce((e) => { if (e.target.type === 'range') compute(); }, 40));
    el.addEventListener('change', compute);
    compute();
  });

  /* =====================================================================
     HERO — Gantt mini gelombang riset (SIM.lanes), playhead beranimasi
     ===================================================================== */
  VAI.lab('hero-m33', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Delapan modul diriset di empat jalur: riset 30 menit lalu verifikasi 25 menit, selesai menit 110; garis waktu bergerak');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'SIM.lanes · perkiraan PLAN §5 · gel. 2 teramati 121 mnt'; el.appendChild(cap);
    const ctx = cv.getContext('2d'), rep = SIM.lanes({ N: 8, lanes: 4, stages: [{ name: 'riset', minutes: 30 }, { name: 'verifikasi', minutes: 25 }] });
    let w = 400, h = 320, T = 0, visible = true, raf = 0, last = 0, hold = 0;
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 400; h = el.clientHeight || 320; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const draw = () => {
      const th = Plot.theme(), fs = w < 420 ? 11.5 : 13, x0 = 34, x1 = w - 16, capH = (cap.offsetHeight || 22) + 14;
      ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Swarm riset kursus ini: 8 modul, 4 jalur', '8 modul, 4 jalur'], w - 32, { size: fs + 2, weight: 700, theme: th }), 16, 28, { theme: th, size: fs + 2, weight: 700, color: th.ink });
      const done = rep.runs.filter((q) => q.end <= T && q.stage === 'verifikasi').length;
      Plot.text(ctx, Plot.fitText(ctx, [`menit ${nf(T, 0)} · ${done} dari 8 modul terverifikasi`, `menit ${nf(T, 0)} · ${done}/8`], w - 32, { size: fs, weight: 650, theme: th }), 16, 50, { theme: th, size: fs, weight: 650, color: th.accent });
      const top = 74, avail = h - top - capH - 40, rowH = Math.max(18, Math.min(40, (avail - 3 * 10) / 4)), gap = 10, sx = (v2) => x0 + ((x1 - x0) * v2) / 116;
      for (let k = 0; k < 4; k++) Plot.text(ctx, 'ABCD'[k], 22, top + k * (rowH + gap) + rowH / 2 + 4, { theme: th, size: 12, mono: true, align: 'right' });
      rep.runs.forEach((q) => {
        const k = q.lane.charCodeAt(0) - 65, y = top + k * (rowH + gap), a = sx(q.begin), b = sx(Math.min(q.end, T));
        ctx.save(); ctx.globalAlpha = 0.16; ctx.fillStyle = q.stage === 'riset' ? th.cyan : th.green; Plot.rrect(ctx, sx(q.begin) + 1, y, sx(q.end) - sx(q.begin) - 2, rowH, 4); ctx.fill(); ctx.restore();
        if (T > q.begin) { ctx.save(); ctx.globalAlpha = 0.85; ctx.fillStyle = q.stage === 'riset' ? th.cyan : th.green; Plot.rrect(ctx, a + 1, y, Math.max(0, b - a - 2), rowH, 4); ctx.fill(); ctx.restore(); }
        if (sx(q.end) - sx(q.begin) > 42 && rowH >= 18) Plot.text(ctx, q.code, (sx(q.begin) + sx(q.end)) / 2, y + rowH / 2 + 4, { theme: th, size: 11, mono: true, align: 'center', color: th.ink });
      });
      const yEnd = top + 4 * (rowH + gap) - gap, xp = sx(Math.min(T, 116));
      ctx.save(); ctx.strokeStyle = th.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(xp, top - 8); ctx.lineTo(xp, yEnd + 6); ctx.stroke(); ctx.restore();
      [0, 30, 55, 85, 110].forEach((tk) => Plot.text(ctx, String(tk), sx(tk), yEnd + 20, { theme: th, size: 10.5, mono: true, align: 'center' }));
      Plot.text(ctx, Plot.fitText(ctx, ['riset 30 + verifikasi 25 · ⌈8/4⌉ × 55 = 110 menit', '⌈8/4⌉ × 55 = 110 mnt'], w - 32, { size: fs - 1, theme: th }), 16, yEnd + 38, { theme: th, size: fs - 1, color: th.ink2 });
    };
    const loop = (now) => {
      if (!visible) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
      if (T < 110) T = Math.min(110, T + dt * 22); else { hold += dt; if (hold > 2.4) { hold = 0; T = 0; } }
      draw(); raf = requestAnimationFrame(loop);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    const io = new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting && !reduced(); cancelAnimationFrame(raf); if (visible) { last = 0; raf = requestAnimationFrame(loop); } });
    io.observe(el);
    size(); T = reduced() ? 110 : 0; draw();
  }, { eager: true });

  /* =====================================================================
     SELFTEST — vektor uji dari research/data/R33-harness-agent.json (labvectors.py, harness.py)
     ===================================================================== */
  M33.selftest = () => {
    const out = [], row = (lab, name, got, exp, tol = 1e-9) => out.push({ lab, name, got, exp, tol, pass: typeof exp === 'string' ? got === exp : Math.abs(got - exp) <= tol });
    // --- topologi (vektor_uji_topologi)
    const VT = [['satu', 0, 85, 0, 1, 250000, 250000], ['pipeline', 0, 92, 7, 8, 41500, 332000], ['fanout', 0, 33, 16, 9, 31000, 270000], ['orkestrator', 0, 44, 16, 9, 31000, 278000], ['hierarki', 0, 48, 20, 11, 31000, 305000], ['fanout', 1, 93, 16, 9, 31000, 270000], ['orkestrator', 1, 104, 16, 9, 31000, 278000], ['hierarki', 1, 124, 20, 11, 31000, 305000]];
    VT.forEach(([n, ch, T, m, ag, mp, sp]) => { const o = topo(n, P0, !!ch); row('lab-topologi-agent-3d', `${n}${ch ? ' berantai' : ''}: T`, o.T, T); if (!ch) { row('lab-topologi-agent-3d', `${n}: pesan / agent`, o.msgs * 100 + o.agents, m * 100 + ag); row('lab-topologi-agent-3d', `${n}: puncak maks + Σ`, o.maxPeak + o.sumPeak, mp + sp); } });
    [['pipeline', 106], ['fanout', 49], ['orkestrator', 76], ['hierarki', 72], ['satu', 85]].forEach(([n, T]) => row('lab-topologi-agent-3d', `h = 3: ${n}`, topo(n, { ...P0, h: 3 }, false).T, T));
    row('lab-topologi-agent-3d', 'L = 8: orkestrator', topo('orkestrator', { ...P0, L: 8 }, false).T, 34);
    row('lab-topologi-agent-3d', 'satu agent melewati jendela', topo('satu', P0, false).over ? 1 : 0, 1, 0);
    // --- antrean (vektor_uji_antrean; SIM.lanes = port harness.py)
    const RS = [{ name: 'riset', minutes: 30 }, { name: 'verifikasi', minutes: 25 }], BS = [{ name: 'build', minutes: 140 }, { name: 'review', minutes: 40 }];
    const L1 = (o) => SIM.lanes(o);
    [[8, 4, RS, null, 3, 1, 110, 440, 0, 8, 0], [6, 4, RS, null, 3, 1, 110, 330, 110, 6, 0], [8, 8, RS, null, 3, 1, 55, 440, 0, 8, 0], [8, 2, BS, null, 2, 1, 720, 1440, 0, 8, 0], [8, 4, RS, { budget: 150, window: 300, policy: 'fail' }, 3, 1, 37.5, 150, 0, 0, 1], [8, 8, RS, { budget: 150, window: 300, policy: 'fail' }, 3, 1, 18.75, 150, 0, 0, 1], [8, 4, RS, { budget: 150, window: 300, policy: 'wait' }, 3, 1, 635, 440, 2100, 8, 0], [8, 4, [{ name: 'riset', minutes: 30, failRate: 0.2 }, { name: 'verifikasi', minutes: 25, failRate: 0.1 }], null, 3, 7, 125, 485, 15, 8, 0]].forEach(([N, L, S, lim, stop, seed, mk, busy, idle, fin, halt]) => {
      const rr = L1({ N, lanes: L, stages: S, limit: lim, stopAfterFails: stop, seed }), tag = `N ${N} L ${L}${lim ? ' limit ' + lim.policy : ''}${seed !== 1 ? ' seed ' + seed : ''}`;
      row('lab-antrean-jalur', `${tag}: makespan`, rr.makespan, mk, 1e-9); row('lab-antrean-jalur', `${tag}: busy`, rr.busy, busy, 1e-6); row('lab-antrean-jalur', `${tag}: idle`, rr.idle, idle, 1e-6); row('lab-antrean-jalur', `${tag}: selesai·10 + halted`, rr.finished.length * 10 + (rr.halted ? 1 : 0), fin * 10 + halt, 0);
    });
    [[1, 880], [2, 640], [4, 620], [8, 610], [16, 605]].forEach(([L, mk]) => row('lab-antrean-jalur', `sapuan tunggu N 16 B 400: L ${L}`, L1({ N: 16, lanes: L, stages: RS, limit: { budget: 400, window: 300, policy: 'wait' } }).makespan, mk));
    const lf = L1({ N: 8, lanes: 4, stages: RS, limit: { budget: 150, window: 300, policy: 'fail' } }).log;
    row('lab-antrean-jalur', 'log limit: baris ke-5 = penghentian antrean', lf[4], '[   37.5 mnt] 3 tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.');
    row('lab-antrean-jalur', 'log limit: baris terakhir', lf[lf.length - 1], '[   37.5 mnt] Berhenti: 0 selesai, 8 belum (M00, M01, M02, M03, M04, M05, M06, M07)');
    const A = LOGA(); row('lab-antrean-jalur', 'aset log: rerata riset AI Voice (29,69)', A ? A.riset_ai_voice.baris.reduce((s, x) => s + x.menit, 0) / A.riset_ai_voice.baris.length : NaN, 29.69, 0.005);
    row('lab-antrean-jalur', 'aset log: 7 gelombang riset (Σ menit 723)', A ? A.riset_aigen.reduce((s, x) => s + x.menit, 0) : NaN, 723, 0);
    // --- pohon konteks (vektor_uji_pohon_konteks)
    const VC = [['lengkap', 0, ''], ['minimal', 7, 'F1,F5,F6,F7,F8,F9,F10'], ['prosa', 6, ''], ['tanggal', 1, 'F1'], ['builder', 2, 'F7']];
    VC.forEach(([k, sc, miss]) => { const pr = CTX_PRESETS[k], o = ctxScore(pr.role, pr.brief, pr.rep); row('lab-pohon-konteks', `${k}: skor risiko`, o.score, sc, 0); row('lab-pohon-konteks', `${k}: fakta tidak sampai`, o.missing.join(','), miss); });
    row('lab-pohon-konteks', 'prosa: field hilang', ctxScore('riset', ALLF, []).lost.join(','), 'status,lint_ok,key_findings,uncertain,spec_corrections,facts_for_FACTS');
    row('lab-pohon-konteks', 'tanpa centang: skor = |kebutuhan| + 6 (riset 16)', ctxScore('riset', [], []).score, 16, 0);
    row('lab-pohon-konteks', 'tanggal → peran builder: skor 0', ctxScore('builder', CTX_PRESETS.tanggal.brief, ALLR).score, 0, 0);
    // --- checkpoint (vektor_uji_checkpoint)
    const VK = [[[], 'akhir', 32, 0, 0, 0, 1], [[], 'bertahap', 32, 0, 0, 0, 1], [[20], 'akhir', 52.5, 20, 0.5, 1, 2], [[20], 'bertahap', 33.5, 0, 1.5, 1, 1], [[21], 'akhir', 53.5, 21, 0.5, 1, 2], [[21], 'bertahap', 34.5, 1, 1.5, 1, 1], [[21, 40], 'akhir', 72.5, 39.5, 1, 2, 3], [[21, 40], 'bertahap', 34.5, 1, 1.5, 1, 1], [[10, 20, 30], 'akhir', 62.5, 29, 1.5, 3, 4], [[10, 20, 30], 'bertahap', 37.5, 1, 4.5, 3, 1], [[31.9], 'akhir', 64.4, 31.9, 0.5, 1, 2], [[31.9], 'bertahap', 35.4, 1.9, 1.5, 1, 1]];
    VK.forEach(([g, s, fin, lost, rec, rs, en]) => { const o = ckpt(32, 16, g, s), tag = `[${g.join(', ')}] ${s}`; row('lab-checkpoint-resume', `${tag}: selesai`, o.finish, fin, 1e-9); row('lab-checkpoint-resume', `${tag}: hilang · pulih · restart · entri`, o.lost * 1e4 + o.recov * 100 + o.restarts * 10 + o.entries, lost * 1e4 + rec * 100 + rs * 10 + en, 1e-6); });
    const pt = poisson(33, 1 / 15, 200);
    row('lab-checkpoint-resume', 'Poisson seed 33 λ 1/15: gangguan pertama', pt[0], 12.003273, 1e-9); row('lab-checkpoint-resume', 'Poisson: jumlah gangguan ≤ 200 menit', pt.length, 11, 0); row('lab-checkpoint-resume', 'Poisson: gangguan ke-11', pt[10], 178.140909, 1e-9);
    const ra = ckpt(32, 16, pt, 'akhir'), rb = ckpt(32, 16, pt, 'bertahap');
    row('lab-checkpoint-resume', 'acak akhir: selesai', ra.finish, 155.4554, 1e-4); row('lab-checkpoint-resume', 'acak akhir: hilang', ra.lost, 119.2074, 1e-4); row('lab-checkpoint-resume', 'acak akhir: pemulihan', ra.recov, 4.248, 1e-4); row('lab-checkpoint-resume', 'acak akhir: restart · entri LOG', ra.restarts * 100 + ra.entries, 9 * 100 + 10, 0);
    row('lab-checkpoint-resume', 'acak bertahap: selesai', rb.finish, 35.6803, 1e-4); row('lab-checkpoint-resume', 'acak bertahap: pulih · restart · entri', rb.recov * 100 + rb.restarts * 10 + rb.entries, 300 + 20 + 1, 1e-6);
    row('lab-checkpoint-resume', 'harapan k = 16, D 32, λ 1/60', (16 * (Math.exp(2 / 60) - 1)) * 60, 32.539, 5e-4);
    // --- biaya (vektor_uji_biaya)
    [['resmi', 0.58], ['resmiC', 0.428], ['fable', 6.81], ['opus', 3.66], ['o4o', 6.636], ['o4s', 3.764], ['o4h', 1.05], ['o4hL', 1.682], ['o4oN', 19.2], ['a4l', 1.942], ['o4sR', 5.924]].forEach(([k, v2]) => row('lab-biaya-per-tugas', COST_PRESETS[k].label, costOf(COST_PRESETS[k]).total, v2, 5e-4));
    row('lab-biaya-per-tugas', 'orchestrator Opus (0,892)', costOf(COST_PRESETS.o4s).roles[0].cost, 0.892, 5e-4);
    // --- hero
    row('hero-m33', 'hero: makespan riset 8 modul 4 jalur', SIM.lanes({ N: 8, lanes: 4, stages: RS }).makespan, 110);
    return out;
  };
})();
