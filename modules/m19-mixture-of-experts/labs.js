/* =========================================================================
   M19 · Mixture of Experts — lab interaktif.
   Sumber angka:
   - nanowhale-artefak (aset pra-gelombang 3): keputusan routing nyata nanowhale-100m, praterhitung (code/ekstrak_routing.py).
   - konfig-model (aset pra-gelombang 3): config.json resmi (jumlah expert untuk panel skala).
   - tabel-moe (aset milik M19): tabel 29 model MoE + preset kalkulator (code/hitung_aktif.py, code/buat_tabel_moe.py).
   - SIM.router (sim.js): router MoE mainan, port sim_lb.py riset R19 (identik dengan acuan Python, tools/lib-tests).
   ========================================================================= */
(function () {
  'use strict';
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const nf = (v, d = 0) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d, minimumFractionDigits: d });
  const nv = (v, d = 3) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
  const pct = (v, d = 1) => nf(v * 100, d) + '%';
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const showTok = (s) => { const t = String(s).replace(/\n/g, '↵'); return t.trim() === '' ? (t.includes('↵') ? t : '␣'.repeat(Math.max(1, t.length))) : t.replace(/^ /, '·'); };
  const segSet = (seg, v) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === v; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = v; };
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const mulberry = (seed) => { let s = seed >>> 0; return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  const pickK = (E, k, rnd) => { const s = new Set(); while (s.size < Math.min(k, E)) s.add(Math.floor(rnd() * E)); return s; };

  const NW = (VAI.assets && VAI.assets['nanowhale-artefak']) || null;
  const KM = (VAI.assets && VAI.assets['konfig-model']) || null;
  const TM = (VAI.assets && VAI.assets['tabel-moe']) || null;
  const ROUT = NW ? NW.routing : null;
  const row = (repo) => (TM ? TM.baris.find((b) => b.repo === repo) : null);
  const cfgOf = (id) => { if (!KM) return null; const m = KM.paket_konfigurasi.model.find((x) => x.id === id); return m ? (m.config.text_config || m.config) : null; };

  /* ---------- fungsi inti nanowhale (dipakai lab dan selftest) ---------- */
  const nwSent = (mode, s) => (mode === 'acak' ? ROUT.kalimat_uji_acak : ROUT.kalimat_uji)[s];
  const nwLoad = (S, l) => { const c = [0, 0, 0, 0]; S.idx[l].forEach((p) => p.forEach((e) => { c[e]++; })); return c; };
  const nwChanges = (S, t) => { let n = 0; for (let l = 1; l < 8; l++) { const a = S.idx[l][t].slice().sort().join(), b = S.idx[l - 1][t].slice().sort().join(); if (a !== b) n++; } return n; };
  const nwWeights = (sc, idx, scale = 1.5) => { const a = sc[idx[0]], b = sc[idx[1]]; return [scale * a / (a + b), scale * b / (a + b)]; };
  /* skala nyata dari config.json (konfig-model) */
  const SKALA = {
    nanowhale: () => ({ nama: 'nanowhale-100m', E: 4, k: 2, s: 1, field: 'n_routed_experts 4 · num_experts_per_tok 2 · shared 1 (config nanowhale)' }),
    'deepseek-v4-flash': () => { const c = cfgOf('deepseek-v4-flash'); return c && { nama: 'DeepSeek-V4-Flash', E: c.n_routed_experts, k: c.num_experts_per_tok, s: c.n_shared_experts, field: `n_routed_experts ${c.n_routed_experts} · num_experts_per_tok ${c.num_experts_per_tok} · n_shared_experts ${c.n_shared_experts}` }; },
    'deepseek-v4-pro': () => { const b = row('deepseek-ai/DeepSeek-V4-Pro'); return b && { nama: 'DeepSeek-V4-Pro', E: b.expert_per_layer, k: b.aktif_per_token, s: b.shared, field: `tabel-moe (config.json resmi via riset R19): E ${b.expert_per_layer} · k ${b.aktif_per_token} · shared ${b.shared}` }; },
    'kimi-k3': () => { const c = cfgOf('kimi-k3'); return c && { nama: 'Kimi K3', E: c.num_experts, k: c.num_experts_per_token, s: c.num_shared_experts, field: `num_experts ${c.num_experts} · num_experts_per_token ${c.num_experts_per_token} · num_shared_experts ${c.num_shared_experts}` }; },
  };

  /* =====================================================================
     HERO — expert yang bangun untuk satu token: Mixtral → DeepSeek-V3 → Kimi K2 → Kimi K3 (angka resmi; posisi ilustratif)
     ===================================================================== */
  VAI.lab('hero-m19', (el) => {
    const cv = document.createElement('canvas'); cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', 'Grid expert satu layer MoE untuk empat model: hanya sebagian kecil yang menyala per token, dengan batang parameter tersimpan dan aktif');
    el.appendChild(cv);
    const cap = document.createElement('div'); cap.className = 'cap'; cap.textContent = 'Posisi menyala: ilustratif · angka: config + kartu model'; el.appendChild(cap);
    const ctx = cv.getContext('2d');
    const MODELS = [['mistralai/Mixtral-8x7B-v0.1', 'Mixtral 8x7B', '46,7B', '12,9B'], ['deepseek-ai/DeepSeek-V3', 'DeepSeek-V3', '671B', '37B'], ['moonshotai/Kimi-K2-Instruct', 'Kimi K2', '1T', '32B'], ['moonshotai/Kimi-K3', 'Kimi K3', '2,8T', '104B']]
      .map(([repo, nama, tl, al]) => { const b = row(repo); return b && { nama, E: b.expert_per_layer, k: b.aktif_per_token, s: b.shared, porsi: b.porsi_param_aktif_resmi, tl, al }; }).filter(Boolean);
    if (!MODELS.length) return;
    let w = 300, h = 300, mi = reduced() ? MODELS.length - 1 : 0, tick = 0, lit = new Set(), visible = true, last = 0, acc = 0;
    const rnd = mulberry(19);
    const size = () => { const dpr = Math.min(2, window.devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const relit = () => { const M = MODELS[mi]; lit = pickK(M.E, M.k, rnd); };
    const draw = () => {
      const t = Plot.theme(), M = MODELS[mi]; ctx.clearRect(0, 0, w, h);
      Plot.text(ctx, Plot.fitText(ctx, ['Expert yang bangun untuk satu token', 'Expert bangun per token'], w - 24, { size: 13, weight: 700, theme: t }), 12, 22, { theme: t, size: 13, weight: 700, color: t.ink });
      const sub = `${M.nama} · ${M.k} dari ${M.E} expert routed${M.s ? ` + ${M.s} shared` : ''}`;
      Plot.text(ctx, Plot.fitText(ctx, [sub, `${M.nama} · ${M.k}/${M.E}${M.s ? ` +${M.s}` : ''}`], w - 24, { size: 12.5, weight: 650, theme: t }), 12, 42, { theme: t, size: 12.5, weight: 650, color: t.accent });
      // grid expert
      const top = 54, bot = h - 132, gw = w - 24, gh = Math.max(40, bot - top), n = M.E + (M.s ? M.s : 0);
      let s = Math.min(64, Math.floor(Math.sqrt((gw * gh) / n)));
      let cols = Math.max(1, Math.floor(gw / s)), rows = Math.ceil(n / cols);
      while (rows * s > gh && s > 3) { s--; cols = Math.max(1, Math.floor(gw / s)); rows = Math.ceil(n / cols); }
      cols = Math.ceil(n / rows);                                  // seimbangkan: 8 sel → 4 × 2, bukan 6 + 2
      const pad = s > 30 ? 3 : s > 8 ? 1.5 : s > 5 ? 1 : 0.5, x0 = 12 + (gw - cols * s) / 2, y0 = top + Math.max(0, (gh - rows * s) / 2);
      for (let i = 0; i < n; i++) {
        const x = x0 + (i % cols) * s, y = y0 + Math.floor(i / cols) * s, sh = i >= M.E;
        ctx.fillStyle = sh ? t.green : lit.has(i) ? t.green : t.line2;
        ctx.globalAlpha = sh ? 0.45 : lit.has(i) ? 1 : 0.55;
        ctx.fillRect(x + pad, y + pad, s - 2 * pad, s - 2 * pad);
        if (sh) { ctx.globalAlpha = 1; ctx.strokeStyle = t.green; ctx.lineWidth = 1.5; ctx.strokeRect(x + pad, y + pad, s - 2 * pad, s - 2 * pad); }
      }
      ctx.globalAlpha = 1;
      // batang tersimpan vs aktif
      const by = h - 112, bw = w - 24;
      Plot.text(ctx, `tersimpan ${M.tl} (100%) → dimuat ke memori`, 12, by, { theme: t, size: 11.5, color: t.ink2 });
      ctx.fillStyle = t.orange; ctx.globalAlpha = 0.55; Plot.rrect(ctx, 12, by + 5, bw, 11, 3); ctx.fill(); ctx.globalAlpha = 1;
      Plot.text(ctx, `aktif per token ${M.al} (${pct(M.porsi, 1)}) → compute`, 12, by + 34, { theme: t, size: 11.5, color: t.ink2 });
      ctx.fillStyle = t.green; Plot.rrect(ctx, 12, by + 39, Math.max(3, bw * M.porsi), 11, 3); ctx.fill();
    };
    const loop = (now) => {
      if (!visible || reduced()) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now; acc += dt;
      if (acc > 0.7) { acc = 0; tick++; if (tick % 6 === 0) mi = (mi + 1) % MODELS.length; relit(); draw(); }
      requestAnimationFrame(loop);
    };
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible) { last = 0; requestAnimationFrame(loop); } }).observe(el);
    size(); relit(); draw();
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Token mengalir ke expert (3D, aset nyata nanowhale)
     ===================================================================== */
  VAI.lab('lab-router-3d', (el) => {
    const { c, r } = kit(el);
    if (!ROUT) { r('info').innerHTML = '<p>Aset nanowhale-artefak tidak termuat.</p>'; return; }
    const narrow = () => el.clientWidth < 620;
    const v = V3.create(el.querySelector('.v3-host'), { height: narrow() ? 430 : 520, camera: [0, 5, 14], target: [0, 3.8, 0], grid: { size: 12, div: 12, y: -0.05 }, help: 'Seret: putar · Scroll: zoom · Klik expert: daftar token' });
    const st = { s: 0, mode: 'nyata', view: 'token', t: 1, l: 2, shared: true, playing: false, sel: null };
    const XE = [-2.4, -0.8, 0.8, 2.4], XS = 4.2, ZB = 0, ZT = 2.3, Y = (l) => 0.75 + l * 1.02;
    const S = () => nwSent(st.mode, st.s);
    let lit = [], idle = [], shared = [], litLbl = [], tokSph = [], dyn = null, pkt = null, tokLbl = null, colors = {};
    const readColors = () => { colors = { acc: VAI.css('--accent') || '#f25fb4', mut: VAI.css('--muted') || '#8b95a9', cy: VAI.css('--cyan') || '#3ec7e9', yel: VAI.css('--yellow') || '#f6c445' }; };
    readColors();
    const tipBox = (l, e) => () => { const D = S(), n = D.idx[l].filter((p) => p.includes(e)).length; return `<b>Layer ${l} · expert e${e}</b><br>dipilih ${n} dari ${D.tokens.length} token di kalimat ini<br><span class="muted">klik untuk daftar token</span>`; };
    const clickBox = (l, e) => () => { st.sel = [l, e]; info(); };
    if (v) {
      for (let l = 0; l < 8; l++) {
        lit[l] = []; idle[l] = []; litLbl[l] = [];
        for (let e = 0; e < 4; e++) {
          idle[l][e] = v.box({ size: [1.1, 0.42, 0.8], pos: [XE[e], Y(l), ZB], color: '--line-2', opacity: 0.35, edgeOpacity: 0.18, tip: tipBox(l, e), onClick: clickBox(l, e) });
          lit[l][e] = v.box({ size: [1.14, 0.44, 0.82], pos: [XE[e], Y(l), ZB], color: '--green', opacity: 0.92, edgeColor: '--green', edgeOpacity: 0.9, tip: tipBox(l, e), onClick: clickBox(l, e) });
          litLbl[l][e] = v.label('', null, { follow: lit[l][e], offset: [0, 0.38, 0.42], cls: 'small' });
        }
        shared[l] = v.box({ size: [1.0, 0.42, 0.8], pos: [XS, Y(l), ZB], color: '--green', opacity: 0.28, edgeColor: '--green', edgeOpacity: 1, tip: `<b>Layer ${l} · shared expert</b><br>selalu aktif untuk setiap token, tanpa router` });
        v.label('L' + l, [-3.75, Y(l), ZB], { cls: 'plain small' });
      }
      ['e0', 'e1', 'e2', 'e3'].forEach((n, e) => v.label(n, [XE[e], Y(7) + 1.0, ZB - 0.3], { cls: 'plain small' }));
      v.label('shared', [XS, Y(7) + 1.0, ZB - 0.3], { cls: 'plain small' });
      for (let i = 0; i < 22; i++) tokSph[i] = v.sphere({ r: 0.13, pos: [0, 0, ZT], color: '--yellow', tip: () => { const D = S(); return D.tokens[i] ? `<b>token ${i}: "${esc(showTok(D.tokens[i][1]))}"</b><br>${esc(D.tokens[i][2])}<br><span class="muted">klik untuk menelusuri jalurnya</span>` : ''; }, onClick: () => { st.t = i; st.view = 'token'; segSet(c('view'), 'token'); sync(); } });
      dyn = v.group();
      tokLbl = v.label('', [0, -0.45, ZT], { cls: 'small' });
      pkt = v.sphere({ r: 0.09, pos: [0, 0, ZT], color: '--cyan' });
      let u = 0; v.onFrame((dt) => { if (st.view !== 'token' || !pkt) return; u = (u + dt * 0.35) % 1; pkt.position.set(0, 0.1 + u * (Y(7) + 0.3), ZT); });
      const box = new v.THREE.Box3(new v.THREE.Vector3(-4.9, -0.7, -0.6), new v.THREE.Vector3(5.1, Y(7) + 1.2, ZT + 0.4));
      v.fit(box, narrow() ? 1.0 : 0.98, [0.3, 0.2, 1]);
    }
    const clearDyn = () => { if (!dyn) return; while (dyn.children.length) { const o = dyn.children.pop(); if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); } };
    const tube = (a, b, rad, col) => v.tube([a, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.15, (a[2] + b[2]) / 2], b], { radius: rad, color: col, opacity: 0.85, segments: 20, parent: dyn });
    const build3d = () => {
      if (!v) return;
      const D = S(), T = D.tokens.length; clearDyn();
      for (let l = 0; l < 8; l++) for (let e = 0; e < 4; e++) { lit[l][e].visible = false; idle[l][e].visible = true; idle[l][e].material.opacity = 0.35; litLbl[l][e].set(''); }
      for (let l = 0; l < 8; l++) shared[l].visible = st.shared;
      tokSph.forEach((m, i) => { m.visible = false; });
      if (st.view === 'token') {
        const t = Math.min(st.t, T - 1);
        tokSph[t].visible = true; tokSph[t].position.set(0, 0, ZT); tokSph[t].scale.setScalar(1.25);
        tokLbl.set(`"${showTok(D.tokens[t][1])}"`); tokLbl.visible = true; pkt.visible = true;
        v.tube([[0, 0.1, ZT], [0, Y(7) + 0.3, ZT]], { radius: 0.03, color: colors.cy, opacity: 0.7, segments: 8, parent: dyn });
        for (let l = 0; l < 8; l++) {
          const [ea, eb] = D.idx[l][t], [wa, wb] = D.w[l][t];
          [[ea, wa], [eb, wb]].forEach(([e, wt]) => { lit[l][e].visible = true; idle[l][e].visible = false; lit[l][e].material.opacity = 0.55 + 0.4 * Math.min(1, wt / 1.5); litLbl[l][e].set(nv(wt, 2)); tube([0, Y(l), ZT], [XE[e], Y(l), ZB + 0.42], 0.012 + 0.055 * wt / 1.5, colors.acc); });
          if (st.shared) tube([0, Y(l), ZT], [XS, Y(l), ZB + 0.42], 0.018, colors.mut);
        }
      } else {
        const l = st.l; tokLbl.visible = false; pkt.visible = false;
        tokSph.forEach((m) => m.scale.setScalar(1));
        for (let ll = 0; ll < 8; ll++) if (ll !== l) for (let e = 0; e < 4; e++) idle[ll][e].material.opacity = 0.12;
        const cnt = nwLoad(D, l), span = Math.min(9.4, T * 0.46);
        for (let i = 0; i < T; i++) {
          const x = -span / 2 + (T === 1 ? 0 : (i * span) / (T - 1)); tokSph[i].visible = true; tokSph[i].position.set(x, 0, ZT);
          const [ea, eb] = D.idx[l][i], [wa, wb] = D.w[l][i];
          tube([x, 0.12, ZT], [XE[ea], Y(l), ZB + 0.42], 0.006 + 0.03 * wa / 1.5, colors.acc);
          tube([x, 0.12, ZT], [XE[eb], Y(l), ZB + 0.42], 0.006 + 0.03 * wb / 1.5, colors.acc);
        }
        for (let e = 0; e < 4; e++) { if (cnt[e] > 0) { lit[l][e].visible = true; idle[l][e].visible = false; lit[l][e].material.opacity = 0.92; litLbl[l][e].set(`${cnt[e]} token`); } else { idle[l][e].material.opacity = 0.6; } }
      }
    };
    let tokP = null, tokHit = null;
    tokP = Plot.mount(r('tok'), ({ ctx, w, h, theme }) => {
      if (!ROUT) return;
      const D = S(), toks = D.tokens.map((tk) => ({ text: tk[1], color: theme.yellow }));
      const res = Plot.tokens(ctx, toks, 8, 8, w - 16, { theme, size: 12.5, active: st.view === 'token' ? Math.min(st.t, D.tokens.length - 1) : -1, alpha: 0.18 });
      tokHit = res.hit; const need = Math.max(44, Math.ceil(res.height) + 16);
      if (Math.abs(need - h) > 2) requestAnimationFrame(() => tokP && tokP.setHeight(need));
    }, { height: 64 });
    r('tok').addEventListener('click', (e) => { if (!tokHit) return; const p = tokP.pos(e), i = tokHit(p.x, p.y); if (i >= 0) { st.t = i; st.view = 'token'; segSet(c('view'), 'token'); sync(); } });
    // panel skala nyata
    let skP = null;
    skP = Plot.mount(r('skala'), ({ ctx, w, h, theme }) => {
      const f = SKALA[c('skala').value], M = f && f();
      if (!M) { Plot.text(ctx, 'konfig-model tidak termuat', 8, 20, { theme }); return; }
      const n = M.E + M.s, gw = w - 16; let s = Math.max(6, Math.min(28, Math.floor(Math.sqrt((gw * 150) / n))));
      let cols = Math.max(1, Math.floor(gw / s)); const rows = Math.ceil(n / cols), need = 34 + rows * s + 24;
      if (Math.abs(need - h) > 2) { requestAnimationFrame(() => skP && skP.setHeight(need)); }
      const litSet = pickK(M.E, M.k, mulberry(1000 + st.t * 7 + st.s * 131));
      Plot.text(ctx, Plot.fitText(ctx, [`${M.nama}: ${M.k} dari ${M.E} expert routed menyala (${pct(M.k / M.E, 2)}) + ${M.s} shared`, `${M.nama}: ${M.k}/${M.E} = ${pct(M.k / M.E, 2)} + ${M.s} shared`], gw, { size: 12.5, weight: 650, theme }), 8, 18, { theme, size: 12.5, weight: 650, color: theme.ink });
      const x0 = 8 + (gw - cols * s) / 2, pad = s > 10 ? 1.5 : 1;
      for (let i = 0; i < n; i++) {
        const x = x0 + (i % cols) * s, y = 30 + Math.floor(i / cols) * s, sh = i >= M.E;
        ctx.globalAlpha = sh ? 0.45 : litSet.has(i) ? 1 : 0.5; ctx.fillStyle = sh || litSet.has(i) ? theme.green : theme.line2; ctx.fillRect(x + pad, y + pad, s - 2 * pad, s - 2 * pad);
        if (sh) { ctx.globalAlpha = 1; ctx.strokeStyle = theme.green; ctx.lineWidth = 1.5; ctx.strokeRect(x + pad, y + pad, s - 2 * pad, s - 2 * pad); }
      }
      ctx.globalAlpha = 1;
      Plot.text(ctx, Plot.fitText(ctx, ['config.json: ' + M.field, M.field, `config: E ${M.E} · k ${M.k} · shared ${M.s}`], gw, { size: 11, mono: true, theme }), 8, 30 + rows * s + 16, { theme, size: 11, mono: true, color: theme.muted });
    }, { height: 200 });
    const info = () => {
      const D = S(), T = D.tokens.length;
      if (st.sel) {
        const [l, e] = st.sel, list = []; D.idx[l].forEach((p, i) => { const j = p.indexOf(e); if (j >= 0) list.push([i, D.w[l][i][j]]); });
        r('info').innerHTML = `<h4>Layer ${l} · expert e${e}</h4><p class="small mb0">Dipilih ${list.length} dari ${T} token (${st.mode === 'acak' ? 'bobot acak' : 'bobot terlatih'}).</p>${list.length ? `<table>${list.slice(0, 12).map(([i, wt]) => `<tr><td><code>${esc(showTok(D.tokens[i][1]))}</code></td><td>${nv(wt, 4)}</td></tr>`).join('')}</table>${list.length > 12 ? `<p class="small muted mb0">… dan ${list.length - 12} token lain</p>` : ''}` : '<p class="small mb0"><b>Tidak ada token yang memilih expert ini.</b> Untuk kalimat ini expert ini tidak dihitung sama sekali.</p>'}`;
        return;
      }
      if (st.view === 'token') {
        const t = Math.min(st.t, T - 1);
        r('info').innerHTML = `<h4>Token "${esc(showTok(D.tokens[t][1]))}" · ${esc(D.tokens[t][2])}</h4><table>${[0, 1, 2, 3, 4, 5, 6, 7].map((l) => `<tr><td>layer ${l}</td><td>e${D.idx[l][t][0]} + e${D.idx[l][t][1]}</td><td><code>${nv(D.w[l][t][0], 4)} · ${nv(D.w[l][t][1], 4)}</code></td></tr>`).join('')}</table>`;
      } else {
        const cnt = nwLoad(D, st.l);
        r('info').innerHTML = `<h4>Layer ${st.l} · ${T} token</h4><table>${cnt.map((n, e) => `<tr><td>e${e}</td><td>${n} pilihan</td><td>${pct(n / (2 * T), 1)}</td></tr>`).join('')}</table><p class="small muted mb0">Ideal 25% per expert. Klik expert di 3D untuk daftar tokennya.</p>`;
      }
    };
    const readout = () => {
      const D = S(), T = D.tokens.length; let sumMax = 0;
      D.w.forEach((L) => L.forEach((p) => { sumMax = Math.max(sumMax, Math.abs(p[0] + p[1] - 1.5)); }));
      if (st.view === 'token') {
        const t = Math.min(st.t, T - 1);
        r('out').innerHTML = stat(`"${esc(showTok(D.tokens[t][1]))}"`, 'token aktif', 'acc') + stat(`${nwChanges(D, t)} dari 7`, 'perpindahan layer dengan pasangan expert berbeda') + stat('16 dari 32', 'expert routed yang dihitung (8 layer × 2 dari 4)') + stat(nf(D.w[0][t][0] + D.w[0][t][1], 4), 'jumlah bobot routed (layer 0)', 'cyan') + stat('2 / 4 = 50%', 'expert routed aktif per layer');
      } else {
        const cnt = nwLoad(D, st.l), dead = cnt.filter((n) => n === 0).length;
        r('out').innerHTML = stat(cnt.join(' · '), `pilihan e0 · e1 · e2 · e3 di layer ${st.l}`, 'acc') + stat(dead, 'expert tidak dipilih siapa pun', dead ? '' : 'cyan') + stat(nf(1.5 + sumMax, 4), 'jumlah bobot maks. per token (semua layer)') + stat(T, 'token kalimat');
      }
    };
    const sync = () => {
      const D = S(), T = D.tokens.length, tk = c('tok');
      tk.max = T - 1; if (st.t > T - 1) st.t = T - 1; tk.value = st.t; c('layer').value = st.l; VAI.refreshControls(el);
      el.querySelectorAll('[data-show]').forEach((x) => { x.style.display = x.dataset.show === st.view ? '' : 'none'; });
      build3d(); info(); readout(); tokP.redraw(); skP.redraw();
    };
    c('kal').addEventListener('change', () => { st.s = +c('kal').value; st.sel = null; sync(); });
    c('mode').addEventListener('change', (e) => { st.mode = e.detail ? e.detail.value : c('mode').dataset.value; st.sel = null; sync(); });
    c('view').addEventListener('change', (e) => { st.view = e.detail ? e.detail.value : c('view').dataset.value; st.sel = null; sync(); });
    c('tok').addEventListener('input', () => { st.t = +c('tok').value; st.sel = null; sync(); });
    c('layer').addEventListener('input', () => { st.l = +c('layer').value; st.sel = null; sync(); });
    c('shared').addEventListener('change', () => { st.shared = c('shared').checked; build3d(); });
    c('skala').addEventListener('change', () => skP.redraw());
    let playT = null, vis = true;
    const stopPlay = () => { st.playing = false; clearInterval(playT); playT = null; c('play').textContent = 'Putar token'; };
    c('play').addEventListener('click', () => {
      if (st.playing) { stopPlay(); return; }
      st.playing = true; c('play').textContent = 'Jeda'; if (st.view !== 'token') { st.view = 'token'; segSet(c('view'), 'token'); }
      if (st.t >= S().tokens.length - 1) st.t = -1;
      playT = setInterval(() => { if (!vis) return; st.t++; st.sel = null; if (st.t >= S().tokens.length) { st.t = S().tokens.length - 1; stopPlay(); } sync(); }, 900);
    });
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; }).observe(el);
    window.addEventListener('vai:theme', () => { readColors(); build3d(); });
    sync();
  });

  /* =====================================================================
     Lab 2 — Keseimbangan beban & expert collapse (training live, SIM.router)
     ===================================================================== */
  const LB_PRESET = { A: { score: 'softmax', k: 2, initExpert: 0.05, bal: 'aux' }, C: { score: 'sigmoid', k: 2, initExpert: 0.05, bal: 'bias' }, D: { score: 'softmax', k: 1, normalize: false, initExpert: 0, bal: 'aux' } };
  const LB_WIN = 50, LB_STEPS = 300;
  /** satu run dengan statistik jendela 50 langkah: beban rata-rata, expert mati (< 2%), MaxVio, MSE rata-rata */
  const lbRun = (pre, mode, o) => {
    const P = LB_PRESET[pre], cfg = { mode, score: P.score, k: P.k, initExpert: P.initExpert, steps: LB_STEPS, lrE: 0.1, lrR: 1.0, alpha: o.alpha, u: o.u, seed: o.seed };
    if (P.normalize != null) cfg.normalize = P.normalize;          // kunci undefined akan menimpa default normalize = (k > 1) di SIM.router
    const R = SIM.router(cfg);
    const win = [], hist = { mv: [], mse: [] }; let last = null;
    const stats = () => { const acc = new Array(8).fill(0); let mse = 0; win.forEach((q) => { q.counts.forEach((cc, e) => { acc[e] += cc; }); mse += q.mse; }); const tot = acc.reduce((a, b) => a + b, 0) || 1, avg = acc.map((x) => x / tot), mx = Math.max(...avg); return { avg, dead: avg.filter((x) => x < 0.02).length, maxvio: (mx - 1 / 8) * 8, mse: mse / (win.length || 1) }; };
    const step = () => { const q = R.step(); if (!q) return null; last = q; win.push(q); if (win.length > LB_WIN) win.shift(); const s = stats(); hist.mv.push(s.maxvio); hist.mse.push(q.mse); return q; };
    return { R, step, stats, hist, get last() { return last; }, get n() { return hist.mv.length; } };
  };
  VAI.lab('lab-load-balancing', (el) => {
    const { c, r } = kit(el);
    let L = null, Rr = null, running = false, visible = true, hP = null, kP = null;
    const opts = () => ({ alpha: +c('alpha').value, u: +c('u').value, seed: +c('seed').value });
    const bal = () => c('bal').dataset.value || 'aux';
    const showCtl = () => { el.querySelectorAll('[data-show]').forEach((x) => { x.style.display = x.dataset.show === bal() ? '' : 'none'; }); };
    const reset = () => { running = false; c('run').textContent = 'Latih'; const pre = c('preset').value, o = opts(); L = lbRun(pre, 'none', o); Rr = lbRun(pre, bal(), o); L.step(); Rr.step(); showCtl(); hP.redraw(); kP.redraw(); read(); };
    const panel = (ctx, a, run, title, theme, biasStrip) => {
      const s = run.stats(), q = run.last, top = a.y0 + 22, bot = a.y1 - (biasStrip ? 80 : 30), ymax = Math.max(0.5, Math.max(...s.avg, ...(q ? q.load : [0])) * 1.08);
      Plot.text(ctx, Plot.fitText(ctx, [title, title.split(' (')[0]], a.x1 - a.x0, { size: 12.5, weight: 700, theme }), a.x0, a.y0 + 12, { theme, size: 12.5, weight: 700, color: theme.ink });
      const bw = (a.x1 - a.x0 - 30) / 8, sy = (v) => bot - (v / ymax) * (bot - top);
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0 + 24, bot + 0.5); ctx.lineTo(a.x1, bot + 0.5); ctx.stroke();
      [0, 0.25, 0.5].filter((v) => v <= ymax).forEach((v) => Plot.text(ctx, nv(v, 2), a.x0 + 20, sy(v) + 4, { theme, size: 10, align: 'right', mono: true }));
      for (let e = 0; e < 8; e++) {
        const x = a.x0 + 26 + e * bw, v = s.avg[e];
        ctx.fillStyle = theme.green; ctx.globalAlpha = 0.85; Plot.rrect(ctx, x + 2, sy(v), bw - 4, Math.max(1, bot - sy(v)), 3); ctx.fill(); ctx.globalAlpha = 1;
        if (q) Plot.dot(ctx, x + bw / 2, sy(q.load[e]), 2.6, theme.ink2);
        Plot.text(ctx, 'e' + e, x + bw / 2, bot + 13, { theme, size: 10.5, align: 'center', mono: true });
        if (v < 0.02) Plot.text(ctx, '✕', x + bw / 2, sy(v) - 5, { theme, size: 13, weight: 700, align: 'center', color: theme.red });
      }
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.ink2; ctx.beginPath(); ctx.moveTo(a.x0 + 24, sy(1 / 8)); ctx.lineTo(a.x1, sy(1 / 8)); ctx.stroke(); ctx.restore();
      if (biasStrip && q) {
        const b = q.bias, bm = Math.max(0.05, ...b.map(Math.abs)), mid = a.y1 - 20;
        Plot.text(ctx, 'bias pemilihan per expert', a.x0 + 26, mid - 21, { theme, size: 10.5, color: theme.muted });
        ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0 + 24, mid + 0.5); ctx.lineTo(a.x1, mid + 0.5); ctx.stroke();
        b.forEach((v, e) => { const x = a.x0 + 26 + e * bw, hh = (v / bm) * 13; ctx.fillStyle = theme.orange; ctx.fillRect(x + 4, v >= 0 ? mid - hh : mid, bw - 8, Math.max(1, Math.abs(hh))); });
      }
    };
    hP = Plot.mount(r('hist'), ({ ctx, w, theme }) => {
      if (!L) return;
      const narrow = w < 560, b = bal(), lbl = b === 'aux' ? `dengan aux loss (α ${nv(+c('alpha').value, 2)})` : `dengan bias tanpa aux (u ${nv(+c('u').value, 3)})`, H = narrow ? 250 : 290;
      if (narrow) { panel(ctx, { x0: 6, x1: w - 6, y0: 4, y1: H }, L, 'tanpa penyeimbang', theme, false); panel(ctx, { x0: 6, x1: w - 6, y0: H + 10, y1: 2 * H + (b === 'bias' ? 40 : 10) }, Rr, lbl, theme, b === 'bias'); }
      else { panel(ctx, { x0: 6, x1: w / 2 - 10, y0: 4, y1: H + (b === 'bias' ? 34 : 0) }, L, 'tanpa penyeimbang', theme, false); panel(ctx, { x0: w / 2 + 10, x1: w - 6, y0: 4, y1: H + (b === 'bias' ? 34 : 0) }, Rr, lbl, theme, b === 'bias'); }
    }, { height: 300 });
    kP = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      if (!L) return;
      const narrow = w < 560, half = narrow ? w : (w - 20) / 2;
      const items = [{ label: 'tanpa penyeimbang', color: theme.red, dash: [5, 4] }, { label: 'dengan penyeimbang', color: theme.green }];
      const rows = Plot.legendWrap(ctx, items, 8, 14, w - 16, theme), top = 8 + 16 * rows, ph = narrow ? (h - top - 12) / 2 : h - top;
      const draw1 = (ox, oy, key, ylab, ylog) => {
        const a = Plot.area(half, ph, { l: 50, r: 10, t: 24, b: 34 }); a.x0 += ox; a.x1 += ox; a.y0 += oy; a.y1 += oy;
        const ys = [...L.hist[key], ...Rr.hist[key]], mx = Math.max(...ys, 1), mn = Math.min(...ys);
        const yr = ylog ? [Math.max(0.03, Math.min(0.1, mn * 0.8)), Math.max(1, mx * 1.3)] : [0, Math.max(1, mx * 1.1)];
        const { sx, sy } = Plot.axes(ctx, a, { x: [0, LB_STEPS], y: yr, ylog, theme, xticks: [0, 100, 200, 300] });
        Plot.text(ctx, ylab, a.x0, oy + 14, { theme, size: 12, weight: 650, color: theme.ink2 });
        Plot.line(ctx, null, L.hist[key], sx, sy, { color: theme.red, width: 1.6, dash: [5, 4], clip: a });
        Plot.line(ctx, null, Rr.hist[key], sx, sy, { color: theme.green, width: 2, clip: a });
        Plot.text(ctx, 'langkah', a.x0 + a.w / 2, a.y1 + 28, { theme, size: 11, align: 'center' });
      };
      draw1(0, top, 'mv', 'MaxVio (jendela 50 langkah)', false);
      if (L.n <= 1) Plot.text(ctx, 'Klik Latih: 300 langkah, ±2 detik', half / 2 + 20, top + ph / 2, { theme, size: 13, weight: 650, align: 'center', color: theme.accent });
      draw1(narrow ? 0 : half + 20, narrow ? top + ph + 12 : top, 'mse', 'MSE tugas per langkah (log)', true);
    }, { height: 270 });
    const sizeCanv = () => { const w = hP.w, narrow = w < 560, b = bal() === 'bias'; hP.setHeight(narrow ? 2 * 250 + (b ? 50 : 20) : 300 + (b ? 34 : 0)); kP.setHeight(narrow ? 2 * 220 + 40 : 270); };
    const read = () => {
      const a = L.stats(), b = Rr.stats();
      r('out').innerHTML = stat(`${L.n} / ${LB_STEPS}`, 'langkah', 'acc') + stat(`${a.dead} → ${b.dead}`, 'expert mati (kiri → kanan)', b.dead < a.dead ? 'cyan' : '') + stat(`${nf(a.maxvio, 3)} → ${nf(b.maxvio, 3)}`, 'MaxVio (kiri → kanan)') + stat(`${nf(a.mse, 4)} → ${nf(b.mse, 4)}`, 'MSE rata-rata 50 langkah');
    };
    const loop = () => {
      if (!running || !visible) return;
      let more = true; for (let i = 0; i < 3 && more; i++) { const x = L.step(), y = Rr.step(); more = !!(x && y); }
      hP.redraw(); kP.redraw(); read();
      if (!more || L.n >= LB_STEPS) { running = false; c('run').textContent = 'Latih ulang'; return; }
      requestAnimationFrame(loop);
    };
    c('run').addEventListener('click', () => { if (L.n >= LB_STEPS) reset(); running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('reset').addEventListener('click', reset);
    c('preset').addEventListener('change', () => { segSet(c('bal'), LB_PRESET[c('preset').value].bal); sizeCanv(); reset(); });
    c('bal').addEventListener('change', () => { sizeCanv(); reset(); });
    ['alpha', 'u', 'seed'].forEach((n) => c(n).addEventListener('change', reset));
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    new ResizeObserver(VAI.debounce(sizeCanv, 80)).observe(el);
    reset(); sizeCanv();
  });

  /* =====================================================================
     Lab 3 — Kalkulator total vs aktif (preset dari tabel-moe, cocok persis dengan safetensors.total)
     ===================================================================== */
  /** hitung total/aktif untuk preset p (dari tabel-moe) atau mode bebas; E, k, ns boleh diubah */
  const moeCalc = (p, E, k, ns, o = {}) => {
    let nE, Lm, bersama, emb = 0;
    if (!p) { nE = 3 * o.d * o.f; Lm = o.L; bersama = o.B; }
    else if (p.kasar) {
      nE = p.n_expert; Lm = p.L_moe; const sh1 = 3 * p.d * p.f;
      bersama = p.n_bersama - Lm * (p.d * p.E + p.n_shared * sh1) + Lm * (p.d * E + ns * sh1);
    } else {
      nE = p.n_expert; Lm = p.L_moe; emb = p.emb;
      const rb = (p.router_per_layer - p.d * p.E) / p.E, gate = 0, sh1 = p.n_shared ? (p.shared_per_layer - gate) / p.n_shared : 3 * p.d * p.f;
      bersama = p.bersama_lain + p.emb + p.head + Lm * (E * (p.d + rb) + ns * sh1);
    }
    const kk = Math.min(k, E), routed = Lm * E * nE, total = bersama + routed, aktif = bersama + Lm * kk * nE;
    return { nE, Lm, bersama, routed, routedAktif: Lm * kk * nE, total, aktif, aktifNoEmb: aktif - emb, emb, k: kk };
  };
  const memGB = (res, dt) => (dt === 'bf16' ? res.total * 2 : dt === 'fp8' ? res.total : res.routed * 4.25 / 8 + (res.total - res.routed) * 2) / 1e9;
  VAI.lab('lab-kalkulator-moe', (el) => {
    const { c, r } = kit(el);
    if (!TM) { r('rumus').textContent = 'Aset tabel-moe tidak termuat.'; return; }
    const sel = c('preset');
    sel.innerHTML = TM.preset.map((p, i) => `<option value="${i}">${esc(p.nama)}${p.kasar ? ' (sebagian dari kartu)' : ''}</option>`).join('') + '<option value="bebas">Bebas (isi sendiri)</option>';
    let st = null, bP = null;
    const fmtB = (n) => (n >= 1e12 ? nf(n / 1e12, 3) + ' T' : n >= 1e9 ? nf(n / 1e9, 3) + ' miliar' : n >= 1e6 ? nf(n / 1e6, 2) + ' juta' : nf(n, 0));
    const setFromPreset = () => { const v = sel.value; if (v === 'bebas') { c('E').value = 64; c('k').value = 4; } else { const p = TM.preset[+v]; c('E').value = p.E; c('k').value = p.k; c('ns').value = p.n_shared; } VAI.refreshControls(el); };
    const compute = () => {
      const v = sel.value, p = v === 'bebas' ? null : TM.preset[+v], E = Math.max(1, +c('E').value), kRaw = +c('k').value, ns = +c('ns').value, dt = c('dt').dataset.value || 'bf16';
      const o = { d: Math.max(1, +c('d').value || 0), f: Math.max(1, +c('f').value || 0), L: Math.max(1, +c('L').value || 0), B: Math.max(0, +c('B').value || 0) };
      const res = moeCalc(p, E, kRaw, p ? ns : 0, o), noemb = !!(p && !p.kasar && c('noemb').checked), aktif = noemb ? res.aktifNoEmb : res.aktif;
      el.querySelectorAll('[data-show]').forEach((x) => { const s = x.dataset.show; x.style.display = (s === 'bebas' && !p) || (s === 'preset' && p) || (s === 'noemb' && p && !p.kasar) ? '' : 'none'; });
      const isDefault = p && E === p.E && kRaw === p.k && ns === p.n_shared;
      const warn = []; if (kRaw > E) warn.push(`k (${kRaw}) lebih besar dari E (${E}): mustahil memilih lebih banyak expert daripada yang ada. Dihitung dengan k = E.`);
      else if (kRaw === E && E > 1) warn.push('k = E: semua expert dijalankan untuk setiap token, sebuah "dense ber-router". Porsi expert aktif 100%.');
      if (E === 1) warn.push('E = 1: hanya satu expert. Ini FFN dense biasa dengan router yang tidak berguna.');
      if (p && p.kasar) warn.push('Preset sebagian dari kartu model: total dari metadata, expert routed dari jumlah parameter ber-dtype ' + p.dtype_expert + ' di metadata API; aktif hasil rumus ini kasar (bagian tersimpan yang tidak aktif per token tidak dirinci). Angka resmi: ' + nv(p.resmi.total_B / 1000, 1) + 'T / ' + p.resmi.aktif_B + 'B.');
      r('warn').innerHTML = warn.map(esc).join('<br>');
      const okTxt = isDefault && !p.kasar ? (res.total + (p.mtp || 0) === p.safetensors_total ? ` <span class="ok">✓ sama dengan safetensors.total${p.mtp ? ' (+ MTP ' + nf(p.mtp) + ')' : ''}</span>` : ` <span class="ok">(metadata ${nf(p.safetensors_total)}, selisih ${nf(res.total - p.safetensors_total)})</span>`) : '';
      r('rumus').innerHTML = `<span class="f">N_total</span> = <span class="f">N_bersama ${nf(res.bersama)}</span> + <span class="f">L_moe ${res.Lm}</span> × <span class="f">E ${E}</span> × <span class="f">N_expert ${nf(res.nE)}</span> <span class="eq">= ${nf(res.total)}</span>${okTxt}<br><span class="f">N_aktif</span> = N_bersama + L_moe × <span class="f">k ${res.k}</span> × N_expert${noemb ? ` − <span class="f">embedding input ${nf(res.emb)}</span>` : ''} <span class="eq">= ${nf(aktif)}</span>`;
      st = { res, aktif, dt, p, E };
      const mem = memGB(res, dt), memDense = aktif * (dt === 'fp8' ? 1 : 2) / 1e9;
      r('out').innerHTML = stat(fmtB(res.total), 'parameter total', 'acc') + stat(fmtB(aktif), 'parameter aktif per token' + (noemb ? ' (tanpa emb. input)' : ''), 'cyan') + stat(pct(res.k / E, 2), 'porsi expert aktif k/E') + stat(pct(aktif / res.total, 2), 'porsi parameter aktif') + stat(nf(mem, 1) + ' GB', 'memori bobot (' + (dt === 'mx' ? 'expert MXFP4, sisanya bf16' : dt) + ')') + stat(nf(2 * aktif / 1e9, 1) + ' GFLOP', 'compute per token (2·N_aktif)') + (p ? stat(`${p.resmi.total_B >= 1000 ? nv(p.resmi.total_B / 1000, 1) + 'T' : nv(p.resmi.total_B, 1) + 'B'} / ${nv(p.resmi.aktif_B, 1)}B`, 'angka resmi: ' + esc(p.resmi.sumber)) : stat(nf(memDense, 1) + ' GB', 'memori dense setara aktif'));
      bP.redraw();
    };
    bP = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      if (!st) return;
      const { res, aktif, dt } = st, narrow = w < 560, lw = narrow ? 0 : Math.min(230, w * 0.32), x0 = narrow ? 8 : lw + 10, full = w - x0 - 8, bw = Math.max(40, full - 96);
      let y = 18;
      const head = (s) => { Plot.text(ctx, s, 8, y, { theme, size: 12.5, weight: 700, color: theme.ink }); y += 10; };
      const bar = (v, max, nm, col, unit) => {
        if (narrow) { Plot.text(ctx, nm, x0, y + 9, { theme, size: 11.5, color: theme.ink2 }); y += 14; }
        else Plot.text(ctx, Plot.fitText(ctx, [nm, nm.split(':')[0]], lw - 8, { size: 11.5, theme }), lw, y + 12, { theme, size: 11.5, align: 'right', color: theme.ink2 });
        const ww = Math.max(2, (bw * v) / max); ctx.fillStyle = col; Plot.rrect(ctx, x0, y, ww, 16, 3); ctx.fill();
        Plot.text(ctx, unit, x0 + ww + 6, y + 12, { theme, size: 11, mono: true, color: theme.ink }); y += 24;
      };
      head('Parameter tersimpan');
      if (!narrow) Plot.text(ctx, 'komposisi', lw, y + 12, { theme, size: 11.5, align: 'right', color: theme.ink2 });
      const segs = [[res.bersama, theme.cyan], [res.routedAktif, theme.green], [res.routed - res.routedAktif, theme.line2]];
      let x = x0; segs.forEach(([v, col]) => { const ww = (full * v) / res.total; ctx.fillStyle = col; ctx.fillRect(x, y, Math.max(0, ww), 16); x += ww; });
      y += 34;
      const rows = Plot.legendWrap(ctx, [{ label: `bersama ${pct(res.bersama / res.total, 1)}`, color: theme.cyan, mark: 'box' }, { label: `routed aktif ${pct(res.routedAktif / res.total, 1)}`, color: theme.green, mark: 'box' }, { label: `routed tidur ${pct((res.routed - res.routedAktif) / res.total, 1)}`, color: theme.line2, mark: 'box' }], x0, y - 6, full, theme);
      y += 16 * rows + 12;
      const mem = memGB(res, dt), memD = (aktif * (dt === 'fp8' ? 1 : 2)) / 1e9, mm = Math.max(mem, memD);
      head('Memori bobot (' + (dt === 'mx' ? 'expert MXFP4, sisanya bf16' : dt) + ')');
      bar(mem, mm, 'MoE: semua expert dimuat', theme.orange, nf(mem, 1) + ' GB');
      bar(memD, mm, 'dense dengan compute sama (N = aktif)', theme.line2, nf(memD, 1) + ' GB');
      y += 16;
      const fM = (2 * aktif) / 1e9, fD = (2 * res.total) / 1e9, fm = Math.max(fM, fD);
      head('Compute per token (2 × parameter aktif)');
      bar(fM, fm, 'MoE: hanya expert aktif', theme.accent, nf(fM, 1) + ' GFLOP');
      bar(fD, fm, 'dense seukuran total', theme.line2, nf(fD, 1) + ' GFLOP');
      const need = Math.ceil(y + 4); if (Math.abs(need - h) > 2) requestAnimationFrame(() => bP && bP.setHeight(need));
    }, { height: 280 });
    sel.addEventListener('change', () => { setFromPreset(); c('noemb').checked = false; compute(); });
    el.addEventListener('input', VAI.debounce((e) => { if (e.target !== sel) compute(); }, 30));
    el.addEventListener('change', (e) => { if (e.target === c('noemb') || e.target.type === 'number') compute(); });
    c('dt').addEventListener('change', compute);
    setFromPreset(); compute();
  });

  /* =====================================================================
     Lab 4 — Tren sparsity (tabel-moe): k/E dan aktif/total resmi vs tanggal repo
     ===================================================================== */
  const trenRows = () => (TM ? TM.baris.map((b) => ({ b, t: Date.parse(b.repo_dibuat + 'T00:00:00Z'), ke: b.aktif_per_token / b.expert_per_layer, par: b.porsi_param_aktif_resmi == null ? null : b.porsi_param_aktif_resmi, totB: b.total_resmi_B != null ? b.total_resmi_B : b.total_tersimpan != null ? b.total_tersimpan / 1e9 : null })) : []);
  VAI.lab('lab-tren-sparsity', (el) => {
    const { c, r } = kit(el), ROWS = trenRows();
    if (!ROWS.length) return;
    let hover = null, pts = [], pP = null;
    const t0 = Date.parse('2023-10-01T00:00:00Z'), t1 = Date.parse('2027-01-01T00:00:00Z');
    const filt = () => ROWS.filter((q) => c('filter').dataset.value !== 'flagship' || (q.totB != null && q.totB >= 200));
    const quarterMed = (rows) => { const g = {}; rows.forEach((q) => { const d = new Date(q.t), key = d.getUTCFullYear() * 4 + Math.floor(d.getUTCMonth() / 3); (g[key] = g[key] || []).push(q.ke); }); return Object.keys(g).map(Number).sort((a, b) => a - b).map((key) => { const a = g[key].slice().sort((x, y) => x - y), m = a.length % 2 ? a[(a.length - 1) / 2] : (a[a.length / 2 - 1] + a[a.length / 2]) / 2; return [Date.UTC(Math.floor(key / 4), (key % 4) * 3 + 1, 15), m]; }); };
    pP = Plot.mount(r('plot'), ({ ctx, w, h, theme }) => {
      const log = c('log').checked, seri = c('seri').dataset.value || 'dua', rows = filt();
      const a = Plot.area(w, h, { l: 54, r: 14, t: 34, b: 40 });
      const yr = log ? [0.005, 0.5] : [0, 0.32];
      const xt = [Date.UTC(2024, 0, 1), Date.UTC(2025, 0, 1), Date.UTC(2026, 0, 1), Date.UTC(2027, 0, 1)];
      const { sx, sy } = Plot.axes(ctx, a, { x: [t0, t1], y: yr, ylog: log, theme, xticks: xt, xfmt: (v) => String(new Date(v).getUTCFullYear()), yticks: log ? [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5] : [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3], yfmt: (v) => nv(v * 100, 1) + '%' });
      Plot.text(ctx, 'tanggal repo Hugging Face (createdAt)', a.x0 + a.w / 2, a.y1 + 34, { theme, size: 11, align: 'center' });
      Plot.legend(ctx, [{ label: 'k/E (expert aktif)', color: theme.green, mark: 'dot' }, { label: 'aktif/total resmi', color: theme.orange, mark: 'box' }], a.x0 + 4, 16, theme);
      if (c('median').checked) { const m = quarterMed(rows); if (m.length > 1) Plot.line(ctx, m.map((q) => q[0]), m.map((q) => q[1]), sx, sy, { color: theme.green, width: 1.4, dash: [3, 3], step: true, clip: a }); }
      pts = [];
      rows.forEach((q) => {
        const X = sx(q.t);
        if (seri !== 'param') { const Yk = sy(q.ke); pts.push({ q, X, Y: Yk, kind: 'ke' }); Plot.dot(ctx, X, Yk, hover && hover.q === q && hover.kind === 'ke' ? 6 : 4.2, theme.green, hover && hover.q === q ? theme.ink : null); }
        if (seri !== 'ke' && q.par != null) { const Yp = sy(q.par), s = hover && hover.q === q && hover.kind === 'par' ? 7 : 5; pts.push({ q, X, Y: Yp, kind: 'par' }); ctx.fillStyle = theme.orange; ctx.beginPath(); ctx.moveTo(X, Yp - s); ctx.lineTo(X + s, Yp + s * 0.8); ctx.lineTo(X - s, Yp + s * 0.8); ctx.closePath(); ctx.fill(); if (hover && hover.q === q) { ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.2; ctx.stroke(); } }
      });
      if (hover) Plot.text(ctx, Plot.fitText(ctx, [hover.q.b.model, hover.q.b.model.slice(0, 14)], 160, { size: 11.5, weight: 650, theme }), Math.min(Math.max(hover.X + 8, a.x0), a.x1 - 150), Math.max(a.y0 + 12, hover.Y - 10), { theme, size: 11.5, weight: 650, color: theme.ink });
    }, { height: 340 });
    const card = (q) => {
      const b = q.b;
      r('kartu').innerHTML = `<h4>${esc(b.model)} <span class="muted small">· <code>${esc(b.repo)}</code> · repo ${esc(b.repo_dibuat)}</span></h4><table><tr><td>expert / aktif / shared</td><td>${b.expert_per_layer} / ${b.aktif_per_token} / ${b.shared} → k/E ${pct(q.ke, 2)}, aktif/total resmi ${q.par == null ? 'tidak dinyatakan' : pct(q.par, 1)}</td></tr><tr><td>skor · penyeimbang</td><td>${esc(b.skor_router)} · ${esc(b.penyeimbang)}</td></tr><tr><td>sumber · lisensi</td><td>${esc(b.sumber_resmi)} · ${esc(b.lisensi_hf || '—')}</td></tr></table>${b.catatan ? `<p class="small muted mb0">${esc(b.catatan)}</p>` : ''}`;
    };
    const near = (e) => { const p = pP.pos(e); let best = null, bd = 14; pts.forEach((o) => { const d = Math.hypot(o.X - p.x, o.Y - p.y); if (d < bd) { bd = d; best = o; } }); return best; };
    r('plot').addEventListener('mousemove', (e) => { const o = near(e); if (o !== hover && (o || hover)) { hover = o; if (o) card(o.q); pP.redraw(); } });
    r('plot').addEventListener('click', (e) => { const o = near(e); if (o) { hover = o; card(o.q); pP.redraw(); } });
    const read = () => {
      const rows = filt(), y26 = rows.filter((q) => q.b.repo_dibuat >= '2026'), med = (a) => { const s = a.slice().sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN; };
      const mix = ROWS.find((q) => q.b.repo === 'mistralai/Mixtral-8x7B-v0.1'), lo = rows.reduce((m, q) => (q.ke < m.ke ? q : m), rows[0]);
      r('out').innerHTML = stat(pct(mix.ke, 0) + ' · ' + pct(mix.par, 1), 'Mixtral 8x7B (Des 2023): k/E · aktif/total', 'acc') + stat(pct(med(y26.map((q) => q.ke)), 2), 'median k/E model 2026 ditampilkan', 'cyan') + stat(pct(med(y26.filter((q) => q.par != null).map((q) => q.par)), 2), 'median aktif/total 2026 (resmi)') + stat(pct(lo.ke, 2), 'k/E terendah: ' + esc(lo.b.model)) + stat(rows.length, 'model ditampilkan');
      if (!hover) card(lo);
    };
    el.addEventListener('change', () => { hover = null; pP.redraw(); read(); });
    read(); pP.redraw();
  });

  /* =====================================================================
     Lab 5 — Spesialisasi expert: matriks kategori × expert, NMI di browser (aset nanowhale)
     ===================================================================== */
  const nmiOf = (M) => {
    const tot = M.reduce((a, rw) => a + rw.reduce((x, y) => x + y, 0), 0), pc = M.map((rw) => rw.reduce((x, y) => x + y, 0) / tot), pe = M[0].map((_, j) => M.reduce((a, rw) => a + rw[j], 0) / tot);
    let I = 0; M.forEach((rw, i) => rw.forEach((v, j) => { const p = v / tot; if (p > 0) I += p * Math.log(p / (pc[i] * pe[j])); }));
    const H = -pc.reduce((a, p) => a + (p > 0 ? p * Math.log(p) : 0), 0);
    return { I, H, nmi: I / H, pc, pe };
  };
  const rowNorm = (M) => M.map((rw) => { const s = rw.reduce((x, y) => x + y, 0) || 1; return rw.map((v) => v / s); });
  const colNorm = (M) => { const cs = M[0].map((_, j) => M.reduce((a, rw) => a + rw[j], 0) || 1); return M.map((rw) => rw.map((v, j) => v / cs[j])); };
  VAI.lab('lab-spesialisasi', (el) => {
    const { c, r } = kit(el);
    if (!ROUT) return;
    const CAT = ROUT.kategori, NTOK = ROUT.token_per_kategori, SHORT = { 'kata Indonesia (lain)': 'kata Indonesia', 'kata Inggris (lain)': 'kata Inggris', 'kata campuran (lain)': 'kata campuran*', 'spasi/indentasi': 'spasi/indent', 'tanda baca/simbol': 'tanda baca' };
    let hP = null, nP = null;
    const cur = () => { const l = +c('layer').value, mode = c('bobot').dataset.value || 'nyata'; const M = (mode === 'acak' ? ROUT.statistik_acak : ROUT.statistik_nyata)[l].matrix; return { l, mode, M, nm: nmiOf(M) }; };
    hP = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      const { l, mode, M } = cur(), byCat = (c('norm').dataset.value || 'kat') === 'kat', N = byCat ? rowNorm(M) : colNorm(M);
      Plot.text(ctx, Plot.fitText(ctx, [`Layer ${l} · ${mode === 'acak' ? 'bobot acak' : 'bobot terlatih'} · ${byCat ? 'P(expert | kategori): tiap baris berjumlah 1' : 'P(kategori | expert): tiap kolom berjumlah 1'}`, `Layer ${l} · ${byCat ? 'per kategori' : 'per expert'}`], w - 16, { size: 12.5, weight: 700, theme }), 8, 16, { theme, size: 12.5, weight: 700, color: theme.ink });
      Plot.matrix(ctx, { x0: 8, y0: 26, x1: w - 8, y1: h - 8 }, N, { rowLabels: CAT.map((k) => SHORT[k] || k), colLabels: ['e0', 'e1', 'e2', 'e3'], values: true, digits: 3, cmap: 'viridis', vmin: 0, vmax: Math.max(0.5, ...N.flat()), maxLabel: 16, theme });
    }, { height: 300 });
    nP = Plot.mount(r('nmi'), ({ ctx, w, h, theme }) => {
      const sel = +c('layer').value, H = nmiOf(ROUT.statistik_nyata[0].matrix).H;
      Plot.text(ctx, 'NMI per layer (layer terpilih bertepi)', 8, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const rows = Plot.legendWrap(ctx, [{ label: 'terlatih', color: theme.green, mark: 'box' }, { label: 'bobot acak', color: theme.line2, mark: 'box' }, { label: 'batas acak p95', color: theme.red, dash: [4, 3] }], 8, 32, w - 16, theme);
      const a = Plot.area(w, h, { l: 50, r: 12, t: 30 + 16 * rows, b: 30 });
      const { sx, sy } = Plot.axes(ctx, a, { x: [-0.5, 7.5], y: [0, 0.14], theme, xticks: [0, 1, 2, 3, 4, 5, 6, 7], yticks: [0, 0.04, 0.08, 0.12], xfmt: (v) => 'L' + v, yfmt: (v) => nv(v, 2) });
      const bw = (sx(1) - sx(0)) * 0.34;
      for (let l = 0; l < 8; l++) {
        const nr = nmiOf(ROUT.statistik_nyata[l].matrix).nmi, na = nmiOf(ROUT.statistik_acak[l].matrix).nmi, nul = ROUT.uji_permutasi[l].null_p95 / H, X = sx(l);
        ctx.globalAlpha = l === sel ? 1 : 0.6; ctx.fillStyle = theme.green; ctx.fillRect(X - bw, sy(nr), bw, a.y1 - sy(nr)); ctx.fillStyle = theme.line2; ctx.fillRect(X, sy(na), bw, a.y1 - sy(na)); ctx.globalAlpha = 1;
        ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = theme.red; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(X - bw - 3, sy(nul)); ctx.lineTo(X + bw + 3, sy(nul)); ctx.stroke(); ctx.restore();
        if (l === sel) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.5; ctx.strokeRect(X - bw - 5, a.y0 + 2, 2 * bw + 10, a.y1 - a.y0 - 2); }
      }
    }, { height: 232 });
    const update = () => {
      const { l, mode, M, nm } = cur(), P = ROUT.uji_permutasi[l], Hn = nmiOf(ROUT.statistik_nyata[l].matrix).H, R = rowNorm(M);
      const iA = CAT.indexOf('angka'), iT = CAT.indexOf('tanda baca/simbol');
      r('out').innerHTML = stat(nv(nm.nmi, 3), `NMI layer ${l} (${mode === 'acak' ? 'acak' : 'terlatih'})`, 'acc') + stat(`${nv(nm.I, 3)} vs ${nv(P.null_p95, 3)}`, 'MI nyata vs batas acak p95 (nat)' + (mode === 'acak' ? ' · batas dari bobot terlatih' : '')) + stat(nv(P.null_p95 / Hn, 3), 'batas acak p95 dalam satuan NMI') + stat('[' + R[iA].map((v) => nv(v, 2)).join('; ') + ']', 'baris angka P(expert | angka)', 'cyan');
      const best = R.map((rw, i) => [Math.max(...rw), i]).sort((x, y) => y[0] - x[0])[0];
      r('info').innerHTML = `<h4>Layer ${l}</h4><p class="small">Kategori paling terpusat: <b>${esc(CAT[best[1]])}</b>, ${pct(best[0], 1)} pilihannya ke satu expert (ideal acak 25%; top-2 berarti maksimum 50%).</p><p class="small mb0">Tanda baca → e1: ${pct(R[iT][1], 1)}. Token per kategori: ${CAT.map((k) => `${esc(SHORT[k] || k)} ${NTOK[k]}`).join(', ')}. *sampel kecil.</p>`;
      hP.redraw(); nP.redraw();
    };
    el.addEventListener('input', update); el.addEventListener('change', update);
    update();
  });

  /* ---------- selftest: dipakai QA. Nilai acuan dari riset R19 §7 dan skrip Python modul, bukan dari kode lab ---------- */
  (VAI.m19 = VAI.m19 || {}).selftest = () => {
    const rowT = (lab, name, got, exp, tol) => ({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    const out = [];
    // lab-router-3d (R19 §7.1)
    const S0 = nwSent('nyata', 0), S0a = nwSent('acak', 0);
    out.push(rowT('lab-router-3d', 'L0 "The": idx [0,3]', S0.idx[0][0].join(',') === '0,3' ? 1 : 0, 1, 0));
    out.push(rowT('lab-router-3d', 'L0 "The": w0 0,9263', S0.w[0][0][0], 0.9263, 1e-4), rowT('lab-router-3d', 'L0 "The": skor e0 1,2126', S0.scores[0][0][0], 1.2126, 1e-4));
    out.push(rowT('lab-router-3d', 'L0 " cat": idx [1,2], w0 1,0743', S0.idx[0][1].join(',') === '1,2' ? S0.w[0][1][0] : -1, 1.0743, 1e-4));
    out.push(rowT('lab-router-3d', 'L3 " cat": idx [3,0], w0 1,1122', S0.idx[3][1].join(',') === '3,0' ? S0.w[3][1][0] : -1, 1.1122, 1e-4));
    out.push(rowT('lab-router-3d', 'L7 " sat": idx [2,3], w0 0,9768', S0.idx[7][2].join(',') === '2,3' ? S0.w[7][2][0] : -1, 0.9768, 1e-4));
    let dev = 0, dw = 0, topOk = 1;
    for (const mode of ['nyata', 'acak']) for (let s = 0; s < 4; s++) { const D = nwSent(mode, s); D.w.forEach((L) => L.forEach((p) => { dev = Math.max(dev, Math.abs(p[0] + p[1] - 1.5)); })); }
    for (let s = 0; s < 4; s++) { const D = nwSent('nyata', s); for (let l = 0; l < 8; l++) D.tokens.forEach((_, t) => { const sc = D.scores[l][t], ix = D.idx[l][t], ww = nwWeights(sc, ix); dw = Math.max(dw, Math.abs(ww[0] - D.w[l][t][0]), Math.abs(ww[1] - D.w[l][t][1])); const srt = sc.map((v, e) => [v, e]).sort((a, b) => b[0] - a[0]); if (new Set([srt[0][1], srt[1][1]]).size !== 2 || !ix.includes(srt[0][1]) || !ix.includes(srt[1][1])) topOk = 0; }); }
    out.push(rowT('lab-router-3d', 'Σw = 1,5 untuk semua token, layer, mode (deviasi maks.)', dev, 0, 1e-4));
    out.push(rowT('lab-router-3d', 'bobot = 1,5·skor/Σskor dari skor tersimpan (selisih maks.)', dw, 0, 2e-4));
    out.push(rowT('lab-router-3d', 'idx = top-2 skor (bias 0) di semua token', topOk, 1, 0));
    let dead2 = 0, minAcak = 99; for (let s = 0; s < 4; s++) { dead2 += nwLoad(nwSent('nyata', s), 2)[2]; minAcak = Math.min(minAcak, ...nwLoad(nwSent('acak', s), 2)); }
    out.push(rowT('lab-router-3d', 'layer 2: e2 dipilih 0 kali di 4 kalimat (terlatih)', dead2, 0, 0), rowT('lab-router-3d', 'layer 2 bobot acak: setiap expert dipilih ≥ 1 kali', minAcak >= 1 ? 1 : 0, 1, 0));
    out.push(rowT('lab-router-3d', '" cat": pasangan expert berganti di 6 dari 7 perpindahan layer', nwChanges(S0, 1), 6, 0));
    const k3 = SKALA['kimi-k3']();
    out.push(rowT('lab-router-3d', 'panel skala Kimi K3: 16/896 dari konfig-model', k3 ? k3.k / k3.E : -1, 16 / 896, 1e-9));
    const v4p = SKALA['deepseek-v4-pro']();
    out.push(rowT('lab-router-3d', 'panel skala DeepSeek-V4-Pro: 6/384 dari tabel-moe', v4p ? v4p.k / v4p.E : -1, 6 / 384, 1e-9));
    out.push(rowT('lab-router-3d', 'acak kalimat 1: Σw = 1,5 (cek data pembanding)', S0a.w[0][0][0] + S0a.w[0][0][1], 1.5, 1e-4));
    // lab-load-balancing (R19 §7.2; SIM.router identik acuan Python)
    const D7 = SIM.router({ mode: 'none', score: 'softmax', k: 1, normalize: false, initExpert: 0, steps: 200, seed: 7 }), s0 = D7.step(); D7.run(); const rD = D7.result();
    out.push(rowT('lab-load-balancing', 'preset D seed 7: MSE langkah 0 = 12,6288', s0.mse, 12.6288, 5e-5));
    out.push(rowT('lab-load-balancing', 'preset D seed 7: beban akhir [0; 0,406; 0,234; 0; 0,297; 0,062; 0; 0]', Math.max(...rD.loadRounded.map((v, i) => Math.abs(v - [0, 0.406, 0.234, 0, 0.297, 0.062, 0, 0][i]))), 0, 1e-12));
    out.push(rowT('lab-load-balancing', 'preset D seed 7: 4 expert mati, MSE akhir 0,1945', rD.mati === 4 ? rD.mseFinal : -1, 0.1945, 5e-5));
    let bDead = 0; [7, 1, 2].forEach((sd) => { const R = SIM.router({ mode: 'aux', score: 'softmax', k: 2, alpha: 0.1, initExpert: 0.05, steps: 300, seed: sd }); R.run(); bDead += R.result().mati; });
    out.push(rowT('lab-load-balancing', 'preset B (aux 0,1): 0 expert mati pada seed 7, 1, 2', bDead, 0, 0));
    const bs = SIM.router.biasStep([0, 0, 0, 0], [50, 30, 15, 5], 0.001);
    out.push(rowT('lab-load-balancing', 'bias satu langkah [50,30,15,5], u 0,001 → [−,−,+,+]0,001', Math.max(...bs.map((v, i) => Math.abs(v - [-0.001, -0.001, 0.001, 0.001][i]))), 0, 1e-12));
    out.push(rowT('lab-load-balancing', 'aux Switch runtuh (N 4) = 2,8', SIM.router.switchAux([1, 0, 0, 0], [0.7, 0.1, 0.1, 0.1]), 2.8, 1e-12));
    const lA = lbRun('A', 'none', { alpha: 0.1, u: 0.01, seed: 7 }), rA = lbRun('A', 'aux', { alpha: 0.1, u: 0.01, seed: 7 }); while (lA.step()) { /* jalan */ } while (rA.step()) { /* jalan */ }
    out.push(rowT('lab-load-balancing', 'lab A seed 7 (jendela 50): kiri 1 mati, MaxVio 1,248', lA.stats().dead === 1 ? lA.stats().maxvio : -1, 1.248, 1e-3), rowT('lab-load-balancing', 'lab A seed 7: kanan aux 0 mati, MaxVio 0,826', rA.stats().dead === 0 ? rA.stats().maxvio : -1, 0.826, 1e-3));
    const lB = lbRun('A', 'none', { alpha: 0.1, u: 0.01, seed: 2 }), rB = lbRun('A', 'aux', { alpha: 0.1, u: 0.01, seed: 2 }); while (lB.step()) { /* jalan */ } while (rB.step()) { /* jalan */ }
    out.push(rowT('lab-load-balancing', 'lab A seed 2 (default): kiri 4 mati, MaxVio 1,890', lB.stats().dead === 4 ? lB.stats().maxvio : -1, 1.890, 1e-3), rowT('lab-load-balancing', 'lab A seed 2: kanan 0 mati, MaxVio 0,986, MSE 0,2061', rB.stats().dead === 0 ? rB.stats().mse : -1, 0.2061, 1e-4));
    // lab-kalkulator-moe (R19 §7.3)
    const P = (id) => TM.preset.find((p) => p.id === id);
    const mx = moeCalc(P('mixtral-8x7b'), 8, 2, 0);
    out.push(rowT('lab-kalkulator-moe', 'Mixtral total = 46.702.792.704', mx.total, 46702792704, 0), rowT('lab-kalkulator-moe', 'Mixtral aktif = 12.879.925.248', mx.aktif, 12879925248, 0), rowT('lab-kalkulator-moe', 'Mixtral porsi aktif 27,58%', mx.aktif / mx.total, 0.2758, 5e-5), rowT('lab-kalkulator-moe', 'Mixtral bf16 93,4 GB', memGB(mx, 'bf16'), 93.4, 0.05));
    const qw = moeCalc(P('qwen3-30b-a3b'), 128, 8, 0);
    out.push(rowT('lab-kalkulator-moe', 'Qwen3-30B-A3B aktif = 3.353.032.704', qw.aktif, 3353032704, 0), rowT('lab-kalkulator-moe', 'Qwen3-30B-A3B k/E = 6,25%', qw.k / 128, 0.0625, 1e-12));
    const go = moeCalc(P('gpt-oss-120b'), 128, 4, 0);
    out.push(rowT('lab-kalkulator-moe', 'gpt-oss-120b aktif tanpa emb. = 5.132.849.472', go.aktifNoEmb, 5132849472, 0), rowT('lab-kalkulator-moe', 'gpt-oss-120b memori MXFP4 expert ≈ 65,19 GB', memGB(go, 'mx'), 65.19, 0.01));
    const ds = moeCalc(P('deepseek-v3'), 256, 8, 1), dsP = P('deepseek-v3');
    out.push(rowT('lab-kalkulator-moe', 'DeepSeek-V3 aktif = 37.552.297.472', ds.aktif, 37552297472, 0), rowT('lab-kalkulator-moe', 'DeepSeek-V3 total + MTP = 684.489.845.504', ds.total + dsP.mtp, 684489845504, 0));
    const ds512 = moeCalc(dsP, 512, 8, 1);
    out.push(rowT('lab-kalkulator-moe', 'DeepSeek-V3 E 512: aktif naik 106.445.312 (router)', ds512.aktif - ds.aktif, 106445312, 0));
    const bb = moeCalc(null, 64, 4, 0, { d: 5000, f: 2000, L: 50, B: 2e9 });
    out.push(rowT('lab-kalkulator-moe', 'mode bebas: total 98 miliar', bb.total, 98e9, 0), rowT('lab-kalkulator-moe', 'mode bebas: aktif 8 miliar', bb.aktif, 8e9, 0));
    // lab-tren-sparsity (R19 §7.4)
    const TR = trenRows(), T = (repo) => TR.find((q) => q.b.repo === repo);
    const mi = T('mistralai/Mixtral-8x7B-v0.1'), d3 = T('deepseek-ai/DeepSeek-V3'), kk3 = T('moonshotai/Kimi-K3'), v4 = T('deepseek-ai/DeepSeek-V4-Pro');
    out.push(rowT('lab-tren-sparsity', 'Mixtral: 2023-12-01, k/E 0,25', mi.b.repo_dibuat === '2023-12-01' ? mi.ke : -1, 0.25, 1e-12), rowT('lab-tren-sparsity', 'Mixtral aktif/total 0,2762', mi.par, 0.2762, 1e-12));
    out.push(rowT('lab-tren-sparsity', 'DeepSeek-V3: 2024-12-25, k/E 0,03125', d3.b.repo_dibuat === '2024-12-25' ? d3.ke : -1, 0.03125, 1e-12), rowT('lab-tren-sparsity', 'DeepSeek-V3 aktif/total 0,0551', d3.par, 0.0551, 1e-12));
    out.push(rowT('lab-tren-sparsity', 'Kimi K3: 2026-06-13, k/E 0,01786', kk3.b.repo_dibuat === '2026-06-13' ? kk3.ke : -1, 0.017857, 1e-6), rowT('lab-tren-sparsity', 'Kimi K3 aktif/total 0,0371', kk3.par, 0.0371, 1e-12));
    out.push(rowT('lab-tren-sparsity', 'DeepSeek-V4-Pro: 2026-04-22, k/E 0,015625', v4.b.repo_dibuat === '2026-04-22' ? v4.ke : -1, 0.015625, 1e-12), rowT('lab-tren-sparsity', 'DeepSeek-V4-Pro aktif/total 0,0306', v4.par, 0.0306, 1e-12));
    out.push(rowT('lab-tren-sparsity', 'GLM-5.4 dan DeepSeek-V4.1-Flash tanpa titik aktif/total', [T('zai-org/GLM-5.4'), T('deepseek-ai/DeepSeek-V4.1-Flash-1214')].filter((q) => q.par == null).length, 2, 0));
    out.push(rowT('lab-tren-sparsity', 'aktif/total > k/E untuk setiap model yang punya keduanya', TR.filter((q) => q.par != null && q.par <= q.ke).length, 0, 0));
    // lab-spesialisasi (R19 §7.5)
    const L4 = ROUT.statistik_nyata[4].matrix, n4 = nmiOf(L4), R4 = rowNorm(L4), C = ROUT.kategori;
    out.push(rowT('lab-spesialisasi', 'layer 4 terlatih: NMI 0,112', n4.nmi, 0.112, 5e-4), rowT('lab-spesialisasi', 'layer 4: MI dari matriks = mi_nats tersimpan 0,2209', n4.I, ROUT.statistik_nyata[4].mi_nats, 5e-5));
    out.push(rowT('lab-spesialisasi', 'layer 4 baris angka = [0,5; 0; 0; 0,5]', Math.max(...R4[C.indexOf('angka')].map((v, i) => Math.abs(v - [0.5, 0, 0, 0.5][i]))), 0, 1e-12));
    out.push(rowT('lab-spesialisasi', 'layer 4 baris tanda baca = [0,278; 0,432; 0; 0,29]', Math.max(...R4[C.indexOf('tanda baca/simbol')].map((v, i) => Math.abs(v - [0.278, 0.432, 0, 0.29][i]))), 0, 1e-3));
    const R2 = rowNorm(ROUT.statistik_nyata[2].matrix);
    out.push(rowT('lab-spesialisasi', 'layer 2: kolom e2 nol untuk semua kategori', Math.max(...R2.map((rw) => rw[2])), 0, 0));
    out.push(rowT('lab-spesialisasi', 'layer 2: kolom e1 kata Inggris 0,493 dan kode 0,49', Math.abs(R2[C.indexOf('kata Inggris (lain)')][1] - 0.493) + Math.abs(R2[C.indexOf('kode')][1] - 0.49), 0, 2e-3));
    out.push(rowT('lab-spesialisasi', 'layer 1: NMI terlatih 0,022', nmiOf(ROUT.statistik_nyata[1].matrix).nmi, 0.022, 5e-4), rowT('lab-spesialisasi', 'layer 1: NMI bobot acak 0,006', nmiOf(ROUT.statistik_acak[1].matrix).nmi, 0.006, 5e-4));
    out.push(rowT('lab-spesialisasi', 'uji permutasi layer 4: MI 0,221 vs p95 0,015', ROUT.uji_permutasi[4].mi > 10 * ROUT.uji_permutasi[4].null_p95 ? ROUT.uji_permutasi[4].mi : -1, 0.2209, 5e-4));
    return out;
  };
})();
