/* =========================================================================
   M04 — Neuron, Fully Connected Layer & MLP: hero + 7 lab + selftest.
   Semua angka dihitung di browser (NN, LM, rumus tertutup) atau berasal dari
   aset/sidecar riset yang diberi label "praterhitung" (research/data/R04-neuron-mlp.json).
   ========================================================================= */
(function () {
  'use strict';
  const { abs, max, min, exp, sqrt, tanh, PI, round, floor, hypot } = Math;
  const stat = (v, label, cls) => `<div class="stat ${cls || ''}"><b>${v}</b><span>${label}</span></div>`;
  const kit = (el) => ({ c: (n) => el.querySelector(`[data-c=${n}]`), r: (n) => el.querySelector(`[data-role=${n}]`) });
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
  const clamp = (v, a, b) => max(a, min(b, v));
  /** angka gaya Indonesia: titik ribuan, koma desimal, minus tipografis. fixed = pertahankan nol di belakang */
  const num = (v, d = 0, fixed = false) => {
    if (v == null || !isFinite(v)) return '–';
    let s = abs(v).toFixed(d);
    if (!fixed && d > 0) s = s.replace(/0+$/, '').replace(/\.$/, '');
    const neg = v < 0 && /[1-9]/.test(s);
    let [i, f] = s.split('.');
    i = i.replace(/\B(?=(\d{3})+(?!\d))/g, '.');
    return (neg ? '−' : '') + i + (f ? ',' + f : '');
  };
  const fac = (v, d = 2) => (v < 0 ? `(${num(v, d)})` : num(v, d));
  const SUB = '₀₁₂₃₄₅₆₇₈₉';
  const sub = (n) => String(n).split('').map((ch) => SUB[+ch]).join('');
  const segVal = (seg) => seg.dataset.value || (seg.querySelector('button.on') || seg.querySelector('button')).dataset.value;
  const segSet = (seg, val) => { seg.querySelectorAll('button').forEach((b) => { const on = b.dataset.value === String(val); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); seg.dataset.value = String(val); };
  const sigm = (z) => 1 / (1 + exp(-z));
  // erfc Numerical Recipes (Chebyshev), galat relatif < 1,2e-7 di seluruh sumbu: cukup untuk ekor distribusi
  const erfc = (x) => { const z = abs(x), t = 1 / (1 + 0.5 * z); const r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? r : 2 - r; };
  const Phi = (z) => 0.5 * erfc(-z / Math.SQRT2);
  const phi = (z) => exp(-0.5 * z * z) / sqrt(2 * PI);
  const rgb = (c, a) => (a == null ? `rgb(${c[0]},${c[1]},${c[2]})` : `rgba(${c[0]},${c[1]},${c[2]},${a})`);
  const lutColor = (lut, u) => { const k = clamp(round(u * 255), 0, 255) * 3; return [lut[k], lut[k + 1], lut[k + 2]]; };

  /* =====================================================================
     HERO — satu layer 3 → 4 menghitung empat dot product (angka nyata, contoh lab-fc-anatomi)
     ===================================================================== */
  const DEF = { x: [1, 2, -1], W: [[0.5, -1, 2], [1.5, 0, -0.5], [-1, 1, 1], [0.2, 0.3, -0.4]], b: [0.1, -0.2, 0, 0.5] };
  const fcForward = (W, x, b) => W.map((row, i) => row.reduce((s, w, j) => s + w * x[j], 0) + (b ? b[i] : 0));
  VAI.lab('hero-fc', (el) => {
    const cv = document.createElement('canvas'); el.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches, y = fcForward(DEF.W, DEF.x, DEF.b);
    let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = el.clientWidth || 300; h = el.clientHeight || 300; cv.width = round(w * dpr); cv.height = round(h * dpr); cv.style.width = w + 'px'; cv.style.height = h + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const PER = 2.6;
    const draw = () => {
      const css = VAI.css, ink = css('--ink'), mut = css('--muted'), acc = css('--accent'), line = css('--line-2'), panel2 = css('--panel-2'), mono = css('--font-mono') || 'monospace', green = css('--green'), cyan = css('--cyan');
      const t = reduce ? 0.95 * PER : clock % (4 * PER), i = reduce ? 1 : floor(t / PER), ph = reduce ? 1 : (t - i * PER) / PER;
      ctx.clearRect(0, 0, w, h);
      const fs = clamp(w / 30, 11, 15), cell = clamp(min((w - 36) / 8.2, (h - 150) / 4.4), 24, 56), gap = cell * 0.42;
      const totalW = 6 * cell + gap + 2.6 * gap, x0 = (w - totalW) / 2, blockH = 26 + 18 + 4 * cell + 30 + fs * 1.5 + fs * 1.6, top = max(8, (h - blockH) / 2), y0 = top + 26 + 18;
      ctx.textBaseline = 'middle'; ctx.textAlign = 'center';
      ctx.fillStyle = mut; ctx.font = '600 ' + (fs * 0.9) + 'px ' + mono; ctx.fillText('satu layer = 4 dot product serentak', w / 2, top + 10);
      const box = (bx, by, val, hl, col) => { ctx.fillStyle = hl ? col : panel2; ctx.globalAlpha = hl ? 0.24 : 1; ctx.fillRect(bx, by, cell - 3, cell - 3); ctx.globalAlpha = 1; ctx.strokeStyle = hl ? col : line; ctx.lineWidth = hl ? 2 : 1; ctx.strokeRect(bx + 0.5, by + 0.5, cell - 4, cell - 4); ctx.fillStyle = ink; ctx.font = '650 ' + fs + 'px ' + mono; ctx.fillText(num(val, 1), bx + (cell - 3) / 2, by + (cell - 3) / 2 + 1); };
      const nShown = reduce ? 3 : clamp(floor(ph * 5), 0, 3);
      for (let r = 0; r < 4; r++) for (let q = 0; q < 3; q++) box(x0 + q * cell, y0 + r * cell, DEF.W[r][q], r === i && q < max(1, nShown), green);
      const xx = x0 + 3 * cell + gap;
      for (let q = 0; q < 3; q++) box(xx, y0 + q * cell, DEF.x[q], q < nShown, cyan);
      const bx = xx + cell + gap * 1.3, yx = bx + cell + gap * 1.3;
      for (let r = 0; r < 4; r++) { box(bx, y0 + r * cell, DEF.b[r], r === i && ph > 0.7, acc); box(yx, y0 + r * cell, y[r], r < i || (r === i && ph > 0.82), r === i ? acc : mut); }
      ctx.fillStyle = mut; ctx.font = '700 ' + (fs * 1.2) + 'px ' + mono;
      ctx.fillText('+', bx - gap * 0.65, y0 + 2 * cell); ctx.fillText('=', yx - gap * 0.65, y0 + 2 * cell);
      ctx.font = '600 ' + (fs * 0.82) + 'px ' + mono;
      [['W (4, 3)', x0 + 1.5 * cell], ['x (3,)', xx + cell / 2], ['b (4,)', bx + cell / 2], ['y (4,)', yx + cell / 2]].forEach(([str, cx]) => ctx.fillText(str, cx, y0 - 12));
      const terms = DEF.W[i].map((wv, q) => fac(wv, 1) + '·' + fac(DEF.x[q], 1)).slice(0, max(1, nShown)).join(' + ');
      const tail = ph > 0.7 ? ' + ' + fac(DEF.b[i], 1) : '', res = ph > 0.82 ? ' = ' + num(y[i], 1) : '';
      const fy = y0 + 4 * cell + 24, txt = 'y' + sub(i + 1) + ' = ' + terms + tail + res;
      let fsz = fs * 1.05; ctx.font = '650 ' + fsz + 'px ' + mono; while (ctx.measureText(txt).width > w - 20 && fsz > 9) { fsz -= 0.5; ctx.font = '650 ' + fsz + 'px ' + mono; }
      ctx.fillStyle = ink; ctx.fillText(txt, w / 2, fy);
      ctx.fillStyle = mut; ctx.font = '500 ' + (fs * 0.8) + 'px ' + mono;
      ctx.fillText('baris ' + (i + 1) + ' dari W · x + b' + sub(i + 1) + '  →  neuron ' + (i + 1), w / 2, fy + fs * 1.5);
      ctx.fillText('parameter = 4·3 + 4 = 16 · MAC = 12 per contoh', w / 2, fy + fs * 3.1);
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(el);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(el);
    window.addEventListener('vai:theme', draw);
  }, { eager: true });

  /* =====================================================================
     Lab 1 — Satu neuron, satu garis (2D)
     ===================================================================== */
  const ACT1 = { linear: (z) => z, step: (z) => (z > 0 ? 1 : 0), sigmoid: sigm, tanh, relu: (z) => max(0, z) };
  const ACT1_NAME = { linear: 'z', step: 'tangga', sigmoid: 'σ', tanh: 'tanh', relu: 'ReLU' };
  /** z, keluaran, jarak bertanda, jarak garis–asal, titik garis terdekat ke asal (R04 §7.1) */
  const neuronCalc = (w1, w2, b, x1, x2) => { const z = w1 * x1 + w2 * x2 + b, n = hypot(w1, w2), n2 = n * n; return { z, sig: sigm(z), relu: max(0, z), tanh: tanh(z), n, signed: n > 1e-12 ? z / n : NaN, dist: n > 1e-12 ? abs(b) / n : NaN, p0: n > 1e-12 ? [(-b * w1) / n2, (-b * w2) / n2] : [NaN, NaN] }; };
  const neuronCloud = () => { const g = NN.rng(21), P = []; [[-1, -1, 0], [1, 1, 1]].forEach(([cx, cy, k]) => { for (let i = 0; i < 20; i++) { const x = cx + 0.5 * g.normal(), y = cy + 0.5 * g.normal(); P.push([x, y, k]); } }); return P; };
  VAI.lab('lab-neuron', (el) => {
    const { c, r } = kit(el), cloud = neuronCloud(), st = { px: 2, py: 1 }, RES = 100;
    const off = document.createElement('canvas'); off.width = off.height = RES; const og = off.getContext('2d'), img = og.createImageData(RES, RES);
    const read = () => { const k = +c('c').value; return { w1: +c('w1').value, w2: +c('w2').value, b: +c('b').value, act: c('act').value, k, W1: k * +c('w1').value, W2: k * +c('w2').value, B: k * +c('b').value, cloud: c('cloud').checked }; };
    let geo = null;
    const plot = Plot.mount(r('bidang'), ({ ctx, w, h, theme }) => {
      const want = clamp(round(w * 0.92), 280, 460); if (abs(want - h) > 2) { requestAnimationFrame(() => plot.setHeight(want)); }
      const p = read(), f = ACT1[p.act], side = min(w - 40, h - 30), a = { x0: round((w - side) / 2 + 10), y0: 6, w: side, h: side }; a.x1 = a.x0 + side; a.y1 = a.y0 + side;
      const sx = Plot.scale(-3, 3, a.x0, a.x1), sy = Plot.scale(-3, 3, a.y1, a.y0); geo = { sx, sy, a };
      // bidang warna
      const zmax = 3 * (abs(p.W1) + abs(p.W2)) + abs(p.B) || 1, div = p.act === 'linear' || p.act === 'tanh', lut = Plot.lut(div ? 'diverge' : 'viridis');
      for (let j = 0; j < RES; j++) for (let i = 0; i < RES; i++) {
        const x1 = -3 + ((i + 0.5) / RES) * 6, x2 = 3 - ((j + 0.5) / RES) * 6, z = p.W1 * x1 + p.W2 * x2 + p.B;
        const u = p.act === 'linear' ? 0.5 + (0.5 * z) / zmax : p.act === 'tanh' ? 0.5 + 0.5 * tanh(z) : p.act === 'relu' ? max(0, z) / zmax : f(z);
        const col = lutColor(lut, u), q = (j * RES + i) * 4; img.data[q] = col[0]; img.data[q + 1] = col[1]; img.data[q + 2] = col[2]; img.data[q + 3] = 255;
      }
      og.putImageData(img, 0, 0);
      ctx.save(); ctx.globalAlpha = theme.dark ? 0.8 : 0.72; ctx.imageSmoothingEnabled = true; ctx.drawImage(off, a.x0, a.y0, a.w, a.h); ctx.restore();
      Plot.axes(ctx, a, { x: [-3, 3], y: [-3, 3], theme, xticks: [-3, -2, -1, 0, 1, 2, 3], yticks: [-3, -2, -1, 0, 1, 2, 3] });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      const n = hypot(p.W1, p.W2);
      if (n > 1e-9) {
        // garis keputusan z = 0
        let A, B2;
        if (abs(p.W2) > 1e-9) { A = [-4, (-p.B - p.W1 * -4) / p.W2]; B2 = [4, (-p.B - p.W1 * 4) / p.W2]; } else { A = [-p.B / p.W1, -4]; B2 = [-p.B / p.W1, 4]; }
        ctx.lineCap = 'round'; ctx.strokeStyle = theme.dark ? 'rgba(0,0,0,.55)' : 'rgba(255,255,255,.75)'; ctx.lineWidth = 6; ctx.beginPath(); ctx.moveTo(sx(A[0]), sy(A[1])); ctx.lineTo(sx(B2[0]), sy(B2[1])); ctx.stroke();
        ctx.strokeStyle = theme.ink; ctx.lineWidth = 2.6; ctx.stroke();
        const P0 = [(-p.B * p.W1) / (n * n), (-p.B * p.W2) / (n * n)], u = [p.W1 / n, p.W2 / n], d = [-u[1], u[0]], dist = abs(p.B) / n;
        // segmen asal → p0 dan label jarak
        if (dist > 0.05) {
          ctx.setLineDash([5, 4]); ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(P0[0]), sy(P0[1])); ctx.stroke(); ctx.setLineDash([]);
          const mx = (P0[0]) / 2, my = (P0[1]) / 2, lx = mx + 0.28 * d[0], ly = my + 0.28 * d[1], lab = `|b|/‖w‖ = ${num(dist, 3, true)}`;
          ctx.font = `600 12px ${theme.mono}`; const tw = ctx.measureText(lab).width; let tx = sx(lx), ty = sy(ly); tx = clamp(tx, a.x0 + tw / 2 + 4, a.x1 - tw / 2 - 4); ty = clamp(ty, a.y0 + 12, a.y1 - 8);
          ctx.fillStyle = theme.dark ? 'rgba(11,13,18,.78)' : 'rgba(255,255,255,.85)'; ctx.fillRect(tx - tw / 2 - 4, ty - 10, tw + 8, 18); ctx.fillStyle = theme.ink; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(lab, tx, ty);
        }
        // tanda siku di p0
        const q = 0.22; ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(sx(P0[0] + q * d[0]), sy(P0[1] + q * d[1])); ctx.lineTo(sx(P0[0] + q * d[0] + q * u[0]), sy(P0[1] + q * d[1] + q * u[1])); ctx.lineTo(sx(P0[0] + q * u[0]), sy(P0[1] + q * u[1])); ctx.stroke();
        // panah w (panjang tetap 1 satuan)
        Plot.arrow(ctx, sx(P0[0]), sy(P0[1]), sx(P0[0] + u[0]), sy(P0[1] + u[1]), theme.accent, 11, 3);
        Plot.text(ctx, 'w', sx(P0[0] + 1.18 * u[0]), sy(P0[1] + 1.18 * u[1]) + 5, { theme, size: 15, weight: 800, color: theme.accent, align: 'center' });
      } else {
        Plot.text(ctx, `w = 0: keluaran konstan φ(b) = ${num(f(p.B), 3)}`, a.x0 + a.w / 2, a.y0 + 22, { theme, size: 13, weight: 650, color: theme.ink, align: 'center' });
      }
      Plot.dot(ctx, sx(0), sy(0), 3, theme.ink);
      if (p.cloud) cloud.forEach(([x1, x2, k]) => { const z = p.W1 * x1 + p.W2 * x2 + p.B, ok = (z > 0 ? 1 : 0) === k; Plot.dot(ctx, sx(x1), sy(x2), 4.2, k ? theme.orange : theme.cyan, ok ? (theme.dark ? '#0b0d12' : '#fff') : theme.red); if (!ok) { ctx.strokeStyle = theme.red; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sx(x1), sy(x2), 7.5, 0, 6.2832); ctx.stroke(); } });
      // titik uji
      Plot.dot(ctx, sx(st.px), sy(st.py), 6.5, '#ffffff', '#111111');
      const lab = `x = (${num(st.px, 2)}; ${num(st.py, 2)})`; ctx.font = `650 12px ${theme.mono}`; const tw = ctx.measureText(lab).width; let tx = sx(st.px) + 10, ty = sy(st.py) - 12; if (tx + tw > a.x1 - 4) tx = sx(st.px) - 10 - tw; if (ty < a.y0 + 12) ty = sy(st.py) + 20;
      ctx.fillStyle = theme.dark ? 'rgba(11,13,18,.78)' : 'rgba(255,255,255,.85)'; ctx.fillRect(tx - 4, ty - 10, tw + 8, 18); ctx.fillStyle = theme.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(lab, tx, ty);
      ctx.restore();
    }, { height: 420 });
    const update = () => {
      const p = read(), f = ACT1[p.act], R = neuronCalc(p.W1, p.W2, p.B, st.px, st.py), a = f(R.z);
      c('act').closest('.lab').querySelector('[data-c=c]').closest('.ctrl').querySelector('span').textContent = 'Skala c (kalikan w dan b)';
      const nm = ACT1_NAME[p.act], terms = `${fac(p.W1)}·${fac(st.px)} + ${fac(p.W2)}·${fac(st.py)} + ${fac(p.B)}`;
      r('rumus').innerHTML = `<div class="m04-formula">z = ${p.k !== 1 ? 'c·(w·x + b) = ' : ''}${terms} = <span class="${R.z >= 0 ? 'pos' : 'neg'}">${num(R.z, 3)}</span>${p.act === 'linear' ? '' : ` &nbsp;→&nbsp; ${nm}(${num(R.z, 2)}) = <span class="acc">${num(a, 4)}</span>`}</div><p class="m04-note">Sisi garis: z ${R.z > 0 ? '&gt; 0 (sisi yang ditunjuk panah w)' : R.z < 0 ? '&lt; 0 (berlawanan arah panah)' : '= 0 (tepat di garis)'}. ${p.k !== 1 ? `Bobot efektif c·w = (${num(p.W1, 2)}; ${num(p.W2, 2)}), c·b = ${num(p.B, 2)}.` : ''}</p>`;
      const ang = R.n > 1e-9 ? (Math.acos(clamp((p.W1 * -p.W2 + p.W2 * p.W1) / (R.n * R.n), -1, 1)) * 180) / PI : NaN;
      let acc = '';
      if (p.cloud) { const okN = cloud.filter(([x1, x2, k]) => ((p.W1 * x1 + p.W2 * x2 + p.B > 0) ? 1 : 0) === k).length; acc = stat(`${okN}/40`, 'titik tantangan benar', okN === 40 ? 'good' : ''); }
      r('out').innerHTML = stat(num(R.z, 3), 'z di titik uji', 'acc') + stat(p.act === 'linear' ? num(R.z, 3) : num(a, 4), `keluaran ${nm}(z)`) + stat(R.n > 1e-9 ? num(R.dist, 3, true) : '–', 'jarak garis–asal |b|/‖w‖', 'cyan') + stat(R.n > 1e-9 ? num(R.signed, 3, true) : '–', 'jarak bertanda z/‖w‖') + stat(R.n > 1e-9 ? num(ang, 1, true) + '°' : '–', 'sudut w terhadap garis') + acc;
    };
    const redraw = () => { plot.redraw(); update(); };
    const cv = r('bidang'); cv.style.touchAction = 'pan-y'; cv.style.cursor = 'crosshair';
    let drag = false;
    const moveTo = (e) => { if (!geo) return; const q = plot.pos(e), x = geo.sx.inv(q.x), y = geo.sy.inv(q.y); if (x < -3.3 || x > 3.3 || y < -3.3 || y > 3.3) return; st.px = clamp(round(x * 20) / 20, -3, 3); st.py = clamp(round(y * 20) / 20, -3, 3); redraw(); };
    cv.addEventListener('pointerdown', (e) => { drag = true; try { cv.setPointerCapture(e.pointerId); } catch (err) { /* abaikan */ } moveTo(e); });
    cv.addEventListener('pointermove', (e) => { if (drag) moveTo(e); });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((ev) => cv.addEventListener(ev, () => { drag = false; }));
    c('reset').addEventListener('click', () => { c('w1').value = 1; c('w2').value = 2; c('b').value = -2; c('c').value = 1; c('act').value = 'sigmoid'; c('cloud').checked = false; st.px = 2; st.py = 1; VAI.refreshControls(el); redraw(); });
    el.addEventListener('input', VAI.rafThrottle(redraw));
    el.addEventListener('change', redraw);
    redraw();
  });

  /* =====================================================================
     Lab 2 — Anatomi fully connected layer (3D, V3.imagePlane + kubus)
     ===================================================================== */
  /** data lab: default 3 → 4 tetap (R04 §7.2); ukuran lain dari NN.rng(seed): W baris demi baris, lalu x, lalu b */
  const fcData = (nin, nout, B, seed, bias) => {
    const isDef = nin === 3 && nout === 4 && seed === 4;
    let W, X, b;
    if (isDef) { W = DEF.W.map((r) => r.slice()); X = [DEF.x.slice(), [0, 1, 3]]; b = DEF.b.slice(); const g = NN.rng(104); for (let s = 2; s < B; s++) X.push(Array.from({ length: 3 }, () => round(4 * (g.uniform() - 0.5)))); X = X.slice(0, B); }
    else {
      const g = NN.rng(seed);
      W = Array.from({ length: nout }, () => Array.from({ length: nin }, () => round(4 * (g.uniform() - 0.5)) / 2));
      X = Array.from({ length: B }, () => Array.from({ length: nin }, () => round(4 * (g.uniform() - 0.5))));
      b = Array.from({ length: nout }, () => round(4 * (g.uniform() - 0.5)) / 2);
    }
    if (!bias) b = b.map(() => 0);
    return { W, X, b, Y: X.map((x) => fcForward(W, x, b)) };
  };
  const fcCount = (nin, nout, bias, B = 1) => ({ params: nin * nout + (bias ? nout : 0), mac: B * nin * nout });
  VAI.lab('lab-fc-anatomi', (el) => {
    const { c, r } = kit(el);
    const v = V3.create(el.querySelector('.v3-host'), { height: 400, grid: false, camera: [0.6, 1.0, 7.5], help: 'Seret: putar · Arahkan ke kubus y atau sel W: sorot' });
    const st = { seed: 4, row: 0, col: 0, sample: 0 };
    let D = null, G = null; // G: geometri scene
    const valCol = (val, vmax) => rgb(Plot.cmap('diverge', 0.5 + (0.5 * val) / (vmax || 1)));
    const params = () => ({ nin: +c('nin').value, nout: +c('nout').value, B: +c('batch').value, bias: c('bias').checked, mode: segVal(c('mode')) });
    const info = () => {
      const p = params(), s = clamp(st.sample, 0, p.B - 1), x = D.X[s];
      let h = '';
      if (p.mode === 'baris') {
        const i = clamp(st.row, 0, p.nout - 1); let run = 0;
        h += `<h4>Neuron ${i + 1}: y${sub(i + 1)} = W${sub(i + 1)},: · x + b${sub(i + 1)}</h4><table class="m04-terms"><tr><td>j</td><td class="r">W${sub(i + 1)}ⱼ</td><td class="r">× xⱼ</td><td class="r">= suku</td><td class="r">jumlah</td></tr>`;
        D.W[i].forEach((wv, j) => { const tm = wv * x[j]; run += tm; h += `<tr><td>${j + 1}</td><td class="r">${num(wv, 2)}</td><td class="r">${num(x[j], 2)}</td><td class="r">${num(tm, 2)}</td><td class="r">${num(run, 2)}</td></tr>`; });
        h += `<tr><td colspan="3">+ b${sub(i + 1)}</td><td class="r">${num(D.b[i], 2)}</td><td class="r">${num(run + D.b[i], 2)}</td></tr><tr class="tot"><td colspan="4">y${sub(i + 1)}</td><td class="r">${num(D.Y[s][i], 2)}</td></tr></table>`;
        h += `<div class="m04-chips" data-k="row">${D.W.map((_, k) => `<button type="button" data-i="${k}" class="${k === i ? 'on' : ''}">y${sub(k + 1)}</button>`).join('')}</div>`;
      } else {
        const j = clamp(st.col, 0, p.nin - 1);
        h += `<h4>Fitur x${sub(j + 1)} = ${num(x[j], 2)}: kolom W:,${sub(j + 1)}</h4><table class="m04-terms"><tr><td>neuron</td><td class="r">W_r${sub(j + 1)}</td><td class="r">x${sub(j + 1)}·W_r${sub(j + 1)}</td></tr>`;
        D.W.forEach((row, k) => { h += `<tr><td>y${sub(k + 1)}</td><td class="r">${num(row[j], 2)}</td><td class="r">${num(x[j] * row[j], 2)}</td></tr>`; });
        const zero = D.W.every((row) => row[j] === 0);
        h += `</table><p class="m04-note">${zero ? 'Kolom ini nol semua: fitur ini <b>diabaikan</b> layer.' : 'Kolom j = jejak satu fitur input ke semua neuron: y = Σⱼ xⱼ W:,ⱼ + b.'}</p><div class="m04-chips" data-k="col">${x.map((_, k) => `<button type="button" data-i="${k}" class="${k === j ? 'on' : ''}">x${sub(k + 1)}</button>`).join('')}</div>`;
      }
      if (p.B > 1) h += `<div class="m04-chips" data-k="sample">${D.X.map((_, k) => `<button type="button" data-i="${k}" class="${k === s ? 'on' : ''}">sampel ${k + 1}</button>`).join('')}</div>`;
      r('info').innerHTML = h;
    };
    r('info').addEventListener('click', (e) => { const b = e.target.closest('button[data-i]'); if (!b) return; const k = b.parentElement.dataset.k, i = +b.dataset.i; if (k === 'row') st.row = i; else if (k === 'col') st.col = i; else st.sample = i; highlight(); });
    const readout = () => { const p = params(), n = fcCount(p.nin, p.nout, p.bias, p.B); r('out').innerHTML = stat(p.B > 1 ? `X (${p.B}, ${p.nin}) · W (${p.nout}, ${p.nin}) → Y (${p.B}, ${p.nout})` : `x (${p.nin},) · W (${p.nout}, ${p.nin}) → y (${p.nout},)`, 'shape', '') + stat(num(n.params), `parameter = ${p.nin}·${p.nout}${p.bias ? ' + ' + p.nout : ''}`, 'acc') + stat(num(n.mac), `MAC = ${p.B}·${p.nin}·${p.nout}`, 'cyan') + stat(num(2 * n.mac), 'FLOP ≈ 2·MAC') + stat(num(4 * n.params), 'byte fp32 = 4·parameter'); };
    // tekstur W digambar sendiri (angka di sel + sorotan baris/kolom)
    const paintW = () => {
      if (!G) return; const p = params(), cp = G.cp, cvx = G.canvas.getContext('2d'), T = Plot.theme();
      cvx.clearRect(0, 0, G.canvas.width, G.canvas.height);
      for (let i = 0; i < p.nout; i++) for (let j = 0; j < p.nin; j++) {
        const val = D.W[i][j], on = p.mode === 'baris' ? i === st.row : j === st.col;
        cvx.fillStyle = valCol(val, 1); cvx.globalAlpha = on ? 1 : 0.42; cvx.fillRect(j * cp, i * cp, cp, cp); cvx.globalAlpha = 1;
        cvx.strokeStyle = T.dark ? '#0b0d12' : '#ffffff'; cvx.lineWidth = 2; cvx.strokeRect(j * cp + 1, i * cp + 1, cp - 2, cp - 2);
        if (cp >= 30) { cvx.fillStyle = '#111'; cvx.font = `700 ${round(cp * 0.3)}px ${T.mono}`; cvx.textAlign = 'center'; cvx.textBaseline = 'middle'; cvx.fillText(num(val, 1), j * cp + cp / 2, i * cp + cp / 2 + 1); }
      }
      cvx.strokeStyle = T.accent; cvx.lineWidth = max(3, cp * 0.08);
      if (p.mode === 'baris') cvx.strokeRect(2, st.row * cp + 2, p.nin * cp - 4, cp - 4); else cvx.strokeRect(st.col * cp + 2, 2, cp - 4, p.nout * cp - 4);
      if (G.plane) G.plane.material.map.needsUpdate = true;
    };
    const highlight = () => {
      const p = params(); st.row = clamp(st.row, 0, p.nout - 1); st.col = clamp(st.col, 0, p.nin - 1); st.sample = clamp(st.sample, 0, p.B - 1);
      paintW(); info();
      if (!v || !G) return;
      const THREE = v.THREE; while (G.hl.children.length) { const o = G.hl.children.pop(); if (o.geometry) o.geometry.dispose(); }
      const add = (a, b) => v.line([a, b], { color: '--accent', opacity: 0.85, parent: G.hl });
      if (p.mode === 'baris') {
        for (let j = 0; j < p.nin; j++) add(G.xPos(st.sample, j), G.cell(st.row, j));
        const box = (pos) => { const m = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(G.s * 1.02, G.s * 1.02, G.s * 1.02)), new THREE.LineBasicMaterial({ color: new THREE.Color(VAI.css('--accent')) })); m.position.set(...pos); G.hl.add(m); };
        box(G.bPos(st.row)); box(G.yPos(st.sample, st.row));
      } else {
        for (let i = 0; i < p.nout; i++) { add(G.xPos(st.sample, st.col), G.cell(i, st.col)); add(G.cell(i, st.col), G.yPos(st.sample, i)); }
      }
    };
    const build = () => {
      const p = params(); D = fcData(p.nin, p.nout, p.B, st.seed, p.bias); readout();
      const s = min(0.55, 3.4 / max(p.nin, p.nout)), cube = s * 0.8, cp = max(p.nin, p.nout) <= 6 ? 72 : 44;
      const canvas = document.createElement('canvas'); canvas.width = p.nin * cp; canvas.height = p.nout * cp;
      const xX = -(p.nin * s) / 2 - 0.75, bX = (p.nin * s) / 2 + 0.75, yX = bX + s + 0.55, dx = s * 1.05;
      const rowY = (i) => ((p.nout - 1) / 2 - i) * s, colX = (j) => -(p.nin * s) / 2 + (j + 0.5) * s, xY = (j) => ((p.nin - 1) / 2 - j) * s;
      G = { s, cp, canvas, plane: null, hl: null, cell: (i, j) => [colX(j), rowY(i), 0.02], xPos: (b, j) => [xX - (p.B - 1 - b) * dx, xY(j), 0], bPos: (i) => [bX, rowY(i), 0], yPos: (b, i) => [yX + b * dx, rowY(i), 0] };
      if (!v) { paintW(); info(); return; }
      v.clear(); G.hl = v.group();
      const vmx = max(1, ...D.X.flat().map(abs)), vmy = max(1, ...D.Y.flat().map(abs)), vmb = max(1, ...D.b.map(abs));
      const showVals = max(p.nin, p.nout) <= 6 && p.B <= 2 && el.querySelector('.v3-host').clientWidth >= 480;
      paintW();
      G.plane = v.imagePlane(canvas, { w: p.nin * s, h: p.nout * s, pos: [0, 0, 0], smooth: true, border: '--line-2', tip: (id, obj, hit) => { if (!hit || !hit.uv) return ''; const j = min(p.nin - 1, floor(hit.uv.x * p.nin)), i = min(p.nout - 1, floor((1 - hit.uv.y) * p.nout)); if (params().mode === 'baris' ? i !== st.row : j !== st.col) { st.row = i; st.col = j; highlight(); } return `<b>W${sub(i + 1)},${sub(j + 1)} = ${num(D.W[i][j], 2)}</b>baris ${i + 1} = neuron ${i + 1}; kolom ${j + 1} = fitur x${sub(j + 1)}`; } });
      for (let b = 0; b < p.B; b++) for (let j = 0; j < p.nin; j++) { const val = D.X[b][j]; v.box({ size: [cube, cube, cube], pos: G.xPos(b, j), color: valCol(val, vmx), opacity: 0.95, tip: `<b>x${sub(j + 1)} = ${num(val, 2)}</b>${p.B > 1 ? 'sampel ' + (b + 1) + ' · ' : ''}fitur input ${j + 1}`, onHover: () => { if (params().mode === 'kolom' && (st.col !== j || st.sample !== b)) { st.col = j; st.sample = b; highlight(); } }, onClick: () => { segSet(c('mode'), 'kolom'); st.col = j; st.sample = b; highlight(); } }); if (showVals) v.label(num(val, 1), [G.xPos(b, j)[0], G.xPos(b, j)[1], cube / 2 + 0.02], { cls: 'small' }); }
      for (let i = 0; i < p.nout; i++) {
        const bv = D.b[i]; v.box({ size: [cube, cube, cube], pos: G.bPos(i), color: valCol(bv, vmb), opacity: p.bias ? 0.95 : 0.25, tip: `<b>b${sub(i + 1)} = ${num(bv, 2)}</b>${p.bias ? 'bias neuron ' + (i + 1) : 'bias dimatikan'}` }); if (showVals && p.bias) v.label(num(bv, 1), [G.bPos(i)[0], G.bPos(i)[1], cube / 2 + 0.02], { cls: 'small' });
        for (let b = 0; b < p.B; b++) { const yv = D.Y[b][i]; v.box({ size: [cube, cube, cube], pos: G.yPos(b, i), color: valCol(yv, vmy), opacity: 0.95, tip: `<b>y${sub(i + 1)} = ${num(yv, 2)}</b>${p.B > 1 ? 'sampel ' + (b + 1) + ' · ' : ''}= baris ${i + 1} · x + b${sub(i + 1)}`, onHover: () => { if (params().mode === 'baris' && (st.row !== i || st.sample !== b)) { st.row = i; st.sample = b; highlight(); } }, onClick: () => { segSet(c('mode'), 'baris'); st.row = i; st.sample = b; highlight(); } }); if (showVals) v.label(num(yv, 1), [G.yPos(b, i)[0], G.yPos(b, i)[1], cube / 2 + 0.02], { cls: 'small' }); }
      }
      const topR = (p.nout * s) / 2 + 0.34, topX = (p.nin * s) / 2 + 0.34, midX = xX - ((p.B - 1) * dx) / 2, midY = yX + ((p.B - 1) * dx) / 2;
      v.label(p.B > 1 ? `X (${p.B}, ${p.nin})` : `x (${p.nin},)`, [midX, topX, 0], { cls: 'small' });
      v.label(`W (${p.nout}, ${p.nin})`, [0, topR, 0], { cls: 'small' });
      v.label(`b (${p.nout},)`, [bX, -topR, 0], { cls: 'small' });
      v.label(p.B > 1 ? `Y (${p.B}, ${p.nout})` : `y (${p.nout},)`, [midY, -topR, 0], { cls: 'small' });
      v.label('+', [(bX + (p.nin * s) / 2) / 2 + 0.05, 0, 0], { cls: 'plain' });
      v.label('=', [(bX + yX - p.B * 0) / 2 + 0.02, 0, 0], { cls: 'plain' });
      v.label('→', [(xX + 0.15 - (p.nin * s) / 2) / 2 - 0.05, -0.05, 0], { cls: 'plain' });
      v.fit(null, 1.3, [0.16, 0.2, 1]);
      highlight();
    };
    el.addEventListener('input', (e) => { if (e.target.matches('input[type=range]')) build(); });
    el.addEventListener('change', (e) => { if (e.target === c('bias')) build(); else if (e.target.closest && e.target.closest('[data-c=mode]')) highlight(); });
    c('acak').addEventListener('click', () => { st.seed += 1; build(); });
    window.addEventListener('vai:theme', () => { if (G) { build(); } });
    build();
  });

  /* =====================================================================
     Lab 3 — Ruang yang dilipat (3D): 2 → 3 (ReLU) → 1, bobot dirancang tangan (R04 §3b, §7.3)
     ===================================================================== */
  const FOLD = { W1: [[0, 1], [-0.866025, -0.5], [0.866025, -0.5]], b1: [-0.36, -0.36, -0.36], W2: [1, 1, 1], b2: -0.02 };
  const foldAct = { relu: (z) => max(0, z), leaky: (z) => (z > 0 ? z : 0.1 * z), linear: (z) => z };
  const foldS1 = (x1, x2) => FOLD.W1.map((w, k) => w[0] * x1 + w[1] * x2 + FOLD.b1[k]);
  const foldOut = (x1, x2, act = 'relu') => { const s1 = foldS1(x1, x2), s2 = s1.map(foldAct[act]); return { s1, s2, out: s2.reduce((a, v, k) => a + FOLD.W2[k] * v, FOLD.b2) }; };
  const foldData = () => { const g = NN.rng(11), P = []; for (let i = 0; i < 300; i++) { const u1 = g.uniform(), u2 = g.uniform(), disk = i < 150, rr = disk ? 0.35 * u1 : 0.8 + 0.2 * u1, th = 2 * PI * u2; P.push([rr * Math.cos(th), rr * Math.sin(th), disk ? 0 : 1]); } return P; };
  const foldAcc = (P, act) => P.filter(([x1, x2, k]) => ((foldOut(x1, x2, act).out > 0) ? 1 : 0) === k).length / P.length;
  VAI.lab('lab-ruang-dilipat', (el) => {
    const { c, r } = kit(el), P = foldData(), SC = 1.25, acc = { relu: foldAcc(P, 'relu'), leaky: foldAcc(P, 'leaky'), linear: foldAcc(P, 'linear') };
    const v = V3.create(el.querySelector('.v3-host'), { height: 420, grid: false, camera: [3.2, 2.4, 3.4], help: 'Seret: putar · Arahkan ke titik: S₁, S₂, out' });
    let hover = -1;
    const posAt = (x1, x2, t, act) => { const s1 = foldS1(x1, x2); let h; if (t <= 1) h = [(1 - t) * x1 + t * s1[0], (1 - t) * x2 + t * s1[1], t * s1[2]]; else { const a = t - 1, f = foldAct[act]; h = s1.map((z) => (1 - a) * z + a * f(z)); } return h; };
    const to3 = (h) => [SC * h[0], SC * h[2], -SC * h[1]]; // (h1, h2, h3) → (X, Y, Z) = (h1, h3, −h2): rotasi sejati
    const inset = Plot.mount(r('input'), ({ ctx, w, h, theme }) => {
      const side = min(w - 16, h - 104), a = { x0: (w - side) / 2, y0: 22, w: side, h: side }; a.x1 = a.x0 + side; a.y1 = a.y0 + side;
      const sx = Plot.scale(-1.25, 1.25, a.x0, a.x1), sy = Plot.scale(-1.25, 1.25, a.y1, a.y0);
      ctx.fillStyle = theme.panel2; ctx.fillRect(a.x0, a.y0, a.w, a.h);
      // segitiga (ketiga neuron mati)
      const V = [[0, -0.72], [-0.623538, 0.36], [0.623538, 0.36]]; // segitiga 000: titik potong garis-garis w_k·x = 0,36
      ctx.fillStyle = theme.dark ? 'rgba(62,199,233,.12)' : 'rgba(11,132,165,.10)'; ctx.beginPath(); V.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y)))); ctx.closePath(); ctx.fill();
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      FOLD.W1.forEach((wk) => { const d = [-wk[1], wk[0]], p0 = [0.36 * wk[0], 0.36 * wk[1]]; ctx.strokeStyle = theme.violet; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(sx(p0[0] - 2 * d[0]), sy(p0[1] - 2 * d[1])); ctx.lineTo(sx(p0[0] + 2 * d[0]), sy(p0[1] + 2 * d[1])); ctx.stroke(); });
      P.forEach(([x1, x2, k], i) => Plot.dot(ctx, sx(x1), sy(x2), i === hover ? 5 : 2.4, k ? theme.orange : theme.cyan, i === hover ? theme.ink : null));
      ctx.restore();
      Plot.text(ctx, 'bidang input asli · 3 garis lipatan', a.x0, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      Plot.text(ctx, '000', sx(0), sy(0.02), { theme, size: 11, weight: 700, color: theme.ink, align: 'center', mono: true });
      [[0, 1.05, '100'], [-0.95, -0.52, '010'], [0.95, -0.52, '001'], [-0.86, 0.6, '110'], [0.86, 0.6, '101'], [0, -1.05, '011']].forEach(([x, y, s]) => Plot.text(ctx, s, sx(x), sy(y) + 4, { theme, size: 10.5, weight: 650, color: theme.muted, align: 'center', mono: true }));
      // strip: out(t) = W2·h(t) + b2 untuk setiap titik pada t sekarang
      const t = +c('t').value, act = segVal(c('act')), y0 = a.y1 + 24, x0 = 10, x1 = w - 10, os = P.map(([x1p, x2p]) => posAt(x1p, x2p, t, act).reduce((q, v) => q + v, FOLD.b2)), lo = min(-1.2, ...os), hi = max(0.7, ...os), ox = Plot.scale(lo, hi, x0, x1);
      Plot.text(ctx, 'out = h₁+h₂+h₃ − 0,02 pada t = ' + num(t, 2, true), x0, y0 - 6, { theme, size: 11, weight: 650, color: theme.ink2 });
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(x0, y0 + 22); ctx.lineTo(x1, y0 + 22); ctx.stroke();
      ctx.strokeStyle = theme.accent; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(ox(0), y0 + 4); ctx.lineTo(ox(0), y0 + 40); ctx.stroke(); ctx.lineWidth = 1;
      os.forEach((o, i) => Plot.dot(ctx, ox(o), y0 + (P[i][2] ? 15 : 29), i === hover ? 4.5 : 2.2, P[i][2] ? theme.orange : theme.cyan, i === hover ? theme.ink : null));
      Plot.text(ctx, num(lo, 1), x0, y0 + 54, { theme, size: 10, mono: true }); Plot.text(ctx, num(hi, 1), x1, y0 + 54, { theme, size: 10, mono: true, align: 'right' }); Plot.text(ctx, '0 (batas kelas)', ox(0), y0 + 54, { theme, size: 10, mono: true, align: 'center', color: theme.accent });
    }, { height: 320 });
    const stageText = (t, act) => t < 0.005 ? 'Bidang input di h₃ = 0. Belum ada layer yang bekerja.' : t < 1 ? 'Linear W₁x + b₁ sedang memindahkan bidang ke ruang 3D: lembar dimiringkan dan digeser, tetap datar, garis grid tetap lurus.' : t < 1.005 ? `Sesudah Linear: lembar datar di bidang h₁ + h₂ + h₃ = −1,08 (baris W₁ berjumlah nol, b₁ = −0,36 di tiap neuron).` : act === 'linear' ? 'Tanpa aktivasi: tidak ada lipatan. Lembar tetap di bidang h₁+h₂+h₃ = −1,08, sejajar bidang keputusan h₁+h₂+h₃ = 0,02, jadi semua titik berada di satu sisinya.' : act === 'leaky' ? 'Leaky 0,1: komponen negatif dikali 0,1. Lembar tertekuk tetapi tidak dipipihkan.' : t < 1.995 ? 'ReLU sedang melipat: setiap komponen negatif menyusut ke 0, lembar ditekuk ke sisi-sisi orthant positif.' : 'Sesudah ReLU: semua titik cakram bertumpuk di (0, 0, 0); titik cincin berada di sisi-sisi orthant. Bidang h₁+h₂+h₃ = 0,02 memisahkan keduanya.';
    const readout = (t, act) => {
      const disk0 = act === 'relu' && t >= 2 ? P.filter(([x1, x2, k]) => !k && foldOut(x1, x2).s2.every((z) => z === 0)).length : null;
      const ringOn = P.filter(([x1, x2, k]) => k && foldS1(x1, x2).some((z) => z > 0)).length;
      r('out').innerHTML = stat(num(t, 2, true), t < 1 ? 'tahap: Linear W₁' : 'tahap: aktivasi', 'acc') + stat(disk0 == null ? '–' : `${disk0}/150`, 'cakram terlipat ke (0,0,0)') + stat(`${ringOn}/150`, 'cincin dengan ≥ 1 neuron aktif', 'cyan') + stat(num(100 * acc[act], 1) + '%', `akurasi out > 0 (${act === 'relu' ? 'ReLU' : act === 'leaky' ? 'Leaky 0,1' : 'tanpa aktivasi'}; W₂, b₂ tetap)`, acc[act] === 1 ? 'good' : 'bad');
      r('titik').innerHTML = `<h4>${t < 1 ? 'Langkah 1: Linear' : 'Langkah 2: aktivasi'}</h4><p class="mb0">${stageText(t, act)}</p>${hover >= 0 ? pointInfo(hover, act) : '<p class="m04-note">Arahkan kursor ke titik di 3D untuk melihat S₁, S₂, dan out-nya; titiknya ikut disorot di bidang input.</p>'}`;
    };
    const pointInfo = (i, act) => { const [x1, x2, k] = P[i], o = foldOut(x1, x2, act), f = (a) => `(${a.map((z) => num(z, 3)).join('; ')})`; return `<dl class="m04-kv"><dt>x</dt><dd>(${num(x1, 3)}; ${num(x2, 3)}) · ${k ? 'cincin' : 'cakram'}</dd><dt>S₁</dt><dd>${f(o.s1)}</dd><dt>S₂</dt><dd>${f(o.s2)}</dd><dt>out</dt><dd>${num(o.out, 4)} → kelas ${o.out > 0 ? 1 : 0}</dd></dl>`; };
    if (!v) { readout(+c('t').value, segVal(c('act'))); return; }
    const THREE = v.THREE;
    // sumbu dan sisi orthant
    const L = 1.25 * SC;
    [[[1, 0, 0], 'h₁'], [[0, 1, 0], 'h₂'], [[0, 0, 1], 'h₃']].forEach(([e, nm]) => { const tip = to3(e.map((q) => q * 1.25)); v.arrow([0, 0, 0], tip, { color: '--ink-2', head: 0.12, headW: 0.06 }); v.line([[0, 0, 0], to3(e.map((q) => -q * 1.1))], { color: '--line-2', opacity: 0.8 }); v.label(nm, to3(e.map((q) => q * 1.36)), { cls: 'plain small' }); });
    const faceMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(VAI.css('--violet')), transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false });
    [[0, 1], [0, 2], [1, 2]].forEach(([p, q]) => { const g = new THREE.BufferGeometry(), A = [0, 0, 0], B = [0, 0, 0], C = [0, 0, 0]; B[p] = 1.25; C[q] = 1.25; const Dd = [0, 0, 0]; Dd[p] = 1.25; Dd[q] = 1.25; const pts = [A, B, Dd, A, Dd, C].map((hh) => to3(hh)).flat(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts), 3)); v.root.add(new THREE.Mesh(g, faceMat)); });
    // bidang keputusan h1 + h2 + h3 = 0,02 (cakram di bidang itu)
    const nrm = new THREE.Vector3(...to3([1, 1, 1])).normalize(), planeG = new THREE.Group(); v.root.add(planeG);
    const disc = new THREE.Mesh(new THREE.CircleGeometry(0.42 * SC, 64), new THREE.MeshBasicMaterial({ color: new THREE.Color(VAI.css('--accent')), transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }));
    const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 64 }, (_, k) => new THREE.Vector3(0.42 * SC * Math.cos((2 * PI * k) / 64), 0.42 * SC * Math.sin((2 * PI * k) / 64), 0))), new THREE.LineBasicMaterial({ color: new THREE.Color(VAI.css('--accent')) }));
    planeG.add(disc, ring); planeG.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), nrm); planeG.position.copy(nrm.clone().multiplyScalar((0.02 / sqrt(3)) * SC));
    const planeLab = v.label('bidang h₁+h₂+h₃ = 0,02', to3([0.36, -0.12, -0.2]), { cls: 'small' });
    // grid bidang input (18 garis × 60 sampel)
    const vals = Array.from({ length: 9 }, (_, k) => -1.2 + 0.3 * k), lines = [];
    vals.forEach((cc) => { [0, 1].forEach((ax) => { const pts = Array.from({ length: 60 }, (_, k) => { const s = -1.2 + (2.4 * k) / 59; return ax ? [cc, s] : [s, cc]; }); lines.push({ pts, obj: v.line(pts.map(() => [0, 0, 0]), { color: '--muted', opacity: 0.45 }) }); }); });
    // titik data (InstancedMesh; tip dihitung saat disorot)
    const items = P.map(([x1, x2, k], i) => ({ pos: [0, 0, 0], color: k ? '--orange' : '--cyan', get tip() { if (hover !== i) { hover = i; inset.redraw(); readout(+c('t').value, segVal(c('act'))); } const o = foldOut(x1, x2, segVal(c('act'))); return `<b>${k ? 'cincin' : 'cakram'} #${i}</b>S₁ = (${o.s1.map((z) => num(z, 2)).join('; ')})<br>S₂ = (${o.s2.map((z) => num(z, 2)).join('; ')})<br>out = ${num(o.out, 3)} → kelas ${o.out > 0 ? 1 : 0}`; } }));
    const sp = v.spheres(items, { r: 0.024 * SC });
    const m4 = new THREE.Matrix4(), qI = new THREE.Quaternion(), sc3 = new THREE.Vector3(0.024 * SC, 0.024 * SC, 0.024 * SC), p3 = new THREE.Vector3();
    let curT = -1, curAct = '', camGoal = null, HOME = null;
    const diskLab = v.label('150 titik cakram di (0, 0, 0)', [0.05, -0.16, 0.05], { cls: 'small' });
    const FT = new THREE.Vector3(...to3([0.2, 0.2, 0.2])), FOLDVIEW = { target: FT, pos: FT.clone().add(new THREE.Vector3(0.82, 0.38, 0.6).normalize().multiplyScalar(2.1)) };
    v.onFrame((dt) => { if (!camGoal) return; const k = 1 - Math.pow(0.002, dt); v.camera.position.lerp(camGoal.pos, k); v.controls.target.lerp(camGoal.target, k); if (v.camera.position.distanceTo(camGoal.pos) < 0.01) camGoal = null; });
    const place = (t, act) => {
      const mesh = sp.mesh; mesh.frustumCulled = false;
      P.forEach(([x1, x2], i) => { p3.set(...to3(posAt(x1, x2, t, act))); m4.compose(p3, qI, sc3); mesh.setMatrixAt(i, m4); });
      mesh.instanceMatrix.needsUpdate = true;
      lines.forEach(({ pts, obj }) => { const arr = obj.geometry.attributes.position.array; pts.forEach(([x1, x2], k) => { const q = to3(posAt(x1, x2, t, act)); arr[3 * k] = q[0]; arr[3 * k + 1] = q[1]; arr[3 * k + 2] = q[2]; }); obj.geometry.attributes.position.needsUpdate = true; obj.geometry.computeBoundingSphere(); obj.visible = c('grid').checked; });
      const showPlane = c('plane').checked && t >= 1.995 && act !== 'leaky'; planeG.visible = showPlane; planeLab.visible = showPlane; planeLab.el.style.display = showPlane ? '' : 'none';
      faceMat.opacity = 0.09 * clamp(t - 0.6, 0, 1); diskLab.el.style.display = act === 'relu' && t >= 1.99 ? '' : 'none'; diskLab.visible = act === 'relu' && t >= 1.99;
      if ((t >= 1.5) !== (curT >= 1.5) && curT >= 0) camGoal = t >= 1.5 ? FOLDVIEW : HOME; curT = t; curAct = act; readout(t, act); inset.redraw();
    };
    let playing = false, from = 0;
    v.onFrame((dt) => { if (!playing) return; const t = min(2, +c('t').value + dt * 0.5); c('t').value = t.toFixed(2); VAI.refreshControls(el); if (t >= 2) { playing = false; c('play').textContent = 'Putar 0 → 2'; } place(t, segVal(c('act'))); });
    c('play').addEventListener('click', () => { if (playing) { playing = false; c('play').textContent = 'Putar 0 → 2'; return; } if (+c('t').value >= 2) c('t').value = 0; from = +c('t').value; playing = true; c('play').textContent = 'Jeda'; });
    c('end').addEventListener('click', () => { playing = false; c('play').textContent = 'Putar 0 → 2'; c('t').value = 2; VAI.refreshControls(el); place(2, segVal(c('act'))); });
    el.addEventListener('input', (e) => { if (e.target === c('t')) { playing = false; c('play').textContent = 'Putar 0 → 2'; place(+c('t').value, segVal(c('act'))); } });
    el.addEventListener('change', () => place(+c('t').value, segVal(c('act'))));
    v.renderer.domElement.addEventListener('pointerleave', () => { if (hover >= 0) { hover = -1; inset.redraw(); readout(curT, curAct); } });
    place(0, 'relu');
    v.fit(null, 0.95, [0.75, 0.62, 0.85]); HOME = { pos: v.camera.position.clone(), target: v.controls.target.clone() };
  });

  /* =====================================================================
     Lab 4 — MLP Playground (training live, NN.mlp + Adam, full batch 200 titik)
     ===================================================================== */
  const PG_PRESET = { xor: { layers: 1, width: 8, act: 'tanh', lr: 0.03 }, lingkaran: { layers: 1, width: 8, act: 'relu', lr: 0.03 }, spiral: { layers: 2, width: 16, act: 'relu', lr: 0.01 } };
  /** dataset diadaptasi dari tensorflow/playground src/dataset.ts (Apache-2.0), koordinat dibagi 5 (R04 §7.4) */
  const pgData = (name) => {
    const X = new Float32Array(400), y = new Int32Array(200), U = (g, a, b) => a + (b - a) * g.uniform();
    if (name === 'xor') { const g = NN.rng(7); for (let i = 0; i < 200; i++) { let a = U(g, -5, 5); a += a > 0 ? 0.3 : -0.3; let b = U(g, -5, 5); b += b > 0 ? 0.3 : -0.3; X[2 * i] = a / 5; X[2 * i + 1] = b / 5; y[i] = a * b >= 0 ? 1 : 0; } }
    else if (name === 'lingkaran') { const g = NN.rng(8); let i = 0; [[1, 0, 2.5], [0, 3.5, 5]].forEach(([lab, r0, r1]) => { for (let k = 0; k < 100; k++, i++) { const rr = U(g, r0, r1), an = U(g, 0, 2 * PI); X[2 * i] = (rr * Math.sin(an)) / 5; X[2 * i + 1] = (rr * Math.cos(an)) / 5; y[i] = lab; } }); }
    else { let i = 0; [[0, 1], [PI, 0]].forEach(([dt, lab]) => { for (let k = 1; k <= 100; k++, i++) { const rr = (k / 100) * 5, t = 1.75 * (k / 100) * 2 * PI + dt; X[2 * i] = (rr * Math.sin(t)) / 5; X[2 * i + 1] = (rr * Math.cos(t)) / 5; y[i] = lab; } }); }
    return { X, y, n: 200 };
  };
  const pgNet = (layers, width, act, seed) => NN.mlp([2, ...Array(layers).fill(width), 2], { act, out: 'linear', seed, init: 'he' });
  const pgStep = (net, D, lr) => { net.zero(); const Y = net.forward(D.X, D.n), l = NN.xent(Y, D.y, 2); net.backward(l.grad); net.adam({ lr }); return l; };
  VAI.lab('lab-mlp-playground', (el) => {
    const { c, r } = kit(el), GR = 64, grid = new Float32Array(2 * GR * GR);
    for (let j = 0; j < GR; j++) for (let i = 0; i < GR; i++) { grid[2 * (j * GR + i)] = -1.35 + ((i + 0.5) / GR) * 2.7; grid[2 * (j * GR + i) + 1] = 1.35 - ((j + 0.5) / GR) * 2.7; }
    let D, net, evalNet, cfg, step = 0, losses = [], accs = [], hit = null, running = false, visible = true, last = null, msStep = 0, probs = null, hid = [];
    const MAXSTEP = 3000;
    const settings = () => ({ data: segVal(c('data')), layers: +segVal(c('layers')), width: +c('width').value, act: c('act').value, lr: +c('lr').value, seed: +c('seed').value });
    const evaluate = () => { evalNet.copyFrom(net); evalNet.eval(); const o = evalNet.forward(grid, GR * GR); probs = new Float32Array(GR * GR); for (let k = 0; k < GR * GR; k++) { const a = o[2 * k], b = o[2 * k + 1], m = max(a, b); const ea = exp(a - m), eb = exp(b - m); probs[k] = eb / (ea + eb); } hid = []; for (let l = 0; l < min(2, cfg.layers); l++) hid.push(evalNet.hidden(l).slice()); };
    const bPlot = Plot.mount(r('batas'), ({ ctx, w, h, theme }) => {
      if (!D) return; const side = min(w - 34, h - 30), a = { x0: round((w - side) / 2 + 12), y0: 8, w: side, h: side }; a.x1 = a.x0 + side; a.y1 = a.y0 + side;
      const lut = Plot.lut('diverge'), off = document.createElement('canvas'); off.width = off.height = GR; const g = off.getContext('2d'), im = g.createImageData(GR, GR);
      for (let k = 0; k < GR * GR; k++) { const col = lutColor(lut, probs ? probs[k] : 0.5); im.data[4 * k] = col[0]; im.data[4 * k + 1] = col[1]; im.data[4 * k + 2] = col[2]; im.data[4 * k + 3] = 255; }
      g.putImageData(im, 0, 0); ctx.save(); ctx.globalAlpha = theme.dark ? 0.62 : 0.55; ctx.imageSmoothingEnabled = true; ctx.drawImage(off, a.x0, a.y0, a.w, a.h); ctx.restore();
      const { sx, sy } = Plot.axes(ctx, a, { x: [-1.35, 1.35], y: [-1.35, 1.35], theme, xticks: [-1, 0, 1], yticks: [-1, 0, 1] });
      Plot.scatter(ctx, D.X, sx, sy, { n: D.n, r: 3, colors: (i) => (D.y[i] ? theme.red : theme.cyan), alpha: 1, clip: a });
      Plot.legend(ctx, [{ label: 'kelas 0', color: theme.cyan, mark: 'dot' }, { label: 'kelas 1', color: theme.red, mark: 'dot' }], a.x0 + 4, a.y0 + 14, theme);
    }, { height: 300 });
    const lPlot = Plot.mount(r('loss'), ({ ctx, w, h, theme }) => {
      const a = Plot.area(w, h, { l: 46, r: 40, t: 22, b: 34 }), n = losses.length, xr = [0, max(100, n)], lo = n ? max(1e-4, min(...losses)) : 0.01, hi = n ? max(...losses) : 1;
      const yr = [10 ** floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi * 1.05))];
      const { sx, sy } = Plot.axes(ctx, a, { x: xr, y: yr, ylog: true, theme, xlabel: 'langkah', xthin: true });
      if (n) { Plot.line(ctx, null, losses, sx, sy, { color: theme.accent, width: 2, clip: a }); const sa = Plot.scale(0, 1, a.y1, a.y0); Plot.line(ctx, null, accs, sx, sa, { color: theme.green, width: 1.6, dash: [5, 4], clip: a }); }
      [0, 0.5, 1].forEach((q) => { const y = a.y1 - q * a.h; Plot.text(ctx, num(100 * q) + '%', a.x1 + 5, y + 4, { theme, size: 10.5, mono: true, color: theme.green }); });
      Plot.legend(ctx, [{ label: 'loss', color: theme.accent }, { label: 'akurasi', color: theme.green, dash: [5, 4] }], a.x0 + 6, 14, theme);
    }, { height: 300 });
    const nPlot = Plot.mount(r('neuron'), ({ ctx, w, h, theme }) => {
      if (!hid.length) return; const gap = 6, minT = 30; let y = 4; const lut = Plot.lut('viridis'), off = document.createElement('canvas'); off.width = off.height = GR; const g = off.getContext('2d'), im = g.createImageData(GR, GR);
      let need = 4;
      hid.forEach((H, l) => {
        const wdt = cfg.width, nS = min(16, wdt), cols = clamp(floor((w - 70 + gap) / (minT + gap)), 4, nS), rows = Math.ceil(nS / cols), tile = min(54, floor((w - 70 - gap * (cols - 1)) / cols));
        Plot.text(ctx, `lapis ${l + 1}`, 4, y + 14, { theme, size: 11.5, weight: 650, color: theme.ink2 }); Plot.text(ctx, `${nS}${wdt > 16 ? '/' + wdt : ''} neuron`, 4, y + 29, { theme, size: 10.5, color: theme.muted });
        for (let q = 0; q < nS; q++) {
          let mn = Infinity, mx = -Infinity; for (let k = 0; k < GR * GR; k++) { const vv = H[k * wdt + q]; if (vv < mn) mn = vv; if (vv > mx) mx = vv; }
          const span = mx - mn || 1; for (let k = 0; k < GR * GR; k++) { const col = lutColor(lut, (H[k * wdt + q] - mn) / span); im.data[4 * k] = col[0]; im.data[4 * k + 1] = col[1]; im.data[4 * k + 2] = col[2]; im.data[4 * k + 3] = 255; }
          g.putImageData(im, 0, 0); const cx = 66 + (q % cols) * (tile + gap), cy = y + floor(q / cols) * (tile + gap);
          ctx.imageSmoothingEnabled = true; ctx.drawImage(off, cx, cy, tile, tile); ctx.strokeStyle = theme.line2; ctx.strokeRect(cx + 0.5, cy + 0.5, tile - 1, tile - 1); if (mx - mn < 1e-6) { ctx.fillStyle = theme.dark ? 'rgba(11,13,18,.7)' : 'rgba(255,255,255,.75)'; ctx.fillRect(cx + 1, cy + 1, tile - 2, tile - 2); Plot.text(ctx, cfg.act === 'relu' ? 'mati' : 'konstan', cx + tile / 2, cy + tile / 2 + 4, { theme, size: max(9, min(11, tile / 4)), weight: 650, color: theme.red, align: 'center' }); }
        }
        y += rows * (tile + gap) + 8; need = y;
      });
      if (abs(need - h) > 3) requestAnimationFrame(() => nPlot.setHeight(max(60, need)));
    }, { height: 120 });
    const read = () => {
      const tgt = cfg.data === 'spiral' ? 0.98 : 0.99;
      r('out').innerHTML = stat(num(step), 'langkah', 'acc') + stat(last ? num(last.loss, 4, true) : '–', 'loss (cross-entropy)') + stat(last ? num(100 * last.acc, 1, true) + '%' : '–', 'akurasi latih', 'cyan') + stat(hit ? num(hit) : '–', `langkah ke akurasi ≥ ${num(100 * tgt)}%`, hit ? 'good' : '') + stat(num(net.nParams), 'parameter') + stat(msStep ? num(msStep, 2, true) + ' ms' : '–', 'waktu per langkah (mesin ini)');
    };
    const redrawAll = () => { evaluate(); bPlot.redraw(); lPlot.redraw(); nPlot.redraw(); read(); };
    const reset = () => {
      running = false; c('run').textContent = 'Latih'; cfg = settings(); D = pgData(cfg.data); net = pgNet(cfg.layers, cfg.width, cfg.act, cfg.seed); evalNet = pgNet(cfg.layers, cfg.width, cfg.act, cfg.seed);
      step = 0; losses = []; accs = []; hit = null; last = null; msStep = 0; redrawAll();
    };
    const one = () => { const lr = +c('lr').value, t0 = performance.now(); const l = pgStep(net, D, lr); msStep = msStep ? 0.9 * msStep + 0.1 * (performance.now() - t0) : performance.now() - t0; step++; last = l; losses.push(l.loss); accs.push(l.acc); if (!hit && l.acc >= (cfg.data === 'spiral' ? 0.98 : 0.99)) hit = step; };
    const loop = () => {
      if (!running || !visible) return;
      const spf = clamp(floor(8 / max(0.05, msStep || 0.5)), 1, 20);
      for (let k = 0; k < spf && step < MAXSTEP; k++) one();
      redrawAll();
      if (step >= MAXSTEP) { running = false; c('run').textContent = `Selesai (${num(MAXSTEP)} langkah)`; return; }
      requestAnimationFrame(loop);
    };
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; if (visible && running) requestAnimationFrame(loop); }).observe(el);
    c('run').addEventListener('click', () => { if (step >= MAXSTEP) return; running = !running; c('run').textContent = running ? 'Jeda' : 'Lanjutkan'; if (running) requestAnimationFrame(loop); });
    c('step').addEventListener('click', () => { if (step >= MAXSTEP) return; running = false; c('run').textContent = step ? 'Lanjutkan' : 'Latih'; one(); redrawAll(); });
    c('reset').addEventListener('click', reset);
    el.addEventListener('change', (e) => {
      if (e.target === c('lr')) return; // learning rate boleh diganti di tengah training
      if (e.target.closest && e.target.closest('[data-c=data]')) { const p = PG_PRESET[segVal(c('data'))]; segSet(c('layers'), p.layers); c('width').value = p.width; c('act').value = p.act; c('lr').value = p.lr; }
      reset();
    });
    el.addEventListener('input', (e) => { if (e.target === c('seed')) reset(); });
    reset();
  });

  /* =====================================================================
     Lab 5 — Galeri aktivasi (2D): kurva + turunan, histogram pre-activation
     ===================================================================== */
  const SAT_TANH = 2.178272, SAT_SIG = 4.356544; // atanh(√0,95) dan 2·atanh(√0,95)
  const C_GELU = sqrt(2 / PI);
  const AKT = {
    sigmoid: (z) => { const s = sigm(z); return [s, s * (1 - s)]; },
    tanh: (z) => { const t = tanh(z); return [t, 1 - t * t]; },
    relu: (z) => [z > 0 ? z : 0, z > 0 ? 1 : 0],
    leaky: (z, al = 0.01) => [z > 0 ? z : al * z, z > 0 ? 1 : al],
    gelu: (z) => { const P = Phi(z); return [z * P, P + z * phi(z)]; },
    geluTanh: (z) => { const u = C_GELU * (z + 0.044715 * z * z * z), t = tanh(u); return [0.5 * z * (1 + t), 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * C_GELU * (1 + 3 * 0.044715 * z * z)]; },
    silu: (z) => { const s = sigm(z); return [z * s, s * (1 + z * (1 - s))]; },
  };
  const AKT_NAME = { sigmoid: 'sigmoid', tanh: 'tanh', relu: 'ReLU', leaky: 'Leaky ReLU', gelu: 'GELU', geluTanh: 'GELU tanh', silu: 'SiLU' };
  /** fraksi eksak N(μ, σ²): ReLU mati, sigmoid jenuh, tanh jenuh (R04 §7.5) */
  const fracExact = (mu, sg) => ({ dead: Phi(-mu / sg), sig: Phi((-SAT_SIG - mu) / sg) + 1 - Phi((SAT_SIG - mu) / sg), tanh: Phi((-SAT_TANH - mu) / sg) + 1 - Phi((SAT_TANH - mu) / sg) });
  VAI.lab('lab-aktivasi', (el) => {
    const { c, r } = kit(el), N = 5000, base = (() => { const g = NN.rng(3), a = new Float64Array(N); for (let i = 0; i < N; i++) a[i] = g.normal(); return a; })();
    const p = () => ({ fn: c('fn').value, al: +c('alpha').value, cmp: c('geluCmp').checked, z0: +c('z0').value, mu: +c('mu').value, sg: +c('sigma').value });
    const f = (name, z, al) => (name === 'leaky' ? AKT.leaky(z, al) : AKT[name](z));
    const kPlot = Plot.mount(r('kurva'), ({ ctx, w, h, theme }) => {
      const q = p(), a = Plot.area(w, h, { l: 40, r: 10, t: 26, b: 34 }), bounded = q.fn === 'sigmoid' || q.fn === 'tanh', yr = q.fn === 'sigmoid' ? [-0.15, 1.15] : q.fn === 'tanh' ? [-1.15, 1.15] : [-1.2, 3.2];
      const { sx, sy } = Plot.axes(ctx, a, { x: [-6, 6], y: yr, theme, xticks: [-6, -4, -2, 0, 2, 4, 6], xlabel: 'z' });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      const shade = (z0, z1, col) => { ctx.fillStyle = col; ctx.fillRect(sx(z0), a.y0, sx(z1) - sx(z0), a.h); };
      if (q.fn === 'relu') shade(-6, 0, theme.dark ? 'rgba(255,101,82,.12)' : 'rgba(200,50,31,.09)');
      if (q.fn === 'leaky') shade(-6, 0, theme.dark ? 'rgba(255,138,76,.08)' : 'rgba(184,80,15,.07)');
      if (q.fn === 'tanh') { shade(-6, -SAT_TANH, theme.dark ? 'rgba(246,196,69,.13)' : 'rgba(196,140,20,.12)'); shade(SAT_TANH, 6, theme.dark ? 'rgba(246,196,69,.13)' : 'rgba(196,140,20,.12)'); }
      if (q.fn === 'sigmoid') { shade(-6, -SAT_SIG, theme.dark ? 'rgba(246,196,69,.13)' : 'rgba(196,140,20,.12)'); shade(SAT_SIG, 6, theme.dark ? 'rgba(246,196,69,.13)' : 'rgba(196,140,20,.12)'); }
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.moveTo(sx(0), a.y0); ctx.lineTo(sx(0), a.y1); ctx.stroke();
      const zs = Array.from({ length: 601 }, (_, k) => -6 + k * 0.02), fv = zs.map((z) => f(q.fn, z, q.al));
      Plot.line(ctx, zs, fv.map((o) => o[0]), sx, sy, { color: theme.accent, width: 2.4 });
      Plot.line(ctx, zs, fv.map((o) => o[1]), sx, sy, { color: theme.cyan, width: 2, dash: [6, 4] });
      if (q.fn === 'gelu' && q.cmp) { Plot.line(ctx, zs, zs.map((z) => AKT.geluTanh(z)[0]), sx, sy, { color: theme.violet, width: 1.4 }); Plot.line(ctx, zs, zs.map((z) => 1000 * (AKT.gelu(z)[0] - AKT.geluTanh(z)[0])), sx, sy, { color: theme.yellow, width: 1.8 }); }
      const o0 = f(q.fn, q.z0, q.al); Plot.dot(ctx, sx(q.z0), sy(o0[0]), 4.5, theme.accent, theme.ink); Plot.dot(ctx, sx(q.z0), sy(o0[1]), 4, theme.cyan, theme.ink);
      ctx.restore();
      const items = [{ label: AKT_NAME[q.fn] + '(z)', color: theme.accent }, { label: 'turunan', color: theme.cyan, dash: [6, 4] }];
      if (q.fn === 'gelu' && q.cmp) items.push({ label: 'GELU tanh', color: theme.violet }, { label: 'selisih ×1000', color: theme.yellow });
      const rows = Plot.legendWrap(ctx, items, a.x0, 14, a.w, theme); if (rows > 1 && abs(h - (300 + 16 * (rows - 1))) > 2) requestAnimationFrame(() => kPlot.setHeight(300 + 16 * (rows - 1)));
      void bounded;
    }, { height: 300 });
    const hPlot = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      const q = p(), a = Plot.area(w, h, { l: 44, r: 10, t: 26, b: 34 }), bins = 60, lo = -6, hi = 6, bw = (hi - lo) / bins, cnt = new Float64Array(bins);
      for (let i = 0; i < N; i++) { const z = q.mu + q.sg * base[i]; if (z >= lo && z < hi) cnt[floor((z - lo) / bw)]++; }
      const dens = (z) => (N * bw * exp(-0.5 * ((z - q.mu) / q.sg) ** 2)) / (q.sg * sqrt(2 * PI)), ymax = max(...cnt, dens(clamp(q.mu, lo, hi))) * 1.12 || 1;
      const { sx, sy } = Plot.axes(ctx, a, { x: [lo, hi], y: [0, ymax], theme, xticks: [-6, -4, -2, 0, 2, 4, 6], xlabel: 'pre-activation z' });
      ctx.save(); ctx.beginPath(); ctx.rect(a.x0, a.y0, a.w, a.h); ctx.clip();
      ctx.fillStyle = theme.dark ? 'rgba(255,101,82,.13)' : 'rgba(200,50,31,.10)'; ctx.fillRect(sx(lo), a.y0, sx(0) - sx(lo), a.h);
      ctx.fillStyle = theme.dark ? 'rgba(246,196,69,.13)' : 'rgba(196,140,20,.13)'; ctx.fillRect(sx(lo), a.y0, sx(-SAT_TANH) - sx(lo), a.h); ctx.fillRect(sx(SAT_TANH), a.y0, sx(hi) - sx(SAT_TANH), a.h);
      for (let k = 0; k < bins; k++) { const z0 = lo + k * bw, x0 = sx(z0), x1 = sx(z0 + bw); ctx.fillStyle = theme.violet; ctx.globalAlpha = 0.75; ctx.fillRect(x0 + 0.5, sy(cnt[k]), max(1, x1 - x0 - 1), a.y1 - sy(cnt[k])); }
      ctx.globalAlpha = 1; const zs = Array.from({ length: 241 }, (_, k) => lo + k * 0.05); Plot.line(ctx, zs, zs.map(dens), sx, sy, { color: theme.ink, width: 1.6 });
      ctx.setLineDash([4, 4]); ctx.strokeStyle = theme.yellow; ctx.lineWidth = 1.4; [-SAT_SIG, SAT_SIG].forEach((z) => { ctx.beginPath(); ctx.moveTo(sx(z), a.y0); ctx.lineTo(sx(z), a.y1); ctx.stroke(); }); ctx.setLineDash([]);
      ctx.restore();
      Plot.legendWrap(ctx, [{ label: 'sampel', color: theme.violet, mark: 'box' }, { label: 'densitas eksak', color: theme.ink }], a.x0, 14, a.w, theme);
    }, { height: 300 });
    const update = () => {
      const q = p(); r('alpha-ctrl').style.display = q.fn === 'leaky' ? '' : 'none'; r('gelu-ctrl').style.display = q.fn === 'gelu' ? '' : 'none';
      kPlot.redraw(); hPlot.redraw();
      const o = f(q.fn, q.z0, q.al), ex = fracExact(q.mu, q.sg); let dE = 0, sE = 0, tE = 0;
      for (let i = 0; i < N; i++) { const z = q.mu + q.sg * base[i]; if (z < 0) dE++; if (abs(z) > SAT_SIG) sE++; if (abs(z) > SAT_TANH) tE++; }
      const fr = (x) => (x < 1e-4 && x > 0 ? num(100 * x, 4, true) : num(100 * x, 2, true)) + '%';
      r('out').innerHTML = stat(num(o[0], 6, true), `${AKT_NAME[q.fn]}(${num(q.z0, 2)})`, 'acc') + stat(num(o[1], 6, true), `turunan di z = ${num(q.z0, 2)}`, 'cyan') + stat(`${fr(ex.dead)} · ${fr(dE / N)}`, 'ReLU mati: eksak · sampel') + stat(`${fr(ex.sig)} · ${fr(sE / N)}`, 'sigmoid jenuh: eksak · sampel') + stat(`${fr(ex.tanh)} · ${fr(tE / N)}`, 'tanh jenuh: eksak · sampel');
    };
    el.addEventListener('input', VAI.rafThrottle(update)); el.addEventListener('change', update);
    update();
  });

  /* =====================================================================
     Lab 6 — Kalkulator parameter & MAC (2D)
     ===================================================================== */
  const BYTES = { fp32: 4, bf16: 2, fp16: 2, fp8: 1, int8: 1, int4: 0.5 };
  const KAL_PRESET = [
    [['c_fc (naik)', 768, 3072, 1, 1], ['mlp.c_proj (turun)', 3072, 768, 1, 1]],
    [['lm_head (= wte)', 768, 50257, 0, 1]],
    [['w1 (gate)', 64, 172, 0, 1], ['w3 (up)', 64, 172, 0, 1], ['w2 (down)', 172, 64, 0, 1]],
    [['gate_proj', 1024, 3072, 0, 28], ['up_proj', 1024, 3072, 0, 28], ['down_proj', 3072, 1024, 0, 28]],
    [['gate_proj', 5120, 17408, 0, 64], ['up_proj', 5120, 17408, 0, 64], ['down_proj', 17408, 5120, 0, 64]],
    [['lm_head', 5120, 248320, 0, 1]],
    [['gate_proj', 5120, 17408, 0, 1], ['up_proj', 5120, 17408, 0, 1], ['down_proj', 17408, 5120, 0, 1], ['lm_head', 5120, 248320, 0, 1]],
    [['layer', 3, 2, 1, 1]],
  ];
  /** p = n·(in·out + bias·out), MAC per token = n·in·out (R04 §7.6) */
  const kalTotals = (rows, T = 1) => { let p = 0, mac = 0; rows.forEach(([, i, o, b, n]) => { p += n * (i * o + (b ? o : 0)); mac += n * i * o; }); return { params: p, macTok: mac, macTot: mac * T, flop: 2 * mac * T, mem: Object.fromEntries(Object.entries(BYTES).map(([k, by]) => [k, (p * by) / 1e6])) }; };
  const bigName = (v) => (v >= 1e9 ? `≈ ${num(v / 1e9, 2)} miliar` : v >= 1e6 ? `≈ ${num(v / 1e6, 2)} juta` : '');
  VAI.lab('lab-kalkulator-layer', (el) => {
    const { c, r } = kit(el); let rows = KAL_PRESET[0].map((x) => x.slice());
    const tbl = r('tabel');
    const render = () => {
      tbl.innerHTML = `<thead><tr><th>layer</th><th>in</th><th>out</th><th title="bias">bias</th><th>×n</th><th>parameter</th><th></th></tr></thead><tbody>${rows.map(([nm, i, o, b, n], k) => `<tr data-k="${k}"><td><input type="text" value="${esc(nm)}" data-f="0" aria-label="nama layer ${k + 1}"></td><td><input type="number" min="1" step="1" value="${i}" data-f="1" aria-label="in layer ${k + 1}"></td><td><input type="number" min="1" step="1" value="${o}" data-f="2" aria-label="out layer ${k + 1}"></td><td><input type="checkbox" data-f="3" ${b ? 'checked' : ''} aria-label="bias layer ${k + 1}"></td><td><input type="number" min="1" step="1" value="${n}" data-f="4" class="n" aria-label="ulang layer ${k + 1}"></td><td class="num" data-p="${k}"></td><td><button type="button" data-del="${k}" aria-label="hapus baris ${k + 1}" title="hapus">×</button></td></tr>`).join('')}</tbody>`;
      compute();
    };
    const bars = Plot.mount(r('bars'), ({ ctx, w, h, theme }) => {
      const T = kalTotals(rows), dt = c('dtype').value, half = w < 560 ? w : (w - 20) / 2, rowH = 20, gap = 5;
      const nr = rows.length, h1 = 22 + nr * (rowH + gap), h2 = 22 + 6 * (rowH + gap), need = w < 560 ? h1 + h2 + 16 : max(h1, h2) + 6; if (abs(need - h) > 2) requestAnimationFrame(() => bars.setHeight(need));
      Plot.text(ctx, 'parameter per baris', 4, 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const per = rows.map(([nm, i, o, b, n]) => ({ label: nm.length > 14 ? nm.slice(0, 13) + '…' : nm, value: n * (i * o + (b ? o : 0)) }));
      Plot.hbars(ctx, { x0: 0, x1: half, y0: 22, y1: h1 }, per.map((q) => Object.assign(q, { color: theme.green })), { labelW: min(118, half * 0.36), rowH, gap, fmt: (v) => (v >= 1e9 ? num(v / 1e9, 2) + ' mlr' : v >= 1e6 ? num(v / 1e6, 2) + ' jt' : num(v)), theme });
      const ox = w < 560 ? 0 : half + 20, oy = w < 560 ? h1 + 16 : 0;
      Plot.text(ctx, 'memori bobot per dtype (MB = 10⁶ byte)', ox + 4, oy + 14, { theme, size: 12, weight: 650, color: theme.ink2 });
      const keys = Object.keys(BYTES); Plot.hbars(ctx, { x0: ox, x1: ox + half, y0: oy + 22, y1: oy + h2 }, keys.map((k) => ({ label: k, value: T.mem[k], color: k === dt ? theme.accent : theme.violet })), { labelW: 46, rowH, gap, highlight: keys.indexOf(dt), fmt: (v) => num(v, v < 1 ? 3 : 2, true) + ' MB', theme });
    }, { height: 200 });
    const compute = () => {
      const T = clamp(round(+c('T').value || 1), 1, 1e6), dt = c('dtype').value, R = kalTotals(rows, T);
      rows.forEach(([, i, o, b, n], k) => { const td = tbl.querySelector(`[data-p="${k}"]`); if (td) td.textContent = num(n * (i * o + (b ? o : 0))); });
      const unIdx = rows.findIndex(([nm]) => /lm_head|unembed/i.test(nm)), others = R.params - (unIdx >= 0 ? kalTotals([rows[unIdx]]).params : 0);
      const ratio = unIdx >= 0 && others > 0 ? stat(num(kalTotals([rows[unIdx]]).params / others, 2, true) + '×', 'unembedding ÷ baris lain', 'good') : '';
      r('out').innerHTML = stat(num(R.params), `parameter ${bigName(R.params)}`, 'acc') + stat(num(R.macTok), 'MAC per token') + stat(num(R.macTot), `MAC untuk T = ${num(T)} token`, 'cyan') + stat(num(R.flop), 'FLOP ≈ 2·MAC') + stat(num(R.mem[dt], R.mem[dt] < 1 ? 3 : 2, true) + ' MB', `memori ${dt}`) + stat(num(R.params - R.macTok), 'parameter − MAC/token = bias') + ratio;
      bars.redraw();
    };
    tbl.addEventListener('input', (e) => { const tr = e.target.closest('tr[data-k]'); if (!tr) return; const k = +tr.dataset.k, fi = +e.target.dataset.f; if (fi === 0) rows[k][0] = e.target.value; else if (fi === 3) rows[k][3] = e.target.checked ? 1 : 0; else { const vv = round(+e.target.value); if (vv >= 1 && vv <= 1e7) { rows[k][fi] = vv; e.target.style.borderColor = ''; } else e.target.style.borderColor = 'var(--red)'; } c('preset').value = c('preset').value; compute(); });
    tbl.addEventListener('change', (e) => { if (e.target.type === 'checkbox') { const k = +e.target.closest('tr').dataset.k; rows[k][3] = e.target.checked ? 1 : 0; compute(); } });
    tbl.addEventListener('click', (e) => { const b = e.target.closest('[data-del]'); if (!b) return; if (rows.length > 1) { rows.splice(+b.dataset.del, 1); render(); } else VAI.toast('Minimal satu baris'); });
    c('preset').addEventListener('change', () => { rows = KAL_PRESET[+c('preset').value].map((x) => x.slice()); render(); });
    c('add').addEventListener('click', () => { if (rows.length >= 10) { VAI.toast('Maksimal 10 baris'); return; } rows.push(['layer baru', 768, 768, 0, 1]); render(); });
    c('T').addEventListener('input', compute); c('dtype').addEventListener('change', compute);
    render();
  });

  /* =====================================================================
     Lab 7 — Inspektur layer pada bobot nyata (stories260K, LM)
     ===================================================================== */
  const INS = {"0":{"setuju":121,"neuron":[[1,1,1,[["i",50]],2.449,[[" it even h[i]",2.449],[" that was very un[i]",2.401],[" in a big un[i]",2.393],["tching un[i]",2.383],[" called Bat[i]",2.363],["y much b[i]",2.362],["s. The un[i]",2.357],["to a un[i]",2.354]],["i","–","q"],1.0901],[2,1,1,[["y",50]],1.768,[["vorite to[y]",1.768],["vorite to[y]",1.767],["ame to her to[y]",1.765],[" with other to[y]",1.765],[" get on her to[y]",1.765],[" playing with her to[y]",1.764],[" bowl of to[y]",1.761],["nd her. The to[y]",1.761]],["y","u","e"],0.6724],[3,1,1,[["ot",50]],2.696,[["ghed and h[ot]",2.696],[" it was too h[ot]",2.663],["re, but he b[ot]",2.611],["xed. He b[ot]",2.603],["ed to play with b[ot]",2.595],["arned and b[ot]",2.595],[" So, he b[ot]",2.581],["lp. They b[ot]",2.579]],["ot","ig","'"],0.9634],[9,1,1,[[" saw",50]],2.041,[[" something[ saw]",2.041],["ophie[ saw]",2.02],["luffy[ saw]",1.98],["e playing, he[ saw]",1.966],[" happy when he[ saw]",1.965],["luffy[ saw]",1.964],["side, he[ saw]",1.964],["orest, she[ saw]",1.959]],[" saw","<0xC3>","]"],1.1399],[10,1,1,[[" it",50]],1.886,[["nd and watch[ it]",1.886],["my's mom said[ it]",1.878],["bbit did[ it]",1.877],[" and turn[ it]",1.872],["ed to catch[ it]",1.872],["What is[ it]",1.864],["ed to catch[ it]",1.863],["o pubs[ it]",1.858]],[" it","or"," sa"],0.7734],[12,1,1,[[" b",50]],3.093,[[" a time, a little[ b]",3.093],[" One day, a little[ b]",3.087],[" One day, a little[ b]",3.087],[" One day, a little[ b]",3.087],[" One day, a little[ b]",3.087],[" One day, a little[ b]",3.087],[" One day, a little[ b]",3.087],[" One day, a little[ b]",3.087]],[" b","B"," B"],1.1853],[89,0,0.64,[[" in",32],[" do",18]],2.087,[[" a strong[ do]",2.087],["ved to play with her[ do]",1.928],["ved to play with her[ do]",1.928],["reaa lived[ in]",1.909],[" lonely[ do]",1.907],["peful[ do]",1.893],[" little brown[ do]",1.869],["htful[ do]",1.866]],[" do"," in"," o"],1.2306],[122,0,0.78,[["my",39],["y",8],[" mom",3]],2.202,[["ed to a friendl[y]",2.202],[", there was a mom[my]",2.159],[" had a yum[my]",2.144],["t a yum[my]",2.125],[" there was a tin[y]",2.105],["ge and friendl[y]",2.096],[" Tim saw a tin[y]",2.083],[", Lily's mom[my]",2.077]],["my"," mom","y"],0.9162],[149,0,1,[[" s",50]],3.358,[["se with many[ s]",3.358],["ed to find[ s]",3.332],["riangle was[ s]",3.33],[" loved to eat[ s]",3.318],[". It was very[ s]",3.316],[" a patient[ s]",3.304],[" She went on a[ s]",3.3],[" a big green[ s]",3.298]],[" s","S"," fri"],1.3206],[158,0,1,[["ar",50]],1.82,[[" She rebe[ar]",1.82],["d ordin[ar]",1.809],[" from the g[ar]",1.805],["y ordin[ar]",1.802],[" playing in the g[ar]",1.8],[" hat in the g[ar]",1.798],["round the g[ar]",1.798],[" his backy[ar]",1.798]],["ar"," do","or"],0.8795],[161,0,1,[[" very",50]],2.81,[["ouse. He was[ very]",2.81],["x. It was[ very]",2.781],["y. They were[ very]",2.768],[" He would run[ very]",2.76],[" named Tim. Tim was[ very]",2.757],["ted to run[ very]",2.752],[" mom. They were[ very]",2.743],["ady. He was[ very]",2.741]],[" very"," so","Y"],1.2016],[168,0,0.58,[[" Lily",29],[" Tim",20],[" Timmy",1]],2.293,[[" looked at[ Tim]",2.293],["y friend,\" said[ Lily]",2.278],[" that his dad saw[ Tim]",2.264],["\" she asked[ Lily]",2.261],["eacher saw[ Lily]",2.229],["ed it to am[ Lily]",2.205],[" me do?\"[ Lily]",2.203],["[ Tim]",2.195]],[" Lily"," Tim"," Timmy"],1.5729]],"stat":{"min":-0.6792,"max":0.6817,"mean":-0.00025,"std":0.1271,"kurt":4.2,"sv":[4.739,2.844,2.689,2.559,2.452],"svA":[1.485,1.44,1.421,1.371,1.357],"nrm":[0.452,0.899,2.512],"nrmA":[0.495,0.578,0.653],"hist":{"edges_min_max":[-0.6817,0.6817],"counts":[1,0,1,3,3,5,6,9,13,26,48,85,133,220,357,517,702,914,1192,1278,1244,1204,983,710,478,322,198,137,73,53,32,21,16,8,5,3,4,1,1,2]}}},"3":{"setuju":10,"neuron":[[1,1,1,[["\"",50]],7.377,[["ieces?[\"]",7.377],[" with the ball,[\"]",7.258],["eaves,[\"]",6.929],[", Wat-[\"]",6.704],[" snail,[\"]",6.669],["ickly,[\"]",6.644],[" and I win![\"]",6.576],[" the store?[\"]",6.569]],[" she"," her"," said"],2.0357],[51,1,1,[["ir",50]],2.999,[[" a tiny b[ir]",2.999],["dinary b[ir]",2.933],["om saw a big b[ir]",2.864],[". He saw a b[ir]",2.86],["fect b[ir]",2.842],[" big cute b[ir]",2.811],[" day, the little b[ir]",2.803],[" Lily met a b[ir]",2.796]],["X","ad","é"],0.8795],[63,1,1,[["ent",50]],2.531,[[" One day, she w[ent]",2.531],[" One day, Lily w[ent]",2.525],[" One day, Lily w[ent]",2.518],[" One day, she w[ent]",2.506],[" One day, she w[ent]",2.499],[" One day, she w[ent]",2.495],[" One day, she w[ent]",2.483],[" One day, she w[ent]",2.47]],["ent"," up"," happy"],0.6894],[124,1,1,[[" upon",50]],3.725,[[" Once[ upon]",3.725],[" Once[ upon]",3.725],[" Once[ upon]",3.725],[" Once[ upon]",3.725],[" Once[ upon]",3.725],[" Once[ upon]",3.725],[" Once[ upon]",3.725],[" Once[ upon]",3.725]],["ver","it","ve"],1.1605],[153,1,1,[[",",50]],3.427,[[". But then[,]",3.427],[". But then[,]",3.334],[". But then[,]",3.308],[". But then[,]",3.303],[" friend, Sue[,]",3.284],[". But then[,]",3.273],[". But then[,]",3.248],["\" But then[,]",3.235]],[" I"," \"","\""],1.1474],[86,1,0.98,[[" said",49],["\"",1]],2.499,[["rel!\" he[ said]",2.499],[" lady!\"[ said]",2.456],[" \"Eat.\"[ said]",2.439],["yone.\"[ said]",2.426],["s go!\"[ said]",2.402],["kay.\" she[ said]",2.369],["gain.\"[ said]",2.367],["ucky!\"[ said]",2.366]],[" said","”","’"],0.7953],[29,0,0.76,[[" a",38],[" l",2],["ig",1],["ay",1],["un",1]],2.471,[["<0x0A>After[ a]",2.471],["retty s[ig]",2.42],["<0x0A>After[ a]",2.407],["ought for[ a]",2.316],["<0x0A>After[ a]",2.286],[". He took[ a]",2.283],["d time!\" s[ay]",2.276],[". They took[ a]",2.271]],[" a"," d"," l"],0.9316],[62,0,0.26,[["l",13],["h",10],["n",4],["r",4],["all",3]],2.718,[[" that being sil[l]",2.718],[" was too se[l]",2.645],[" but she was sil[l]",2.628],["k you, sil[l]",2.54],[" and as sq[u]",2.45],["tom, sil[l]",2.43],["en, supp[l]",2.419],[" sad and fe[l]",2.335]],["ved","is","pp"],0.7587],[99,0,0.52,[["ar",26],["r",24]],2.761,[[" Spot was f[r]",2.761],[" bread and f[r]",2.605],["e came f[r]",2.588],["ll the ball f[r]",2.523],[" glue f[r]",2.516],["immy was sc[ar]",2.505],[" was coming f[r]",2.487],["imself f[r]",2.469]],[" r","z","is"],0.9393],[105,0,0.5,[[" a",25],["A",18],["s",4],["o",3]],2.696,[["\" So, Timmy[ a]",2.696],[" was a little bo[s]",2.69],["ghed.<0x0A>[A]",2.655],["her.<0x0A>Tim[ a]",2.616],[" park. Timmy[ a]",2.612],[" much.<0x0A>[A]",2.605],["idea. They[ a]",2.567],[" there was a bo[s]",2.551]],["("," They"," Once"],1.0348],[116,0,0.46,[[" k",23],["r",21],["om",3],["c",2],["ch",1]],3.439,[[" big surp[r]",3.439],[" very surp[r]",3.431],[" his surp[r]",3.425],[" was surp[r]",3.411],[" a surp[r]",3.395],["re surp[r]",3.395],[" the surp[r]",3.393],[" was surp[r]",3.393]],["ll","ck"," happ"],1.0478],[135,0,0.42,[["s",21],["im",6],["'",6],["b",4],["ay",3]],2.873,[["hiny dre[s]",2.873],["ious dre[s]",2.717],["o helple[s]",2.634],["ful dre[s]",2.63],[" a big lea[s]",2.541],["ock the tu[b]",2.459],[" a prince[s]",2.458],[" the big gla[s]",2.429]],["b"," friend"," p"],0.8862]],"stat":{"min":-0.666,"max":0.5323,"mean":-0.0027,"std":0.1248,"kurt":3.56,"sv":[3.389,2.955,2.732,2.671,2.614],"svA":[1.485,1.44,1.421,1.371,1.357],"nrm":[0.569,0.934,2.036],"nrmA":[0.495,0.578,0.653],"hist":{"edges_min_max":[-0.666,0.666],"counts":[2,1,2,0,5,4,4,8,19,36,40,107,140,257,368,543,733,969,1145,1171,1197,1138,955,723,513,354,239,162,87,45,18,10,5,7,0,1,0,0,0,0]}}},"prompt":{"ids":[1,403,407,261,378],"neuron":[1,2,3,9,10,12,89,122,149,158,161,168],"z":[[-0.3947,0.2302,-0.2653,-0.8364,-0.9335,-0.7955,0.1659,0.5253,-0.6247,0.0241,0.1889,-0.0126],[0.3892,-0.3474,-0.3623,-0.9737,-0.3971,0.2964,0.3301,0.917,-1.617,0.0234,0.0405,0.241],[0.3784,-0.2486,0.0152,-0.1563,-0.0869,-0.2474,0.2016,0.6051,-0.9497,-0.0022,0.0477,0.5563],[-0.1861,0.6419,0.3479,-1.3583,0.485,0.0861,-0.0604,0.534,-0.3405,-0.0978,0.3414,-1.4344],[0.3909,-0.2666,0.1681,-0.3474,-0.2503,0.1174,0.3726,1.392,-1.0862,0.3524,0.0154,-0.6748]]}};
  let MODEL = null;
  const model = () => (MODEL = MODEL || LM.load(VAI.weights['stories260k']));
  const HID = 172, DIM = 64;
  const w1Of = (m, l) => m.W.w1.subarray(l * HID * DIM, (l + 1) * HID * DIM);
  const tokShow = (s) => String(s).replace(/<0x0A>/g, '↵').replace(/^ /, '␣');
  /** tebakan dari bobot saja: 3 token dengan (g ⊙ RMSNorm(E_t)) · W1[j] terbesar (R04 §7.7) */
  const weightGuess = (m, l, j, k = 3, W = null) => {
    const E = m.W.tok, g = m.W.rmsFfn.subarray(l * DIM, (l + 1) * DIM), w = (W || w1Of(m, l)).subarray(j * DIM, (j + 1) * DIM), V = m.cfg.V, sc = new Float64Array(V);
    for (let t = 0; t < V; t++) { let ss = 0, dot = 0; for (let q = 0; q < DIM; q++) { const e = E[t * DIM + q]; ss += e * e; dot += g[q] * e * w[q]; } sc[t] = dot / sqrt(ss / DIM + 1e-5); }
    return Array.from(sc.keys()).sort((a, b) => sc[b] - sc[a]).slice(0, k).map((t) => ({ t, s: m.tok.vocab[t], v: sc[t] }));
  };
  /** nilai singular matriks R×C (C kecil) lewat Jacobi pada Wᵀ W */
  const singular = (W, R, C) => {
    const A = new Float64Array(C * C); for (let i = 0; i < C; i++) for (let j = i; j < C; j++) { let s = 0; for (let r = 0; r < R; r++) s += W[r * C + i] * W[r * C + j]; A[i * C + j] = A[j * C + i] = s; }
    for (let sweep = 0; sweep < 30; sweep++) {
      let off = 0; for (let i = 0; i < C; i++) for (let j = i + 1; j < C; j++) off += A[i * C + j] ** 2; if (off < 1e-22) break;
      for (let p = 0; p < C; p++) for (let q = p + 1; q < C; q++) {
        const apq = A[p * C + q]; if (abs(apq) < 1e-15) continue;
        const th = (A[q * C + q] - A[p * C + p]) / (2 * apq), t = Math.sign(th || 1) / (abs(th) + sqrt(th * th + 1)), cs = 1 / sqrt(t * t + 1), sn = t * cs;
        for (let k = 0; k < C; k++) { const akp = A[k * C + p], akq = A[k * C + q]; A[k * C + p] = cs * akp - sn * akq; A[k * C + q] = sn * akp + cs * akq; }
        for (let k = 0; k < C; k++) { const apk = A[p * C + k], aqk = A[q * C + k]; A[p * C + k] = cs * apk - sn * aqk; A[q * C + k] = sn * apk + cs * aqk; }
      }
    }
    return Array.from({ length: C }, (_, i) => sqrt(max(0, A[i * C + i]))).sort((a, b) => b - a);
  };
  const wStats = (W, R, C) => {
    const n = W.length; let mn = Infinity, mx = -Infinity, s = 0; for (let i = 0; i < n; i++) { const v = W[i]; if (v < mn) mn = v; if (v > mx) mx = v; s += v; }
    const mean = s / n; let m2 = 0, m4 = 0; for (let i = 0; i < n; i++) { const d = W[i] - mean; m2 += d * d; m4 += d * d * d * d; } m2 /= n; m4 /= n;
    const norms = Array.from({ length: R }, (_, r) => { let q = 0; for (let k = 0; k < C; k++) q += W[r * C + k] ** 2; return sqrt(q); }), sorted = norms.slice().sort((a, b) => a - b);
    return { min: mn, max: mx, mean, std: sqrt(m2 * n / (n - 1)), kurt: m4 / (m2 * m2), norms, nMin: sorted[0], nMed: (sorted[(R - 1) >> 1] + sorted[R >> 1]) / 2, nMax: sorted[R - 1], sv: singular(W, R, C) };
  };
  const histCounts = (W, lim, bins = 40) => { const c = new Array(bins).fill(0), bw = (2 * lim) / bins; for (let i = 0; i < W.length; i++) { const v = W[i]; if (v < -lim || v > lim) continue; c[min(bins - 1, floor((v + lim) / bw))]++; } return c; };
  const randW = () => { const g = NN.rng(64), W = new Float32Array(HID * DIM); for (let i = 0; i < W.length; i++) W[i] = (2 * g.uniform() - 1) / 8; return W; };
  VAI.lab('lab-inspektur-layer', (el) => {
    const { c, r } = kit(el), m = model(), RW = randW(), cache = {};
    const st = { l: 0, j: 1, sort: 'indeks', acak: false, prompt: null };
    const statsOf = (key, W) => (cache[key] = cache[key] || wStats(W, HID, DIM));
    const cur = () => (st.acak ? { key: 'acak', W: RW } : { key: 'l' + st.l, W: w1Of(m, st.l) });
    const fillSelect = () => { c('neuron').innerHTML = INS[st.l].neuron.map(([j, sel, conc, top]) => `<option value="${j}">#${j} · ${sel ? 'selektif' : 'acak'} · ${tokShow(top[0][0])}${top.length > 1 ? ' …' : ''}</option>`).join('') + '<option value="-1">(neuron lain: klik heatmap)</option>'; c('neuron').value = INS[st.l].neuron.some((q) => q[0] === st.j) ? st.j : -1; };
    let order = null, heatGeo = null;
    const heat = Plot.mount(r('heat'), ({ ctx, w, h, theme }) => {
      const { key, W } = cur(), S = statsOf(key, W), lim = max(abs(S.min), abs(S.max)), a = { x0: 30, y0: 18, x1: w - 6, y1: h - 6 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      order = Array.from({ length: HID }, (_, i) => i); if (st.sort === 'norma') order.sort((p, q) => S.norms[q] - S.norms[p]);
      const off = document.createElement('canvas'); off.width = DIM; off.height = HID; const g = off.getContext('2d'), im = g.createImageData(DIM, HID), lut = Plot.lut('diverge');
      order.forEach((row, ri) => { for (let k = 0; k < DIM; k++) { const col = lutColor(lut, 0.5 + (0.5 * W[row * DIM + k]) / lim), q = (ri * DIM + k) * 4; im.data[q] = col[0]; im.data[q + 1] = col[1]; im.data[q + 2] = col[2]; im.data[q + 3] = 255; } });
      g.putImageData(im, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, a.x0, a.y0, a.w, a.h);
      const ri = order.indexOf(st.j), rh = a.h / HID; if (ri >= 0) { ctx.strokeStyle = theme.accent; ctx.lineWidth = 2; ctx.strokeRect(a.x0 - 1, a.y0 + ri * rh - 1.5, a.w + 2, max(3, rh) + 3); Plot.text(ctx, '▶', a.x0 - 4, a.y0 + ri * rh + rh / 2 + 4, { theme, size: 11, color: theme.accent, align: 'right' }); }
      Plot.text(ctx, `${st.acak ? 'acak U(±1/8)' : 'w1 lapis ' + st.l} · 172 neuron × 64 input`, a.x0, 12, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      Plot.text(ctx, 'baris', 4, a.y0 + 10, { theme, size: 10, color: theme.muted });
      heatGeo = a;
    }, { height: 380 });
    const hist = Plot.mount(r('hist'), ({ ctx, w, h, theme }) => {
      const { key, W } = cur(), S = statsOf(key, W), lim = max(abs(S.min), abs(S.max)), cnt = histCounts(W, lim), a = Plot.area(w, h, { l: 42, r: 8, t: 22, b: 30 }), bw = (2 * lim) / 40, ymax = max(...cnt, W.length * bw * 4) * 1.08;
      const { sx, sy } = Plot.axes(ctx, a, { x: [-lim, lim], y: [0, ymax], theme, xticks: 5, yticks: 3 });
      cnt.forEach((n, k) => { const x0 = sx(-lim + k * bw), x1 = sx(-lim + (k + 1) * bw); ctx.fillStyle = st.acak ? theme.violet : theme.green; ctx.globalAlpha = 0.8; ctx.fillRect(x0 + 0.4, sy(n), max(1, x1 - x0 - 0.8), a.y1 - sy(n)); });
      ctx.globalAlpha = 1; const u = W.length * bw * 4; ctx.strokeStyle = theme.ink; ctx.setLineDash([5, 3]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(sx(-lim), a.y1); ctx.lineTo(sx(-0.125), a.y1); ctx.lineTo(sx(-0.125), sy(u)); ctx.lineTo(sx(0.125), sy(u)); ctx.lineTo(sx(0.125), a.y1); ctx.lineTo(sx(lim), a.y1); ctx.stroke(); ctx.setLineDash([]);
      Plot.legendWrap(ctx, [{ label: st.acak ? 'acak' : 'terlatih', color: st.acak ? theme.violet : theme.green, mark: 'box' }, { label: 'U(±1/8) bawaan nn.Linear', color: theme.ink, dash: [5, 3] }], a.x0, 13, a.w, theme);
    }, { height: 170 });
    const norm = Plot.mount(r('norm'), ({ ctx, w, h, theme }) => {
      const { key, W } = cur(), S = statsOf(key, W), SR = statsOf('acak', RW), a = Plot.area(w, h, { l: 42, r: 8, t: 22, b: 20 }), ymax = max(2.6, S.nMax * 1.05);
      const { sx, sy } = Plot.axes(ctx, a, { x: [0, HID], y: [0, ymax], theme, xticks: [0, 50, 100, 150], yticks: [0, 1, 2] });
      ctx.fillStyle = theme.dark ? 'rgba(166,140,255,.22)' : 'rgba(104,71,214,.16)'; ctx.fillRect(a.x0, sy(SR.nMax), a.w, sy(SR.nMin) - sy(SR.nMax));
      const bw = a.w / HID; order = order || Array.from({ length: HID }, (_, i) => i);
      order.forEach((row, ri) => { ctx.fillStyle = row === st.j ? theme.accent : st.acak ? theme.violet : theme.green; ctx.globalAlpha = row === st.j ? 1 : 0.8; ctx.fillRect(a.x0 + ri * bw, sy(S.norms[row]), max(1, bw - 0.3), a.y1 - sy(S.norms[row])); });
      ctx.globalAlpha = 1; ctx.fillStyle = theme.dark ? 'rgba(166,140,255,.28)' : 'rgba(104,71,214,.20)'; ctx.fillRect(a.x0, sy(SR.nMax), a.w, sy(SR.nMin) - sy(SR.nMax)); ctx.setLineDash([4, 3]); ctx.strokeStyle = theme.violet; ctx.lineWidth = 1.2; [SR.nMin, SR.nMax].forEach((v) => { ctx.beginPath(); ctx.moveTo(a.x0, sy(v)); ctx.lineTo(a.x1, sy(v)); ctx.stroke(); }); ctx.setLineDash([]); Plot.legendWrap(ctx, [{ label: 'norma baris', color: st.acak ? theme.violet : theme.green, mark: 'box' }, { label: 'pita matriks acak', color: theme.violet, dash: [4, 3] }], a.x0, 13, a.w, theme);
    }, { height: 150 });
    const promptPlot = Plot.mount(r('prompt'), ({ ctx, w, h, theme }) => {
      if (!st.prompt) return; const { pieces, z } = st.prompt, n = pieces.length, a = { x0: 40, x1: w - 8, y0: 24, y1: h - 58 }; a.w = a.x1 - a.x0; a.h = a.y1 - a.y0;
      const vals = z.slice(1), lim = max(1, ...vals.map(abs)) * 1.1, sy = Plot.scale(-lim, lim, a.y1, a.y0), bw = a.w / max(1, n - 1);
      Plot.text(ctx, Plot.fitText(ctx, [`z neuron #${st.j} (lapis ${st.l}) di tiap token prompt · dihitung LM di browser`, `z neuron #${st.j} (lapis ${st.l}) per token · LM di browser`, `z neuron #${st.j} per token`], w - 8, { theme, size: 11.5, weight: 650 }), 4, 14, { theme, size: 11.5, weight: 650, color: theme.ink2 });
      ctx.strokeStyle = theme.line2; ctx.beginPath(); ctx.moveTo(a.x0, sy(0)); ctx.lineTo(a.x1, sy(0)); ctx.stroke();
      [-lim / 1.1, 0, lim / 1.1].forEach((v) => Plot.text(ctx, num(v, 1), a.x0 - 6, sy(v) + 4, { theme, size: 10, mono: true, align: 'right' }));
      for (let p = 1; p < n; p++) { const v = z[p], x = a.x0 + (p - 1) * bw; ctx.fillStyle = v >= 0 ? theme.accent : theme.cyan; ctx.globalAlpha = 0.85; ctx.fillRect(x + bw * 0.15, min(sy(v), sy(0)), bw * 0.7, abs(sy(v) - sy(0))); ctx.globalAlpha = 1;
        ctx.save(); ctx.translate(x + bw / 2, a.y1 + 8); ctx.rotate(-PI / 4); ctx.fillStyle = theme.ink2; ctx.font = `500 11px ${theme.mono}`; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(tokShow(pieces[p]).slice(0, 10), 0, 0); ctx.restore(); }
    }, { height: 190 });
    const runPrompt = () => {
      const text = (c('prompt').value || '').slice(0, 100) || 'Once upon a time', ids = m.tok.encode(text).slice(0, 64), res = m.run(ids, { capture: ['mlp_pre'] });
      st.prompt = { ids, pieces: ids.map((t) => m.tok.vocab[t]), all: res.acts.mlp_pre, z: null };
      setPromptZ();
    };
    const setPromptZ = () => { if (!st.prompt) return; const A = st.prompt.all[st.l], n = st.prompt.ids.length; st.prompt.z = Array.from({ length: n }, (_, p) => A[p * HID + st.j]); promptPlot.redraw(); };
    const panel = () => {
      const info = INS[st.l].neuron.find((q) => q[0] === st.j), S = statsOf(cur().key, cur().W), guess = weightGuess(m, st.l, st.j, 3, st.acak ? RW : null);
      let h = `<h4>Neuron #${st.j} · ${st.acak ? 'matriks acak' : 'lapis ' + st.l}${info && !st.acak ? ` · ${info[1] ? 'selektif' : 'acak'}` : ''}</h4>`;
      h += `<dl class="m04-kv"><dt>norma baris</dt><dd>${num(S.norms[st.j], 4, true)}</dd><dt>tebakan dari bobot saja</dt><dd class="m04-pred">${guess.map((q) => `<code>${esc(tokShow(q.s))}</code>`).join(' ')} <span class="muted">(dihitung di browser)</span></dd>`;
      if (info && !st.acak) {
        const [, , conc, top, mz, ctx8] = info;
        h += `<dt>token di 50 aktivasi teratas</dt><dd>${top.map(([t, n]) => `<code>${esc(tokShow(t))}</code> ${n}`).join(' · ')}</dd><dt>konsentrasi · z maks</dt><dd>${num(conc, 2, true)} · ${num(mz, 3)}</dd></dl>`;
        h += `<p class="m04-note">8 konteks dengan aktivasi tertinggi di korpus (praterhitung; token yang dibaca neuron disorot):</p><ul class="m04-ctx">${ctx8.map(([s, z]) => { const mm = /^(.*)\[(.*)\]$/.exec(s) || [null, s, '']; return `<li><span>${esc(mm[1].replace(/<0x0A>/g, '↵'))}<mark>${esc(tokShow(mm[2]))}</mark></span><span class="z">z = ${num(z, 3)}</span></li>`; }).join('')}</ul>`;
      } else h += `</dl><p class="m04-note">${st.acak ? 'Baris matriks acak tidak "menunjuk" token apa pun: tebakan di atas hanyalah token yang kebetulan paling searah.' : 'Konteks korpus praterhitung hanya tersedia untuk 12 neuron contoh; tebakan bobot dan aktivasi prompt di bawah tetap dihitung untuk neuron mana pun.'}</p>`;
      r('neuron').innerHTML = h;
    };
    const readout = () => {
      const { key, W } = cur(), S = statsOf(key, W), SR = statsOf('acak', RW);
      r('out').innerHTML = stat(num(S.sv[0], 3, true), `nilai singular terbesar (acak ${num(SR.sv[0], 3, true)})`, 'acc') + stat(num(S.kurt, 2, true), `kurtosis (acak ${num(SR.kurt, 2, true)})`) + stat(`${num(S.nMin, 3, true)} · ${num(S.nMed, 3, true)} · ${num(S.nMax, 3, true)}`, 'norma baris min · median · maks', 'cyan') + stat(num(S.std, 4, true), 'simpangan baku bobot') + (st.acak ? '' : stat(`${INS[st.l].setuju}/172`, `tebakan bobot = token teratas korpus (lapis ${st.l}, praterhitung)`, 'good'));
    };
    const all = () => { heat.redraw(); hist.redraw(); norm.redraw(); panel(); readout(); setPromptZ(); };
    r('heat').addEventListener('click', (e) => { if (!heatGeo || !order) return; const q = heat.pos(e), ri = floor(((q.y - heatGeo.y0) / heatGeo.h) * HID); if (ri < 0 || ri >= HID || q.x < heatGeo.x0 - 8) return; st.j = order[ri]; c('neuron').value = INS[st.l].neuron.some((x) => x[0] === st.j) ? st.j : -1; all(); });
    r('heat').style.cursor = 'pointer';
    el.addEventListener('change', (e) => {
      if (e.target.closest && e.target.closest('[data-c=lapis]')) { st.l = +segVal(c('lapis')); if (!INS[st.l].neuron.some((q) => q[0] === st.j)) st.j = INS[st.l].neuron[0][0]; fillSelect(); }
      else if (e.target === c('neuron')) { const j = +c('neuron').value; if (j >= 0) st.j = j; }
      else if (e.target.closest && e.target.closest('[data-c=sort]')) st.sort = segVal(c('sort'));
      else if (e.target === c('acak')) st.acak = c('acak').checked;
      else if (e.target === c('prompt')) { runPrompt(); }
      all();
    });
    c('run').addEventListener('click', () => { runPrompt(); });
    fillSelect(); runPrompt(); all();
  });

  /* =====================================================================
     SELFTEST — nilai acuan dari riset R04 (§2.4, §7.x, sidecar) dan Python, bukan dari kode lab
     ===================================================================== */
  (VAI.m04 = VAI.m04 || {}).selftest = () => {
    const out = [], row = (lab, name, got, exp, tol) => out.push({ lab, name, got, exp, tol, pass: Math.abs(got - exp) <= tol });
    // lab-neuron (R04 §7.1)
    [[1, 2, -2, 0, 0, -2, 0.119203, -0.894427, 0.894427], [1, 2, -2, 2, 1, 2, 0.880797, 0.894427, 0.894427], [-3, 1, 1.5, 0.5, 1, 1, 0.731059, 0.316228, 0.474342], [0.5, -0.5, 0.25, -1, 1, -0.75, 0.320821, -1.06066, 0.353553]].forEach(([w1, w2, b, x1, x2, z, s, sd, d], k) => { const R = neuronCalc(w1, w2, b, x1, x2); row('lab-neuron', `vektor ${k + 1}: z`, R.z, z, 1e-9); row('lab-neuron', `vektor ${k + 1}: sigmoid`, R.sig, s, 1e-6); row('lab-neuron', `vektor ${k + 1}: jarak bertanda`, R.signed, sd, 1e-5); row('lab-neuron', `vektor ${k + 1}: jarak garis–asal`, R.dist, d, 1e-6); });
    const p0 = neuronCalc(-3, 1, 1.5, 0.5, 1).p0; row('lab-neuron', 'p0 untuk w = (−3, 1), b = 1,5: x', p0[0], 0.45, 1e-9); row('lab-neuron', 'p0: y', p0[1], -0.15, 1e-9);
    row('lab-neuron', 'tanh(−2) untuk (0, 0)', neuronCalc(1, 2, -2, 0, 0).tanh, -0.964028, 1e-6);
    // lab-fc-anatomi (R04 §7.2)
    const yD = fcForward(DEF.W, DEF.x, DEF.b); [-3.4, 1.8, 0, 1.7].forEach((e, i) => row('lab-fc-anatomi', `y${i + 1} default`, yD[i], e, 1e-9));
    const yB = fcForward(DEF.W, [0, 1, 3], DEF.b); row('lab-fc-anatomi', 'batch baris 2: y1 = 5,1', yB[0], 5.1, 1e-9); row('lab-fc-anatomi', 'batch baris 2: y2 = −1,7', yB[1], -1.7, 1e-9);
    [[3, 4, 16, 12], [3, 2, 8, 6], [2, 3, 9, 6], [64, 172, 11180, 11008], [768, 3072, 2362368, 2359296], [3072, 768, 2360064, 2359296], [768, 50257, 38647633, 38597376], [4096, 14336, 58734592, 58720256]].forEach(([i, o, pp, mm]) => { const n = fcCount(i, o, true); row('lab-fc-anatomi', `(${i}, ${o}) parameter`, n.params, pp, 0); row('lab-fc-anatomi', `(${i}, ${o}) MAC`, n.mac, mm, 0); });
    row('lab-fc-anatomi', '(3, 4) batch 8 → 96 MAC', fcCount(3, 4, true, 8).mac, 96, 0);
    // lab-ruang-dilipat (R04 §7.3)
    [[0, 0, [-0.36, -0.36, -0.36], -0.02], [0.3, 0.1, [-0.26, -0.669808, -0.150192], -0.02], [0, 0.9, [0.54, -0.81, -0.81], 0.52], [-0.8, -0.3, [-0.66, 0.48282, -0.90282], 0.46282], [0.6, -0.6, [-0.96, -0.579615, 0.459615], 0.439615], [0.36, 0, [-0.36, -0.671769, -0.048231], -0.02]].forEach(([x1, x2, s1, o], k) => { const R = foldOut(x1, x2); row('lab-ruang-dilipat', `titik ${k + 1}: S1 maks |selisih|`, max(...R.s1.map((z, q) => abs(z - s1[q]))), 0, 2e-6); row('lab-ruang-dilipat', `titik ${k + 1}: out`, R.out, o, 2e-6); });
    const FP = foldData(); row('lab-ruang-dilipat', 'akurasi cakram vs cincin (ReLU)', foldAcc(FP, 'relu'), 1, 0); row('lab-ruang-dilipat', 'jumlah cakram terlipat ke (0,0,0)', FP.filter(([x1, x2, k]) => !k && foldOut(x1, x2).s2.every((z) => z === 0)).length, 150, 0);
    // lab-mlp-playground (R04 §7.4)
    const net0 = pgNet(1, 8, 'tanh', 0), W0 = net0.layers[0].W; [[0, 0.965974], [1, 0.016606], [2, 1.123104], [3, -0.134353]].forEach(([k, e]) => row('lab-mlp-playground', `inisialisasi seed 0: W1[${k >> 1}][${k & 1}]`, W0[k], e, 1e-6));
    const DX = pgData('xor'); row('lab-mlp-playground', 'XOR titik 0: x', DX.X[0], -1.0366, 1e-4); row('lab-mlp-playground', 'XOR titik 1: y', DX.X[3], 0.4581, 1e-4); row('lab-mlp-playground', 'XOR jumlah kelas 1', DX.y.reduce((a, b) => a + b, 0), 104, 0);
    const DL = pgData('lingkaran'); row('lab-mlp-playground', 'lingkaran titik 100: x', DL.X[200], -0.6008, 1e-4); const DS = pgData('spiral'); row('lab-mlp-playground', 'spiral titik 0: y', DS.X[1], 0.0099, 1e-4); row('lab-mlp-playground', 'spiral titik 99: x', DS.X[198], -1.0, 1e-4);
    const lossAt = (name, layers, width, act, lr, at) => { const D = pgData(name), net = pgNet(layers, width, act, 0), res = {}; let hit = null; for (let s = 1; s <= max(...at); s++) { const l = pgStep(net, D, lr); if (at.includes(s)) res[s] = l.loss; if (!hit && l.acc >= (name === 'spiral' ? 0.98 : 0.99)) hit = s; } return { res, hit }; };
    const LX = lossAt('xor', 1, 8, 'tanh', 0.03, [1, 10, 50, 100]); [[1, 0.8785], [10, 0.6796], [50, 0.2875], [100, 0.0691]].forEach(([s, e]) => row('lab-mlp-playground', `XOR [2,8,2] tanh loss langkah ${s} (±2%)`, LX.res[s], e, 0.02 * e));
    row('lab-mlp-playground', 'XOR langkah ke 99% seed 0 (Python 53, ±15%)', LX.hit, 53, 0.15 * 53);
    const LC = lossAt('lingkaran', 1, 8, 'relu', 0.03, [1, 50]); row('lab-mlp-playground', 'lingkaran ReLU loss langkah 1', LC.res[1], 0.7585, 0.02 * 0.7585); row('lab-mlp-playground', 'lingkaran ReLU loss langkah 50', LC.res[50], 0.0982, 0.02 * 0.0982);
    const LL = lossAt('lingkaran', 1, 8, 'linear', 0.03, [400]); row('lab-mlp-playground', 'lingkaran tanpa aktivasi: loss langkah 400 ≈ ln 2', LL.res[400], 0.6925, 0.003);
    // lab-aktivasi (R04 §2.4, §7.5; tabel autograd float64)
    [['sigmoid', -1, 0.268941, 0.196612], ['tanh', 0.5, 0.462117, 0.786448], ['relu', 0.5, 0.5, 1], ['gelu', -1, -0.158655, -0.083315], ['gelu', 3, 2.99595, 1.011946], ['geluTanh', -1, -0.158808, -0.082964], ['silu', -1, -0.268941, 0.072329], ['silu', 3, 2.857722, 1.088104]].forEach(([fn, z, v0, d0]) => { const o = AKT[fn](z); row('lab-aktivasi', `${fn}(${z})`, o[0], v0, 1e-6); row('lab-aktivasi', `${fn}'(${z})`, o[1], d0, 1e-6); });
    row('lab-aktivasi', 'LeakyReLU(−3), α = 0,01', AKT.leaky(-3, 0.01)[0], -0.03, 1e-12); row('lab-aktivasi', 'LeakyReLU\'(0) = α (konvensi PyTorch)', AKT.leaky(0, 0.01)[1], 0.01, 1e-12); row('lab-aktivasi', 'ReLU\'(0) = 0 (konvensi PyTorch)', AKT.relu(0)[1], 0, 0);
    [[0, 1, 0.5, 0.000013, 0.029386], [-1, 1, 0.841345, 0.000395, 0.120085], [2, 1, 0.02275, 0.009223, 0.429269], [0, 3, 0.5, 0.146451, 0.467783]].forEach(([mu, sg, d, s, t]) => { const F = fracExact(mu, sg); row('lab-aktivasi', `μ=${mu}, σ=${sg}: ReLU mati`, F.dead, d, 1e-6); row('lab-aktivasi', `μ=${mu}, σ=${sg}: sigmoid jenuh`, F.sig, s, 1e-6); row('lab-aktivasi', `μ=${mu}, σ=${sg}: tanh jenuh`, F.tanh, t, 1e-6); });
    // lab-kalkulator-layer (R04 §7.6)
    const K = (i, T = 1) => kalTotals(KAL_PRESET[i], T);
    row('lab-kalkulator-layer', 'FFN GPT-2 parameter', K(0).params, 4722432, 0); row('lab-kalkulator-layer', 'FFN GPT-2 MAC/token', K(0).macTok, 4718592, 0); row('lab-kalkulator-layer', 'FFN GPT-2 bf16 (MB)', K(0).mem.bf16, 9.444864, 1e-6); row('lab-kalkulator-layer', 'FFN GPT-2, T = 1024: MAC total', K(0, 1024).macTot, 4831838208, 0);
    row('lab-kalkulator-layer', 'unembedding GPT-2', K(1).params, 38597376, 0); row('lab-kalkulator-layer', 'FFN stories260K', K(2).params, 33024, 0); row('lab-kalkulator-layer', 'FFN Qwen3-0.6B × 28', K(3).params, 264241152, 0); row('lab-kalkulator-layer', 'FFN Qwen3-0.6B × 28 bf16 (MB)', K(3).mem.bf16, 528.482304, 1e-6);
    row('lab-kalkulator-layer', 'FFN Qwen3.8-27B × 64', K(4).params, 17112760320, 0); row('lab-kalkulator-layer', 'FFN Qwen3.8-27B × 64 bf16 (MB)', K(4).mem.bf16, 34225.52064, 1e-4); row('lab-kalkulator-layer', 'unembedding Qwen3.8-27B', K(5).params, 1271398400, 0); row('lab-kalkulator-layer', 'unembedding Qwen3.8-27B bf16 (MB)', K(5).mem.bf16, 2542.7968, 1e-6);
    // lab-inspektur-layer (R04 §7.7 + sidecar)
    const m = model(), W1 = w1Of(m, 0);
    [0.07754, 0.06826, 0.17428, -0.12219].forEach((e, k) => row('lab-inspektur-layer', `W1[0][1, ${k}]`, W1[1 * DIM + k], e, 5e-6));
    const ids = m.tok.encode('Once upon a time'); row('lab-inspektur-layer', 'encode "Once upon a time" = [1, 403, 407, 261, 378]', ids.join(',') === '1,403,407,261,378' ? 1 : 0, 1, 0);
    const res = m.run(ids, { capture: ['mlp_pre'] }), A = res.acts.mlp_pre[0], zt = INS.prompt.neuron.map((j) => A[4 * HID + j]); row('lab-inspektur-layer', 'z posisi terakhir, 12 neuron: maks |selisih| (tol 1e-3)', max(...zt.map((z, k) => abs(z - INS.prompt.z[4][k]))), 0, 1e-3);
    row('lab-inspektur-layer', 'z neuron 122 di " time"', zt[7], 1.392, 1e-3);
    const pr = LM.sample.softmax(res.last()); row('lab-inspektur-layer', 'p(",") sesudah prompt (R01)', pr[m.tok.id(',')], 0.9688, 0.002);
    [0, 3].forEach((l) => { const okN = INS[l].neuron.filter(([j, , , , , , pred]) => weightGuess(m, l, j).map((q) => q.s).join('|') === pred.join('|')).length; row('lab-inspektur-layer', `tebakan bobot 12 neuron lapis ${l} = sidecar`, okN, 12, 0); });
    const S0 = wStats(W1, HID, DIM); row('lab-inspektur-layer', 'nilai singular terbesar w1 lapis 0', S0.sv[0], 4.739, 0.0006); row('lab-inspektur-layer', 'kurtosis w1 lapis 0', S0.kurt, 4.2, 0.05); row('lab-inspektur-layer', 'simpangan baku w1 lapis 0', S0.std, 0.1271, 6e-5); row('lab-inspektur-layer', 'norma baris maks', S0.nMax, 2.512, 6e-4); row('lab-inspektur-layer', 'norma baris median', S0.nMed, 0.899, 6e-4); row('lab-inspektur-layer', 'norma baris neuron 1', S0.norms[1], 1.0901, 6e-5);
    const hc = histCounts(W1, max(abs(S0.min), abs(S0.max))), he = INS[0].stat.hist.counts; row('lab-inspektur-layer', 'histogram 40 bin di ±maks|W| = sidecar (jumlah selisih)', hc.reduce((s, v, k) => s + abs(v - he[k]), 0), 0, 0);
    return out;
  };
})();
