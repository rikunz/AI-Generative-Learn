// Paket fantasi: Nini Serundeng, Percik, Ki Gaung, Kang Kencur. Semua tokoh orisinal, digambar di -100..100.
Object.assign(AVATAR, (() => {
  const S = Math.sin, C = Math.cos, TAU = Math.PI * 2;
  const cat = (f, st, lw, p) => { g.lineJoin = g.lineCap = 'round'; if (f) { g.fillStyle = f; p ? g.fill(p) : g.fill(); } if (st) { g.strokeStyle = st; g.lineWidth = lw; p ? g.stroke(p) : g.stroke(); } };
  const P = (d, f, st, lw = 2.5) => cat(f, st, lw, new Path2D(d));
  const el = (x, y, a, b, f, st, lw = 2.5, rot = 0) => { g.beginPath(); g.ellipse(x, y, Math.max(0, a), Math.max(0, b), rot, 0, TAU); cat(f, st, lw); };
  const warna = (q, c) => { c.forEach((v, i) => q.addColorStop(i / (c.length - 1), v)); return q; };
  const lg = (x1, y1, x2, y2, ...c) => warna(g.createLinearGradient(x1, y1, x2, y2), c), rg = (x, y, r, ...c) => warna(g.createRadialGradient(x, y, 0, x, y, r), c);
  const cahaya = (x, y, r, c, a = 1) => { g.save(); g.globalAlpha *= cl(a); el(x, y, r, r, rg(x, y, r, c + 'ff', c + '66', c + '00')); g.restore(); };
  const isi = (d, fn) => { g.save(); g.clip(new Path2D(d)); fn(); g.restore(); };
  const di = (x, y, rot, fn, sx = 1, sy = sx) => { g.save(); g.translate(x, y); g.rotate(rot); g.scale(sx, sy); fn(); g.restore(); };
  const bintang = (x, y, r, c) => P(`M${x} ${y - r} Q${x} ${y} ${x + r} ${y} Q${x} ${y} ${x} ${y + r} Q${x} ${y} ${x - r} ${y} Q${x} ${y} ${x} ${y - r}Z`, c);
  const kawung = (x, y, r, c) => { for (let i = 0; i < 4; i++) { const a = Math.PI / 4 + i * Math.PI / 2; el(x + C(a) * r * .6, y + S(a) * r * .6, r * .5, r * .27, c, null, 0, a); } };

  // Mata anime: iris bergradasi, pantulan besar + kecil, bulu mata. sisi = -1 (kiri) / 1 (kanan)
  function mata(x, y, w, h, kedip, o) {
    const s = o.sisi, [dx, dy] = o.lirik || [0, 0], tp = o.tutup || 0;
    if (kedip) { P(`M${x - w} ${y + h * .1} Q${x} ${y + h * .75} ${x + w} ${y + h * .1}`, null, o.garis, 4.5); P(`M${x + s * w} ${y + h * .1} l${s * 5} ${-3}`, null, o.garis, 3.5); return; }
    const d = `M${x - w} ${y - h * .1} C${x - w * .95} ${y - h * 1.2} ${x + w * .95} ${y - h * 1.2} ${x + w} ${y - h * .1} C${x + w * .9} ${y + h * 1.25} ${x - w * .9} ${y + h * 1.25} ${x - w} ${y - h * .1}Z`, ix = x + dx, iy = y + dy + h * .04;
    P(d, lg(0, y - h, 0, y + h, '#cfd3ea', '#ffffff', '#ffffff'));
    isi(d, () => {
      el(ix, iy, w * .76, h * .86, lg(0, iy - h * .8, 0, iy + h * .86, o.iris[0], o.iris[1], o.iris[2]), o.iris[0], 2);
      if (o.celah) el(ix, iy, w * .17, h * .62, '#1a0d12'); else el(ix, iy - h * .02, w * .34, h * .42, o.iris[3] || '#140d1e');
      g.save(); g.globalAlpha *= .55; el(ix, iy + h * .52, w * .42, h * .2, o.iris[2]); g.restore();
      el(ix - w * .3, iy - h * .38, w * .27, h * .27, '#ffffff'); el(ix + w * .32, iy + h * .34, w * .13, h * .13, '#ffffffdd');
      if (tp) { const ty = y - h * .95 + 1.9 * h * tp; P(`M${x - w - 3} ${y - h - 6} H${x + w + 3} V${ty - s * (o.miring || 0)} Q${x} ${ty - 3} ${x - w - 3} ${ty + s * (o.miring || 0)}Z`, o.kulit, o.garis, 3.5); }
    });
    if (tp < .2) P(`M${x - w} ${y - h * .1} C${x - w * .95} ${y - h * 1.2} ${x + w * .95} ${y - h * 1.2} ${x + w} ${y - h * .1}`, null, o.garis, 4.6);
    P(`M${x + s * w} ${y - h * .12} l${s * 5.5} ${-4.5}`, null, o.garis, 3.6);
    P(`M${x - w * .5} ${y + h * .87} Q${x} ${y + h * .99} ${x + w * .5} ${y + h * .87}`, null, o.garis, 1.8);
  }
  // Mulut: garis senyum saat diam, terbuka mengikuti suara
  function mulutA(x, y, w, m, o) {
    const b = cl(m), sn = o.senyum == null ? 6 : o.senyum, mr = o.miring || 0;
    if (b < .07) { P(`M${x - w * .75} ${y - mr} Q${x} ${y + sn} ${x + w * .75} ${y + mr}`, null, o.garis, 3.2); if (o.diam) o.diam(); return; }
    const W = w * (.62 + .3 * b), H = 5 + b * (o.tinggi || 18), d = `M${x - W} ${y - mr} Q${x} ${y + sn * .35} ${x + W} ${y + mr} C${x + W * .85} ${y + H * 1.35} ${x - W * .85} ${y + H * 1.35} ${x - W} ${y - mr}Z`;
    P(d, o.dalam || '#6d1526'); isi(d, () => { el(x, y + H * 1.05, W * .62, H * .42, o.lidah || '#ff8f97'); if (o.gigi) o.gigi(W, H); if (o.bara) o.bara(W, H); }); P(d, null, o.garis, 2.8);
  }
  const pipi = (x, y, a, b, c, al) => { g.save(); g.globalAlpha *= al; el(x, y, a, b, c); g.restore(); };

  // ---------- Nini Serundeng: penyihir dapur ----------
  function serundeng(m, k, t, a) {
    const G = '#4b2a3f', kulit = lg(0, -30, 0, 68, '#fbdcb8', '#eab588');
    el(0, 0, 103, 103, rg(0, 0, 105, '#7a55b8', '#3d2869', '#1c1233'));
    [[-82, -6, .4], [84, -14, 1.7], [-66, -64, 2.6], [78, -50, 3.9]].forEach(([x, y, f]) => bintang(x, y, 4 + 2.5 * S(t * 2.2 + f), '#f0dcff'));
    g.save(); g.translate(0, S(t * 1.4) * 1.1 - m * 1.4);
    for (const s of [-1, 1]) { P(`M${s * 26} -30 C${s * 78} -34 ${s * 92} 8 ${s * 80} 34 C${s * 90} 54 ${s * 74} 78 ${s * 54} 74 C${s * 44} 72 ${s * 36} 60 ${s * 34} 40Z`, lg(0, -30, 0, 78, '#ffffff', '#c3b4e4'), G); P(`M${s * 60} -8 C${s * 74} 6 ${s * 72} 22 ${s * 62} 32 M${s * 70} 40 C${s * 74} 54 ${s * 66} 64 ${s * 56} 62`, null, '#a493cc', 2.4); }
    const sl = 'M-78 106 C-70 74 -34 64 0 64 C34 64 70 74 78 106Z'; P(sl, '#8d3f63'); isi(sl, () => { for (let i = -5; i < 6; i++) for (let j = 0; j < 3; j++) kawung(i * 17 + (j % 2) * 8.5, 74 + j * 13, 8.5, '#ffcf87'); }); P(sl, null, G);
    g.save(); g.translate(0, 50); g.scale(1.13, 1.13); g.translate(0, -50);
    P('M-51 6 C-54 -42 54 -42 51 6 C50 44 26 69 0 69 C-26 69 -50 44 -51 6Z', kulit, G, 2.8);
    pipi(-35, 37, 10, 6.5, '#ff7d7d', .5); pipi(35, 37, 10, 6.5, '#ff7d7d', .5);
    P('M-44 32 q4 3 9 1 M-43 26 q3 2 7 1 M44 32 q-4 3 -9 1 M43 26 q-3 2 -7 1 M-20 45 Q-26 52 -23 59 M20 45 Q26 52 23 59', null, '#b97e5d', 2);
    const o = { iris: ['#45196e', '#8b3fd0', '#f2a6ff'], garis: G, kulit: '#f3c79d', lirik: [S(t * .7) * 1.6, 0] };
    mata(-23, 13, 15.5, 17, k, { ...o, sisi: -1, tutup: .27 }); mata(23, 13, 15.5, 17, k, { ...o, sisi: 1 });
    for (const s of [-1, 1]) { el(s * 23, 15, 22, 21, '#ffffff14', '#f6c04d', 3.6); el(s * 23, 15, 22, 21, null, '#7a4a1f', .9); P(`M${s * 45} 13 L${s * 52} 8`, null, '#f6c04d', 3); } P('M-3 13 Q0 9 3 13', null, '#f6c04d', 3.4);
    P('M-5 29 C-11 39 -6 42 0 42 C6 42 11 39 5 29', '#f6c79c', '#a8654a', 2.4); el(31, 48, 2.3, 2.3, '#7a4435');
    const alis = () => { di(-24, -10 + (a ? S(t * 5) * .8 : 0), .2, () => P('M-17 4 L-14 -1 L-15 -4 Q0 -10 14 -1 Q15 4 11 4 Q-2 0 -17 4Z', '#ffffff', G, 2)); di(25, -16 - m * 3, -.1, () => P('M17 5 L15 -1 L16 -4 Q0 -14 -14 -2 Q-15 4 -11 4 Q2 -3 17 5Z', '#ffffff', G, 2)); };
    mulutA(0, 50, 20, m, { senyum: 8, miring: -2.5, garis: G, tinggi: 13, gigi: (W, H) => { rr(3, 48, 8, 7.5, 2, '#fffdf2'); }, diam: () => rr(4, 51.5, 7, 6, 2, '#fffdf2', G, 1.6) });
    g.restore();
    // topi
    g.save(); g.translate(0, -12.5); g.scale(1, .9);
    P('M-46 -34 C-44 -68 -30 -99 8 -99 C34 -100 60 -90 66 -68 C54 -78 42 -78 36 -70 C42 -58 46 -48 48 -34Z', lg(-40, -90, 40, -30, '#7d4bc4', '#4b2486'), G, 2.8); P('M8 -88 Q20 -84 24 -74 M-22 -78 Q-30 -66 -31 -58', null, '#a678ea', 2.6);
    const pt = 'M-46.500 -36 C-46 -44 -44 -50 -43 -54 C-14 -46 16 -46 44 -54 C46 -48 48 -42 48.500 -36 C16 -28 -16 -28 -46.500 -36Z'; P(pt, '#d8583f'); isi(pt, () => { for (let i = -4; i < 5; i++) kawung(i * 13, -42, 8, '#ffe2a0'); }); P(pt, null, G, 2.2);
    const tp = 'M-92 -26 C-80 -44 -50 -40 -44 -38 C-16 -30 16 -30 46 -38 C54 -42 82 -46 92 -30 C70 -14 34 -12 0 -13 C-36 -12 -72 -10 -92 -26Z'; P(tp, lg(0, -42, 0, -12, '#6b3bb0', '#3f1d74'), G, 2.8); P('M-80 -25 C-46 -15 44 -15 80 -29', null, '#9a6be0', 2.4);
    di(66, -68, S(t * 2.3) * .28, () => { ln(0, 0, 0, 7, '#e8d9b0', 2); el(0, 11, 5.5, 5.5, '#fff6e2', G, 1.8); P('M-4 17 C-7 26 -1 36 5 39 C8 31 6 22 4 17Z', '#f23c3c', G, 1.8); P('M-4 17 Q0 13 4 17', null, '#5cc04a', 3); });
    g.restore(); g.save(); g.translate(0, 50); g.scale(1.13, 1.13); g.translate(0, -50); alis(); g.restore();
    g.restore();
    // centong sihir
    const q = .55 + .45 * S(t * 3) * .5 + m * .4; di(63, 62, .3 + S(t * 1.7) * .06, () => { P('M-4 6 L-5 52 H5 L4 6Z', '#a5673a', G, 2.2); el(0, -6, 12, 16, lg(-10, 0, 10, 0, '#d99a5b', '#a5673a'), G, 2.4); el(0, -6, 7, 11, '#c5874c'); cahaya(0, -8, 24, '#ffd76b', q * .85); bintang(0, -8, 9 + q * 4, '#fff7d0'); });
  }

  // ---------- Percik: naga sebesar teko ----------
  function percik(m, k, t, a) {
    const G = '#5a1626', kep = S(t * (a ? 7 : 2.6)) * (a ? .13 : .07);
    el(0, 0, 103, 103, rg(0, 10, 105, '#4a6f9c', '#22395e', '#0f1a30'));
    for (let i = 0; i < 9; i++) { const u = (t * .35 + i * .377) % 1, x = -85 + (i * 61) % 170 + S(t * 2 + i) * 4; g.save(); g.globalAlpha *= (1 - u) * .9; el(x, 95 - u * 180, 2.2, 2.2, i % 2 ? '#ffb347' : '#ff7d4d'); g.restore(); }
    g.save(); g.translate(0, 9 + S(t * 2) * 1.2 - m * 2); g.scale(1.09, 1.09);
    for (const s of [-1, 1]) di(s * 46, 48, s * (kep - .1), () => P(`M0 0 C${s * 14} -26 ${s * 34} -34 ${s * 52} -30 C${s * 48} -20 ${s * 50} -10 ${s * 54} 0 C${s * 44} -4 ${s * 38} 2 ${s * 38} 12 C${s * 28} 6 ${s * 20} 10 ${s * 16} 20Z`, '#ffb65c', G, 2.6));
    P('M-40 106 C-42 74 -26 58 0 58 C26 58 42 74 40 106Z', '#f0603f', G); P('M-22 106 C-24 80 -14 66 0 66 C14 66 24 80 22 106Z', '#ffe3ae');
    for (const s of [-1, 1]) di(s * 52, 2, s * (kep * 1.6 - .06), () => { P(`M0 -12 C${s * 12} -34 ${s * 26} -38 ${s * 38} -36 C${s * 32} -28 ${s * 32} -22 ${s * 40} -14 C${s * 32} -12 ${s * 30} -6 ${s * 34} 4 C${s * 22} 2 ${s * 10} 10 0 14Z`, '#ffc766', G, 2.6); P(`M${s * 5} -8 L${s * 28} -29 M${s * 6} -1 L${s * 29} -14 M${s * 6} 6 L${s * 24} 0`, null, '#e8743f', 2.6); });
    // api di ubun-ubun
    const f = S(t * 6) * 3, h = m * 10; cahaya(0, -66, 34, '#ff9a3d', .55 + m * .3);
    P(`M-15 -38 C-24 -56 ${-10 + f} -62 ${-8 + f} ${-78 - h} C0 -74 ${6 + f} -84 ${7 + f} ${-93 - h * .3} C18 -78 24 -58 15 -38Z`, lg(0, -92, 0, -38, '#ffd84a', '#ff7a2f'), G, 2.4); P(`M-7 -38 C-12 -52 ${-2 - f} -56 ${1 - f} ${-68 - h * .5} C10 -58 12 -48 7 -38Z`, '#fff3a6');
    for (const s of [-1, 1]) { P(`M${s * 19} -34 C${s * 22} -54 ${s * 32} -64 ${s * 46} ${s > 0 ? -66 : -70} ${s > 0 ? 'L45 -58 L49 -56' : ''} C${s * 46} -52 ${s * 44} -36 ${s * 38} -26Z`, lg(0, -68, 0, -28, '#fffbe8', '#e8c48b'), G, 2.6); P(`M${s * 26} -46 Q${s * 34} -44 ${s * 43} -44`, null, '#c79a5e', 2.4); }
    P('M-59 10 C-64 -48 64 -48 59 10 C60 44 36 65 0 65 C-36 65 -60 44 -59 10Z', lg(0, -40, 0, 66, '#ff9466', '#ee5540'), G, 2.8);
    P('M0 -31 l6 7 l-6 8 l-6 -8Z M-15 -29 l4 5 l-4 6 l-4 -6Z M15 -29 l4 5 l-4 6 l-4 -6Z', '#ffc766', '#c94330', 1.6);
    el(0, 43, 35, 20.5, lg(0, 24, 0, 64, '#ffe9bf', '#ffcf94')); pipi(-45, 32, 9, 6, '#ff2f55', .42); pipi(45, 32, 9, 6, '#ff2f55', .42);
    P('M-50 20 l3 3 l-3 3 M50 20 l-3 3 l3 3', null, '#c94330', 2);
    const o = { iris: ['#064f58', '#13a391', '#b8ffc9'], garis: G, celah: 1, kulit: '#fb8059', lirik: [S(t * .9) * 1.5, 0], tutup: .2, miring: 4.5 };
    mata(-27, 5, 18, 20, k, { ...o, sisi: -1 }); mata(27, 5, 18, 20, k, { ...o, sisi: 1 });
    const al = m * 2.5; P(`M-48 ${-20 - al} L-12 ${-9 + al * .3}`, null, G, 7.5); P(`M48 ${-20 - al} L12 ${-9 + al * .3}`, null, G, 7.5);
    P('M-8 30 q3 -3 5 1 M8 30 q-3 -3 -5 1', null, G, 3);
    if (!a) for (const s of [-1, 1]) { const u = (t * .5 + (s > 0 ? .5 : 0)) % 1; g.save(); g.globalAlpha *= .5 * (1 - u); el(s * (10 + u * 16), 28 - u * 14, 2 + u * 5, 2 + u * 5, '#f5f0ea'); g.restore(); }
    mulutA(0, 43, 20, m, { senyum: -5, garis: G, tinggi: 15, dalam: '#7a1226', gigi: (W, H) => { for (const s of [-1, 1]) P(`M${s * W * .78} 40 L${s * W * .42} 41 L${s * W * .55} 52Z`, '#ffffff'); }, bara: (W, H) => { if (m > .55) cahaya(0, 43 + H, W, '#ffb02e', (m - .55) * 1.8); }, diam: () => P('M8 41.500 L14 42.500 L10.500 50Z', '#ffffff', G, 1.6) });
    // syal mega mendung
    const sy = 'M-46 60 C-26 72 26 72 46 60 C56 70 52 84 42 88 C16 98 -16 98 -42 88 C-52 84 -56 70 -46 60Z'; P(sy, '#1b4fa3'); isi(sy, () => { for (const [x, y] of [[-34, 79], [0, 86], [34, 79]]) [[1, '#4a90e0'], [.72, '#a9d6ff'], [.42, '#ffffff']].forEach(([z, c]) => { el(x - 9 * z, y + 2, 7.5 * z, 6 * z, c); el(x, y - 2 * z, 9 * z, 8.5 * z, c); el(x + 9 * z, y + 2, 7.5 * z, 6 * z, c); }); }); P(sy, null, G);
    g.restore();
  }

  // ---------- Ki Gaung: roh gong tua ----------
  function gaung(m, k, t, a) {
    const G = '#14474c', al = (x, f) => S(t * 1.1 + f) * x;
    el(0, 0, 103, 103, rg(0, 0, 105, '#1d6a70', '#0e3843', '#071a22'));
    // gong + riak suara
    el(0, -8, 88, 88, rg(-20, -40, 130, '#ffe39a', '#d99a35', '#7c4a14'), '#5a3410', 3); el(0, -8, 78, 78, null, '#a96d1f', 2.5); el(0, -8, 70, 70, null, '#ffdf8e', 1.6);
    for (let i = 0; i < 24; i++) { const u = i / 24 * TAU + t * .05; el(C(u) * 83, -8 + S(u) * 83, 2.1, 2.1, '#fff0bd'); }
    for (let i = 0; i < 3; i++) { const u = (t * .4 + i / 3) % 1; g.save(); g.globalAlpha *= (1 - u) * (.25 + .65 * m * a); el(0, -8, 50 + u * 52, 50 + u * 52, null, '#eafffa', 3); g.restore(); }
    g.save(); g.translate(0, 3 + S(t * .9) * 2); g.scale(1.07, 1.07);
    // rambut asap
    for (const s of [-1, 1]) { P(`M${s * 20} -50 C${s * 66} -58 ${s * (74 + al(4, 0))} -14 ${s * (64 + al(3, 1))} 14 C${s * (60 + al(5, 2))} 40 ${s * (84 + al(5, 2.5))} 52 ${s * (72 + al(6, 3))} 82 C${s * 60} 72 ${s * 44} 74 ${s * 34} 50Z`, lg(0, -50, 0, 84, '#f4fffb', '#9ee9dc', '#4fb6b4'), G, 2.6); P(`M${s * 56} -26 C${s * 64} 0 ${s * 50} 22 ${s * (58 + al(3, 2))} 52`, null, '#6cc9c2', 2.4); }
    const bd = 'M-62 106 C-56 80 -30 70 0 70 C30 70 56 80 62 106Z'; P(bd, lg(0, 70, 0, 104, '#1f7f82', '#0d4550'), G); P('M-34 74 Q0 100 34 74', null, '#f2c04e', 5); el(0, 88, 7, 7, '#ffdf7d', '#8a5715', 2);
    P('M-49 -4 C-52 -48 52 -48 49 -4 C49 36 29 64 0 70 C-29 64 -49 36 -49 -4Z', lg(0, -40, 0, 70, '#f1fffa', '#a5eadb'), G, 2.8);
    // tanda pusaran di pipi
    g.save(); g.globalAlpha *= .6 + .4 * S(t * 1.8); for (const s of [-1, 1]) { P(`M${s * 42} 24 C${s * 32} 20 ${s * 26} 30 ${s * 33} 34 C${s * 39} 36 ${s * 40} 29 ${s * 35} 28`, null, '#15a79c', 2.8); el(s * 27, 42, 1.8, 1.8, '#15a79c'); } g.restore();
    const o = { iris: ['#6b3a06', '#d98a16', '#fff09a', '#3a1c02'], garis: G, kulit: '#d3f7ec', tutup: .3, miring: -3, lirik: [al(1.2, 0), 1.5] };
    mata(-23, 8, 17.5, 18, k, { ...o, sisi: -1 }); mata(23, 8, 17.5, 18, k, { ...o, sisi: 1 });
    P('M-2 24 Q-5 31 1 32', null, '#3a8f8b', 2.6);
    for (const s of [-1, 1]) { P(`M${s * 30} -34 C${s * 46} -30 ${s * 56} -8 ${s * 50} ${14 + al(2, s)} C${s * 48} ${30 + al(3, s)} ${s * 58} 40 ${s * (50 + al(4, s))} 58 C${s * 40} 44 ${s * 43} 26 ${s * 43} 8 C${s * 43} -10 ${s * 38} -24 ${s * 30} -34Z`, lg(0, -30, 0, 58, '#f4fffb', '#8fe0d4'), G, 2.2); P(`M${s * 8} ${-13 - m * 2} C${s * 18} -23 ${s * 32} -22 ${s * 42} ${-13 - m} C${s * 52} ${-6 + al(2, s)} ${s * 60} ${-6 + al(3, s)} ${s * 68} ${-14 + al(4, s)} C${s * 62} ${4 + al(3, s)} ${s * 48} 2 ${s * 38} ${-8 - m} C${s * 28} -15 ${s * 18} -15 ${s * 8} ${-13 - m * 2}Z`, '#ffffff', G, 2); }
    mulutA(0, 43, 13, m, { senyum: 5, garis: G, tinggi: 13, dalam: '#0f4a54', lidah: '#6fd3c9' });
    const jy = m * 5; P(`M-9 ${60 + jy} C-13 ${74 + jy} ${-6 + al(4, 1)} 84 ${al(6, 2)} 98 C${10 + al(3, 1)} 84 13 ${74 + jy} 9 ${60 + jy} Q0 ${66 + jy} -9 ${60 + jy}Z`, lg(0, 60, 0, 98, '#ffffff', '#9ee9dc'), G, 2.2);
    // ikat kepala parang + pencu gong
    P(`M-34 -48 C-34 -74 ${-16 + al(4, 0)} -72 ${-6 + al(6, 1)} -92 C6 -84 ${20 + al(4, 2)} -78 34 -48Z`, lg(0, -92, 0, -46, '#e9fff9', '#8fe0d4'), G, 2.6);
    const ik = 'M-52 -16 C-52 -40 -38 -58 0 -58 C38 -58 52 -40 52 -16 C38 -34 18 -38 0 -38 C-18 -38 -38 -34 -52 -16Z'; P(ik, '#5b2f1a'); isi(ik, () => { for (let i = -8; i < 9; i++) { P(`M${i * 9 - 8} -10 q10 -10 6 -22 q-3 -12 12 -26`, null, '#f0b95a', 3.2); el(i * 9 + 4, -38, 1.6, 1.6, '#fff0c4'); } }); P(ik, null, G, 2.6);
    cahaya(0, -47, 26, '#ffd76b', .45 + .5 * m); el(0, -47, 12, 12, rg(-3, -51, 16, '#fff8d8', '#f0b63f', '#a3681a'), '#6b3f10', 2.4); el(0, -47, 4.6, 4.6, '#fff3bf', '#a3681a', 1.6);
    g.restore();
    for (let i = 0; i < 6; i++) { const x = C(t * .5 + i * 1.7) * (70 + i * 4), y = S(t * .7 + i * 2.3) * 60 + 20; cahaya(x, y, 6, '#d8ffb0', .55 + .4 * S(t * 3 + i * 2)); }
  }

  // ---------- Kang Kencur: peracik jamu ajaib ----------
  function kencur(m, k, t, a) {
    const G = '#3b2418', go = S(t * 2.4) * .03 * (a ? 1.6 : 1);
    el(0, 0, 103, 103, rg(0, 0, 105, '#c9793a', '#74401f', '#2e180d'));
    ln(-100, -34, 100, -34, '#5a2f16', 5); [[-84, '#8fd8ff'], [-66, '#ff9fc4'], [70, '#c9a2ff'], [87, '#a5f08c']].forEach(([x, c], i) => { rr(x - 7, -58, 14, 22, 5, c + 'b0', '#3b1f0e', 2); rr(x - 3, -66, 6, 9, 2, '#d9b27a', '#3b1f0e', 1.6); });
    g.save(); g.translate(0, 6 + S(t * 2.1) * 1.2 - m * 2); g.rotate(go); g.scale(1.09, 1.07);
    // tunas di kepala
    di(2, -62, S(t * 2.6) * .12, () => { for (const s of [-1, 1]) { di(0, 0, s * .75, () => { P('M0 0 C-15 -10 -13 -30 0 -40 C13 -30 15 -10 0 0Z', lg(0, -40, 0, 0, '#b8f26a', '#3f9e3b'), G, 2.4); P('M0 -4 V-31', null, '#e6ffb0', 2); }); } el(0, -13, 5, 7, '#ffffff', G, 2); el(0, -10, 2.4, 3.4, '#b36be8'); });
    P('M-52 34 C-72 14 -70 -34 -44 -54 C-20 -74 24 -74 46 -54 C70 -34 72 14 52 34Z', lg(0, -70, 0, 30, '#35624a', '#1c3a31'), G, 2.8);
    const bj = 'M-72 106 C-66 76 -34 66 0 66 C34 66 66 76 72 106Z'; P(bj, '#3f7f5b'); isi(bj, () => { for (let i = -9; i < 10; i++) ln(i * 8.500, 60, i * 8.500, 106, i % 2 ? '#f3dca0' : '#1f4d39', i % 2 ? 1.8 : 3); }); P(bj, null, G); P('M-20 68 L0 88 L20 68', '#d58f5e', G, 2.6);
    for (const s of [-1, 1]) { el(s * 51, 12, 8, 11, '#e2a070', G, 2.6); P(`M${s * 53} 7 q${s * -5} 4 ${s * -1} 9`, null, '#a86540', 2); } el(-53, 25, 3.4, 3.4, '#ffd34d', G, 1.6);
    P('M-50 0 C-53 -44 53 -44 50 0 C50 32 28 60 8 67 Q0 70 -8 67 C-28 60 -50 32 -50 0Z', lg(0, -40, 0, 68, '#f6c79a', '#dc9a68'), G, 2.8);
    pipi(-34, 32, 9, 5.5, '#f2603f', .45); pipi(34, 32, 9, 5.5, '#f2603f', .45);
    di(-37, 41, -.35, () => { rr(-8, -5, 16, 10, 2.5, '#fff4d8', '#b98a5a', 1.8); el(-3.500, 0, .9, .9, '#c9a06e'); el(0, 0, .9, .9, '#c9a06e'); el(3.500, 0, .9, .9, '#c9a06e'); });
    const o = { iris: ['#1d4a12', '#5aa51d', '#f0ff8a'], garis: G, kulit: '#efb888', lirik: [S(t * 1.3) * 2, S(t * .8) * .8] };
    mata(-23, 9, 16.5, 19, k, { ...o, sisi: -1 }); mata(23, 9, 16.5, 19, k, { ...o, sisi: 1 });
    const ab = m * 3 + S(t * 3) * .7 * a, alis = () => { P(`M-37 ${-11 - ab} Q-25 ${-21 - ab} -11 ${-13 - ab}`, null, '#1c3a31', 5.2); P(`M37 ${-14 - ab} Q25 ${-25 - ab} 11 ${-15 - ab}`, null, '#1c3a31', 5.2); };
    P('M-2 28 Q3 31 4 27', null, '#a5603b', 2.8);
    mulutA(0, 40, 23, m, { senyum: 11, garis: G, tinggi: 17, gigi: (W, H) => rr(-W * .8, 36, W * 1.6, 5 + H * .2, 3, '#ffffff') });
    P('M-4 60 Q0 56.500 4 60 L0 66Z', '#1c3a31');
    // poni + ikat kepala truntum
    P('M-55 6 C-60 -30 -40 -52 0 -52 C40 -52 60 -30 55 6 C50 -4 47 -14 45 -25 L38 -19 L30 -33 L18 -25 L6 -36 L-8 -24 L-20 -35 L-32 -20 L-42 -26 C-46 -14 -50 -4 -55 6Z', '#3a6b54', G, 2.6); alis();
    const ik = 'M-60 -20 C-56 -34 -30 -46 0 -46 C30 -46 56 -34 60 -20 L58 -36 C46 -56 26 -64 0 -64 C-26 -64 -46 -56 -58 -36Z'; P(ik, '#c8472f'); isi(ik, () => { for (let i = -7; i < 8; i++) for (let j = 0; j < 4; j++) { const x = i * 11 + (j % 2) * 5.500, y = -62 + j * 9; bintang(x, y, 4.600, '#ffe0a0'); } }); P(ik, null, G, 2.6);
    di(58, -32, .2 + S(t * 2.2) * .1, () => { P('M0 0 C12 -16 26 -14 28 -6 C22 0 12 4 0 0Z', '#e05a3c', G, 2.4); P('M0 0 C14 2 24 12 20 22 C10 18 2 10 0 0Z', '#c8472f', G, 2.4); el(0, 0, 5.500, 5.500, '#ffd166', G, 2); });
    g.restore();
    // botol ramuan
    di(61, 63, -.12 + S(t * 1.9) * .07, () => {
      cahaya(0, 4, 40, '#9dff6b', .4 + .4 * m); rr(-6, -33, 12, 17, 3, '#e9fbffcc', G, 2.2); rr(-7, -40, 14, 9, 3, '#c98a4e', G, 2.2); el(0, 4, 22, 22, '#dff8ffcc', G, 2.6);
      g.save(); g.beginPath(); g.arc(0, 4, 19.500, 0, TAU); g.clip(); P(`M-24 ${-1 + S(t * 3) * 2} Q-10 ${-6 - S(t * 3) * 3} 0 -1 T24 ${-1 - S(t * 3) * 2} V30 H-24Z`, lg(0, -4, 0, 26, '#d4ff70', '#3fbf5a')); for (let i = 0; i < 5; i++) { const u = (t * .6 + i * .23) % 1; el(-12 + i * 6, 22 - u * 24, 1.6 + i % 3 * .8, 1.6 + i % 3 * .8, '#ffffffcc'); } g.restore();
      P('M-13 -4 Q-15 6 -10 13', null, '#ffffffdd', 3.4);
    });
    for (let i = 0; i < 3; i++) { const u = (t * .5 + i / 3) % 1; g.save(); g.globalAlpha *= (1 - u) * (.4 + .5 * a); bintang(60 + S(t * 2 + i * 2) * 8, 18 - u * 34, 5 * (1 - u * .5), '#e6ff9a'); g.restore(); }
  }
  return { serundeng, percik, gaung, kencur };
})());
