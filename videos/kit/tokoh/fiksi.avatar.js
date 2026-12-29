// Paket fiksi: Ruji-12, Dr. Dentum, Detektif Hening, Mbah Lodeh. Semua tokoh ciptaan baru.
(() => {
const PT = {}, S = (d, f, st, lw = 2) => { const p = PT[d] || (d.length < 420 && Object.keys(PT).length < 400 ? (PT[d] = new Path2D(d)) : new Path2D(d)); if (f) { g.fillStyle = f; g.fill(p); } if (st) { g.strokeStyle = st; g.lineWidth = lw; g.lineJoin = g.lineCap = 'round'; g.stroke(p); } return p; };
const isi = (G, st) => { st.forEach((c, i) => Array.isArray(c) ? G.addColorStop(c[0], c[1]) : G.addColorStop(i / (st.length - 1), c)); return G; };
const LG = (x1, y1, x2, y2, ...st) => isi(g.createLinearGradient(x1, y1, x2, y2), st), RG = (x, y, r, ...st) => isi(g.createRadialGradient(x, y, 0, x, y, r), st);
const el = (x, y, a, b, f, st, lw = 2, rot = 0) => { g.beginPath(); g.ellipse(x, y, a, b, rot, 0, 7); if (f) { g.fillStyle = f; g.fill(); } if (st) { g.strokeStyle = st; g.lineWidth = lw; g.stroke(); } };
const di = (x, y, rot, fn, sx = 1, sy = 1) => { g.save(); g.translate(x, y); g.rotate(rot); g.scale(sx, sy); fn(); g.restore(); };
const potong = (d, fn) => { g.save(); g.clip(PT[d] || new Path2D(d)); fn(); g.restore(); };
const alfa = (a, fn) => { const o = g.globalAlpha; g.globalAlpha = o * a; fn(); g.globalAlpha = o; };

// Mata anime. arah = 1: sudut luar di kanan. lid = kelopak turun 0..1
function mata(x, y, o) {
  const { w, h, c, lid = 0, arah = 1, dx = 0, dy = 0, ir = .74, pu = .42, garis = '#2a1b2e', tebal = 4.5, lentik = 1, kedip = 0, senang = 0 } = o;
  g.save(); g.translate(x, y); g.scale(arah, 1);
  if (kedip > .5) {
    S(senang ? `M ${-w} ${h * .35} Q 0 ${-h * .55} ${w} ${h * .35}` : `M ${-w} ${h * .1} Q 0 ${h * .75} ${w} ${h * .05}`, null, garis, tebal);
    if (lentik) S(`M ${w * .95} ${h * .08} l ${5 * lentik} ${2 * lentik} M ${w * .62} ${h * .36} l ${4 * lentik} ${4 * lentik}`, null, garis, tebal * .6);
    g.restore(); return;
  }
  const T = -h * (1 - lid * 1.15), at = `M ${-w} ${T * .1} C ${-w * .8} ${T * 1.12} ${w * .62} ${T * 1.25} ${w} ${T * .32}`, b = `${at} C ${w * 1.02} ${h * .55} ${w * .62} ${h} 0 ${h} C ${-w * .62} ${h} ${-w * .95} ${h * .55} ${-w} ${T * .1} Z`;
  const p = new Path2D(b); g.fillStyle = LG(0, T, 0, h, '#dfe5f3', '#ffffff', '#f3f6ff'); g.fill(p); g.save(); g.clip(p);
  const X = dx * arah, a = w * ir, v = h * ir * 1.12;
  el(X, dy, a, v, LG(0, dy - v, 0, dy + v, c[0], c[1], c[2])); el(X, dy, a, v, null, c[0], 1.8);
  el(X, dy + v * .55, a * .62, v * .32, c[3] || 'rgba(255,255,255,.35)');
  el(X, dy, a * pu, v * pu * 1.05, c[4] || '#1a0f1f');
  g.fillStyle = 'rgba(30,16,50,.22)'; g.fill(new Path2D(`${at} L ${w} ${T * .32 + h * .22} C ${w * .62} ${T * 1.25 + h * .3} ${-w * .8} ${T * 1.12 + h * .3} ${-w} ${T * .1 + h * .2} Z`));
  el(X - a * .36 * arah, dy - v * .4, a * .33, v * .27, '#fff'); el(X + a * .4 * arah, dy + v * .38, a * .16, v * .13, 'rgba(255,255,255,.9)');
  g.restore();
  S(at, null, garis, tebal); if (lentik) S(`M ${w * .98} ${T * .32} l ${5.5 * lentik} ${-4 * lentik} M ${w * .8} ${T * .72} l ${4.5 * lentik} ${-4.5 * lentik}`, null, garis, tebal * .6);
  S(`M ${-w * .4} ${h * .98} Q ${w * .25} ${h * 1.08} ${w * .72} ${h * .72}`, null, garis, 1.4);
  g.restore();
}
// Rongga mulut dengan gigi dan lidah; d = path tertutup
const rongga = (d, y1, y2, gigi, lidah) => { const p = new Path2D(d); g.fillStyle = LG(0, y1, 0, y2, '#5a1526', '#8c2436'); g.fill(p); g.save(); g.clip(p); if (lidah) el(0, y2 - 1, lidah, (y2 - y1) * .42, '#ff8a8f'); if (gigi) { g.fillStyle = '#fff'; g.fillRect(-60, y1 - 8, 120, 8 + gigi); } g.restore(); g.strokeStyle = '#4a1420'; g.lineWidth = 2.2; g.lineJoin = 'round'; g.stroke(p); };

/* ---------- RUJI-12: robot magang yang terlalu harfiah ---------- */
function ruji(m, k, t, u) {
  g.fillStyle = LG(0, -100, 0, 100, '#12314f', '#0c1c33', '#1b1535'); g.fillRect(-110, -110, 220, 220);
  alfa(.35, () => { for (let i = -5; i <= 5; i++) ln(i * 22, -110, i * 22, 110, '#1f5f86', 1); for (let i = -4; i <= 5; i++) ln(-110, i * 22 + (t * 6) % 22, 110, i * 22 + (t * 6) % 22, '#1f5f86', 1); });
  el(0, 0, 98, 98, RG(0, 0, 98, 'rgba(116,215,255,.30)', 'rgba(116,215,255,0)'));
  const by = Math.sin(t * 1.9) * 1.1;
  S('M -66 112 Q -62 80 -32 78 L 32 78 Q 62 80 66 112 Z', LG(0, 78, 0, 105, '#ffe9c9', '#d9b48c'), '#5b3a3a', 3); rr(-19, 62, 38, 20, 5, '#4a5878', '#28324d', 2.5); ln(-17, 72, 17, 72, '#7f90b8', 2);
  g.save(); g.translate(0, by); g.rotate(Math.sin(t * 1.3) * .015 + (u ? .035 * Math.sin(t * 2.7) : 0));
  // antena roda berjeruji (ruji)
  S('M 0 -56 q -7 -3 0 -6 q 7 -3 0 -6 q -7 -3 0 -6', null, '#5b6b8f', 3.5);
  rr(-11, -64, 22, 9, 4, '#ff7a59', '#5b3a3a', 2.6);
  di(0, -83, t * (u ? 2.6 : .7), () => { el(0, 0, 13.5, 13.5, '#24304e', '#ff7a59', 4.5); for (let i = 0; i < 6; i++) { g.save(); g.rotate(i * Math.PI / 3); ln(0, 0, 0, -11.5, '#ffe9c9', 2.2); g.restore(); } bulat(0, 0, 3.8, '#ffd166'); });
  // baut di kiri, telinga kertas yang ditempel selotip di kanan
  S('M -92 -4 L -78 -14 L -64 -6 L -64 24 L -78 32 L -92 22 Z', LG(-92, 0, -64, 0, '#8ea0c4', '#5b6b8f'), '#28324d', 3); ln(-85, 9, -72, 9, '#28324d', 3.5);
  di(76, 7, .12 + m * .1, () => { S('M -10 -18 C 4 -30 22 -20 19 -2 C 17 8 10 10 8 20 C 5 30 -8 28 -10 18 Z', LG(0, -24, 0, 26, '#ffd9bf', '#f5a98a'), '#8a4b3c', 2.8); S('M -2 -11 C 6 -16 13 -8 9 0 C 6 5 1 5 2 13', null, '#c4735b', 2.6); });
  // kepala
  rr(-71, -57, 142, 125, 33, LG(0, -57, 0, 68, '#fff6e3', '#ffe4bd', '#e0b88c'), '#5b3a3a', 3.5);
  g.save(); g.beginPath(); g.roundRect(-71, -57, 142, 125, 33); g.clip(); S('M -71 44 Q 0 64 71 44 L 71 70 L -71 70 Z', '#ff7a59'); S('M -58 -34 Q -52 -50 -32 -51', null, 'rgba(255,255,255,.95)', 5); g.restore(); rr(-71, -57, 142, 125, 33, null, '#5b3a3a', 3.5);
  di(68, 2, -.5, () => { rr(-13, -5, 24, 10, 1, 'rgba(255,240,170,.88)', 'rgba(150,120,50,.5)', 1); });
  // layar
  rr(-59, -21, 118, 79, 25, LG(0, -21, 0, 58, '#0d1a36', '#142c55'), '#33425f', 5);
  g.save(); g.beginPath(); g.roundRect(-57, -19, 114, 75, 23); g.clip(); alfa(.16, () => { for (let y = -18; y < 58; y += 5) ln(-60, y, 60, y, '#74d7ff', 1); });
  const lirik = Math.sin(t * .8) * 2.2, hh = 18 + m * 3.5;
  for (const s of [-1, 1]) {
    const x = s * 27 + lirik, y = 11; el(x, y, 27, 27, RG(x, y, 27, 'rgba(80,215,255,.38)', 'rgba(80,215,255,0)'));
    if (k > .5) { rr(x - 15, y + 2, 30, 6, 3, '#8ff0ff'); continue; }
    rr(x - 14.5, y - hh, 29, hh * 2, 11, LG(0, y - hh, 0, y + hh, '#2aa9ff', '#5fe3ff', '#d8fff6')); rr(x - 6.5, y - 9, 13, 19, 5, '#0d2a55'); rr(x - 10, y - hh + 4.5, 9.5, 9.5, 2.5, '#fff'); rr(x + 4, y + 6, 5, 5, 1.5, 'rgba(255,255,255,.92)');
  }
  // alis layar: satu datar, satu naik (bingung)
  if (k < .5) { di(-27 + lirik, -11 - m * 3, -.1, () => rr(-13, -2, 26, 4, 2, '#ffd166')); di(27 + lirik, -13.5 - m * 3, .2, () => rr(-13, -2, 26, 4, 2, '#ffd166')); }
  // mulut: batang ekualiser
  if (m > .06) for (let i = -4; i <= 4; i++) { const hb = 5 + m * 22 * (1 - Math.abs(i) * .17) * (.66 + .34 * Math.sin(t * 21 + i * 2.1)); rr(i * 7.6 - 2.8, 44 - hb / 2, 5.6, hb, 2.6, i % 2 ? '#5fe3ff' : '#ffd166'); }
  else S('M -13 43 L 8 43 L 13 39', null, '#5fe3ff', 4);
  alfa(.13, () => S('M -60 -22 L -22 -22 L -52 60 L -80 60 Z', '#fff')); g.restore();
  // stiker nama benda di dahi
  di(1, -38, -.07, () => { rr(-32, -11, 64, 23, 2.5, 'rgba(90,50,30,.28)'); rr(-33, -13, 64, 23, 2.5, LG(0, -13, 0, 10, '#fff07a', '#ffd83d'), '#8a6a10', 1.4); g.fillStyle = '#2a1c12'; g.font = '900 19px "Arial Black", Arial, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText('DAHI', -1, -.5); });
  g.restore();
}

/* ---------- DR. DENTUM: ilmuwan yang merayakan kegagalan ---------- */
function jabrik(cx, cy, daftar, dasar) { let d = ''; daftar.forEach(([a, r, sapu = 0], i) => { const A = a * Math.PI / 180, n = daftar[i + 1], px = cx + Math.cos(A + sapu) * r, py = cy + Math.sin(A + sapu) * r; if (!i) d = `M ${cx + Math.cos(A - .16) * dasar} ${cy + Math.sin(A - .16) * dasar}`; const B = n ? (a + n[0]) / 2 * Math.PI / 180 : A + .16; d += ` Q ${cx + Math.cos(A - .1) * (dasar + (r - dasar) * .5)} ${cy + Math.sin(A - .1) * (dasar + (r - dasar) * .5)} ${px} ${py} Q ${cx + Math.cos(A + .13) * (dasar + (r - dasar) * .4)} ${cy + Math.sin(A + .13) * (dasar + (r - dasar) * .4)} ${cx + Math.cos(B) * dasar} ${cy + Math.sin(B) * dasar}`; }); return d; }
function dentum(m, k, t, u) {
  g.fillStyle = LG(0, -100, 0, 100, '#0f4a56', '#1d7c78', '#123044'); g.fillRect(-110, -110, 220, 220);
  el(0, 0, 105, 105, RG(-10, -20, 105, 'rgba(255,236,150,.8)', 'rgba(255,214,110,.35)', 'rgba(255,214,110,0)'));
  alfa(.5, () => { for (let i = 0; i < 9; i++) { const a = i * .698 + t * .05; S(`M ${Math.cos(a) * 62} ${Math.sin(a) * 62} L ${Math.cos(a - .05) * 130} ${Math.sin(a - .05) * 130} L ${Math.cos(a + .07) * 130} ${Math.sin(a + .07) * 130} Z`, 'rgba(255,214,120,.35)'); } });
  // jas lab
  S('M -84 112 C -76 84 -48 74 -24 68 L 24 68 C 48 74 76 84 84 112 Z', LG(0, 68, 0, 105, '#ffffff', '#cfd8ea'), '#3a2435', 3); S('M -17 60 L 17 60 L 20 84 L 0 98 L -20 84 Z', '#e59b74', '#3a2435', 2.5); S('M -24 68 L -4 100 L -34 104 Z M 24 68 L 4 100 L 34 104 Z', '#eef3fc', '#3a2435', 2.5); el(-55, 92, 7, 5, '#5b4038'); el(-55, 92, 4, 2.6, '#1c1420');
  const by = Math.sin(t * 2.3) * 1.3 - m * 1.2; g.save(); g.translate(0, by); g.rotate(Math.sin(t * 1.7) * .02 + (u ? Math.sin(t * 5.2) * .022 : 0));
  // rambut belakang: tersapu ledakan ke kanan atas
  const go = Math.sin(t * 2.1) * 1.5 + m * 3;
  const D1 = jabrik(0, -8, [[164, 74], [184, 84, .06], [204, 88, .1], [222, 92, .12], [240, 96 + go, .14], [258, 94, .16], [276, 98 + go, .16], [294, 94, .17], [312, 99 + go, .17], [330, 95, .17], [350, 94 + go, .15], [369, 82, .12]], 64);
  S(D1, RG(0, -6, 100, [0, '#ffa844'], [.64, '#ff8330'], [.8, '#ee5a2c'], [.91, '#8a2c36'], [1, '#33192c']), '#3a1526', 3);
  // telinga, wajah
  for (const s of [-1, 1]) di(s * 57, 14, s * .12, () => { el(0, 0, 9, 14, '#f0ab82', '#3a1d28', 2.8); S(`M ${s * 2} -6 Q ${s * 6} 0 0 6`, null, '#b96a50', 2); });
  const W = 'M -56 -18 C -59 20 -50 46 -26 65 Q 0 79 26 65 C 50 46 59 20 56 -18 C 52 -66 -52 -66 -56 -18 Z'; S(W, LG(0, -50, 0, 74, '#ffd3a8', '#ffc597', '#f0a077'), '#3a1d28', 3);
  potong(W, () => { alfa(.5, () => { el(-40, 38, 15, 8, '#ff7f66'); el(40, 38, 15, 8, '#ff7f66'); }); g.fillStyle = 'rgba(70,40,50,.42)'; el(0, 70, 46, 24, 'rgba(120,70,70,.22)'); S('M 37 27 L 49 20 M 38 34 L 53 25 M 43 38 L 52 32', null, 'rgba(60,40,52,.5)', 4.2); S('M -48 40 L -38 46 M -46 47 L -37 52', null, 'rgba(60,40,52,.45)', 4); g.fillStyle = 'rgba(170,70,50,.28)'; g.fillRect(-60, -62, 120, 34); });
  // mata melotot
  const lx = Math.sin(t * 1.1) * 1.4;
  mata(-23, 7, { w: 18, h: 20 + m * 1.5, c: ['#0b5d57', '#17b39a', '#b6ff9e'], arah: -1, dx: lx, ir: .62, pu: .4, garis: '#3a1526', lentik: 0, kedip: k, senang: 1 });
  mata(23, 7, { w: 18, h: 21.5 + m * 1.5, c: ['#0b5d57', '#17b39a', '#b6ff9e'], arah: 1, dx: lx, ir: .5, pu: .36, garis: '#3a1526', lentik: 0, kedip: k, senang: 1 });
  // alis kanan-gambar hilang: diganti plester
  S(`M -43 ${-16 - m * 4} Q -32 ${-31 - m * 5} -9 ${-20 - m * 2} Q -27 ${-20 - m * 4} -43 ${-16 - m * 4} Z`, '#e2502a', '#3a1526', 2.4);
  di(27, -22 - m * 3, .2, () => { rr(-15, -5, 30, 10, 5, '#ffe3bd', '#a86a4c', 1.8); rr(-5, -5, 10, 10, 1, '#f4c793'); for (const q of [-10, 10]) { bulat(q, -1.6, .9, '#c98d66'); bulat(q, 1.8, .9, '#c98d66'); } });
  S('M -2 24 L 4 31 L -3 32', null, '#b5614a', 2.6); S('M -21 31 Q -31 33 -33 41 M 21 31 Q 31 33 33 41 M -45 1 L -51 -2 M -46 7 L -52 7 M 45 1 L 51 -2 M 46 7 L 52 7', null, '#c9775a', 2);
  // seringai -> teriak
  if (m > .08) { const y2 = 45 + m * 22; rongga(`M -26 40 Q 0 45 26 40 C 27 ${44 + m * 12} 14 ${y2} 0 ${y2} C -14 ${y2} -27 ${44 + m * 12} -26 40 Z`, 40, y2, 7, 13); }
  else { const q = 'M -26 41 Q 0 47 26 41 Q 20 56 0 56 Q -20 56 -26 41 Z'; S(q, '#fff', '#4a1420', 2.6); potong(q, () => { S('M -24 49 Q 0 53 24 49 M -13 40 V 58 M 0 40 V 58 M 13 40 V 58', null, '#c7b9c6', 1.3); }); }
  S('M -31 38 Q -29 41 -26 41 M 31 38 Q 29 41 26 41', null, '#8a3f34', 2.2);
  di(0, m * 5, 0, () => S('M -9 62 Q 0 66 9 62 Q 8 74 1 82 Q -7 75 -9 62 Z', '#ff7a2e', '#3a1526', 2.2));
  // kacamata pelindung di dahi, satu lensa retak
  S('M -57 -31 Q 0 -57 57 -31 L 57 -42 Q 0 -70 -57 -42 Z', '#5a3a2e', '#2a1620', 2.5);
  for (const s of [-1, 1]) di(s * 23, -48, s * .12, () => { el(0, 0, 20, 17, LG(0, -17, 0, 17, '#ffe08a', '#c98324'), '#3a1d1a', 3); el(0, 0, 14, 11.5, LG(-10, -10, 10, 10, '#c7fff2', '#36c6c0', '#0e6c86'), '#5a3a14', 2); S('M -8 -3 Q -5 -8 1 -8', null, '#fff', 3); if (s > 0) S('M 3 -11 L 0 -3 L 7 1 L 2 10 M 0 -3 L -8 2', null, '#0d3440', 1.8); }); S('M -4 -51 L 4 -51', null, '#c98324', 6);
  // jambul depan di atas tali
  S('M -56 -34 Q -50 -64 -18 -72 Q -26 -64 -24 -60 Q -6 -76 20 -74 Q 8 -68 9 -62 Q 34 -76 54 -58 Q 60 -48 57 -34 Q 48 -58 22 -64 Q 0 -70 -22 -64 Q -46 -58 -56 -34 Z', LG(0, -76, 0, -34, '#ffc061', '#ff8a34', '#e2502a'), '#3a1526', 2.5); S('M 14 -65 Q 34 -73 51 -58 Q 56 -50 55 -42 Q 44 -60 14 -65 Z', '#fff3e0');
  g.restore();
  // asap dari ujung rambut
  for (let i = 0; i < 5; i++) { const f = (t * .35 + i * .2) % 1; alfa(.85 * Math.sin(f * Math.PI), () => { const x = -50 + i * 26 + Math.sin(f * 5 + i) * 5, y = -72 - f * 22, r = 4 + f * 6; g.beginPath(); for (const [a, b, c] of [[-1, 0, 1], [1, .1, .9], [0, -.8, 1.15]]) { g.moveTo(x + a * r + c * r, y + b * r); g.arc(x + a * r, y + b * r, c * r, 0, 7); } g.fillStyle = '#f7f3f8'; g.fill(); }); }
}

/* ---------- DETEKTIF HENING: memecahkan kasus dari bunyi yang tidak ada ---------- */
function hening(m, k, t, u) {
  g.fillStyle = LG(0, -100, 0, 100, '#1c1440', '#3a2468', '#141029'); g.fillRect(-110, -110, 220, 220);
  el(52, -30, 60, 60, RG(52, -30, 60, 'rgba(255,110,190,.42)', 'rgba(255,110,190,0)')); el(-60, 10, 60, 60, RG(-60, 10, 60, 'rgba(90,200,255,.32)', 'rgba(90,200,255,0)'));
  alfa(.4, () => { for (let i = 0; i < 16; i++) { const x = -105 + i * 14, y = ((i * 57 + t * 95) % 240) - 120; ln(x, y, x - 4, y + 20, '#a9c6ff', 1.4); } });
  const by = Math.sin(t * 1.2) * .8; g.save(); g.translate(0, by); g.rotate(Math.sin(t * .8) * .014 - .02);
  // rambut belakang asimetris: panjang di kiri, pendek di kanan
  S('M -4 -84 C -60 -86 -80 -36 -75 18 C -73 48 -72 66 -60 90 C -48 84 -38 74 -34 58 L 40 46 C 50 54 58 56 66 52 C 73 36 76 14 74 -8 C 74 -56 46 -86 -4 -84 Z', LG(0, -80, 0, 90, '#2b2a63', '#23214f', '#3d3a86'), '#120e2b', 3);
  // leher, kerah tinggi mantel
  S('M -15 56 L 15 56 L 18 96 L -18 96 Z', '#e8b79f'); S('M -15 62 Q 0 74 15 62 L 15 70 Q 0 80 -15 70 Z', 'rgba(120,50,80,.35)'); S('M -20 80 Q 0 88 20 80 L 26 110 L -26 110 Z', '#1f1c3f', '#120e2b', 2.5);
  // wajah
  const W = 'M -51 -16 C -54 20 -43 46 -13 67 Q 0 75 13 67 C 43 46 54 20 51 -16 C 48 -62 -48 -62 -51 -16 Z';
  di(52, 16, 0, () => { el(0, 0, 7, 12, '#f3c4ab', '#5a2a45', 2.5); }); S(W, LG(0, -50, 0, 72, '#ffe6d6', '#fddac6', '#f2b9a2'), '#4a2140', 2.8);
  potong(W, () => { alfa(.34, () => { el(-34, 34, 12, 6, '#ff7f8e'); el(34, 34, 12, 6, '#ff7f8e'); }); S('M -54 -60 L 54 -60 L 52 -8 Q 10 -20 -14 -8 Q -40 2 -52 22 Z', 'rgba(110,60,120,.24)'); });
  // mata setengah tertutup
  const lx = Math.sin(t * .55) * 2.2, I = ['#6a2a10', '#e08a1e', '#ffe07a', 'rgba(255,250,200,.55)'];
  mata(-24, 11, { w: 17, h: 16.5, c: I, lid: .3 - m * .06, arah: -1, dx: lx, dy: 1, ir: .7, pu: .4, garis: '#1c1238', tebal: 5, lentik: 1.15, kedip: k });
  mata(24, 11, { w: 17, h: 16.5, c: I, lid: .3 - m * .06, arah: 1, dx: lx, dy: 1, ir: .7, pu: .4, garis: '#1c1238', tebal: 5, lentik: 1.15, kedip: k });
  if (k < .5) for (const s of [-1, 1]) S(`M ${s * 12} -4 Q ${s * 26} -10 ${s * 39} -1`, null, 'rgba(120,60,90,.5)', 1.6);
  bulat(-33, 34, 1.9, '#4a2140');
  S('M 1 28 L 3 33 L -1 34', null, '#b06a68', 2.1);
  // mulut kecil, senyum sebelah
  if (m > .08) { const y2 = 49 + m * 13, w = 10 + m * 2.5; rongga(`M ${-w} 47 Q 0 44 ${w + 1} 45.5 C ${w} ${47 + m * 9} ${w * .5} ${y2} 0 ${y2} C ${-w * .5} ${y2} ${-w} ${48 + m * 8} ${-w} 47 Z`, 45, y2, m > .3 ? 3 : 0, 6); } else S('M -10 49 Q 2 52 12 45.5', null, '#8a3350', 3.2);
  S(`M -5 ${55 + m * 13} Q 0 ${57 + m * 13} 5 ${55 + m * 13}`, null, 'rgba(180,90,90,.5)', 1.8);
  // poni menyapu dari belahan kanan
  const H1 = 'M 20 -74 C -20 -78 -62 -58 -66 -4 C -68 26 -64 46 -56 64 C -56 40 -56 18 -46 2 C -45 10 -44 14 -42 17 C -38 -4 -26 -16 -10 -24 C -14 -16 -15 -12 -15 -7 C -2 -22 14 -30 30 -36 C 44 -24 52 -8 54 14 C 58 26 60 34 62 42 C 70 20 70 -10 62 -36 C 54 -60 40 -72 20 -74 Z';
  S(H1, LG(0, -74, 0, 60, '#34337a', '#2a2866', '#4b48a4'), '#120e2b', 2.8);
  potong(H1, () => { S('M 6 -60 C -30 -50 -52 -22 -56 40 L -48 26 C -46 -10 -28 -38 12 -50 Z', '#d9d4ff'); S('M 6 -60 C -30 -50 -52 -22 -56 40', null, '#9d95ee', 1.6); alfa(.75, () => { S('M -64 -14 Q -40 -36 -4 -38 Q 34 -40 66 -18', null, '#7f86ea', 5); S('M -20 -39 Q 6 -42 26 -37', null, '#c9d0ff', 3); }); S('M 26 -60 C 46 -46 56 -26 60 10', null, '#1b1945', 2); });
  // alis tipis, satu terangkat
  S(`M -36 -9 Q -24 -14 -11 -8`, null, '#1c1238', 3); S(`M 11 ${-12 - m * 2} Q 26 ${-23 - m * 3} 40 ${-12 - m * 2}`, null, '#1c1238', 3);
  // monokel penganalisis gelombang
  el(25, 11, 24, 24, 'rgba(90,225,255,.10)'); g.save(); g.beginPath(); g.arc(25, 11, 23, 0, 7); g.clip(); el(25, 27, 26, 9, 'rgba(24,20,70,.42)'); g.beginPath(); for (let x = 0; x <= 46; x += 1.5) { const a = (1.2 + m * 7) * Math.sin(x / 46 * Math.PI), y = 27.5 + a * Math.sin(x * .62 + t * 13) * (.6 + .4 * Math.sin(x * .23 + t * 5)); x ? g.lineTo(2 + x, y) : g.moveTo(2 + x, y); } g.strokeStyle = '#4ff0ff'; g.lineWidth = 2.2; g.stroke(); alfa(.3, () => S('M 6 -10 L 13 -13 L 3 12 L -2 12 Z', '#fff')); g.restore();
  el(25, 11, 24, 24, null, '#6b4a10', 5); el(25, 11, 24, 24, null, '#ffd873', 3); S('M 48 17 Q 60 30 56 48', null, '#ffd873', 1.8);
  // anting garpu tala
  di(57, 40, Math.sin(t * 1.6) * .12, () => S('M -5 4 V 13 Q -5 19 0 19 Q 5 19 5 13 V 4 M 0 19 V 28', null, '#ffe39a', 3));
  // topi pet
  S('M -78 -38 C -92 -76 -44 -101 2 -99 C 54 -98 90 -72 76 -36 C 46 -58 -44 -60 -78 -38 Z', LG(0, -98, 0, -36, '#a05ac0', '#7a3b98', '#532570'), '#1c0f33', 3);
  S('M 2 -99 C -14 -86 -20 -70 -20 -54 M 2 -99 C 24 -86 32 -70 34 -52', null, 'rgba(40,14,64,.55)', 2); S('M -66 -68 Q -48 -88 -20 -91', null, 'rgba(255,225,255,.55)', 5);
  S('M -78 -38 C -44 -62 46 -60 76 -36 C 78 -30 76 -27 72 -26 C 40 -46 -40 -48 -72 -28 C -78 -29 -80 -33 -78 -38 Z', LG(0, -56, 0, -28, '#c58be0', '#7a3b98'), '#1c0f33', 2.8);
  di(-46, -56, -.35, () => { el(0, 0, 11, 11, '#2a1840', '#ffd873', 2.6); [3, 7, 11, 6, 3].forEach((h, i) => rr(-7.4 + i * 3.2, -h / 2, 2, h, 1, '#ffd873')); });
  g.restore();
  // kerah mantel di depan
  S('M -88 112 C -84 88 -70 74 -46 70 C -44 84 -34 96 -14 112 Z', LG(-80, 70, -20, 110, '#8a4aa8', '#4c2468'), '#1c0f33', 3); S('M 88 112 C 84 86 70 70 48 66 C 44 82 34 96 14 112 Z', LG(80, 70, 20, 110, '#8a4aa8', '#4c2468'), '#1c0f33', 3);
}

/* ---------- MBAH LODEH: pensiunan juru masak kapal antariksa ---------- */
function lodeh(m, k, t, u) {
  g.fillStyle = LG(0, -100, 0, 100, '#0e2436', '#16403f', '#0d1f2b'); g.fillRect(-110, -110, 220, 220);
  for (let i = 0; i < 22; i++) { const a = i * 2.399, r = 30 + (i * 37) % 70; alfa(.45 + .45 * Math.sin(t * 1.5 + i), () => bulat(Math.cos(a) * r, Math.sin(a) * r, 1 + (i % 3) * .5, '#fff6cf')); }
  el(-66, 16, 20, 20, RG(-72, 8, 30, '#ffc98a', '#d9694f', '#7a2f4c')); di(-66, 16, -.35, () => el(0, 0, 31, 6, null, 'rgba(255,226,160,.85)', 3));
  // kerah baju antariksa
  S('M -86 112 C -82 88 -58 78 -34 74 L 34 74 C 58 78 82 88 86 112 Z', LG(0, 74, 0, 105, '#f5f0e2', '#b9b39f'), '#2c2a28', 3); el(0, 78, 47, 15, '#8d99a8', '#2c2a28', 3); el(0, 75, 38, 10, '#2b3440');
  const by = Math.sin(t * 1.1) * 1; g.save(); g.translate(0, by); g.rotate(Math.sin(t * .9) * .016 + (u ? Math.sin(t * 1.9) * .012 : 0));
  // sisi dalam caping
  el(0, -31, 97, 21, '#5c3b1c', '#33200f', 3);
  S('M -50 -14 Q -56 34 -28 66 M 50 -14 Q 56 34 28 66', null, '#3f6b3a', 3);
  // telinga dan wajah
  for (const s of [-1, 1]) { el(s * 56, 14, 9.5, 15, '#bf7d52', '#3f2115', 2.8, s * .1); S(`M ${s * 57} 6 Q ${s * 62} 14 ${s * 55} 21`, null, '#8a4f30', 2); }
  const W = 'M -54 -30 C -60 26 -46 60 0 70 C 46 60 60 26 54 -30 Q 0 -50 -54 -30 Z'; S(W, LG(0, -24, 0, 70, '#c98a5c', '#d99a6a', '#bd7a4e'), '#3f2115', 3);
  potong(W, () => { S('M -60 -50 H 60 V -18 Q 0 0 -60 -18 Z', 'rgba(70,30,20,.35)'); alfa(.45, () => { el(-34, 30, 14, 8, '#e8604a'); el(34, 30, 14, 8, '#e8604a'); }); });
  // janggut berlapis
  const j = m * 7, JG = `M -55 27 C -67 54 -56 ${78 + j} -36 ${92 + j} C -34 ${86 + j} -32 ${84 + j} -30 ${82 + j} C -22 ${98 + j} -8 ${106 + j} 4 ${110 + j} C 6 ${102 + j} 8 ${98 + j} 12 ${96 + j} C 28 ${98 + j} 42 ${88 + j} 46 ${76 + j} C 58 ${66 + j * .6} 63 52 55 27 C 49 41 30 42 0 40 C -30 42 -49 41 -55 27 Z`;
  S(JG, LG(0, 20, 0, 105, '#ffffff', '#eef2f4', '#c3d0d8'), '#52626e', 2.8); S(`M -44 44 Q -42 ${66 + j} -30 ${80 + j} M -22 ${64 + j} Q -18 ${84 + j} -4 ${98 + j} M 20 ${66 + j} Q 22 ${80 + j} 14 ${94 + j} M 44 44 Q 44 ${60 + j} 36 ${74 + j}`, null, '#a9bac5', 2.4);
  // mulut di balik kumis
  if (m > .06) { const y2 = 52 + m * 19; rongga(`M -15 50 Q 0 46 15 50 C 16 ${52 + m * 11} 8 ${y2} 0 ${y2} C -8 ${y2} -16 ${52 + m * 11} -15 50 Z`, 48, y2, 0, 9); if (m > .35) rr(-7, 48, 6, 6, 1.5, '#fff8e6'); } else S('M -12 54 Q 0 61 12 54', null, '#8a4a3a', 3);
  // mata ramah
  const lx = Math.sin(t * .6) * 1.5, I = ['#3a1a0c', '#8a4a1c', '#f0a850', 'rgba(255,225,160,.5)'];
  for (const s of [-1, 1]) { mata(s * 24, 11, { w: 14.5, h: 14.5, c: I, lid: .1, arah: s, dx: lx, ir: .78, pu: .42, garis: '#3a1c14', tebal: 4, lentik: 0, kedip: k, senang: 1 }); S(`M ${s * 42} 13 L ${s * 49} 10 M ${s * 42} 18 L ${s * 49} 19 M ${s * 15} 28 Q ${s * 24} 32 ${s * 34} 28`, null, '#8f5534', 2); }
  // hidung dan kumis
  el(0, 30, 11.5, 9.5, RG(-3, 26, 14, '#f0ac7e', '#cc7f55'), '#6b3a24', 2.4); el(-4, 26.5, 3, 2, 'rgba(255,255,255,.6)');
  const q = Math.sin(t * 1.4) * 1.2; for (const s of [-1, 1]) S(`M 0 39 C ${s * 14} 34 ${s * 34} 40 ${s * 44} ${60 + q - m * 3} C ${s * 46} ${68 + q} ${s * 42} ${72 + q} ${s * 38} ${70 + q} C ${s * 34} ${54 + q} ${s * 16} 50 0 47 Z`, LG(0, 36, 0, 70, '#ffffff', '#d5dfe5'), '#52626e', 2.4);
  // alis menjuntai
  const alis = () => { for (const s of [-1, 1]) S(`M ${s * 8} ${-5 - m * 3} C ${s * 18} ${-19 - m * 4} ${s * 42} ${-20 - m * 3} ${s * 56} -8 C ${s * 69} 5 ${s * 73} 22 ${s * 68} ${40 + q} C ${s * 63} 27 ${s * 56} 13 ${s * 44} 3 C ${s * 32} ${-6 - m} ${s * 20} ${-4 - m} ${s * 8} ${-5 - m * 3} Z`, LG(0, -18, 0, 38, '#ffffff', '#cfdbe2'), '#3f5360', 2.6); };
  // caping
  g.save(); g.translate(0, -9);
  const C = 'M -98 -24 Q -44 -54 0 -98 Q 44 -54 98 -24 Q 50 -7 0 -7 Q -50 -7 -98 -24 Z'; S(C, LG(-60, -90, 60, 0, '#ffe3a1', '#e9b765', '#b97f38'), '#4a2d12', 3);
  potong(C, () => { alfa(.6, () => { for (let i = -9; i <= 9; i++) S(`M 0 -98 Q ${i * 6} -52 ${i * 13} 0`, null, '#a06c2c', 1.5); for (let i = 1; i < 6; i++) S(`M ${-i * 21} ${-98 + i * 15.5} Q 0 ${-84 + i * 19} ${i * 21} ${-98 + i * 15.5}`, null, '#a06c2c', 1.5); }); S('M -12 -90 Q -44 -52 -84 -30 Q -44 -40 -20 -44 Z', 'rgba(255,255,235,.35)'); });
  S('M -97 -24 Q -50 -7 0 -7 Q 50 -7 97 -24', null, '#2f7a3f', 6); S('M -97 -24 Q -50 -7 0 -7 Q 50 -7 97 -24', null, '#8dff9a', 2.2); for (let i = -3; i <= 3; i++) { const x = i * 25, y = -7 - Math.pow(Math.abs(x) / 97, 2) * 17; bulat(x, y, 3.6, Math.sin(t * 3 + i * 1.3) > 0 ? '#fff7b0' : '#4fd06a'); }
  g.restore(); alis();
  g.restore();
  // irus (sendok sayur) berisi lodeh, mengepul
  di(59, 67, -.12 + Math.sin(t * 1.3) * .05, () => {
    for (let i = 0; i < 3; i++) { const f = (t * .4 + i / 3) % 1; alfa(.6 * Math.sin(f * Math.PI), () => S(`M ${-8 + i * 7} ${-10 - f * 20} q 5 -5 0 -10 q -5 -5 0 -10`, null, '#fff', 3)); }
    S('M 12 6 L 44 34', null, '#4a2d12', 9); S('M 12 6 L 44 34', null, '#b97f38', 5); S('M -19 -4 Q -17 17 0 17 Q 17 17 19 -4 Z', LG(0, -4, 0, 17, '#8a5a34', '#4f2f1a'), '#2f1a0c', 2.8); el(0, -4, 19, 6.5, '#ffe9a6', '#2f1a0c', 2.6); el(-7, -5, 5, 2.4, '#7cc65a'); rr(1, -8, 11, 3.6, 1.8, '#4f9e3c'); bulat(5, -2.4, 2, '#e8503a');
  });
}
Object.assign(AVATAR, { ruji, dentum, hening, lodeh });
})();
