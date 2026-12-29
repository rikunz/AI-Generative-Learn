/* Alat kecil untuk komposisi video: timeline GSAP yang dijeda + adegan teks. Semua gerak adalah fungsi waktu. */
window.Kit = (() => {
  const R = document.getElementById('root'), D = +R.dataset.duration, tl = gsap.timeline({ paused: true }), el = (cls, html, style) => { const e = document.createElement('div'); e.className = cls; e.innerHTML = html; if (style) Object.assign(e.style, style); R.appendChild(e); return e; };
  const draws = []; // fungsi gambar per frame: f(t)
  tl.to({}, { duration: D, onUpdate() { const t = tl.time(); draws.forEach((f) => f(t)); } }, 0);
  const bar = el('bar', ''); tl.fromTo(bar, { scaleX: 0 }, { scaleX: 1, duration: D, ease: 'none' }, 0);
  /** tampilkan elemen pada [a, b] detik dengan masuk/keluar halus */
  const show = (e, a, b, { y = 26, d = 0.55 } = {}) => { gsap.set(e, { opacity: 0 }); tl.fromTo(e, { opacity: 0, y }, { opacity: 1, y: 0, duration: d, ease: 'power2.out' }, a); if (b < D - 0.01) tl.to(e, { opacity: 0, y: -y * 0.5, duration: 0.35, ease: 'power1.in' }, b - 0.35); return e; };
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), ease = (u) => { u = clamp(u); return u * u * (3 - 2 * u); };
  return {
    R, D, tl, el, show, clamp, ease,
    /** progres halus 0→1 antara detik a dan b */
    seg: (t, a, b) => ease((t - a) / (b - a)), lerp: (a, b, u) => a + (b - a) * u,
    title: (html, a, b) => show(el('title', html), a, b), sub: (html, a, b) => show(el('sub', html), a, b, { y: 18 }),
    eq: (tex, a, b, style) => { const e = el('eq', '', style); katex.render(tex, e, { displayMode: true, throwOnError: true }); return show(e, a, b); },
    panel: (html, a, b, style) => show(el('panel', html, style), a, b), onFrame: (f) => draws.push(f), id: (v, d = 2) => v.toFixed(d).replace('.', ',').replace('-', '−'),
    done: () => { draws.forEach((f) => f(0)); (window.__timelines = window.__timelines || {})[R.dataset.compositionId] = tl; },
  };
})();
