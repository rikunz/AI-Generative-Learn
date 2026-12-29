/* ==========================================================================
   Generative AI Engineering — core runtime (diadaptasi dari kursus AI Image) (classic script → window.VAI, "Visual AI")
   Urutan script di halaman modul:
     curriculum.js → [glossary-all.js, search-index.js] → course.js → lib/*.js → data.js → labs.js
   Semua inisialisasi berjalan saat DOMContentLoaded. Kode lab memakai VAI.lab(id, fn).
   ========================================================================== */
(function () {
  'use strict';
  const C = window.VAI_CURRICULUM || { modules: [], parts: [], tracks: [], course: {} };
  const D = document;
  const $ = (s, el) => (el || D).querySelector(s);
  const $$ = (s, el) => Array.from((el || D).querySelectorAll(s));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const gkey = (s) => String(s).toLowerCase().trim().replace(/\s+/g, ' ');

  const VAI = (window.VAI = window.VAI || {});
  Object.assign(VAI, { $, $$, esc, slug, data: VAI.data || {}, missing: [] });

  /* ---------------- icons ---------------- */
  const I = {
    menu: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>',
    search: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>',
    sun: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
    moon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
    home: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z"/></svg>',
    book: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg>',
    fn: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/></svg>',
    play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.4-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/></svg>',
    video: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="5" width="15" height="14" rx="2"/><path d="m17 10 5-3v10l-5-3z"/></svg>',
    clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    layers: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
    left: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m15 18-6-6 6-6"/></svg>',
    right: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m9 18 6-6-6-6"/></svg>',
    info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/></svg>',
    bulb: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2V17h5v-1.1c0-.8.4-1.5 1-2A6 6 0 0 0 12 3z"/></svg>',
    warn: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0zM12 9v4M12 17h.01"/></svg>',
    factory: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21V10l6 4V10l6 4V5h6v16z"/><path d="M7 17h.01M11 17h.01M15 17h.01"/></svg>',
    key: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2 15 8.5l7 .9-5.1 4.8 1.3 6.9L12 17.8 5.8 21l1.3-6.9L2 9.4l7-.9z"/></svg>',
    logo: '<svg viewBox="0 0 24 24" fill="#1c0512"><rect x="3" y="3" width="5" height="5" rx="1" opacity=".28"/><rect x="9.5" y="3" width="5" height="5" rx="1" opacity=".55"/><rect x="16" y="3" width="5" height="5" rx="1"/><rect x="3" y="9.5" width="5" height="5" rx="1" opacity=".55"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><rect x="16" y="9.5" width="5" height="5" rx="1"/><rect x="3" y="16" width="5" height="5" rx="1"/><rect x="9.5" y="16" width="5" height="5" rx="1"/><rect x="16" y="16" width="5" height="5" rx="1"/></svg>',
    ext: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="13" height="13"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg>',
  };
  VAI.icons = I;

  /* ---------------- storage & progress ---------------- */
  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } },
  };
  VAI.store = store;
  const PKEY = 'aigen.progress.v1'; // berbeda dari kursus AI Voice (vai.) dan AI Image (aimg.): file:// berbagi localStorage
  const emit = (name, detail) => window.dispatchEvent(new CustomEvent(name, { detail }));
  VAI.progress = {
    all() { return store.get(PKEY, {}); },
    mod(id) { const m = this.all()[id] || {}; return { s: m.s || {}, total: m.total || 0, quiz: m.quiz || null, visited: m.visited || 0 }; },
    update(id, fn) { const a = this.all(); a[id] = a[id] || { s: {} }; a[id].s = a[id].s || {}; fn(a[id]); store.set(PKEY, a); emit('vai:progress', { id }); },
    pct(id) {
      const m = this.mod(id);
      if (!m.total) return 0;
      const done = Object.values(m.s).filter(Boolean).length;
      const q = m.quiz && m.quiz.total ? (m.quiz.answered >= m.quiz.total ? 1 : 0) : 0;
      return Math.min(100, Math.round(((done + q) / (m.total + 1)) * 100));
    },
    overall() { const mods = C.modules; if (!mods.length) return 0; return Math.round(mods.reduce((s, m) => s + this.pct(m.id), 0) / mods.length); },
  };

  /* ---------------- page context ---------------- */
  const body = D.body;
  const ROOT = (body && body.dataset.root) || '';
  VAI.root = ROOT;
  // ikon tab; favicon.ico di akar situs menjadi cadangan untuk browser yang memintanya sendiri
  if (!$('link[rel~="icon"]')) { const l = D.createElement('link'); l.rel = 'icon'; l.type = 'image/svg+xml'; l.href = ROOT + 'assets/favicon.svg'; D.head.appendChild(l); }
  const MID = body && body.dataset.module;
  const MOD = C.modules.find((m) => m.id === MID) || null;
  const MODNUM = MOD ? parseInt(MOD.code.slice(1), 10) : null;
  VAI.module = MOD;
  const modHref = (m) => ROOT + 'modules/' + m.folder + '/index.html';
  // modul yang belum dibangun (VAI_BUILT dari assets/data/search-index.js) tampil sebagai "segera", bukan tautan mati
  const BUILT = Array.isArray(window.VAI_BUILT) ? new Set(window.VAI_BUILT) : null;
  VAI.isBuilt = (id) => !BUILT || BUILT.has(id);
  VAI.modHref = modHref;

  /* ---------------- theme ---------------- */
  VAI.theme = () => D.documentElement.dataset.theme || 'dark';
  VAI.setTheme = (t) => { D.documentElement.dataset.theme = t; try { localStorage.setItem('aigen.theme', t); } catch (e) {} emit('vai:theme', { theme: t }); paintThemeBtns(); };
  function paintThemeBtns() { $$('[data-theme-toggle]').forEach((b) => { b.innerHTML = VAI.theme() === 'dark' ? I.sun : I.moon; b.title = VAI.theme() === 'dark' ? 'Tema terang' : 'Tema gelap'; b.setAttribute('aria-label', b.title); }); }
  VAI.css = (name, el) => getComputedStyle(el || D.documentElement).getPropertyValue(name).trim();

  /* ---------------- misc helpers ---------------- */
  let toastT;
  VAI.toast = (msg) => { let t = $('.toast'); if (!t) { t = D.createElement('div'); t.className = 'toast'; t.setAttribute('role', 'status'); body.appendChild(t); } t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), 1800); };
  VAI.copy = async (text) => {
    try { await navigator.clipboard.writeText(text); VAI.toast('Disalin ke clipboard'); }
    catch (e) { const ta = D.createElement('textarea'); ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0'; body.appendChild(ta); ta.select(); try { D.execCommand('copy'); VAI.toast('Disalin ke clipboard'); } catch (e2) { VAI.toast('Gagal menyalin'); } ta.remove(); }
  };
  // tampilan angka kontrol memakai konvensi Indonesia: koma desimal, minus tipografis
  const idn = (s) => String(s).replace('.', ',').replace('-', '−'), SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const pangkat10 = (v) => { const x = 10 ** v; if (x >= 0.01 && x < 1e4) return x >= 100 ? Math.round(x).toLocaleString('id-ID') : idn(+x.toPrecision(2)); const e = Math.floor(v + 1e-9), m = 10 ** (v - e); return (Math.abs(m - 1) < 0.05 ? '' : idn(m.toFixed(1)) + '·') + '10' + [...String(e)].map((c) => SUP[c]).join(''); };
  VAI.fmt = (v, f) => {
    v = +v;
    switch (f) {
      case 'pow2': return String(2 ** v);
      case 'f1': return idn(v.toFixed(1));
      case 'f2': return idn(v.toFixed(2));
      case 'f3': return idn(v.toFixed(3));
      case 'pct': return Math.round(v) + '%';
      case 'db': return idn(v.toFixed(Number.isInteger(v) ? 0 : 1)) + ' dB';
      case 'hz': return v >= 1000 ? idn((v / 1000).toFixed(v % 1000 ? 2 : 0)) + ' kHz' : Math.round(v) + ' Hz';
      case 'ms': return v >= 1000 ? idn((v / 1000).toFixed(2)) + ' s' : Math.round(v) + ' ms';
      case 's': return idn(v.toFixed(v < 10 ? 2 : 1)) + ' s';
      case 'x': return '×' + idn(v);
      case 'exp10': return pangkat10(v);
      default: return Number.isInteger(v) ? (Math.abs(v) >= 1e4 ? v.toLocaleString('id-ID') : idn(v)) : idn(+v.toFixed(4));
    }
  };
  VAI.val = (id) => { const el = D.getElementById(id); if (!el) return null; if (el.type === 'checkbox') return el.checked; const n = parseFloat(el.value); return el.tagName === 'SELECT' || el.type === 'text' || isNaN(n) ? el.value : n; };
  VAI.debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms || 60); }; };
  VAI.rafThrottle = (fn) => { let q = false, args; return (...a) => { args = a; if (!q) { q = true; requestAnimationFrame(() => { q = false; fn(...args); }); } }; };

  /* ---------------- module data registry ---------------- */
  VAI.registerModule = (id, data) => {
    VAI.data[id] = Object.assign(VAI.data[id] || {}, data);
    const g = data.glossary;
    if (g) (Array.isArray(g) ? g : Object.entries(g).map(([term, def]) => ({ term, def }))).forEach((e) => { VAI.glossary[gkey(e.term)] = { term: e.term, def: e.def, mod: id, aka: e.aka }; (e.aka || []).forEach((a) => { VAI.glossary[gkey(a)] = { term: e.term, def: e.def, mod: id }; }); });
    (data.fns || []).forEach((f) => { VAI.fns[f.id] = Object.assign({ mod: id }, f); });
  };
  VAI.glossary = VAI.glossary || {};
  VAI.fns = VAI.fns || {};
  // global glossary (generated by tools/build-index.mjs)
  if (window.VAI_GLOSSARY_ALL) window.VAI_GLOSSARY_ALL.forEach((e) => { const k = gkey(e.term); if (!VAI.glossary[k]) VAI.glossary[k] = e; (e.aka || []).forEach((a) => { if (!VAI.glossary[gkey(a)]) VAI.glossary[gkey(a)] = e; }); });

  /* ---------------- ready queue ---------------- */
  const readyQ = [];
  let isReady = false;
  VAI.onReady = (fn) => { if (isReady) { try { fn(); } catch (e) { console.error(e); } } else readyQ.push(fn); };

  /* ---------------- shell: sidebar ---------------- */
  function ring(p) { const r = 7, c = 2 * Math.PI * r; return `<svg class="ring" viewBox="0 0 18 18" aria-hidden="true"><circle class="bg" cx="9" cy="9" r="${r}"/><circle class="fg" cx="9" cy="9" r="${r}" stroke-dasharray="${c.toFixed(2)}" stroke-dashoffset="${(c * (1 - p / 100)).toFixed(2)}"/></svg>`; }
  function renderSidebar() {
    const sb = $('#sidebar');
    if (!sb) return;
    const page = body.dataset.page || (MOD ? 'module' : '');
    const ov = VAI.progress.overall();
    const link = (href, icon, label, key) => `<a href="${ROOT}${href}" class="${page === key ? 'active' : ''}">${icon}<span>${label}</span></a>`;
    let h = `<a class="sb-brand" href="${ROOT}index.html"><span class="sb-logo">${I.logo}</span><span><b>${esc(C.course.title)}</b><small>${esc(C.course.subtitle)}</small></span></a>
      <div class="sb-progress"><div class="bar"><i style="width:${ov}%"></i></div><small><span>Progres kursus</span><span>${ov}%</span></small></div>
      <div class="sb-links">${link('index.html', I.home, 'Beranda', 'hub')}${link('pages/glosarium.html', I.book, 'Glosarium', 'glossary')}${link('pages/indeks-fungsi.html', I.fn, 'Indeks fungsi', 'functions')}${link('pages/sumber-belajar.html', I.video, 'Sumber belajar', 'resources')}</div>
      <nav aria-label="Daftar modul">`;
    for (const p of C.parts) {
      h += `<div class="sb-part">Bagian ${p.n} <span>· ${esc(p.title)}</span></div>`;
      for (const m of C.modules.filter((x) => x.part === p.id)) {
        const pc = VAI.progress.pct(m.id);
        const active = MOD && m.id === MOD.id;
        h += active || VAI.isBuilt(m.id) ? `<a class="sb-mod${active ? ' active' : ''}${pc >= 100 ? ' done' : ''}" href="${modHref(m)}" ${active ? 'aria-current="page"' : ''} title="${esc(m.title)}"><span class="mcode">${m.code}</span><span>${esc(m.short)}</span>${ring(pc)}</a>`
          : `<span class="sb-mod soon" title="${esc(m.title)} (segera tersedia)"><span class="mcode">${m.code}</span><span>${esc(m.short)}</span><span class="soon-tag">segera</span></span>`;
        if (active) h += '<ul class="sb-secs" id="sb-secs"></ul>';
      }
    }
    h += `</nav><div class="sb-foot"><button class="icon-btn" data-theme-toggle type="button"></button><span>${esc(C.course.version || '')}</span></div>`;
    sb.innerHTML = h;
    if (!$('.scrim')) { const s = D.createElement('div'); s.className = 'scrim'; s.addEventListener('click', () => body.classList.remove('nav-open')); body.appendChild(s); }
  }
  function renderSecList() {
    const ul = $('#sb-secs');
    if (!ul || !MOD) return;
    const prog = VAI.progress.mod(MOD.id);
    ul.innerHTML = $$('main .sec').map((s) => { const n = s.dataset.num || ''; const t = s.dataset.title || ($('h2', s) ? $('h2', s).textContent.replace(n, '').trim() : s.id); return `<li><a href="#${s.id}" data-sec="${s.id}" class="${prog.s[s.id] ? 'done' : ''}"><span class="n">${n}</span><span>${esc(t)}</span></a></li>`; }).join('');
    ul.addEventListener('click', (e) => { if (e.target.closest('a')) body.classList.remove('nav-open'); });
  }

  /* ---------------- shell: topbar ---------------- */
  function renderTopbar() {
    const tb = $('#topbar');
    if (!tb) return;
    const idx = MOD ? C.modules.indexOf(MOD) : -1;
    const prev = idx > 0 ? C.modules[idx - 1] : null, next = idx > -1 && idx < C.modules.length - 1 ? C.modules[idx + 1] : null;
    const part = MOD ? C.parts.find((p) => p.id === MOD.part) : null;
    const crumb = MOD ? `<span>Bagian ${part ? part.n : ''}</span><span class="sep">/</span><b>${MOD.code} · ${esc(MOD.short)}</b>` : `<b>${esc(body.dataset.title || D.title)}</b>`;
    tb.innerHTML = `<button class="icon-btn nav-toggle" type="button" aria-label="Buka daftar modul">${I.menu}</button>
      <div class="crumb">${crumb}</div>
      <button class="search-btn" type="button" data-search>${I.search}<span>Cari materi</span><kbd>Ctrl K</kbd></button>
      ${prev ? `<a class="icon-btn" href="${modHref(prev)}" title="Sebelumnya: ${prev.code} ${esc(prev.short)}" aria-label="Modul sebelumnya">${I.left}</a>` : ''}
      ${next && VAI.isBuilt(next.id) ? `<a class="icon-btn" href="${modHref(next)}" title="Berikutnya: ${next.code} ${esc(next.short)}" aria-label="Modul berikutnya">${I.right}</a>` : ''}
      <button class="icon-btn" type="button" data-theme-toggle></button>
      <div class="read-progress" id="read-progress"></div>`;
    $('.nav-toggle', tb).addEventListener('click', () => body.classList.toggle('nav-open'));
    tb.style.position = 'sticky';
  }

  /* ---------------- module structure ---------------- */
  function prepareSections() {
    $$('main .sec').forEach((s, i) => {
      if (!s.id) s.id = 's' + (i + 1);
      const n = MODNUM != null ? `${MODNUM}.${i + 1}` : String(i + 1);
      s.dataset.num = n;
      const h2 = $('h2', s);
      if (h2 && !$('.num', h2)) h2.insertAdjacentHTML('afterbegin', `<span class="num">${n}</span>`);
      if (MOD && !s.hasAttribute('data-no-done')) {
        const wrap = D.createElement('div');
        wrap.className = 'sec-done';
        wrap.innerHTML = `<button class="done-btn" type="button" aria-pressed="false" data-done="${s.id}">${I.check}<span>Tandai bagian ini selesai</span></button>`;
        s.appendChild(wrap);
      }
    });
    if (MOD) {
      const total = $$('main .sec:not([data-no-done])').length;
      VAI.progress.update(MOD.id, (m) => { m.total = total; m.visited = Date.now(); });
      paintDone();
      D.addEventListener('click', (e) => {
        const b = e.target.closest('[data-done]');
        if (!b) return;
        const id = b.dataset.done;
        VAI.progress.update(MOD.id, (m) => { m.s[id] = !m.s[id]; });
        paintDone();
        if (VAI.progress.mod(MOD.id).s[id]) VAI.toast('Bagian ditandai selesai ✓');
      });
    }
    // labs numbering & badges
    $$('main .lab').forEach((lab, k) => {
      if (!lab.id) lab.id = 'lab-' + (k + 1);
      const tag = $('.lab-tag', lab);
      if (tag && !tag.textContent.trim()) tag.textContent = `Lab ${MODNUM != null ? MODNUM + '.' : ''}${k + 1}`;
      const title = $('.lab-title', lab);
      if (title && lab.dataset.tags && !$('.lab-badges', lab)) {
        const span = D.createElement('span');
        span.className = 'lab-badges btn-row';
        span.innerHTML = lab.dataset.tags.split(',').map((t) => t.trim()).filter(Boolean).map((t) => `<span class="badge ${/3d/i.test(t) ? 'violet' : /bobot nyata|model nyata/i.test(t) ? 'acc' : /training/i.test(t) ? 'green' : 'cyan'}">${esc(t)}</span>`).join('');
        title.after(span);
      }
    });
  }
  function paintDone() {
    if (!MOD) return;
    const p = VAI.progress.mod(MOD.id);
    $$('[data-done]').forEach((b) => { const on = !!p.s[b.dataset.done]; b.setAttribute('aria-pressed', on); $('span', b).textContent = on ? 'Selesai — klik untuk batal' : 'Tandai bagian ini selesai'; });
    $$('#sb-secs a').forEach((a) => a.classList.toggle('done', !!p.s[a.dataset.sec]));
    const pc = VAI.progress.pct(MOD.id);
    const r = $('.sb-mod.active .ring .fg');
    if (r) { const c = 2 * Math.PI * 7; r.setAttribute('stroke-dashoffset', (c * (1 - pc / 100)).toFixed(2)); }
    const ov = VAI.progress.overall();
    const bar = $('.sb-progress .bar i'); if (bar) bar.style.width = ov + '%';
    const lab = $('.sb-progress small span:last-child'); if (lab) lab.textContent = ov + '%';
  }
  function scrollSpy() {
    const links = $$('#sb-secs a');
    if (!links.length) return;
    const map = new Map(links.map((a) => [a.dataset.sec, a]));
    const io = new IntersectionObserver((ents) => {
      ents.forEach((en) => { if (en.isIntersecting) { links.forEach((a) => a.classList.remove('current')); const a = map.get(en.target.id); if (a) a.classList.add('current'); } });
    }, { rootMargin: '-35% 0px -60% 0px' });
    $$('main .sec').forEach((s) => io.observe(s));
    const bar = $('#read-progress');
    const onScroll = VAI.rafThrottle(() => { const h = D.documentElement; const p = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight); if (bar) bar.style.width = (p * 100).toFixed(1) + '%'; });
    window.addEventListener('scroll', onScroll, { passive: true });
  }
  function renderModNav() {
    if (!MOD) return;
    const main = $('main');
    const idx = C.modules.indexOf(MOD);
    const prev = C.modules[idx - 1], next = C.modules[idx + 1];
    const nav = D.createElement('nav');
    nav.className = 'mod-nav';
    nav.setAttribute('aria-label', 'Navigasi modul');
    nav.innerHTML = (prev ? `<a class="prev" href="${modHref(prev)}"><small>← Sebelumnya</small><b>${prev.code} · ${esc(prev.short)}</b></a>` : '<span></span>') +
      (next && !VAI.isBuilt(next.id) ? `<span class="next soon"><small>Berikutnya (segera) →</small><b>${next.code} · ${esc(next.short)}</b></span>` : next ? `<a class="next" href="${modHref(next)}"><small>Berikutnya →</small><b>${next.code} · ${esc(next.short)}</b></a>` : `<a class="next" href="${ROOT}index.html"><small>Selesai! →</small><b>Kembali ke peta kursus</b></a>`);
    main.appendChild(nav);
  }
  function renderFooter() {
    if ($('.site-foot') || !$('.page')) return;
    const f = D.createElement('footer');
    f.className = 'site-foot';
    f.innerHTML = `<span>${esc(C.course.title)} — ${esc(C.course.subtitle)}</span><span>Konten per Desember 2026 · disusun dengan riset swarm multi-agent</span>`;
    $('.page').appendChild(f);
  }
  function renderPrereqChips() {
    // label otomatis dari curriculum.js: <span data-mod-part></span> → "Bagian II · Machine Learning & CNN"
    const part = MOD ? C.parts.find((p) => p.id === MOD.part) : null;
    $$('[data-mod-part]').forEach((el) => { if (part) el.textContent = `Bagian ${part.n} · ${part.title}`; });
    $$('[data-mod-code]').forEach((el) => { if (MOD) el.textContent = MOD.code; });
    $$('[data-prereq-chips]').forEach((el) => {
      if (!MOD) return;
      const pre = MOD.prereq.map((id) => C.modules.find((m) => m.id === id)).filter(Boolean);
      el.innerHTML = `<li class="chip">${I.clock}<span>±${MOD.minutes} menit</span></li><li class="chip">${I.layers}<span>${esc(MOD.level)}</span></li>` +
        (pre.length ? `<li class="chip">Prasyarat: ${pre.map((m) => `<a href="${modHref(m)}">${m.code}</a>`).join(', ')}</li>` : '<li class="chip">Tanpa prasyarat</li>');
    });
    $$('[data-mod-map]').forEach((el) => { el.innerHTML = $$('main .sec').map((s) => `<a href="#${s.id}">${esc(s.dataset.num)} ${esc(s.dataset.title || ($('h2', s) ? $('h2', s).textContent.replace(s.dataset.num, '').trim() : ''))}</a>`).join(''); });
  }

  /* ---------------- callout labels ---------------- */
  const CALLOUT = { note: ['Catatan', I.info], tip: ['Tips praktis', I.bulb], warn: ['Jebakan umum', I.warn], industry: ['Di industri', I.factory], intuition: ['Intuisi', I.bulb], key: ['Poin kunci', I.key] };
  function prepareCallouts() {
    $$('.callout').forEach((c) => {
      if ($(':scope > .c-label', c)) return;
      const kind = Object.keys(CALLOUT).find((k) => c.classList.contains(k)) || 'note';
      const label = c.dataset.label || CALLOUT[kind][0];
      c.insertAdjacentHTML('afterbegin', `<div class="c-label">${CALLOUT[kind][1]}<span>${esc(label)}</span></div>`);
    });
  }

  /* ---------------- tabs ---------------- */
  function prepareTabs(root) {
    $$('.tabs', root).forEach((t, ti) => {
      if ($(':scope > .tab-list', t)) return;
      const panels = $$(':scope > .tab-panel', t);
      const list = D.createElement('div');
      list.className = 'tab-list';
      list.setAttribute('role', 'tablist');
      panels.forEach((p, i) => {
        const id = p.id || `tab-${ti}-${i}-${slug(p.dataset.label || i)}`;
        p.id = id; p.setAttribute('role', 'tabpanel'); p.hidden = i !== 0;
        const b = D.createElement('button');
        b.type = 'button'; b.setAttribute('role', 'tab'); b.setAttribute('aria-controls', id); b.setAttribute('aria-selected', i === 0);
        b.textContent = p.dataset.label || 'Tab ' + (i + 1);
        b.addEventListener('click', () => { $$('button', list).forEach((x) => x.setAttribute('aria-selected', x === b)); panels.forEach((x) => (x.hidden = x !== p)); emit('vai:tab', { panel: p }); });
        list.appendChild(b);
      });
      t.prepend(list);
    });
  }

  /* ---------------- range outputs ---------------- */
  function prepareControls(root) {
    $$('input[type=range]', root).forEach((r) => {
      const out = r.parentElement && $(':scope > output', r.parentElement);
      const paint = () => {
        const min = +r.min || 0, max = +r.max || 100;
        r.style.setProperty('--fill', (((r.value - min) / (max - min || 1)) * 100).toFixed(1) + '%');
        if (out) out.textContent = (r.dataset.prefix || '') + VAI.fmt(r.value, r.dataset.fmt) + (r.dataset.suffix || '');
      };
      if (!r._vaiBound) { r.addEventListener('input', paint); r._vaiBound = true; }
      paint();
    });
    $$('.seg', root).forEach((seg) => {
      if (seg._vaiBound) return; seg._vaiBound = true;
      seg.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; $$('button', seg).forEach((x) => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', x === b); }); seg.dataset.value = b.dataset.value; seg.dispatchEvent(new CustomEvent('change', { bubbles: true, detail: { value: b.dataset.value } })); });
      const on = $('button.on', seg) || $('button', seg); if (on) { on.classList.add('on'); on.setAttribute('aria-pressed', 'true'); seg.dataset.value = on.dataset.value; }
    });
  }
  VAI.refreshControls = prepareControls;

  /* ---------------- syntax highlight ---------------- */
  const PY_KW = 'False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield|match|case';
  const PY_BI = 'print|len|range|enumerate|zip|map|filter|sorted|reversed|min|max|sum|abs|int|float|str|bool|list|dict|set|tuple|open|isinstance|super|self|cls|type|round|any|all|getattr|setattr|hasattr|iter|next|repr|object|Exception|ValueError|RuntimeError|KeyError|TypeError';
  const JS_KW = 'const|let|var|function|return|if|else|for|while|do|break|continue|new|class|extends|import|from|export|default|async|await|try|catch|finally|throw|typeof|instanceof|of|in|null|undefined|true|false|this|switch|case';
  const notWordBefore = (t, i) => i === 0 || !/[\w$]/.test(t[i - 1]);
  const lineStartOrSpace = (t, i) => i === 0 || /\s/.test(t[i - 1]);
  const RULES = {
    python: [
      ['com', /#[^\n]*/y],
      ['str', /(?:[rRbBuUfF]{1,2})?(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/y, notWordBefore],
      ['dec', /@[A-Za-z_][\w.]*/y, notWordBefore],
      ['num', /(?:0[xXoObB][\da-fA-F_]+|\d[\d_]*(?:\.\d*)?(?:[eE][+-]?\d+)?j?|\.\d+(?:[eE][+-]?\d+)?)/y, notWordBefore],
      ['kw', new RegExp('(?:' + PY_KW + ')(?![\\w])', 'y'), notWordBefore],
      ['bi', new RegExp('(?:' + PY_BI + ')(?![\\w])', 'y'), notWordBefore],
      ['fn', /[A-Za-z_]\w*(?=\s*\()/y, notWordBefore],
      ['op', /[-+*/%=<>!&|^~@]+/y],
    ],
    js: [
      ['com', /\/\/[^\n]*|\/\*[\s\S]*?\*\//y],
      ['str', /`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/y],
      ['num', /\d[\d_]*(?:\.\d*)?(?:[eE][+-]?\d+)?/y, notWordBefore],
      ['kw', new RegExp('(?:' + JS_KW + ')(?![\\w$])', 'y'), notWordBefore],
      ['fn', /[A-Za-z_$][\w$]*(?=\s*\()/y, notWordBefore],
      ['op', /[-+*/%=<>!&|^~?:]+/y],
    ],
    bash: [
      ['com', /#[^\n]*/y, lineStartOrSpace],
      ['str', /"(?:\\.|[^"\\])*"|'[^']*'/y],
      ['var', /\$\{[^}\n]+\}|\$[A-Za-z_]\w*|\$\d/y],
      ['flag', /--?[A-Za-z][\w-]*/y, lineStartOrSpace],
      ['kw', /(?:if|then|else|elif|fi|for|in|do|done|while|case|esac|function|export|sudo|source|cd|echo|set|unset|return|exit)(?![\w-])/y, notWordBefore],
      ['num', /\d+(?:\.\d+)?(?![\w.])/y, notWordBefore],
    ],
    json: [
      ['key', /"(?:\\.|[^"\\\n])*"(?=\s*:)/y],
      ['str', /"(?:\\.|[^"\\\n])*"/y],
      ['num', /-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/y, notWordBefore],
      ['kw', /(?:true|false|null)(?!\w)/y, notWordBefore],
    ],
    yaml: [
      ['com', /#[^\n]*/y, lineStartOrSpace],
      ['key', /[A-Za-z_][\w.-]*(?=\s*:(?:\s|$))/y, (t, i) => i === 0 || /[\n\s-]/.test(t[i - 1])],
      ['str', /"(?:\\.|[^"\\\n])*"|'[^'\n]*'/y],
      ['num', /-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])/y, notWordBefore],
      ['kw', /(?:true|false|null|yes|no)(?![\w])/y, notWordBefore],
    ],
    dockerfile: [
      ['com', /#[^\n]*/y, lineStartOrSpace],
      ['kw', /(?:FROM|RUN|CMD|COPY|ADD|ENV|ARG|WORKDIR|EXPOSE|ENTRYPOINT|USER|LABEL|VOLUME|HEALTHCHECK|AS)(?![\w])/y, notWordBefore],
      ['str', /"(?:\\.|[^"\\\n])*"/y],
      ['var', /\$\{[^}\n]+\}|\$[A-Za-z_]\w*/y],
      ['flag', /--?[A-Za-z][\w-]*/y, lineStartOrSpace],
    ],
    text: [],
  };
  RULES.py = RULES.python; RULES.javascript = RULES.js; RULES.sh = RULES.bash; RULES.shell = RULES.bash; RULES.powershell = RULES.bash; RULES.yml = RULES.yaml; RULES.toml = RULES.yaml; RULES.ini = RULES.yaml;
  function tokenize(text, lang, fnRe) {
    const rules = RULES[lang] || RULES.text;
    const out = [];
    let i = 0, plain = '';
    const flush = () => { if (plain) { out.push(['', plain]); plain = ''; } };
    outer: while (i < text.length) {
      if (fnRe && /[A-Za-z_.]/.test(text[i]) && (i === 0 || !/[\w$]/.test(text[i - 1]))) {
        fnRe.lastIndex = i;
        const m = fnRe.exec(text);
        if (m && m.index === i) { flush(); out.push(['fnlink', m[0], m[1] || m[0]]); i += m[0].length; continue; }
      }
      for (const [cls, re, guard] of rules) {
        re.lastIndex = i;
        const m = re.exec(text);
        if (m && m.index === i && m[0].length && (!guard || guard(text, i))) { flush(); out.push([cls, m[0]]); i += m[0].length; continue outer; }
      }
      plain += text[i++];
    }
    flush();
    return out;
  }
  function fnRegex() {
    const names = [];
    const map = {};
    Object.values(VAI.fns).forEach((f) => { [f.id, ...(f.aliases || [])].forEach((n) => { if (n && n.length > 2) { names.push(n); map[n] = f.id; } }); });
    if (!names.length) return null;
    names.sort((a, b) => b.length - a.length);
    VAI._fnAlias = map;
    return new RegExp('(' + names.map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')(?![\\w])', 'y');
  }
  function dedent(s) {
    s = s.replace(/^\s*\n/, '').replace(/\s+$/, '');
    const lines = s.split('\n');
    const ind = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^[ \t]*/)[0].length));
    return lines.map((l) => l.slice(isFinite(ind) ? ind : 0)).join('\n');
  }
  function parseLines(spec) {
    const out = new Set();
    String(spec || '').split(',').forEach((p) => { const m = p.trim().match(/^(\d+)(?:\s*[-–]\s*(\d+))?$/); if (m) { const a = +m[1], b = m[2] ? +m[2] : a; for (let k = Math.min(a, b); k <= Math.max(a, b); k++) out.add(k); } });
    return [...out].sort((a, b) => a - b);
  }
  VAI.highlight = (code, lang) => tokenize(code, lang || 'python', null).map(([c, s]) => (c ? `<span class="tok-${c}">${esc(s)}</span>` : esc(s))).join('');
  const VERIF = {
    dijalankan: ['dijalankan', 'Kode ini dijalankan di mesin pembuat kursus; keluaran yang ditampilkan asli.'],
    smoke: ['smoke ≤ 60 dtk', 'Uji singkat ≤ 60 detik pada model mainan di CPU, hanya untuk membuktikan kode tidak rusak.'],
    introspeksi: ['introspeksi', 'Impor, signature, dan shape dicek di venv kursus; kode tidak dijalankan penuh.'],
    'tidak-dijalankan': ['tidak dijalankan', 'Kode ditulis dan dijelaskan, tidak dijalankan (butuh GPU, bobot besar, atau API berbayar).'],
  };
  VAI.VERIF = VERIF;
  function prepareCode(root) {
    const fre = fnRegex();
    $$('div.code', root).forEach((blk) => {
      if (blk.dataset.ready) return;
      blk.dataset.ready = '1';
      const src = $('script[type="text/plain"]', blk) || $('pre code', blk) || $('pre', blk);
      if (!src) return;
      const raw = dedent(src.textContent);
      const lang = (blk.dataset.lang || 'python').toLowerCase();
      const toks = tokenize(raw, lang, /^(python|py)$/.test(lang) ? fre : null);
      const lines = [[]];
      toks.forEach(([c, s, f]) => s.split('\n').forEach((p, k) => { if (k) lines.push([]); if (p) lines[lines.length - 1].push([c, p, f]); }));
      const html = lines.map((l, i) => `<span class="ln" data-n="${i + 1}">${l.map(([c, s, f]) => (c === 'fnlink' ? `<a class="fnlink" data-fn="${esc((VAI._fnAlias || {})[f] || f)}" tabindex="0" role="button">${esc(s)}</a>` : c ? `<span class="tok-${c}">${esc(s)}</span>` : esc(s))).join('') || ' '}</span>`).join('');
      const ann = $('ol.ann', blk);
      const file = blk.dataset.file;
      // label tingkat verifikasi (CURRICULUM §5): wajib pada blok kode isi modul; contoh di kartu fungsi dikecualikan
      const v = blk.dataset.verif, vd = VERIF[v], note = blk.dataset.verifNote || '';
      if (!vd && MOD && !blk.closest('.fn')) { VAI.missing.push('verif:' + (file || lang + ' blok ' + ($$('div.code', D).indexOf(blk) + 1))); }
      const badge = vd ? `<span class="verif v-${v}" title="${esc(vd[1] + (note ? ' Alasan: ' + note : ''))}">${esc(vd[0])}${note && v === 'tidak-dijalankan' ? `<span class="vn">: ${esc(note)}</span>` : ''}</span>` : '';
      blk.innerHTML = `<div class="code-head">${file ? `<span class="file">${esc(file)}</span>` : ''}<span class="lang">${esc(lang)}</span>${badge}<span class="sp"></span><button type="button" data-copy>Salin</button></div><div class="code-body"><pre><code>${html}</code></pre></div>`;
      const bodyEl = $('.code-body', blk);
      if (ann) {
        bodyEl.appendChild(ann);
        // anotasi ada di dalam div.code (diabaikan auto-render) → render math-nya secara eksplisit
        if (VAI.renderMath) VAI.renderMath(ann);
        blk.classList.add('has-ann');
        if (blk.dataset.layout !== 'below') blk.classList.add('side');
        const lnEls = $$('.ln', blk);
        $$(':scope > li', ann).forEach((li, k) => {
          const ls = parseLines(li.dataset.lines);
          li.dataset.k = k + 1;
          if (ls.length) li.insertAdjacentHTML('afterbegin', `<span class="lines">L${ls.length > 1 && ls[ls.length - 1] - ls[0] === ls.length - 1 ? ls[0] + '–' + ls[ls.length - 1] : ls.join(',')}</span>`);
          const on = (v) => ls.forEach((n) => lnEls[n - 1] && lnEls[n - 1].classList.toggle('hl', v));
          li.addEventListener('mouseenter', () => on(true));
          li.addEventListener('mouseleave', () => { if (!li.classList.contains('on')) on(false); });
          li.addEventListener('click', () => { const was = li.classList.contains('on'); $$(':scope > li', ann).forEach((x) => { x.classList.remove('on'); }); lnEls.forEach((x) => x.classList.remove('hl')); if (!was) { li.classList.add('on'); on(true); } });
          if (ls.length && lnEls[ls[0] - 1]) {
            const mk = D.createElement('span');
            mk.className = 'mk'; mk.textContent = k + 1; mk.title = 'Lihat penjelasan ' + (k + 1);
            mk.addEventListener('click', () => { li.click(); li.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); });
            lnEls[ls[0] - 1].appendChild(mk);
          }
        });
      }
      $('[data-copy]', blk).addEventListener('click', () => VAI.copy(raw));
    });
  }

  /* ---------------- function cards ---------------- */
  function fnCard(f) {
    const p = (f.params || []).map((r) => `<tr><td>${esc(r[0])}</td><td>${esc(r[1] || '')}</td><td>${r[2] || ''}</td></tr>`).join('');
    const list = (arr, cls) => (arr && arr.length ? `<ul class="fn-list ${cls || ''}">${arr.map((x) => `<li>${x}</li>`).join('')}</ul>` : '');
    return `<article class="fn" id="fn-${slug(f.id)}">
      <div class="fn-head"><span class="fn-name">${esc(f.name || f.id)}</span>${f.lib ? `<span class="badge cyan">${esc(f.lib)}</span>` : ''}${f.deprecated ? `<span class="badge red" title="${esc(f.deprecated)}">deprecated</span>` : ''}${f.kind ? `<span class="badge">${esc(f.kind)}</span>` : ''}</div>
      ${f.sig ? `<pre class="fn-sig">${VAI.highlight(f.sig, f.lang || 'python')}</pre>` : ''}
      <div class="fn-main">
        ${f.what ? `<p class="what">${f.what}</p>` : ''}
        ${p ? `<h5>Parameter</h5><div class="table-wrap"><table class="fn-params"><thead><tr><th>Nama</th><th>Tipe · default</th><th>Arti</th></tr></thead><tbody>${p}</tbody></table></div>` : ''}
        ${f.returns ? `<h5>Return</h5><div class="fn-ret"><b>→</b> ${f.returns}</div>` : ''}
        ${f.notes && f.notes.length ? '<h5>Catatan</h5>' + list(f.notes) : ''}
        ${f.pitfalls && f.pitfalls.length ? '<h5>Jebakan umum</h5>' + list(f.pitfalls, 'pit') : ''}
        ${f.deprecated ? `<h5>Status</h5><p class="small red">${f.deprecated}</p>` : ''}
        ${f.example ? `<h5>Contoh</h5><div class="code" data-lang="${esc(f.lang || 'python')}"><script type="text/plain">${f.example.replace(/<\/script/gi, '<\\/script')}</script></div>` : ''}
      </div>
      <div class="fn-foot">${f.doc ? `<a href="${esc(f.doc)}" target="_blank" rel="noopener">Dokumentasi resmi ${I.ext}</a>` : ''}${f.version ? `<span>Diverifikasi: ${esc(f.version)}</span>` : ''}</div>
    </article>`;
  }
  VAI.fnCard = fnCard;
  /* Hub & halaman pendukung (pages/*): siapkan konten yang dirender belakangan (blok kode, istilah glosarium, tab, rumus). */
  VAI.enhance = (root) => { if (!root) return; prepareAnatomy(root); prepareLabels(root); prepareTabs(root); prepareCode(root); prepareGlossary(root); VAI.renderMath(root); };
  function renderFnRefs(root) {
    $$('.fn-ref[data-fns]', root).forEach((el) => {
      const ids = el.dataset.fns.trim() === '*' ? Object.keys(VAI.fns).filter((k) => !MOD || VAI.fns[k].mod === MOD.id) : el.dataset.fns.split(',').map((s) => s.trim()).filter(Boolean);
      el.innerHTML = ids.map((id) => { const f = VAI.fns[id]; if (!f) { VAI.missing.push('fn:' + id); console.warn('[VAI] fungsi belum terdaftar di data.js:', id); return ''; } return fnCard(f); }).join('');
    });
  }

  /* ---------------- popovers (glossary + fn) ---------------- */
  let popEl = null, popFor = null;
  function closePop() { if (popEl) { popEl.remove(); popEl = null; popFor = null; } }
  function showPop(anchor, html, cls) {
    closePop();
    popEl = D.createElement('div');
    popEl.className = 'pop ' + (cls || '');
    popEl.setAttribute('role', 'tooltip');
    popEl.innerHTML = html;
    body.appendChild(popEl);
    popFor = anchor;
    const r = anchor.getBoundingClientRect();
    const pw = popEl.offsetWidth, ph = popEl.offsetHeight;
    let left = r.left + window.scrollX + r.width / 2 - pw / 2;
    left = Math.max(12 + window.scrollX, Math.min(left, window.scrollX + D.documentElement.clientWidth - pw - 12));
    let top = r.bottom + window.scrollY + 8;
    if (r.bottom + ph + 16 > window.innerHeight && r.top > ph + 16) top = r.top + window.scrollY - ph - 8;
    popEl.style.left = left + 'px';
    popEl.style.top = top + 'px';
    if (cls === 'fnpop') { prepareCode(popEl); VAI.renderMath(popEl); }
    return popEl;
  }
  VAI.showPop = showPop; VAI.closePop = closePop;
  function glossaryHtml(t) {
    const e = VAI.glossary[gkey(t)];
    if (!e) return null;
    const m = C.modules.find((x) => x.id === e.mod);
    return `<div class="pt">${esc(e.term)}${m ? ` <small>· ${m.code}</small>` : ''}</div><div class="pd">${e.def}</div>${m && (!MOD || m.id !== MOD.id) ? `<div style="margin-top:6px"><a href="${modHref(m)}">Buka ${m.code} · ${esc(m.short)} →</a></div>` : ''}`;
  }
  function prepareGlossary(root) {
    $$('[data-g]', root).forEach((el) => {
      if (el._g) return; el._g = 1;
      if (!el.classList.contains('g')) el.classList.add('g');
      el.tabIndex = 0;
      const key = el.dataset.g || el.textContent;
      if (!VAI.glossary[gkey(key)]) VAI.missing.push('term:' + key);
    });
  }
  function bindPopovers() {
    let hoverT;
    D.addEventListener('mouseover', (e) => {
      const tipEl = e.target.closest('[data-tip]');
      if (tipEl && tipEl !== popFor && !tipEl.closest('.v3')) { clearTimeout(hoverT); hoverT = setTimeout(() => showPop(tipEl, `<div class="pd">${tipEl.getAttribute('data-tip')}</div>`), 120); return; }
      const g = e.target.closest('[data-g]');
      if (!g || g === popFor) return;
      clearTimeout(hoverT);
      hoverT = setTimeout(() => { const h = glossaryHtml(g.dataset.g || g.textContent); if (h) showPop(g, h); }, 180);
    });
    D.addEventListener('mouseout', (e) => { const g = e.target.closest('[data-g],[data-tip]'); if (g) { clearTimeout(hoverT); setTimeout(() => { if (popEl && popFor === g && !popEl.matches(':hover')) closePop(); }, 220); } });
    D.addEventListener('focusin', (e) => { const g = e.target.closest('[data-g]'); if (g) { const h = glossaryHtml(g.dataset.g || g.textContent); if (h) showPop(g, h); } });
    D.addEventListener('click', (e) => {
      const fl = e.target.closest('a.fnlink');
      if (fl) {
        e.preventDefault();
        const f = VAI.fns[fl.dataset.fn];
        if (!f) return;
        const onPage = D.getElementById('fn-' + slug(f.id));
        const pop = showPop(fl, fnCard(f).replace('class="fn"', 'class="fn" id=""') + (onPage ? `<div style="padding:0 16px 12px"><a href="#fn-${slug(f.id)}" data-jump-fn="${esc(f.id)}">Lihat kartu lengkap di halaman ↓</a></div>` : ''), 'fnpop');
        const j = $('[data-jump-fn]', pop);
        if (j) j.addEventListener('click', (ev) => { ev.preventDefault(); closePop(); onPage.scrollIntoView({ behavior: 'smooth', block: 'start' }); onPage.classList.remove('flash'); void onPage.offsetWidth; onPage.classList.add('flash'); });
        return;
      }
      const g = e.target.closest('[data-g]');
      if (g) { const h = glossaryHtml(g.dataset.g || g.textContent); if (h) showPop(g, h); return; }
      const tp = e.target.closest('[data-tip]');
      if (tp && !tp.closest('.v3')) { showPop(tp, `<div class="pd">${tp.getAttribute('data-tip')}</div>`); return; }
      if (popEl && !e.target.closest('.pop')) closePop();
    });
    D.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.matches && e.target.matches('a.fnlink')) e.target.click(); });
  }

  /* ---------------- quiz ---------------- */
  VAI.quiz = (el, qs, opts) => {
    if (typeof el === 'string') el = $(el);
    if (!el || !qs || !qs.length) return;
    const mid = (opts && opts.id) || (MOD && MOD.id);
    let answered = 0, correct = 0;
    el.classList.add('quiz');
    el.innerHTML = qs.map((q, i) => `<div class="q" data-i="${i}"><div class="q-n">Soal ${i + 1} / ${qs.length}</div><div class="q-text">${q.q}</div><div class="opts">${q.options.map((o, k) => `<button type="button" class="opt" data-k="${k}"><span class="k">${'ABCDEFG'[k]}</span><span>${o}</span></button>`).join('')}</div><div class="explain">${q.explain || ''}</div></div>`).join('') + '<div class="quiz-score" hidden></div>';
    const score = $('.quiz-score', el);
    const paint = () => {
      score.hidden = answered === 0;
      score.innerHTML = `<div><b>${correct}/${qs.length}</b> <span class="muted">benar · ${answered}/${qs.length} dijawab</span></div><div class="btn-row"><button type="button" class="btn sm" data-reset>Ulangi kuis</button></div>`;
      $('[data-reset]', score).addEventListener('click', () => VAI.quiz(el, qs, opts));
    };
    if (el._quizHandler) el.removeEventListener('click', el._quizHandler);
    el.addEventListener('click', (el._quizHandler = function onClick(e) {
      const b = e.target.closest('.opt');
      if (!b || !el.contains(b)) return;
      const qEl = b.closest('.q');
      if (qEl.classList.contains('answered')) return;
      const q = qs[+qEl.dataset.i], k = +b.dataset.k;
      qEl.classList.add('answered', k === q.answer ? 'ok' : 'no');
      $$('.opt', qEl).forEach((o) => { o.disabled = true; const kk = +o.dataset.k; if (kk === q.answer) o.classList.add('correct'); else if (kk === k) o.classList.add('wrong'); });
      answered++; if (k === q.answer) correct++;
      paint();
      if (mid) VAI.progress.update(mid, (m) => { m.quiz = { score: correct, total: qs.length, answered, at: Date.now() }; });
      if (answered === qs.length) { VAI.toast(`Skor kuis: ${correct}/${qs.length}`); paintDone(); }
    }));
    VAI.renderMath(el);
  };

  /* ---------------- hosting ---------------- */
  // Alamat untuk versi online. Kosong = tidak ada.
  //   video   : folder publik berisi v-*.mp4, bucket R2 (MP4 tidak ikut repo git)
  //   aiVoice : akar situs kursus AI Voice; bila kosong, tautan ke kursus itu menjadi teks biasa di versi online
  const HOSTING = { video: 'https://learning-videos.rikunz.online/ai-generative/', aiVoice: '' };
  const LOKAL = location.protocol === 'file:' || /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  const garis = (u) => u.replace(/\/*$/, '/');
  // Online: putar dari HOSTING.video. Lokal: putar videos/*.mp4; bila berkasnya tidak ada (hasil git clone), pindah ke HOSTING.video.
  function prepareVideoFiles() {
    if (!HOSTING.video) return;
    $$('video[src]').forEach((v) => {
      const m = /(?:^|\/)videos\/([\w-]+\.mp4)$/.exec(v.getAttribute('src'));
      if (!m) return;
      const jauh = garis(HOSTING.video) + m[1];
      if (!LOKAL) v.src = jauh;
      else v.addEventListener('error', () => { v.src = jauh; v.play().catch(() => {}); }, { once: true });
    });
  }
  VAI.neighborLinks = (el) => {
    if (LOKAL) return;
    $$('a[href*="/AI%20Voice/"]', el).forEach((a) => {
      if (HOSTING.aiVoice) { a.href = garis(HOSTING.aiVoice) + a.getAttribute('href').split('/AI%20Voice/')[1]; return; }
      const t = D.createElement('span'); t.className = a.className; t.innerHTML = a.innerHTML; a.replaceWith(t);
    });
  };

  /* ---------------- videos ---------------- */
  VAI.videos = (el, list) => {
    if (typeof el === 'string') el = $(el);
    if (!el || !list || !list.length) return;
    const isFile = location.protocol === 'file:';
    el.classList.add('videos');
    el.innerHTML = list.map((v) => {
      const url = `https://www.youtube.com/watch?v=${encodeURIComponent(v.id)}${v.start ? '&t=' + (+v.start) + 's' : ''}`;
      return `<article class="video-card"><div class="thumb" style="background-image:url('https://i.ytimg.com/vi/${encodeURIComponent(v.id)}/hqdefault.jpg')">${v.duration ? `<span class="dur">${esc(v.duration)}</span>` : ''}${isFile || v.embed === false ? `<a class="play" href="${url}" target="_blank" rel="noopener" aria-label="Tonton di YouTube">${I.play}</a>` : `<button class="play" type="button" data-yt="${esc(v.id)}" data-start="${+v.start || 0}" aria-label="Putar video">${I.play}</button>`}</div>
        <div class="vb"><div class="vt">${esc(v.title)}</div><div class="vm"><span>${esc(v.channel || '')}</span>${v.lang ? `<span>· ${esc(v.lang)}</span>` : ''}${v.year ? `<span>· ${esc(v.year)}</span>` : ''}${v.section ? `<span>· ${esc(v.section)}</span>` : ''}</div>${v.why ? `<div class="vw">${v.why}</div>` : ''}${v.embed === false && !isFile ? '<div class="vm"><span>Pemilik video tidak mengizinkan pemutaran di luar YouTube.</span></div>' : ''}
        <div class="va"><a class="btn sm" href="${url}" target="_blank" rel="noopener">Buka di YouTube ${I.ext}</a></div></div></article>`;
    }).join('') + (isFile ? '<p class="hint" style="grid-column:1/-1">Video dibuka di tab YouTube. Untuk memutar langsung di halaman, jalankan kursus lewat server lokal (lihat README: <code>serve.bat</code>).</p>' : '');
    el.addEventListener('click', (e) => {
      const b = e.target.closest('[data-yt]');
      if (!b) return;
      const th = b.closest('.thumb');
      th.innerHTML = `<iframe src="https://www.youtube-nocookie.com/embed/${encodeURIComponent(b.dataset.yt)}?autoplay=1&rel=0&start=${+b.dataset.start || 0}" title="YouTube video" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe>`;
    });
  };

  /* ---------------- references ---------------- */
  const REFKIND = { paper: 'PAPER', doc: 'DOCS', repo: 'REPO', blog: 'BLOG', book: 'BUKU', dataset: 'DATA', course: 'KURSUS', spec: 'STANDAR', video: 'VIDEO', model: 'MODEL', law: 'REGULASI' };
  VAI.refs = (el, list) => {
    if (typeof el === 'string') el = $(el);
    if (!el || !list || !list.length) return;
    el.classList.add('refs');
    el.innerHTML = list.map((r) => `<li><span class="rk">${REFKIND[r.type] || esc((r.type || 'REF').toUpperCase())}</span><div><a class="rt" href="${esc(r.url || '#')}" target="_blank" rel="noopener">${esc(r.title)}</a>${r.authors || r.year || r.venue ? `<div class="ra">${esc([r.authors, r.venue, r.year].filter(Boolean).join(' · '))}</div>` : ''}</div>${r.note ? `<div class="rn">${r.note}</div>` : ''}</li>`).join('');
  };

  /* ---------------- module glossary list ---------------- */
  function renderModuleGlossary() {
    const el = $('#glossary-list');
    if (!el || !MOD || !VAI.data[MOD.id] || !VAI.data[MOD.id].glossary) return;
    const g = VAI.data[MOD.id].glossary;
    const arr = (Array.isArray(g) ? g : Object.entries(g).map(([term, def]) => ({ term, def }))).sort((a, b) => a.term.localeCompare(b.term, 'id'));
    el.innerHTML = `<div class="table-wrap"><table><thead><tr><th style="width:28%">Istilah</th><th>Definisi</th></tr></thead><tbody>${arr.map((e) => `<tr><td><b>${esc(e.term)}</b></td><td>${e.def}</td></tr>`).join('')}</tbody></table></div>`;
  }

  /* ---------------- math ---------------- */
  VAI.renderMath = (el) => {
    if (!window.renderMathInElement || !el) return;
    try {
      window.renderMathInElement(el, {
        delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }],
        throwOnError: false, ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'], ignoredClasses: ['code', 'fn-sig', 'no-math'],
      });
    } catch (e) { console.warn('[VAI] KaTeX:', e); }
  };

  /* ---------------- labs (lazy, isolated) ---------------- */
  const labQ = [];
  VAI.lab = (id, fn, opts) => {
    const run = () => {
      const el = D.getElementById(id);
      if (!el) { console.error('[VAI] lab tidak ditemukan: #' + id); return; }
      if (el._labInit) return; el._labInit = true;
      try { fn(el); }
      catch (e) {
        console.error('[VAI] lab "' + id + '" gagal:', e);
        const box = D.createElement('div');
        box.className = 'callout warn';
        box.style.margin = '12px 18px';
        box.innerHTML = `<p><b>Lab gagal dimuat.</b> ${esc(e.message || e)}</p>`;
        el.appendChild(box);
      }
    };
    labQ.push({ id, run, lazy: !(opts && opts.eager) });
    if (isReady) startLabs();
  };
  let labIO = null;
  function startLabs() {
    if (!('IntersectionObserver' in window)) { labQ.splice(0).forEach((l) => l.run()); return; }
    labIO = labIO || new IntersectionObserver((ents) => ents.forEach((en) => { if (en.isIntersecting) { const l = en.target._labRun; labIO.unobserve(en.target); if (l) l(); } }), { rootMargin: '700px 0px' });
    labQ.splice(0).forEach((l) => {
      const el = D.getElementById(l.id);
      if (!el || !l.lazy) { l.run(); return; }
      el._labRun = l.run;
      labIO.observe(el);
    });
  }

  /* ---------------- hero default visual ---------------- */
  /** Animasi forward/reverse diffusion pada pemandangan prosedural: x_t = √ᾱ·x0 + √(1−ᾱ)·ε (jadwal cosine). Butuh img.js. */
  VAI.heroDenoise = (container) => {
    if (!window.IMG) return;
    const cv = D.createElement('canvas'); container.prepend(cv);
    const ctx = cv.getContext('2d'), W = 104, H = 66, n = W * H, x0 = IMG.gen.senja(H, W), rng = IMG.rng(5), eps = rng.randn(3 * n), xt = IMG.make(3, H, W);
    const acp = (t) => Math.cos(((t + 0.008) / 1.008) * (Math.PI / 2)) ** 2, reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const mix = (t) => { const a = acp(t), p = Math.sqrt(a), q = Math.sqrt(1 - a); for (let i = 0; i < 3 * n; i++) xt.data[i] = 0.5 + 0.5 * (p * (2 * x0.data[i] - 1) + q * eps[i] * 0.85); return IMG.toCanvas(xt); };
    const FR = [1, 0.75, 0.5, 0.28, 0], thumbs = FR.map(mix);
    let w = 0, h = 0, clock = 0, vis = true, raf = 0, last = 0, cur = null, curT = -1;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = container.clientWidth || 300; h = container.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    // siklus 11 s: diam di noise → denoise → diam di gambar → kembali ke noise
    const tOf = (c) => { const u = (c % 11) / 11; return u < 0.06 ? 1 : u < 0.56 ? 1 - ((u - 0.06) / 0.5) ** 0.85 : u < 0.8 ? 0 : (u - 0.8) / 0.2; };
    const draw = () => {
      const t = reduce ? 0.35 : tOf(clock), q = Math.round(t * 200) / 200; if (q !== curT) { cur = mix(q); curT = q; }
      const css = VAI.css, ink = css('--ink'), mut = css('--muted'), acc = css('--accent'), strip = 74;
      ctx.clearRect(0, 0, w, h); ctx.imageSmoothingEnabled = false;
      const bh = h - strip, k = Math.max(w / W, bh / H), iw = W * k, ih = H * k; ctx.save(); ctx.beginPath(); ctx.rect(0, 0, w, bh); ctx.clip(); ctx.drawImage(cur, (w - iw) / 2, (bh - ih) / 2, iw, ih); ctx.restore();
      const lbl = 't = ' + Math.round(q * 1000) + '   ᾱ = ' + acp(q).toFixed(3); ctx.font = '600 12px ' + css('--font-mono'); const lw = ctx.measureText(lbl).width + 18; ctx.fillStyle = 'rgba(8,9,14,.72)'; ctx.fillRect(12, 12, lw, 25); ctx.fillStyle = '#fff'; ctx.fillText(lbl, 21, 29);
      const pad = 14, y = bh + 12, tw = Math.min(58, (w - 2 * pad) / 6.2), th = (tw * H) / W, x1 = pad + tw / 2, x2 = w - pad - tw / 2; ctx.strokeStyle = css('--line-2'); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x1, y + th + 9); ctx.lineTo(x2, y + th + 9); ctx.stroke();
      FR.forEach((f, i) => { const x = x1 + (1 - f) * (x2 - x1); ctx.drawImage(thumbs[i], x - tw / 2, y, tw, th); ctx.strokeStyle = Math.abs(f - q) < 0.09 ? acc : css('--line-2'); ctx.lineWidth = Math.abs(f - q) < 0.09 ? 2 : 1; ctx.strokeRect(x - tw / 2 + 0.5, y + 0.5, tw - 1, th - 1); });
      ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(x1 + (1 - q) * (x2 - x1), y + th + 9, 5, 0, 7); ctx.fill();
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 40) return; clock += Math.min(0.1, (now - last) / 1000 || 0.04); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(container);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) raf = requestAnimationFrame(loop); else draw(); }).observe(container);
    window.addEventListener('vai:theme', draw);
  };

  /* ---------------- komponen kursus Generative AI (Fase 0B) ---------------- */
  /** Peta anatomi LLM (R00 G3, MEDIA-PLAN §3): <div data-anatomy="seg-mixer seg-ffn"></div> → SVG kecil, segmen aktif disorot. */
  const ANAT = {
    'seg-token': ['token', 'yellow', 'Token keluaran; dimasukkan lagi sebagai input berikutnya (autoregresif).'],
    'seg-sampling': ['sampling', 'muted', 'Memilih token dari distribusi peluang (greedy, temperature, top-p, …).'],
    'seg-logit': ['logit', 'orange', 'Skor mentah untuk setiap token di vocabulary, bentuk (B, T, V).'],
    'seg-unembedding': ['unembedding', 'muted', 'Proyeksi vektor d dimensi ke V skor token (sering berbagi bobot dengan embedding).'],
    'seg-norm-akhir': ['norm akhir', 'muted', 'Normalisasi terakhir sebelum unembedding.'],
    'seg-ffn': ['FFN / MoE', 'green', 'Feed-forward per token (fully connected) atau Mixture of Experts.'],
    'seg-norm': ['norm', 'muted', 'LayerNorm/RMSNorm sebelum tiap sublayer (pre-norm).'],
    'seg-mixer': ['mixer urutan', 'violet', 'Mencampur informasi antar posisi: self-attention atau penggantinya.'],
    'seg-residual': ['residual', 'cyan', 'Aliran residual: tiap sublayer menambahkan hasilnya ke aliran ini.'],
    'seg-embedding': ['embedding', 'cyan', 'Tabel V × d: ID token memilih satu baris vektor, bentuk (B, T, d).'],
    'seg-posisi': ['posisi', 'muted', 'Informasi urutan (posisi terlatih, sinusoidal, atau RoPE).'],
    'seg-id': ['ID', 'yellow', 'Deret bilangan bulat hasil tokenizer, bentuk (B, T).'],
    'seg-tokenizer': ['tokenizer', 'muted', 'Program terpisah yang memecah teks menjadi token (BPE dan kawan-kawan).'],
    'seg-teks': ['teks', 'yellow', 'Teks masukan.'],
    'ring-training': ['training', 'accent', 'Data, loss, optimizer, post-training: bobot berubah.'],
    'ring-inferensi': ['inferensi', 'accent', 'KV cache, kuantisasi, serving: bobot tetap.'],
    'ring-pemakaian': ['pemakaian', 'accent', 'Konteks, retrieval, tool, agent: model dipakai dalam sistem.'],
  };
  VAI.ANATOMY_SEGMENTS = Object.keys(ANAT);
  VAI.anatomy = (el, active) => {
    const on = new Set(String(active == null ? el.dataset.anatomy || '' : active).split(/[\s,]+/).filter(Boolean));
    on.forEach((s) => { if (!ANAT[s]) { VAI.missing.push('anatomy:' + s); console.warn('[VAI] segmen anatomi tidak dikenal:', s); } });
    const W = 250, cx = 118, bw = 124, bh = 20, cls = (id) => `an-seg${on.has(id) ? ' on' : ''}`;
    const chip = (id, y, extra = '') => { const [lab, col, tip] = ANAT[id]; return `<g class="${cls(id)}" data-seg="${id}"${extra}><title>${esc(lab)}: ${esc(tip)}</title><rect x="${cx - bw / 2}" y="${y - bh / 2}" width="${bw}" height="${bh}" rx="6" style="--c:var(--${col})"${col === 'muted' ? ' class="gray"' : ''}/><text x="${cx}" y="${y + 4}">${esc(lab)}</text></g>`; };
    const plus = (y) => `<g class="an-plus"><circle cx="${cx}" cy="${y}" r="7"/><text x="${cx}" y="${y + 4}">+</text></g>`;
    const up = (y1, y2) => `<line class="an-arrow" x1="${cx}" y1="${y1}" x2="${cx}" y2="${y2}" marker-end="url(#an-head)"/>`;
    const ring = (id, k) => { const p = 2 + k * 10, [lab, , tip] = ANAT[id], lx = [0.2, 0.5, 0.8][k] * W; return `<g class="an-ring${on.has(id) ? ' on' : ''}" data-seg="${id}"><title>${esc(lab)}: ${esc(tip)}</title><rect x="${p}" y="${p + 6}" width="${W - 2 * p}" height="${500 - 2 * p - 6}" rx="${14 - k * 2}"/><text x="${lx}" y="${p + 9}">${esc(lab)}</text></g>`; };
    const Y = { tok: 66, smp: 94, lgt: 122, une: 150, nrm: 178, bt: 198, p2: 214, ffn: 238, n2: 264, p1: 288, mix: 312, n1: 338, bb: 352, emb: 374, id: 402, tkz: 430, txt: 458 };
    const svg = `<svg class="an-svg" viewBox="0 0 ${W} 500" role="img" aria-label="Peta anatomi LLM${on.size ? ': ' + [...on].map((s) => (ANAT[s] || [s])[0]).join(', ') : ''}">
      <defs><marker id="an-head" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,8 L4,0 L8,8 z" class="an-headfill"/></marker></defs>
      ${ring('ring-training', 0)}${ring('ring-inferensi', 1)}${ring('ring-pemakaian', 2)}
      <g class="an-block"><rect x="${cx - bw / 2 - 18}" y="${Y.bt}" width="${bw + 36}" height="${Y.bb - Y.bt}" rx="8"/><text x="${cx + bw / 2 + 14}" y="${Y.bt + 14}" text-anchor="end">× L</text></g>
      <g class="${cls('seg-residual')}" data-seg="seg-residual"><title>residual: ${esc(ANAT['seg-residual'][2])}</title><path class="an-res" d="M${cx - bw / 2 - 8},${Y.emb - 10} V${Y.nrm + 10}"/><path class="an-res thin" d="M${cx - bw / 2 - 8},${Y.p1} H${cx - 7} M${cx - bw / 2 - 8},${Y.p2} H${cx - 7}"/></g>
      ${chip('seg-token', Y.tok)}${up(Y.smp - 10, Y.tok + 12)}${chip('seg-sampling', Y.smp)}${up(Y.lgt - 10, Y.smp + 12)}${chip('seg-logit', Y.lgt)}${up(Y.une - 10, Y.lgt + 12)}
      ${chip('seg-unembedding', Y.une)}${up(Y.nrm - 10, Y.une + 12)}${chip('seg-norm-akhir', Y.nrm)}${up(Y.p2 - 7, Y.nrm + 12)}
      ${plus(Y.p2)}${up(Y.ffn - 10, Y.p2 + 9)}${chip('seg-ffn', Y.ffn)}${up(Y.n2 - 10, Y.ffn + 12)}${chip('seg-norm', Y.n2)}${up(Y.p1 - 7, Y.n2 + 12)}
      ${plus(Y.p1)}${up(Y.mix - 10, Y.p1 + 9)}${chip('seg-mixer', Y.mix)}${up(Y.n1 - 10, Y.mix + 12)}${chip('seg-norm', Y.n1)}${up(Y.emb - 10, Y.n1 + 12)}
      ${chip('seg-embedding', Y.emb)}<g class="${cls('seg-posisi')}" data-seg="seg-posisi"><title>posisi: ${esc(ANAT['seg-posisi'][2])}</title><rect x="${cx + bw / 2 + 6}" y="${Y.emb - 9}" width="44" height="18" rx="5" class="gray dashed"/><text x="${cx + bw / 2 + 28}" y="${Y.emb + 4}" class="small">posisi</text></g>
      ${up(Y.id - 10, Y.emb + 12)}${chip('seg-id', Y.id)}${up(Y.tkz - 10, Y.id + 12)}${chip('seg-tokenizer', Y.tkz)}${up(Y.txt - 10, Y.tkz + 12)}${chip('seg-teks', Y.txt)}
      <path class="an-loop" d="M${cx + bw / 2},${Y.tok} H${W - 30} V${Y.id} H${cx + bw / 2 + 6}" marker-end="url(#an-head2)"/>
      <defs><marker id="an-head2" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="an-headfill"/></marker></defs>
      <text class="an-shape" x="${cx + bw / 2 + 3}" y="${Y.id + 3}">(B,T)</text><text class="an-shape" x="${cx - bw / 2 + 2}" y="${Y.bt - 4}">(B,T,d)</text><text class="an-shape" x="${cx + bw / 2 + 3}" y="${Y.lgt + 3}">(B,T,V)</text>
    </svg>`;
    const names = [...on].filter((s) => ANAT[s]).map((s) => ANAT[s][0]);
    el.classList.add('anatomy');
    el.innerHTML = `<div class="an-cap"><b>Kamu di sini</b>${names.length ? esc(names.join(' · ')) : 'gambaran umum'}</div>${svg}`;
  };
  function prepareAnatomy(root) { $$('[data-anatomy]', root).forEach((el) => { if (!el.dataset.ready) { el.dataset.ready = '1'; VAI.anatomy(el); } }); }
  /** Label klaim (resmi/terukur/spekulasi) dan kotak sumber · tanggal. */
  const CLAIM = { resmi: 'Dari dokumen resmi vendor atau paper; belum tentu diverifikasi pihak lain.', terukur: 'Diukur sendiri atau oleh pihak independen dengan metode yang disebut.', spekulasi: 'Dugaan dari bukti tidak langsung; vendor tidak mengonfirmasi.' };
  function prepareLabels(root) {
    $$('.claim[data-claim]', root).forEach((el) => { const k = el.dataset.claim; if (!CLAIM[k]) { VAI.missing.push('claim:' + k); return; } el.classList.add('claim-' + k); if (!el.textContent.trim()) el.textContent = k; if (!el.title) el.title = CLAIM[k]; });
    $$('.src-date', root).forEach((el) => { if (el.dataset.ready) return; el.dataset.ready = '1'; if (!el.innerHTML.trim() && (el.dataset.sumber || el.dataset.tanggal)) el.innerHTML = `<span class="sd-k">Sumber</span> ${esc(el.dataset.sumber || '—')} <span class="sd-k">Tanggal</span> ${esc(el.dataset.tanggal || '—')}`; });
  }
  /** Hero default kursus: Bahasa Mini dibangkitkan token demi token; batang = peluang eksak token berikutnya (TXT.mini.nextDist, praterhitung). */
  const HERO_STEPS = [{"next":"budi","top":[["budi",0.072],["sari",0.072],["made",0.072],["ucok",0.072],["dewi",0.072]]},{"next":"membeli","top":[["membeli",0.343],["tinggal",0.116],["melihat",0.081],["makan",0.081],["membaca",0.081]]},{"next":"pintu","top":[["buku",0.114],["bola",0.114],["pintu",0.114],["kursi",0.114],["meja",0.114]]},{"next":".","top":[[".",0.902],["di",0.027],["itu",0.022],["besar",0.007],["kecil",0.007]]},{"next":"dia","top":[["dia",0.93],["</s>",0.07]]},{"next":"melihat","top":[["membuka",0.5],["melihat",0.5]]},{"next":"pintu","top":[["pintu",1]]},{"next":"itu","top":[["itu",1]]},{"next":".","top":[[".",1]]},{"next":"</s>","top":[["</s>",1]]}];
  VAI.heroTokens = (container) => {
    const cv = D.createElement('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'Animasi: model bahasa memilih token berikutnya satu per satu berdasarkan peluang.'); container.appendChild(cv);
    const ctx = cv.getContext('2d'), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches; let w = 300, h = 300, clock = 0, last = 0, raf = 0, vis = false;
    const size = () => { const dpr = Math.min(2, devicePixelRatio || 1); w = container.clientWidth || 300; h = container.clientHeight || 300; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.width = w + 'px'; cv.style.height = h + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); };
    const PER = 1.6, N = HERO_STEPS.length, CYCLE = N * PER + 2.4;
    const rr = (x, y, ww, hh, r) => { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + ww, y, x + ww, y + hh, r); ctx.arcTo(x + ww, y + hh, x, y + hh, r); ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + ww, y, r); ctx.closePath(); };
    const draw = () => {
      const css = VAI.css, ink = css('--ink'), mut = css('--muted'), acc = css('--accent'), cyan = css('--cyan'), line = css('--line-2'), mono = css('--font-mono') || 'monospace';
      const t = reduce ? N * PER - 0.01 : clock % CYCLE, k = Math.min(N - 1, Math.floor(t / PER)), ph = Math.min(1, (t - k * PER) / PER), done = t >= N * PER;
      ctx.clearRect(0, 0, w, h);
      const pad = 16, nShown = done ? N : k + (ph > 0.72 ? 1 : 0), words = HERO_STEPS.slice(0, nShown).map((s) => s.next);
      ctx.font = `600 ${Math.max(12, Math.min(15, w / 26))}px ${mono}`; ctx.textBaseline = 'middle';
      let x = pad, y = pad + 14; const chipH = 26;
      ctx.fillStyle = mut; ctx.font = `500 11px ${mono}`; ctx.fillText('<s>', x, y); x += ctx.measureText('<s>').width + 8; ctx.font = `600 ${Math.max(12, Math.min(15, w / 26))}px ${mono}`;
      words.forEach((wd, i) => { const tw = ctx.measureText(wd).width + 14; if (x + tw > w - pad) { x = pad; y += chipH + 6; } ctx.globalAlpha = 0.2; ctx.fillStyle = i === nShown - 1 && !done ? acc : cyan; rr(x, y - chipH / 2, tw, chipH, 6); ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = i === nShown - 1 && !done ? acc : line; ctx.lineWidth = 1; rr(x + 0.5, y - chipH / 2 + 0.5, tw - 1, chipH - 1, 6); ctx.stroke(); ctx.fillStyle = ink; ctx.fillText(wd, x + 7, y + 1); x += tw + 6; });
      const step = HERO_STEPS[done ? N - 1 : k], top0 = y + chipH / 2 + 30, rowH = Math.max(18, Math.min(44, (h - top0 - pad) / 5)), fs = Math.round(Math.max(11, Math.min(15, rowH * 0.42))), lw = Math.min(110, w * 0.3), bwMax = w - pad * 2 - lw - 58;
      ctx.fillStyle = mut; ctx.font = `600 ${Math.min(13, fs)}px ${mono}`; ctx.fillText(done ? 'kalimat selesai: tiap token dipilih dari peluang eksak' : 'peluang token berikutnya (Bahasa Mini, eksak)', pad, top0 - 12);
      step.top.forEach(([tok, p], i) => { const yy = top0 + i * rowH + rowH / 2, chosen = tok === step.next, grow = reduce || done ? 1 : Math.min(1, ph / 0.45); ctx.font = `500 ${fs}px ${mono}`; ctx.fillStyle = chosen && ph > 0.55 ? ink : mut; ctx.textAlign = 'right'; ctx.fillText(tok, pad + lw - 8, yy); ctx.textAlign = 'left'; ctx.globalAlpha = chosen && ph > 0.55 ? 0.95 : 0.5; ctx.fillStyle = chosen && ph > 0.55 ? acc : cyan; rr(pad + lw, yy - rowH * 0.32, Math.max(2, bwMax * p * grow), rowH * 0.64, 3); ctx.fill(); ctx.globalAlpha = 1; ctx.fillStyle = mut; ctx.fillText(p.toFixed(3).replace('.', ','), pad + lw + Math.max(2, bwMax * p * grow) + 6, yy); });
    };
    const loop = (now) => { if (!vis) return; raf = requestAnimationFrame(loop); if (now - last < 33) return; clock += Math.min(0.1, (now - last) / 1000 || 0.033); last = now; draw(); };
    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(container);
    new IntersectionObserver((e) => { vis = e[e.length - 1].isIntersecting; cancelAnimationFrame(raf); if (vis && !reduce) { last = performance.now(); raf = requestAnimationFrame(loop); } else draw(); }).observe(container);
    window.addEventListener('vai:theme', draw);
  };

  /* ---------------- search ---------------- */
  function buildSearch() {
    const modal = D.createElement('div');
    modal.className = 'search-modal';
    modal.innerHTML = '<div class="search-box" role="dialog" aria-label="Cari materi"><input type="search" id="vai-search-input" placeholder="Cari modul, konsep, fungsi, istilah… (mis. attention, CFG, adaLN, splat)" autocomplete="off"><div class="search-results" id="vai-search-results"></div></div>';
    body.appendChild(modal);
    const inp = $('input', modal), res = $('.search-results', modal);
    let sel = 0, items = [];
    const local = () => {
      const arr = [];
      C.modules.filter((m) => VAI.isBuilt(m.id)).forEach((m) => arr.push({ t: `${m.code} · ${m.title}`, s: 'Modul', h: modHref(m) }));
      const S = window.VAI_SEARCH || [];
      // bagian modul aktif dari DOM hanya jika indeks lintas-modul belum mencakup modul ini (hindari entri ganda)
      if (MOD && !S.some((e) => e.h.startsWith('modules/' + MOD.folder + '/'))) $$('main .sec').forEach((s) => arr.push({ t: `${s.dataset.num} ${$('h2', s) ? $('h2', s).textContent.replace(s.dataset.num, '').trim() : ''}`, s: `${MOD.code} · bagian`, h: '#' + s.id }));
      S.forEach((e) => arr.push({ t: e.t, s: e.s, h: ROOT + e.h, x: e.x }));
      Object.values(VAI.glossary).forEach((g) => { const m = C.modules.find((x) => x.id === g.mod); if (m && !arr.some((a) => a.t === g.term && a.s.startsWith('Istilah'))) arr.push({ t: g.term, s: 'Istilah · ' + m.code, h: modHref(m) + '#glossary', x: g.def.replace(/<[^>]+>/g, '') }); });
      return arr;
    };
    let index = null;
    const run = () => {
      index = index || local();
      const q = inp.value.trim().toLowerCase();
      if (!q) { items = index.filter((e) => e.s === 'Modul').slice(0, 20); }
      else {
        const words = q.split(/\s+/);
        items = index.map((e) => { const T = e.t.toLowerCase(), X = (e.x || '').toLowerCase(); let sc = 0; for (const w of words) { if (T.includes(w)) sc += T.startsWith(w) || T.includes(' ' + w) ? 5 : 3; else if (X.includes(w)) sc += 1; else return null; } return { e, sc }; }).filter(Boolean).sort((a, b) => b.sc - a.sc).slice(0, 40).map((x) => x.e);
      }
      sel = 0;
      res.innerHTML = items.length ? items.map((e, i) => `<a href="${esc(e.h)}" class="${i === 0 ? 'sel' : ''}"><div class="rt">${esc(e.t)}</div><div class="rs">${esc(e.s)}${e.x ? ' — ' + esc(e.x.slice(0, 140)) : ''}</div></a>`).join('') : '<div class="search-empty">Tidak ada hasil. Coba kata kunci lain.</div>';
    };
    inp.addEventListener('input', run);
    inp.addEventListener('keydown', (e) => {
      const as = $$('a', res);
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); sel = (sel + (e.key === 'ArrowDown' ? 1 : -1) + as.length) % Math.max(1, as.length); as.forEach((a, i) => a.classList.toggle('sel', i === sel)); if (as[sel]) as[sel].scrollIntoView({ block: 'nearest' }); }
      if (e.key === 'Enter' && as[sel]) { e.preventDefault(); as[sel].click(); close(); }
    });
    res.addEventListener('click', (e) => { if (e.target.closest('a')) close(); });
    modal.addEventListener('click', (e) => { if (e.target === modal) close(); });
    const open = () => { modal.classList.add('open'); inp.value = ''; run(); setTimeout(() => inp.focus(), 10); };
    const close = () => modal.classList.remove('open');
    VAI.openSearch = open;
    D.addEventListener('click', (e) => { if (e.target.closest('[data-search]')) open(); });
    D.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); open(); }
      if (e.key === 'Escape') { close(); closePop(); body.classList.remove('nav-open'); }
    });
  }

  /* ---------------- init ---------------- */
  function init() {
    if (!body.classList.contains('course')) body.classList.add('course');
    renderSidebar();
    renderTopbar();
    prepareSections();
    renderSecList();
    renderPrereqChips();
    prepareCallouts();
    prepareAnatomy(D);
    prepareLabels(D);
    prepareTabs(D);
    renderFnRefs(D);
    prepareCode(D);
    prepareGlossary(D);
    prepareControls(D);
    bindPopovers();
    buildSearch();
    paintThemeBtns();
    D.addEventListener('click', (e) => { if (e.target.closest('[data-theme-toggle]')) VAI.setTheme(VAI.theme() === 'dark' ? 'light' : 'dark'); });
    if (MOD && VAI.data[MOD.id]) {
      const d = VAI.data[MOD.id];
      if (d.quiz && $('#quiz')) VAI.quiz('#quiz', d.quiz);
      if (d.videos && $('#videos')) VAI.videos('#videos', d.videos);
      if (d.refs && $('#refs')) VAI.refs('#refs', d.refs);
      renderModuleGlossary();
    }
    prepareVideoFiles();
    VAI.neighborLinks(D);
    $$('.hero-viz[data-default]').forEach((h) => (h.dataset.default === 'denoise' ? VAI.heroDenoise(h) : VAI.heroTokens(h)));
    renderModNav();
    renderFooter();
    VAI.renderMath($('main') || body);
    scrollSpy();
    window.addEventListener('vai:progress', () => { paintDone(); });
    isReady = true;
    readyQ.splice(0).forEach((fn) => { try { fn(); } catch (e) { console.error('[VAI] onReady error:', e); } });
    startLabs();
    if (location.hash) { const t = D.getElementById(location.hash.slice(1)); if (t) setTimeout(() => t.scrollIntoView(), 60); }
    if (VAI.missing.length) console.warn('[VAI] referensi hilang:', VAI.missing.join(', '));
  }
  if (D.readyState === 'loading') D.addEventListener('DOMContentLoaded', init); else setTimeout(init, 0);
})();
