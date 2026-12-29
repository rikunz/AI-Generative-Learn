/* ==========================================================================
   glosarium.js — pages/glosarium.html
   Sumber data: window.VAI_GLOSSARY_ALL = [{term, def, mod, aka, also}] (build-index.mjs).
   Fitur: daftar A–Z, pencarian (istilah, sinonim, isi definisi), saring per modul,
   tautan langsung #t-<slug>, rumus KaTeX di definisi.
   ========================================================================== */
(function () {
  'use strict';
  const C = window.VAI_CURRICULUM;
  const G = (window.VAI_GLOSSARY_ALL || []).slice();
  const D = document;
  const $ = (s, r) => (r || D).querySelector(s);
  const $$ = (s, r) => Array.from((r || D).querySelectorAll(s));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const slug = (s) => String(s).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9\u0370-\u03ff]+/g, '-').replace(/^-|-$/g, '');
  const norm = (s) => String(s || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  const strip = (html) => String(html || '').replace(/<[^>]+>/g, ' ').replace(/\\[()[\]]/g, ' ');
  const byId = Object.fromEntries(C.modules.map((m) => [m.id, m]));
  const partIdx = Object.fromEntries(C.parts.map((p, i) => [p.id, i + 1]));
  const modTag = (id, hash) => { const m = byId[id]; return m ? `<a class="mod-tag" href="${VAI.modHref(m)}${hash || ''}" style="--pc: var(--part-${partIdx[m.part]})" title="${esc(m.code)} · ${esc(m.title)}">${m.code}</a>` : ''; };
  // huruf Yunani di awal istilah (μ-law, λ, …) dikelompokkan ke huruf Latin padanannya
  const GREEK = { 'α': 'A', 'β': 'B', 'γ': 'G', 'δ': 'D', 'ε': 'E', 'θ': 'T', 'λ': 'L', 'μ': 'M', 'π': 'P', 'σ': 'S', 'τ': 'T', 'φ': 'F', 'ω': 'O' };
  const letterOf = (t) => { const c = norm(t).charAt(0); if (GREEK[c]) return GREEK[c]; return /[a-z]/.test(c) ? c.toUpperCase() : '#'; };

  const items = G.map((e) => ({ e, L: letterOf(e.term), id: 't-' + slug(e.term), mods: [e.mod].concat(e.also || []), name: norm([e.term].concat(e.aka || []).join(' \u0001 ')), hay: norm([e.term].concat(e.aka || [], strip(e.def)).join(' \u0001 ')) }));
  // id unik (jaga-jaga bila dua istilah menghasilkan slug sama)
  const seen = {};
  items.forEach((it) => { if (seen[it.id]) { seen[it.id] += 1; it.id += '-' + seen[it.id]; } else seen[it.id] = 1; });
  const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').concat('#');

  function render() {
    const list = $('#gl-list');
    const groups = {};
    const head = '<h2 class="pg-letter gl-sh" id="gl-sh-name" style="order:1" hidden>Nama istilah cocok</h2><h2 class="pg-letter gl-sh" id="gl-sh-def" style="order:3" hidden>Disebut di definisi</h2>';
    items.forEach((it) => { (groups[it.L] = groups[it.L] || []).push(it); });
    list.innerHTML = head + LETTERS.filter((L) => groups[L]).map((L) => `<section class="gl-group" data-letter="${L}">
      <h2 class="pg-letter" id="huruf-${L === '#' ? 'lain' : L}">${L === '#' ? 'Lainnya' : L}</h2>
      ${groups[L].map((it) => {
        const e = it.e, m = byId[e.mod];
        const aka = (e.aka || []).length ? `<span class="gl-aka">juga: ${(e.aka || []).map(esc).join(' · ')}</span>` : '';
        const also = (e.also || []).length ? `<span>· juga didefinisikan di</span>${e.also.map((x) => modTag(x, '#glossary-list')).join('')}` : '';
        return `<article class="gl-item" id="${it.id}" data-mods="${it.mods.join(' ')}">
          <div class="gl-term"><a href="#${it.id}" style="color:inherit;text-decoration:none">${esc(e.term)}</a>${aka}</div>
          <div><div class="gl-def">${e.def}</div><div class="gl-meta">${modTag(e.mod, '#glossary-list')}<span>${m ? esc(m.short) : ''}</span>${also}</div></div>
        </article>`;
      }).join('')}
    </section>`).join('');
    VAI.renderMath(list);
  }
  function renderAZ(counts) {
    const az = $('#gl-az');
    az.innerHTML = LETTERS.map((L) => (counts[L] ? `<a href="#huruf-${L === '#' ? 'lain' : L}" title="${counts[L]} istilah">${L}</a>` : `<span aria-hidden="true">${L}</span>`)).join('');
  }
  function apply() {
    const q = norm($('#gl-q').value.trim());
    const mod = $('#gl-mod').value;
    const words = q.split(/\s+/).filter(Boolean);
    const counts = {};
    let n = 0, nName = 0, nDef = 0;
    const searching = words.length > 0;
    items.forEach((it) => {
      const inMod = !mod || it.mods.includes(mod);
      const byName = inMod && searching && words.every((w) => it.name.includes(w));
      const ok = inMod && (byName || words.every((w) => it.hay.includes(w)));
      const el = D.getElementById(it.id);
      if (el) { el.hidden = !ok; el.style.order = searching ? (byName ? 2 : 4) : ''; }
      if (ok) { n++; counts[it.L] = (counts[it.L] || 0) + 1; if (searching) { if (byName) nName++; else nDef++; } }
    });
    $$('.gl-group').forEach((g) => { g.hidden = !counts[g.dataset.letter]; });
    // saat mencari: urutan datar — cocok di nama istilah dulu, lalu yang hanya disebut di definisi (masing-masing tetap A–Z)
    $('#gl-list').classList.toggle('searching', searching);
    $('#gl-sh-name').hidden = !nName; $('#gl-sh-def').hidden = !nDef;
    $('#gl-az').hidden = searching;
    renderAZ(counts);
    $('#gl-count').textContent = n === items.length ? `${items.length} istilah` : `${n} dari ${items.length} istilah`;
    $('#gl-empty').hidden = n > 0;
  }
  function jumpToHash() {
    const h = decodeURIComponent(location.hash.slice(1));
    if (!h) return;
    const el = D.getElementById(h);
    if (!el) return;
    if (el.hidden || (el.closest('.gl-group') && el.closest('.gl-group').hidden)) { $('#gl-q').value = ''; $('#gl-mod').value = ''; apply(); }
    $$('.gl-item.hit').forEach((x) => x.classList.remove('hit'));
    if (el.classList.contains('gl-item')) el.classList.add('hit');
    setTimeout(() => el.scrollIntoView({ block: 'start' }), 30);
  }

  VAI.onReady(() => {
    const sel = $('#gl-mod');
    const perMod = {};
    items.forEach((it) => it.mods.forEach((m) => { perMod[m] = (perMod[m] || 0) + 1; }));
    sel.insertAdjacentHTML('beforeend', C.modules.filter((m) => perMod[m.id]).map((m) => `<option value="${m.id}">${m.code} · ${esc(m.short)} (${perMod[m.id]})</option>`).join(''));
    const lede = $('#gl-lede');
    const nMods = Object.keys(perMod).length;
    if (lede) lede.textContent = `${items.length} istilah teknis dari ${nMods} modul, beserta definisi singkat, sinonim, dan modul tempat istilah itu dibahas.`;
    render();
    apply();
    $('#gl-q').addEventListener('input', VAI.debounce(apply, 120));
    sel.addEventListener('change', apply);
    window.addEventListener('hashchange', jumpToHash);
    jumpToHash();
  });
})();
