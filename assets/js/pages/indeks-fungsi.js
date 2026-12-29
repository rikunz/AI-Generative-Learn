/* ==========================================================================
   indeks-fungsi.js — pages/indeks-fungsi.html
   Sumber data: window.VAI_FNS_ALL = [{...kartu fungsi, mod, onPage}] (build-index.mjs),
   urut modul. Fungsi dengan id sama di beberapa modul ditampilkan sekali (kartu modul
   paling awal) + tautan ke kartu di modul lain.
   Kartu dirender saat baris dibuka (VAI.fnCard + VAI.enhance) agar halaman ringan.
   Tautan langsung: #fn-<slug(id)> (slug sama dengan course.js / halaman modul).
   ========================================================================== */
(function () {
  'use strict';
  const C = window.VAI_CURRICULUM;
  const F = window.VAI_FNS_ALL || [];
  const D = document;
  const $ = (s, r) => (r || D).querySelector(s);
  const $$ = (s, r) => Array.from((r || D).querySelectorAll(s));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, ''); // = course.js
  const norm = (s) => String(s || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  const strip = (html) => String(html || '').replace(/<[^>]+>/g, ' ').replace(/\\[()[\]]/g, ' ');
  const byId = Object.fromEntries(C.modules.map((m) => [m.id, m]));
  const partIdx = Object.fromEntries(C.parts.map((p, i) => [p.id, i + 1]));
  const modTag = (id, hash, title) => { const m = byId[id]; return m ? `<a class="mod-tag" href="${VAI.modHref(m)}${hash || ''}" style="--pc: var(--part-${partIdx[m.part]})" title="${esc(title || m.code + ' · ' + m.title)}">${m.code}</a>` : ''; };

  // satu entri per id fungsi; F sudah urut modul → kemunculan pertama = modul paling awal
  const map = new Map();
  F.forEach((f) => {
    const x = map.get(f.id);
    if (!x) map.set(f.id, { f, mods: [f.mod] });
    else if (!x.mods.includes(f.mod)) x.mods.push(f.mod);
  });
  const fns = Array.from(map.values());
  fns.forEach((x) => {
    x.s = slug(x.f.id);
    x.lib = x.f.lib || 'lainnya';
    x.name = norm([x.f.id, x.f.name || ''].concat(x.f.aliases || []).join(' \u0001 '));
    x.hay = norm([x.f.id, x.f.name || '', x.lib, strip(x.f.what), x.f.sig || ''].concat(x.f.aliases || []).join(' \u0001 '));
  });
  const libs = Array.from(new Set(fns.map((x) => x.lib))).sort((a, b) => a.localeCompare(b, 'id', { sensitivity: 'base' }));
  const libSlug = (l) => 'lib-' + slug(l);
  const libCount = {};
  fns.forEach((x) => { libCount[x.lib] = (libCount[x.lib] || 0) + 1; });
  // daftarkan kartu kanonik agar nama fungsi di blok contoh bisa diklik (popover kartu)
  fns.forEach((x) => { VAI.fns[x.f.id] = x.f; });

  function render() {
    const list = $('#fx-list');
    const head = '<h2 class="pg-letter fx-sh" id="fx-sh-name" style="order:1" hidden>Nama fungsi cocok</h2><h2 class="pg-letter fx-sh" id="fx-sh-desc" style="order:3" hidden>Disebut di deskripsi atau signature</h2>';
    list.innerHTML = head + libs.map((l) => {
      const rows = fns.filter((x) => x.lib === l).sort((a, b) => a.f.id.localeCompare(b.f.id, 'en', { sensitivity: 'base' }));
      return `<section class="fx-lib" data-lib="${esc(l)}">
        <div class="fx-group" id="${libSlug(l)}"><h2>${esc(l)}</h2><span>${rows.length} fungsi</span></div>
        ${rows.map((x) => `<details class="fx-row" id="fx-${x.s}" data-key="${esc(x.f.id)}" data-mods="${x.mods.join(' ')}">
          <summary><span class="fx-name">${esc(x.f.name || x.f.id)}${x.f.deprecated ? ' <span class="badge red">deprecated</span>' : ''}</span><span class="fx-mods">${x.mods.map((m) => modTag(m, '#fn-' + x.s, `Kartu di ${byId[m] ? byId[m].code : m}`)).join('')}</span><span class="fx-what">${x.f.what || ''}</span></summary>
          <div class="fx-card"></div>
        </details>`).join('')}
      </section>`;
    }).join('');
    VAI.renderMath(list);
  }
  function openCard(row) {
    const card = $('.fx-card', row);
    if (!card || card.dataset.ready) return;
    const x = map.get(row.dataset.key);
    if (!x) return;
    card.dataset.ready = '1';
    const first = byId[x.mods[0]];
    const other = x.mods.slice(1);
    card.innerHTML = VAI.fnCard(x.f) + `<p class="fx-also"><span>Kartu dari ${first ? `${first.code} · ${esc(first.short)}` : x.mods[0]}.</span>${other.length ? `<span>Juga dipakai di</span>${other.map((m) => modTag(m, '#fn-' + x.s)).join('')}` : ''}<a href="${first ? VAI.modHref(first) : '#'}#fn-${x.s}">Lihat dalam konteks modul →</a></p>`;
    VAI.enhance(card);
  }
  function apply() {
    const q = norm($('#fx-q').value.trim());
    const lib = $('#fx-lib').value, mod = $('#fx-mod').value;
    const words = q.split(/\s+/).filter(Boolean);
    const searching = words.length > 0;
    const perLib = {};
    let n = 0, nName = 0, nDesc = 0;
    fns.forEach((x) => {
      const inF = (!lib || x.lib === lib) && (!mod || x.mods.includes(mod));
      const byName = inF && searching && words.every((w) => x.name.includes(w));
      const ok = inF && (byName || words.every((w) => x.hay.includes(w)));
      const row = D.getElementById('fx-' + x.s);
      if (row) { row.hidden = !ok; row.style.order = searching ? (byName ? 2 : 4) : ''; }
      if (ok) { n++; perLib[x.lib] = (perLib[x.lib] || 0) + 1; if (searching) { if (byName) nName++; else nDesc++; } }
    });
    $$('.fx-lib').forEach((s) => { s.hidden = !perLib[s.dataset.lib]; });
    $('#fx-list').classList.toggle('searching', searching);
    $('#fx-sh-name').hidden = !nName; $('#fx-sh-desc').hidden = !nDesc;
    $('#fx-count').textContent = n === fns.length ? `${fns.length} fungsi · ${libs.length} library` : `${n} dari ${fns.length} fungsi`;
    $('#fx-empty').hidden = n > 0;
  }
  function jumpToHash() {
    const h = decodeURIComponent(location.hash.slice(1));
    if (!h) return;
    let row = null;
    if (h.startsWith('fn-')) row = D.getElementById('fx-' + h.slice(3));
    else if (h.startsWith('fx-')) row = D.getElementById(h);
    const target = row || D.getElementById(h);
    if (!target) return;
    if (row) {
      if (row.hidden || (row.closest('.fx-lib') && row.closest('.fx-lib').hidden)) { $('#fx-q').value = ''; $('#fx-lib').value = ''; $('#fx-mod').value = ''; apply(); }
      row.open = true; openCard(row);
    }
    setTimeout(() => { target.scrollIntoView({ block: 'start' }); const card = row && $('.fn', row); if (card) { card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash'); } }, 40);
  }

  VAI.onReady(() => {
    const perMod = {};
    fns.forEach((x) => x.mods.forEach((m) => { perMod[m] = (perMod[m] || 0) + 1; }));
    $('#fx-lib').insertAdjacentHTML('beforeend', libs.map((l) => `<option value="${esc(l)}">${esc(l)} (${libCount[l]})</option>`).join(''));
    $('#fx-mod').insertAdjacentHTML('beforeend', C.modules.filter((m) => perMod[m.id]).map((m) => `<option value="${m.id}">${m.code} · ${esc(m.short)} (${perMod[m.id]})</option>`).join(''));
    const lede = $('#fx-lede');
    if (lede) lede.textContent = `${fns.length} fungsi dari ${libs.length} library, dikumpulkan dari ${F.length} kartu di ${Object.keys(perMod).length} modul. Setiap fungsi library yang dipakai di materi atau kode modul punya kartu di sini.`;
    const top = libs.slice().sort((a, b) => libCount[b] - libCount[a] || a.localeCompare(b));
    const chip = (l) => `<a class="chip" href="#${libSlug(l)}">${esc(l)} <b class="mono">${libCount[l]}</b></a>`;
    $('#fx-libs').innerHTML = `<ul class="chips" style="margin:14px 0 6px">${top.slice(0, 14).map((l) => `<li>${chip(l)}</li>`).join('')}</ul>
      <details class="hub-toc" style="border-top:0;padding-top:0"><summary>Semua library (${libs.length}, A–Z)</summary><ul class="chips" style="margin-top:10px">${libs.map((l) => `<li>${chip(l)}</li>`).join('')}</ul></details>`;
    render();
    apply();
    $('#fx-list').addEventListener('toggle', (e) => { if (e.target.matches && e.target.matches('details.fx-row') && e.target.open) openCard(e.target); }, true);
    $('#fx-q').addEventListener('input', VAI.debounce(apply, 150));
    $('#fx-lib').addEventListener('change', apply);
    $('#fx-mod').addEventListener('change', apply);
    window.addEventListener('hashchange', jumpToHash);
    jumpToHash();
  });
})();
