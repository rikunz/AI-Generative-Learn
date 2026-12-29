/* ==========================================================================
   sumber-belajar.js — pages/sumber-belajar.html
   Sumber data: window.VAI_REFS_ALL = {videos:[{id,title,channel,duration,lang,year,section,why,mod}],
   refs:[{type,title,url,authors,year,venue,note,mods}]} (build-index.mjs, urut modul).
   Video dirender per modul saat grupnya mendekati viewport (thumbnail tidak dimuat sekaligus).
   "§N.k" di field section dipetakan ke id bagian ke-k modul N lewat VAI_STATS.modules[m].secs.
   ========================================================================== */
(function () {
  'use strict';
  const C = window.VAI_CURRICULUM;
  const R = window.VAI_REFS_ALL || { videos: [], refs: [] };
  const ST = window.VAI_STATS || null;
  const D = document;
  const $ = (s, r) => (r || D).querySelector(s);
  const $$ = (s, r) => Array.from((r || D).querySelectorAll(s));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const norm = (s) => String(s || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  const strip = (html) => String(html || '').replace(/<[^>]+>/g, ' ');
  const byId = Object.fromEntries(C.modules.map((m) => [m.id, m]));
  const partIdx = Object.fromEntries(C.parts.map((p, i) => [p.id, i + 1]));
  const modTag = (id, hash) => { const m = byId[id]; return m ? `<a class="mod-tag" href="${VAI.modHref(m)}${hash || ''}" style="--pc: var(--part-${partIdx[m.part]})" title="${esc(m.code)} · ${esc(m.title)}">${m.code}</a>` : ''; };
  const TYPE_LABEL = { web: 'Halaman web', paper: 'Paper', doc: 'Dokumentasi', repo: 'Repositori kode', model: 'Kartu model', dataset: 'Dataset', spec: 'Standar & spesifikasi', law: 'Regulasi', book: 'Buku', course: 'Kursus', blog: 'Blog & artikel', report: 'Laporan', benchmark: 'Benchmark', video: 'Video (referensi)' };
  const TYPE_ORDER = Object.keys(TYPE_LABEL);
  const MOD_ORDER = C.modules.map((m) => m.id);

  const videos = R.videos.map((v) => Object.assign({}, v, { hay: norm([v.title, v.channel, strip(v.why), v.section, v.lang, v.year].join(' \u0001 ')) }));
  const refs = R.refs.map((r) => Object.assign({}, r, { url: String(r.url || '').replace(/^\.\.\/\.\.\/\.\.\//, '../../'), /* tautan relatif ditulis dari modules/mNN-…/, sedangkan pages/ satu tingkat lebih dangkal */ hay: norm([r.title, r.authors, r.venue, r.year, strip(r.note), r.type, r.url].join(' \u0001 ')) }));
  const typesPresent = TYPE_ORDER.filter((t) => refs.some((r) => r.type === t)).concat(Array.from(new Set(refs.map((r) => r.type))).filter((t) => !TYPE_LABEL[t]));
  const typeLabel = (t) => TYPE_LABEL[t] || t;
  const state = { group: 'mod' };

  // "§10.3" → id bagian ke-3 modul M10 (urutan bagian di halaman = penomoran course.js)
  function sectionLink(v) {
    const m = byId[v.mod];
    if (!m) return '';
    const mm = String(v.section || '').match(/§(\d+)\.(\d+)/);
    const secs = ST && ST.modules && ST.modules[v.mod] ? ST.modules[v.mod].secs : null;
    if (mm && +mm[1] === parseInt(m.code.slice(1), 10) && secs && secs[+mm[2] - 1]) {
      const s = secs[+mm[2] - 1];
      return `<a class="btn sm ghost" href="${VAI.modHref(m)}#${esc(s[0])}" title="${esc(m.code)} · ${esc(s[1])}">${m.code} §${mm[1]}.${mm[2]} →</a>`;
    }
    return `<a class="btn sm ghost" href="${VAI.modHref(m)}" title="${esc(m.title)}">${m.code} →</a>`;
  }

  /* ---------------- video (lazy per modul) ---------------- */
  let io = null;
  function renderVideoGroup(box) {
    if (box.dataset.ready) return;
    box.dataset.ready = '1';
    const list = box._list || [];
    VAI.videos(box, list);
    $$('p.hint', box).forEach((p) => p.remove()); // catatan file:// sudah ada sekali di atas halaman
    $$('.video-card', box).forEach((card, i) => { const va = $('.va', card); if (va && list[i]) va.insertAdjacentHTML('beforeend', sectionLink(list[i])); });
    VAI.renderMath(box);
  }
  function renderVideos(list) {
    const host = $('#rs-videos');
    if (io) io.disconnect();
    const groups = MOD_ORDER.map((id) => ({ id, items: list.filter((v) => v.mod === id) })).filter((g) => g.items.length);
    host.innerHTML = groups.map((g) => { const m = byId[g.id]; return `<div class="rs-mod" data-mod="${g.id}"><div class="rs-mod-head">${modTag(g.id, '#videos')}<h2>${esc(m.short)}</h2><span>${g.items.length} video</span></div><div class="rs-vbox" data-mod="${g.id}"></div></div>`; }).join('');
    const boxes = $$('.rs-vbox', host);
    boxes.forEach((b, i) => { b._list = groups[i].items; b.style.minHeight = '120px'; });
    if ('IntersectionObserver' in window) {
      io = new IntersectionObserver((ents) => ents.forEach((en) => { if (en.isIntersecting) { io.unobserve(en.target); renderVideoGroup(en.target); en.target.style.minHeight = ''; } }), { rootMargin: '500px 0px' });
      boxes.forEach((b) => io.observe(b));
    } else boxes.forEach((b) => renderVideoGroup(b));
  }

  /* ---------------- referensi ---------------- */
  function refList(items) {
    const ul = D.createElement('ul');
    VAI.refs(ul, items);
    $$('li', ul).forEach((li, i) => { const r = items[i]; if (r && r.mods && r.mods.length) li.insertAdjacentHTML('beforeend', `<div class="rs-mods-line"><span>Dikutip di</span>${r.mods.map((m) => modTag(m, '#refs')).join('')}</div>`); });
    return ul;
  }
  function renderRefs(list, modFilter) {
    const host = $('#rs-refs');
    host.innerHTML = '';
    let groups;
    if (state.group === 'type') groups = typesPresent.map((t) => ({ key: t, head: `<h2>${esc(typeLabel(t))}</h2>`, items: list.filter((r) => r.type === t) }));
    else if (modFilter) groups = [{ key: modFilter, head: `${modTag(modFilter, '#refs')}<h2>${esc(byId[modFilter].short)}</h2>`, items: list }];
    else groups = MOD_ORDER.map((id) => ({ key: id, head: `${modTag(id, '#refs')}<h2>${esc(byId[id].short)}</h2>`, items: list.filter((r) => r.mods[0] === id) }));
    groups.filter((g) => g.items.length).forEach((g) => {
      const sec = D.createElement('div');
      sec.className = 'rs-mod';
      sec.innerHTML = `<div class="rs-mod-head">${g.head}<span>${g.items.length} referensi</span></div>`;
      const ul = refList(g.items);
      ul.classList.add('rs-refs');
      sec.appendChild(ul);
      host.appendChild(sec);
    });
    VAI.neighborLinks(host);
    VAI.renderMath(host);
  }

  /* ---------------- filter ---------------- */
  function apply() {
    const words = norm($('#rs-q').value.trim()).split(/\s+/).filter(Boolean);
    const mod = $('#rs-mod').value, type = $('#rs-type').value;
    const match = (x) => words.every((w) => x.hay.includes(w));
    const vs = type && type !== 'yt' ? [] : videos.filter((v) => (!mod || v.mod === mod) && match(v));
    const rs = type === 'yt' ? [] : refs.filter((r) => (!mod || r.mods.includes(mod)) && (!type || r.type === type) && match(r));
    $('#video').hidden = !vs.length;
    $('#referensi').hidden = !rs.length;
    renderVideos(vs);
    renderRefs(rs, mod);
    const nv = new Set(vs.map((v) => v.id)).size;
    $('#rs-vcount').textContent = `${nv} video${vs.length !== nv ? ` (${vs.length} kartu; ada video yang dipakai di dua modul)` : ''}`;
    $('#rs-rcount').textContent = `${rs.length} referensi`;
    $('#rs-count').textContent = `${nv} video · ${rs.length} referensi`;
    $('#rs-empty').hidden = vs.length + rs.length > 0;
    $$('#rs-types a').forEach((a) => a.classList.toggle('on', a.dataset.type === type));
  }

  VAI.onReady(() => {
    const perMod = {};
    videos.forEach((v) => { perMod[v.mod] = (perMod[v.mod] || 0) + 1; });
    refs.forEach((r) => r.mods.forEach((m) => { perMod[m] = (perMod[m] || 0) + 1; }));
    $('#rs-mod').insertAdjacentHTML('beforeend', C.modules.filter((m) => perMod[m.id]).map((m) => `<option value="${m.id}">${m.code} · ${esc(m.short)}</option>`).join(''));
    const tcount = {};
    refs.forEach((r) => { tcount[r.type] = (tcount[r.type] || 0) + 1; });
    $('#rs-type').insertAdjacentHTML('beforeend', `<option value="yt">Video YouTube (${new Set(videos.map((v) => v.id)).size})</option>` + typesPresent.map((t) => `<option value="${esc(t)}">${esc(typeLabel(t))} (${tcount[t]})</option>`).join(''));
    const nv = new Set(videos.map((v) => v.id)).size;
    const nMods = Object.keys(perMod).length;
    $('#rs-lede').textContent = `${nv} video terkurasi dan ${refs.length} referensi unik dari ${nMods} modul.`;
    $('#rs-types').innerHTML = `<li><a class="chip" href="#video" data-type="yt">Video YouTube <b class="mono">${nv}</b></a></li>` + typesPresent.map((t) => `<li><a class="chip" href="#referensi" data-type="${esc(t)}">${esc(typeLabel(t))} <b class="mono">${tcount[t]}</b></a></li>`).join('');
    $('#rs-types').addEventListener('click', (e) => { const a = e.target.closest('a[data-type]'); if (!a) return; e.preventDefault(); const sel = $('#rs-type'); sel.value = sel.value === a.dataset.type ? '' : a.dataset.type; apply(); const t = $(sel.value === 'yt' ? '#video' : '#referensi'); if (t && sel.value) t.scrollIntoView({ block: 'start' }); });
    $('#rs-group').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; state.group = b.dataset.value === 'type' ? 'type' : 'mod'; apply(); });
    $('#rs-q').addEventListener('input', VAI.debounce(apply, 180));
    $('#rs-mod').addEventListener('change', apply);
    $('#rs-type').addEventListener('change', apply);
    apply();
    if (location.hash) { const t = D.getElementById(location.hash.slice(1)); if (t) setTimeout(() => t.scrollIntoView({ block: 'start' }), 60); }
  });
})();
