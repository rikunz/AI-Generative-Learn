/* ==========================================================================
   hub.js — Beranda kursus (index.html)
   Isi: statistik kursus, panel progres + tombol lanjut, peta 3D (V3), kartu jalur
   belajar, daftar modul per bagian (isi modul dari VAI_STATS), tautan halaman
   pendukung, serta ekspor/impor/hapus progres.
   Bergantung pada: VAI_CURRICULUM, VAI (course.js).
   Opsional: VAI_STATS (assets/data/stats.js, dari build-index.mjs), V3 (viz3d.js).
   Hero animasi token ditangani course.js (.hero-viz[data-default] → VAI.heroTokens).
   Diadaptasi dari kursus AI Image (hub 24 modul → 47 modul, 9 bagian, 6 jalur).
   ========================================================================== */
(function () {
  'use strict';
  const C = window.VAI_CURRICULUM;
  const ST = window.VAI_STATS || null;
  const D = document;
  const $ = (s, r) => (r || D).querySelector(s);
  const $$ = (s, r) => Array.from((r || D).querySelectorAll(s));
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const PKEY = 'aigen.progress.v1';
  const MODS = C.modules;
  const byId = Object.fromEntries(MODS.map((m) => [m.id, m]));
  const partOf = Object.fromEntries(C.parts.map((p, i) => [p.id, Object.assign({ i }, p)]));
  const pvar = (pid) => `--part-${partOf[pid].i + 1}`;
  const pc = (pid) => `style="--pc: var(${pvar(pid)})"`;
  const nf = (v, d) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d || 0 });
  const jam = (min) => nf(min / 60, 1);
  const stat = (id) => (ST && ST.modules && ST.modules[id]) || null;
  const href = (m, hash) => VAI.modHref(m) + (hash ? '#' + hash : '');
  const is3d = (tags) => /\b3D\b/i.test(tags || '');
  const secsOf = (st) => (st ? st.secs.filter((x) => !x[2]) : []); // tanpa bagian data-no-done (kuis, glosarium, referensi)
  const dependents = {};
  MODS.forEach((m) => (m.prereq || []).forEach((p) => { (dependents[p] = dependents[p] || []).push(m.id); }));
  const trackById = (id) => C.tracks.find((t) => t.id === id) || null;
  const shortTrack = (t) => t.title.replace(/\s*\(.*\)\s*$/, '');
  const TRACK_SHORT = { full: 'Full', inti: 'Inti', peneliti: 'Researcher', aplikasi: 'Aplikasi', multimodal: 'Multimodal', infra: 'Infra' };
  // modul yang belum dibangun tampil tanpa tautan (VAI.isBuilt dari course.js + VAI_BUILT)
  const built = (id) => !VAI.isBuilt || VAI.isBuilt(id);
  const modLink = (m, inner, attrs = '', hash) => built(m.id) ? `<a href="${href(m, hash)}" ${attrs}>${inner}</a>` : `<span class="soon" ${attrs} title="${esc(m.title)} (segera tersedia)">${inner}</span>`;

  const state = { track: '', sel: null };
  let MAP = null;

  /* ---------------- progres ---------------- */
  const STATUS_TXT = { done: 'Selesai', doing: 'Sedang dipelajari', todo: 'Belum mulai' };
  function info(id) {
    const pm = VAI.progress.mod(id);
    const st = stat(id);
    const done = Object.values(pm.s).filter(Boolean).length;
    const total = pm.total || secsOf(st).length;
    const pct = VAI.progress.pct(id);
    const status = pct >= 100 ? 'done' : (done > 0 || (pm.quiz && pm.quiz.answered) || pm.visited ? 'doing' : 'todo');
    return { pm, st, done, total, pct, status };
  }
  function resume() {
    const all = VAI.progress.all();
    let last = null;
    MODS.forEach((m) => { const v = (all[m.id] || {}).visited || 0; if (v && (!last || v > last.v)) last = { m, v }; });
    if (!last) return { kind: 'start', m: MODS[0] };
    if (VAI.progress.pct(last.m.id) < 100) return { kind: 'resume', m: last.m, v: last.v, last: last.m };
    const i = MODS.indexOf(last.m);
    const next = MODS.slice(i + 1).concat(MODS.slice(0, i)).find((m) => VAI.progress.pct(m.id) < 100 && built(m.id));
    return next ? { kind: 'next', m: next, v: last.v, last: last.m } : { kind: 'done', m: null, v: last.v, last: last.m };
  }
  function firstOpenSection(id) {
    const st = stat(id);
    if (!st) return '';
    const s = VAI.progress.mod(id).s;
    const sec = secsOf(st).find((x) => !s[x[0]]);
    return sec ? sec[0] : '';
  }
  const rtf = window.Intl && Intl.RelativeTimeFormat ? new Intl.RelativeTimeFormat('id', { numeric: 'auto' }) : null;
  function ago(t) {
    if (!t) return '';
    const s = (t - Date.now()) / 1000, a = Math.abs(s);
    if (!rtf || a >= 86400 * 30) return new Date(t).toLocaleDateString('id-ID', { day: 'numeric', month: 'short', year: 'numeric' });
    if (a < 60) return rtf.format(0, 'second');
    if (a < 3600) return rtf.format(Math.round(s / 60), 'minute');
    if (a < 86400) return rtf.format(Math.round(s / 3600), 'hour');
    return rtf.format(Math.round(s / 86400), 'day');
  }
  function trackStats(t) {
    const min = t.modules.reduce((a, id) => a + (byId[id] ? byId[id].minutes : 0), 0);
    const pct = Math.round(t.modules.reduce((a, id) => a + VAI.progress.pct(id), 0) / t.modules.length);
    const next = t.modules.map((id) => byId[id]).find((m) => VAI.progress.pct(m.id) < 100 && built(m.id)) || null;
    return { min, pct, next };
  }

  /* ---------------- hero: statistik & progres ---------------- */
  function renderStats() {
    const el = $('#hub-stats');
    if (!el) return;
    const T = ST && ST.totals;
    const min = MODS.reduce((a, m) => a + (m.minutes || 0), 0);
    const items = [[nf(MODS.length), 'modul'], [nf(C.parts.length), 'bagian'], ['±' + jam(min), 'jam belajar']];
    if (T) items.push([nf(T.labs), `lab interaktif (${nf(T.labs3d)} 3D)`], [nf(T.quiz), 'soal kuis'], [nf(T.glossary), 'istilah'], [nf(T.fns), 'kartu fungsi'], [nf(T.videos), 'video']);
    if (T && T.built < T.of) items.push([`${T.built}/${T.of}`, 'modul sudah tersedia']);
    el.innerHTML = items.map(([n, t]) => `<li class="chip"><b>${esc(n)}</b> ${esc(t)}</li>`).join('');
  }
  function renderProgress() {
    const el = $('#hub-progress');
    const r = resume();
    if (el) {
      const all = VAI.progress.all();
      const ov = VAI.progress.overall();
      const nDone = MODS.filter((m) => VAI.progress.pct(m.id) >= 100).length;
      const nStarted = MODS.filter((m) => info(m.id).status !== 'todo').length;
      const nSec = MODS.reduce((a, m) => a + Object.values((all[m.id] || {}).s || {}).filter(Boolean).length, 0);
      const R = 46, CIRC = 2 * Math.PI * R;
      const parts = C.parts.map((p) => {
        const ms = MODS.filter((m) => m.part === p.id);
        const v = Math.round(ms.reduce((a, m) => a + VAI.progress.pct(m.id), 0) / ms.length);
        return `<li ${pc(p.id)}><span class="pn">${p.n}</span><span class="pt">${esc(p.title)}</span><span class="hub-bar" role="img" aria-label="Progres bagian ${p.n}: ${v}%"><i style="width:${v}%"></i></span><span class="pv">${v}%</span></li>`;
      }).join('');
      let head, sub;
      if (r.kind === 'start') { head = 'Belum ada progres'; sub = 'Belum ada progres tersimpan di browser ini. Mulai dari M00, atau pilih jalur belajar di bawah.'; }
      else if (r.kind === 'done') { head = 'Semua modul selesai'; sub = 'Semua bagian sudah ditandai selesai dan semua kuis sudah dikerjakan.'; }
      else { head = `${nDone} dari ${MODS.length} modul selesai`; sub = `${nf(nSec)} bagian ditandai selesai di ${nStarted} modul. Terakhir dibuka: <b>${r.last.code} · ${esc(r.last.short)}</b>, ${esc(ago(r.v))}.`; }
      el.innerHTML = `<div class="hub-prog-top"><div class="hub-ring" role="img" aria-label="Progres kursus ${ov}%"><svg viewBox="0 0 104 104" aria-hidden="true"><circle class="bg" cx="52" cy="52" r="${R}"/><circle class="fg" cx="52" cy="52" r="${R}" stroke-dasharray="${CIRC.toFixed(2)}" stroke-dashoffset="${(CIRC * (1 - ov / 100)).toFixed(2)}"/></svg><b>${ov}%</b></div><div><h3>${head}</h3><p>${sub}</p></div></div>
        <ul class="hub-parts" aria-label="Progres per bagian">${parts}</ul>
        <p class="note">Progres modul dihitung dari bagian yang ditandai selesai plus kuis. Datanya hanya tersimpan di browser ini.</p>`;
    }
    const b = $('#hub-resume');
    if (b) {
      if (r.kind === 'start') { b.href = href(MODS[0]); b.textContent = `Mulai dari ${MODS[0].code}`; }
      else if (r.kind === 'done') { b.href = '#s-modul'; b.textContent = 'Tinjau semua modul'; }
      else { const sec = info(r.m.id).done ? firstOpenSection(r.m.id) : ''; b.href = href(r.m, sec); b.textContent = `${r.kind === 'resume' ? 'Lanjutkan' : 'Lanjut ke'} ${r.m.code} · ${r.m.short}`; }
    }
    return r;
  }

  /* ---------------- jalur belajar ---------------- */
  function renderTracks() {
    const el = $('#hub-tracks');
    if (!el) return;
    el.innerHTML = C.tracks.map((t) => {
      const s = trackStats(t);
      const pills = t.modules.map((id, k) => {
        const m = byId[id], st = info(id).status;
        return built(m.id) ? `<li><a class="${st === 'todo' ? '' : st}" href="${href(m)}" ${pc(m.part)} title="${k + 1}. ${esc(m.code)} · ${esc(m.short)} — ${STATUS_TXT[st].toLowerCase()}">${m.code}</a></li>` : `<li><span class="soon" ${pc(m.part)} title="${k + 1}. ${esc(m.code)} · ${esc(m.short)} — segera tersedia">${m.code}</span></li>`;
      }).join('');
      return `<article class="card hub-track${state.track === t.id ? ' on' : ''}" data-track="${t.id}">
        <div class="hub-track-head"><h3>${esc(t.title)}</h3><span class="badge">${t.modules.length} modul · ±${jam(s.min)} jam</span></div>
        <p>${esc(t.desc)}</p>
        <ol class="hub-pills" aria-label="Urutan modul jalur ${esc(shortTrack(t))}">${pills}</ol>
        <div><div class="hub-bar" role="img" aria-label="Progres jalur ${s.pct}%"><i style="width:${s.pct}%"></i></div><div class="meta"><span>Progres jalur</span><span>${s.pct}%</span></div></div>
        <div class="btn-row">${s.next ? `<a class="btn sm primary" href="${href(s.next)}">${s.pct > 0 ? 'Lanjut' : 'Mulai'}: ${s.next.code} →</a>` : '<span class="badge green">Jalur selesai</span>'}<button class="btn sm" type="button" data-show-track="${t.id}">Sorot di peta</button></div>
      </article>`;
    }).join('');
  }

  /* ---------------- daftar modul ---------------- */
  function modCard(m, set) {
    const I = info(m.id), st = I.st, s = I.pm.s;
    const pre = (m.prereq || []).map((id) => modLink(byId[id], byId[id].code)).join(', ');
    const quiz = I.pm.quiz && I.pm.quiz.total ? ` · kuis ${I.pm.quiz.answered || 0}/${I.pm.quiz.total}` : '';
    const progTxt = I.status === 'done' ? 'Selesai' : I.status === 'todo' ? 'Belum mulai' : `${I.done}/${I.total || '?'} bagian${quiz}`;
    const n3d = st ? st.labs.filter((l) => is3d(l[2])).length : 0;
    const toc = st ? `<details class="hub-toc"><summary>Isi modul: ${secsOf(st).length} bagian, ${st.labs.length} lab</summary>
        <ol>${secsOf(st).map(([sid, t]) => `<li class="${s[sid] ? 'done' : ''}"><a href="${href(m, sid)}">${esc(t)}</a>${s[sid] ? '<span class="sr-only"> (selesai)</span>' : ''}</li>`).join('')}</ol>
        ${st.labs.length ? `<ul class="labs">${st.labs.map(([lid, t, tags]) => `<li><span class="muted">Lab ·</span> <a href="${href(m, lid)}">${esc(t)}</a>${is3d(tags) ? ' <span class="badge violet">3D</span>' : ''}</li>`).join('')}</ul>` : ''}
      </details>` : '';
    return `<article class="hub-mod${set && !set.has(m.id) ? ' dim' : ''}" id="mod-${m.id}" data-mod="${m.id}" ${pc(m.part)}>
      ${built(m.id) ? `<a class="hub-mod-link" href="${href(m)}">` : '<span class="hub-mod-link soon">'}<span class="hub-code">${m.code}</span><span class="hub-mod-t">${esc(m.title)}</span>${built(m.id) ? '</a>' : '<span class="soon-tag">segera</span></span>'}
      <div class="hub-mod-meta"><span>${esc(m.level)}</span><span>${m.minutes} menit</span>${st ? `<span>${st.labs.length} lab${n3d ? ` (${n3d} 3D)` : ''} · ${st.quiz} soal kuis</span>` : '<span>belum tersedia</span>'}</div>
      <div class="hub-mod-prog"><div class="hub-bar" role="img" aria-label="Progres ${m.code}: ${I.pct}%"><i style="width:${I.pct}%"></i></div><span class="st-${I.status}">${progTxt}</span></div>
      <div class="hub-mod-pre">${pre ? `Prasyarat: ${pre}` : 'Tanpa prasyarat: mulai di sini.'}</div>
      ${toc}
    </article>`;
  }
  function renderMods() {
    const el = $('#hub-mods');
    if (!el) return;
    const open = new Set($$('.hub-toc[open]', el).map((d) => d.closest('.hub-mod').dataset.mod));
    const tr = trackById(state.track);
    const set = tr ? new Set(tr.modules) : null;
    el.innerHTML = C.parts.map((p) => {
      const ms = MODS.filter((m) => m.part === p.id);
      const min = ms.reduce((a, m) => a + m.minutes, 0);
      const v = Math.round(ms.reduce((a, m) => a + VAI.progress.pct(m.id), 0) / ms.length);
      return `<div class="hub-part" ${pc(p.id)}>
        <div class="hub-part-head"><span class="hub-part-n">${p.n}</span><h3>${esc(p.title)}</h3><span class="muted">${ms.length} modul · ±${jam(min)} jam</span><span class="hub-bar" role="img" aria-label="Progres bagian ${p.n}: ${v}%"><i style="width:${v}%"></i></span><span class="pv">${v}%</span></div>
        <div class="hub-mod-grid">${ms.map((m) => modCard(m, set)).join('')}</div>
      </div>`;
    }).join('');
    open.forEach((id) => { const d = $(`#mod-${id} .hub-toc`); if (d) d.open = true; });
  }

  /* ---------------- halaman pendukung ---------------- */
  function renderLinks() {
    $$('#hub-links [data-icon]').forEach((h) => { const ic = VAI.icons && VAI.icons[h.dataset.icon]; if (ic && !h.querySelector('svg')) h.insertAdjacentHTML('afterbegin', ic); });
    const T = ST && ST.totals;
    if (!T) return;
    const set = (k, html) => { const el = $(`[data-count="${k}"]`); if (el) el.innerHTML = html; };
    set('glossary', `${nf(T.glossary)} <small class="muted">istilah</small>`);
    set('fns', `${nf(T.fns)} <small class="muted">fungsi</small>`);
    set('resources', `${nf(T.videos)} <small class="muted">video</small> · ${nf(T.refs)} <small class="muted">referensi</small>`);
  }

  /* ---------------- panel modul terpilih & legenda ---------------- */
  function renderSel() {
    const el = $('#hub-sel');
    if (!el) return;
    const m = byId[state.sel];
    if (!m) { el.innerHTML = '<p class="small muted">Klik sebuah menara untuk melihat detail modulnya.</p>'; return; }
    const I = info(m.id), st = I.st, P = partOf[m.part];
    const link = (id) => modLink(byId[id], byId[id].code);
    const pre = (m.prereq || []).map(link).join(', ') || '—';
    const dep = (dependents[m.id] || []).map(link).join(', ') || '—';
    const tracks = C.tracks.filter((t) => t.modules.includes(m.id)).map((t) => TRACK_SHORT[t.id] || shortTrack(t)).join(', ');
    const n3d = st ? st.labs.filter((l) => is3d(l[2])).length : 0;
    el.innerHTML = `<h4 ${pc(m.part)}><span class="hub-code">${m.code}</span><span>${esc(m.title)}</span></h4>
      <p class="muted">Bagian ${P.n} · ${esc(P.title)} · ${esc(m.level)} · ${m.minutes} menit</p>
      ${st ? `<p>${secsOf(st).length} bagian · ${st.labs.length} lab${n3d ? ` (${n3d} 3D)` : ''} · ${st.quiz} soal kuis · ${st.fns} kartu fungsi</p>` : '<p class="muted">Modul ini belum tersedia.</p>'}
      <div class="hub-bar" ${pc(m.part)} role="img" aria-label="Progres ${m.code}: ${I.pct}%"><i style="width:${I.pct}%"></i></div>
      <p class="muted">Progres ${I.pct}% · ${STATUS_TXT[I.status]}</p>
      <p>Prasyarat: ${pre}<br>Membuka jalan ke: ${dep}</p>
      <p class="muted">Termasuk jalur: ${esc(tracks)}</p>
      ${built(m.id) ? `<a class="btn primary sm" href="${href(m)}">Buka ${m.code} →</a>` : '<span class="badge">Segera tersedia</span>'}`;
  }
  function renderLegend() {
    const el = $('#hub-legend');
    if (!el) return;
    el.innerHTML = C.parts.map((p) => `<span ${pc(p.id)}><i></i>${p.n} · ${esc(p.title)}</span>`).join('') +
      '<span class="span2" style="--pc: var(--accent)"><span class="ln"></span>garis ke prasyarat modul terpilih</span>' +
      '<span class="span2" style="--pc: var(--cyan)"><span class="ln"></span>garis ke modul yang dibukanya</span>' +
      '<span class="span2">Tinggi menara: 1 satuan = 75 menit. Bagian pekat = progres.</span>';
  }
  function select(id) {
    if (!byId[id]) return;
    state.sel = id;
    renderSel();
    if (MAP) MAP.update();
  }
  function setTrack(id, scrollToMap) {
    const tr = trackById(id);
    state.track = tr ? tr.id : '';
    $$('#hub-track button').forEach((b) => { const on = (b.dataset.value || '') === state.track; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); });
    $$('.hub-track').forEach((c) => c.classList.toggle('on', c.dataset.track === state.track));
    const set = tr ? new Set(tr.modules) : null;
    $$('.hub-mod').forEach((c) => c.classList.toggle('dim', !!set && !set.has(c.dataset.mod)));
    const ti = $('#hub-track-info');
    if (ti) {
      if (tr) { const s = trackStats(tr); ti.textContent = `${shortTrack(tr)}: ${tr.modules.length} modul · ±${jam(s.min)} jam · progres ${s.pct}%. Garis di atas menara menunjukkan urutannya (titik hijau = awal).`; }
      else ti.textContent = `Menampilkan semua ${MODS.length} modul.`;
    }
    if (MAP) MAP.update();
    if (scrollToMap) { const mp = $('#hub-map'); if (mp) mp.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
  }

  /* ---------------- peta 3D ---------------- */
  function initMap() {
    const host = $('#hub-map-3d');
    if (!host || !window.V3) return null;
    const H = Math.round(Math.max(340, Math.min(480, window.innerWidth * 0.5)));
    const v = V3.create(host, { height: H, grid: { size: 34, div: 34, y: -0.02 }, help: 'Seret: putar · Scroll/pinch: zoom · Klik menara: detail', minDistance: 4, maxDistance: 70 });
    if (!v) return null;
    const THREE = v.THREE;
    // tata letak: tiga baris distrik (I–III di belakang, IV–VI di tengah, VII–IX di depan) supaya kota 47 modul tetap ringkas.
    const SP = 1.3, GAP = 1.2, BASE = 0.06, ROWZ = [-4.3, 0, 4.3], layout = {}, districts = [];
    [0, 1, 2].map((r) => C.parts.slice(3 * r, 3 * r + 3)).forEach((parts, ri) => {
      const groups = parts.map((p) => ({ p, ms: MODS.filter((m) => m.part === p.id) }));
      const n = groups.reduce((a, g) => a + g.ms.length, 0);
      let x = -((n - 1) * SP + (groups.length - 1) * GAP) / 2;
      groups.forEach((g) => { g.ms.forEach((m) => { layout[m.id] = { x, z: ROWZ[ri] }; x += SP; }); x += GAP; districts.push(g); });
    });
    const maxZ = Math.max(...Object.values(layout).map((L) => L.z));
    const plates = districts.map(({ p, ms }) => {
      const xs = ms.map((m) => layout[m.id].x), z = layout[ms[0].id].z;
      const x0 = Math.min(...xs), x1 = Math.max(...xs);
      const plate = v.box({ size: [x1 - x0 + 1.2, BASE, 1.45], pos: [(x0 + x1) / 2, BASE / 2, z], color: pvar(p.id), opacity: 0.16, edgeColor: pvar(p.id), edgeOpacity: 0.6 });
      const lb = v.label(p.n, [(x0 + x1) / 2, BASE, z + 1.15], { cls: 'plain' });
      lb.el.style.color = `var(${pvar(p.id)})`; lb.el.style.fontWeight = '800'; lb.el.title = `Bagian ${p.n} · ${p.title}`;
      return { plate, p };
    });
    const T = {};
    MODS.forEach((m) => {
      const L = layout[m.id], h = m.minutes / 75;
      const shell = v.box({ size: [0.92, h, 0.92], pos: [L.x, BASE + h / 2, L.z], color: pvar(m.part), opacity: 0.3, edgeColor: pvar(m.part), edgeOpacity: 0.9, tip: '', onClick: () => select(m.id) });
      const fill = v.box({ size: [0.7, 1, 0.7], pos: [L.x, BASE + 0.5, L.z], color: pvar(m.part), opacity: 0.96, edges: false });
      const lb = v.label(m.code, null, { follow: shell, offset: [0, h / 2 + 0.3, 0], cls: 'plain small' });
      T[m.id] = { m, shell, fill, lb, h, L, top: new THREE.Vector3(L.x, BASE + h, L.z) };
    });
    // busur prasyarat (kurva Bezier kuadrat di atas menara)
    const E = [];
    MODS.forEach((m) => (m.prereq || []).forEach((pid) => {
      if (!T[pid]) return;
      const A = T[pid].top, B = T[m.id].top;
      const mid = A.clone().add(B).multiplyScalar(0.5);
      mid.y = Math.max(A.y, B.y) + 0.4 + A.distanceTo(B) * 0.16;
      const pts = [];
      for (let k = 0; k <= 28; k++) { const t = k / 28, a = (1 - t) * (1 - t), b = 2 * (1 - t) * t, c = t * t; pts.push(new THREE.Vector3(A.x * a + mid.x * b + B.x * c, A.y * a + mid.y * b + B.y * c, A.z * a + mid.z * b + B.z * c)); }
      E.push({ from: pid, to: m.id, line: v.line(pts, { color: '--muted', opacity: 0.3 }) });
    }));
    const marker = v.box({ size: [1.32, 0.02, 1.32], pos: [0, BASE + 0.012, 0], color: '--accent', opacity: 0.95, edges: false });
    marker.visible = false;
    // rute jalur terpilih: garis melayang di atas menara + nomor urut
    const routeGroup = v.group();
    let routeLabels = [];
    const hex = (cssVar) => '#' + v.col(cssVar).getHexString();
    function drawRoute() {
      routeGroup.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
      routeGroup.clear();
      routeLabels.forEach((l) => l.remove()); routeLabels = [];
      const tr = trackById(state.track);
      if (!tr) return;
      const Y = BASE + Math.max(...MODS.map((m) => m.minutes)) / 75 + 1.15; // di atas label kode menara tertinggi
      const pts = tr.modules.map((id) => new THREE.Vector3(T[id].top.x, Y, T[id].top.z));
      v.tube(pts, { radius: 0.035, color: hex('--ink'), opacity: 0.55, parent: routeGroup });
      tr.modules.forEach((id, k) => {
        const t = T[id];
        v.line([[t.top.x, t.top.y + 0.45, t.top.z], [t.top.x, Y, t.top.z]], { color: hex('--ink'), opacity: 0.3, dashed: true, dash: 0.12, gap: 0.1, parent: routeGroup });
        routeLabels.push(v.label(String(k + 1), [t.top.x, Y + 0.28, t.top.z], { cls: 'small' }));
      });
      v.sphere({ r: 0.1, pos: pts[0], color: hex('--green'), parent: routeGroup });
      v.sphere({ r: 0.1, pos: pts[pts.length - 1], color: hex('--accent'), parent: routeGroup });
    }
    function update() {
      const tr = trackById(state.track);
      const inT = (id) => !tr || tr.modules.includes(id);
      MODS.forEach((m) => {
        const t = T[m.id], I = info(m.id), on = inT(m.id), c = v.col(pvar(m.part));
        t.shell.material.color.copy(c); t.shell.material.opacity = on ? 0.3 : 0.07;
        t.fill.material.color.copy(c); t.fill.material.opacity = on ? 0.96 : 0.18;
        const ph = Math.max(0.001, (t.h * I.pct) / 100);
        t.fill.visible = I.pct > 0; t.fill.scale.y = ph; t.fill.position.y = BASE + ph / 2;
        t.shell.children.forEach((ch) => { if (ch.material) ch.material.opacity = on ? 0.9 : 0.15; });
        t.lb.el.style.opacity = on ? '' : '0.35';
        t.shell.userData.tip = `<b>${m.code} · ${esc(m.short)}</b>Bagian ${partOf[m.part].n} · ${m.minutes} menit · ${esc(m.level)}<br>Progres ${I.pct}%${I.total ? ` (${I.done}/${I.total} bagian)` : ''}${tr && !on ? '<br><i>Tidak termasuk jalur ini</i>' : ''}`;
      });
      plates.forEach(({ plate, p }) => { plate.material.color.copy(v.col(pvar(p.id))); });
      const sel = state.sel;
      E.forEach((e) => {
        const on = inT(e.from) && inT(e.to);
        let col = '--muted', op = on ? 0.3 : 0.06;
        if (sel && e.to === sel) { col = '--accent'; op = 0.95; } else if (sel && e.from === sel) { col = '--cyan'; op = 0.9; }
        e.line.material.color.copy(v.col(col)); e.line.material.opacity = op;
      });
      if (sel && T[sel]) { marker.visible = true; marker.position.set(T[sel].L.x, BASE + 0.012, T[sel].L.z); marker.material.color.copy(v.col('--accent')); } else marker.visible = false;
      drawRoute();
    }
    // kamera: cari jarak agar 8 sudut bounding box kota (termasuk label bagian di depan) masuk ±90% kanvas.
    // v.fit() memakai bola pembungkus, terlalu jauh untuk adegan lebar-pendek seperti ini.
    const box = new THREE.Box3().setFromObject(v.root);
    box.max.z = Math.max(box.max.z, maxZ + 1.5);
    const ctr = box.getCenter(new THREE.Vector3());
    const target = new THREE.Vector3(ctr.x, box.min.y + (box.max.y - box.min.y) * 0.3, ctr.z);
    const dir = new THREE.Vector3(0, 1.35, 1).normalize(); // elevasi ±53°: label bagian belakang tetap di atas menara depan
    const corners = [];
    [box.min.x, box.max.x].forEach((X) => [box.min.y, box.max.y].forEach((Y) => [box.min.z, box.max.z].forEach((Z) => corners.push(new THREE.Vector3(X, Y, Z)))));
    let dist = 14;
    for (let it = 0; it < 10; it++) {
      v.camera.position.copy(target).addScaledVector(dir, dist); v.camera.lookAt(target); v.camera.updateMatrixWorld(true);
      let mx = 0; corners.forEach((p) => { const q = p.clone().project(v.camera); mx = Math.max(mx, Math.abs(q.x), Math.abs(q.y)); });
      dist *= Math.pow(mx / 0.93, 0.85);
    }
    v.controls.target.copy(target); v.controls.update(); v.setHome();
    window.addEventListener('vai:theme', () => update());
    return { update, v };
  }

  /* ---------------- ekspor / impor / hapus progres ---------------- */
  function vaiKeys() {
    const out = [];
    try { for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i); if (k && k.startsWith('aigen.') && k !== PKEY && k !== 'aigen.theme') out.push(k); } } catch (e) { /* storage tidak tersedia */ }
    return out.sort();
  }
  function msg(t) { const el = $('#hub-io-msg'); if (el) el.textContent = t; }
  function exportProgress() {
    const extra = {};
    vaiKeys().forEach((k) => { extra[k] = VAI.store.get(k, null); });
    const now = new Date();
    const data = { app: 'generative-ai-engineering', v: 1, exported: now.toISOString(), progress: VAI.progress.all(), extra };
    const blob = new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' });
    const a = D.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `aigen-progres-${now.toISOString().slice(0, 10)}.json`;
    D.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    msg(`File ${a.download} dibuat (${Object.keys(data.progress).length} modul${Object.keys(extra).length ? `, ${Object.keys(extra).length} data alat` : ''}).`);
  }
  function mergeProgress(prog) {
    const cur = VAI.progress.all();
    let n = 0;
    Object.keys(prog).forEach((id) => {
      const m = prog[id];
      if (!byId[id] || !m || typeof m !== 'object') return;
      const c = cur[id] && typeof cur[id] === 'object' ? cur[id] : { s: {} };
      c.s = c.s && typeof c.s === 'object' ? c.s : {};
      if (m.s && typeof m.s === 'object') Object.keys(m.s).forEach((sid) => { if (m.s[sid] === true && sid.length <= 120) c.s[sid] = true; });
      if (Number.isFinite(m.total) && m.total >= 0 && m.total < 500) c.total = Math.max(c.total || 0, m.total);
      if (Number.isFinite(m.visited)) c.visited = Math.max(c.visited || 0, m.visited);
      const q = m.quiz;
      if (q && typeof q === 'object' && Number.isFinite(q.total) && Number.isFinite(q.answered) && (!c.quiz || (q.answered || 0) > (c.quiz.answered || 0))) {
        c.quiz = { score: Number.isFinite(q.score) ? q.score : 0, total: q.total, answered: q.answered, at: Number.isFinite(q.at) ? q.at : Date.now() };
      }
      cur[id] = c; n++;
    });
    VAI.store.set(PKEY, cur);
    return n;
  }
  function importProgress(file) {
    const rd = new FileReader();
    rd.onload = () => {
      let obj;
      try { obj = JSON.parse(rd.result); } catch (e) { msg('Gagal: file bukan JSON yang valid.'); return; }
      if (!obj || obj.app !== 'generative-ai-engineering' || !obj.progress || typeof obj.progress !== 'object') { msg('Gagal: ini bukan file ekspor progres kursus ini.'); return; }
      const n = mergeProgress(obj.progress);
      let k = 0;
      if (obj.extra && typeof obj.extra === 'object') Object.keys(obj.extra).forEach((key) => { if (/^aigen\.[\w.-]{1,80}$/.test(key) && key !== PKEY && key !== 'aigen.theme') { VAI.store.set(key, obj.extra[key]); k++; } });
      VAI.toast(`Progres digabung: ${n} modul${k ? `, ${k} data alat` : ''}. Memuat ulang…`);
      setTimeout(() => location.reload(), 900);
    };
    rd.onerror = () => msg('Gagal membaca file.');
    rd.readAsText(file);
  }
  function resetProgress() {
    if (!window.confirm('Hapus semua progres kursus yang tersimpan di browser ini? Tindakan ini tidak bisa dibatalkan kecuali kamu punya file ekspor.')) return;
    try { localStorage.removeItem(PKEY); vaiKeys().forEach((k) => localStorage.removeItem(k)); } catch (e) { /* storage tidak tersedia */ }
    VAI.toast('Progres dihapus. Memuat ulang…');
    setTimeout(() => location.reload(), 700);
  }

  /* ---------------- init ---------------- */
  function refresh() { renderProgress(); renderTracks(); renderMods(); renderSel(); setTrack(state.track); }
  VAI.onReady(() => {
    renderStats();
    const r = renderProgress();
    renderTracks();
    renderMods();
    renderLinks();
    renderLegend();
    state.sel = (r.m || r.last || MODS[0]).id;
    renderSel();
    MAP = initMap();
    select(state.sel);
    setTrack('');
    D.addEventListener('click', (e) => {
      const tb = e.target.closest('#hub-track button');
      if (tb) { setTrack(tb.dataset.value || ''); return; }
      const sh = e.target.closest('[data-show-track]');
      if (sh) { setTrack(sh.dataset.showTrack, true); return; }
    });
    const ex = $('#hub-export'), im = $('#hub-import'), file = $('#hub-import-file'), rs = $('#hub-reset');
    if (ex) ex.addEventListener('click', exportProgress);
    if (im && file) { im.addEventListener('click', () => file.click()); file.addEventListener('change', () => { if (file.files && file.files[0]) importProgress(file.files[0]); file.value = ''; }); }
    if (rs) rs.addEventListener('click', resetProgress);
    window.addEventListener('storage', (e) => { if (e.key === PKEY) refresh(); });
  });
})();
