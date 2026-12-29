#!/usr/bin/env node
// check-page.mjs — QA otomatis halaman kursus (file://) memakai Chrome headless (playwright-core).
//
// Pemakaian:
//   node check-page.mjs <file.html | folder-modul> [opsi]
//     --shots          simpan screenshot: atas halaman (desktop & mobile) + tiap .lab (desktop)
//     --click          smoke-test interaksi: klik tombol, geser slider, ganti select di tiap .lab
//     --full           screenshot full-page desktop (besar!)
//     --out <dir>      folder output screenshot (default .work/qa/screenshots/<nama>)
//     --wait <ms>      tunggu setelah load (default 2500)
//     --width <px>     lebar desktop (default 1440)
//     --theme light|dark  paksa tema (default dark)
//     --limit <detik>  batas waktu total (default 300)
//     --lab <id,id>    batasi --shots dan --click ke lab tertentu (cepat saat iterasi)
//     --brief          cetak ringkasan saja ke stdout (laporan lengkap tetap ditulis ke berkas)
// Output: ringkasan JSON ke stdout + .work/qa/reports/<nama>.json. Exit code 1 jika ada error.

import { openBrowser, offline } from './browser.mjs';
import fs from 'node:fs';
import path from 'node:path';
import url from 'node:url';

const argv = process.argv.slice(2);
if (!argv.length) { console.error('usage: node check-page.mjs <file.html|module-dir> [--shots] [--click] [--full] [--out dir] [--wait ms] [--width px] [--theme light|dark]'); process.exit(2); }
const opt = (n, d) => { const i = argv.indexOf('--' + n); return i > -1 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : d; };
const has = (n) => argv.includes('--' + n);

const here = path.dirname(url.fileURLToPath(import.meta.url));
const ROOT = path.resolve(here, '..');
let target = path.resolve(argv[0]);
if (fs.existsSync(target) && fs.statSync(target).isDirectory()) target = path.join(target, 'index.html');
if (!fs.existsSync(target)) { console.error('not found: ' + target); process.exit(2); }
const rel = path.relative(ROOT, target).replace(/\\/g, '/');
const name = rel.replace(/\/index\.html$/, '').replace(/\.html$/, '').replace(/[\/]/g, '__') || 'root';
const OUT = path.resolve(opt('out', path.join(ROOT, '.work', 'qa', 'screenshots', name)));
const WAIT = +opt('wait', '2500');
const WIDTH = +opt('width', '1440');
const THEME = opt('theme', 'dark');
const ONLY = opt('lab', '') ? opt('lab', '').split(',') : null;

const report = { page: rel, theme: THEME, errors: [], warnings: [], failedRequests: [], checks: {}, labs: [], interactions: [], screenshots: [] };
const push = (arr, item) => { if (arr.length < 200) arr.push(item); };

const { browser, close } = await openBrowser();
// batas total: laporan parsial tetap ditulis bila halaman macet
const LIMIT = +opt('limit', '300') * 1000;
const guard = setTimeout(async () => { report.errors.push({ phase, type: 'timeout', text: `QA melebihi ${LIMIT / 1000} s pada fase "${phase}"; ada lab yang memblokir main thread?` }); console.log(JSON.stringify(report, null, 2)); await close(); process.exit(1); }, LIMIT);
const ctx = await browser.newContext({ viewport: { width: WIDTH, height: 900 }, deviceScaleFactor: 1, colorScheme: THEME === 'light' ? 'light' : 'dark' });
await ctx.addInitScript((theme) => { try { localStorage.setItem('aigen.theme', theme); } catch (e) {} }, THEME);
report.externalRequests = await offline(ctx);
const page = await ctx.newPage();
let phase = 'load';
page.on('console', (m) => {
  const t = m.type();
  const text = m.text();
  if (t === 'error') push(report.errors, { phase, type: 'console.error', text: text.slice(0, 500) });
  else if (t === 'warning' && !/GPU stall|swiftshader|Automatic fallback|ReadPixels/i.test(text)) push(report.warnings, { phase, text: text.slice(0, 300) });
});
page.on('pageerror', (e) => push(report.errors, { phase, type: 'pageerror', text: String(e.message || e).slice(0, 500), stack: String(e.stack || '').split('\n').slice(0, 4).join(' | ') }));
page.on('requestfailed', (r) => {
  const u = r.url();
  const external = !u.startsWith('file:');
  push(report.failedRequests, { url: u.slice(0, 200), external, failure: r.failure()?.errorText });
});

const fileUrl = url.pathToFileURL(target).href;
const t0 = Date.now();
await page.goto(fileUrl, { waitUntil: 'load', timeout: 90000 }).catch((e) => push(report.errors, { phase, type: 'goto', text: String(e.message) }));
await page.waitForTimeout(WAIT);
report.loadMs = Date.now() - t0;

// scroll through to trigger lazy renders
phase = 'scroll';
const height = await page.evaluate(() => document.documentElement.scrollHeight);
for (let y = 0; y < height; y += 700) { await page.evaluate((yy) => window.scrollTo(0, yy), y); await page.waitForTimeout(120); }
await page.waitForTimeout(800);
await page.evaluate(() => window.scrollTo(0, 0));

phase = 'inspect';
const info = await page.evaluate(() => {
  const q = (s) => Array.from(document.querySelectorAll(s));
  const vis = (el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const canv = q('canvas').map((c) => {
    const r = c.getBoundingClientRect();
    let blank = null;
    if (r.width === 0 || r.height === 0) return { id: c.id || null, cls: c.className || null, w: 0, h: 0, bw: c.width, bh: c.height, blank2d: null, lab: c.closest('.lab')?.id || null }; // disembunyikan: bukan kanvas kosong
    try {
      const g = c.getContext('2d', { willReadFrequently: true });
      if (g && c.width && c.height) {
        const d = g.getImageData(0, 0, c.width, c.height).data;
        let min = 255, max = 0;
        for (let i = 0; i < d.length; i += 4 * 97) { const v = d[i] + d[i + 1] + d[i + 2] + d[i + 3]; if (v < min) min = v; if (v > max) max = v; }
        blank = max - min < 8;
      }
    } catch (e) { blank = null; }
    return { id: c.id || null, cls: c.className || null, w: Math.round(r.width), h: Math.round(r.height), bw: c.width, bh: c.height, blank2d: blank, lab: c.closest('.lab')?.id || null };
  });
  const katexErr = q('.katex-error').map((e) => e.getAttribute('title') || e.textContent).slice(0, 20);
  const rawTex = (document.body.innerText.match(/\$\$[^$]{1,80}|\\\([^)]{1,60}|\\frac|\\sum_/g) || []).slice(0, 10);
  const links = q('a[href]').map((a) => a.getAttribute('href'));
  const deadHash = links.filter((h) => /^#./.test(h) && !document.getElementById(decodeURIComponent(h.slice(1)))); // anchor di halaman ini: cek DOM hidup
  const imgs = q('img').filter((i) => i.complete && i.naturalWidth === 0).map((i) => i.getAttribute('src'));
  const labs = q('.lab').map((l) => ({ id: l.id || null, title: (l.querySelector('.lab-title, h3, h4')?.textContent || '').trim().slice(0, 80), controls: l.querySelectorAll('input,select,button').length, canvases: l.querySelectorAll('canvas').length, svgs: l.querySelectorAll('svg').length, h: Math.round(l.getBoundingClientRect().height) }));
  const overflow = document.documentElement.scrollWidth > window.innerWidth + 1;
  const emptyLabs = labs.filter((l) => l.h < 120).map((l) => l.id);
  return {
    title: document.title,
    h1: q('h1').map((h) => h.textContent.trim()).slice(0, 3),
    sections: q('main h2').length,
    subsections: q('main h3').length,
    words: (document.querySelector('main')?.innerText || '').split(/\s+/).filter(Boolean).length,
    labs, emptyLabs,
    fnCards: q('.fn').length,
    codeBlocks: q('.code').length,
    quizQuestions: q('.quiz .q').length,
    videos: q('.video-card').length,
    callouts: q('.callout').length,
    math: q('.katex').length,
    katexErrors: katexErr,
    unrenderedTexSamples: rawTex,
    glossaryTerms: q('[data-g]').length,
    canvases: canv,
    brokenImages: imgs,
    links, deadHash,
    horizontalOverflow: overflow,
    hasSidebar: !!document.querySelector('.sidebar nav a'),
  };
});
// tautan lokal: rusak (berkas tidak ada), tertunda (halaman kursus yang memang belum dibangun), anchor tidak ditemukan
const known = new Set(['index.html', 'pages/glosarium.html', 'pages/indeks-fungsi.html', 'pages/sumber-belajar.html', ...[...fs.readFileSync(path.join(ROOT, 'assets/data/curriculum.js'), 'utf8').matchAll(/folder: '([^']+)'/g)].map((m) => `modules/${m[1]}/index.html`)]);
const badLinks = new Set(), pending = new Set(), badAnchors = new Set(info.deadHash), cache = {}; delete info.deadHash;
for (const href of info.links) {
  if (!href || /^(https?:|mailto:|tel:|javascript:|#)/i.test(href)) continue;
  const [clean, hash] = [href.split('#')[0].split('?')[0], href.split('#')[1]];
  const p = clean ? path.resolve(path.dirname(target), decodeURIComponent(clean)) : target;
  if (!fs.existsSync(p)) { (known.has(path.relative(ROOT, p).replace(/\\/g, '/')) ? pending : badLinks).add(href); continue; }
  if (!hash || /^fn-/.test(hash) || !/\.html$/.test(p) || /[\\/]pages[\\/]/.test(p)) continue; // kartu fungsi (#fn-…) dan isi pages/ dibuat saat runtime
  const html = (cache[p] = cache[p] || fs.readFileSync(p, 'utf8'));
  if (!html.includes(`id="${hash}"`)) badAnchors.add(href);
}
delete info.links;
info.brokenLocalLinks = [...badLinks]; info.pendingLinks = [...pending]; info.brokenAnchors = [...badAnchors];
report.checks = info;
report.labs = info.labs;

if (has('shots') || has('full') || has('click')) fs.mkdirSync(OUT, { recursive: true });

if (has('shots')) {
  phase = 'shots';
  const p1 = path.join(OUT, 'desktop-top.png');
  await page.screenshot({ path: p1 }); report.screenshots.push(p1);
  const labIds = (await page.evaluate(() => Array.from(document.querySelectorAll('.lab')).map((l, i) => { if (!l.id) l.id = 'lab-auto-' + i; return l.id; }))).filter((id) => !ONLY || ONLY.includes(id));
  // topbar sticky menimpa bagian atas screenshot elemen yang tinggi → sembunyikan selama screenshot lab
  const hideBar = await page.addStyleTag({ content: '.topbar{visibility:hidden !important}' }).catch(() => null);
  for (const id of labIds) {
    const el = await page.$('#' + id);
    if (!el) continue;
    await el.scrollIntoViewIfNeeded().catch(() => {});
    await page.waitForTimeout(500);
    // tunggu tinggi lab stabil (lab yang tumbuh sesudah hitungan asinkron terpotong bila dipotret terlalu cepat; laporan builder M00/M02)
    for (let t = 0, prev = -1; t < 14; t++) { const bb = await el.boundingBox().catch(() => null); const hh = bb ? Math.round(bb.height) : 0; if (hh === prev) break; prev = hh; await page.waitForTimeout(250); }
    const p = path.join(OUT, `lab-${id}.png`);
    // lab lebih tinggi dari viewport: bagian di luar viewport bisa terpotret sebagai pita gelap (laporan builder M10) → tinggikan viewport sementara
    const bb0 = await el.boundingBox().catch(() => null), needH = bb0 ? Math.ceil(bb0.height) + 140 : 0, tall = needH > 900;
    if (tall) { await page.setViewportSize({ width: WIDTH, height: Math.min(needH, 4000) }); await el.scrollIntoViewIfNeeded().catch(() => {}); await page.waitForTimeout(400); }
    await el.screenshot({ path: p }).catch((e) => push(report.errors, { phase, type: 'screenshot', text: id + ': ' + e.message }));
    if (tall) await page.setViewportSize({ width: WIDTH, height: 900 });
    if (fs.existsSync(p)) {
      const st = fs.statSync(p);
      const box = await el.boundingBox();
      report.screenshots.push(p);
      const lab = report.labs.find((l) => l.id === id) || {};
      lab.pngBytesPerKpx = box ? +(st.size / ((box.width * box.height) / 1000)).toFixed(1) : null;
    }
  }
  if (hideBar) await hideBar.evaluate((n) => n.remove()).catch(() => {});
  if (has('full')) { const pf = path.join(OUT, 'desktop-full.png'); await page.screenshot({ path: pf, fullPage: true }); report.screenshots.push(pf); }
}

if (has('click')) {
  phase = 'click';
  const labIds = (await page.evaluate(() => Array.from(document.querySelectorAll('.lab')).map((l, i) => { if (!l.id) l.id = 'lab-auto-' + i; return l.id; }))).filter((id) => !ONLY || ONLY.includes(id));
  for (const id of labIds) {
    const before = report.errors.length;
    const res = await page.evaluate(async (labId) => {
      const lab = document.getElementById(labId);
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      const fire = (el, t) => el.dispatchEvent(new Event(t, { bubbles: true }));
      let n = 0;
      for (const r of lab.querySelectorAll('input[type=range]')) {
        for (const v of [r.min || 0, ((+r.max || 100) + (+r.min || 0)) / 2, r.max || 100]) { r.value = v; fire(r, 'input'); fire(r, 'change'); n++; await sleep(40); }
      }
      for (const s of lab.querySelectorAll('select')) {
        for (let i = 0; i < Math.min(s.options.length, 6); i++) { s.selectedIndex = i; fire(s, 'input'); fire(s, 'change'); n++; await sleep(60); }
      }
      for (const c of lab.querySelectorAll('input[type=checkbox], input[type=radio]')) { c.click(); n++; await sleep(40); }
      for (const t of lab.querySelectorAll('input[type=number], input[type=text], textarea')) { if (t.dataset.qaSkip !== undefined) continue; const old = t.value; fire(t, 'input'); fire(t, 'change'); t.value = old; n++; }
      const btns = Array.from(lab.querySelectorAll('button')).filter((b) => b.dataset.qaSkip === undefined && !/mic|mikrofon|record|rekam/i.test(b.textContent + (b.id || '')));
      for (const b of btns.slice(0, 16)) { b.click(); n++; await sleep(120); }
      return n;
    }, id).catch((e) => { push(report.errors, { phase, type: 'click-eval', text: id + ': ' + e.message }); return -1; });
    await page.waitForTimeout(400);
    report.interactions.push({ lab: id, actions: res, newErrors: report.errors.length - before });
  }
}

// mobile check
phase = 'mobile';
const mob = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, colorScheme: THEME === 'light' ? 'light' : 'dark' });
await mob.addInitScript((theme) => { try { localStorage.setItem('aigen.theme', theme); } catch (e) {} }, THEME);
await offline(mob);
const mp = await mob.newPage();
mp.on('pageerror', (e) => push(report.errors, { phase, type: 'pageerror', text: String(e.message || e).slice(0, 300) }));
await mp.goto(fileUrl, { waitUntil: 'load', timeout: 90000 }).catch(() => {});
await mp.waitForTimeout(1500);
report.checks.mobileOverflowPx = await mp.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
report.checks.mobileWideElements = await mp.evaluate(() => {
  const W = window.innerWidth; const out = [];
  // Elemen di dalam kontainer yang bisa di-scroll/di-clip (overflow-x ≠ visible) dan kontainernya muat di layar bukan overflow (mis. .svg-scroll M18, .m19-scroll M19).
  const inScroller = (el) => { for (let p = el.parentElement; p && p.tagName !== 'MAIN'; p = p.parentElement) { const ox = getComputedStyle(p).overflowX; if (ox !== 'visible' && p.getBoundingClientRect().right <= W + 2) return true; } return false; };
  for (const el of document.querySelectorAll('main *')) {
    const r = el.getBoundingClientRect();
    if (r.right > W + 2 && getComputedStyle(el).position !== 'fixed' && !el.closest('pre, .scroll, .table-wrap, .code, .katex-display') && !inScroller(el)) {
      out.push((el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : '')) + ' ' + Math.round(r.right - W) + 'px');
      if (out.length > 12) break;
    }
  }
  return out;
});
if (has('shots')) { const pm = path.join(OUT, 'mobile-top.png'); await mp.screenshot({ path: pm }); report.screenshots.push(pm); }
await mob.close();
await close(); clearTimeout(guard);

const externalFails = report.failedRequests.filter((r) => r.external).length;
report.summary = {
  errors: report.errors.length,
  warnings: report.warnings.length,
  localRequestFailures: report.failedRequests.filter((r) => !r.external).length,
  externalRequestFailures: externalFails,
  brokenLocalLinks: report.checks.brokenLocalLinks.length,
  brokenAnchors: report.checks.brokenAnchors.length,
  pendingLinks: report.checks.pendingLinks.length,
  katexErrors: report.checks.katexErrors.length,
  blank2dCanvases: report.checks.canvases.filter((c) => c.blank2d === true).length,
  horizontalOverflow: report.checks.horizontalOverflow || report.checks.mobileOverflowPx > 1,
  labs: report.labs.length,
  words: report.checks.words,
};
fs.mkdirSync(path.join(ROOT, '.work', 'qa', 'reports'), { recursive: true });
fs.writeFileSync(path.join(ROOT, '.work', 'qa', 'reports', name + '.json'), JSON.stringify(report, null, 2));
if (has('brief')) console.log(JSON.stringify({ summary: report.summary, mobileOverflowPx: report.checks.mobileOverflowPx, mobileWideElements: report.checks.mobileWideElements, errors: report.errors.slice(0, 12), warnings: report.warnings.slice(0, 8), brokenLocalLinks: report.checks.brokenLocalLinks, brokenAnchors: report.checks.brokenAnchors, katexErrors: report.checks.katexErrors, unrenderedTex: report.checks.unrenderedTexSamples, emptyLabs: report.checks.emptyLabs, blank: report.checks.canvases.filter((c) => c.blank2d === true).map((c) => c.lab), interactions: report.interactions.filter((i) => i.newErrors || i.actions < 1), screenshots: report.screenshots.map((p) => path.basename(p)), dir: OUT }, null, 1));
else console.log(JSON.stringify(report, null, 2));
process.exit(report.errors.length || report.summary.localRequestFailures || report.summary.brokenLocalLinks ? 1 : 0);
