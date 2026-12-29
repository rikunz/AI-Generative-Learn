#!/usr/bin/env node
// probe.mjs — muat halaman kursus di Chrome headless lalu evaluasi ekspresi JS, cetak hasil sebagai JSON.
// Pemakaian:
//   node probe.mjs <file.html|folder-modul> "<ekspresi JS>" [--width 1440] [--wait 1500] [--scroll "#selector"] [--shot out.png]
// Contoh:
//   node probe.mjs modules/m03-dsp-spektrogram "[...document.querySelectorAll('.sb-mod')].slice(0,3).map(a=>a.getBoundingClientRect().height)"
//   node probe.mjs modules/m03-dsp-spektrogram "VAI.missing" --scroll "#lab-spec" --shot lab.png
import { openBrowser, offline } from './browser.mjs';
import fs from 'node:fs';
import path from 'node:path';
import url from 'node:url';

const argv = process.argv.slice(2);
if (argv.length < 2) { console.error('usage: node probe.mjs <file.html|dir> "<js expr>" [--width px] [--wait ms] [--scroll sel] [--shot file.png] [--theme light|dark]'); process.exit(2); }
const opt = (n, d) => { const i = argv.indexOf('--' + n); return i > -1 && argv[i + 1] ? argv[i + 1] : d; };
let target = path.resolve(argv[0]);
if (fs.existsSync(target) && fs.statSync(target).isDirectory()) target = path.join(target, 'index.html');
const expr = argv[1];
const { browser, close } = await openBrowser();
setTimeout(async () => { console.error('probe: melebihi 170 s'); await close(); process.exit(1); }, 170000);
const ctx = await browser.newContext({ viewport: { width: +opt('width', '1440'), height: +opt('height', '900') }, deviceScaleFactor: 1 });
const theme = opt('theme', 'dark');
await ctx.addInitScript((t) => { try { localStorage.setItem('aigen.theme', t); } catch (e) {} }, theme);
await offline(ctx);
const page = await ctx.newPage();
const logs = [];
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') logs.push(m.type() + ': ' + m.text().slice(0, 300)); });
page.on('pageerror', (e) => logs.push('pageerror: ' + String(e.message || e).slice(0, 300)));
await page.goto(url.pathToFileURL(target).href, { waitUntil: 'load', timeout: 90000 }); // mesin bisa sangat sibuk: 8 agent paralel
await page.waitForTimeout(+opt('wait', '1500'));
const sel = opt('scroll', null);
if (sel) { await page.evaluate((s) => document.querySelector(s)?.scrollIntoView({ block: 'start' }), sel); await page.waitForTimeout(1200); }
let result;
try { result = await page.evaluate((e) => { const v = (0, eval)(e); return v instanceof Promise ? v : JSON.parse(JSON.stringify(v === undefined ? null : v)); }, expr); }
catch (e) { result = { error: String(e.message || e) }; }
const shot = opt('shot', null);
if (shot) { if (sel) { const el = await page.$(sel); if (el) await el.screenshot({ path: shot }); else await page.screenshot({ path: shot }); } else await page.screenshot({ path: shot }); }
console.log(JSON.stringify({ result, logs }, null, 2));
await close(); process.exit(0);
