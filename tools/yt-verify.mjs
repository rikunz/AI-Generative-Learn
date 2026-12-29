#!/usr/bin/env node
// yt-verify.mjs — verifikasi video YouTube sebelum dicantumkan di modul.
// Mengambil metadata asli dari halaman watch (ytInitialPlayerResponse) + oEmbed:
// judul, channel, durasi, tanggal publish, views, status playable/embeddable,
// deskripsi, chapter (timestamp di deskripsi), dan transkrip/caption bila tersedia.
//
// Pemakaian:
//   node yt-verify.mjs <id|url> [<id|url> ...] [--grep "kata1|kata2"] [--transcript] [--desc 1500]
//     --grep R        cari regex R (case-insensitive) di judul+deskripsi+transkrip, laporkan jumlah & cuplikan
//     --transcript    sertakan cuplikan transkrip lebih panjang (3000 char)
//     --desc N        panjang deskripsi yang dicetak (default 1500)
// Output: JSON per video. "ok": true hanya jika video ada & playable.

const argv = process.argv.slice(2);
const flags = new Set(argv.filter((a) => a.startsWith('--')));
const opt = (name, def) => { const i = argv.indexOf('--' + name); return i > -1 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : def; };
const GREP = opt('grep', null);
const DESC = parseInt(opt('desc', '1500'), 10);
const skip = new Set();
['--grep', '--desc'].forEach((f) => { const i = argv.indexOf(f); if (i > -1) skip.add(i + 1); });
const ids = argv
  .map((a, i) => (a.startsWith('--') || skip.has(i) ? null : a))
  .filter(Boolean)
  .map((a) => {
    const m = a.match(/(?:v=|youtu\.be\/|embed\/|shorts\/|live\/)([A-Za-z0-9_-]{11})/);
    return m ? m[1] : a.trim();
  });
if (!ids.length) { console.error('usage: node yt-verify.mjs <id|url> [...] [--grep regex] [--transcript]'); process.exit(2); }

const UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
const HEAD = { 'User-Agent': UA, 'Accept-Language': 'en-US,en;q=0.9', Cookie: 'CONSENT=YES+cb; SOCS=CAI' };

function extractJson(html, marker) {
  const i = html.indexOf(marker);
  if (i < 0) return null;
  const start = html.indexOf('{', i);
  if (start < 0) return null;
  let depth = 0, inStr = false, esc = false;
  for (let k = start; k < html.length; k++) {
    const c = html[k];
    if (inStr) { if (esc) esc = false; else if (c === '\\') esc = true; else if (c === '"') inStr = false; continue; }
    if (c === '"') inStr = true;
    else if (c === '{') depth++;
    else if (c === '}') { depth--; if (depth === 0) { try { return JSON.parse(html.slice(start, k + 1)); } catch { return null; } } }
  }
  return null;
}
const fmt = (s) => { s = +s; const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60; return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(x).padStart(2, '0'); };
const decode = (s) => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(+d));

async function getTranscript(pr) {
  const tracks = pr?.captions?.playerCaptionsTracklistRenderer?.captionTracks || [];
  if (!tracks.length) return { available: false, reason: 'no caption tracks' };
  const pick = tracks.find((t) => /^en/.test(t.languageCode) && t.kind !== 'asr') || tracks.find((t) => /^en/.test(t.languageCode)) || tracks.find((t) => /^id/.test(t.languageCode)) || tracks[0];
  const langs = tracks.map((t) => t.languageCode + (t.kind === 'asr' ? '(auto)' : '')).join(',');
  try {
    const r = await fetch(pick.baseUrl + '&fmt=json3', { headers: HEAD, signal: AbortSignal.timeout(30000) });
    const body = await r.text();
    let text = '';
    if (body.trim().startsWith('{')) {
      const j = JSON.parse(body);
      text = (j.events || []).map((e) => (e.segs || []).map((s) => s.utf8).join('')).join(' ');
    } else if (body.includes('<text')) {
      text = [...body.matchAll(/<text[^>]*>([\s\S]*?)<\/text>/g)].map((m) => decode(m[1])).join(' ');
    }
    text = text.replace(/\s+/g, ' ').trim();
    if (!text) return { available: false, tracks: langs, reason: 'caption fetch returned empty (YouTube may require PO token) — rely on title/description/chapters' };
    return { available: true, tracks: langs, lang: pick.languageCode + (pick.kind === 'asr' ? '(auto)' : ''), chars: text.length, text };
  } catch (e) {
    return { available: false, tracks: langs, reason: String(e.message || e) };
  }
}

async function verify(id) {
  const out = { id, url: `https://www.youtube.com/watch?v=${id}`, ok: false };
  try {
    const oe = await fetch(`https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=${id}&format=json`, { headers: HEAD, signal: AbortSignal.timeout(30000) });
    out.oembed_status = oe.status; // 200 ok, 401 embed disabled, 404 not found/private
    if (oe.ok) { const j = await oe.json(); out.oembed_title = j.title; out.oembed_author = j.author_name; }
  } catch (e) { out.oembed_error = String(e.message || e); }
  let html = '';
  try {
    const r = await fetch(`https://www.youtube.com/watch?v=${id}&hl=en`, { headers: HEAD, signal: AbortSignal.timeout(45000) });
    html = await r.text();
  } catch (e) { out.error = 'watch page fetch failed: ' + (e.message || e); return out; }
  const pr = extractJson(html, 'ytInitialPlayerResponse');
  if (!pr) { out.error = 'ytInitialPlayerResponse not found (consent page / bot check?)'; return out; }
  const vd = pr.videoDetails || {};
  const mf = pr.microformat?.playerMicroformatRenderer || {};
  const ps = pr.playabilityStatus || {};
  out.playability = ps.status + (ps.reason ? ` (${ps.reason})` : '');
  out.embeddable = ps.playableInEmbed !== false && out.oembed_status === 200;
  out.title = vd.title || out.oembed_title;
  out.channel = vd.author || out.oembed_author;
  out.channelId = vd.channelId;
  out.duration = vd.lengthSeconds ? fmt(vd.lengthSeconds) : null;
  out.seconds = vd.lengthSeconds ? +vd.lengthSeconds : null;
  out.published = mf.publishDate || mf.uploadDate || null;
  out.views = vd.viewCount ? +vd.viewCount : null;
  out.category = mf.category || null;
  out.isLive = !!vd.isLiveContent;
  const desc = vd.shortDescription || '';
  out.description = desc.slice(0, DESC) + (desc.length > DESC ? ' …' : '');
  out.chapters = desc.split('\n').map((l) => l.trim()).filter((l) => /^(\(?\d{1,2}:)?\d{1,2}:\d{2}\)?\s*[-–—:]?\s*\S/.test(l)).slice(0, 60);
  out.ok = ps.status === 'OK' && !!out.title;
  const tr = await getTranscript(pr);
  out.transcript = { available: tr.available, tracks: tr.tracks, lang: tr.lang, chars: tr.chars, reason: tr.reason };
  if (tr.available) out.transcript.excerpt = tr.text.slice(0, flags.has('--transcript') ? 3000 : 900);
  if (GREP) {
    const re = new RegExp(GREP, 'gi');
    const hay = { title: out.title || '', description: desc, transcript: tr.text || '' };
    out.grep = {};
    for (const [k, v] of Object.entries(hay)) {
      const m = [...v.matchAll(re)];
      out.grep[k] = { hits: m.length, samples: m.slice(0, 5).map((x) => v.slice(Math.max(0, x.index - 60), x.index + 60).replace(/\s+/g, ' ')) };
    }
  }
  return out;
}

const results = [];
for (const id of ids) results.push(await verify(id));
console.log(JSON.stringify(results, null, 2));
