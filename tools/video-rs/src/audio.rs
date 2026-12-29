//! Audio untuk MP4: WAV PCM16 -> AAC-LC (cadangan: Opus) lewat WebCodecs di Chromium yang sama dengan perender.
use crate::cdp::Browser;
use crate::mp4::bx;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{error::Error, fs, path::Path};

type Res<T> = Result<T, Box<dyn Error>>;

pub struct Audio {
    pub opus: bool,
    pub rate: u32,
    pub channels: u16,
    /// AudioSpecificConfig (AAC) atau OpusHead (Opus)
    pub config: Vec<u8>,
    /// sampel per paket: 1024 untuk AAC, 960 untuk Opus
    pub frame: u32,
    pub sizes: Vec<u32>,
    pub data: Vec<u8>,
}

/// Berjalan di halaman: gabungkan potongan PCM di __p, encode, kembalikan paketnya sebagai base64.
const ENCODE: &str = r#"(async (rate, ch, bitrate) => {
  if (typeof AudioEncoder === 'undefined') throw new Error('WebCodecs AudioEncoder tidak tersedia');
  const raw = new Uint8Array(__p.reduce((s, q) => s + q.length, 0)); let o = 0; for (const q of __p) { raw.set(q, o); o += q.length; } window.__p = null;
  const pcm = new Int16Array(raw.buffer), N = pcm.length / ch; let cfg = null;
  for (const c of [{ codec: 'mp4a.40.2', sampleRate: rate, numberOfChannels: ch, bitrate }, { codec: 'opus', sampleRate: rate, numberOfChannels: ch, bitrate: 128000 }]) {
    try { if ((await AudioEncoder.isConfigSupported(c)).supported) { cfg = c; break; } } catch (e) {}
  }
  if (!cfg) throw new Error('Chromium ini tidak punya encoder AAC maupun Opus');
  const out = []; let desc = null, salah = null, lama = 0;
  const enc = new AudioEncoder({
    output(k, m) { const d = new Uint8Array(k.byteLength); k.copyTo(d); out.push(d); lama = lama || k.duration || 0; const q = m && m.decoderConfig && m.decoderConfig.description; if (q && !desc) desc = ArrayBuffer.isView(q) ? new Uint8Array(q.buffer, q.byteOffset, q.byteLength).slice() : new Uint8Array(q).slice(); },
    error(e) { salah = e; },
  });
  enc.configure(cfg);
  const B = Math.floor(rate / 10);
  for (let i = 0; i < N && !salah; i += B) {
    const n = Math.min(B, N - i), a = new AudioData({ format: 's16', sampleRate: rate, numberOfFrames: n, numberOfChannels: ch, timestamp: Math.round((i / rate) * 1e6), data: pcm.subarray(i * ch, (i + n) * ch) });
    enc.encode(a); a.close(); while (enc.encodeQueueSize > 40 && !salah) await new Promise((r) => setTimeout(r, 2));
  }
  await enc.flush(); if (salah) throw salah; enc.close();
  const b64 = (u) => { let s = ''; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768)); return btoa(s); };
  const all = new Uint8Array(out.reduce((s, q) => s + q.length, 0)); let p = 0; for (const q of out) { all.set(q, p); p += q.length; }
  return JSON.stringify({ codec: cfg.codec, frame: cfg.codec === 'opus' ? Math.round((lama || 20000) * rate / 1e6) : 1024, desc: desc ? b64(desc) : '', sizes: out.map((q) => q.length), data: b64(all) });
})(@RATE, @CH, 160000)"#;

/// Berjalan di halaman: putar sebentar di tiga tempat dan laporkan apa yang benar-benar didekode.
const PUTAR: &str = r#"(async (src) => {
  const v = document.createElement('video'); v.muted = true; v.preload = 'auto'; v.src = src; document.body.append(v);
  await new Promise((ok, no) => { v.oncanplay = ok; v.onerror = () => no(new Error('tidak bisa diputar: ' + (v.error && v.error.message))); setTimeout(() => no(new Error('video tidak siap dalam 20 s')), 20000); });
  const maju = [];
  for (const t of [0.5, v.duration / 2, v.duration - 2]) { v.currentTime = t; await new Promise((r) => { v.onseeked = r; }); await v.play(); await new Promise((r) => setTimeout(r, 500)); v.pause(); maju.push(v.currentTime - t); }
  return JSON.stringify({ durasi: v.duration, lebar: v.videoWidth, tinggi: v.videoHeight, gambar: v.webkitVideoDecodedByteCount, suara: v.webkitAudioDecodedByteCount, maju: Math.min(...maju) });
})('@SRC')"#;

/// WAV PCM16 -> (laju sampel, kanal, byte PCM)
fn wav(f: &[u8]) -> Res<(u32, u16, &[u8])> {
    if f.len() < 44 || &f[..4] != b"RIFF" || &f[8..12] != b"WAVE" {
        return Err("bukan berkas WAV".into());
    }
    let (mut i, mut fmt) = (12, None);
    while i + 8 <= f.len() {
        let n = u32::from_le_bytes(f[i + 4..i + 8].try_into()?) as usize;
        let isi = &f[i + 8..(i + 8 + n).min(f.len())];
        match &f[i..i + 4] {
            b"fmt " => {
                let u16le = |k: usize| u16::from_le_bytes([isi[k], isi[k + 1]]);
                if u16le(14) != 16 {
                    return Err("WAV harus PCM 16-bit".into());
                }
                fmt = Some((u32::from_le_bytes(isi[4..8].try_into()?), u16le(2)));
            }
            b"data" => {
                let (r, c) = fmt.ok_or("WAV tanpa fmt")?;
                return Ok((r, c, isi));
            }
            _ => {}
        }
        i += 8 + n + (n & 1);
    }
    Err("WAV tanpa data".into())
}

fn url(p: &Path) -> String {
    format!("file:///{}", p.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/").replace(' ', "%20"))
}

/// Buka halaman kosong file:// (WebCodecs hanya ada di konteks aman; about:blank tidak termasuk), lalu jalankan kerja().
fn di_halaman(b: &mut Browser, kerja: impl FnOnce(&mut Browser) -> Res<Value>) -> Res<Value> {
    let kosong = std::env::temp_dir().join(format!("video-rs-audio-{}.html", std::process::id()));
    fs::write(&kosong, "<!DOCTYPE html><title>audio</title><body>")?;
    b.send("Page.enable", json!({}))?;
    b.send("Runtime.enable", json!({}))?;
    let r = b.navigate(&url(&kosong)).and_then(|_| kerja(b));
    let _ = fs::remove_file(&kosong);
    Ok(serde_json::from_str(r?.as_str().ok_or("halaman tidak menjawab")?)?)
}

/// Putar MP4 jadi di Chromium: (detik, lebar, tinggi, byte gambar terdekode, byte suara terdekode, detik maju saat diputar).
pub fn putar(b: &mut Browser, mp4: &Path) -> Res<Value> {
    let src = url(&fs::canonicalize(mp4)?);
    di_halaman(b, |b| b.eval(&PUTAR.replace("@SRC", &src)))
}

/// AAC-LC dalam bungkus ADTS (keluaran FFmpeg `-f adts`) -> paket mentah untuk MP4, tanpa encode ulang.
pub fn adts(f: &[u8]) -> Res<Audio> {
    const LAJU: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
    let (mut i, mut sizes, mut data, mut kepala) = (0, vec![], Vec::with_capacity(f.len()), None);
    while i < f.len() {
        if i + 7 > f.len() || f[i] != 0xff || f[i + 1] & 0xf6 != 0xf0 {
            return Err(format!("sinkron ADTS hilang di byte {i}").into());
        }
        let awal = if f[i + 1] & 1 == 1 { 7 } else { 9 }; // 9 bila ada CRC
        let k = ((f[i + 2] >> 6) as u16 + 1, ((f[i + 2] >> 2) & 15) as u16, (((f[i + 2] & 1) << 2) | (f[i + 3] >> 6)) as u16);
        let n = ((f[i + 3] as usize & 3) << 11) | ((f[i + 4] as usize) << 3) | (f[i + 5] as usize >> 5);
        if f[i + 6] & 3 != 0 || n <= awal || i + n > f.len() || *kepala.get_or_insert(k) != k {
            return Err(format!("bingkai ADTS tidak didukung di byte {i}").into());
        }
        data.extend_from_slice(&f[i + awal..i + n]);
        sizes.push((n - awal) as u32);
        i += n;
    }
    let (tipe, idx, ch) = kepala.ok_or("berkas AAC kosong")?;
    let rate = *LAJU.get(idx as usize).ok_or("laju sampel ADTS tidak dikenal")?;
    Ok(Audio { opus: false, rate, channels: ch, config: ((tipe << 11) | (idx << 7) | (ch << 3)).to_be_bytes().to_vec(), frame: 1024, sizes, data })
}

pub fn encode(b: &mut Browser, berkas: &Path) -> Res<Audio> {
    let f = fs::read(berkas)?;
    let (rate, channels, pcm) = wav(&f)?;
    let v = di_halaman(b, |b| {
        b.eval("window.__p = []; true")?;
        for c in pcm.chunks(768 * 1024) {
            b.eval(&format!("__p.push(Uint8Array.from(atob('{}'), (c) => c.charCodeAt(0))); true", STANDARD.encode(c)))?;
        }
        b.eval(&ENCODE.replace("@RATE", &rate.to_string()).replace("@CH", &channels.to_string()))
    })?;
    let byte = |k: &str| -> Res<Vec<u8>> { Ok(STANDARD.decode(v[k].as_str().unwrap_or(""))?) };
    let opus = v["codec"] == "opus";
    let mut a = Audio {
        opus,
        rate,
        channels,
        config: byte("desc")?,
        frame: v["frame"].as_u64().unwrap_or(1024) as u32,
        sizes: v["sizes"].as_array().ok_or("tanpa ukuran paket")?.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect(),
        data: byte("data")?,
    };
    if a.sizes.is_empty() || a.sizes.iter().sum::<u32>() as usize != a.data.len() {
        return Err("paket audio tidak lengkap".into());
    }
    if !opus && a.config.is_empty() {
        let idx = [96000, 88200, 64000, 48000, 44100, 32000, 24000].iter().position(|&r| r == rate).ok_or("laju sampel tidak umum")? as u16;
        a.config = ((2u16 << 11) | (idx << 7) | (channels << 3)).to_be_bytes().to_vec(); // AAC-LC
    }
    Ok(a)
}

/// Deskriptor MPEG-4: tag, panjang, isi.
fn tag(t: u8, isi: &[u8]) -> Vec<u8> {
    [&[t, 0x80, 0x80, 0x80 | (isi.len() >> 7) as u8, (isi.len() & 0x7f) as u8][..], isi].concat()
}

impl Audio {
    pub fn detik(&self) -> f64 {
        self.sizes.len() as f64 * self.frame as f64 / self.rate as f64
    }

    pub fn bitrate(&self) -> u32 {
        (self.data.len() as f64 * 8.0 / self.detik()) as u32
    }

    /// Kotak sample entry untuk stsd: mp4a + esds, atau Opus + dOps.
    pub fn entri(&self) -> Vec<u8> {
        let dasar = [&[0u8; 6][..], &1u16.to_be_bytes(), &[0; 8], &self.channels.to_be_bytes(), &16u16.to_be_bytes(), &[0; 4], &(self.rate << 16).to_be_bytes()].concat();
        if self.opus {
            let h = &self.config; // OpusHead memakai little-endian, dOps big-endian
            let d = if h.len() >= 19 && h.starts_with(b"OpusHead") { vec![0, h[9], h[11], h[10], h[15], h[14], h[13], h[12], h[17], h[16], h[18]] } else { vec![0, self.channels as u8, 0x01, 0x38, 0, 0, 0xbb, 0x80, 0, 0, 0] };
            return bx(b"Opus", &[&dasar, &bx(b"dOps", &[&d])]);
        }
        let r = self.bitrate().to_be_bytes();
        let dcd = tag(4, &[&[0x40, 0x15, 0, 0, 0][..], &r, &r, &tag(5, &self.config)].concat());
        let es = tag(3, &[&[0, 2, 0][..], &dcd, &tag(6, &[2])].concat());
        bx(b"mp4a", &[&dasar, &bx(b"esds", &[&[0; 4], &es])])
    }
}
