//! Renderer video kursus: komposisi HTML (kontrak HyperFrames) -> MP4, tanpa FFmpeg.
//!
//!   video-rs <komposisi.html> <keluaran.mp4> [--fps 30] [--from 0] [--to <detik>] [--bitrate 8000000] [--shot detik,detik] [--suara berkas.wav]
//!   video-rs --tempel <video.mp4> <suara.wav|suara.aac> <keluaran.mp4> [campur.json]    pasang suara tanpa merender ulang gambar
//!                     (kunci "langkah" di campur.json: [[jumlah frame, tik 90 kHz], …] = lama tampil tiap frame)
//!                     (AAC ADTS disalin apa adanya; bila suaranya lebih panjang, frame terakhir ditahan sampai suara selesai, maks. 10 s)
//!   video-rs --tokoh <video.mp4> <suara.wav> <keluaran.mp4> <campur.json> [--qp 22]    sama, ditambah wajah kedua tokoh (dienkode ulang)
//!   video-rs --ganti <video.mp4> <potongan.mp4> <detik mulai> <keluaran.mp4>    tukar satu rentang dengan potongan yang dirender ulang (batas: keyframe, 4 s)
//!
//! Kontrak komposisi: elemen akar punya data-composition-id, data-width, data-height, data-duration; skrip mendaftarkan
//! satu timeline yang dijeda di window.__timelines["<id>"] (GSAP, atau objek apa pun yang punya seek(detik)).
//! Elemen .clip hanya tampil pada [data-start, data-start + data-duration). Semua visual adalah fungsi waktu timeline.
mod audio;
mod cdp;
mod mp4;

use base64::{engine::general_purpose::STANDARD, Engine};
use openh264::encoder::{BitRate, Complexity, Encoder, EncoderConfig, FrameRate, RateControlMode, UsageType};
use openh264::formats::{RgbSliceU8, YUVBuffer};
use serde_json::json;
use std::{env, error::Error, fs, path::PathBuf, time::Instant};

type Res<T> = Result<T, Box<dyn Error>>;

/// Dipasang di halaman setelah dimuat: baca metadata, sediakan __vrSeek(t) yang menunggu dua frame tergambar.
const PRELUDE: &str = r#"(async () => {
  const root = document.querySelector('[data-composition-id]'); if (!root) throw new Error('tidak ada [data-composition-id]');
  const id = root.dataset.compositionId, t0 = performance.now();
  while (!(window.__timelines && window.__timelines[id])) { if (performance.now() - t0 > 20000) throw new Error('timeline "' + id + '" tidak terdaftar'); await new Promise((r) => setTimeout(r, 50)); }
  await document.fonts.ready; await Promise.all([...document.images].map((i) => i.decode().catch(() => {})));
  if (window.__ready) await window.__ready;
  const tl = window.__timelines[id], clips = [...document.querySelectorAll('.clip')], raf = () => new Promise((r) => requestAnimationFrame(r));
  window.__vrSeek = async (t) => { for (const c of clips) { const a = +c.dataset.start || 0, d = c.dataset.duration == null ? Infinity : +c.dataset.duration; c.style.visibility = t >= a && t < a + d ? 'visible' : 'hidden'; } tl.pause && tl.pause(); tl.seek(t, false); await raf(); await raf(); return true; };
  return JSON.stringify({ id, w: +root.dataset.width || 1920, h: +root.dataset.height || 1080, d: +root.dataset.duration || (tl.duration ? tl.duration() : 0) });
})()"#;

/// Pasang suara ke MP4 yang sudah ada. Gambar disalin apa adanya, tanpa encode ulang.
fn tempel(video: &str, suara: &str, keluar: &str, waktu: Option<&String>) -> Res<()> {
    let mut m = mp4::Mp4::baca(&fs::read(video)?)?;
    if let Some(f) = waktu {
        let j: serde_json::Value = serde_json::from_slice(&fs::read(f)?)?;
        m.langkah = serde_json::from_value(j["langkah"].clone())?;
        println!("gambar direnggangkan menjadi {:.2} s", m.detik());
    }
    let mut b = cdp::Browser::launch()?;
    let a = if suara.to_lowercase().ends_with(".aac") { audio::adts(&fs::read(suara)?)? } else { audio::encode(&mut b, suara.as_ref())? };
    let beda = a.detik() - m.detik();
    println!("suara: {} {} Hz {} kanal, {:.2} s, {} kbps", if a.opus { "Opus" } else { "AAC-LC" }, a.rate, a.channels, a.detik(), a.bitrate() / 1000);
    if !(-0.5..=10.0).contains(&beda) {
        return Err(format!("panjang suara berbeda {beda:.2} s dari gambar ({:.2} s)", m.detik()).into());
    }
    m.tahan = (beda * m.fps()).ceil().max(0.0) as u32;
    if m.tahan > 0 {
        println!("frame terakhir ditahan {:.2} s", m.tahan as f64 / m.fps());
    }
    m.audio = Some(a);
    let bytes = m.finish()?;
    if !m.gambar_sama(&mp4::Mp4::baca(&bytes)?) {
        return Err("gambar berubah setelah suara dipasang".into());
    }
    fs::write(keluar, &bytes)?;
    let p = audio::putar(&mut b, keluar.as_ref())?;
    println!("diputar di Chromium: {:.2} s, {}x{}, gambar {} byte, suara {} byte", p["durasi"].as_f64().unwrap_or(0.0), p["lebar"], p["tinggi"], p["gambar"], p["suara"]);
    if p["gambar"].as_u64().unwrap_or(0) == 0 || p["suara"].as_u64().unwrap_or(0) == 0 || p["maju"].as_f64().unwrap_or(0.0) < 0.2 {
        return Err("hasilnya tidak berputar dengan gambar dan suara".into());
    }
    println!("selesai: {keluar} ({:.1} MB), gambar identik dengan aslinya", bytes.len() as f64 / 1e6);
    Ok(())
}

fn url(p: &str) -> Res<String> {
    Ok(format!("file:///{}", fs::canonicalize(p)?.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/").replace(' ', "%20")))
}

/// Gambar wajah kedua tokoh di atas video (videos/kit/tokoh.html), lalu pasang suaranya.
fn tokoh(video: &str, suara: &str, keluar: &str, campur: &str, qp: u32) -> Res<()> {
    let mut b = cdp::Browser::launch()?;
    let suara = audio::encode(&mut b, suara.as_ref())?;
    b.navigate(&url(concat!(env!("CARGO_MANIFEST_DIR"), "/../../videos/kit/tokoh.html"))?)?;
    b.eval(&format!("window.__p = olah('{}', {}, {qp}).then((r) => (window.__r = r), (e) => (window.__r = 'GALAT ' + (e.stack || e))); true", url(video)?, fs::read_to_string(campur)?))?;
    let r = loop {
        let v = b.eval("Promise.race([window.__p, new Promise((r) => setTimeout(() => r(null), 5000))])")?;
        if let Some(s) = v.as_str() {
            break s.to_string();
        }
    };
    if r.starts_with("GALAT") {
        return Err(r.into());
    }
    let j: serde_json::Value = serde_json::from_str(&r)?;
    let ukuran: Vec<usize> = serde_json::from_value(j["ukuran"].clone())?;
    println!("{} frame dienkode ({}) dalam {:.1} s, warna {}", ukuran.len(), j["enkoder"].as_str().unwrap_or("?"), j["detik"].as_f64().unwrap_or(0.0), j["warna"]);
    let mut m = mp4::Mp4::new(1920, 1080, 30.0);
    m.warna = match (j["warna"]["matrix"].as_str(), j["warna"]["transfer"].as_str()) {
        (Some("bt709"), Some("iec61966-2-1")) => [1, 13, 1],
        (Some("bt709"), _) => [1; 3],
        (Some("smpte170m"), _) => [6; 3],
        _ => return Err(format!("ruang warna enkoder tidak dikenal: {}", j["warna"]).into()),
    };
    const N: usize = 60;
    for (k, u) in ukuran.chunks(N).enumerate() {
        let d = STANDARD.decode(b.eval(&format!("ambil({}, {N})", k * N))?.as_str().ok_or("potongan video kosong")?)?;
        let mut i = 0;
        for n in u {
            m.push(&d[i..i + n]);
            i += n;
        }
    }
    if (suara.detik() - m.detik()).abs() > 0.1 {
        return Err(format!("suara {:.2} s, gambar {:.2} s", suara.detik(), m.detik()).into());
    }
    m.audio = Some(suara);
    let bytes = m.finish()?;
    fs::write(keluar, &bytes)?;
    let p = audio::putar(&mut b, keluar.as_ref())?;
    println!("diputar di Chromium: {:.2} s, gambar {} byte, suara {} byte\nselesai: {keluar} ({:.1} MB)", p["durasi"].as_f64().unwrap_or(0.0), p["gambar"], p["suara"], bytes.len() as f64 / 1e6);
    if p["gambar"].as_u64().unwrap_or(0) == 0 || p["suara"].as_u64().unwrap_or(0) == 0 {
        return Err("hasilnya tidak berputar dengan gambar dan suara".into());
    }
    Ok(())
}

fn main() -> Res<()> {
    let a: Vec<String> = env::args().skip(1).collect();
    if a.len() >= 5 && a[0] == "--tokoh" {
        let qp = a.iter().position(|x| x == "--qp").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(22);
        return tokoh(&a[1], &a[2], &a[3], &a[4], qp);
    }
    if a.len() == 5 && a[0] == "--ganti" {
        let (mut m, p) = (mp4::Mp4::baca(&fs::read(&a[1])?)?, mp4::Mp4::baca(&fs::read(&a[2])?)?);
        let awal = a[3].parse::<f64>()?;
        m.ganti(&p, (awal * m.fps()).round() as usize)?;
        fs::write(&a[4], m.finish()?)?;
        println!("detik {awal}–{} ditukar, lama tetap {:.2} s: {}", awal + p.detik(), m.detik(), a[4]);
        return Ok(());
    }
    if (4..=5).contains(&a.len()) && a[0] == "--tempel" {
        return tempel(&a[1], &a[2], &a[3], a.get(4));
    }
    if a.len() < 2 {
        eprintln!("pakai: video-rs <komposisi.html> <keluaran.mp4> [--fps 30] [--from s] [--to s] [--bitrate bps] [--shot 1.5,8] [--suara berkas.wav]\n       video-rs --tempel <video.mp4> <suara.wav|suara.aac> <keluaran.mp4> [campur.json]");
        std::process::exit(2);
    }
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let num = |k: &str, d: f64| opt(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (fps, from) = (num("--fps", 30.0), num("--from", 0.0));
    let input = fs::canonicalize(&a[0])?;
    let url = format!("file:///{}", input.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/").replace(' ', "%20"));

    let mut b = cdp::Browser::launch()?;
    b.send("Page.enable", json!({}))?;
    b.send("Runtime.enable", json!({}))?;
    b.send("Emulation.setDeviceMetricsOverride", json!({"width": 1920, "height": 1080, "deviceScaleFactor": 1, "mobile": false}))?;
    b.navigate(&url)?;
    let meta: serde_json::Value = serde_json::from_str(b.eval(PRELUDE)?.as_str().ok_or("metadata komposisi kosong")?)?;
    let (w, h, dur) = (meta["w"].as_u64().unwrap() as usize & !1, meta["h"].as_u64().unwrap() as usize & !1, meta["d"].as_f64().unwrap());
    b.send("Emulation.setDeviceMetricsOverride", json!({"width": w, "height": h, "deviceScaleFactor": 1, "mobile": false}))?;
    println!("{} {}x{} {:.1} s @ {} fps", meta["id"].as_str().unwrap_or("?"), w, h, dur, fps);

    if let Some(s) = opt("--shot") {
        // mode periksa: simpan beberapa frame PNG di sebelah keluaran
        for t in s.split(',').filter_map(|v| v.parse::<f64>().ok()) {
            b.eval(&format!("__vrSeek({t})"))?;
            let p = PathBuf::from(&a[1]).with_extension(format!("{t:06.2}.png"));
            fs::write(&p, b.screenshot("png", 100)?)?;
            println!("frame {t:.2} s -> {}", p.display());
        }
        return Ok(());
    }

    let to = num("--to", dur).min(dur);
    let n = ((to - from) * fps).round() as usize;
    let cfg = EncoderConfig::new()
        .bitrate(BitRate::from_bps(num("--bitrate", 8_000_000.0) as u32))
        .max_frame_rate(FrameRate::from_hz(fps as f32))
        .rate_control_mode(RateControlMode::Quality)
        .complexity(Complexity::High)
        .usage_type(UsageType::CameraVideoRealTime);
    let mut enc = Encoder::with_api_config(openh264::OpenH264API::from_source(), cfg)?;
    let mut mux = mp4::Mp4::new(w as u16, h as u16, fps);
    let t0 = Instant::now();
    for i in 0..n {
        let t = from + i as f64 / fps;
        b.eval(&format!("__vrSeek({t})"))?;
        let jpg = b.screenshot("jpeg", 96)?;
        let mut dec = zune_jpeg::JpegDecoder::new(&jpg);
        let rgb = dec.decode().map_err(|e| format!("JPEG: {e:?}"))?;
        if rgb.len() != w * h * 3 {
            return Err(format!("frame {i}: {} byte, seharusnya {}x{}x3", rgb.len(), w, h).into());
        }
        if i % (fps as usize * 4) == 0 {
            enc.force_intra_frame(); // keyframe tiap 4 detik supaya bisa di-seek
        }
        let yuv = YUVBuffer::from_rgb_source(RgbSliceU8::new(&rgb, (w, h)));
        mux.push(&enc.encode(&yuv)?.to_vec());
        if i % 60 == 0 || i + 1 == n {
            let s = t0.elapsed().as_secs_f64();
            println!("frame {}/{} ({:.1} frame/s, sisa ±{:.0} s)", i + 1, n, (i + 1) as f64 / s, s / (i + 1) as f64 * (n - i - 1) as f64);
        }
    }
    if let Some(w) = opt("--suara") {
        mux.audio = Some(audio::encode(&mut b, w.as_ref())?);
    }
    let bytes = mux.finish()?;
    fs::write(&a[1], &bytes)?;
    println!("selesai: {} ({:.1} MB, {:.0} s)", a[1], bytes.len() as f64 / 1e6, t0.elapsed().as_secs_f64());
    Ok(())
}
