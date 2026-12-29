//! Muxer MP4 minimal: satu trek H.264 (tanpa B-frame) dan, bila ada, satu trek audio AAC-LC atau Opus.
//! Susunan ftyp + moov + mdat, siap diputar progresif. Dengan audio, gambar dan suara diselang-seling tiap detik.
use crate::audio::Audio;
use std::error::Error;

type Res<T> = Result<T, Box<dyn Error>>;
const TS: u32 = 90000;

pub struct Mp4 {
    w: u16,
    h: u16,
    fps: f64,
    sps: Vec<u8>,
    pps: Vec<u8>,
    data: Vec<u8>,
    sizes: Vec<u32>,
    keys: Vec<u32>,
    /// lama tampil tiap frame, dipadatkan: (jumlah frame, tik 90 kHz). Kosong berarti semua frame 1/fps.
    pub langkah: Vec<(u32, u32)>,
    /// frame terakhir ditahan sekian frame tambahan (gambar diam di akhir)
    pub tahan: u32,
    /// kode warna nclx (primer, transfer, matriks): 6 6 6 = BT.601 (openh264), 1 13 1 = BT.709 dengan transfer sRGB (WebCodecs)
    pub warna: [u8; 3],
    pub audio: Option<Audio>,
}

pub fn bx(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let n = 8 + parts.iter().map(|p| p.len()).sum::<usize>();
    let mut o = Vec::with_capacity(n);
    o.extend_from_slice(&(n as u32).to_be_bytes());
    o.extend_from_slice(kind);
    parts.iter().for_each(|p| o.extend_from_slice(p));
    o
}
fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

/// Pecah aliran Annex B menjadi NAL unit tanpa start code.
fn nals(b: &[u8]) -> Vec<&[u8]> {
    let (mut out, mut start, mut i) = (Vec::new(), None, 0);
    while i + 3 <= b.len() {
        if b[i] == 0 && b[i + 1] == 0 && b[i + 2] == 1 {
            if let Some(s) = start {
                let e = if i > 0 && b[i - 1] == 0 { i - 1 } else { i };
                out.push(&b[s..e]);
            }
            start = Some(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        out.push(&b[s..]);
    }
    out
}

/// Kotak-kotak yang langsung berada di dalam b: (jenis, isi).
fn anak(b: &[u8]) -> Vec<(&[u8], &[u8])> {
    let (mut v, mut i) = (Vec::new(), 0);
    while i + 8 <= b.len() {
        let n = r32(b, i) as usize;
        if n < 8 || i + n > b.len() {
            break;
        }
        v.push((&b[i + 4..i + 8], &b[i + 8..i + n]));
        i += n;
    }
    v
}
fn cari<'a>(b: &'a [u8], jalur: &[&[u8; 4]]) -> Option<&'a [u8]> {
    jalur.iter().try_fold(b, |b, k| anak(b).into_iter().find(|(j, _)| j == &k.as_slice()).map(|(_, isi)| isi))
}
fn r32(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Satu trek: identitas, waktu, jenis, dan tabel sampelnya.
struct Trek<'a> {
    id: u32,
    dur: u32,           // dalam satuan waktu film
    media: (u32, u32),  // (timescale, durasi) media
    bahasa: [u8; 2],
    jenis: &'a [u8; 4],
    kepala: Vec<u8>,    // vmhd atau smhd
    entri: Vec<u8>,
    waktu: Vec<(u32, u32)>, // isi stts: (jumlah sampel, durasi)
    keys: Option<&'a [u32]>,
    sizes: &'a [u32],
    per_chunk: &'a [u32],
    offset: Vec<u32>,
    ukuran: (u16, u16),
}

fn ident() -> Vec<u8> {
    u32s(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000])
}

fn trak(t: Trek) -> Vec<u8> {
    let n = t.sizes.len() as u32;
    let (mut runs, mut lalu) = (Vec::new(), 0);
    for (i, &c) in t.per_chunk.iter().enumerate() {
        if c != lalu {
            runs.extend([i as u32 + 1, c, 1]);
            lalu = c;
        }
    }
    let stss = t.keys.map(|k| bx(b"stss", &[&u32s(&[0, k.len() as u32]), &u32s(k)])).unwrap_or_default();
    let stbl = bx(b"stbl", &[
        &bx(b"stsd", &[&u32s(&[0, 1]), &t.entri]),
        &bx(b"stts", &[&u32s(&[0, t.waktu.len() as u32]), &t.waktu.iter().flat_map(|w| u32s(&[w.0, w.1])).collect::<Vec<_>>()]),
        &stss,
        &bx(b"stsc", &[&u32s(&[0, runs.len() as u32 / 3]), &u32s(&runs)]),
        &bx(b"stsz", &[&u32s(&[0, 0, n]), &u32s(t.sizes)]),
        &bx(b"stco", &[&u32s(&[0, t.offset.len() as u32]), &u32s(&t.offset)]),
    ]);
    let dinf = bx(b"dinf", &[&bx(b"dref", &[&u32s(&[0, 1]), &bx(b"url ", &[&u32s(&[1])])])]);
    let minf = bx(b"minf", &[&t.kepala, &dinf, &stbl]);
    let hdlr = bx(b"hdlr", &[&u32s(&[0, 0]), t.jenis, &[0; 12], b"video-rs\0"]);
    let mdhd = bx(b"mdhd", &[&u32s(&[0, 0, 0, t.media.0, t.media.1]), &t.bahasa, &[0, 0]]);
    let volume = if t.jenis == b"soun" { 0x0100_0000 } else { 0 };
    let tkhd = bx(b"tkhd", &[&u32s(&[3, 0, 0, t.id, 0, t.dur, 0, 0, 0, volume]), &ident(), &u32s(&[(t.ukuran.0 as u32) << 16, (t.ukuran.1 as u32) << 16])]);
    bx(b"trak", &[&tkhd, &bx(b"mdia", &[&mdhd, &hdlr, &minf])])
}

impl Mp4 {
    pub fn new(w: u16, h: u16, fps: f64) -> Self {
        Self { w, h, fps, sps: vec![], pps: vec![], data: vec![], sizes: vec![], keys: vec![], langkah: vec![], tahan: 0, warna: [6; 3], audio: None }
    }

    /// Tambahkan satu access unit (Annex B) sebagai satu sampel AVCC.
    pub fn push(&mut self, annexb: &[u8]) {
        let (mut size, mut key) = (0u32, false);
        for n in nals(annexb) {
            if n.is_empty() {
                continue;
            }
            match n[0] & 31 {
                7 => self.sps = n.to_vec(),
                8 => self.pps = n.to_vec(),
                9 => {}
                t => {
                    key |= t == 5;
                    self.data.extend_from_slice(&(n.len() as u32).to_be_bytes());
                    self.data.extend_from_slice(n);
                    size += 4 + n.len() as u32;
                }
            }
        }
        self.sizes.push(size);
        if key {
            self.keys.push(self.sizes.len() as u32);
        }
    }

    /// Baca kembali trek video dari MP4 buatan perender ini. Audio lama dan tahanan frame terakhir, bila ada, dibuang.
    pub fn baca(f: &[u8]) -> Res<Self> {
        let moov = cari(f, &[b"moov"]).ok_or("moov tidak ada: bukan MP4?")?;
        let trek = anak(moov).into_iter().filter(|(j, _)| *j == b"trak").map(|(_, t)| t).find(|t| cari(t, &[b"mdia", b"hdlr"]).is_some_and(|h| &h[8..12] == b"vide")).ok_or("trek video tidak ada")?;
        let tabel = |k: &[u8; 4]| cari(trek, &[b"mdia", b"minf", b"stbl", k]).ok_or_else(|| format!("tabel {} tidak ada", String::from_utf8_lossy(k)));
        let (stts, stss, stsc, stsz, stco) = (tabel(b"stts")?, tabel(b"stss")?, tabel(b"stsc")?, tabel(b"stsz")?, tabel(b"stco")?);
        let avc1 = cari(&tabel(b"stsd")?[8..], &[b"avc1"]).ok_or("video bukan H.264")?;
        let avcc = cari(&avc1[78..], &[b"avcC"]).ok_or("avcC tidak ada")?;
        let ns = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
        let np = u16::from_be_bytes([avcc[9 + ns], avcc[10 + ns]]) as usize;
        let ts = r32(cari(trek, &[b"mdia", b"mdhd"]).ok_or("mdhd tidak ada")?, 12);
        let daftar = |b: &[u8], mulai: usize, n: u32| (0..n as usize).map(|i| r32(b, mulai + 4 * i)).collect::<Vec<_>>();
        let sizes = daftar(stsz, 12, r32(stsz, 8));
        let (mut data, mut s) = (Vec::with_capacity(f.len()), 0);
        for (c, a) in daftar(stco, 8, r32(stco, 4)).into_iter().enumerate() {
            let per = (0..r32(stsc, 4) as usize).rev().find(|e| r32(stsc, 8 + 12 * e) as usize <= c + 1).map_or(0, |e| r32(stsc, 12 + 12 * e) as usize);
            let n = sizes[s..s + per].iter().sum::<u32>() as usize;
            data.extend_from_slice(&f[a as usize..a as usize + n]);
            s += per;
        }
        if s != sizes.len() {
            return Err(format!("{s} dari {} frame terbaca", sizes.len()).into());
        }
        Ok(Self {
            w: u16::from_be_bytes([avc1[24], avc1[25]]),
            h: u16::from_be_bytes([avc1[26], avc1[27]]),
            fps: ts as f64 / r32(stts, 12) as f64,
            sps: avcc[8..8 + ns].to_vec(),
            pps: avcc[11 + ns..11 + ns + np].to_vec(),
            data,
            sizes,
            keys: daftar(stss, 8, r32(stss, 4)),
            langkah: vec![],
            tahan: 0,
            warna: [6; 3],
            audio: None,
        })
    }

    /// Lama gambar dalam detik, belum termasuk tahanan frame terakhir.
    pub fn detik(&self) -> f64 {
        self.waktu(0).iter().map(|w| w.0 as f64 * w.1 as f64).sum::<f64>() / TS as f64
    }

    fn delta(&self) -> u32 {
        (TS as f64 / self.fps).round() as u32
    }

    /// Isi tabel stts: langkah tiap frame, dengan frame terakhir diperpanjang `tahan` frame.
    fn waktu(&self, tahan: u32) -> Vec<(u32, u32)> {
        let mut w = if self.langkah.is_empty() { vec![(self.sizes.len() as u32, self.delta())] } else { self.langkah.clone() };
        if let (true, Some(z)) = (tahan > 0, w.last_mut()) {
            let akhir = (1, z.1 + tahan * self.delta());
            z.0 -= 1;
            w.push(akhir);
            w.retain(|x| x.0 > 0);
        }
        w
    }

    pub fn fps(&self) -> f64 {
        self.fps
    }

    /// Tukar frame mulai `awal` dengan semua frame `p`. Hanya di batas keyframe, dan hanya bila pengaturan enkodernya sama.
    pub fn ganti(&mut self, p: &Self, awal: usize) -> Res<()> {
        let (n, akhir) = (p.sizes.len(), awal + p.sizes.len());
        let kunci = |i: usize| self.keys.contains(&(i as u32 + 1));
        if (self.w, self.h, &self.sps, &self.pps) != (p.w, p.h, &p.sps, &p.pps) {
            return Err("ukuran atau pengaturan enkoder kedua video berbeda".into());
        }
        if !kunci(awal) || akhir > self.sizes.len() || (akhir < self.sizes.len() && !kunci(akhir)) || p.keys.first() != Some(&1) {
            return Err(format!("frame {awal}..{akhir} tidak dimulai dan diakhiri di keyframe").into());
        }
        let byte = |i: usize| self.sizes[..i].iter().sum::<u32>() as usize;
        let (a, z) = (byte(awal), byte(akhir));
        self.data.splice(a..z, p.data.iter().copied());
        self.sizes.splice(awal..akhir, p.sizes.iter().copied());
        self.keys.retain(|&k| (k as usize) <= awal || k as usize > awal + n);
        self.keys.extend(p.keys.iter().map(|k| k + awal as u32));
        self.keys.sort_unstable();
        Ok(())
    }

    /// Gambar kedua berkas identik sampai ke byte-nya?
    pub fn gambar_sama(&self, lain: &Self) -> bool {
        (self.w, self.h, &self.sps, &self.pps, &self.sizes, &self.keys) == (lain.w, lain.h, &lain.sps, &lain.pps, &lain.sizes, &lain.keys) && self.data == lain.data
    }

    pub fn finish(&self) -> Res<Vec<u8>> {
        if self.sps.len() < 4 || self.pps.is_empty() {
            return Err("encoder tidak menghasilkan SPS/PPS".into());
        }
        let waktu = self.waktu(self.tahan);
        if waktu.iter().map(|w| w.0 as usize).sum::<usize>() != self.sizes.len() || waktu.iter().any(|w| w.1 == 0) {
            return Err(format!("tabel waktu tidak cocok dengan {} frame", self.sizes.len()).into());
        }
        let dur = waktu.iter().map(|w| w.0 * w.1).sum::<u32>();

        // tanpa audio: satu chunk; dengan audio: satu detik gambar, satu detik suara, dan seterusnya
        let (mut vc, mut habis, mut tik) = (vec![0u32], vec![0u64], 0u64); // frame tiap chunk dan tik akhir tiap chunk
        for &(c, d) in &waktu {
            for _ in 0..c {
                if self.audio.is_some() && tik >= vc.len() as u64 * TS as u64 {
                    vc.push(0);
                    habis.push(0);
                }
                tik += d as u64;
                *vc.last_mut().unwrap() += 1;
                *habis.last_mut().unwrap() = tik;
            }
        }
        let (mut mdat, mut vo, mut ao, mut ac) = (Vec::with_capacity(self.data.len()), vec![], vec![], vec![]);
        let (mut vs, mut vd, mut sudah, mut ad) = (0, 0, 0, 0);
        for (k, &c) in vc.iter().enumerate() {
            let n = self.sizes[vs..vs + c as usize].iter().sum::<u32>() as usize;
            vo.push(mdat.len() as u32);
            mdat.extend_from_slice(&self.data[vd..vd + n]);
            (vs, vd) = (vs + c as usize, vd + n);
            if let Some(a) = &self.audio {
                let batas = if k + 1 == vc.len() { a.sizes.len() } else { (habis[k] * a.rate as u64).div_ceil(TS as u64 * a.frame as u64).min(a.sizes.len() as u64) as usize };
                if batas > sudah {
                    let n = a.sizes[sudah..batas].iter().sum::<u32>() as usize;
                    ao.push(mdat.len() as u32);
                    ac.push((batas - sudah) as u32);
                    mdat.extend_from_slice(&a.data[ad..ad + n]);
                    (sudah, ad) = (batas, ad + n);
                }
            }
        }

        let ftyp = bx(b"ftyp", &[b"isom", &u32s(&[512]), b"isomiso2avc1mp41"]);
        let avcc = bx(b"avcC", &[&[1, self.sps[1], self.sps[2], self.sps[3], 0xff, 0xe1], &(self.sps.len() as u16).to_be_bytes(), &self.sps, &[1], &(self.pps.len() as u16).to_be_bytes(), &self.pps]);
        let [p, t, k] = self.warna;
        let colr = bx(b"colr", &[b"nclx", &[0, p, 0, t, 0, k, 0]]); // rentang terbatas
        let avc1 = bx(b"avc1", &[&[0; 6], &1u16.to_be_bytes(), &[0; 16], &self.w.to_be_bytes(), &self.h.to_be_bytes(), &u32s(&[0x48_0000, 0x48_0000, 0]), &1u16.to_be_bytes(), &[0; 32], &0x18u16.to_be_bytes(), &0xffffu16.to_be_bytes(), &avcc, &colr]);
        let moov = |awal: u32| {
            let geser = |v: &[u32]| v.iter().map(|o| o + awal).collect::<Vec<_>>();
            let mut isi = trak(Trek { id: 1, dur, media: (TS, dur), bahasa: [0x55, 0xc4], jenis: b"vide", kepala: bx(b"vmhd", &[&u32s(&[1, 0, 0])]), entri: avc1.clone(), waktu: waktu.clone(), keys: Some(&self.keys), sizes: &self.sizes, per_chunk: &vc, offset: geser(&vo), ukuran: (self.w, self.h) });
            let mut akhir = dur;
            if let Some(a) = &self.audio {
                let d = (a.detik() * TS as f64).round() as u32;
                akhir = akhir.max(d);
                // bahasa 'ind': tiga huruf masing-masing 5 bit
                isi.extend(trak(Trek { id: 2, dur: d, media: (a.rate, a.sizes.len() as u32 * a.frame), bahasa: [0x25, 0xc4], jenis: b"soun", kepala: bx(b"smhd", &[&u32s(&[0, 0])]), entri: a.entri(), waktu: vec![(a.sizes.len() as u32, a.frame)], keys: None, sizes: &a.sizes, per_chunk: &ac, offset: geser(&ao), ukuran: (0, 0) }));
            }
            let mvhd = bx(b"mvhd", &[&u32s(&[0, 0, 0, TS, akhir, 0x10000]), &[1, 0], &[0; 10], &ident(), &[0; 24], &u32s(&[if self.audio.is_some() { 3 } else { 2 }])]);
            bx(b"moov", &[&mvhd, &isi])
        };
        let awal = (ftyp.len() + moov(0).len() + 8) as u32;
        Ok([ftyp, moov(awal), bx(b"mdat", &[&mdat])].concat())
    }
}
