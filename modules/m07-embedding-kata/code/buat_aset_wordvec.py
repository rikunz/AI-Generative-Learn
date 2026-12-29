"""Pembuat aset wordvec-en dan wordvec-id (resep R07-v1).  [dijalankan]

Ini skrip pemelihara, bukan latihan pembaca. Ia menghasilkan dua aset yang dipakai lab M07:
  assets/models/wordvec-en.js     subset 6.000 kata GloVe 6B 300d (PDDL)
  assets/models/sa/wordvec-id.js  subset 6.000 kata fastText cc.id.300 (CC BY-SA 3.0, ikut share-alike)

Langkah resep R07-v1 (research/R07-embedding-kata.md §7.0):
  1. unduh SEBAGIAN berkas resmi dengan HTTP Range, ambil 100.000 baris pertama (berkas sudah urut frekuensi);
  2. kata kurasi per kategori + 10 tetangga untuk kata polisemi/profesi/keluarga + kata tersering → 6.000 kata;
  3. PCA 300 → 100 dimensi (tanda: entri |terbesar| tiap komponen positif);
  4. kuantisasi int8 simetris per vektor: s = max|z|/127, q = round(z/s);
  5. proyeksi 2D praterhitung untuk lab-proyeksi (t-SNE perplexity 5/30/50, UMAP);
  6. kemas sebagai skrip klasik VAI.assets['wordvec-xx'] + NOTICE.

Pemakaian (dari root kursus; dua tahap agar tiap proses < 3 menit):
  python modules/m07-embedding-kata/code/buat_aset_wordvec.py --lang en --cache .work/scratch/build-M07/dl --tahap unduh
  python modules/m07-embedding-kata/code/buat_aset_wordvec.py --lang en --cache .work/scratch/build-M07/dl --tahap bangun
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import struct
import sys
import time
import urllib.request
import zlib

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
URL = {
    "en": "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",  # tautan utama README stanfordnlp/GloVe
    "id": "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.id.300.vec.gz",
}
POOL, CLOSURE_POOL, N_SUBSET, D_OUT = 100_000, 50_000, 6_000, 100

# ---------------- kategori kurasi (sidecar R07: asset_recipe_en/id.categories) ----------------
CATS = {
    "en": {
        "negara": "indonesia malaysia singapore thailand vietnam philippines japan china india korea australia france germany italy spain portugal england britain russia canada brazil mexico egypt turkey greece netherlands sweden norway poland argentina iran iraq pakistan nigeria kenya",
        "ibukota": "jakarta bangkok hanoi manila tokyo beijing delhi seoul canberra paris berlin rome madrid lisbon london moscow ottawa brasilia cairo ankara athens amsterdam stockholm oslo warsaw tehran baghdad islamabad nairobi",
        "hewan": "cat dog horse cow pig sheep goat chicken duck rabbit mouse rat lion tiger elephant monkey bear wolf fox deer snake frog fish shark whale dolphin bird eagle owl parrot",
        "makanan": "rice bread noodles soup cheese butter meat beef pork egg apple banana mango grape potato tomato onion garlic sugar salt coffee tea milk cake chocolate pizza pasta sushi",
        "warna": "red blue green yellow black white purple pink orange brown gray grey gold silver",
        "angka": "one two three four five six seven eight nine ten hundred thousand million billion",
        "bulan": "january february march april may june july august september october november december",
        "hari": "monday tuesday wednesday thursday friday saturday sunday",
        "keluarga_gender": "father mother son daughter brother sister uncle aunt husband wife grandfather grandmother nephew niece boy girl man woman king queen prince princess he she his her him himself herself male female mr mrs men women boys girls",
        "profesi": "doctor nurse teacher engineer programmer scientist lawyer judge pilot soldier farmer chef cook secretary receptionist librarian hairdresser nanny housekeeper homemaker carpenter plumber mechanic electrician architect surgeon dentist pharmacist accountant banker manager president professor student singer dancer actor actress writer poet artist painter photographer journalist firefighter policeman detective captain sailor driver waiter waitress maid janitor clerk cashier designer economist philosopher mathematician physicist chemist biologist boss stylist dietitian bookkeeper",
        "olahraga": "football soccer basketball tennis golf baseball cricket hockey volleyball badminton boxing swimming cycling rugby",
        "kendaraan": "car bus train truck bicycle motorcycle boat ship airplane plane helicopter taxi subway tram",
        "tubuh": "head hand foot eye ear nose mouth arm leg heart finger hair face knee shoulder tooth",
        "emosi": "happy sad angry afraid love hate fear joy anger sorrow proud jealous surprised calm anxious",
        "kata_kerja": "walk walked walking swim swam swimming run ran running go went going see saw seeing eat ate eating write wrote writing read reading sing sang singing fly flew flying",
        "perbandingan": "big bigger biggest small smaller smallest good better best bad worse worst fast faster fastest slow slower slowest tall taller tallest short shorter shortest hot cold warm cool high low long",
        "teknologi": "computer software internet phone keyboard screen laptop google microsoft windows linux java python database algorithm network",
        "polisemi": "bank river money mouse apple java bat spring plant bass crane match bark rock mercury jaguar amazon seal date fair light current bow",
        "geografi_id": "sumatra bali borneo sulawesi yogyakarta surabaya bandung kalimantan papua",
    },
    "id": {
        "negara": "Indonesia Malaysia Singapura Thailand Vietnam Filipina Jepang Tiongkok China India Korea Australia Prancis Perancis Jerman Italia Spanyol Inggris Rusia Kanada Brasil Meksiko Mesir Turki Yunani Belanda Arab Amerika",
        "ibukota": "Jakarta Kuala Lumpur Bangkok Hanoi Manila Tokyo Beijing Seoul Canberra Paris Berlin Roma Madrid London Moskow Ottawa Kairo Ankara Athena Amsterdam Riyadh Washington",
        "kota_id": "Bandung Surabaya Medan Semarang Yogyakarta Makassar Palembang Denpasar Malang Solo Bogor Padang Manado Pontianak Balikpapan Aceh Bali Lombok Papua",
        "hewan": "kucing anjing kuda sapi kambing ayam bebek kelinci tikus singa harimau gajah monyet beruang serigala rusa ular katak ikan hiu paus burung elang kerbau babi buaya semut nyamuk lebah",
        "makanan": "nasi roti mie bakso sate rendang soto tempe tahu sambal gulai martabak kopi teh susu gula garam telur daging sayur buah pisang mangga jeruk apel durian rambutan salak nanas kue keju cokelat",
        "warna": "merah biru hijau kuning hitam putih ungu abu-abu oranye jingga emas perak",
        "angka": "satu dua tiga empat lima enam tujuh delapan sembilan sepuluh seratus seribu juta miliar",
        "bulan": "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember",
        "hari": "Senin Selasa Rabu Kamis Jumat Sabtu Minggu",
        "keluarga_gender": "ayah ibu bapak anak kakak adik paman bibi kakek nenek suami istri putra putri pria wanita laki-laki perempuan raja ratu pangeran cowok cewek dia ia",
        "profesi": "dokter perawat guru dosen insinyur programmer ilmuwan pengacara hakim pilot pramugari tentara polisi petani nelayan koki sekretaris resepsionis pustakawan pembantu montir arsitek bidan apoteker akuntan bankir manajer direktur presiden profesor mahasiswa penyanyi penari aktor aktris penulis wartawan sopir satpam pelayan kasir desainer pedagang buruh karyawan pengusaha atlet penjahit tukang",
        "tubuh": "kepala tangan kaki mata telinga hidung mulut lengan jantung jari rambut wajah lutut bahu gigi perut",
        "emosi": "senang sedih marah takut cinta benci bahagia kecewa bangga cemas gembira malu",
        "kendaraan": "mobil bus kereta truk sepeda motor perahu kapal pesawat helikopter taksi ojek angkot becak",
        "imbuhan": "baca membaca dibaca pembaca bacaan tulis menulis ditulis penulis tulisan makan memakan dimakan makanan minum meminum diminum minuman ajar belajar mengajar pelajar pengajar pelajaran main bermain pemain permainan jual menjual dijual penjual penjualan beli membeli dibeli pembeli pembelian kerja bekerja pekerja pekerjaan lari berlari pelari besar terbesar kecil terkecil tinggi tertinggi",
        "polisemi": "bisa tahu bulan kali bunga genting rapat jarak salak beruang apel buku pacar seri tanggal hak paku bandar minggu mata kaki jam pukul kabur teras mental bang",
    },
}
EXTRA = {
    "en": "kuala lumpur dollar dollars yen euro pound rupee rupiah walks swims flies mice cars child children foot feet tokyo good better bad worse slower fastest einstein picasso scientist painter computer programmer homemaker nurse doctor surgeon brilliant genius beautiful gorgeous executive management professional corporation salary office business career home parents children family cousins marriage wedding relatives john paul mike kevin steve greg jeff bill amy joan lisa sarah diana kate ann donna sushi japan germany bratwurst water air road boat",
    "id": "rupiah yen dolar euro ringgit baht",
}
PROJ_CATS = ["negara", "ibukota", "hewan", "makanan", "warna", "angka", "bulan", "profesi", "kendaraan", "tubuh", "emosi"]
# langkah 8 resep: token merek judi/iklan dibuang dari pengisi dan penutupan tetangga (kata "judi" sendiri sah)
SPAM_ID = re.compile(r"^(bandarq|bandarqq|dominoqq|sbobet|togel|maxbet|ibcbet|pkv|sakong)$")


# ---------------- unduh sebagian ----------------
def http_range(url: str, a: int, b: int, tries: int = 5) -> bytes:
    """Byte a..b (inklusif) dengan HTTP Range; ulangi bila koneksi terputus."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "kursus-genai/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != b - a + 1:
                raise IOError(f"panjang {len(data)} != {b - a + 1}")
            return data
        except Exception as e:  # noqa: BLE001
            print(f"  ulang {k + 1}: {e}", flush=True)
            time.sleep(2 + 3 * k)
    raise RuntimeError("unduhan gagal: " + url)


def http_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "kursus-genai/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[-1])


def unduh_glove_head(cache: str, nbytes: int = 101_000_000) -> bytes:
    """Ambil awal entri glove.6B.300d.txt dari zip resmi tanpa mengunduh 862 MB: baca central directory dulu."""
    url = URL["en"]
    total = http_size(url)
    tail = http_range(url, total - 65_558, total - 1)
    e = tail.rfind(b"PK\x05\x06")                       # end of central directory
    cd_size, cd_off = struct.unpack("<II", tail[e + 12:e + 20])
    cd = http_range(url, cd_off, cd_off + cd_size - 1)
    p, entry = 0, None
    while cd[p:p + 4] == b"PK\x01\x02":
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, xlen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        (lho,) = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode()
        if name == "glove.6B.300d.txt":
            entry = dict(name=name, compressed=csize, uncompressed=usize, local_header=lho)
        p += 46 + nlen + xlen + clen
    if entry is None:
        raise RuntimeError("entri glove.6B.300d.txt tidak ditemukan")
    lh = http_range(url, entry["local_header"], entry["local_header"] + 29)
    nlen, xlen = struct.unpack("<HH", lh[26:30])
    start = entry["local_header"] + 30 + nlen + xlen
    print(f"zip {total:,} byte; entri {entry}; data mulai {start:,}", flush=True)
    out, chunk = bytearray(), 10_000_000
    for a in range(start, start + nbytes, chunk):
        out += http_range(url, a, min(a + chunk, start + nbytes) - 1)
        print(f"  {len(out) / 1e6:.0f} MB", flush=True)
    json.dump(dict(url=url, zip_bytes=total, entry=entry, data_start=start, fetched=nbytes, tanggal=dt.date.today().isoformat()),
              open(os.path.join(cache, "en_sumber.json"), "w"), indent=1)
    return zlib.decompressobj(-15).decompress(bytes(out))       # deflate mentah; baris terakhir terpotong


def unduh_ccid_head(cache: str, nbytes: int = 70_000_000) -> bytes:
    url = URL["id"]
    total = http_size(url)
    out, chunk = bytearray(), 10_000_000
    for a in range(0, nbytes, chunk):
        out += http_range(url, a, min(a + chunk, nbytes) - 1)
        print(f"  {len(out) / 1e6:.0f} MB", flush=True)
    json.dump(dict(url=url, gz_bytes=total, fetched=nbytes, tanggal=dt.date.today().isoformat()),
              open(os.path.join(cache, "id_sumber.json"), "w"), indent=1)
    return zlib.decompressobj(31).decompress(bytes(out))        # gzip; baris terakhir terpotong


def parse_lines(txt: bytes, skip_header: bool, dim: int = 300, n: int = POOL):
    lines = txt.split(b"\n")[:-1]                              # buang baris terakhir yang terpotong
    if skip_header:
        print("header:", lines[0][:40], flush=True)
        lines = lines[1:]
    words, rows = [], []
    for ln in lines:
        parts = ln.rstrip(b" \r").split(b" ")
        if len(parts) != dim + 1:                              # baris rusak dilewati (sama dengan riset)
            continue
        words.append(parts[0].decode("utf8", errors="replace"))
        rows.append(np.array(parts[1:], dtype=np.float32))
        if len(words) == n:
            break
    return words, np.vstack(rows)


# ---------------- aljabar kecil ----------------
def unit(X):
    nr = np.linalg.norm(X, axis=1, keepdims=True)
    nr[nr == 0] = 1
    return X / nr


def pca_fit(X, k):
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    sgn = np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])   # entri |terbesar| positif
    Vt = Vt * sgn[:, None]
    return mu, Vt[:k], S ** 2 / (S ** 2).sum()


def quant_int8(Z):
    s = np.abs(Z).max(1, keepdims=True) / 127.0
    s[s == 0] = 1
    q = np.clip(np.round(Z / s), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


def purity2d(Y, labs, k=5):
    D = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :k]
    return float(np.mean([[labs[j] == labs[i] for j in row] for i, row in enumerate(nn)]))


# ---------------- tahap bangun ----------------
def bangun(lang: str, cache: str, out_dir: str):
    t0 = time.time()
    words = json.load(open(os.path.join(cache, f"{lang}_head_words.json"), encoding="utf8"))
    X = np.load(os.path.join(cache, f"{lang}_head.npy"))
    words, X = words[:POOL], X[:POOL]
    idx = {}
    for i, w in enumerate(words):
        idx.setdefault(w, i)
    Ef = unit(X)
    fill_re = re.compile(r"^[a-z]+$") if lang == "en" else re.compile(r"^[a-z]+(-[a-z]+)*$")
    spam = (lambda t: bool(SPAM_ID.match(t))) if lang == "id" else (lambda t: False)

    def best_variant(w):
        if w[:1].isupper() and w in idx:
            return w
        if w.lower() in idx:
            return w.lower()
        cands = [v for v in {w, w.capitalize()} if v in idx]
        return min(cands, key=lambda v: idx[v]) if cands else None

    def ok_tok(t):
        if spam(t):
            return False
        return bool(fill_re.match(t)) or (lang == "id" and t.isalpha() and t[:1].isupper() and t[1:].islower())

    cats = {c: s.split() for c, s in CATS[lang].items()}
    cat_of, cur, groups = {}, [], {c: [] for c in cats}
    for c, L in cats.items():
        for w in L:
            v = best_variant(w)
            if v is None:
                continue
            if v not in cur:
                cur.append(v)
            cat_of.setdefault(v, c)
            if v not in groups[c]:
                groups[c].append(v)
    for w in EXTRA[lang].split():
        v = best_variant(w)
        if v and v not in cur:
            cur.append(v)
    missing = sorted({w for L in cats.values() for w in L if best_variant(w) is None})
    seeds = [best_variant(w) for w in cats["polisemi"]] + [w for w in cur if cat_of.get(w) in ("profesi", "keluarga_gender")]
    closure = []
    for w in seeds:
        if w is None:
            continue
        s = Ef @ Ef[idx[w]]
        s[idx[w]] = -np.inf
        k = 0
        for j in np.argsort(-s)[:80]:
            if j < CLOSURE_POOL and ok_tok(words[j]):
                if words[j] not in cur and words[j] not in closure:
                    closure.append(words[j])
                k += 1
                if k == 10:
                    break
    sub = cur + closure
    seen = set(sub)
    dropped = []
    for w in words:
        if len(sub) >= N_SUBSET:
            break
        if fill_re.match(w) and (len(w) >= 2 or w in ("a", "i")) and w not in seen:
            if spam(w):
                dropped.append(w)
                continue
            sub.append(w)
            seen.add(w)
    sw = sorted(sub, key=lambda w: idx[w])
    sidx = {w: i for i, w in enumerate(sw)}
    Xs = X[[idx[w] for w in sw]]
    mu, V, evr = pca_fit(Xs, D_OUT)
    Z = (Xs - mu) @ V.T
    q, s = quant_int8(Z)
    Ea = unit(q.astype(np.float32) * s)
    print(f"[{lang}] kurasi {len(cur)}, penutupan {len(closure)}, total {len(sw)}, peringkat maks {max(idx[w] for w in sw)}, "
          f"hilang {missing}, spam dibuang {dropped}", flush=True)
    print(f"[{lang}] EVR PC1-3 {np.round(evr[:3], 4).tolist()}, 3D {evr[:3].sum():.4f}, 100D {evr[:D_OUT].sum():.4f}", flush=True)

    # ---- proyeksi praterhitung untuk lab-proyeksi ----
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE, trustworthiness
    pw = [w for w in sw if cat_of.get(w) in PROJ_CATS]
    labs = [cat_of[w] for w in pw]
    P = Ea[[sidx[w] for w in pw]]
    metrics, coords = {}, {}
    Yp = PCA(2).fit_transform(P)
    metrics["pca"] = dict(trust=round(float(trustworthiness(P, Yp, n_neighbors=10)), 4), purity5=round(purity2d(Yp, labs), 4))
    for perp in (5, 30, 50):
        t = time.time()
        Y = TSNE(2, perplexity=perp, init="pca", random_state=0, metric="cosine").fit_transform(P)
        metrics[f"tsne{perp}"] = dict(trust=round(float(trustworthiness(P, Y, n_neighbors=10)), 4), purity5=round(purity2d(Y, labs), 4), detik=round(time.time() - t, 1))
        coords[f"tsne{perp}"] = Y
    t = time.time()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import umap                                            # impor pertama mengompilasi numba (±2,5 menit sekali saja)
        print(f"[{lang}] import umap {time.time() - t:.1f} s", flush=True)
        t = time.time()
        Y = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0, compatibility_layout=True).fit_transform(P)
    metrics["umap"] = dict(trust=round(float(trustworthiness(P, Y, n_neighbors=10)), 4), purity5=round(purity2d(Y, labs), 4), detik=round(time.time() - t, 1))
    coords["umap"] = Y
    print(f"[{lang}] proyeksi {len(pw)} kata: {metrics}", flush=True)

    # ---- kemas ----
    src = json.load(open(os.path.join(cache, f"{lang}_sumber.json")))
    today = src["tanggal"]
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    rnd = lambda Y: [round(float(v), 3) for v in Y.ravel()]
    if lang == "en":
        meta = dict(sumber="GloVe 6B 300d (Wikipedia 2014 + Gigaword 5; Pennington, Socher & Manning 2014)", url=src["url"],
                    berkas="glove.6B.zip → glove.6B.300d.txt (entri zip, dibaca sebagian dengan HTTP Range)",
                    lisensi="PDDL v1.0 (Open Data Commons Public Domain Dedication and License)", lisensi_url="https://opendatacommons.org/licenses/pddl/1-0/",
                    atribusi="Subset 6.000 kata dari GloVe 6B 300d (Pennington, Socher & Manning, 2014), PDDL v1.0; direduksi PCA ke 100 dimensi dan dikuantisasi int8 untuk kursus ini.")
    else:
        meta = dict(sumber="fastText cc.id.300 (Common Crawl + Wikipedia; Grave, Bojanowski, Gupta, Joulin & Mikolov 2018)", url=src["url"],
                    berkas="cc.id.300.vec.gz (70 MB pertama, dibaca dengan HTTP Range)",
                    lisensi="CC BY-SA 3.0 (Creative Commons Attribution-ShareAlike 3.0 Unported)", lisensi_url="https://creativecommons.org/licenses/by-sa/3.0/",
                    atribusi="Turunan dari vektor fastText cc.id.300 (Grave, Bojanowski, Gupta, Joulin & Mikolov, 2018), CC BY-SA 3.0. Diubah: subset 6.000 kata, PCA 100 dimensi, kuantisasi int8. Aset ini dirilis di bawah CC BY-SA 3.0.")
    meta.update(tanggal_unduh=today, resep="R07-v1", pembuat="modules/m07-embedding-kata/code/buat_aset_wordvec.py",
                library=f"numpy {np.__version__}, scikit-learn {__import__('sklearn').__version__}, umap-learn {__import__('umap').__version__}",
                pool=POOL, n=len(sw), d=D_OUT, n_kurasi=len(cur), n_penutupan=len(closure), peringkat_maks=int(max(idx[w] for w in sw)),
                evr3=round(float(evr[:3].sum()), 4), evr100=round(float(evr[:D_OUT].sum()), 4), spam_dibuang=dropped)
    asset = dict(format="vec-int8-v1", n=len(sw), d=D_OUT, scaleDiv=1, words="\n".join(sw), q=b64(q), scale=b64(s.ravel()),
                 cat={c: [sidx[w] for w in L if w in sidx] for c, L in groups.items()},
                 rank=[int(idx[w]) for w in sw], evr=[round(float(e), 6) for e in evr[:D_OUT]],
                 proj=dict(idx=[sidx[w] for w in pw], cats=PROJ_CATS, metrics=metrics, **{k: rnd(v) for k, v in coords.items()}),
                 meta=meta)
    aid = f"wordvec-{lang}"
    head = (f"/* {aid} — {meta['sumber']}. {meta['atribusi']}\n   Lisensi: {meta['lisensi']} <{meta['lisensi_url']}>. "
            f"Dibuat {today} oleh {meta['pembuat']} (resep R07-v1). Rincian: {aid}.NOTICE.md. Baca: VEC.unpack(VAI.assets['{aid}']). */\n")
    js = head + "(function () { var V = (window.VAI = window.VAI || {}); V.assets = V.assets || {};\nV.assets['" + aid + "'] = " + \
        json.dumps(asset, ensure_ascii=False, separators=(",", ":")) + ";\n})();\n"
    path = os.path.join(out_dir, ("sa/" if lang == "id" else "") + aid + ".js")
    open(path, "w", encoding="utf8", newline="\n").write(js)
    tv = ["king", "queen", "jakarta", "frog", "nurse"] if lang == "en" else ["raja", "ratu", "Jakarta", "kucing", "perawat"]
    test = {w: dict(rank_in_file=idx[w], subset_index=sidx[w], pca3=[round(float(x), 4) for x in Z[sidx[w], :3]],
                    scale=float(s[sidx[w], 0]), q_first8=q[sidx[w], :8].tolist()) for w in tv if w in sidx}
    json.dump(dict(meta=meta, test_vectors=test, metrics=metrics, proj_words=pw), open(os.path.join(cache, f"{lang}_laporan.json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=1)
    print(f"[{lang}] uji: {json.dumps(test, ensure_ascii=False)}", flush=True)
    print(f"[{lang}] tulis {os.path.relpath(path, ROOT)} ({os.path.getsize(path):,} byte) dalam {time.time() - t0:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "id"], required=True)
    ap.add_argument("--cache", required=True, help="folder unduhan sementara (mis. .work/scratch/build-M07/dl)")
    ap.add_argument("--tahap", choices=["unduh", "bangun"], required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "models"))
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    if a.tahap == "unduh":
        t0 = time.time()
        txt = unduh_glove_head(a.cache) if a.lang == "en" else unduh_ccid_head(a.cache)
        words, X = parse_lines(txt, skip_header=(a.lang == "id"))
        np.save(os.path.join(a.cache, f"{a.lang}_head.npy"), X)
        json.dump(words, open(os.path.join(a.cache, f"{a.lang}_head_words.json"), "w", encoding="utf8"), ensure_ascii=False)
        print(f"[{a.lang}] {len(words):,} baris, {X.shape}, kata terakhir {words[-1]!r}, {time.time() - t0:.1f} s")
    else:
        bangun(a.lang, a.cache, a.out)


if __name__ == "__main__":
    sys.exit(main())
