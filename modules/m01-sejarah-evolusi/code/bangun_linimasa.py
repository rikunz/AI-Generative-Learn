"""bangun_linimasa.py — memvalidasi sidecar tonggak M01 (tahun, bulan, URL, garis keturunan, silsilah).

[dijalankan] Tidak membuka URL (halaman kursus harus jalan offline); pemeriksaan "URL hidup" dilakukan saat riset.

Pemakaian (dari folder code/):
  python bangun_linimasa.py ../../../research/data/R01-sejarah-evolusi.json
      -> cetak ringkasan + peringatan + galat; keluar 0 bila LOLOS
  python bangun_linimasa.py ../../../research/data/R01-sejarah-evolusi.json --js ../data.js
      -> sesudah validasi, tulis ulang blok data lab di antara penanda DATA-SIDECAR di data.js
"""
import collections, json, re, sys

GARIS_SAH = {'simbolik', 'statistik', 'representasi', 'arsitektur', 'pretraining', 'posttraining', 'agent', 'multimodal', 'efisiensi'}


def validasi(data, tahun_maks=2026):
    err, warn = [], []
    baris = data['tonggak']['baris']
    ids = collections.Counter(r['id'] for r in baris)
    err += [f'id ganda: {i}' for i, n in ids.items() if n > 1]
    for r in baris:
        if not (1900 <= r['tahun'] <= tahun_maks): err.append(f"{r['id']}: tahun {r['tahun']} di luar 1900–{tahun_maks}")
        if r.get('bulan') is not None and not 1 <= r['bulan'] <= 12: err.append(f"{r['id']}: bulan {r['bulan']}")
        if r['garis'] not in GARIS_SAH: err.append(f"{r['id']}: garis '{r['garis']}' tidak dikenal")
        if not re.match(r'^https?://[^\s]+$', r['url']): err.append(f"{r['id']}: URL tidak sah")
        if r['url'].startswith('http://'): warn.append(f"{r['id']}: URL http (bukan https)")
        m = re.search(r'arXiv (\d{4})\.\d{4,5}', r.get('venue', ''))
        if m and int(m.group(1)[:2]) + 2000 < r['tahun'] - 1: warn.append(f"{r['id']}: prefiks arXiv {m.group(1)} jauh sebelum tahun {r['tahun']}")
        for k in ('nama', 'penulis_org', 'gagasan', 'dampak'):
            if not r.get(k): err.append(f"{r['id']}: kolom {k} kosong")
    if not 80 <= len(baris) <= 110: err.append(f'jumlah tonggak {len(baris)} di luar 80–110')
    t = {r['id']: r['tahun'] + ((r['bulan'] or 6.5) - 0.5) / 12 for r in baris}   # tanpa bulan -> tengah tahun
    sil = data['silsilah']['baris']
    for e in sil:
        if e['dari'] not in t or e['ke'] not in t: err.append(f"silsilah {e['dari']}→{e['ke']}: id tidak dikenal"); continue
        if t[e['dari']] > t[e['ke']]: err.append(f"silsilah {e['dari']}→{e['ke']}: mundur waktu")
    if not 40 <= len(sil) <= 60: err.append(f'jumlah silsilah {len(sil)} di luar 40–60')
    ringkas = {'tonggak': len(baris), 'silsilah': len(sil), 'per_garis': dict(collections.Counter(r['garis'] for r in baris)),
               'rentang': [min(r['tahun'] for r in baris), max(r['tahun'] for r in baris)],
               'tanpa_bulan': sum(r.get('bulan') is None for r in baris)}
    return err, warn, ringkas


# ---------------------------------------------------------------- opsi --js: kemas data lab ke data.js
KOLOM_TONGGAK = ['id', 'tahun', 'bulan', 't', 'garis', 'paradigma', 'bagian', 'leluhur', 'nama', 'penulis_org',
                 'venue', 'gagasan', 'dampak', 'url', 'modul', 'verifikasi']
BUKA, TUTUP = '/* <DATA-SIDECAR> */', '/* </DATA-SIDECAR> */'


def blok_js(data):
    d = data
    lab = {
        'tanggal': d['tonggak']['_tanggal'],
        'garis': d['tonggak']['garis_keturunan'],
        'paradigma': d['tonggak']['paradigma'],
        'tonggak': [{k: r.get(k) for k in KOLOM_TONGGAK} for r in d['tonggak']['baris']],
        'silsilah': d['silsilah']['baris'],
        'pipeline': d['pipeline_tujuh_era']['era'],
        'kurva': {'catatan': d['kurva_skala']['catatan'], 'parameter': d['kurva_skala']['parameter'],
                  'token_training': d['kurva_skala']['token_training'], 'konteks': d['kurva_skala']['konteks'],
                  'harga': d['kurva_skala']['harga_per_juta_token']},
        'eliza': {k: d['eliza_aturan'][k] for k in ('refleksi', 'stop_ku', 'stop_mu', 'aturan', 'default', 'vektor_uji')},
        'generator': {k: d['lab_tiga_generator'][k] for k in ('greedy_260k', 'token_prompt', 'top5_setelah_once_upon_a_time',
                                                               'korpus_ngram', 'ngram_next', 'ngram_greedy', 'memori')},
    }
    isi = json.dumps(lab, ensure_ascii=False, separators=(',', ':'))
    return (f"{BUKA}\n/* DIBANGKITKAN oleh code/bangun_linimasa.py --js dari research/data/R01-sejarah-evolusi.json"
            f" ({d['tonggak']['_tanggal']}). Jangan disunting tangan. */\nVAI.registerModule('m01', {{ lab: {isi} }});\n{TUTUP}")


def tulis_js(data, path):
    teks = open(path, encoding='utf-8').read()
    i, j = teks.find(BUKA), teks.find(TUTUP)
    if i < 0 or j < 0:
        raise SystemExit(f'penanda {BUKA} … {TUTUP} tidak ditemukan di {path}')
    baru = teks[:i] + blok_js(data) + teks[j + len(TUTUP):]
    open(path, 'w', encoding='utf-8', newline='\n').write(baru)
    return len(baru.encode('utf-8'))


if __name__ == '__main__':
    data = json.load(open(sys.argv[1], encoding='utf-8'))
    err, warn, ringkas = validasi(data)
    print(json.dumps(ringkas, ensure_ascii=False))
    for w in warn: print('PERINGATAN', w)
    for e in err: print('GALAT', e)
    print('LOLOS' if not err else f'GAGAL ({len(err)} galat)')
    if not err and '--js' in sys.argv:
        out = sys.argv[sys.argv.index('--js') + 1]
        print(f'data.js ditulis ulang: {tulis_js(data, out) / 1024:.1f} kB')
    sys.exit(1 if err else 0)
