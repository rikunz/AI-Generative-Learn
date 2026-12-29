"""gambar_lab.py — tujuh gambar sintetis 512 x 512 buatan sendiri (bebas hak cipta) untuk semua lab M34.

Koordinat dan warna persis seperti riset R34 §7, sehingga gambar yang dilihat model sama dengan gambar di halaman.
Dipakai oleh kontrastif_cpu.py, vlm_cpu.py, dan buat_aset.py.
"""
from PIL import Image, ImageDraw, ImageFont

NAMA = ["lingkaran_merah", "kotak_biru", "segitiga_hijau", "rumah_matahari", "tujuh_titik", "teks_halo", "grafik_batang"]

# warna objek rumah_matahari, dipakai untuk menamai wilayah tiap sel 64 x 64 px
WILAYAH = {
    "langit": (150, 200, 255),
    "rumput": (60, 170, 60),
    "dinding": (160, 100, 50),
    "atap": (200, 40, 40),
    "pintu": (90, 50, 20),
    "matahari": (250, 210, 0),
}
TITIK = [(90, 100), (250, 80), (400, 130), (150, 260), (330, 250), (100, 410), (380, 400)]


def _kanvas(latar=(255, 255, 255)):
    im = Image.new("RGB", (512, 512), latar)
    return im, ImageDraw.Draw(im)


def buat_gambar():
    """Kembalikan dict nama -> PIL.Image (RGB, 512 x 512)."""
    g = {}
    im, d = _kanvas(); d.ellipse((106, 106, 406, 406), fill=(220, 30, 30)); g["lingkaran_merah"] = im
    im, d = _kanvas(); d.rectangle((116, 116, 396, 396), fill=(30, 60, 220)); g["kotak_biru"] = im
    im, d = _kanvas(); d.polygon([(256, 80), (76, 420), (436, 420)], fill=(30, 160, 60)); g["segitiga_hijau"] = im
    im, d = _kanvas(WILAYAH["langit"])
    d.rectangle((0, 400, 511, 511), fill=WILAYAH["rumput"])
    d.rectangle((150, 250, 330, 400), fill=WILAYAH["dinding"])
    d.polygon([(130, 250), (240, 150), (350, 250)], fill=WILAYAH["atap"])
    d.rectangle((215, 320, 265, 400), fill=WILAYAH["pintu"])
    d.ellipse((380, 40, 480, 140), fill=WILAYAH["matahari"])
    g["rumah_matahari"] = im
    im, d = _kanvas(); d.text((40, 200), "HALO 2026", fill=(0, 0, 0), font=ImageFont.load_default(size=88)); g["teks_halo"] = im
    im, d = _kanvas()
    for (x, y) in TITIK:
        d.ellipse((x - 35, y - 35, x + 35, y + 35), fill=(30, 60, 220))
    g["tujuh_titik"] = im
    im, d = _kanvas(); f = ImageFont.load_default(size=40)
    d.line((60, 450, 480, 450), fill=(0, 0, 0), width=3); d.line((60, 450, 60, 40), fill=(0, 0, 0), width=3)
    for i, (lab, v) in enumerate([("A", 3), ("B", 7), ("C", 5), ("D", 2)]):
        x0, h = 90 + i * 100, v * 50
        d.rectangle((x0, 450 - h, x0 + 60, 450), fill=(240, 140, 0)); d.text((x0 + 18, 460), lab, fill=(0, 0, 0), font=f)
        d.text((x0 + 18, 450 - h - 45), str(v), fill=(0, 0, 0), font=f)
    g["grafik_batang"] = im
    return {k: g[k] for k in NAMA}


def komposisi_sel(im, sel=64):
    """Untuk rumah_matahari: persentase piksel tiap wilayah di setiap sel sel x sel (baris-mayor, 8 x 8 = 64 sel)."""
    px = im.load()
    keluar = []
    for r in range(512 // sel):
        for c in range(512 // sel):
            hit = {k: 0 for k in WILAYAH}
            for y in range(r * sel, (r + 1) * sel):
                for x in range(c * sel, (c + 1) * sel):
                    p = px[x, y]
                    for k, v in WILAYAH.items():
                        if p == v:
                            hit[k] += 1
                            break
            keluar.append([round(100 * hit[k] / (sel * sel)) for k in WILAYAH])
    return list(WILAYAH), keluar


def folder_keluaran():
    """Folder keluaran antara (JSON + PNG). Default di scratch proyek (.work/scratch/build-M34/keluaran) agar folder modul
    tetap ringan; bila .work tidak ada (salinan di luar proyek), pakai code/keluaran. Bisa diatur dengan env M34_KELUARAN."""
    import os
    if os.environ.get("M34_KELUARAN"):
        return os.environ["M34_KELUARAN"]
    akar = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    if os.path.isdir(os.path.join(akar, ".work")):
        return os.path.join(akar, ".work", "scratch", "build-M34", "keluaran")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "keluaran")
