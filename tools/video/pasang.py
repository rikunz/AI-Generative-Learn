"""Pasang video format detail (hasil buat_video.py) ke kursus: berkasnya, halaman modul, dan pages/sumber-belajar.html. Aman diulang.

  python -X utf8 tools/video/pasang.py <id> [...]          dari .work/colab/aigen-<id>.zip (MP4, sampul, dialog.js, potret)
  python -X utf8 tools/video/pasang.py --periksa <id> ...  hanya memeriksa ZIP dan letaknya, tanpa menulis

Letak di modul dibaca dari `halaman` di videos/src/<id>/naskah.json; <figure>-nya mendapat id "video-<nama>".
Keterangannya mengikuti format tools/colab/halaman.py, jadi durasi dan label suaranya ikut diperbarui skrip itu.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

A = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A / "tools" / "colab"))
from halaman import info  # (durasi, ada suara) dari kotak moov

SUARA = "Suara narator dibuat dengan AI (VoxCPM2)."
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
baca = lambda p: p.read_bytes().decode("utf-8")
tulis = lambda p, s: p.write_bytes(s.encode("utf-8"))


def naskah(v):
    return json.loads(baca(A / "videos/src" / v / "naskah.json"))


def buka(v, tulis_berkas):
    """Isi ZIP -> tempatnya. Kembalikan durasi MP4 (detik)."""
    z = zipfile.ZipFile(A / f".work/colab/aigen-{v}.zip")
    assert z.testzip() is None, f"{v}: ZIP rusak"
    N = naskah(v)
    kalimat = [re.sub(r"(\s*\[[^\]]*\])+$", "", k.removeprefix("narator: ")) for a in N["adegan"] for k in a["kalimat"]]
    D = json.loads(z.read(f"{v}.dialog.js").decode("utf-8").split("window.DIALOG = ")[1].rstrip().rstrip(";"))
    assert [q["teks"] for q in D["kalimat"]] == kalimat, f"{v}: kalimat di video tidak sama dengan naskah.json yang sekarang"
    tujuan = {f"{v}.mp4": A / f"videos/{v}.mp4", f"{v}.jpg": A / f"videos/poster/{v}.jpg", f"{v}.dialog.js": A / f"videos/src/{v}/dialog.js", f"{v}.potret.jpg": A / f".work/qa/video/colab/{v}.potret.jpg"}
    assert set(z.namelist()) == set(tujuan), f"{v}: isi ZIP tidak dikenal: {z.namelist()}"
    sementara = A / f".work/scratch/video-{v}.mp4"
    sementara.parent.mkdir(parents=True, exist_ok=True)
    sementara.write_bytes(z.read(f"{v}.mp4"))
    d, suara = info(sementara)
    sementara.unlink()
    assert suara and abs(d - D["durasi"]) < 0.15, f"{v}: durasi {d:.2f} s, dialog {D['durasi']} s, suara {suara}"
    if tulis_berkas:
        for n, p in tujuan.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(n))
    return d


def di_modul(v, d, tulis_berkas):
    N = naskah(v)
    for h in N["halaman"]:
        p = A / "modules" / h["modul"] / "index.html"
        s = baca(p)
        if f"videos/{v}.mp4" in s:
            print(f"  {h['modul']}: sudah ada")
            continue
        assert s.count(h["setelah"]) == 1, f"{v}: {h['setelah']!r} muncul {s.count(h['setelah'])} kali di {h['modul']}"
        nl = "\r\n" if "\r\n" in s else "\n"
        b = [f'  <figure class="fig" id="video-{v[2:]}">',
             f'    <video controls preload="none" playsinline poster="../../videos/poster/{v}.jpg" src="../../videos/{v}.mp4" aria-label="Video: {esc(N["judul"])}"></video>',
             f'    <figcaption><b>Video {round(d)} detik, bernarasi.</b> {h["teks"]} {SUARA}</figcaption>', "  </figure>"]
        if tulis_berkas:
            tulis(p, s.replace(h["setelah"], h["setelah"] + nl + nl.join(b)))
        print(f"  {h['modul']}: disematkan sesudah {h['setelah']}")


def di_sumber(v, d, tulis_berkas):
    """Satu kartu di pages/sumber-belajar.html, sesudah video terakhir modul yang sama atau modul sebelumnya."""
    p, N = A / "pages/sumber-belajar.html", naskah(v)
    s = baca(p)
    if f"videos/{v}.mp4" in s:
        print("  sumber-belajar: sudah ada")
        return
    mod = N["halaman"][0]["modul"]
    nl = "\r\n" if "\r\n" in s else "\n"
    kartu = [m for m in re.finditer(r'[ \t]*<figure class="fig" style="margin:0"><video[^>]*src="\.\./videos/v-[\w-]+\.mp4".*?</figure>\r?\n', s, re.S)]
    assert kartu, "daftar video di sumber-belajar.html tidak ketemu"
    nomor = lambda m: int(re.search(r"· M(\d\d) ·", m[0])[1])
    muka = [m for m in kartu if nomor(m) <= int(mod[1:3])]
    di = muka[-1].end() if muka else kartu[0].start()
    baru = (f'      <figure class="fig" style="margin:0"><video controls preload="none" playsinline poster="../videos/poster/{v}.jpg" src="../videos/{v}.mp4" aria-label="Video: {esc(N["judul"])}"></video>'
            f'<figcaption><b>{esc(N["judul"])}</b> · {mod[:3].upper()} · {round(d)} detik. <a href="../modules/{mod}/index.html#video-{v[2:]}">Buka bagian modulnya →</a></figcaption></figure>{nl}')
    if tulis_berkas:
        tulis(p, s[:di] + baru + s[di:])
    print("  sumber-belajar: ditambahkan")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if not a:
        sys.exit(__doc__)
    ya = "--periksa" not in sys.argv
    for v in a:
        d = buka(v, ya)
        print(f"{v}: {d:.1f} detik")
        di_modul(v, d, ya)
        di_sumber(v, d, ya)
