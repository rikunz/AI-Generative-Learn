"""Perbarui halaman sesudah suara terpasang: keterangan video di modul dan pages/sumber-belajar.html. Aman diulang.

  python tools/colab/halaman.py            lihat perubahan saja
  python tools/colab/halaman.py --tulis    terapkan
Hanya video yang videos/<id>.mp4-nya sudah punya trek suara yang diubah."""
import json, re, struct, sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[2]
NAMA = dict(hening="Detektif Hening", kobar="Kobar", percik="Percik", ruji="Ruji-12")
LABEL = re.compile(r" (?:[^.<>]*tokoh rekaan; suaranya|Suara narator) dibuat dengan AI \(VoxCPM2\)\.")

LAMA = re.compile(r" dalam (?:75|90) detik(?=[\"<])")       # judul lama tiga video; dengan narasi lamanya berubah


def label(id):
    N = json.loads((AKAR / f"videos/src/{id}/naskah.json").read_text("utf-8"))
    o = {"narator"} if "adegan" in N else {q["oleh"] for q in N["narasi"]} - {"hening"}          # "adegan" = video format detail (tools/video/)
    if o == {"narator"}:
        return " Suara narator dibuat dengan AI (VoxCPM2)."
    return f" {NAMA['hening']} dan {NAMA[o.pop()]} adalah tokoh rekaan; suaranya dibuat dengan AI (VoxCPM2)."


def info(f):
    """(durasi detik, ada suara) dari kotak moov MP4."""
    b = f.read_bytes(); i = 0
    while i + 8 <= len(b):
        n = struct.unpack(">I", b[i:i + 4])[0]
        if b[i + 4:i + 8] == b"moov":
            m = b[i:i + n]; j = m.index(b"mvhd") + 4
            ts, d = struct.unpack(">II", m[j + 12:j + 20])
            return d / ts, b"soun" in m
        i += n
    raise SystemExit(f"{f.name}: moov tidak ada")


def teks(p):
    return p.read_bytes().decode("utf-8")          # akhir baris (LF atau CRLF) dipertahankan


def main():
    tulis, ubah, belum = "--tulis" in sys.argv, 0, []
    for h in sorted(AKAR.glob("modules/*/index.html")):
        s = asal = teks(h)
        for m in re.finditer(r'<video[^>]*src="\.\./\.\./videos/(v-[\w-]+)\.mp4"[^>]*></video>\s*<figcaption>(.*?)</figcaption>', asal, re.S):
            id, ket = m[1], m[2]
            d, suara = info(AKAR / f"videos/{id}.mp4")
            if not suara:
                belum.append(id); continue
            baru = re.sub(r"<b>Video \d+ detik, (?:tanpa suara|bernarasi)\.</b>", f"<b>Video {round(d)} detik, bernarasi.</b>", ket)
            baru = LABEL.sub("", baru).rstrip() + label(id)
            blok = LAMA.sub("", m[0].replace(ket, baru))
            if blok != m[0]:
                s = s.replace(m[0], blok); ubah += 1; print(f"{h.parent.name}: {id} {d:.1f} s")
        if s != asal:
            s = re.sub(r"(<i>[^<]*?) dalam (?:75|90) detik(</i>)", r"\1\2", s)
        if s != asal and tulis:
            h.write_bytes(s.encode("utf-8"))
    p = AKAR / "pages/sumber-belajar.html"; s = asal = teks(p)
    for m in re.finditer(r'videos/(v-[\w-]+)\.mp4"[^>]*></video><figcaption>.*?</figcaption>', asal, re.S):
        d, suara = info(AKAR / f"videos/{m[1]}.mp4")
        baru = LAMA.sub("", re.sub(r"(· M\d\d · )\d+ detik", rf"\g<1>{round(d)} detik", m[0])) if suara else m[0]
        if baru != m[0]:
            s = s.replace(m[0], baru); ubah += 1
    if not belum and "Animasi pendek tanpa suara." in s:
        print("sumber-belajar: kalimat pembuka"); ubah += 1
        s = s.replace("Animasi pendek tanpa suara.", "Animasi pendek dengan narasi Bahasa Indonesia. Suara naratornya dibuat dengan AI.")
    if s != asal and tulis:
        p.write_bytes(s.encode("utf-8"))
    print(("ditulis" if tulis else "akan diubah") + f": {ubah} tempat; belum bersuara: {len(belum)}{' (' + ', '.join(belum) + ')' if belum else ''}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
