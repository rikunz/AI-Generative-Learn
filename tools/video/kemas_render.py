"""Kemas yang dibutuhkan Colab untuk menyuarakan dan merender video menjadi satu ZIP. Nama video boleh disebut; tanpa nama = semua.

  python kemas_render.py [video ...]             -> .work/colab/aigen-render.zip: bahan render saja; ekstrak ke /content/v/aigen/
  python kemas_render.py --lengkap [video ...]   -> .work/colab/aigen-lengkap.zip: bahan render (folder aigen/), suara narator yang
                                                    sudah ada di laptop (aigen-suara/), dan aigen-suara.txt dari "suara.py daftar";
                                                    ekstrak ke /content/v/. Pakai ini untuk video baru dan bila runtime mati.
                                                    Nama ZIP lain boleh disebut: --lengkap v-snr aigen-snr.zip
  python kemas_render.py --tambal [zip asal]     -> .work/colab/sel-tambal.py: sel Colab kecil yang mengubah isi ZIP itu menjadi berkas
                                                    yang sekarang, supaya perubahan kecil tidak perlu dikirim ulang seluruhnya

Isinya: alat (suara.py, buat_video.py, panggung.mjs), narasi.json, videos/src/papan/, lalu tiap video: naskah.json, index.html, skrip yang
dirujuknya, dan WAV contoh suaranya. dialog.js dan contoh.js tidak ikut: buat_video.py siap membuatnya dari suara yang sebenarnya.
"""
import base64
import difflib
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

A = Path(__file__).resolve().parents[2]
TUJUAN, SUARA = A / ".work" / "colab", A / ".work" / "suara-detail"
TETAP = ["videos/narasi.json", "tools/video/suara.py", "tools/video/buat_video.py", "tools/video/panggung.mjs"]
ALAT_SUARA = [f"tools/video/colab/{f}" for f in ("colab.py", "tumpang.py", "pelayan.py", "narasi.py", "narator.flac", "narator.json")]  # hanya di --lengkap
BUATAN = {"dialog.js", "contoh.js"}


def berkas(video=()):
    """{jalur relatif: isi}. Hanya video berformat baru (data-duration="ucap"); empat video lama memakai kit/ sendiri."""
    out, ada = {A / f for f in TETAP} | set((A / "videos/src/papan").glob("*.js")), set()
    for h in sorted((A / "videos/src").glob("*/index.html")):
        v, isi = h.parent.name, h.read_text(encoding="utf-8")
        if 'data-duration="ucap"' not in isi or (video and v not in video):
            continue
        ada.add(v)
        out |= {h, h.parent / "naskah.json"}
        for r in re.findall(r'<script[^>]*\ssrc="([^"]+)"', isi):  # gsap dan katex tidak dimuat panggung.mjs
            if not re.search(r"gsap|katex", r) and Path(r).name not in BUATAN:
                out.add((h.parent / r).resolve())
        for n, c in json.loads((h.parent / "naskah.json").read_text(encoding="utf-8")).get("contoh", {}).items():
            out.add(h.parent / c.get("berkas", f"suara/{n}.wav"))
    if kurang := set(video) - ada:
        sys.exit(f"tidak ada komposisi untuk: {', '.join(sorted(kurang))}")
    if hilang := [str(b.relative_to(A)) for b in out if not b.exists()]:
        sys.exit("berkas belum ada: " + ", ".join(sorted(hilang)))
    return {b.relative_to(A).as_posix(): b.read_bytes() for b in sorted(out)}


def tulis_zip(f, B):
    TUJUAN.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(f, "w") as z:
        for n, d in B.items():
            z.writestr(zipfile.ZipInfo(n, (2026, 12, 28, 0, 0, 0)), d, zipfile.ZIP_DEFLATED, compresslevel=6)
    print(f"{f} · {len(B)} berkas, {sum(n.endswith('.wav') for n in B)} WAV · {f.stat().st_size / 1e6:.2f} MB · SHA-256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


def lengkap(video, zip_="aigen-lengkap.zip"):
    B = {f"aigen/{f}": d for f, d in berkas(video).items()}
    sys.path.insert(0, str(A / "tools" / "video"))
    import suara
    perlu = {f"{q['kunci']}.wav" for v in video for q in suara.kalimat(v)}  # suara yang sudah ada di laptop: cukup milik video yang disebut
    for p in sorted((SUARA / "aigen-suara").glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            if W := [n for n in z.namelist() if n.endswith(".wav") and (not video or Path(n).name in perlu)]:
                B |= {f"aigen-suara/{p.stem}/{Path(n).name}": z.read(n) for n in [*W, *(n for n in z.namelist() if n.endswith(".json"))]}
    B |= {f"aigen/{f}": (A / f).read_bytes() for f in ALAT_SUARA}
    if (d := SUARA / "aigen-suara.txt").exists():
        B["aigen-suara.txt"] = d.read_bytes()
    tulis_zip(TUJUAN / zip_, B)


def ganti(lama, baru):
    """Pasangan (teks lama, teks baru) per kelompok baris; teks lama selalu unik di berkasnya."""
    a, b = lama.splitlines(True), baru.splitlines(True)
    for t, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if t == "equal":
            continue
        while (i == j or lama.count("".join(a[i:j])) != 1) and i > 0:  # perlebar ke atas sampai unik
            i, k = i - 1, k - 1
        assert lama.count("".join(a[i:j])) == 1, "bagian yang berubah tidak unik; kemas ulang ZIP-nya"
        yield "".join(a[i:j]), "".join(b[k:m])


def tambal(asal):
    """Sel yang mengubah isi ZIP 'asal' menjadi berkas yang sekarang: bagian yang berubah saja; berkas baru dan WAV utuh (base64)."""
    with zipfile.ZipFile(asal) as z:
        L = {n.removeprefix("aigen/"): z.read(n) for n in z.namelist() if not n.startswith("aigen-suara")}
    G, utuh, sidik = {}, {}, {}
    for f, d in berkas().items():
        if L.get(f) == d:
            continue
        sidik[f] = hashlib.sha256(d).hexdigest()[:16]
        try:
            assert f in L and not f.endswith(".wav")
            a, b = L[f].decode(), d.decode()
            G[f] = list(ganti(a, b))
            for x, y in G[f]:
                assert a.count(x) == 1
                a = a.replace(x, y)
            assert a == b
        except AssertionError:  # berkas baru, biner, atau perubahannya terlalu tersebar: kirim utuh
            G.pop(f, None)
            utuh[f] = base64.b64encode(d).decode()
    sel = f"""import base64, hashlib
from pathlib import Path
A = Path('/content/v/aigen')
S = lambda f: hashlib.sha256((A / f).read_bytes()).hexdigest()[:16] if (A / f).exists() else ''
H = {sidik!r}
for f, d in {utuh!r}.items():
    (A / f).parent.mkdir(parents=True, exist_ok=True); (A / f).write_bytes(base64.b64decode(d))
for f, G in {G!r}.items():
    if S(f) == H[f]: continue  # sudah terpasang
    s = (A / f).read_bytes().decode()
    for a, b in G:
        assert s.count(a) == 1, (f, a[:60])
        s = s.replace(a, b)
    (A / f).write_bytes(s.encode())
for f, h in H.items(): assert S(f) == h, f
print('tambalan terpasang')
"""
    (TUJUAN / "sel-tambal.py").write_text(sel, encoding="utf-8", newline="\n")
    print(f"{TUJUAN / 'sel-tambal.py'} · {len(sel)} huruf · {len(utuh)} berkas utuh, {sum(map(len, G.values()))} ganti · {', '.join(sidik) or 'tidak ada yang berubah'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    nama = [a for a in sys.argv[1:] if not a.startswith("--") and not a.endswith(".zip")]
    zip_ = next((a for a in sys.argv[1:] if a.endswith(".zip")), "aigen-lengkap.zip")
    if "--tambal" in sys.argv:
        tambal(TUJUAN / zip_)
    elif "--lengkap" in sys.argv:
        lengkap(nama, zip_)
    else:
        tulis_zip(TUJUAN / "aigen-render.zip", berkas(nama))
