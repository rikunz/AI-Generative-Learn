"""patchify.py — patch, penggabungan, dan semua kalkulator token gambar/video modul M34. [dijalankan]

Tanpa torch, selesai < 1 detik. Semua aturan disalin dari kode resmi atau dokumen vendor:
  - Qwen3.5/Qwen4  : smart_resize, transformers 5.27.1 models/qwen2_vl/image_processing_pil_qwen2_vl.py
  - Gemma 4        : get_aspect_ratio_preserving_size, models/gemma4/image_processing_pil_gemma4.py
  - SmolVLM        : resize + resize_for_vision_encoder + split_images, models/idefics3/image_processing_pil_idefics3.py
  - Pixtral        : PixtralProcessor (patch 14 x spatial_merge 2 = 28 diteruskan ke image processor) + token baris
  - Claude / OpenAI / Gemini : dokumen vendor yang dibaca riset R34 pada 24 Des 2026

Pemakaian (dari folder modul):
  python code/patchify.py                       # tabel + semua vektor uji
  python code/patchify.py --w 1920 --h 1080     # satu ukuran, semua skema
  python code/patchify.py --kisi kisi.png       # gambar rumah_matahari dengan kisi patch 16 dan token 64 px (butuh Pillow)
"""
import argparse
import math


def py_round(x):
    """round() Python 3 = pembulatan setengah ke genap (dipakai dokumen Anthropic dan smart_resize Qwen)."""
    return round(x)


# ---------------------------------------------------------------- dasar
def n_patch(H, W, p):
    """Jumlah patch p x p yang muat utuh di gambar H x W."""
    return (H // p) * (W // p)


def n_token(H, W, p, m):
    """Jumlah token sesudah blok m x m patch tetangga digabung menjadi satu token."""
    return (H // (p * m)) * (W // (p * m))


# ---------------------------------------------------------------- Qwen3.5 / Qwen4 (patch 16, gabung 2x2)
def smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=16777216):
    if max(h, w) / min(h, w) > 200:
        raise ValueError("rasio aspek harus < 200 (processor resmi melempar ValueError)")
    hb, wb = py_round(h / factor) * factor, py_round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def qwen_tokens(w, h, p=16, m=2):
    hb, wb = smart_resize(h, w, factor=p * m)
    return (wb, hb), (hb // (p * m)) * (wb // (p * m))


# ---------------------------------------------------------------- Gemma 4 (patch 16, pooling 3x3, anggaran soft token)
def gemma4_resize(h, w, budget=280, p=16, k=3):
    max_patches = budget * k * k
    target_px = max_patches * p * p
    factor = math.sqrt(target_px / (h * w))
    side = k * p                                             # 48 px = satu soft token
    th = int(math.floor(factor * h / side)) * side
    tw = int(math.floor(factor * w / side)) * side
    if th == 0 and tw == 0:
        raise ValueError("resize ke 0 x 0")
    max_side = (max_patches // (k * k)) * side
    if th == 0:
        th, tw = side, min(int(math.floor(w / h)) * side, max_side)
    elif tw == 0:
        tw, th = side, min(int(math.floor(h / w)) * side, max_side)
    if th * tw > target_px:
        raise ValueError("melebihi anggaran patch")
    return th, tw


def gemma4_tokens(w, h, budget=280):
    th, tw = gemma4_resize(h, w, budget)
    return (tw, th), (th // 16) * (tw // 16) // 9


# ---------------------------------------------------------------- SmolVLM-256M (ubin 512 + 1 gambar global, 64 token per ubin)
def smolvlm_tokens(w, h, split=True):
    if not split:
        return (512, 512), 64
    ar = w / h
    if w >= h:                                              # 1) sisi panjang -> 2048 (naik atau turun)
        W, H = 2048, int(2048 / ar)
        H += H % 2
    else:
        H, W = 2048, int(2048 * ar)
        W += W % 2
    H, W = max(H, 1), max(W, 1)
    ar2 = W / H                                             # 2) bulatkan ke atas ke kelipatan 512
    if W >= H:
        W2 = math.ceil(W / 512) * 512
        H2 = math.ceil(int(W2 / ar2) / 512) * 512
    else:
        H2 = math.ceil(H / 512) * 512
        W2 = math.ceil(int(H2 * ar2) / 512) * 512
    if H2 > 512 or W2 > 512:                                # 3) potong ubin + 1 gambar global
        ubin = (H2 // 512) * (W2 // 512) + 1
    else:
        ubin = 1
    return (W2, H2), ubin * 64


# ---------------------------------------------------------------- Pixtral (Mistral Small 3.2 / Large 4): patch 14, gabung 2x2, token baris
def pixtral_tokens(w, h, longest=1540, p=14, m=2):
    ratio = max(h / longest, w / longest)
    if ratio > 1:                                           # hanya diperkecil, tidak pernah diperbesar
        h, w = int(math.floor(h / ratio)), int(math.floor(w / ratio))
    unit = p * m                                            # 28 px: PixtralProcessor memberi patch 14*2 ke image processor
    H2, W2 = ((h - 1) // unit + 1) * unit, ((w - 1) // unit + 1) * unit
    ht, wt = H2 // unit, W2 // unit
    return (W2, H2), ht * wt + ht                           # + 1 token [IMG_BREAK]/[IMG_END] per baris


def clip_tokens(p=32, size=224):
    return (size, size), (size // p) ** 2 + 1               # + token [CLS]


# ---------------------------------------------------------------- API vendor (dokumen resmi, 24 Des 2026)
def claude_tokens_raw(w, h):
    return math.ceil(w / 28) * math.ceil(h / 28)


def claude_resize(w, h, max_edge=1568, max_tokens=1568):
    def fits(a, b):
        return math.ceil(a / 28) * 28 <= max_edge and math.ceil(b / 28) * 28 <= max_edge and claude_tokens_raw(a, b) <= max_tokens
    if fits(w, h):
        return w, h
    if h > w:
        rh, rw = claude_resize(h, w, max_edge, max_tokens)
        return rw, rh
    ar = w / h
    lo, hi = 1, w
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(py_round(mid / ar), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(py_round(lo / ar), 1)


def claude_tokens(w, h, tier="standar"):
    edge, budget = (1568, 1568) if tier == "standar" else (2576, 4784)
    rw, rh = claude_resize(w, h, edge, budget)
    return (rw, rh), claude_tokens_raw(rw, rh)


def openai_tokens(w, h, budget=2500, maxdim=65535, mult=1.2):
    if max(w, h) > maxdim:
        s = maxdim / max(w, h)
        w, h = int(w * s), int(h * s)
    patches = math.ceil(w / 32) * math.ceil(h / 32)
    rw, rh = w, h
    if patches > budget:
        sf = math.sqrt(32 ** 2 * budget / (w * h))
        adj = sf * min(math.floor(w * sf / 32) / (w * sf / 32), math.floor(h * sf / 32) / (h * sf / 32))
        rw, rh = int(w * adj), int(h * adj)
        patches = math.ceil(rw / 32) * math.ceil(rh / 32)
    return (rw, rh), patches, math.ceil(patches * mult)


GEMINI_GAMBAR = {"low": 280, "medium": 560, "high": 1120, "ultra_high": 2240, "default": 1120}
GEMINI_FRAME = {"default": 70, "low": 70, "medium": 70, "high": 280}


def video_tokens(fps, detik, token_per_frame, k_temporal=1):
    return fps * detik * token_per_frame / k_temporal


# ---------------------------------------------------------------- tampilan
UKURAN = [(512, 512), (1024, 768), (1920, 1080), (3840, 2160), (300, 200)]


def semua_skema(w, h):
    return [
        ("CLIP ViT-B/32 (encoder)", clip_tokens(32)[1]),
        ("SmolVLM tanpa ubin", smolvlm_tokens(w, h, False)[1]),
        ("SmolVLM ubin (default)", smolvlm_tokens(w, h, True)[1]),
        ("Qwen3.5 / Qwen4", qwen_tokens(w, h)[1]),
        ("Gemma 4 anggaran 280", gemma4_tokens(w, h, 280)[1]),
        ("Pixtral (Mistral)", pixtral_tokens(w, h)[1]),
        ("Claude tier standar", claude_tokens(w, h, "standar")[1]),
        ("Claude resolusi tinggi", claude_tokens(w, h, "tinggi")[1]),
        ("GPT-6.3 Astra detail high", openai_tokens(w, h)[2]),
        ("Gemini default", GEMINI_GAMBAR["default"]),
    ]


def cek(label, got, exp):
    ok = got == exp
    print(f"  {'OK ' if ok else 'BEDA'} {label}: {got}" + ("" if ok else f" (harap {exp})"))
    return ok


def vektor_uji():
    n = 0
    lolos = 0
    def t(label, got, exp):
        nonlocal n, lolos
        n += 1
        lolos += cek(label, got, exp)
    print("Vektor uji lab-patch-token (R34 §7.1; Pixtral dikoreksi builder):")
    t("manual 512x512 p16 -> patch", n_patch(512, 512, 16), 1024)
    t("manual 512x512 p16 m2 -> token", n_token(512, 512, 16, 2), 256)
    for (w, h, rz, tok) in [(1920, 1080, (1920, 1088), 2040), (300, 200, (320, 224), 70), (200, 200, (256, 256), 64),
                            (3840, 2160, (3840, 2176), 8160), (2000, 1500, (1984, 1504), 2914)]:
        t(f"qwen {w}x{h}", qwen_tokens(w, h), (rz, tok))
    for (b, w, h, tok) in [(280, 512, 512, 256), (280, 1024, 768, 266), (280, 1920, 1080, 264), (280, 300, 200, 260),
                           (1120, 512, 512, 1089), (1120, 1920, 1080, 1100), (70, 512, 512, 64)]:
        t(f"gemma4 anggaran {b} {w}x{h}", gemma4_tokens(w, h, b)[1], tok)
    for (w, h, tok) in [(512, 512, 1088), (1024, 768, 832), (2048, 2048, 1088), (300, 200, 832)]:
        t(f"smolvlm ubin {w}x{h}", smolvlm_tokens(w, h, True)[1], tok)
    t("smolvlm tanpa ubin", smolvlm_tokens(1920, 1080, False)[1], 64)
    for (w, h, rz, tok) in [(512, 512, (532, 532), 380), (1920, 1080, (1540, 868), 1736), (1024, 768, (1036, 784), 1064), (300, 200, (308, 224), 96)]:
        t(f"pixtral {w}x{h}", pixtral_tokens(w, h), (rz, tok))
    t("clip p32", clip_tokens(32)[1], 50)
    t("clip p16 (ViT-B/16)", clip_tokens(16)[1], 197)
    print("Vektor uji lab-anggaran-gambar (R34 §7.5):")
    for (w, h, rz, tok) in [(200, 200, (200, 200), 64), (1000, 1000, (1000, 1000), 1296), (1920, 1080, (1456, 819), 1560),
                            (1075, 1520, (924, 1307), 1551), (4096, 512, (1568, 196), 392)]:
        t(f"claude standar {w}x{h}", claude_tokens(w, h, "standar"), (rz, tok))
    for (w, h, rz, tok) in [(1920, 1080, (1920, 1080), 2691), (2000, 1500, (2000, 1500), 3888), (3840, 2160, (2576, 1449), 4784), (2048, 2048, (1932, 1932), 4761)]:
        t(f"claude resolusi tinggi {w}x{h}", claude_tokens(w, h, "tinggi"), (rz, tok))
    for (w, h, pt, tok) in [(1000, 1000, 1024, 1229), (2048, 2048, 2500, 3000), (4096, 512, 2048, 2458), (1920, 1080, 2040, 2448), (3840, 2160, 2442, 2931)]:
        r = openai_tokens(w, h)
        t(f"openai gpt-6-astra high {w}x{h}", (r[1], r[2]), (pt, tok))
    t("openai 3840x2160 resize", openai_tokens(3840, 2160)[0], (2104, 1184))
    biaya = {
        "Opus 5.6 ($4, resolusi tinggi)": round(1000 * claude_tokens(1920, 1080, "tinggi")[1] * 4 / 1e6, 3),
        "Haiku 4.5 ($1, standar)": round(1000 * claude_tokens(1920, 1080, "standar")[1] * 1 / 1e6, 3),
        "GPT-6.3 Astra ($8)": round(1000 * openai_tokens(1920, 1080)[2] * 8 / 1e6, 3),
        "Gemini Carbon ($4)": round(1000 * 1120 * 4 / 1e6, 3),
        "Gemini Helium ($1,50)": round(1000 * 1120 * 1.5 / 1e6, 3),
    }
    for (k, exp) in zip(biaya, [10.764, 1.56, 19.584, 4.48, 1.68]):
        t(f"biaya 1.000 gambar 1920x1080 {k}", biaya[k], exp)
    t("contoh resmi Anthropic 1.000 x 1000x1000 di Opus 5.6", round(1000 * claude_tokens(1000, 1000, "tinggi")[1] * 4 / 1e6, 3), 5.184)
    t("video Gemini 60 dtk 1 fps x 70", video_tokens(1, 60, 70), 4200)
    t("video Gemini high 60 dtk", video_tokens(1, 60, 280), 16800)
    t("video Qwen3.5 2 fps 448x448 / 2", video_tokens(2, 60, qwen_tokens(448, 448)[1], 2), 11760)
    t("video Qwen3.5 2 fps 1280x720 / 2", video_tokens(2, 60, qwen_tokens(1280, 720)[1], 2), 52800)
    t("video Gemma 4 default 32 frame x 70", 32 * 70, 2240)
    t("video SmolVLM 1 fps tanpa ubin", video_tokens(1, 60, 64), 3840)
    t("600 gambar 1920x1080 Claude standar", 600 * claude_tokens(1920, 1080, "standar")[1], 936000)
    print(f"Lolos {lolos}/{n}")
    return lolos == n


def gambar_kisi(path):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (512, 512), (150, 200, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 400, 511, 511), fill=(60, 170, 60))
    d.rectangle((150, 250, 330, 400), fill=(160, 100, 50))
    d.polygon([(130, 250), (240, 150), (350, 250)], fill=(200, 40, 40))
    d.rectangle((215, 320, 265, 400), fill=(90, 50, 20))
    d.ellipse((380, 40, 480, 140), fill=(250, 210, 0))
    for k in range(0, 513, 16):                             # kisi patch 16 px (1.024 patch)
        d.line((k, 0, k, 511), fill=(255, 255, 255), width=1)
        d.line((0, k, 511, k), fill=(255, 255, 255), width=1)
    for k in range(0, 513, 64):                             # kisi token 64 px (pixel shuffle 4x4 -> 64 token)
        d.line((k, 0, k, 511), fill=(0, 0, 0), width=3)
        d.line((0, k, 511, k), fill=(0, 0, 0), width=3)
    im.save(path)
    print("tersimpan:", path, "| patch", n_patch(512, 512, 16), "| token", n_token(512, 512, 16, 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int)
    ap.add_argument("--h", type=int)
    ap.add_argument("--kisi")
    a = ap.parse_args()
    if a.kisi:
        gambar_kisi(a.kisi)
    elif a.w and a.h:
        for nama, tok in semua_skema(a.w, a.h):
            print(f"{nama:28s} {tok:>7,d} token  ~ {tok / 1.46:>7,.0f} kata Indonesia".replace(",", "."))
    else:
        print("Token per gambar (setara kata = token / 1,46; tokenizer Qwen3.5, teks Indonesia NTREX)")
        print("skema".ljust(28) + "".join(f"{w}x{h}".rjust(11) for w, h in UKURAN))
        for i, (nama, _) in enumerate(semua_skema(512, 512)):
            print(nama.ljust(28) + "".join(f"{semua_skema(w, h)[i][1]:>11,d}".replace(",", ".") for w, h in UKURAN))
        print()
        vektor_uji()
