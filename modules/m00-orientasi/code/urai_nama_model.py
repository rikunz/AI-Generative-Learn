"""Pengurai nama model berbasis aturan — logika yang sama dengan lab-pembaca-nama-model (M00 §4).

Tingkat verifikasi: [dijalankan] (hitungan non-neural), 24 Des 2026. Port dari fungsi `parse` riset
R00 (.work/scratch/riset-M00/build_sidecar.py); 18 vektor uji dari sidecar R00 (kunci
vektor_uji.pembaca_nama_model) diperiksa dengan assert.

Pelajaran: nama memuat petunjuk (keluarga, generasi, tier, total/aktif), tetapi konvensinya berbeda
per vendor. Angka resmi tetap dibaca dari model card dan config.json (M20). Untuk model tertutup,
jumlah parameter TIDAK dipublikasikan, jadi pengurai tidak boleh menebaknya.

Jalankan dari folder ini:  python urai_nama_model.py
"""
import re

TIERS = {  # kata tier -> (vendor bila khas, posisi dalam lineup per 24 Des 2026)
    "astra": ("OpenAI", "flagship"), "sol": ("OpenAI", "menengah"), "terra": ("OpenAI", "cepat"),
    "luna": ("OpenAI", "terhemat"),
    "mythos": ("Anthropic", "flagship terbatas"), "fable": ("Anthropic", "flagship umum"),
    "opus": ("Anthropic", "besar"), "sonnet": ("Anthropic", "menengah"), "haiku": ("Anthropic", "kecil"),
    "carbon": ("Google", "flagship"), "neon": ("Google", "frontier cepat"), "helium": ("Google", "volume tinggi"),
    "hydrogen": ("Google", "volume tinggi (digantikan Helium)"),
    # kata tier umum: tidak menentukan vendor
    "pro": (None, "besar"), "flash": (None, "cepat/murah"), "max": (None, "terbesar"), "large": (None, "besar"),
    "small": (None, "kecil"), "mini": (None, "kecil"), "nano": (None, "sangat kecil"),
    "maverick": (None, "besar"), "scout": (None, "kecil"),
}
FAMILIES = [  # urutan penting: gpt-oss dicek sebelum gpt
    ("gpt-oss", "OpenAI", True), ("gpt", "OpenAI", False), ("claude", "Anthropic", False),
    ("gemini", "Google", False), ("gemma", "Google", True), ("deepseek", "DeepSeek", True),
    ("qwen", "Alibaba Qwen", True), ("kimi", "Moonshot AI", True), ("glm", "Z.ai", True),
    ("mistral", "Mistral", True), ("llama", "Meta", True), ("minimax", "MiniMax", True),
]
VARIAN = ("it", "instruct", "base", "chat", "thinking", "fp8", "gguf")


def parse(name: str) -> dict:
    """Urai nama model menjadi bagian-bagiannya. Bidang yang tidak terbaca bernilai None."""
    low = name.strip().lower().replace("_", "-").replace(" ", "-")
    r = dict(masukan=name, vendor=None, keluarga=None, generasi=None, tier=None, posisi_tier=None,
             total=None, aktif=None, efektif=None, expert=None, varian=None, snapshot=None, open_weight=None)
    for fam, ven, ow in FAMILIES:
        if low.startswith(fam):
            r.update(keluarga=fam, vendor=ven, open_weight=ow)
            rest = low[len(fam):]
            break
    else:
        return r  # keluarga tidak dikenal -> "tidak ada di tabel"
    toks = [t for t in rest.lstrip("-").split("-") if t]
    if fam == "claude" and len(toks) >= 2:  # claude-opus-5-6 -> 5.6 (titik ditulis tanda hubung di ID)
        nums = [t for t in toks if t.isdigit()]
        if nums:
            r["generasi"] = ".".join(nums[:2])
        else:
            m = re.match(r"(\d+(?:\.\d+)?)", toks[-1])
            r["generasi"] = m.group(1) if m else None
    for t in toks:
        if t in TIERS and not r["tier"]:
            v, pos = TIERS[t]
            r["tier"], r["posisi_tier"] = t.capitalize(), pos
        elif re.fullmatch(r"a(\d+(?:\.\d+)?)b", t):
            r["aktif"] = t[1:-1].upper() + "B"
        elif re.fullmatch(r"e(\d+(?:\.\d+)?)b", t):
            r["efektif"] = t[1:-1] + "B"
        elif re.fullmatch(r"(\d+(?:\.\d+)?)([bt])", t):
            angka = t[:-1] + t[-1].upper()
            if fam == "llama":
                r["aktif"] = angka      # konvensi Llama 4: 17B = parameter aktif
            else:
                r["total"] = angka
        elif re.fullmatch(r"(\d+)e", t):
            r["expert"] = int(t[:-1])
        elif t in VARIAN:
            r["varian"] = t
        elif re.fullmatch(r"\d{4}", t) and fam == "deepseek":
            r["snapshot"] = f"MMDD={t}"
        elif re.fullmatch(r"(v|k)?\d+(\.\d+)?", t) and r["generasi"] is None:
            r["generasi"] = t.upper() if t[0] in "vk" else t
    pola = {"qwen": r"qwen(\d+(?:\.\d+)?)", "gpt": r"gpt-?(\d+(?:\.\d+)?)", "gemma": r"gemma-?(\d+)"}
    if fam in pola and r["generasi"] is None:
        m = re.match(pola[fam], low)
        r["generasi"] = m.group(1) if m else None
    if fam == "deepseek" and r["generasi"] is None:
        m = re.search(r"v(\d+(?:\.\d+)?)", low)
        r["generasi"] = "V" + m.group(1) if m else None
    if fam == "gpt-oss" and toks:
        m = re.fullmatch(r"(\d+)b", toks[0])
        r["total"] = m.group(1) + "B (dibulatkan di nama)" if m else None
    if fam == "gemini" and r["generasi"] is None and r["tier"]:
        r["generasi"] = "(tidak ada di ID; lihat tabel: lineup Gemini 4)"
    return r


# (masukan, keluarga, generasi, tier, total, aktif, efektif, expert, varian, snapshot) — sidecar R00
VEKTOR_UJI = [
    ("GPT-6 Luna", "gpt", "6", "Luna", None, None, None, None, None, None),
    ("gpt-6.3-astra", "gpt", "6.3", "Astra", None, None, None, None, None, None),
    ("claude-opus-5-6", "claude", "5.6", "Opus", None, None, None, None, None, None),
    ("Claude Haiku 5.5", "claude", "5.5", "Haiku", None, None, None, None, None, None),
    ("gemini-4-carbon", "gemini", "4", "Carbon", None, None, None, None, None, None),
    ("gemini-helium", "gemini", "(tidak ada di ID; lihat tabel: lineup Gemini 4)", "Helium",
     None, None, None, None, None, None),
    ("DeepSeek-V4-Pro-0813", "deepseek", "V4", "Pro", None, None, None, None, None, "MMDD=0813"),
    ("DeepSeek-V4.1-Flash-1214", "deepseek", "V4.1", "Flash", None, None, None, None, None, "MMDD=1214"),
    ("Qwen4-35B-A3B", "qwen", "4", None, "35B", "3B", None, None, None, None),
    ("Qwen3.8-2.4T-A95B", "qwen", "3.8", None, "2.4T", "95B", None, None, None, None),
    ("Mistral-Large-4-1T-A52B", "mistral", "4", "Large", "1T", "52B", None, None, None, None),
    ("gemma-4-26B-A4B-it", "gemma", "4", None, "26B", "4B", None, None, "it", None),
    ("gemma-4-E4B-it", "gemma", "4", None, None, None, "4B", None, "it", None),
    ("gpt-oss-120b", "gpt-oss", None, None, "120B (dibulatkan di nama)", None, None, None, None, None),
    ("Llama-4-Maverick-17B-128E", "llama", "4", "Maverick", None, "17B", None, 128, None, None),
    ("Kimi-K3.1-Pro", "kimi", "K3.1", "Pro", None, None, None, None, None, None),
    ("GLM-5.4", "glm", "5.4", None, None, None, None, None, None, None),
    ("Phi-4", None, None, None, None, None, None, None, None, None),
]
BIDANG = ("keluarga", "generasi", "tier", "total", "aktif", "efektif", "expert", "varian", "snapshot")

if __name__ == "__main__":
    for nama, *harap in VEKTOR_UJI:
        h = parse(nama)
        for k, e in zip(BIDANG, harap):
            assert h[k] == e, (nama, k, h[k], e)
        isi = ", ".join(f"{k}={h[k]}" for k in BIDANG if h[k] is not None)
        print(f"{nama:<27} -> {isi or 'tidak ada di tabel (keluarga tidak dikenal)'}")
    assert parse("Claude Haiku 5.5")["generasi"] == parse("claude-haiku-5-5")["generasi"] == "5.5"
    print(f"{len(VEKTOR_UJI)}/{len(VEKTOR_UJI)} vektor uji cocok; 'Claude Haiku 5.5' = 'claude-haiku-5-5'.")
