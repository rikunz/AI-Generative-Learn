"""Isi kata yang hilang: 10 tebakan teratas dua encoder publik + pembanding GPT-2 (konteks kiri saja).

[dijalankan] Inferensi CPU float32, tanpa training. Menghasilkan code/out/fillmask.json, yang dikemas
code/buat_aset.py menjadi assets/models/fillmask-contoh.js untuk lab `lab-isi-kata`.

Model (lisensi dari kartu model, dicek riset R14 pada 24 Des 2026):
  google-bert/bert-base-uncased  Apache-2.0  (BERT 2018, Inggris, huruf kecil, WordPiece 30.522)
  jhu-clsp/mmBERT-small          MIT         (encoder modern 2025, >1.800 bahasa, vocab 256.000)
  openai-community/gpt2          MIT         (decoder: hanya melihat kiri, pembanding)

Pemakaian (dari folder modul):
    python code/fillmask_cpu.py                                   # 40 kalimat × 2 encoder + GPT-2 → out/fillmask.json
    python code/fillmask_cpu.py --kalimat "Ibu pergi ke ___ untuk memeriksakan giginya." --model jhu-clsp/mmBERT-small
Bobot diambil dari cache Hugging Face (HF_HOME kursus); HF_HUB_OFFLINE=1 dipasang bila belum diatur.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # bobot sudah ada di cache; jangan menyentuh jaringan
import torch                                        # noqa: E402
import transformers                                 # noqa: E402
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer  # noqa: E402
from huggingface_hub import constants as hf_constants  # noqa: E402

torch.set_num_threads(4)
ENCODER = ["google-bert/bert-base-uncased", "jhu-clsp/mmBERT-small"]
LISENSI = {"google-bert/bert-base-uncased": "apache-2.0", "jhu-clsp/mmBERT-small": "mit", "openai-community/gpt2": "mit"}

# (id, bahasa, kalimat dengan ___, jawaban yang diharapkan, pasangan minimal). Kalimat ditulis sendiri untuk kursus.
KALIMAT = [
    ("id01", "id", "Ibu pergi ke ___ untuk membeli sayur dan ikan.", "pasar", "id02"),
    ("id02", "id", "Ibu pergi ke ___ untuk memeriksakan giginya.", "dokter", "id01"),
    ("id03", "id", "Ayah minum ___ hitam tanpa gula setiap pagi.", "kopi", "id04"),
    ("id04", "id", "Ayah minum ___ segar hasil perahan sapi setiap pagi.", "susu", "id03"),
    ("id05", "id", "Adik membaca ___ di perpustakaan sekolah.", "buku", "id06"),
    ("id06", "id", "Adik membaca ___ yang dikirim neneknya dari kampung.", "surat", "id05"),
    ("id07", "id", "Dia naik ___ dari bandara menuju Bali.", "pesawat", "id08"),
    ("id08", "id", "Dia naik ___ dari stasiun menuju Surabaya.", "kereta", "id07"),
    ("id09", "id", "Kami makan ___ goreng dengan telur ceplok.", "nasi", "id10"),
    ("id10", "id", "Kami makan ___ manis yang baru dipetik dari pohon.", "buah", "id09"),
    ("id11", "id", "Jakarta adalah ibu kota ___.", "indonesia", None),
    ("id12", "id", "Matahari terbit di sebelah ___.", "timur", "id13"),
    ("id13", "id", "Matahari terbenam di sebelah ___.", "barat", "id12"),
    ("id14", "id", "Satu minggu terdiri dari tujuh ___.", "hari", None),
    ("id15", "id", "Hari ini hujan deras, jadi saya membawa ___.", "payung", None),
    ("id16", "id", "Kucing itu mengejar ___ di dapur.", "tikus", None),
    ("id17", "id", "Ikan bernapas dengan ___.", "insang", None),
    ("id18", "id", "Guru menulis di papan tulis dengan ___.", "kapur", None),
    ("id19", "id", "Candi Borobudur terletak di Jawa ___.", "tengah", None),
    ("id20", "id", "Bahasa resmi negara Indonesia adalah bahasa ___.", "indonesia", None),
    ("en01", "en", "The ___ barked at the mailman all morning.", "dog", "en02"),
    ("en02", "en", "The ___ meowed at the mailman all morning.", "cat", "en01"),
    ("en03", "en", "She went to the ___ to buy some bread.", "bakery", "en04"),
    ("en04", "en", "She went to the ___ to see a doctor.", "hospital", "en03"),
    ("en05", "en", "I put the ___ in the oven to bake.", "bread", "en06"),
    ("en06", "en", "I put the ___ in the fridge to keep it cold.", "milk", "en05"),
    ("en07", "en", "He drank a glass of ___ squeezed from fresh oranges.", "juice", "en08"),
    ("en08", "en", "He drank a glass of ___ from the cow on his farm.", "milk", "en07"),
    ("en09", "en", "The ___ flew over the lake and landed on a branch.", "bird", "en10"),
    ("en10", "en", "The ___ swam across the lake and climbed onto the bank.", "dog", "en09"),
    ("en11", "en", "Paris is the capital of ___.", "france", None),
    ("en12", "en", "The sun rises in the ___.", "east", "en13"),
    ("en13", "en", "The sun sets in the ___.", "west", "en12"),
    ("en14", "en", "A week has seven ___.", "days", None),
    ("en15", "en", "Water freezes at zero degrees ___.", "celsius", None),
    ("en16", "en", "I went to the ___ to borrow some books.", "library", None),
    ("en17", "en", "The opposite of hot is ___.", "cold", None),
    ("en18", "en", "Fish breathe through their ___.", "gills", None),
    ("en19", "en", "It is raining, so take an ___ with you.", "umbrella", None),
    ("en20", "en", "The teacher wrote on the board with a piece of ___.", "chalk", None),
]


def commit(repo: str) -> str | None:
    """Hash commit revisi main di cache Hugging Face lokal (berkas refs/main), tanpa jaringan."""
    ref = Path(hf_constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def top10(tok, logits: torch.Tensor):
    """Softmax atas SELURUH vocab di satu posisi, lalu 10 terbesar (tanpa filter subword/tanda baca)."""
    p = torch.softmax(logits.float(), dim=-1)
    v, ix = torch.topk(p, 10)
    return p, [{"token": tok.convert_ids_to_tokens(int(i)), "teks": tok.decode([int(i)]).strip(), "p": round(float(x), 5)}
               for x, i in zip(v, ix)]


def stat_harapan(tok, p: torch.Tensor, kata: str, spasi: bool) -> dict:
    """Peluang dan peringkat jawaban acuan bila jawaban itu satu token; bila tidak, catat jumlah tokennya."""
    ids = tok.encode((" " if spasi else "") + kata, add_special_tokens=False)
    if len(ids) != 1:
        return {"satu_token": False, "n_token": len(ids)}
    i = ids[0]
    return {"satu_token": True, "p": round(float(p[i]), 5), "peringkat": int((p > p[i]).sum()) + 1}


def di_top10(top: list[dict], kata: str):
    """Cocokkan jawaban acuan di 10 teratas tanpa peka huruf (mmBERT cased: 'France' = 'france')."""
    for k, t in enumerate(top):
        if kata and t["teks"].lower() == kata:
            return {"peringkat_top10": k + 1, "p": t["p"], "bentuk": t["teks"]}
    return None


def isi_mask(repo: str, kalimat: list[tuple]) -> tuple[dict, list[dict]]:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForMaskedLM.from_pretrained(repo).eval()
    meta = {"repo": repo, "sha": commit(repo), "license": LISENSI.get(repo),
            "kelas": type(model).__name__, "n_param": sum(q.numel() for q in model.parameters()),
            "mask_token": tok.mask_token, "vocab": len(tok), "model_type": model.config.model_type,
            "max_position_embeddings": getattr(model.config, "max_position_embeddings", None)}
    hasil = []
    with torch.inference_mode():
        for sid, _lang, teks, harap, _pair in kalimat:
            enc = tok(teks.replace("___", tok.mask_token), return_tensors="pt")   # "[MASK]" atau "<mask>"
            pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero()[0].item()
            p, top = top10(tok, model(**enc).logits[0, pos])
            g = stat_harapan(tok, p, harap, spasi=False)
            if not g["satu_token"] and model.config.model_type != "bert":       # SentencePiece/BPE: coba dengan spasi
                g = stat_harapan(tok, p, harap, spasi=True)
            hasil.append({"id": sid, "top10": top, "harapan": g, "harapan_di_top10": di_top10(top, harap)})
    meta["detik"] = round(time.time() - t0, 1)
    return meta, hasil


def kiri_saja(repo: str, kalimat: list[tuple]) -> tuple[dict, list[dict]]:
    """GPT-2 hanya melihat teks SEBELUM ___ (konteks kiri), seperti decoder kausal mana pun."""
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo).eval()
    meta = {"repo": repo, "sha": commit(repo), "license": LISENSI.get(repo),
            "kelas": type(model).__name__}
    hasil = []
    with torch.inference_mode():
        for sid, lang, teks, harap, _pair in kalimat:
            if lang != "en":
                continue
            kiri = teks.split("___")[0].rstrip()
            ids = [tok.bos_token_id] + tok.encode(kiri, add_special_tokens=False)
            p, top = top10(tok, model(torch.tensor([ids])).logits[0, -1])
            hasil.append({"id": sid, "konteks_kiri": kiri, "top10": top, "harapan": stat_harapan(tok, p, harap, True),
                          "harapan_di_top10": di_top10(top, harap)})
    return meta, hasil


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="repo encoder (boleh diulang); default dua encoder kursus")
    ap.add_argument("--kalimat", help="satu kalimat dengan ___ sebagai posisi mask (mode coba sendiri)")
    ap.add_argument("--keluar", default=str(Path(__file__).resolve().parent / "out" / "fillmask.json"))
    a = ap.parse_args()
    repos = a.model or ENCODER
    if a.kalimat:                                     # latihan: kalimat sendiri, cetak saja
        for repo in repos:
            _, h = isi_mask(repo, [("x", "?", a.kalimat, "", None)])
            print(repo)
            for t in h[0]["top10"]:
                print(f"  {t['teks']:<14} {t['p']:.3f}")
        return
    out = {"_sumber": "inferensi CPU code/fillmask_cpu.py; kalimat buatan sendiri", "_tanggal": time.strftime("%Y-%m-%d"),
           "versi": {"transformers": transformers.__version__, "torch": torch.__version__, "python": platform.python_version()},
           "kalimat": [{"id": a_, "bahasa": b, "teks": c, "harapan": d, "pasangan": e} for a_, b, c, d, e in KALIMAT],
           "model": []}
    for repo in repos:
        meta, hasil = isi_mask(repo, KALIMAT)
        out["model"].append({"meta": meta, "hasil": hasil})
        print(repo, {k: meta[k] for k in ("kelas", "n_param", "mask_token", "vocab", "sha", "detik")}, file=sys.stderr)
    meta, hasil = kiri_saja("openai-community/gpt2", KALIMAT)
    out["pembanding_kausal"] = {"meta": meta, "hasil": hasil}
    Path(a.keluar).parent.mkdir(exist_ok=True)
    Path(a.keluar).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # ringkasan untuk README dan halaman
    by = {m["meta"]["repo"]: {h["id"]: h for h in m["hasil"]} for m in out["model"]}
    gp = {h["id"]: h for h in out["pembanding_kausal"]["hasil"]}
    show = lambda h, n=3: ", ".join(f"{t['teks']} {t['p']:.3f}" for t in h["top10"][:n])  # noqa: E731
    bert, mm = by.get(ENCODER[0], {}), by.get(ENCODER[1], {})
    for sid in ("en03", "en04", "en01", "en02", "en11"):
        if sid in bert:
            print(f"BERT  {sid}: {show(bert[sid])}")
    for sid in ("en03", "en04"):
        print(f"GPT-2 {sid} (kiri: {gp[sid]['konteks_kiri']!r}): {show(gp[sid], 4)}")
    for sid in ("id01", "id02", "id07", "id08"):
        if sid in mm:
            print(f"mmBERT {sid}: {show(mm[sid])}")
        if sid in bert and sid == "id01":
            print(f"BERT  {sid}: {show(bert[sid])}")
    if "en11" in mm:
        print(f"mmBERT en11: {show(mm['en11'], 2)}")
    print("ditulis:", Path(a.keluar).name)


if __name__ == "__main__":
    main()
