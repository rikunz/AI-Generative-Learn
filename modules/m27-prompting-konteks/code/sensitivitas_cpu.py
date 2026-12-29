"""Sensitivitas prompt few-shot terhadap urutan dan format contoh, diukur pada model lokal kecil (inferensi CPU saja).

M27 · Prompting & Context Engineering · tingkat verifikasi [dijalankan] — inferensi, TANPA training.
Model : Qwen/Qwen2.5-0.5B (base, Apache-2.0), revisi 060db6499f32faf8b98477b0a26969ef7d8b9987 (dari cache HF lokal).
Tugas : sentimen biner 48 ulasan Indonesia buatan sendiri (24 positif, 24 negatif), 8 contoh demonstrasi.
Skor  : bandingkan log-peluang token pertama label (" positif" -> 'Ġposit', " negatif" -> 'Ġneg') di posisi terakhir query.
Teknik: awalan contoh dihitung sekali per varian, lalu KV cache-nya diulang untuk 48 item (prompt caching versi lokal).
Asal  : draf agent riset M27 (.work/scratch/riset-M27/code/sensitivitas_cpu.py), 121 varian diukur 24 Des 2026; aset
        assets/models/sensitivitas-prompt.js dibuat dari hasil itu oleh code/buat_aset.py.

Pemakaian (dari folder modul; satu proses <= ±3 menit, <= ±2 GB):
  python code/sensitivitas_cpu.py --verify                     # ukur ulang 8 varian kunci, bandingkan dengan aset
  python code/sensitivitas_cpu.py --part 0 --parts 6 --out sens.jsonl   # semua 121 varian dibagi 6 proses
Satu varian butuh ±7–8 detik dengan 4 thread (satu mesin, beban paralel).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

NAME, REV = "Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"
INSTR = "Tentukan sentimen setiap ulasan: positif atau negatif.\n\n"
DEMO_POOL = [  # ditulis sendiri oleh agent riset M27 (24 Des 2026); bebas dipakai kursus
    ("Pengirimannya cepat dan barangnya sesuai foto.", "positif"), ("Rasanya enak sekali, porsinya juga besar.", "positif"),
    ("Pelayanannya ramah, saya pasti datang lagi.", "positif"), ("Baterainya awet seharian, sangat memuaskan.", "positif"),
    ("Barangnya rusak saat sampai dan penjual tidak membalas.", "negatif"), ("Makanannya dingin dan terlalu asin.", "negatif"),
    ("Kamarnya kotor dan AC-nya tidak menyala.", "negatif"), ("Aplikasinya sering macet, buang-buang waktu.", "negatif"),
]
TEST = [(t, "positif") for t in [
    "Kualitas kainnya bagus dan jahitannya rapi.", "Kopinya harum dan baristanya cekatan.", "Harga terjangkau untuk rasa sebaik ini.",
    "Sopirnya sopan dan mobilnya bersih.", "Layarnya tajam, warnanya cerah sekali.", "Hotelnya nyaman dan sarapannya lengkap.",
    "Penjual sangat responsif, paket tiba sehari.", "Sepatunya pas di kaki dan empuk dipakai.", "Filmnya seru dari awal sampai akhir.",
    "Dokternya teliti dan menjelaskan dengan sabar.", "Suaranya jernih, bass-nya mantap.", "Tempatnya sejuk dan pemandangannya indah.",
    "Bukunya menarik, saya selesai dalam dua hari.", "Kurirnya ramah dan barang dibungkus rapi.", "Rotinya lembut dan masih hangat.",
    "Kelasnya bermanfaat, pengajarnya jelas sekali.", "Proses refund cepat dan tanpa ribet.", "Aromanya lembut dan tahan lama.",
    "Internetnya stabil, video lancar tanpa jeda.", "Pemandunya lucu dan sangat berpengetahuan.", "Kemasannya kokoh, tidak ada yang pecah.",
    "Sambalnya pedas pas, bikin nagih.", "Antrenya singkat dan petugasnya sigap.", "Tasnya ringan tapi muat banyak barang.",
]] + [(t, "negatif") for t in [
    "Kainnya tipis dan warnanya luntur setelah dicuci.", "Kopinya hambar dan pelayannya cuek.", "Mahal sekali untuk rasa yang biasa saja.",
    "Sopirnya ugal-ugalan dan mobilnya bau rokok.", "Layarnya bergaris setelah seminggu dipakai.", "Kasurnya keras dan kamar mandinya bocor.",
    "Paket terlambat dua minggu tanpa kabar.", "Sepatunya sempit dan lemnya mengelupas.", "Filmnya membosankan, saya tertidur di tengah.",
    "Dokternya terburu-buru dan tidak mau mendengar.", "Suaranya pecah saat volume dinaikkan.", "Tempatnya panas dan penuh nyamuk.",
    "Bukunya banyak salah cetak dan halamannya hilang.", "Kurirnya kasar dan paketnya penyok.", "Rotinya keras dan sudah berjamur.",
    "Kelasnya membuang waktu, materinya kacau.", "Refund ditolak tanpa alasan yang jelas.", "Aromanya menyengat dan bikin pusing.",
    "Internetnya putus terus, tidak bisa kerja.", "Pemandunya telat dan tidak tahu jalan.", "Kemasannya robek dan isinya tumpah.",
    "Sambalnya basi dan baunya asam.", "Antrenya dua jam dan petugasnya marah-marah.", "Tasnya cepat sobek, talinya putus.",
]]
FORMATS = {  # makna sama; hanya format "palsu" yang berubah (gaya Sclar dkk.)
    "F1": {"item": "Ulasan: {x}\nSentimen: {y}\n\n", "query": "Ulasan: {x}\nSentimen:"},
    "F2": {"item": "Ulasan: {x} Sentimen: {y}\n", "query": "Ulasan: {x} Sentimen:"},
    "F3": {"item": "ULASAN: {x}\nSENTIMEN: {y}\n\n", "query": "ULASAN: {x}\nSENTIMEN:"},
    "F4": {"item": "Teks: {x}\nLabel: {y}\n\n", "query": "Teks: {x}\nLabel:"},
    "F5": {"item": "{x} -> {y}\n", "query": "{x} ->"},
}
LABELS = ["positif", "negatif"]
DEMO_SET_A = [0, 1, 4, 5]   # 2 positif + 2 negatif; 4! = 24 urutan


def load_mixed(name, revision):
    """Bobot bf16 (hemat memori), semua hitungan fp32 (fp32 penuh ±2 GB mendekati batas proses; bf16 murni lambat di CPU)."""
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16)
    for _, prm in model.named_parameters():
        if prm.dim() == 1:
            prm.data = prm.data.float()
    emb = model.get_input_embeddings()
    emb.forward = lambda ids: F.embedding(ids, emb.weight).float()
    head = model.get_output_embeddings()

    def make_fwd(m):
        return lambda x: F.linear(x, m.weight.float(), m.bias)
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and m is not head:
            m.forward = make_fwd(m)
    return model.eval()


def build_variants():
    """121 varian: 5 zero-shot berinstruksi, 4 format x 24 urutan, jumlah contoh k = 1 (8), 2 (6), 8 (6) pada F1."""
    V = [{"exp": "zeroshot", "fmt": f, "demos": [], "instr": True} for f in FORMATS]
    for fmt in ["F1", "F2", "F4", "F5"]:
        for perm in itertools.permutations(DEMO_SET_A):
            V.append({"exp": "urutan", "fmt": fmt, "demos": list(perm), "instr": False})
    rng = random.Random(27)
    pos, neg = [0, 1, 2, 3], [4, 5, 6, 7]
    for k, reps in [(1, 8), (2, 6), (8, 6)]:
        for r in range(reps):
            if k == 1:
                d = [r]
            else:
                d = rng.sample(pos, k // 2) + rng.sample(neg, k // 2)
                rng.shuffle(d)
            V.append({"exp": "jumlah", "fmt": "F1", "demos": d, "instr": False})
    return V


@torch.no_grad()
def eval_variant(model, tok, W, v):
    fmt = FORMATS[v["fmt"]]
    prefix = (INSTR if v["instr"] else "") + "".join(fmt["item"].format(x=DEMO_POOL[i][0], y=DEMO_POOL[i][1]) for i in v["demos"])
    lab_ids = []
    for lab in LABELS:                       # ID token pertama label sesudah query
        q = fmt["query"].format(x="X")
        a, b = tok(q)["input_ids"], tok(q + " " + lab)["input_ids"]
        assert b[:len(a)] == a
        lab_ids.append(b[len(a)])
    assert lab_ids[0] != lab_ids[1]
    sufs = [tok(fmt["query"].format(x=x))["input_ids"] for x, _ in TEST]
    if prefix:                               # sambungan tokenisasi harus sama dengan tokenisasi gabungan
        pids = tok(prefix)["input_ids"]
        assert tok(prefix + fmt["query"].format(x=TEST[0][0]))["input_ids"] == pids + sufs[0], "sambungan token berubah"
    B, S = len(sufs), max(len(s) for s in sufs)
    lens = torch.tensor([len(s) for s in sufs])
    inp = torch.zeros((B, S), dtype=torch.long)
    for i, s in enumerate(sufs):
        inp[i, :len(s)] = torch.tensor(s)
    smask = (torch.arange(S)[None, :] < lens[:, None]).long()
    if prefix:
        P = len(pids)
        out = model.model(input_ids=torch.tensor([pids]), use_cache=True)
        cache = out.cache                    # transformers 5.27.1: field 'cache' (past_key_values = alias deprecated)
        cache.batch_repeat_interleave(B)     # KV awalan untuk B item, in-place
        h = model.model(input_ids=inp, attention_mask=torch.cat([torch.ones(B, P, dtype=torch.long), smask], 1),
                        cache=cache, use_cache=True).last_hidden_state
    else:
        P = 0
        h = model.model(input_ids=inp, attention_mask=smask).last_hidden_state
    hl = h[torch.arange(B), lens - 1].float()
    lp = torch.log_softmax(hl @ W.T, -1)[:, lab_ids]
    pred = lp.argmax(-1)
    gold = torch.tensor([LABELS.index(y) for _, y in TEST])
    ok = (pred == gold).int().tolist()
    return {**v, "prefix_tokens": P, "n": B, "benar": int(sum(ok)), "akurasi": round(sum(ok) / B, 4),
            "frac_pred_positif": round((pred == 0).float().mean().item(), 4),
            "massa_label": round(lp.exp().sum(-1).mean().item(), 4),
            "label_contoh_terakhir": (DEMO_POOL[v["demos"][-1]][1] if v["demos"] else None),
            "benar_per_item": "".join(map(str, ok))}


VERIFY = [("urutan", "F1", [4, 0, 5, 1]), ("urutan", "F1", [1, 0, 5, 4]), ("urutan", "F4", [1, 4, 0, 5]), ("urutan", "F2", [0, 1, 4, 5]),
          ("zeroshot", "F5", []), ("jumlah", "F1", [3, 6]), ("jumlah", "F1", [4, 5, 3, 1, 0, 2, 6, 7]), ("jumlah", "F1", [4, 6, 0, 5, 7, 3, 1, 2])]


def load_asset():
    """Baca rekaman 24 Des 2026 dari assets/models/sensitivitas-prompt.js (JSON di dalam skrip klasik)."""
    txt = (ROOT / "assets" / "models" / "sensitivitas-prompt.js").read_text(encoding="utf-8")
    obj = json.loads(txt[txt.index("= {") + 2: txt.rindex("};") + 1])
    return [dict(zip(obj["kunci_varian"], row)) for row in obj["varian"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="ukur ulang 8 varian kunci dan bandingkan dengan aset")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget", type=float, default=165.0, help="batas waktu (detik) per proses")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
    model = load_mixed(NAME, REV)
    W = model.get_input_embeddings().weight.float()        # embedding terikat = lm_head
    print(f"model dimuat dalam {time.time() - t0:.1f} s; torch {torch.__version__}, {torch.get_num_threads()} thread")
    if a.verify:
        rec = load_asset()
        sama = 0
        for exp, fmt, demos in VERIFY:
            v = {"exp": exp, "fmt": fmt, "demos": demos, "instr": exp == "zeroshot"}
            t1 = time.time()
            r = eval_variant(model, tok, W, v)
            old = next(x for x in rec if x["exp"] == exp and x["fmt"] == fmt and x["demos"] == demos)
            ok = (r["benar"] == old["benar"] and r["benar_per_item"] == old["benar_per_item"]
                  and abs(r["massa_label"] - old["massa_label"]) < 1e-3 and abs(r["frac_pred_positif"] - old["frac_pred_positif"]) < 1e-9)
            sama += ok
            print(f"{exp:8s} {fmt} {str(demos):26s} benar {r['benar']:2d}/48 (rekaman {old['benar']:2d})  massa {r['massa_label']:.4f} "
                  f"(rekaman {old['massa_label']:.4f})  pred+ {r['frac_pred_positif']:.4f}  {'SAMA' if ok else 'BEDA'}  [{time.time() - t1:.1f} s]")
        print(f"{sama}/{len(VERIFY)} varian identik dengan rekaman 24 Des 2026; total {time.time() - t0:.1f} s")
        return
    V = build_variants()
    mine = [v for i, v in enumerate(V) if i % a.parts == a.part]
    out = open(a.out, "a", encoding="utf-8") if a.out else None
    for v in mine:
        if time.time() - t0 > a.budget:
            print("berhenti: anggaran waktu habis; jalankan ulang untuk melanjutkan")
            break
        r = eval_variant(model, tok, W, v)
        line = json.dumps(r, ensure_ascii=False)
        print(line) if out is None else out.write(line + "\n")
    print(f"selesai part {a.part} dalam {time.time() - t0:.1f} s; total varian {len(V)}")


if __name__ == "__main__":
    main()
