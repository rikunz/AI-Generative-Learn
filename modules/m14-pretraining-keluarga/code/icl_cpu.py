"""Kurva in-context learning: akurasi base model kecil per jumlah contoh k di prompt. Tidak ada bobot yang diubah.

[dijalankan] Inferensi CPU float32, tanpa training. Satu proses = satu model dan satu/dua tugas, supaya tiap proses
tetap pendek. Keluaran code/out/icl_<model>_<tugas>.json, dikemas code/buat_aset.py menjadi assets/models/icl-kurva.js.

Protokol (sama dengan riset R14 §7.4):
  - format baris "X => Y" tanpa deskripsi tugas; k ∈ {0, 1, 2, 4, 8} contoh diambil acak (mulberry32 + Fisher–Yates)
    dari 39 item lain; untuk k > 0 ada 2 sampel contoh per item (n = 80 prompt), k = 0 → n = 40;
  - skor teacher forcing: benar bila argmax di SETIAP posisi token jawaban acuan sama dengan token itu
    (setara greedy menghasilkan jawaban sebagai awalan); jawaban ganda dipisah "|", benar bila salah satunya;
  - interval kepercayaan: bootstrap persentil 95 % atas item (2.000 resample, numpy default_rng(0)).

Pemakaian (dari folder modul):
    python code/icl_cpu.py openai-community/gpt2 ibu-kota,kata-kedua
    python code/icl_cpu.py HuggingFaceTB/SmolLM2-135M antonim
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402
import transformers                                 # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from huggingface_hub import constants as hf_constants  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project"))
from llm_mini.rng import Rng                        # noqa: E402

torch.set_num_threads(4)
LISENSI = {"HuggingFaceTB/SmolLM2-135M": "apache-2.0", "openai-community/gpt2": "mit"}
TASKS = {
    "ibu-kota": [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
                 ("Egypt", "Cairo"), ("Russia", "Moscow"), ("China", "Beijing"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
                 ("Greece", "Athens"), ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
                 ("Finland", "Helsinki"), ("Denmark", "Copenhagen"), ("Poland", "Warsaw"), ("Austria", "Vienna"),
                 ("Hungary", "Budapest"), ("Belgium", "Brussels"), ("Netherlands", "Amsterdam"), ("Thailand", "Bangkok"),
                 ("Vietnam", "Hanoi"), ("Philippines", "Manila"), ("Malaysia", "Kuala Lumpur"), ("South Korea", "Seoul"),
                 ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Colombia", "Bogota"), ("Cuba", "Havana"),
                 ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Turkey", "Ankara"), ("Czech Republic", "Prague"),
                 ("Argentina", "Buenos Aires"), ("United Kingdom", "London"), ("Switzerland", "Bern"), ("Nigeria", "Abuja")],
    "antonim": [("hot", "cold"), ("big", "small"), ("up", "down"), ("fast", "slow"), ("happy", "sad"),
                ("open", "closed|close|shut"), ("old", "young|new"), ("rich", "poor"), ("early", "late"), ("hard", "soft|easy"),
                ("wet", "dry"), ("full", "empty"), ("strong", "weak"), ("high", "low"), ("long", "short"), ("thick", "thin"),
                ("heavy", "light"), ("inside", "outside"), ("day", "night"), ("black", "white"), ("true", "false"),
                ("win", "lose"), ("push", "pull"), ("buy", "sell"), ("love", "hate"), ("left", "right"), ("north", "south"),
                ("east", "west"), ("loud", "quiet"), ("clean", "dirty"), ("cheap", "expensive"), ("deep", "shallow"),
                ("wide", "narrow"), ("above", "below"), ("before", "after"), ("alive", "dead"), ("good", "bad"),
                ("first", "last"), ("light", "dark|heavy"), ("start", "finish|end|stop")],
    "kata-kedua": None,                             # dibangkitkan di bawah: aturan murni "ambil kata kedua"
    "en-ke-id": [("cat", "kucing"), ("dog", "anjing"), ("water", "air"), ("rice", "nasi|beras"), ("house", "rumah"),
                 ("book", "buku"), ("eat", "makan"), ("drink", "minum"), ("red", "merah"), ("white", "putih"), ("big", "besar"),
                 ("small", "kecil"), ("sun", "matahari"), ("moon", "bulan"), ("fish", "ikan"), ("bird", "burung"),
                 ("tree", "pohon"), ("road", "jalan"), ("school", "sekolah"), ("child", "anak"), ("mother", "ibu"),
                 ("father", "ayah|bapak"), ("one", "satu"), ("two", "dua"), ("three", "tiga"), ("good", "baik|bagus"),
                 ("bad", "buruk|jelek"), ("new", "baru"), ("old", "tua|lama"), ("hand", "tangan"), ("eye", "mata"),
                 ("head", "kepala"), ("sleep", "tidur"), ("run", "lari|berlari"), ("sea", "laut"), ("mountain", "gunung"),
                 ("night", "malam"), ("morning", "pagi"), ("money", "uang"), ("friend", "teman|kawan")],
}
W = ["apple", "river", "table", "cloud", "horse", "window", "garden", "pencil", "engine", "forest", "bottle", "candle",
     "doctor", "island", "mirror", "planet", "rabbit", "silver", "tiger", "violin", "basket", "bridge", "castle", "dragon",
     "farmer", "hammer", "jacket", "ladder", "monkey", "orange", "pepper", "rocket", "saddle", "tunnel", "wallet", "yellow",
     "butter", "coffee", "dinner", "finger", "ticket"]
_r, _pairs = Rng(2026), []
while len(_pairs) < 40:
    a, b = W[_r.int(0, len(W) - 1)], W[_r.int(0, len(W) - 1)]
    if a != b and (a, b) not in _pairs:
        _pairs.append((a, b))
TASKS["kata-kedua"] = [(f"{a} {b}", b) for a, b in _pairs]
KS, SEEDS, BATCH = [0, 1, 2, 4, 8], 2, 32


def commit(repo: str) -> str | None:
    """Hash commit revisi main di cache Hugging Face lokal (berkas refs/main), tanpa jaringan."""
    ref = Path(hf_constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def build(task: str, i: int, k: int, seed: int) -> str:
    """Prompt untuk item i dengan k contoh dari 39 item lain (urutan acak mulberry32, deterministik)."""
    items = TASKS[task]
    others = [j for j in range(len(items)) if j != i]
    rr = Rng(100000 * (seed + 1) + 1000 * k + i)
    for a in range(len(others) - 1, 0, -1):          # Fisher–Yates
        b = rr.int(0, a)
        others[a], others[b] = others[b], others[a]
    lines = [f"{items[j][0]} => {items[j][1].split('|')[0]}" for j in others[:k]]
    return "\n".join(lines + [f"{items[i][0]} =>"])


def score_batch(model, tok, jobs: list[tuple[str, str]]) -> list[tuple[bool, float, bool]]:
    """Teacher forcing: prompt + " " + jawaban dalam satu forward; lm_head hanya di posisi yang memprediksi jawaban."""
    seqs, spans = [], []
    for prompt, gold in jobs:
        p = tok.encode(prompt, add_special_tokens=False)
        g = tok.encode(" " + gold, add_special_tokens=False)      # spasi di depan: penting untuk BPE byte-level
        seqs.append(p + g); spans.append((len(p), g))
    L = max(map(len, seqs))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(seqs), L), pad)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for n, s in enumerate(seqs):                     # padding kanan: posisi jawaban tidak bergeser
        ids[n, :len(s)] = torch.tensor(s); att[n, :len(s)] = 1
    out = []
    with torch.inference_mode():
        h = model.base_model(input_ids=ids, attention_mask=att).last_hidden_state   # GPT-2: .transformer, Llama: .model
        for n, (lp, g) in enumerate(spans):
            pos = torch.arange(lp - 1, lp - 1 + len(g))                   # logit di posisi t memprediksi token t+1
            rows = torch.log_softmax(model.lm_head(h[n, pos]).float(), dim=-1)
            gt = torch.tensor(g)
            out.append((bool((rows.argmax(-1) == gt).all()), float(rows[torch.arange(len(g)), gt].sum()),
                        bool(rows[0].argmax() == g[0])))
    return out


def boot(per_item: list[float], B: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    a = np.array(per_item)
    m = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def kurva(model, tok, task: str) -> list[dict]:
    items, res_k = TASKS[task], []
    for k in KS:
        seeds = [0] if k == 0 else list(range(SEEDS))
        jobs = [(i, s, build(task, i, k, s), g) for i in range(len(items)) for s in seeds for g in items[i][1].split("|")]
        order = sorted(range(len(jobs)), key=lambda q: len(jobs[q][2]))   # urut panjang → padding sedikit
        res = [None] * len(jobs)
        for b0 in range(0, len(order), BATCH):
            idx = order[b0:b0 + BATCH]
            for q, r in zip(idx, score_batch(model, tok, [(jobs[q][2], jobs[q][3]) for q in idx])):
                res[q] = r
        best = {}
        for (i, s, _, _g), (ok, lp, f1) in zip(jobs, res):                  # jawaban ganda: ambil yang terbaik
            o = best.get((i, s), (False, -1e9, False))
            best[(i, s)] = (o[0] or ok, max(o[1], lp), o[2] or f1)
        acc = [np.mean([best[(i, s)][0] for s in seeds]) for i in range(len(items))]
        lps = [np.mean([best[(i, s)][1] for s in seeds]) for i in range(len(items))]
        fst = [np.mean([best[(i, s)][2] for s in seeds]) for i in range(len(items))]
        lo, hi = boot(acc)
        res_k.append({"k": k, "akurasi": round(float(np.mean(acc)), 4), "ci95": [round(lo, 4), round(hi, 4)],
                      "akurasi_token_pertama": round(float(np.mean(fst)), 4), "logprob_jawaban": round(float(np.mean(lps)), 3),
                      "n_prompt": len(items) * len(seeds)})
    return res_k


def contoh(model, tok, task: str) -> list[dict]:
    """Keluaran greedy 6 token untuk item 0–2 (prompt nyata yang ditampilkan lab)."""
    ex = []
    for i in (0, 1, 2):
        for k in KS:
            prompt = build(task, i, k, 0)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
            ex.append({"item": i, "k": k, "prompt": prompt, "keluaran": tok.decode(g[0, enc["input_ids"].shape[1]:]),
                       "acuan": TASKS[task][i][1]})
    return ex


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else "openai-community/gpt2"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(TASKS)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo).eval()
    entry = {"repo": repo, "sha": commit(repo), "license": LISENSI.get(repo),
             "n_param": sum(p.numel() for p in model.parameters()), "kurva": {}, "contoh": {}}
    for task in only:
        entry["kurva"][task] = kurva(model, tok, task)
        entry["contoh"][task] = contoh(model, tok, task)
        print(repo, task, [(c["k"], c["akurasi"], c["ci95"]) for c in entry["kurva"][task]], f"{time.time() - t0:.0f} s",
              file=sys.stderr)
    entry["detik"] = round(time.time() - t0, 1)
    out = {"_sumber": "inferensi CPU code/icl_cpu.py; tugas buatan sendiri", "_tanggal": time.strftime("%Y-%m-%d"),
           "versi": {"transformers": transformers.__version__, "torch": torch.__version__, "python": platform.python_version()},
           "protokol": {"format": "baris 'X => Y', tanpa deskripsi tugas; k contoh diambil acak (mulberry32, Fisher-Yates) dari 39 item lain",
                        "k": KS, "seed_per_item": SEEDS, "n_item_per_tugas": 40,
                        "skor": "benar bila greedy (argmax) menghasilkan seluruh token jawaban acuan (teacher forcing); jawaban ganda dipisah '|'",
                        "ci": "bootstrap persentil 95% atas item (2000 resample, numpy default_rng(0))"},
           "tugas": {t: [list(x) for x in TASKS[t]] for t in only}, "model": entry}
    name = repo.split("/")[-1] + "_" + "-".join(only)
    path = Path(__file__).resolve().parent / "out" / f"icl_{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ditulis:", path.name, f"({entry['detik']} s)", file=sys.stderr)


if __name__ == "__main__":
    main()
