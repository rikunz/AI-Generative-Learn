"""M25 · lab-scratchpad — penjumlahan n digit dengan dan tanpa coretan (scratchpad) pada model kecil di CPU.

[dijalankan] Inferensi saja (greedy, tanpa training). Model: Qwen/Qwen2.5-0.5B (base, Apache-2.0),
snapshot 060db6499f32faf8b98477b0a26969ef7d8b9987, dibaca dari cache Hugging Face lokal (HF_HUB_OFFLINE=1).

Protokol sama persis dengan pengukuran riset R25 (24 Des 2026), supaya hasilnya bisa dicocokkan:
- soal: a, b seragam n digit dari random.Random(100 + n); 30 soal per (n, format);
- contoh few-shot: 4 soal n digit dari random.Random(7000 + n), sama untuk kedua format;
- format "direct": "Q: a + b\\nA: c"; format "state": coretan pembawa-state gaya Nye dkk. 2021
  ("sisa_a + sisa_b | x+y+carry=s | carry c | result r"), lalu "A: c";
- penilaian: bilangan pertama sesudah "A:" sama dengan a + b; interval Wilson 95%.

Satu proses mengerjakan satu potongan (--start/--count) supaya tetap di bawah ±3 menit di mesin kursus.
Pemakaian (dari folder modul):
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\scratchpad_cpu.py --n 2 --fmt direct --start 0 --count 10
  ..\\..\\.work\\venv\\Scripts\\python.exe code\\scratchpad_cpu.py --aggregate code/out/scratchpad_rerun.jsonl
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"   # snapshot yang sama dengan riset R25
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "out", "scratchpad_rerun.jsonl")

HEADER = {
    "state": "Add the numbers. Remove the last digit of each number, add, keep the carry.\n\n",
    "direct": "Add the numbers.\n\n",
}


def make_pair(rng, n):
    """Dua bilangan seragam tepat n digit."""
    lo, hi = (0, 9) if n == 1 else (10 ** (n - 1), 10 ** n - 1)
    return rng.randint(lo, hi), rng.randint(lo, hi)


def state_lines(a, b):
    """Coretan pembawa-state: tiap baris membuang digit paling kanan kedua bilangan,
    menjumlahkannya dengan carry, lalu menempelkan digit hasil di depan 'result'.
    Semua operasi lokal: baca satu digit, salin awalan, tambah satu angka."""
    sa, sb, carry, res, lines = str(a), str(b), 0, "", []
    while sa or sb:
        x = int(sa[-1]) if sa else 0
        y = int(sb[-1]) if sb else 0
        sa, sb = sa[:-1], sb[:-1]
        t = x + y + carry
        lines.append(f"{sa or '_'} + {sb or '_'} | {x}+{y}+{carry}={t} | carry {t // 10} | result {str(t % 10) + res}")
        carry, res = t // 10, str(t % 10) + res
    return lines


def example_block(a, b, fmt):
    if fmt == "state":
        return f"Q: {a} + {b}\n" + "\n".join(state_lines(a, b)) + f"\nA: {a + b}\n"
    return f"Q: {a} + {b}\nA: {a + b}\n"


def build_prompt(a, b, shots, fmt):
    p = HEADER[fmt] + "\n".join(example_block(x, y, fmt) for x, y in shots) + "\n"
    return p + f"Q: {a} + {b}\n" + ("A:" if fmt == "direct" else "")


def parse(gen, fmt):
    """Potong di blok berikutnya, lalu ambil bilangan jawaban."""
    cut = re.split(r"\n\n|\nQ:", gen)[0]
    m = re.match(r"\s*(\d+)", cut) if fmt == "direct" else re.search(r"A:\s*(\d+)", cut)
    return (int(m.group(1)) if m else None), cut


def step_stats(cut, a, b):
    """Jumlah baris coretan yang sama persis dengan baris acuan pada posisi yang sama."""
    ref = state_lines(a, b)
    got = [ln.strip() for ln in cut.split("\n") if "| result" in ln]
    return sum(1 for i, g in enumerate(got) if i < len(ref) and g == ref[i]), len(ref)


def carry_chain(a, b):
    """Panjang rantai carry berturut-turut terpanjang (untuk analisis kesalahan)."""
    sa, sb = str(a)[::-1], str(b)[::-1]
    carry = run = best = 0
    for k in range(max(len(sa), len(sb))):
        x = int(sa[k]) if k < len(sa) else 0
        y = int(sb[k]) if k < len(sb) else 0
        carry = (x + y + carry) // 10
        run = run + 1 if carry else 0
        best = max(best, run)
    return best


def wilson(k, n, z=1.959964):
    """Interval Wilson 95%: lebih jujur daripada p ± 1,96·se untuk n kecil dan p dekat 0 atau 1."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_mixed(name, revision):
    """Bobot disimpan bf16 (hemat memori), semua hitungan fp32.
    Alasan (riset R25): fp32 penuh ±2 GB melewati batas proses 3 GB mesin kursus, bf16 murni sangat lambat di CPU ini."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16)
    for _, prm in model.named_parameters():
        if prm.dim() == 1:
            prm.data = prm.data.float()                      # RMSNorm dan bias → fp32
    emb = model.get_input_embeddings()
    emb.forward = lambda ids: F.embedding(ids, emb.weight).float()
    W = emb.weight.data.float()                              # lm_head terikat (tied) → salinan fp32
    head = model.get_output_embeddings()
    head.forward = lambda x: F.linear(x, W)

    def make_fwd(m):
        return lambda x: F.linear(x, m.weight.float(), m.bias)
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and m is not head:
            m.forward = make_fwd(m)                          # bobot bf16 → fp32 tepat saat dipakai
    return model


def run_chunk(args):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(0)
    n = args.n
    shots_rng = random.Random(7000 + n)
    shots = [make_pair(shots_rng, n) for _ in range(args.shots)]
    test_rng = random.Random(100 + n)
    probs = [make_pair(test_rng, n) for _ in range(args.trials)]
    probs = probs[args.start:args.start + args.count] if args.count else probs

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_mixed(MODEL, REVISION).eval()
    max_new = {"direct": n + 4, "state": n * (2 * n + 24) + 12}[args.fmt]

    t0 = time.time()
    correct, gen_tokens, step_ok, step_ref, examples, per = 0, 0, 0, 0, [], []
    for i in range(0, len(probs), args.batch):
        chunk = probs[i:i + args.batch]
        enc = tok([build_prompt(a, b, shots, args.fmt) for a, b in chunk], return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        for (a, b), ids in zip(chunk, new):
            pred, cut = parse(tok.decode(ids, skip_special_tokens=True), args.fmt)
            ok = pred == a + b
            correct += ok
            ng = len(tok(cut)["input_ids"])
            gen_tokens += ng
            per.append([a, b, pred, int(ok), carry_chain(a, b), ng])
            if args.fmt == "state":
                so, sr = step_stats(cut, a, b)
                step_ok += so
                step_ref += sr
            if len(examples) < 3:
                examples.append({"a": a, "b": b, "target": a + b, "pred": pred, "text": cut[:400]})
    rec = {
        "model": MODEL, "revision": REVISION, "n_digits": n, "format": args.fmt, "start": args.start,
        "shots": shots, "trials": len(probs), "correct": correct,
        "mean_gen_tokens": round(gen_tokens / len(probs), 2),
        "step_ok": step_ok, "step_ref": step_ref, "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__, "examples": examples, "per_problem": per,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"n={n} fmt={args.fmt} start={args.start}: {correct}/{len(probs)} benar, "
          f"token rata-rata {rec['mean_gen_tokens']}, {rec['seconds']} s")


def aggregate(path, sidecar=None):
    """Gabungkan potongan menjadi sel (format, n) dan bandingkan dengan sidecar riset bila ada."""
    agg = defaultdict(lambda: {"k": 0, "n": 0, "tok": 0.0, "so": 0, "sr": 0, "starts": set()})
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        a = agg[(r["format"], r["n_digits"])]
        if r["start"] in a["starts"]:
            continue                                         # potongan ganda (dijalankan dua kali) dihitung sekali
        a["starts"].add(r["start"])
        a["k"] += r["correct"]
        a["n"] += r["trials"]
        a["tok"] += r["mean_gen_tokens"] * r["trials"]
        a["so"] += r["step_ok"]
        a["sr"] += r["step_ref"]
    ref = {}
    if sidecar and os.path.exists(sidecar):
        for c in json.load(open(sidecar, encoding="utf-8"))["scratchpad_kurva"]["cells"]:
            ref[(c["format"], c["n_digits"])] = c
    for key in sorted(agg):
        a = agg[key]
        lo, hi = wilson(a["k"], a["n"])
        line = (f"{key[0]:6s} n={key[1]:2d}: {a['k']}/{a['n']} = {a['k'] / a['n']:.4f} "
                f"[Wilson {lo:.4f}; {hi:.4f}] token {a['tok'] / a['n']:.1f}")
        if a["sr"]:
            line += f" langkah {a['so'] / a['sr']:.4f}"
        if key in ref:
            c = ref[key]
            same = c["benar"] == a["k"] and c["soal"] == a["n"]
            line += f" | riset: {c['benar']}/{c['soal']} {'COCOK' if same else 'BEDA'}"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int)
    ap.add_argument("--fmt", choices=["direct", "state"])
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--aggregate", metavar="JSONL")
    ap.add_argument("--sidecar", default=os.path.join(HERE, "..", "..", "..", "research", "data", "R25-reasoning.json"))
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args.aggregate, args.sidecar)
    elif args.n and args.fmt:
        run_chunk(args)
    else:
        ap.print_help()
        sys.exit(2)
