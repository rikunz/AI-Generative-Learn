"""muat_gpt2.py — memuat bobot GPT-2 124M resmi (openai-community/gpt2) ke kelas GPT kursus, lalu mencocokkan
logitnya dengan transformers.GPT2LMHeadModel pada tiga kalimat.

Tingkat verifikasi: [dijalankan] (inferensi CPU, ±15 detik; puncak RAM ±1,1 GB). Modul: M13, bagian s-muat-gpt2.
Jalankan dari folder modules/m13-gpt-dari-nol/code/:
    python muat_gpt2.py
Unduhan pertama: model.safetensors 548 MB ke cache HF (bila belum ada).
Urutan sengaja: model kursus dimuat dan dihitung dulu, lalu dihapus, baru model transformers dimuat (hemat RAM).
"""
import gc
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if "HF_HOME" not in os.environ and (ROOT / ".work" / "cache" / "hf").exists():
    os.environ["HF_HOME"] = str(ROOT / ".work" / "cache" / "hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(ROOT / "project"))

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoTokenizer, GPT2LMHeadModel  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

from llm_mini.model import CONFIGS, GPT, load_hf_gpt2_state  # noqa: E402

torch.set_num_threads(4)
hf_logging.disable_progress_bar()                                       # keluaran bersih tanpa bilah kemajuan
TEKS = ["Hello, my name is", "The capital of Indonesia is", "Saya suka makan nasi goreng"]
POLA = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "generation_config.json"]


def snapshot():
    try:
        return snapshot_download("openai-community/gpt2", allow_patterns=POLA, local_files_only=True)
    except Exception:
        return snapshot_download("openai-community/gpt2", allow_patterns=POLA)


def main():
    snap = snapshot()
    tok = AutoTokenizer.from_pretrained(snap)
    ids = [tok(t)["input_ids"] for t in TEKS]

    hf_sd = load_file(os.path.join(snap, "model.safetensors"))          # 160 tensor termasuk buffer
    total = sum(v.numel() for v in hf_sd.values())
    print(f"safetensors: {len(hf_sd)} tensor, {total:,} angka | h.0.attn.c_attn.weight {tuple(hf_sd['h.0.attn.c_attn.weight'].shape)}"
          f" | h.0.attn.bias {tuple(hf_sd['h.0.attn.bias'].shape)}")
    model = GPT(CONFIGS["gpt2-small"])
    rep = load_hf_gpt2_state(model, hf_sd)                              # transpose Conv1D, lewati buffer mask
    print(f"own num_params {model.num_params():,} | lm_head berbagi dengan wte: "
          f"{model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()}")
    print(f"muat: {rep['disalin']} disalin, {rep['ditranspos']} ditranspos, {len(rep['dilewati'])} buffer dilewati")
    del hf_sd
    gc.collect()
    model.eval()
    with torch.inference_mode():
        own = [model(torch.tensor([x]))[0][0].clone() for x in ids]
    del model
    gc.collect()

    hf = GPT2LMHeadModel.from_pretrained(snap).eval()                   # attention default: sdpa
    print(f"hf num_parameters {hf.num_parameters():,} | {type(hf.transformer.h[0].attn.c_attn).__name__} weight "
          f"{tuple(hf.transformer.h[0].attn.c_attn.weight.shape)} | attn impl: {hf.config._attn_implementation} | "
          f"state_dict {len(hf.state_dict())} kunci")
    with torch.inference_mode():
        for t, x, o in zip(TEKS, ids, own):
            lg = hf(torch.tensor([x])).logits[0]
            d = (lg - o).abs()
            sama = bool(torch.equal(lg.argmax(-1), o.argmax(-1)))
            top = torch.topk(torch.softmax(lg[-1], -1), 3)
            t3 = ", ".join(f"{tok.decode([int(i)])!r} {float(p):.4f}" for p, i in zip(top.values, top.indices))
            print(f"{t!r:30} max|d| {float(d.max()):.2e}  argmax sama: {sama}  top-3: {t3}")


if __name__ == "__main__":
    main()
