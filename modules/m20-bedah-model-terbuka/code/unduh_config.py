r"""Ambil config.json, metadata API Hub, dan (opsional) ringkasan header safetensors TANPA mengunduh bobot.

Modul M20 · tingkat verifikasi: [dijalankan].
Pemakaian (dari folder code/):
    python unduh_config.py                      # semua preset: config + model_info → konfig/<id>.json
    python unduh_config.py --header             # + header safetensors (HTTP range) → konfig/<id>.header.json
    python unduh_config.py --ids gpt2-small,gpt-oss-20b --header

Yang diunduh hanya berkas kecil: config.json (ke cache HF_HOME) dan header JSON tiap berkas .safetensors
(beberapa ratus KB lewat HTTP range). Bobot tidak pernah diunduh. Hasil disimpan per model di code/konfig/
supaya skrip bedah_*.py bisa dijalankan ulang tanpa jaringan.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "konfig"

# id preset → (repo resmi, repo tempat config dibaca bila repo resmi gated)
PRESET: dict[str, tuple[str, str | None]] = {
    "gpt2-small": ("openai-community/gpt2", None),
    "mixtral-8x7b": ("mistralai/Mixtral-8x7B-v0.1", None),
    "mistral-7b-v0.3": ("mistralai/Mistral-7B-v0.3", None),
    "llama-3.1-8b": ("meta-llama/Llama-3.1-8B", "unsloth/Meta-Llama-3.1-8B"),  # resmi gated → config dari mirror
    "olmoe-1b-7b": ("allenai/OLMoE-1B-7B-0924", None),
    "smollm2-135m": ("HuggingFaceTB/SmolLM2-135M", None),
    "deepseek-v3": ("deepseek-ai/DeepSeek-V3", None),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", None),
    "qwen3-30b-a3b": ("Qwen/Qwen3-30B-A3B", None),
    "kimi-k2-instruct": ("moonshotai/Kimi-K2-Instruct", None),
    "gpt-oss-20b": ("openai/gpt-oss-20b", None),
    "qwen3.5-397b-a17b": ("Qwen/Qwen3.5-397B-A17B", None),
    "gemma-4-31b-it": ("google/gemma-4-31B-it", None),
    "gemma-4-e2b-it": ("google/gemma-4-E2B-it", None),
    "deepseek-v4-flash": ("deepseek-ai/DeepSeek-V4-Flash", None),
    "kimi-k3": ("moonshotai/Kimi-K3", None),
    "minimax-m3": ("MiniMaxAI/MiniMax-M3", None),
    "mistral-large-4": ("mistralai/Mistral-Large-4-1T-A52B", None),
    "glm-5.4": ("zai-org/GLM-5.4", None),
    "qwen4-35b-a3b": ("Qwen/Qwen4-35B-A3B", None),
    "deepseek-v4.1-flash-1214": ("deepseek-ai/DeepSeek-V4.1-Flash-1214", None),
    "nemotron-cascade-3-30b-a3b": ("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", None),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", None),
}
# model yang header-nya dipakai skrip bedah (sisanya cukup config + API)
HEADER_IDS = ["gpt2-small", "qwen3-0.6b", "gpt-oss-20b", "gemma-4-e2b-it", "kimi-k2-instruct",
              "qwen4-35b-a3b", "deepseek-v4-flash", "deepseek-v4.1-flash-1214", "qwen3.8-27b"]


def retry(fn, *a, tries=3, wait=2.0, **kw):
    """Hub kadang memutus koneksi (WinError 10054 teramati saat riset): ulangi dengan jeda."""
    for k in range(tries):
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            if k == tries - 1 or "401" in str(e) or "Gated" in type(e).__name__:
                raise
            time.sleep(wait)


def ambil_config(pid: str) -> dict:
    from huggingface_hub import hf_hub_download, model_info

    repo, cfg_repo = PRESET[pid]
    path = retry(hf_hub_download, cfg_repo or repo, "config.json")   # path lokal di cache HF_HOME
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    mi = retry(model_info, repo, expand=["safetensors", "cardData", "gated", "createdAt", "lastModified", "sha"])
    card = mi.card_data or {}
    st = mi.safetensors
    return {
        "id": pid, "repo": repo, "config_repo": cfg_repo or repo,
        "tanggal_unduh": dt.date.today().isoformat(),
        "sha": mi.sha, "created_at": str(mi.created_at)[:10], "last_modified": str(mi.last_modified)[:10],
        "license": card.get("license"), "license_name": card.get("license_name"), "gated": mi.gated,
        "safetensors_total": st.total if st else None,
        "safetensors_parameters": dict(st.parameters) if st else None,
        "config": cfg,
    }


def pola_nama(name: str) -> str:
    """Ganti setiap indeks angka dengan N: model.layers.12.mlp.experts.7.w1 → model.layers.N.mlp.experts.N.w1"""
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "N", name)


def ambil_header(pid: str) -> dict:
    """Header safetensors semua shard, diringkas per (pola nama, dtype, shape) → jumlah tensor."""
    from huggingface_hub import get_safetensors_metadata

    repo, _ = PRESET[pid]
    meta = retry(get_safetensors_metadata, repo)
    grup: dict[tuple, int] = {}
    n_tensor = 0
    for fm in meta.files_metadata.values():
        for name, ti in fm.tensors.items():
            key = (pola_nama(name), ti.dtype, tuple(ti.shape))
            grup[key] = grup.get(key, 0) + 1
            n_tensor += 1
    rows = sorted(([k[0], k[1], list(k[2]), c] for k, c in grup.items()), key=lambda r: r[0])
    return {"id": pid, "repo": repo, "tanggal_unduh": dt.date.today().isoformat(), "n_tensor": n_tensor,
            "parameter_count_fisik": dict(meta.parameter_count), "grup": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", default="", help="daftar id dipisah koma (default: semua)")
    ap.add_argument("--header", action="store_true", help="ambil juga ringkasan header safetensors")
    a = ap.parse_args(argv)
    ids = [s for s in a.ids.split(",") if s] or list(PRESET)
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    print(f"{'id':28s} {'safetensors.total':>19s}  {'lisensi':18s} {'gated':6s} sha")
    for pid in ids:
        rec = ambil_config(pid)
        (OUT / f"{pid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        tot = f"{rec['safetensors_total']:,}" if rec["safetensors_total"] else "None"
        lic = rec["license"] if rec["license"] != "other" else f"other/{rec['license_name']}"
        print(f"{pid:28s} {tot:>19s}  {str(lic):18s} {str(rec['gated']):6s} {rec['sha'][:7]}")
        if a.header and pid in HEADER_IDS:
            h = ambil_header(pid)
            (OUT / f"{pid}.header.json").write_text(json.dumps(h, ensure_ascii=False), encoding="utf-8")
            print(f"{'':28s} header: {h['n_tensor']:,} tensor, fisik per dtype {h['parameter_count_fisik']}")
    print(f"selesai {len(ids)} model dalam {time.time() - t0:.1f} detik; tanpa unduhan bobot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
