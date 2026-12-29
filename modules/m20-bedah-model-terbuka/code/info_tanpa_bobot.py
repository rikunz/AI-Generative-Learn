r"""Ambil config.json dan metadata sebuah model tanpa mengunduh bobot (contoh di Bagian 20.1).

Modul M20 · tingkat verifikasi: [dijalankan] · butuh jaringan ke huggingface.co (berkas config ±800 byte).
"""
import json

from huggingface_hub import hf_hub_download, model_info

p = hf_hub_download("HuggingFaceTB/SmolLM2-135M", "config.json")          # path lokal (str)
cfg = json.load(open(p, encoding="utf-8"))
dr = hf_hub_download("HuggingFaceTB/SmolLM2-135M", "model.safetensors", dry_run=True)
mi = model_info("HuggingFaceTB/SmolLM2-135M",
                expand=["safetensors", "cardData", "gated", "createdAt", "sha"])
print(type(p).__name__, sorted(cfg)[:3])
print(type(dr).__name__, dr.file_size, dr.will_download)
print(mi.safetensors.total, mi.safetensors.parameters, mi.card_data.get("license"), mi.gated, mi.created_at, mi.sha[:7])
