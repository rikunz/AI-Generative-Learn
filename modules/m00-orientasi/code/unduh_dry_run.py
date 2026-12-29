"""Lihat rencana unduhan Hugging Face tanpa mengunduh (dry run) — M00 §6 (s-setup).

Tingkat verifikasi: [dijalankan] di venv kursus (huggingface_hub 2.8.0), 24 Des 2026. Butuh internet;
yang diambil hanya metadata berkas, bukan bobot. Cache berada di HF_HOME/hub.

Setara CLI:  hf download karpathy/tinyllamas stories260K/stories260K.bin stories260K/tok512.bin --dry-run
Jalankan dari folder ini:  python unduh_dry_run.py
"""
from huggingface_hub import constants, snapshot_download

print("cache hub:", constants.HF_HUB_CACHE)
rencana = snapshot_download("karpathy/tinyllamas", allow_patterns=["stories260K/*"], dry_run=True)
print(type(rencana).__name__, len(rencana))
for f in rencana:
    print(f"{f.filename:<32}{f.file_size:>12,} byte  akan diunduh: {f.will_download}")
print(f"total {sum(f.file_size for f in rencana):,} byte")
