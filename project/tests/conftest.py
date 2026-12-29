"""Konfigurasi pytest proyek: tambahkan project/ ke sys.path agar `import llm_mini` berjalan tanpa instalasi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
