"""datasets_luring.py — datasets 5.x tanpa internet: load_dataset("text"), map batched, streaming, shuffle (M15). [dijalankan]

Semua berkas dibuat di folder sementara; cache Arrow juga di sana (tidak menyentuh cache bersama).
Perubahan besar yang diperlihatkan:
  - datasets 4.0.0 (9 Jul 2025): dataset script dan `trust_remote_code` dihapus; `ds["kolom"]` mengembalikan objek Column.
  - datasets 5.0.0 (5 Jun 2026): IterableDataset.shuffle mengisi buffer dari beberapa shard sekaligus
    (`max_buffer_input_shards=10`); perilaku lama = `max_buffer_input_shards=1`.
Catatan mesin kursus: `import datasets` bisa menunggu lama karena antrean slot torch venv; jalankan di latar.

Jalankan dari folder modul:  ..\\..\\.work\\venv\\Scripts\\python.exe code\\datasets_luring.py
"""
from __future__ import annotations

import inspect
import os
import tempfile
import time

t0 = time.perf_counter()
import datasets                                                     # noqa: E402
from datasets import load_dataset                                   # noqa: E402

datasets.disable_progress_bars()                                    # keluaran bersih (tanpa bilah tqdm)
t_import = time.perf_counter() - t0


def main() -> None:
    print("datasets", datasets.__version__, f"| import {t_import:.1f} s")
    print("load_dataset punya trust_remote_code?", "trust_remote_code" in inspect.signature(load_dataset).parameters)
    with tempfile.TemporaryDirectory() as tmp:
        cache = os.path.join(tmp, "cache")
        a, b = os.path.join(tmp, "a.txt"), os.path.join(tmp, "b.txt")
        with open(a, "w", encoding="utf-8") as f:
            f.write("budi makan nasi di rumah .\nsari membaca buku .\n\nhewan budi adalah anjing .\n")
        with open(b, "w", encoding="utf-8") as f:
            f.write("dua tambah tiga sama dengan lima .\nkucing itu tidur di dapur .\n")

        ds = load_dataset("text", data_files={"train": [a, b]}, split="train", cache_dir=cache)
        print("\n1) load_dataset('text'):", type(ds).__name__, ds.num_rows, "baris |", ds.column_names, "| baris ke-2:", ds[2])
        ds2 = ds.map(lambda batch: {"n_kata": [len(t.split()) for t in batch["text"]]}, batched=True, batch_size=2)
        print("2) map(batched=True):", ds2.column_names, "| n_kata =", list(ds2["n_kata"]), "| tipe ds2['n_kata']:", type(ds2["n_kata"]).__name__)

        # empat berkas → IterableDataset dengan 4 shard (satu shard per berkas)
        files = []
        for s in range(4):
            p = os.path.join(tmp, f"shard{s}.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(str(i) for i in range(5 * s, 5 * s + 5)) + "\n")
            files.append(p)
        st = load_dataset("text", data_files=files, split="train", streaming=True, cache_dir=cache)
        print("\n3) streaming:", type(st).__name__, "| n_shards =", st.num_shards)
        urut = lambda it: [int(x["text"]) for x in it]               # noqa: E731
        print("   tanpa shuffle         :", urut(st))
        baru = st.shuffle(seed=42, buffer_size=4)
        lama = st.shuffle(seed=42, buffer_size=4, max_buffer_input_shards=1)
        print("   shuffle bawaan (5.x)  :", urut(baru))
        print("   max_buffer_input_shards=1:", urut(lama))
        print("   seed sama → urutan sama:", urut(baru) == urut(st.shuffle(seed=42, buffer_size=4)))
        baru.set_epoch(1)
        print("   set_epoch(1)          :", urut(baru))
    print(f"\nwaktu total {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
