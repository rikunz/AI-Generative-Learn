"""mrope_ids.py — ID posisi M-RoPE (t, h, w) untuk deret teks + gambar, ditulis dari nol. [dijalankan]

Aturan (Qwen2-VL / Qwen3.5, setara Qwen3_5Model.get_rope_index di transformers 5.27.1):
  - token teks   : t = h = w = indeks berikutnya (setara RoPE 1D)
  - token gambar : t = awal, h = awal + baris, w = awal + kolom (kisi sesudah gabung 2 x 2)
  - teks sesudah gambar mulai dari (ID maksimum sejauh ini + 1)
Riset R34 menjalankan get_rope_index resmi untuk contoh yang sama; keluarannya dicocokkan di bawah.

Pemakaian: python code/mrope_ids.py
"""


def mrope_ids(segmen):
    """segmen: list ('teks', n) atau ('gambar', gh, gw). Kembalikan tiga list t, h, w."""
    t, h, w = [], [], []
    nxt = 0
    for s in segmen:
        if s[0] == "teks":
            for _ in range(s[1]):
                t.append(nxt); h.append(nxt); w.append(nxt)
                nxt += 1
        else:
            _, gh, gw = s
            for r in range(gh):
                for c in range(gw):
                    t.append(nxt); h.append(nxt + r); w.append(nxt + c)
            nxt += max(gh, gw)                       # = (ID maksimum di blok gambar) + 1
    return t, h, w


if __name__ == "__main__":
    # 3 token teks, <vision_start>, 6 token gambar (kisi patch 4 x 6 -> 2 x 3 sesudah gabung 2 x 2), <vision_end>, 2 token teks
    t, h, w = mrope_ids([("teks", 4), ("gambar", 2, 3), ("teks", 3)])
    print("t:", t); print("h:", h); print("w:", w)
    riset = ([0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8, 9], [0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 7, 8, 9], [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9])
    print("sama dengan get_rope_index resmi (R34):", (t, h, w) == riset, "| rope_deltas =", max(t + h + w) + 1 - len(t))
    # gambar Full HD di Qwen3.5: 1920 x 1088 -> kisi token 34 x 60
    t2, h2, w2 = mrope_ids([("teks", 1), ("gambar", 34, 60), ("teks", 1)])
    print(f"gambar 34 x 60 = {34 * 60} token: ID posisi dipakai gambar = {t2[-1] - t2[0] - 1}, teks sesudahnya mulai dari ID {t2[-1]}")
