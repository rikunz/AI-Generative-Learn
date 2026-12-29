"""Angka contoh M09: attention aditif, dot, general, concat, dan regresi Nadaraya–Watson [dijalankan].

Semua angka di bagian s-bahdanau, s-luong, dan s-cara-pandang (serta vektor uji
lab-attention-aditif dan lab-kernel-attention) berasal dari skrip ini. Numpy saja, < 1 detik.

Jalankan dari folder modul:
    ..\\..\\.work\\venv\\Scripts\\python.exe code\\angka_attention.py
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(z):
    """Softmax stabil: kurangi nilai maksimum dulu supaya exp tidak meluap."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


# --- Contoh tangan: tiga anotasi encoder berdimensi 2 ---
H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # h1 "Kucing", h2 "hitam", h3 "itu"
s = np.array([0.5, -1.0])                             # s_{i-1}: state decoder sebelumnya
W = np.eye(2)                                         # W_a (proyeksi query)
U = np.array([[2.0, 0.0], [0.0, 1.0]])                # U_a (proyeksi anotasi)
v = np.array([1.0, -1.0])                             # v_a (vektor skor)

print("== Bahdanau (aditif): e_j = v^T tanh(W s + U h_j) ==")
Ws = W @ s
print("W s =", Ws)
e = []
for j, h in enumerate(H, 1):
    Uh = U @ h
    z = Ws + Uh
    t = np.tanh(z)
    e.append(v @ t)
    print(f"j={j}: U h = {Uh}, z = {z}, tanh z = {t}, e = {e[-1]:.4f}")
e = np.array(e)
alpha = softmax(e)
print("exp(e) =", np.exp(e), "jumlah", round(np.exp(e).sum(), 3))
print("alpha =", alpha, "| jumlah", alpha.sum())
print("c =", alpha @ H)

print("\n== Luong pada vektor yang sama (q = s diperlakukan sebagai h_t) ==")
dot = H @ s
print("dot     : skor", dot, "alpha", softmax(dot), "c", softmax(dot) @ H)
Wg = np.array([[1.0, 0.5], [0.0, 2.0]])
gen = np.array([s @ Wg @ h for h in H])
print("general : skor", gen, "alpha", softmax(gen), "c", softmax(gen) @ H)
Wc = np.hstack([W, U])                                # concat dengan W_a = [W | U]
con = np.array([v @ np.tanh(Wc @ np.concatenate([s, h])) for h in H])
print("concat  : skor", con, "alpha", softmax(con), "(identik dengan aditif)")
sd = dot / np.sqrt(2)
print("scaled dot (pratinjau M10): skor", sd, "alpha", softmax(sd))

print("\n== Uji tepi skor dot ==")
for q in (np.array([0.0, 0.0]), np.array([5.0, -10.0])):
    a = softmax(H @ q)
    print("s =", q, "-> alpha", np.array2string(a, precision=7), "c", a @ H)

print("\n== Nadaraya–Watson: y_hat = sum softmax(-(q - x_i)^2 / 2 sigma^2) y_i ==")
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
for q, sig in [(2.6, 0.5), (2.6, 1.0), (2.6, 0.1), (2.6, 100.0), (4.5, 0.5)]:
    sc = -(q - x) ** 2 / (2 * sig ** 2)
    w = softmax(sc)
    print(f"q={q}, sigma={sig}: skor={np.round(sc, 4)}, bobot={np.round(w, 4)}, y_hat={w @ y:.4f}")

# Jembatan ke dot product: -(q-k)^2/2s^2 = qk/s^2 - q^2/2s^2 - k^2/2s^2 ; suku q^2 hilang di softmax
q, sig = 2.6, 0.5
w1 = softmax(-(q - x) ** 2 / (2 * sig ** 2))
w2 = softmax(q * x / sig ** 2 - x ** 2 / (2 * sig ** 2))
w3 = softmax(q * x / sig ** 2)                        # dot saja, tanpa bias kunci
print("selisih maks bobot (kuadrat vs dot + bias kunci):", np.abs(w1 - w2).max())
print("dot saja (tanpa -k^2/2s^2): bobot", np.round(w3, 4), "y_hat", round(float(w3 @ y), 4))
print("kuis 6: titik (1,2) dan (3,6), q = 2 ->", softmax(-(2 - np.array([1.0, 3.0])) ** 2 / 2) @ np.array([2.0, 6.0]))
