"""mlp_dari_nol.py — forward pass MLP dengan NumPy saja (M04).

Isi:
  1. satu fully connected layer y = W x + b (konvensi PyTorch: W berbentuk (out, in)),
     bentuk tunggal dan bentuk batch Y = X W^T + b;
  2. XOR diselesaikan dua neuron ReLU dengan bobot yang dirancang tangan;
  3. MLP acak [4, 8, 8, 3] dengan skala inisialisasi seperti bawaan nn.Linear,
     disimpan ke mlp_bobot.npz agar bisa dicocokkan dengan versi PyTorch (mlp_torch.py).

Tidak ada training. Jalankan dari folder ini:  python mlp_dari_nol.py
"""
import math

import numpy as np


def linear(X, W, b):
    """X: (..., in), W: (out, in), b: (out,) -> (..., out). Sama dengan F.linear."""
    return X @ W.T + b


def relu(z):
    return np.maximum(z, 0.0)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def silu(z):
    return z * sigmoid(z)


def gelu(z):
    """GELU eksak: z * Phi(z), Phi = CDF normal baku (sama dengan nn.GELU())."""
    return 0.5 * z * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def gelu_tanh(z):
    """Aproksimasi tanh, sama dengan nn.GELU(approximate='tanh') dan 'gelu_new' GPT-2."""
    return 0.5 * z * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z**3)))


AKT = {"relu": relu, "gelu": gelu, "silu": silu, "linear": lambda z: z}


def mlp_forward(X, layers, act="relu", simpan=None):
    """layers: daftar (W, b). Aktivasi dipasang di semua layer kecuali yang terakhir."""
    h = X
    for i, (W, b) in enumerate(layers):
        z = linear(h, W, b)                                   # pre-activation
        h = z if i == len(layers) - 1 else AKT[act](z)        # layer terakhir tanpa aktivasi (logit)
        if simpan is not None:
            simpan.append((z, h))
    return h


def jumlah_parameter(layers):
    """in*out + out per layer."""
    return sum(W.size + b.size for W, b in layers)


def jumlah_mac(layers, batch=1):
    """Setiap bobot dipakai tepat sekali per contoh: MAC = batch * sum(in*out). Bias tidak dihitung."""
    return batch * sum(W.shape[0] * W.shape[1] for W, _ in layers)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # 1) Satu layer 3 -> 2, bentuk tunggal dan batch
    W = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]])        # (out, in) = (2, 3)
    b = np.array([0.1, -0.2])
    print("y = Wx + b       :", linear(np.array([1.0, 2.0, -1.0]), W, b))
    X = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]])         # (B, in) = (2, 3)
    print("Y = XW^T + b     :\n", linear(X, W, b))
    print("parameter =", jumlah_parameter([(W, b)]), "| MAC per sampel =", jumlah_mac([(W, b)]))

    # 2) XOR dengan dua neuron ReLU (bobot dirancang tangan)
    xor = [(np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0])),
           (np.array([[1.0, -2.0]]), np.array([0.0]))]
    P = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    jejak = []
    print("XOR:", mlp_forward(P, xor, simpan=jejak).ravel())
    print("ruang h (sesudah ReLU):", jejak[0][1].tolist())

    # 3) MLP acak 4 -> 8 -> 8 -> 3 (seed tetap), disimpan untuk dicocokkan dengan mlp_torch.py
    rng = np.random.default_rng(0)
    sizes = [4, 8, 8, 3]
    layers = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        k = 1.0 / math.sqrt(i)                                # skala sama dengan bawaan nn.Linear
        layers.append((rng.uniform(-k, k, (o, i)), rng.uniform(-k, k, o)))
    Xb = rng.standard_normal((5, 4))
    for a in ("relu", "gelu", "silu"):
        print(f"MLP {sizes} {a:4s} baris 0:", mlp_forward(Xb, layers, act=a)[0])
    print("parameter =", jumlah_parameter(layers), "| MAC (batch 5) =", jumlah_mac(layers, 5))
    np.savez("mlp_bobot.npz", X=Xb, **{f"W{i}": W for i, (W, _) in enumerate(layers)},
             **{f"b{i}": b for i, (_, b) in enumerate(layers)})
    print("bobot disimpan ke mlp_bobot.npz")
