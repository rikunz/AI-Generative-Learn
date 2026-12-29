r"""Utilitas kalibrasi dan abstain (hanya numpy).

Pemilik: M30 Halusinasi & kalibrasi · rancangan: research/R30-halusinasi.md §4.1, §11.
Diisi builder M30 (26 Des 2026) dari stub orchestrator; nama dan signature publik tidak diubah karena dipakai
M40 (eval) dan M46. Tambahan publik: ``brier`` dan ``summarize`` (ringkasan satu seri logit).
Tingkat verifikasi: [dijalankan] + modules/m30-halusinasi/code/test_calibration.py (pytest, < 5 detik).
Dependensi: numpy saja (FOUNDATION-SPEC §3.4). Semua fungsi menerima list atau ndarray.

Bin ECE: bin = clamp(ceil(conf·B − 1e−9) − 1, 0, B − 1) (sama dengan SIM.calib di JavaScript).
Artinya bin lebar sama (lo, hi], kecuali bin pertama [0, 1/B]. Suku −1e−9 menjaga 0,3 tetap di bin (0,2; 0,3]
walaupun 0,3·10 = 3,0000000000000004 di floating point.

Contoh (angka dari R30 §2.3–§2.4)::

    >>> conf = [.95, .92, .91, .88, .85, .83, .78, .75, .72, .70, .66, .62, .58, .55, .51, .45, .42, .38, .33, .30]
    >>> benar = [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0]
    >>> round(ece(conf, benar), 4), round(risk_coverage(conf, benar)[2], 4)
    (0.2195, 0.3906)
"""
from __future__ import annotations

import numpy as np

_EPS_BIN = 1e-9      # toleransi tepi bin (lihat docstring modul)
_EPS_LOG = 1e-12     # lantai peluang sebelum log, mencegah log(0) = -inf


def softmax(logits, T: float = 1.0) -> np.ndarray:
    """Softmax per baris dengan temperature: p_k = exp(z_k/T) / Σ_j exp(z_j/T).

    logits: [n, K] (atau [K]); T > 0. Mengurangi maksimum per baris dulu supaya exp tidak meluap.
    Membagi semua logit dengan T yang sama tidak mengubah urutan, jadi argmax (jawaban) tidak berubah.
    Return ndarray float64 berbentuk sama dengan masukan.
    """
    if T <= 0:
        raise ValueError("T harus > 0")
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _bin_index(conf, n_bins: int) -> np.ndarray:
    conf = np.asarray(conf, dtype=np.float64)
    return np.clip(np.ceil(conf * n_bins - _EPS_BIN).astype(int) - 1, 0, n_bins - 1)


def reliability_bins(conf, correct, n_bins: int = 10) -> list[dict]:
    """Isi diagram reliabilitas: satu dict per bin {lo, hi, n, acc, conf}.

    conf: keyakinan [n] (mis. peluang softmax terbesar); correct: 0/1 atau bool [n].
    Bin kosong tetap dikembalikan dengan n = 0 dan acc = conf = None (digambar kosong, dilewati di ECE).
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if conf.shape != correct.shape:
        raise ValueError("conf dan correct harus sama panjang")
    idx = _bin_index(conf, n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        k = int(m.sum())
        out.append({
            "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": k,
            "acc": float(correct[m].mean()) if k else None,
            "conf": float(conf[m].mean()) if k else None,
        })
    return out


def ece(conf, correct, n_bins: int = 10) -> float:
    """Expected calibration error: Σ_b (n_b / n)·|acc_b − conf_b| atas bin yang tidak kosong."""
    n = len(conf)
    if n == 0:
        raise ValueError("data kosong")
    return float(sum(b["n"] / n * abs(b["acc"] - b["conf"])
                     for b in reliability_bins(conf, correct, n_bins) if b["n"]))


def nll(probs, labels) -> float:
    """Negative log-likelihood rata-rata: mean(−ln p[kunci]).

    probs: peluang [n, K] (keluaran ``softmax``, bukan logit); labels: indeks kunci [n].
    Peluang dijepit ke ≥ 1e−12 supaya satu soal dengan p = 0 tidak membuat hasil tak hingga.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], _EPS_LOG)).mean())


def brier(probs, labels) -> float:
    """Brier score multi-kelas: mean_i Σ_k (p_ik − y_ik)², y one-hot. 0 = sempurna; 2 = paling buruk."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.zeros_like(p)
    y[np.arange(len(p)), np.asarray(labels, dtype=int)] = 1.0
    return float(((p - y) ** 2).sum(axis=1).mean())


def fit_temperature(logits, labels, grid=None) -> float:
    """argmin NLL atas grid (default 0,05 … 10 langkah 0,01).

    Fit di data VALIDASI, lalu ukur di data lain: T yang di-fit di data uji sendiri memberi ECE yang terlalu
    optimistis. Bila T terbaik menyentuh ujung grid (mis. 10), itu tanda keyakinan nyaris tidak informatif
    (akurasi di tingkat tebak acak); laporkan "T ≥ 10", jangan angka itu sebagai T sungguhan.
    """
    if grid is None:
        grid = np.round(np.arange(0.05, 10.0 + 1e-9, 0.01), 6)   # dibulatkan seperti SIM.calib.fitT
    grid = np.asarray(grid, dtype=np.float64)
    vals = np.array([nll(softmax(logits, T), labels) for T in grid])
    return float(grid[int(np.argmin(vals))])


def risk_coverage(conf, correct) -> tuple[np.ndarray, np.ndarray, float]:
    """(cakupan, risiko, AURC); urut keyakinan menurun.

    Urutan stabil: keyakinan kembar diurutkan menurut indeks asli (sama dengan SIM.calib.riskCoverage).
    cakupan[k−1] = k/n; risiko[k−1] = laju salah di antara k jawaban paling yakin; AURC = rata-rata risiko.
    Bulatkan AURC di akhir: rata-rata dari risiko yang sudah dibulatkan 4 desimal bisa bergeser 1e−4.
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf, kind="stable")
    k = np.arange(1, len(conf) + 1)
    risk = np.cumsum(1.0 - correct[order]) / k
    return k / len(conf), risk, float(risk.mean())


def answer_threshold(t: float) -> float:
    """Skema benar +1, salah −t, abstain 0: menjawab menguntungkan hanya bila p > t/(1+t)."""
    if t < 0:
        raise ValueError("hukuman t harus ≥ 0")
    return t / (1.0 + t)


def penalized_score(correct, answered, t: float) -> float:
    """Skor rata-rata atas SEMUA soal: +1 benar, −t salah, 0 abstain.

    correct, answered: 0/1 atau bool, sama panjang. Soal yang tidak dijawab bernilai 0 apa pun kuncinya.
    """
    c = np.asarray(correct, dtype=np.float64)
    a = np.asarray(answered, dtype=np.float64)
    return float((a * (c - t * (1.0 - c))).mean())


def summarize(logits, labels, T: float = 1.0, n_bins: int = 10) -> dict:
    """Ringkasan satu seri logit pilihan ganda pada temperature T (dipakai code/buat_aset.py dan M40).

    Return {akurasi, rata_keyakinan, ece, nll, brier, aurc, sebaran_prediksi, bins}.
    """
    p = softmax(logits, T)
    y = np.asarray(labels, dtype=int)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)          # seri → indeks terkecil, sama dengan loop JavaScript
    benar = (pred == y).astype(float)
    return {
        "akurasi": float(benar.mean()),
        "rata_keyakinan": float(conf.mean()),
        "ece": ece(conf, benar, n_bins),
        "nll": nll(p, y),
        "brier": brier(p, y),
        "aurc": risk_coverage(conf, benar)[2],
        "sebaran_prediksi": np.bincount(pred, minlength=p.shape[1]).tolist(),
        "bins": reliability_bins(conf, benar, n_bins),
    }


if __name__ == "__main__":
    # Demo angka R30 §2.3–§2.4: python -m llm_mini.calibration (dari folder project/)
    conf = np.array([.95, .92, .91, .88, .85, .83, .78, .75, .72, .70, .66, .62, .58, .55, .51, .45, .42, .38, .33, .30])
    benar = np.array([1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0])
    print("ECE contoh 20 prediksi:", round(ece(conf, benar), 4))
    cak, risk, aurc = risk_coverage(conf, benar)
    print("AURC:", round(aurc, 4), "| risiko pada cakupan 0,5:", round(float(risk[9]), 4))
    print("ambang t=0,1,3,9:", [round(answer_threshold(t), 4) for t in (0, 1, 3, 9)])
    print("skor t=1, kebijakan ambang 0,5:", round(penalized_score(benar, conf > answer_threshold(1), 1), 4),
          "| selalu menjawab:", round(penalized_score(benar, np.ones_like(benar), 1), 4))
    L = np.array([[2.0, 0.5, 0.1, -1.0], [0.2, 0.1, 0.0, 0.3], [3.0, -1.0, -1.0, -1.0]])
    print("softmax T=1 baris 0:", np.round(softmax(L)[0], 4), "| T=2:", np.round(softmax(L, 2.0)[0], 4))
