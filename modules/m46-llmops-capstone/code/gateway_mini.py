"""gateway_mini.py — gateway LLM mini: routing, retry + backoff, fallback, circuit breaker,
batas laju (token bucket), anggaran, dan log JSON per permintaan.

Modul M46 (LLMOps & capstone) · tingkat verifikasi: [dijalankan] (±0,1 detik, deterministik).
Penyedia TIRUAN dan jam SIMULASI: tanpa jaringan, tanpa API berbayar, tanpa time.sleep.
Angka acak memakai llm_mini.rng.Rng (mulberry32), jadi keluarannya sama persis di setiap mesin.

Jalankan dari folder modul:
    python code/gateway_mini.py            # breaker benar: half-open = SATU percobaan
    python code/gateway_mini.py --naif     # half-open naif: setelah cooldown dianggap pulih penuh

Rancangan: research/R46-llmops-capstone.md §2.2, §3.4, §4.1.
"""
import json
import math
import sys
from pathlib import Path

# llm_mini ada di <root>/project; skrip ini ada di <root>/modules/m46-llmops-capstone/code
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.rng import Rng  # noqa: E402

RETRYABLE = {"timeout", "rate_limit", "server_error"}   # 400 / konteks kepanjangan TIDAK diulang


class ProviderError(Exception):
    """Galat dari penyedia tiruan; kind = jenis galat (timeout, server_error, context_length, ...)."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


class FakeProvider:
    """Penyedia model tiruan. Tepat SATU uniform() per panggilan, supaya urutan acak bisa diulang."""

    def __init__(self, name, model, latency_ms, fail_rate, price_in, price_out, max_ctx, seed):
        self.name, self.model, self.lat, self.fail_rate = name, model, latency_ms, fail_rate
        self.price_in, self.price_out, self.max_ctx = price_in, price_out, max_ctx
        self.rng = Rng(seed)
        self.down = False                                      # True = penyedia mati total

    def complete(self, tin, tout):
        u = self.rng.uniform()
        if tin > self.max_ctx:
            raise ProviderError("context_length")              # galat permanen
        if self.down or u < self.fail_rate:
            raise ProviderError("timeout" if self.down or u < self.fail_rate / 2 else "server_error")
        lat = self.lat * (0.75 + 0.5 * u)                      # latensi 75–125% dari nominal
        cost = (tin * self.price_in + tout * self.price_out) / 1e6   # harga per 1 juta token
        return {"latency_ms": lat, "cost": cost, "tokens_in": tin, "tokens_out": tout}


class Breaker:
    """Circuit breaker tiga keadaan.

    closed --(3 gagal beruntun)--> open --(cooldown habis)--> half_open
    half_open: 1 sukses -> closed, 1 gagal -> open lagi.
    naif=True meniru desain yang salah: setelah cooldown langsung closed dan butuh 3 gagal lagi untuk membuka.
    """

    def __init__(self, threshold=3, cooldown_ms=30_000, naif=False):
        self.th, self.cd, self.naif = threshold, cooldown_ms, naif
        self.fails, self.state, self.open_until = 0, "closed", -1.0

    def allow(self, now):
        if self.state == "open" and now >= self.open_until:
            self.state = "closed" if self.naif else "half_open"
        return self.state != "open"

    def ok(self):
        self.fails, self.state = 0, "closed"

    def fail(self, now):
        """Catat satu kegagalan; kembalikan True bila breaker baru saja membuka."""
        self.fails += 1
        if self.state == "half_open" or self.fails >= self.th:
            self.state, self.open_until, self.fails = "open", now + self.cd, 0
            return True
        return False


class TokenBucket:
    """Batas laju: ember berkapasitas `capacity`, diisi `refill_per_s` token per detik; 1 permintaan = 1 token."""

    def __init__(self, capacity, refill_per_s):
        self.cap, self.rate, self.tokens, self.t = capacity, refill_per_s, float(capacity), 0.0

    def take(self, now_ms):
        self.tokens = min(self.cap, self.tokens + (now_ms - self.t) / 1000 * self.rate)
        self.t = now_ms
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


class Gateway:
    """Satu titik masuk: bucket -> anggaran -> route() -> rantai fallback (retry + breaker per penyedia) -> log."""

    def __init__(self, providers, routes, max_retries=2, timeout_ms=8000, budget_usd=5.0, naif=False):
        self.p, self.routes = providers, routes
        self.max_retries, self.timeout_ms = max_retries, timeout_ms
        self.br = {k: Breaker(naif=naif) for k in providers}
        self.bucket = TokenBucket(capacity=20, refill_per_s=10)
        self.budget, self.spent = budget_usd, 0.0
        self.log, self.events, self.now = [], [], 0.0        # self.now = jam simulasi (ms)

    def route(self, task):
        """Routing berbasis aturan: tugas berat atau konteks > 6.000 token -> model kuat."""
        return "berat" if task["kelas"] == "berat" or task["tin"] > 6000 else "ringan"

    def handle(self, rid, task):
        rec = {"id": rid, "route": None, "attempts": [], "status": None, "provider": None, "latency_ms": 0.0, "cost": 0.0}
        start = self.now
        if not self.bucket.take(self.now):
            rec["status"] = "429_gateway"; self.log.append(rec); return rec
        if self.spent >= self.budget:
            rec["status"] = "anggaran_habis"; self.log.append(rec); return rec
        rec["route"] = r = self.route(task)
        for name in self.routes[r]:                            # rantai fallback, urut prioritas
            if not self.br[name].allow(self.now):
                rec["attempts"].append((name, "breaker_open", 0))
                continue
            for k in range(self.max_retries + 1):
                try:
                    res = self.p[name].complete(task["tin"], task["tout"])
                except ProviderError as e:
                    waited = self.timeout_ms if e.kind == "timeout" else 300
                    self.now += waited
                    rec["attempts"].append((name, e.kind, waited))
                    if self.br[name].fail(self.now):
                        self.events.append((round(self.now), name, "breaker_open"))
                    if e.kind not in RETRYABLE:
                        break                                  # jangan ulang galat permanen
                    if k < self.max_retries:
                        self.now += 200 * 2 ** k               # backoff eksponensial: 200, 400 ms
                    if not self.br[name].allow(self.now):
                        break                                  # breaker membuka: pindah penyedia
                    continue
                self.now += res["latency_ms"]
                self.br[name].ok()
                rec["attempts"].append((name, "ok", round(res["latency_ms"])))
                self.spent += res["cost"]
                rec.update(status="ok", provider=name, cost=res["cost"], latency_ms=self.now - start)
                self.log.append(rec)
                return rec
        rec.update(status="gagal", latency_ms=self.now - start)
        self.log.append(rec)
        return rec


def pct(xs, q):
    """Persentil nearest-rank: nilai ke-ceil(q·n) dari data terurut."""
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def main(naif=False):
    P = {"A-kuat": FakeProvider("A-kuat", "model-kuat", 2400, 0.02, 4.00, 20.00, 200_000, seed=1),
         "B-kuat": FakeProvider("B-kuat", "model-kuat-b", 3000, 0.02, 5.00, 25.00, 200_000, seed=2),
         "C-hemat": FakeProvider("C-hemat", "model-hemat", 700, 0.01, 0.10, 0.50, 32_000, seed=3)}
    routes = {"berat": ["A-kuat", "B-kuat"], "ringan": ["C-hemat", "A-kuat"]}
    gw = Gateway(P, routes, naif=naif)
    tr = Rng(46)

    def task():
        u = tr.uniform()
        return {"kelas": "berat" if u < 0.3 else "ringan", "tin": 1500 + int(tr.uniform() * 3000), "tout": 400}

    print("half-open naif" if naif else "half-open benar (1 percobaan)")
    rid = 0
    for fase, n, a_mati in [("normal", 60, False), ("A mati", 60, True), ("pulih", 60, False)]:
        P["A-kuat"].down = a_mati
        awal = len(gw.log)
        for _ in range(n):
            rid += 1
            gw.handle(rid, task())
            gw.now += 500                                      # antar-kedatangan 500 ms
        recs = gw.log[awal:]
        ok = [r for r in recs if r["status"] == "ok"]
        fb = sum(1 for r in ok if r["provider"] != routes[r["route"]][0])
        lat = [r["latency_ms"] for r in ok]
        print(f"[{fase}] sukses {len(ok)}/{n}  fallback {fb}  p50 {pct(lat, 0.5) / 1000:.2f} dtk  "
              f"p95 {pct(lat, 0.95) / 1000:.2f} dtk  biaya ${sum(r['cost'] for r in recs):.4f}")
    print("kejadian breaker:", gw.events)
    if not naif:
        print("contoh log:", json.dumps(next(r for r in gw.log if len(r["attempts"]) > 1)))
    print(f"total biaya ${gw.spent:.4f}; status: {sorted(set(r['status'] for r in gw.log))}")


if __name__ == "__main__":
    main(naif="--naif" in sys.argv)
