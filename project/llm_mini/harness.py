"""llm_mini.harness - penjadwal jalur (lane scheduler) untuk agent tiruan.

Pemilik: M33 Harness & multi-agent (modules/m33-harness-agent/). Disalin apa adanya dari
research/R33-harness-agent.md §4.1 (sudah dijalankan riset, 24 Des 2026); kembar JavaScript:
SIM.lanes di assets/js/lib/sim.js, diuji terhadap vektor_uji_antrean. Tingkat verifikasi: [dijalankan].
Jalankan dari folder project/:  python -m llm_mini.harness

Logikanya mencerminkan skrip workflow kursus ini (_swarm/workflows/research.workflow.js
dan build.workflow.js):

* antrean bergulir: setiap jalur mengambil tugas berikutnya dari indeks bersama ``next``;
* tahap 1 (kerja); bila belum final, SATU kali percobaan ulang "mode lanjutan";
* tahap 2 (verifikasi/review) oleh agent lain, hanya bila tahap 1 berhasil;
* penghentian saat gagal beruntun: ``streak`` global, berhenti bila >= ``stop_after_fails``;
* batas pemakaian (opsional): anggaran bersama per jendela waktu; saat habis, semua agent
  yang sedang berjalan gagal ("usage limit") atau menunggu reset (policy="wait");
* pencatatan: setiap kejadian masuk ``log`` dengan cap waktu simulasi.

Waktu disimulasikan (discrete-event), bukan ``sleep`` sungguhan, sehingga hasilnya
deterministik dan bisa dicocokkan dengan rumus. Tidak ada model yang dipanggil.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------- RNG
try:                                   # di dalam paket: project/llm_mini/rng.py (replika IMG.rng)
    from .rng import Rng
except ImportError:                    # dijalankan sebagai skrip lepas
    from rng import Rng


# ----------------------------------------------------------------------------- data
@dataclass
class AgentResult:
    ok: bool                 # True = status "final" / "selesai" / verdict lolos
    minutes: float           # durasi jam-dinding agent ini
    rate: float = 0.0        # unit pemakaian per menit selama agent berjalan
    status: str = ""         # teks status untuk log


@dataclass
class Stage:
    name: str                # mis. "riset", "verifikasi", "build", "review"
    minutes: float           # durasi rata-rata
    fail_rate: float = 0.0   # peluang agent tahap ini gagal (tanpa limit)
    retry_minutes: Optional[float] = None  # durasi percobaan ulang (default: minutes/2)


@dataclass
class UsageLimit:
    budget: float            # unit pemakaian per jendela
    window: float            # panjang jendela (menit); jendela pertama mulai t = 0
    policy: str = "fail"     # "fail": agent berjalan gagal; "wait": agent menunggu reset


@dataclass
class RunReport:
    finished: List[str]
    pending: List[str]
    halted: bool
    makespan: float
    busy: float              # menit-jalur yang terpakai agent
    idle: float              # menit-jalur menganggur sampai makespan
    limit_hits: List[float]  # waktu (menit) batas pemakaian tercapai
    log: List[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- agent tiruan
def make_fake_agent(stages: List[Stage], seed: int = 1, rate: float = 1.0,
                    plan: Optional[Dict[Tuple[str, str, int], AgentResult]] = None):
    """Agent tiruan: hasil diambil dari ``plan`` bila ada, kalau tidak dari RNG berbenih.

    plan[(nama_tahap, kode_tugas, percobaan)] = AgentResult(...)
    """
    rnd = Rng(seed).uniform
    by_name = {s.name: s for s in stages}

    def agent(stage: str, code: str, attempt: int) -> AgentResult:
        if plan and (stage, code, attempt) in plan:
            return plan[(stage, code, attempt)]
        s = by_name[stage]
        minutes = s.minutes if attempt == 1 else (s.retry_minutes if s.retry_minutes is not None else s.minutes / 2)
        ok = rnd() >= s.fail_rate
        return AgentResult(ok=ok, minutes=minutes, rate=rate, status="final" if ok else "parsial")

    return agent


# ----------------------------------------------------------------------------- penjadwal
def run_lanes(tasks: List[str], lanes: int, stages: List[Stage], agent,
              stop_after_fails: int = 3, retry_once: bool = True,
              limit: Optional[UsageLimit] = None) -> RunReport:
    """Jalankan antrean bergulir pada ``lanes`` jalur. stages[0] = kerja, stages[1:] = pemeriksa."""
    lanes = max(1, min(lanes, len(tasks)))
    log: List[str] = []
    st = {"next": 0, "streak": 0, "halted": False}
    finished: List[str] = []
    done: Dict[str, bool] = {}
    limit_hits: List[float] = []
    now = [0.0]

    def say(msg: str) -> None:
        log.append(f"[{now[0]:7.1f} mnt] {msg}")

    def lane_proc(name: str):
        """Generator per jalur; ``r = yield (tahap, kode, percobaan)`` = jalankan satu agent."""
        while st["next"] < len(tasks) and not st["halted"]:
            code = tasks[st["next"]]
            st["next"] += 1
            work = stages[0].name
            r = yield (work, code, 1)
            if not r.ok and retry_once:
                say(f"{code}: {work} belum final ({r.status}); dilanjutkan sekali lagi")
                r = yield (work, code, 2)
            ok, notes = r.ok, []
            for s in stages[1:]:
                if not ok:
                    break
                v = yield (s.name, code, 1)
                notes.append(f"{s.name}: {v.status}")
                ok = v.ok
            done[code] = ok
            if ok:
                finished.append(code)
            st["streak"] = 0 if ok else st["streak"] + 1
            say(f"{code}: {'selesai' if ok else 'BELUM SELESAI'} di jalur {name} ({len(done)}/{len(tasks)})"
                + (" · " + ", ".join(notes) if notes else ""))
            if st["streak"] >= stop_after_fails and not st["halted"]:
                st["halted"] = True
                say(f"{stop_after_fails} tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.")

    # agent berjalan: nomor jalur -> dict(begin, end, rate, res)
    running: Dict[int, dict] = {}
    gens = {}
    usage = {"used": 0.0, "win_start": 0.0, "blocked_until": None}
    busy = [0.0]

    def launch(k: int, req) -> None:
        stage, code, attempt = req
        res = agent(stage, code, attempt)
        blocked = usage["blocked_until"] is not None and now[0] < usage["blocked_until"]
        if limit and blocked and limit.policy == "fail":
            res = AgentResult(ok=False, minutes=0.0, rate=0.0, status="error: usage limit")
        running[k] = {"end": now[0] + res.minutes, "rate": res.rate, "res": res, "begin": now[0]}

    def resume(k: int, res: AgentResult) -> None:
        name, g = gens[k]
        try:
            req = g.send(res)
            launch(k, req)
        except StopIteration:
            pass

    for k in range(lanes):
        g = lane_proc(chr(65 + k))
        gens[k] = (chr(65 + k), g)
        try:
            launch(k, next(g))
        except StopIteration:
            pass

    INF = float("inf")
    while running:
        paused = limit is not None and limit.policy == "wait" and usage["blocked_until"] is not None
        if paused:  # semua agent menunggu reset jendela; kerja yang sudah dikerjakan tidak hilang
            t_reset = usage["blocked_until"]
            for a in running.values():
                a["end"] += t_reset - now[0]
            now[0] = t_reset
            usage.update(used=0.0, win_start=t_reset, blocked_until=None)
            say("jendela pemakaian reset; agent yang menunggu melanjutkan")
            continue
        total_rate = sum(a["rate"] for a in running.values() if a["end"] > now[0])
        t_finish = min(a["end"] for a in running.values())
        t_win = usage["win_start"] + limit.window if limit else INF
        t_hit = INF
        if limit and total_rate > 0:
            t_hit = now[0] + max(0.0, limit.budget - usage["used"]) / total_rate
        t_evt = min(t_finish, t_win, t_hit)
        dt = t_evt - now[0]
        if limit:
            usage["used"] += total_rate * dt
        busy[0] += dt * sum(1 for a in running.values() if a["end"] > now[0] - 1e-12)
        now[0] = t_evt
        if t_hit <= t_finish and t_hit <= t_win and t_hit < INF:
            limit_hits.append(now[0])
            usage["blocked_until"] = t_win
            say(f"BATAS PEMAKAIAN tercapai; jendela reset pada {t_win:.1f} mnt")
            if limit.policy == "fail":
                for a in running.values():
                    a["end"] = now[0]
                    a["res"] = AgentResult(ok=False, minutes=now[0] - a["begin"], rate=0.0,
                                           status="error: usage limit")
            continue
        if t_win <= t_finish and t_win < INF:
            usage.update(used=0.0, win_start=t_win)
            if usage["blocked_until"] is not None and now[0] >= usage["blocked_until"]:
                usage["blocked_until"] = None
            continue
        # selesaikan agent yang berakhir pada now (urut nomor jalur agar deterministik)
        for k in sorted(k for k, a in running.items() if a["end"] <= now[0] + 1e-12):
            a = running.pop(k)
            resume(k, a["res"])

    pending = [c for c in tasks if c not in finished]
    say(f"Berhenti: {len(finished)} selesai, {len(pending)} belum" + (f" ({', '.join(pending)})" if pending else ""))
    makespan = now[0]
    return RunReport(finished=finished, pending=pending, halted=st["halted"], makespan=makespan,
                     busy=busy[0], idle=lanes * makespan - busy[0], limit_hits=limit_hits, log=log)


# ----------------------------------------------------------------------------- rumus pembanding
def makespan_formula(n: int, lanes: int, stage_minutes: List[float]) -> float:
    """Durasi deterministik, tanpa gagal: ceil(N/L) * (d1 + d2 + ...)."""
    return math.ceil(n / lanes) * sum(stage_minutes)


def selftest() -> List[Tuple[str, bool, str]]:
    out = []
    for n, L, ds in [(8, 4, [30, 25]), (6, 4, [30, 25]), (4, 4, [30, 25]), (8, 2, [140, 40]), (47, 2, [140, 40]), (5, 1, [10])]:
        stages = [Stage("kerja", ds[0])] + [Stage(f"cek{k}", d) for k, d in enumerate(ds[1:])]
        rep = run_lanes([f"M{i:02d}" for i in range(n)], L, stages, make_fake_agent(stages))
        f = makespan_formula(n, L, ds)
        out.append((f"N={n} L={L} d={ds}", abs(rep.makespan - f) < 1e-9, f"sim {rep.makespan:g} vs rumus {f:g}"))
    return out


PRESETS = {
    # durasi dari log kursus tetangga dan PLAN §5 proyek ini (lihat catatan riset R33 §5)
    "riset": dict(lanes=4, stages=[Stage("riset", 30), Stage("verifikasi", 25)], stop_after_fails=3),
    "build": dict(lanes=2, stages=[Stage("build", 140), Stage("review", 40)], stop_after_fails=2),
}


def demo() -> None:
    tasks = [f"M{i:02d}" for i in range(6, 14)]           # gelombang 2: M06-M13
    for name, p in PRESETS.items():
        rep = run_lanes(tasks, p["lanes"], p["stages"], make_fake_agent(p["stages"]),
                        stop_after_fails=p["stop_after_fails"])
        print(f"{name}: makespan {rep.makespan:g} mnt, idle {rep.idle:g} menit-jalur, selesai {len(rep.finished)}/8")
    p = PRESETS["riset"]
    lim = UsageLimit(budget=150, window=300, policy="fail")
    rep = run_lanes(tasks, p["lanes"], p["stages"], make_fake_agent(p["stages"]), limit=lim)
    print(f"riset + limit 150 unit/300 mnt (fail): berhenti {rep.makespan:g} mnt, halted={rep.halted}, "
          f"selesai {len(rep.finished)}/8")
    print("\n".join(rep.log))


if __name__ == "__main__":
    for name, ok, msg in selftest():
        print(("LOLOS " if ok else "GAGAL ") + name + " -> " + msg)
    demo()
