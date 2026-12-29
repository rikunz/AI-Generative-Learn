"""Uji pytest untuk project/llm_mini/harness.py (pemilik M33).  [dijalankan, < 1 detik]

Jalankan dari folder ini:  python -m pytest -q test_harness.py
Orchestrator boleh menyalinnya ke project/tests/test_harness.py (pola M27/M28: uji proyek ditaruh di code/ modul).
Nilai acuan: research/data/R33-harness-agent.json, kunci vektor_uji_antrean (dijalankan riset dengan harness.py yang sama).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "project"))
from llm_mini.harness import (  # noqa: E402
    AgentResult, Stage, UsageLimit, make_fake_agent, makespan_formula, run_lanes, selftest,
)

R = [Stage("riset", 30), Stage("verifikasi", 25)]
B = [Stage("build", 140), Stage("review", 40)]
TASKS = lambda n: [f"M{i:02d}" for i in range(n)]  # noqa: E731


def test_selftest_rumus():
    hasil = selftest()
    assert len(hasil) == 6 and all(ok for _, ok, _ in hasil)


@pytest.mark.parametrize("n,lanes,stages,makespan,busy,idle", [
    (8, 4, R, 110, 440, 0), (6, 4, R, 110, 330, 110), (8, 8, R, 55, 440, 0), (8, 2, B, 720, 1440, 0),
])
def test_tanpa_limit_sama_dengan_rumus(n, lanes, stages, makespan, busy, idle):
    rep = run_lanes(TASKS(n), lanes, stages, make_fake_agent(stages), stop_after_fails=3 if stages is R else 2)
    assert rep.makespan == pytest.approx(makespan)
    assert rep.makespan == pytest.approx(makespan_formula(n, lanes, [s.minutes for s in stages]))
    assert rep.busy == pytest.approx(busy) and rep.idle == pytest.approx(idle)
    assert len(rep.finished) == n and not rep.halted


def test_limit_fail_menghentikan_antrean():
    rep = run_lanes(TASKS(8), 4, R, make_fake_agent(R), limit=UsageLimit(150, 300, "fail"))
    assert rep.makespan == pytest.approx(37.5) and rep.limit_hits == [37.5]
    assert rep.halted and rep.finished == [] and rep.busy == pytest.approx(150)
    assert rep.log[4].endswith("3 tugas berturut-turut gagal (kemungkinan limit pemakaian). Antrean dihentikan.")
    assert rep.log[-1].endswith("Berhenti: 0 selesai, 8 belum (M00, M01, M02, M03, M04, M05, M06, M07)")
    rep8 = run_lanes(TASKS(8), 8, R, make_fake_agent(R), limit=UsageLimit(150, 300, "fail"))
    assert rep8.makespan == pytest.approx(18.75)


def test_limit_wait_tidak_kehilangan_kerja():
    rep = run_lanes(TASKS(8), 4, R, make_fake_agent(R), limit=UsageLimit(150, 300, "wait"))
    assert rep.makespan == pytest.approx(635) and rep.limit_hits == pytest.approx([37.5, 337.5])
    assert rep.busy == pytest.approx(440) and rep.idle == pytest.approx(2100) and len(rep.finished) == 8


@pytest.mark.parametrize("lanes,makespan", [(1, 880), (2, 640), (4, 620), (8, 610), (16, 605)])
def test_sapuan_jalur_saat_limit_mengikat(lanes, makespan):
    rep = run_lanes(TASKS(16), lanes, R, make_fake_agent(R), limit=UsageLimit(400, 300, "wait"))
    assert rep.makespan == pytest.approx(makespan)


def test_gagal_acak_dan_percobaan_ulang():
    st = [Stage("riset", 30, 0.2), Stage("verifikasi", 25, 0.1)]
    rep = run_lanes(TASKS(8), 4, st, make_fake_agent(st, seed=7))
    assert rep.makespan == pytest.approx(125) and rep.busy == pytest.approx(485) and len(rep.finished) == 8
    assert sum("dilanjutkan sekali lagi" in line for line in rep.log) == 3


def test_rencana_tertulis_dan_streak():
    # dua modul pertama gagal di kedua percobaan, modul ketiga berhasil: streak direset, antrean tidak berhenti
    gagal = AgentResult(ok=False, minutes=10, status="parsial")
    plan = {("riset", c, a): gagal for c in ("M00", "M01") for a in (1, 2)}
    rep = run_lanes(TASKS(4), 1, R, make_fake_agent(R, plan=plan), stop_after_fails=3)
    assert rep.finished == ["M02", "M03"] and not rep.halted
    rep2 = run_lanes(TASKS(4), 1, R, make_fake_agent(R, plan=plan), stop_after_fails=2)
    assert rep2.halted and rep2.finished == []
