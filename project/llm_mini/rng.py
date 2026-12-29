"""Replika Python dari IMG.rng (assets/js/lib/img.js) dan LM.rng (assets/js/lib/lm.js): mulberry32 + Box-Muller dengan spare.

Disalin dari kursus AI Image (notebooks/common/vai_rng.py) pada Fase 0B, 24 Des 2026.
Pakai untuk vektor uji lab yang harus identik di JavaScript dan Python:

    from llm_mini.rng import Rng
    r = Rng(42); r.uniform(); r.normal(); r.randn((2, 3))
"""
from __future__ import annotations

import math

import numpy as np

_M = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return ((a & _M) * (b & _M)) & _M


class Rng:
    def __init__(self, seed: int):
        self.s = (seed & _M) or 0x9E3779B9
        self.spare: float | None = None

    def uniform(self) -> float:
        self.s = (self.s + 0x6D2B79F5) & _M
        s = self.s
        t = _imul(s ^ (s >> 15), 1 | s)
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) & _M) ^ t
        return ((t ^ (t >> 14)) & _M) / 4294967296

    def normal(self) -> float:
        if self.spare is not None:
            v, self.spare = self.spare, None
            return v
        u = 0.0
        while u == 0.0:
            u = self.uniform()
        v = self.uniform()
        r = math.sqrt(-2 * math.log(u))
        self.spare = r * math.sin(2 * math.pi * v)
        return r * math.cos(2 * math.pi * v)

    def int(self, a: int, b: int) -> int:
        """Bilangan bulat di [a, b] (inklusif), sama dengan IMG.rng().int."""
        return a + math.floor(self.uniform() * (b - a + 1))

    def randn(self, shape) -> np.ndarray:
        n = int(np.prod(shape))
        return np.array([self.normal() for _ in range(n)], dtype=np.float64).reshape(shape)


if __name__ == "__main__":
    r = Rng(42)
    print([round(r.uniform(), 12) for _ in range(3)], [round(r.normal(), 12) for _ in range(3)])
