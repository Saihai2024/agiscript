"""
AGI Script 5.0 量子启发张量网络 (agiscript.qtensor)
==================================================
- `tt_sum`: TT-cross 求超大网格上的加权和。d 维、每维 n 点的 n^d 次求值降为 O(d·n·r²) 次。
- `MPS`: 矩阵乘积态量子线路模拟器。低纠缠线路的开销随比特数线性增长, 而不是 2^n。

两者都只在低秩/低纠缠时有效。`tt_sum` 是近似算法, `error` 是随机抽样得到的估计值, 不是严格上界。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TTResult:
    value: float
    error: float  # 抽样点上的相对均方根误差
    rank: int
    evaluations: int
    grid_points: int
    converged: bool


def _pick_rows(q: np.ndarray) -> np.ndarray:
    """列主元消去挑选使子矩阵良态的 r 行。"""
    a = q.copy()
    rows = []
    for k in range(q.shape[1]):
        i = int(np.argmax(np.abs(a[:, k])))
        rows.append(i)
        a[:, k + 1 :] -= np.outer(a[:, k] / a[i, k], a[i, k + 1 :])
    return np.array(rows)


def _basis(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    r = max(1, int(np.sum(s > s[0] * 1e-13))) if s[0] > 0 else 1
    u = u[:, :r]
    rows = _pick_rows(u)
    return u @ np.linalg.inv(u[rows]), rows


def _cross(f: Callable[[np.ndarray], np.ndarray], dims: Sequence[int], rank: int, sweeps: int, rng: Any) -> list[np.ndarray]:
    d = len(dims)
    left: list[np.ndarray] = [np.zeros((1, 0), dtype=np.int64)] + [None] * d  # type: ignore[list-item]
    right: list[np.ndarray] = [
        np.stack([rng.integers(0, n, rank) for n in dims[k + 1 :]], axis=1) if k < d - 1 else np.zeros((1, 0), np.int64)
        for k in range(d)
    ]

    def sample(k: int) -> np.ndarray:
        li, rj, n = left[k], right[k], dims[k]
        a, b = len(li), len(rj)
        pts = np.empty((a, n, b, d), dtype=np.int64)
        pts[..., :k] = li[:, None, None, :]
        pts[..., k] = np.arange(n)[None, :, None]
        pts[..., k + 1 :] = rj[None, None, :, :]
        return np.asarray(f(pts.reshape(-1, d)), dtype=np.float64).reshape(a, n, b)

    cores: list[np.ndarray] = [np.empty(0)] * d
    for _ in range(sweeps):
        for k in range(d - 1):
            t = sample(k)
            a, n, b = t.shape
            c, rows = _basis(t.reshape(a * n, b))
            cores[k] = c.reshape(a, n, -1)
            left[k + 1] = np.hstack([left[k][rows // n], (rows % n)[:, None]])
        cores[d - 1] = sample(d - 1)
        for k in range(d - 1, 0, -1):
            t = sample(k)
            a, n, b = t.shape
            _, rows = _basis(t.reshape(a, n * b).T)
            right[k - 1] = np.hstack([(rows // b)[:, None], right[k][rows % b]])
    for k in range(d - 1):
        t = sample(k)
        a, n, b = t.shape
        c, rows = _basis(t.reshape(a * n, b))
        cores[k] = c.reshape(a, n, -1)
        left[k + 1] = np.hstack([left[k][rows // n], (rows % n)[:, None]])
    cores[d - 1] = sample(d - 1)
    return cores


def tt_sum(
    f: Callable[[np.ndarray], np.ndarray],
    dims: Sequence[int],
    weights: Sequence[np.ndarray] | None = None,
    *,
    tol: float = 1e-9,
    max_rank: int = 32,
    seed: int = 0,
) -> TTResult:
    """
    求 Σ f(i1..id)·Πw_k[i_k]。f 接收 (N, d) 的整数下标数组, 返回 N 个值。
    秩从 2 起翻倍, 直到抽样误差低于 tol; 到 max_rank 仍不达标时 converged=False。
    """
    d = len(dims)
    if d < 2:
        raise ValueError("tt_sum 至少需要 2 维")
    evals = 0

    def counted(pts: np.ndarray) -> np.ndarray:
        nonlocal evals
        evals += len(pts)
        return f(pts)

    rng = np.random.default_rng(seed)
    test = np.stack([rng.integers(0, n, 2000) for n in dims], axis=1)
    truth = np.asarray(counted(test), dtype=np.float64)
    scale = float(np.sqrt(np.mean(truth**2))) or 1.0
    ws = [np.ones(n) for n in dims] if weights is None else [np.asarray(w, dtype=np.float64) for w in weights]
    best: TTResult | None = None
    rank = 2
    while True:
        cores = _cross(counted, dims, rank, 2, rng)
        v = np.ones((len(test), 1))
        for k, c in enumerate(cores):
            v = np.einsum("pa,apb->pb", v, c[:, test[:, k], :])
        err = float(np.sqrt(np.mean((v[:, 0] - truth) ** 2))) / scale
        acc = np.ones((1, 1))
        for c, w in zip(cores, ws):
            acc = acc @ np.einsum("anb,n->ab", c, w)
        if best is None or err < best.error:
            best = TTResult(float(acc[0, 0]), err, max(c.shape[0] for c in cores), 0, math.prod(dims), err <= tol)
        if best.converged or rank >= max_rank:
            best.evaluations = evals
            return best
        rank = min(rank * 2, max_rank)


_S2 = math.sqrt(0.5)
GATES: dict[str, np.ndarray] = {
    "H": np.array([[_S2, _S2], [_S2, -_S2]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]).astype(complex),
    "S": np.diag([1, 1j]),
    "T": np.diag([1, np.exp(0.25j * math.pi)]),
    "CX": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex),
    "CZ": np.diag([1, 1, 1, -1]).astype(complex),
    "SWAP": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex),
}


class MPS:
    """n 比特矩阵乘积态, 初态 |0…0>。`discarded` 累计被截断的权重, 为 0 表示没有截断误差。"""

    def __init__(self, n: int, max_bond: int = 64) -> None:
        self.n, self.max_bond = n, max_bond
        self.t = [np.array([1, 0], dtype=complex).reshape(1, 2, 1) for _ in range(n)]
        self.center = 0
        self.discarded = 0.0

    def _move(self, k: int) -> None:
        while self.center < k:
            a = self.t[self.center]
            q, r = np.linalg.qr(a.reshape(-1, a.shape[2]))
            self.t[self.center] = q.reshape(a.shape[0], 2, -1)
            self.center += 1
            self.t[self.center] = np.tensordot(r, self.t[self.center], (1, 0))
        while self.center > k:
            a = self.t[self.center]
            q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T)
            self.t[self.center] = q.T.reshape(-1, 2, a.shape[2])
            self.center -= 1
            self.t[self.center] = np.tensordot(self.t[self.center], r.T, (2, 0))

    def _check(self, *qubits: int) -> None:
        if any(not 0 <= q < self.n for q in qubits) or len(set(qubits)) != len(qubits):
            raise ValueError(f"非法比特编号 {qubits}")

    def gate(self, g: str | np.ndarray, *qubits: int) -> MPS:
        self._check(*qubits)
        u = GATES[g] if isinstance(g, str) else np.asarray(g, dtype=complex)
        if u.shape != (2 ** len(qubits),) * 2 or len(qubits) not in (1, 2):
            raise ValueError("门的维度与比特数不符")
        if len(qubits) == 1:
            q = qubits[0]
            self.t[q] = np.einsum("ij,ajb->aib", u, self.t[q])
            return self
        a, b = qubits
        if a > b:
            sw = GATES["SWAP"]
            a, b, u = b, a, sw @ u @ sw
        for k in range(b - 1, a, -1):
            self._two(GATES["SWAP"], k)
        self._two(u, a)
        for k in range(a + 1, b):
            self._two(GATES["SWAP"], k)
        return self

    def _two(self, u: np.ndarray, k: int) -> None:
        self._move(k)
        th = np.tensordot(self.t[k], self.t[k + 1], (2, 0))
        l, _, _, r = th.shape
        th = np.einsum("ijkl,aklb->aijb", u.reshape(2, 2, 2, 2), th)
        x, s, y = np.linalg.svd(th.reshape(l * 2, 2 * r), full_matrices=False)
        keep = min(self.max_bond, max(1, int(np.sum(s > s[0] * 1e-14))))
        total = float(np.sum(s**2))
        if keep == self.max_bond:
            self.discarded += float(np.sum(s[keep:] ** 2)) / total
        s = s[:keep] * math.sqrt(total / float(np.sum(s[:keep] ** 2)))
        self.t[k] = x[:, :keep].reshape(l, 2, keep)
        self.t[k + 1] = (s[:, None] * y[:keep]).reshape(keep, 2, r)
        self.center = k + 1

    @property
    def bond(self) -> int:
        return max(a.shape[2] for a in self.t)

    def amplitude(self, bits: Sequence[int]) -> complex:
        if len(bits) != self.n:
            raise ValueError("比特串长度不符")
        v = np.ones((1, 1), dtype=complex)
        for a, b in zip(self.t, bits):
            v = v @ a[:, b, :]
        return complex(v[0, 0])

    def expect(self, g: str | np.ndarray, q: int) -> float:
        """单比特厄米算符的期望值。"""
        self._check(q)
        u = GATES[g] if isinstance(g, str) else np.asarray(g, dtype=complex)
        self._move(q)
        a = self.t[q]
        return float(np.einsum("aib,ij,ajb->", a.conj(), u, a).real)

    def sample(self, shots: int, seed: int | None = None) -> np.ndarray:
        """按测量概率抽样, 返回 (shots, n) 的 0/1 数组。"""
        rng = np.random.default_rng(seed)
        self._move(0)
        out = np.empty((shots, self.n), dtype=np.int8)
        v = np.ones((shots, 1), dtype=complex)
        for k, a in enumerate(self.t):
            w = np.einsum("sa,aib->sib", v, a)
            p = np.sum(np.abs(w) ** 2, axis=2)
            bit = (rng.random(shots) * p.sum(axis=1) >= p[:, 0]).astype(np.int8)
            out[:, k] = bit
            v = w[np.arange(shots), bit]
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        return out
