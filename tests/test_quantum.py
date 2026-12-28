"""AGI Script 5.0 循环跃迁与张量网络测试。核心是与原生 Python 语义的差分模糊测试。"""

import ast
import math
import os
import random
import subprocess
import sys
import textwrap
import unittest

import numpy as np

import agiscript as agi
from agiscript import quantum
from agiscript.qgraph import GraphState, contract_ising_graph, qaoa_maxcut_expect
from agiscript.qtensor import GATES, MPS, tt_sum

FUZZ = int(os.environ.get("QLEAP_FUZZ", "3000"))


def run_both(src: str):
    """返回 (原生结果, 改写后结果, 站点列表)。结果是函数返回值或异常类型。"""
    out = []
    tree = ast.parse(src)
    rw = quantum._Rewriter(tree)
    rewritten = ast.fix_missing_locations(rw.visit(ast.parse(src)))
    for s in rw.sites:
        s.threshold = 4
    for t in (ast.parse(src), rewritten):
        g: dict = {"G": 7}
        eval(compile(t, "<fuzz>", "exec"), g)
        try:
            r = g["f"]()
            out.append((r, [type(x) for x in r]))
        except Exception as e:  # noqa: BLE001
            out.append(type(e))
    return out[0], out[1], rw.sites


class Gen:
    def __init__(self, rng: random.Random) -> None:
        self.r = rng
        self.mod = rng.choice([None, None, rng.choice([7, 97, 1000003, -13])])

    def atom(self, names):
        r = self.r
        return r.choice(names) if r.random() < 0.65 else str(r.randint(-4, 9))

    def expr(self, names, idx, depth=2):
        r = self.r
        k = r.random()
        if depth == 0 or k < 0.3:
            return self.atom(names)
        if k < 0.42 and idx:
            return f"({r.choice(idx)} {r.choice(['%', '//'])} {r.choice([2, 3, 4, 5, -3])})"
        if k < 0.46 and idx:
            return f"({r.choice(idx)} {r.choice(['& 3', '>> 1', '<< 2', '** 2'])})"
        if k < 0.5:
            return f"(-{self.expr(names, idx, depth - 1)})"
        return f"({self.expr(names, idx, depth - 1)} {r.choice('+-*+')} {self.expr(names, idx, depth - 1)})"

    def block(self, idx, depth, ind):
        r, lines, pad = self.r, [], " " * ind
        names = ["a", "b", "c", "n", "G", *idx]
        for _ in range(r.randint(1, 3)):
            k = r.random()
            v = r.choice("abct")
            nm = names + (["t"] if r.random() < 0.2 else [])
            if k < 0.42:
                rhs_vars = (["n", "G", *idx, v] if self.mod else ["n", "G", *idx]) if v != "t" else (nm if self.mod else ["n", "G", *idx])
                e = self.expr(rhs_vars, idx)
                lines.append(f"{pad}{v} {r.choice(['+=', '-=', '+='])} {e}" if v != "t" else f"{pad}t = {e}")
            elif k < 0.6:
                safe_nm = nm if self.mod else ["n", "G", *idx, "t"]
                e = self.expr(safe_nm, idx)
                lines.append(f"{pad}{v} = ({e}) % {self.mod}" if self.mod else f"{pad}{v} = {e}")
            elif k < 0.68:
                rhs = self.expr(["a", "b"], [], 1) if self.mod else f"(a {r.choice('+-')} b)"
                lines.append(f"{pad}a, b = b, {rhs}" + (f" % {self.mod}" if self.mod else ""))
            elif k < 0.84:
                c = r.choice(idx)
                lines.append(f"{pad}if {c} % {r.choice([2, 3, 4])} {r.choice(['==', '!=', '<'])} {r.randint(0, 2)}:")
                lines += self.block(idx, 0, ind + 4)
                if r.random() < 0.4:
                    lines.append(f"{pad}else:")
                    lines += self.block(idx, 0, ind + 4)
            elif depth:
                j = "jk"[2 - depth]
                i = idx[-1]
                rg = r.choice([f"{i}", f"{i} + 1", f"{i}, n", "3", "0", f"2, {i}", f"{i}, -1, -1", "1, 8, 3", f"n - {i}", f"{i} + 5"])
                lines.append(f"{pad}for {j} in range({rg}):")
                lines += self.block([*idx, j], depth - 1, ind + 4)
        return lines or [f"{pad}pass"]

    def program(self):
        r = self.r
        rg = r.choice(["n", "n", "1, n + 1", "n, 0, -1", "3, 5 * n, 7", "-n, n", "n, -n, -3"])
        body = "\n".join(self.block(["i"], r.choice([0, 0, 1, 2]), 8))
        init = f"a, b, c, n = {r.randint(-5, 20)}, {r.randint(-5, 20)}, {r.randint(0, 3)}, {r.randint(4, 23)}"
        extra = r.choice(["", "", ", t", ", j"])
        return f"def f():\n    {init}\n    for i in range({rg}):\n{body}\n    return a, b, c, i{extra}\n"


class TestQleap(unittest.TestCase):
    def test_differential_fuzz(self) -> None:
        leaps = 0
        for seed in range(FUZZ):
            src = Gen(random.Random(seed)).program()
            want, got, sites = run_both(src)
            self.assertEqual(want, got, f"seed={seed}\n{src}")
            leaps += any(s.leaps for s in sites)
        # 防止"全部回退"让测试空转通过
        self.assertGreater(leaps, FUZZ // 5)
        print(f"fuzz: {FUZZ} 个程序, {leaps} 个发生跃迁", file=sys.stderr)

    def check(self, body: str, leap: bool = True) -> None:
        want, got, sites = run_both("def f():\n" + textwrap.indent(textwrap.dedent(body), "    "))
        self.assertEqual(want, got)
        self.assertEqual(any(s.leaps for s in sites), leap, [s.reason for s in sites])

    def test_reducible(self) -> None:
        self.check("s=0\nfor i in range(100): s += i**5 - 3*i\nreturn s, i")
        self.check("x=1\nfor _ in range(500): x = (1103515245*x + 12345) % 2147483648\nreturn (x,)")
        self.check("a,b=0,1\nfor _ in range(300): a,b = b,a+b\nreturn a,b")
        self.check("s=0\nfor i in range(60):\n  for j in range(i):\n    for k in range(j): s += i*j*k\nreturn (s,)")
        self.check("s=0\nfor i in range(10,-90,-3):\n  if i%4==1: s += i//4\nreturn s, i")

    def test_falls_back(self) -> None:
        self.check("s=0.0\nfor i in range(100): s += i\nreturn (s,)", False)
        self.check("x=27\nfor i in range(100): x = x//2 if x%2==0 else 3*x+1\nreturn (x,)", False)
        self.check("x=3\nfor i in range(12): x = x*x - 2\nreturn (x,)", False)
        self.check("s=True\nfor i in range(9): s = s + i\nreturn (s,)", False)
        self.check("s=0\nfor i in range(9): s += q\nreturn (s,)", False)
        self.check("s=0\nfor i in range(9): s += i / 2\nreturn (s,)", False)

    def test_decorator_closure_defaults_report(self) -> None:
        k = 3

        @agi.qleap
        def f(n, c=2, *, d=1):
            s = 0
            for i in range(n):
                s += k * i * c + d
            return s

        n = 10**15
        self.assertEqual(f(n), 3 * n * (n - 1) + n)
        self.assertEqual(f(n, d=0), 3 * n * (n - 1))
        self.assertEqual(f.qleap_report()[0]["leaps"], 2)
        k = 5
        self.assertEqual(f(n, d=0), 5 * n * (n - 1))

    def test_cli_flag(self) -> None:
        code = "s = 0\nfor i in range(10**14):\n    if i % 3 == 0 or i % 5 == 0:\n        s += i\nprint(s, i)"
        out = subprocess.run(
            [sys.executable, "--qleap", "-c", code], capture_output=True, text=True, timeout=30, check=True
        ).stdout
        n = 10**14 - 1
        t = lambda q: q * (n // q) * (n // q + 1) // 2  # noqa: E731
        self.assertEqual(out.split(), [str(t(3) + t(5) - t(15)), str(n)])


class TestTensor(unittest.TestCase):
    def test_tt_sum_separable_and_coupled(self) -> None:
        d, n = 20, 32
        x, w = np.polynomial.legendre.leggauss(n)
        x, w = (x + 1) / 2, w / 2
        r = tt_sum(lambda p: np.cos(x[p].sum(axis=1)), [n] * d, [w] * d)
        exact = (((np.exp(1j) - 1) / 1j) ** d).real
        self.assertTrue(r.converged)
        self.assertLess(abs(r.value - exact) / abs(exact), 1e-8)
        small = tt_sum(lambda p: 1 / (1 + p.sum(axis=1)), [9, 7, 8, 6])
        self.assertAlmostEqual(small.value / float(np.sum(1 / (1 + np.indices((9, 7, 8, 6)).sum(axis=0)))), 1, 7)

    def test_tt_sum_reports_failure(self) -> None:
        noise = np.random.default_rng(1).random((12,) * 6)
        self.assertFalse(tt_sum(lambda p: noise[tuple(p.T)] - 0.5, [12] * 6, max_rank=8).converged)

    def test_mps_matches_statevector(self) -> None:
        rng, n = random.Random(5), 8
        m, sv = MPS(n), np.zeros((2,) * n, dtype=complex)
        sv[(0,) * n] = 1
        for _ in range(150):
            qs = rng.sample(range(n), rng.choice([1, 2]))
            g = rng.choice(["H", "T", "S", "Y"] if len(qs) == 1 else ["CX", "CZ"])
            m.gate(g, *qs)
            k = len(qs)
            sv = np.moveaxis(np.tensordot(GATES[g].reshape((2,) * 2 * k), sv, (range(k, 2 * k), qs)), range(k), qs)
        got = np.array([m.amplitude([i >> (n - 1 - q) & 1 for q in range(n)]) for i in range(2**n)])
        self.assertLess(np.abs(got - sv.ravel()).max(), 1e-10)
        p = np.abs(sv) ** 2
        z = p.sum(axis=tuple(q for q in range(n) if q != 3))
        self.assertAlmostEqual(m.expect("Z", 3), z[0] - z[1], 10)

    def test_ghz_1000_qubits(self) -> None:
        m = MPS(1000).gate("H", 0)
        for q in range(999):
            m.gate("CX", q, q + 1)
        self.assertAlmostEqual(abs(m.amplitude([1] * 1000)), math.sqrt(0.5), 10)
        self.assertEqual((m.bond, m.discarded), (2, 0.0))
        s = m.sample(200, seed=1)
        self.assertTrue((s == s[:, :1]).all())
        self.assertTrue(0 < s[:, 0].sum() < 200)


class TestGraphQuantum(unittest.TestCase):
    def test_graph_state_stabilizers_and_statevector(self) -> None:
        rng = random.Random(42)
        n = 8
        edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.45]
        g = GraphState(n, edges)
        g.z(1).x(3).z(5)
        sv = g.to_statevector()

        paulis = {
            (0, 0): np.eye(2, dtype=complex),
            (1, 0): GATES["X"],
            (0, 1): GATES["Z"],
            (1, 1): GATES["Y"],
        }
        for _ in range(25):
            subset = [q for q in range(n) if rng.random() < 0.5]
            phase, x_mask, z_mask = g.stabilizer_operator(subset)
            op = np.array([[1.0]], dtype=complex)
            for q in range(n):
                xb = (x_mask >> q) & 1
                zb = (z_mask >> q) & 1
                op = np.kron(op, paulis[(xb, zb)])
            exp_val = float(np.vdot(sv, op @ sv).real)
            self.assertAlmostEqual(exp_val, float(phase), 10)

    def test_graph_state_measure_z_and_large_2000_nodes(self) -> None:
        # 小规模对拍 Z 测量投影
        g = GraphState(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 3)])
        sv_before = g.to_statevector().reshape((2,) * 5)
        for outcome in (0, 1):
            g_sub = g.copy()
            _, g_sub = g_sub.measure_z(2, outcome=outcome)
            proj = sv_before[:, :, outcome, :, :] * math.sqrt(2.0)
            # 剩余 4 个节点(0,1,3,4)构成新图态
            rem = [0, 1, 3, 4]
            rem_edges = [(i, j) for i in range(4) for j in range(i + 1, 4) if g_sub.has_edge(rem[i], rem[j])]
            g4 = GraphState(4, rem_edges)
            for idx_q, orig_q in enumerate(rem):
                if (g_sub.signs >> orig_q) & 1:
                    g4.z(idx_q)
            sv4 = g4.to_statevector().reshape((2,) * 4)
            self.assertLess(np.max(np.abs(proj - sv4)), 1e-10)

        # 2000 节点大图局部补图与测量性能验证
        big = GraphState(2000, [(i, (i + 1) % 2000) for i in range(2000)] + [(i, (i + 7) % 2000) for i in range(0, 2000, 5)])
        big.local_complement(10).local_complement(500)
        out_bit, _ = big.measure_z(10, outcome=1)
        self.assertEqual(out_bit, 1)
        self.assertEqual(big.degree(10), 0)
        phase, xm, zm = big.stabilizer_operator([0, 100, 999, 1500])
        self.assertIn(phase, (-1, 1))
        self.assertGreater(xm, 0)

    def test_ising_graph_contraction_exact_and_large_ladder(self) -> None:
        rng = np.random.default_rng(7)
        n = 11
        couplings = [
            (0, 1, 0.35), (1, 2, -0.4), (2, 3, 0.25), (3, 0, -0.15),
            (2, 4, 0.5), (4, 5, -0.3), (5, 6, 0.2), (6, 7, 0.45),
            (4, 8, -0.25), (8, 9, 0.3), (9, 10, -0.2), (7, 10, 0.18),
        ]
        fields = rng.uniform(-0.3, 0.3, size=n)
        beta = 0.85
        res = contract_ising_graph(n, couplings, fields, beta=beta)

        # 2^11 暴力枚举精确对拍
        idx = np.arange(1 << n, dtype=np.int64)
        spins = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)) & 1)
        energy = spins @ fields
        for u, v, j_uv in couplings:
            energy = energy + j_uv * spins[:, u] * spins[:, v]
        exact_z = float(np.sum(np.exp(beta * energy)))
        self.assertAlmostEqual(res.log_value, math.log(exact_z), 10)
        self.assertLess(abs(res.value - exact_z) / exact_z, 1e-10)

        # 120 节点梯子图 (2^120 ≈ 1.33e36 个状态, 传统比特枚举完全不可行)
        rungs = 60
        ladder_edges = []
        for r in range(rungs):
            ladder_edges.append((2 * r, 2 * r + 1, 0.4))
            if r + 1 < rungs:
                ladder_edges.append((2 * r, 2 * (r + 1), 0.3))
                ladder_edges.append((2 * r + 1, 2 * (r + 1) + 1, -0.25))
        big_res = contract_ising_graph(2 * rungs, ladder_edges, beta=0.7)
        self.assertLessEqual(big_res.treewidth_est, 3)
        self.assertGreater(big_res.log_value, 80.0)

    def test_qaoa_maxcut_matches_statevector_and_scales_to_10k_nodes(self) -> None:
        n = 8
        edges = [
            (0, 1, 1.2), (1, 2, 0.8), (2, 0, 1.5),  # 含三角形
            (2, 3, 1.0), (3, 4, 0.7), (4, 5, 1.1),
            (5, 3, 0.9), (5, 6, 1.3), (6, 7, 0.6), (0, 7, 1.4),
        ]
        gamma, beta = 0.43, 0.31
        got = qaoa_maxcut_expect(n, edges, gamma, beta)

        # 2^8 精确态矢量模拟对拍
        dim = 1 << n
        idx = np.arange(dim, dtype=np.int64)
        z_vals = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1)
        c_diag = np.zeros(dim, dtype=np.float64)
        for u, v, w in edges:
            c_diag += 0.5 * w * (1.0 - z_vals[:, u] * z_vals[:, v])
        psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
        psi = np.exp(-1j * gamma * c_diag) * psi
        psi = psi.reshape((2,) * n)
        rx = np.array([[math.cos(beta), -1j * math.sin(beta)], [-1j * math.sin(beta), math.cos(beta)]], dtype=np.complex128)
        for q in range(n):
            psi = np.moveaxis(np.tensordot(rx, psi, ([1], [q])), 0, q)
        psi_flat = psi.ravel()
        exact = float(np.sum((np.abs(psi_flat) ** 2) * c_diag))
        self.assertAlmostEqual(got, exact, 10)

        # 10,000 节点稀疏图(2^10000 希尔伯特空间)毫秒级求期望
        big_edges = [(i, (i + 1) % 10000, 1.0) for i in range(10000)] + [(i, (i + 2) % 10000, 0.5) for i in range(0, 10000, 2)]
        val_10k = qaoa_maxcut_expect(10000, big_edges, 0.35, 0.25)
        self.assertGreater(val_10k, 5000.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
