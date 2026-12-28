"""Tests for NumAGI native C++23 SIMD+OpenMP tensor engine & pure-native list/dict/tensor AOT."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import agiscript as agi
from agiscript import numpy_compat as aginp


class TestNumAGIAndPureContainers(unittest.TestCase):
    def test_01_numagi_elementwise_parity_small_and_openmp(self) -> None:
        for n in (0, 1, 17, 1000, 20000):
            if n == 0:
                a = aginp.zeros(0)
                self.assertEqual(a.shape, (0,))
                self.assertEqual(a.sum(), 0.0)
                self.assertEqual((a + 1.0).tolist(), [])
                continue
            a_np = np.arange(1.0, float(n) + 1.0, dtype=np.float64)
            b_np = np.linspace(0.5, 2.5, n)
            a = aginp.arange(1.0, float(n) + 1.0)
            b = aginp.linspace(0.5, 2.5, n)

            np.testing.assert_allclose(a.tolist(), a_np, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(b.tolist(), b_np, rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(a.sum(), float(a_np.sum()), delta=abs(float(a_np.sum())) * 1e-11 + 1e-9)
            self.assertAlmostEqual(a.mean(), float(a_np.mean()), delta=1e-9)
            self.assertAlmostEqual(a.min(), float(a_np.min()), places=9)
            self.assertAlmostEqual(a.max(), float(a_np.max()), places=9)
            self.assertAlmostEqual(a.var(), float(a_np.var()), delta=abs(float(a_np.var())) * 1e-10 + 1e-9)
            self.assertAlmostEqual(
                aginp.dot(a, b),
                float(np.dot(a_np, b_np)),
                delta=abs(float(np.dot(a_np, b_np))) * 1e-11 + 1e-9,
            )

            c = aginp.fma(a, b, a * 0.5)
            c_np = a_np * b_np + a_np * 0.5
            np.testing.assert_allclose(c.tolist(), c_np, rtol=1e-12, atol=1e-12)

            f = aginp.fused_affine_act(b, 2.0, -1.5, "relu")
            f_np = np.maximum(2.0 * b_np - 1.5, 0.0)
            np.testing.assert_allclose(f.tolist(), f_np, rtol=1e-12, atol=1e-12)

            # Scalar division with subnormal-scale values (direct div_scalar, no 1.0/val overflow)
            small = aginp.full(n, 1e-310)
            np.testing.assert_allclose((small / 1e-310).tolist(), np.ones(n), rtol=1e-12, atol=1e-12)

    def test_02_numagi_matmul_softmax_layernorm_transpose_elementwise(self) -> None:
        rng = np.random.default_rng(42)
        # Non-64-multiple dimensions with M*K*N = 73*67*59 = 288569 >= 65536 (triggers OpenMP GEMM)
        m_np = rng.standard_normal((73, 67))
        n_np = rng.standard_normal((67, 59))
        m = aginp.array(m_np.tolist())
        n = aginp.array(n_np.tolist())

        out = m @ n
        ref = m_np @ n_np
        self.assertEqual(out.shape, (73, 59))
        np.testing.assert_allclose(out.tolist(), ref, rtol=1e-11, atol=1e-11)

        # >= 16384 elements (151 * 131 = 19781) to exercise OpenMP paths of transpose, softmax, layernorm
        big_np = rng.standard_normal((151, 131))
        big = aginp.array(big_np.tolist())
        np.testing.assert_allclose(big.T.tolist(), big_np.T, rtol=1e-12, atol=1e-12)

        sm = aginp.softmax(big)
        ref_exp = np.exp(big_np - np.max(big_np, axis=1, keepdims=True))
        ref_sm = ref_exp / np.sum(ref_exp, axis=1, keepdims=True)
        np.testing.assert_allclose(sm.tolist(), ref_sm, rtol=1e-12, atol=1e-12)

        ln = aginp.layernorm(big, eps=1e-5)
        ref_ln = (big_np - big_np.mean(axis=1, keepdims=True)) / np.sqrt(big_np.var(axis=1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(ln.tolist(), ref_ln, rtol=1e-11, atol=1e-11)

    def test_03_b1_b2_b3_and_cpp_alloc_guards(self) -> None:
        # B1: jagged nested lists must raise ValueError (never heap-overflow)
        with self.assertRaises(ValueError):
            aginp.array([[1.0], [0.0] * 1000])
        with self.assertRaises(ValueError):
            aginp.array([[1.0, 2.0, 3.0], [4.0]])
        with self.assertRaises(ValueError):
            aginp.array([1.0, [2.0]])

        # B2: Python and C++ allocation size overflow guards
        with self.assertRaises(MemoryError):
            aginp.ones(2**61)
        with self.assertRaises(MemoryError):
            aginp.zeros(2**64)
        lib = aginp._load_lib()
        self.assertIsNone(lib.agi_t_alloc(-1))
        self.assertIsNone(lib.agi_t_alloc(1 << 61))

        # B3: mismatched shapes (even with equal size) must raise ValueError
        a31 = aginp.zeros((3, 1))
        b3 = aginp.zeros((3,))
        with self.assertRaises(ValueError):
            _ = a31 + b3
        with self.assertRaises(ValueError):
            _ = aginp.zeros((2, 3)) + aginp.zeros((3, 2))
        with self.assertRaises(ValueError):
            aginp.dot(aginp.zeros((2, 3)), aginp.zeros((2, 3)))
        with self.assertRaises(ValueError):
            aginp.fma(a31, b3, a31)
        with self.assertRaises(ValueError):
            aginp.axpy(a31, b3)

    def test_04_pure_native_aot_list_dict_and_runtime_traps(self) -> None:
        src = (
            "def process_containers(n: int) -> int:\n"
            "    xs: list[int] = []\n"
            "    for i in range(n):\n"
            "        xs.append(i * i)\n"
            "    xs[0] = 7\n"
            "    last: int = xs[-1]\n"
            "    total: int = last\n"
            "    for v in xs:\n"
            "        total += v\n"
            "    scores: dict[str, int] = {'alice': 10, 'alice': 15, 'bob': 20}\n"
            "    scores['carol'] = 30\n"
            "    if 'bob' in scores:\n"
            "        total += scores['bob'] + scores['alice']\n"
            "    total += scores.get('missing', 5)\n"
            "    return total + len(xs) + len(scores)\n"
            "print(process_containers(10))\n"
        )
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0"
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "containers.py"
            bp = Path(td) / "containers_elf"
            sp.write_text(src, encoding="utf-8")

            built, mode = agi.compile_native(
                sp,
                bp,
                mode="pure",
                extra_cxxflags=["-fsanitize=address,undefined,float-cast-overflow", "-fno-sanitize-recover=all"],
            )
            self.assertEqual(mode, "pure-native")
            ldd_out = subprocess.check_output(["ldd", str(built)], text=True)
            self.assertNotIn("libpython", ldd_out)

            res = subprocess.run([str(built)], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stderr, "")
            py_out = subprocess.check_output(["python3", str(sp)], text=True).strip()
            self.assertEqual(res.stdout.strip(), py_out)

            # Runtime traps under ASan+UBSan: list OOB, dict KeyError, tensor size mismatch
            trap_cases = [
                ("list_oob", "xs: list[int] = [1, 2]\nprint(xs[5])\n", "IndexError"),
                ("dict_key", "d: dict[str, int] = {'a': 1}\nprint(d['missing'])\n", "KeyError"),
                ("tensor_mismatch", "import numpy as np\na = np.ones(4)\nb = np.ones(5)\nc = a + b\nprint(c.sum())\n", "ValueError"),
            ]
            for name, tsrc, expected_err in trap_cases:
                tsp = Path(td) / f"{name}.py"
                tbp = Path(td) / f"{name}_elf"
                tsp.write_text(tsrc, encoding="utf-8")
                tbuilt, tmode = agi.compile_native(
                    tsp,
                    tbp,
                    mode="pure",
                    extra_cxxflags=["-fsanitize=address,undefined", "-fno-sanitize-recover=all"],
                )
                self.assertEqual(tmode, "pure-native")
                tres = subprocess.run([str(tbuilt)], capture_output=True, text=True, env=env)
                self.assertNotEqual(tres.returncode, 0, f"{name} must exit non-zero")
                self.assertIn(expected_err, tres.stderr)
                self.assertNotIn("AddressSanitizer", tres.stderr)
                self.assertNotIn("runtime error:", tres.stderr)

    def test_05_pure_native_aot_numpy_tensor_and_b4_fallbacks(self) -> None:
        # Float arange compiles to zero-libpython pure-native ELF
        src_float = (
            "import numpy as np\n"
            "a = np.arange(1.0, 100001.0)\n"
            "b = np.ones(100000)\n"
            "c = a * 2.0 + b\n"
            "d = np.dot(a, c)\n"
            "print(int(d), int(c.sum()))\n"
        )
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0"
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "tensor_pure.py"
            bp = Path(td) / "tensor_pure_elf"
            sp.write_text(src_float, encoding="utf-8")

            built, mode = agi.compile_native(
                sp,
                bp,
                mode="auto",
                extra_cxxflags=["-fsanitize=address,undefined", "-fno-sanitize-recover=all"],
            )
            self.assertEqual(mode, "pure-native")
            ldd_out = subprocess.check_output(["ldd", str(built)], text=True)
            self.assertNotIn("libpython", ldd_out)

            res = subprocess.run([str(built)], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            py_out = subprocess.check_output(["python3", str(sp)], text=True).strip()
            self.assertEqual(res.stdout.strip(), py_out)

            # B4 end-to-end: all-int np.arange(1, 1000001) falls back to hybrid-pypi and matches exact int64 output
            src_int = (
                "import numpy as np\n"
                "a = np.arange(1, 1000001)\n"
                "print(int(np.dot(a, a)))\n"
            )
            isp = Path(td) / "int_arange.py"
            ibp = Path(td) / "int_arange_elf"
            isp.write_text(src_int, encoding="utf-8")
            ibuilt, imode = agi.compile_native(isp, ibp, mode="auto")
            self.assertEqual(imode, "hybrid-pypi")
            i_out = subprocess.check_output([str(ibuilt)], text=True).strip()
            i_py_out = subprocess.check_output(["python3", str(isp)], text=True).strip()
            self.assertEqual(i_out, i_py_out)
            self.assertEqual(i_out, "333333833333500000")

        # Assert exact rejection reasons for B4 variants & AOT safety traps
        reject_cases = [
            ("import numpy as np\nn: int = 10\na = np.arange(n)\n", "float64"),
            ("import numpy as np\na = np.arange(-1, 5)\n", "float64"),
            ("import numpy as np\nxs: list[int] = [1, 2]\na = np.arange(len(xs))\n", "float64"),
            ("import numpy as np\na = np.full(3, 7)\n", "full() requires (int, float)"),
            ("import numpy as np\na = np.array([1, 2, 3])\n", "unsupported tensor call"),
            ("from numpy import arange\na = arange(5)\n", "from numpy import"),
            ("import numpy as np\na = np.ones((2, 3))\n", "Tuple"),
            ("import numpy as np\na = np.ones(4)\nb = a\nb += 1.0\n", "invalid augassign"),
            ("import numpy as np\na = np.ones(4)\na[0] = 2.0\n", "unsupported subscript assignment"),
            ("xs: list[int] = [1, 2]\nys = xs\nys.append(3)\n", "aliasing mutable list/dict"),
            ("xs: list[int] = [1]\nzs: list[int] = [2]\nys = xs if True else zs\nys.append(3)\n", "aliasing mutable list/dict"),
            ("grid: list[list[int]] = [[1], [2]]\nrow = grid[0]\nrow.append(9)\n", "unsupported list element type"),
            ("xs: list[int] = [1]\ngrid = [xs]\n", "unsupported list element type"),
            ("grid: list[list[int]] = [[1]]\nfor row in grid:\n    row.append(1)\n", "unsupported list element type"),
            ("bs: list[bool] = [True, False]\n", "unsupported list element type"),
            ("d: dict[str, int] = {'a': 1}\nd2 = d\n", "aliasing mutable list/dict"),
            ("xs: list[int] = [1, 2]\nfor v in xs:\n    xs.append(v)\n", "iterator invalidation"),
            ("xs: list[int] = [1, 2]\nfor v in xs:\n    xs = [3]\n", "reassigning iterated list"),
            ("def f(xs: list[int]) -> int:\n    return len(xs)\n", "passing mutable list/dict"),
            ("def f() -> list[int]:\n    xs: list[int] = [1]\n    return xs\n", "returning mutable list/dict"),
            ("xs: list[int] = [1]\nys: list[int] = [1]\nprint(xs == ys)\n", "container comparison"),
            ("import numpy as np\na = np.ones(4)\nb = np.ones(4)\nprint(a == b)\n", "tensor comparison"),
        ]
        for src_case, reason_sub in reject_cases:
            an = agi.analyze_script(src_case)
            self.assertFalse(an.can_pure_native, f"should reject: {src_case}")
            joined = "; ".join(an.pypi_or_dynamic_reasons)
            self.assertIn(reason_sub, joined, f"expected '{reason_sub}' in '{joined}'")


if __name__ == "__main__":
    unittest.main(verbosity=2)
