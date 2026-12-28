"""Tests for pure-native zero-libpython execution (agi-run & --compile-native) and PyPI hybrid compatibility."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import agiscript as agi

ROOT = Path(__file__).resolve().parent.parent
BIN_AGI = ROOT / "bin" / "agi"
BIN_AGI_RUN = ROOT / "bin" / "agi-run"


class TestNativeAotAndRunner(unittest.TestCase):
    def test_01_agi_run_zero_libpython_and_agib_execution(self) -> None:
        ldd_out = subprocess.check_output(["ldd", str(BIN_AGI_RUN)], text=True)
        self.assertNotIn("libpython", ldd_out)

        @agi.native_jit
        def sum_squares(n: int) -> int:
            acc = 0
            for i in range(1, n + 1):
                acc = acc + i * i
            return acc

        with tempfile.TemporaryDirectory() as td:
            agib = Path(td) / "sum_sq.agib"
            sum_squares.save_agib(agib)

            # Direct agi-run x86_64 machine code
            out_x64 = subprocess.check_output([str(BIN_AGI_RUN), str(agib), "100"], text=True).strip()
            self.assertEqual(out_x64, "338350")

            # Direct agi-run VM mode
            out_vm = subprocess.check_output([str(BIN_AGI_RUN), "--vm", str(agib), "100"], text=True).strip()
            self.assertEqual(out_vm, "338350")

            # Fast-path through bin/agi foo.agib
            out_fast = subprocess.check_output([str(BIN_AGI), str(agib), "100"], text=True).strip()
            self.assertEqual(out_fast, "338350")

            # Fast-path with --sandbox through bin/agi
            proc_fast_sb = subprocess.run(
                [str(BIN_AGI), "--sandbox", "10", str(agib), "1000"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_fast_sb.returncode, 124)

            # B2 regression: --sandbox 0 / -5 / abc must be rejected (no fail-open)
            for bad in ("0", "-5", "abc", "12abc"):
                p = subprocess.run([str(BIN_AGI_RUN), "--sandbox", bad, str(agib), "10"], capture_output=True, text=True)
                self.assertEqual(p.returncode, 2, f"expected rc=2 for --sandbox {bad}, got {p.returncode}")

            # B3 regression: wrong argument count or non-integer argument must be rejected
            p_missing = subprocess.run([str(BIN_AGI_RUN), str(agib)], capture_output=True, text=True)
            self.assertEqual(p_missing.returncode, 2)
            p_extra = subprocess.run([str(BIN_AGI_RUN), str(agib), "10", "20"], capture_output=True, text=True)
            self.assertEqual(p_extra.returncode, 2)
            p_badarg = subprocess.run([str(BIN_AGI_RUN), str(agib), "12abc"], capture_output=True, text=True)
            self.assertEqual(p_badarg.returncode, 2)

            # B2 frontend regression: agi --sandbox* on .py must return 2 with zero side effects
            marker = Path(td) / "side_effect.txt"
            py_script = Path(td) / "boom.py"
            py_script.write_text(f"open({str(marker)!r}, 'w').write('ran')\n", encoding="utf-8")
            for cli_args in (
                ["--sandbox=100", str(py_script)],
                ["--sandbox", str(py_script)],
                ["--sandbox", "100", str(py_script)],
            ):
                p = subprocess.run([str(BIN_AGI), *cli_args], capture_output=True, text=True)
                self.assertEqual(p.returncode, 2, f"expected rc=2 for {cli_args}, got {p.returncode}")
                self.assertFalse(marker.exists(), f"side effect occurred for {cli_args}")

    def test_02_pure_native_aot_zero_libpython_and_ubsan(self) -> None:
        src = (
            "import sys\n"
            "def count_primes(limit: int) -> int:\n"
            "    total: int = 0\n"
            "    for n in range(2, limit + 1):\n"
            "        is_p: int = 1\n"
            "        d: int = 2\n"
            "        while d * d <= n:\n"
            "            if n % d == 0:\n"
            "                is_p = 0\n"
            "                break\n"
            "            d += 1\n"
            "        total += is_p\n"
            "    return total\n"
            "def harmonic(n: int) -> float:\n"
            "    acc: float = 0.0\n"
            "    for k in range(1, n + 1):\n"
            "        acc += 1.0 / float(k)\n"
            "    return max(acc, 0.5 if n > 0 else 1.5)\n"
            "n_arg: int = int(sys.argv[1]) if len(sys.argv) > 1 else 1000\n"
            "p_cnt: int = count_primes(n_arg)\n"
            "h_val: float = harmonic(4)\n"
            "print(p_cnt, h_val)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "primes.py"
            out_bin = Path(td) / "primes_native"
            ubsan_bin = Path(td) / "primes_ubsan"
            script.write_text(src, encoding="utf-8")

            built, mode = agi.compile_native(script, out_bin, mode="auto")
            self.assertEqual(mode, "pure-native")
            self.assertTrue(built.exists())

            ldd_out = subprocess.check_output(["ldd", str(built)], text=True)
            self.assertNotIn("libpython", ldd_out)

            out = subprocess.check_output([str(built), "10000"], text=True).strip()
            py_out = subprocess.check_output(["python3", str(script), "10000"], text=True).strip()
            p1, f1 = out.split()
            p2, f2 = py_out.split()
            self.assertEqual(p1, p2)
            self.assertAlmostEqual(float(f1), float(f2), places=12)

            # UBSan verification: zero UB on generated C++
            ub_built, ub_mode = agi.compile_native(
                script,
                ubsan_bin,
                mode="pure",
                extra_cxxflags=["-fsanitize=undefined,float-cast-overflow", "-fno-sanitize-recover=all"],
            )
            self.assertEqual(ub_mode, "pure-native")
            ub_res = subprocess.run([str(ub_built), "1000"], capture_output=True, text=True)
            self.assertEqual(ub_res.returncode, 0, ub_res.stderr)
            self.assertEqual(ub_res.stderr, "")

    def test_03_b1_traps_rejected_or_runtime_trapped(self) -> None:
        """B1 regression: static traps fallback to hybrid-pypi; runtime domain/overflow traps exit non-zero."""
        static_traps = [
            "acc = 0\nfor i in range(1, 5):\n    acc += 1.0 / i\nprint(acc)\n",
            "def avg(a, b):\n    return a / b\nprint(avg(1, 2))\n",
            "print(5.5 % 2)\n",
            "a = 0\nprint(a or 5)\n",
            "i = 0\nfor i in range(5):\n    pass\nprint(i)\n",
            "for i in range(5):\n    i += 5\nprint(1)\n",
            "print(1, end='')\n",
            "print(int('10', 2))\n",
            "print(len('中文'))\n",
            "print(max(1, 0.5))\n",
            "print(9007199254740993 == 9007199254740992.0)\n",
            "def f(x: int) -> int:\n    return x + 1\nprint(f(1) + f(2))\n",
            "def bad(x: int) -> int:\n    if x > 0:\n        return 1\n",
        ]
        for idx, code in enumerate(static_traps):
            analysis = agi.analyze_script(code)
            self.assertFalse(
                analysis.can_pure_native,
                f"trap #{idx} should NOT be accepted for pure-native: {code!r}",
            )

        # Runtime traps (overflow, bad shift, bad str-to-int, math domain) must exit non-zero, never silently miscompute
        runtime_traps = [
            "def fact(n: int) -> int:\n    r: int = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\nprint(fact(25))\n",
            "x: int = 1 << 63\nprint(x)\n",
            "x: int = 1 << -1\nprint(x)\n",
            "print(int('1_000'))\n",
            "print(int('12abc'))\n",
            "import math\nprint(math.sqrt(-1.0))\n",
            "print(0.0 ** -1.0)\n",
            "print((-8.0) ** 0.5)\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, code in enumerate(runtime_traps):
                sp = Path(td) / f"rt_{idx}.py"
                bp = Path(td) / f"rt_{idx}_bin"
                sp.write_text(code, encoding="utf-8")
                built, mode = agi.compile_native(
                    sp,
                    bp,
                    mode="pure",
                    extra_cxxflags=["-fsanitize=undefined,float-cast-overflow", "-fno-sanitize-recover=all"],
                )
                self.assertEqual(mode, "pure-native")
                proc = subprocess.run([str(built)], capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0, f"runtime trap #{idx} should fail non-zero, got stdout={proc.stdout!r}")
                self.assertNotIn("runtime error:", proc.stderr, f"UBSan triggered on trap #{idx}: {proc.stderr}")

    def test_04_hybrid_pypi_auto_fallback_and_strict_reject(self) -> None:
        src = (
            "import numpy as np\n"
            "arr = np.arange(1, 11, dtype=np.int64)\n"
            "print(int(arr.sum()))\n"
        )
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "use_numpy.py"
            out_bin = Path(td) / "use_numpy_bin"
            script.write_text(src, encoding="utf-8")

            analysis = agi.analyze_script(src)
            self.assertFalse(analysis.can_pure_native)
            self.assertEqual(analysis.mode, "hybrid-pypi")
            self.assertIn("numpy", analysis.imported_modules)

            with self.assertRaises(RuntimeError):
                agi.compile_native(script, out_bin, mode="pure")

            with self.assertRaises(ValueError):
                agi.compile_native(script, script, mode="auto")

            built, mode = agi.compile_native(script, out_bin, mode="auto")
            self.assertEqual(mode, "hybrid-pypi")
            out = subprocess.check_output([str(built)], text=True).strip()
            self.assertEqual(out, "55")


if __name__ == "__main__":
    unittest.main(verbosity=2)
