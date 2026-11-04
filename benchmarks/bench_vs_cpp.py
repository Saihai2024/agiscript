"""
Python 4.0 vs Pure Python 3 vs Native C++23 (-O3) Benchmark Suite
=================================================================
Runs 3 iterations per benchmark and reports min..max latency and speedup:
1. Prime Counting π(300,000) via trial division
2. Mandelbrot Set (400 x 400, max_iter=256)
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Tuple

import agiscript as py4


def pure_python_primes(limit: int) -> int:
    count = 0
    for n in range(2, limit + 1):
        is_p = 1
        i = 2
        while i * i <= n:
            if n % i == 0:
                is_p = 0
                break
            i += 1
        count += is_p
    return count


@py4.jit(parallel=False)
def py4_jit_singlecore_primes(limit: int) -> int:
    count = 0
    for n in range(2, limit + 1):
        is_p = 1
        i = 2
        while i * i <= n:
            if n % i == 0:
                is_p = 0
                break
            i += 1
        count += is_p
    return count


@py4.jit(parallel=True)
def py4_jit_multicore_primes(limit: int) -> int:
    count = 0
    for n in range(2, limit + 1):
        is_p = 1
        i = 2
        while i * i <= n:
            if n % i == 0:
                is_p = 0
                break
            i += 1
        count += is_p
    return count


def pure_python_mandelbrot(width: int, height: int, max_iter: int) -> int:
    total = 0
    for y in range(height):
        ci = (y / height) * 2.0 - 1.0
        for x in range(width):
            cr = (x / width) * 3.5 - 2.5
            zr = 0.0
            zi = 0.0
            it = 0
            while zr * zr + zi * zi <= 4.0 and it < max_iter:
                tmp = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = tmp
                it += 1
            total += it
    return total


def measure_3x(fn: Callable[[], int]) -> Tuple[int, List[float]]:
    # Warmup once (for JIT specialization)
    res = fn()
    times_ms: List[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return res, times_ms


def build_reference_cpp_lib() -> ctypes.CDLL:
    cpp_src = """
    #include <cstdint>
    extern "C" long long ref_cpp_primes_1core(long long limit) {
        long long count = 0;
        for (long long n = 2; n <= limit; ++n) {
            long long is_p = 1;
            for (long long i = 2; i * i <= n; ++i) {
                if (n % i == 0) { is_p = 0; break; }
            }
            count += is_p;
        }
        return count;
    }
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="py4_cpp_ref_"))
    cpp_file = tmp_dir / "ref.cpp"
    so_file = tmp_dir / "ref.so"
    cpp_file.write_text(cpp_src, encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++23", "-O3", "-march=native", "-shared", "-fPIC", str(cpp_file), "-o", str(so_file)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_file))
    lib.ref_cpp_primes_1core.argtypes = [ctypes.c_longlong]
    lib.ref_cpp_primes_1core.restype = ctypes.c_longlong
    return lib


def main() -> None:
    limit = 300_000
    ref_lib = build_reference_cpp_lib()

    r_py, t_py = measure_3x(lambda: pure_python_primes(limit))
    r_cpp1, t_cpp1 = measure_3x(lambda: int(ref_lib.ref_cpp_primes_1core(limit)))
    r_jit1, t_jit1 = measure_3x(lambda: int(py4_jit_singlecore_primes(limit)))
    r_jit_mc, t_jit_mc = measure_3x(lambda: int(py4_jit_multicore_primes(limit)))
    r_native_mc, t_native_mc = measure_3x(lambda: int(py4._py4_native.prime_count_cpp(limit, 0)))

    assert r_py == r_cpp1 == r_jit1 == r_jit_mc == r_native_mc == 25997

    mw, mh, miter = 300, 300, 256
    m_py, mt_py = measure_3x(lambda: pure_python_mandelbrot(mw, mh, miter))
    m_cpp1, mt_cpp1 = measure_3x(lambda: int(py4._py4_native.mandelbrot_cpp(mw, mh, miter, 1)))
    m_cpp_mc, mt_cpp_mc = measure_3x(lambda: int(py4._py4_native.mandelbrot_cpp(mw, mh, miter, 0)))
    assert m_py == m_cpp1 == m_cpp_mc

    py_med = sorted(t_py)[1]
    cpp1_med = sorted(t_cpp1)[1]
    jit1_med = sorted(t_jit1)[1]
    jit_mc_med = sorted(t_jit_mc)[1]
    native_mc_med = sorted(t_native_mc)[1]

    m_py_med = sorted(mt_py)[1]
    m_cpp1_med = sorted(mt_cpp1)[1]
    m_cpp_mc_med = sorted(mt_cpp_mc)[1]

    print("=" * 84)
    print(f"DAXY Python 4.0 Benchmark Suite (3 runs each, CPU cores={py4.CPU_COUNT})")
    print("=" * 84)
    print(f"[Benchmark 1] Prime Counting π({limit:,}) = {r_py}")
    print(f"  - Pure Python bytecode (1 core, GIL)      : {min(t_py):.2f}..{max(t_py):.2f} ms (median {py_med:.2f} ms) [1.0x]")
    print(f"  - Native C++23 -O3 baseline (1 core)      : {min(t_cpp1):.2f}..{max(t_cpp1):.2f} ms (median {cpp1_med:.2f} ms) [{py_med / cpp1_med:.1f}x faster]")
    print(f"  - Python 4.0 @jit (1 core C++23)          : {min(t_jit1):.2f}..{max(t_jit1):.2f} ms (median {jit1_med:.2f} ms) [{py_med / jit1_med:.1f}x faster, {cpp1_med / jit1_med:.2f}x of C++]")
    print(f"  - Python 4.0 @jit(parallel=True, No-GIL)  : {min(t_jit_mc):.2f}..{max(t_jit_mc):.2f} ms (median {jit_mc_med:.2f} ms) [{py_med / jit_mc_med:.1f}x faster]")
    print(f"  - Python 4.0 _py4_native (No-GIL OpenMP)  : {min(t_native_mc):.2f}..{max(t_native_mc):.2f} ms (median {native_mc_med:.2f} ms) [{py_med / native_mc_med:.1f}x faster]")
    print("-" * 84)
    print(f"[Benchmark 2] Mandelbrot ({mw}x{mh}, max_iter={miter}) = {m_py}")
    print(f"  - Pure Python bytecode (1 core, GIL)      : {min(mt_py):.2f}..{max(mt_py):.2f} ms (median {m_py_med:.2f} ms) [1.0x]")
    print(f"  - Python 4.0 Native C++23 (1 core)        : {min(mt_cpp1):.2f}..{max(mt_cpp1):.2f} ms (median {m_cpp1_med:.2f} ms) [{m_py_med / m_cpp1_med:.1f}x faster]")
    print(f"  - Python 4.0 Native C++23 (No-GIL {py4.CPU_COUNT}-core) : {min(mt_cpp_mc):.2f}..{max(mt_cpp_mc):.2f} ms (median {m_cpp_mc_med:.2f} ms) [{m_py_med / m_cpp_mc_med:.1f}x faster]")
    print("=" * 84)


if __name__ == "__main__":
    main()
