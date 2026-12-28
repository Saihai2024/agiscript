"""Unit tests for AGI Script 5.0 Self-Developed Binary VM, In-Process x86_64 Compiler, and No-GIL Pool."""

from __future__ import annotations

import hashlib
import math
import random
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import agiscript as agi
from agiscript.vm import (
    AGIB_MAGIC,
    OP_ADD_IMM,
    OP_ADDI,
    OP_CMPEQ,
    OP_CMPLE,
    OP_CMPLT,
    OP_CMPNE,
    OP_DIVI,
    OP_FOR_STEP,
    OP_JNZ,
    OP_JZ,
    OP_LOADI,
    OP_MODI,
    OP_MOV,
    OP_MULI,
    OP_RET_I,
    OP_SUBI,
    AgibIntegrityError,
    CompiledProgram,
    ContractViolationError,
    SandboxTimeoutError,
    is_vm_available,
)


def _py_sum_primes(limit: int) -> int:
    total = 0
    for n in range(2, limit + 1):
        is_p = 1
        i = 2
        while i * i <= n:
            if n % i == 0:
                is_p = 0
                break
            i += 1
        if is_p == 1:
            total += n
    return total


def _py_leibniz_pi(iters: int) -> float:
    acc = 0.0
    sign = 1.0
    for k in range(iters):
        acc += sign / (2 * k + 1)
        sign = -sign
    return acc * 4.0


def _py_collatz_steps(n: int) -> int:
    steps = 0
    while n > 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps


class TestAgiVM(unittest.TestCase):
    def test_01_vm_and_native_x64_parity(self) -> None:
        self.assertTrue(is_vm_available())
        vm_primes = agi.compile_vm(_py_sum_primes)
        t0 = time.perf_counter()
        jit_primes = agi.native_jit(_py_sum_primes)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(compile_ms, 50.0, f"in-process x64 compile too slow: {compile_ms:.2f}ms")

        ref = _py_sum_primes(2000)
        self.assertEqual(vm_primes(2000), ref)
        self.assertEqual(jit_primes(2000), ref)

    def test_02_float_arithmetic_and_return(self) -> None:
        vm_pi = agi.compile_vm(_py_leibniz_pi)
        jit_pi = agi.native_jit(_py_leibniz_pi)
        ref = _py_leibniz_pi(5000)
        self.assertAlmostEqual(vm_pi(5000), ref, places=12)
        self.assertAlmostEqual(jit_pi(5000), ref, places=12)

    def test_03_agib_binary_roundtrip(self) -> None:
        prog = agi.compile_vm(_py_collatz_steps)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "collatz.agib"
            prog.save_agib(path)
            loaded_vm = CompiledProgram.load_agib(path, compile_x64=False)
            loaded_x64 = CompiledProgram.load_agib(path, compile_x64=True)
            for x in (1, 7, 27, 97, 871):
                ref = _py_collatz_steps(x)
                self.assertEqual(loaded_vm(x), ref)
                self.assertEqual(loaded_x64(x), ref)

    def test_04_nogil_high_concurrency_100k_tasks(self) -> None:
        vm_collatz = agi.compile_vm(_py_collatz_steps)
        jit_collatz = agi.native_jit(_py_collatz_steps)
        tasks = np.arange(1, 100_001, dtype=np.int64)

        res_vm = vm_collatz.parallel_map(tasks)
        res_x64 = jit_collatz.parallel_map(tasks)
        self.assertEqual(res_vm.shape, (100_000,))
        np.testing.assert_array_equal(res_vm, res_x64)
        for idx in (0, 6, 26, 96, 870, 99999):
            self.assertEqual(int(res_x64[idx]), _py_collatz_steps(int(tasks[idx])))

    def test_05_differential_fuzzing_1000_programs(self) -> None:
        """1000 组 AGI-VM vs x86_64-RegAlloc 差分模糊测试（真触发 CMP+JZ/JNZ 融合、溢出槽、FOR_STEP、ADD_IMM、未初始化读与极值）."""
        rng = random.Random(20260501)
        arith_ops = (OP_ADDI, OP_SUBI, OP_MULI, OP_DIVI, OP_MODI)
        cmp_ops = (OP_CMPLT, OP_CMPLE, OP_CMPEQ, OP_CMPNE)
        fused_pairs_seen: set[tuple[int, int]] = set()
        total_fusions = 0

        for case_idx in range(1000):
            # r[0..2]=args, r[3..n_work-1]=工作寄存器(14~18 个强压溢出槽), r[40..47]=专用融合条件寄存器(单写单读)
            n_work = rng.randint(14, 18)
            const_i = [rng.randint(-50, 50) for _ in range(8)] + [0, 1, -1, 5, -(1 << 63)]
            code: list[tuple[int, int, int, int, int]] = []
            # 故意保留 2 个工作寄存器不初始化，验证 JIT 栈槽清零与 VM 语义一致
            for r in range(3, n_work - 2):
                code.append((OP_LOADI, r, 0, 0, rng.randrange(len(const_i))))

            # 随机生成算术 + ADD_IMM + 专用融合 CMP+JZ/JNZ 块
            n_blocks = rng.randint(2, 4)
            for b_idx in range(n_blocks):
                for _ in range(rng.randint(3, 5)):
                    op = rng.choice(arith_ops)
                    dst = rng.randrange(3, n_work)
                    lhs = rng.randrange(n_work)
                    rhs = rng.randrange(n_work)
                    code.append((op, dst, lhs, rhs, 0))
                # 覆盖 OP_ADD_IMM
                imm_dst = rng.randrange(3, n_work)
                code.append((OP_ADD_IMM, imm_dst, rng.randrange(n_work), 0, rng.randint(-30, 30)))
                # 专用融合寄存器 r[40 + b_idx]，def_count==1 && read_count==1 保证真触发融合
                c_op = cmp_ops[(case_idx + b_idx) % len(cmp_ops)]
                jmp_op = OP_JZ if ((case_idx // 4 + b_idx) % 2 == 0) else OP_JNZ
                c_dst = 40 + b_idx
                c_l = rng.randrange(n_work)
                c_r = rng.randrange(n_work)
                code.append((c_op, c_dst, c_l, c_r, 0))
                jmp_idx = len(code)
                code.append((jmp_op, c_dst, 0, 0, 0))
                fused_pairs_seen.add((c_op, jmp_op))
                # 分支体
                dst = rng.randrange(3, n_work)
                code.append((OP_ADDI, dst, dst, rng.randrange(n_work), 0))
                code.append((OP_MOV, 3, dst, 0, 0))
                code[jmp_idx] = (jmp_op, c_dst, 0, 0, len(code))

            # 加入有界回跳 OP_FOR_STEP (r[30]=0, r[31]=1, r[32]=5)
            code.append((OP_LOADI, 30, 0, 0, 8))   # 0
            code.append((OP_LOADI, 31, 0, 0, 9))   # 1
            code.append((OP_LOADI, 32, 0, 0, 11))  # 5
            loop_body = len(code)
            code.append((OP_ADDI, 3, 3, 30, 0))
            code.append((OP_FOR_STEP, 30, 31, 32, loop_body))

            # 归约所有工作寄存器到 r[3]
            for r in range(4, n_work):
                code.append((OP_ADDI, 3, 3, r, 0))
            code.append((OP_RET_I, 3, 0, 0, 0))

            prog = CompiledProgram(
                f"fuzz_{case_idx}",
                3,
                code,
                const_i,
                [],
                ret_is_float=False,
                compile_x64=True,
            )
            self.assertGreaterEqual(prog.fusion_count, n_blocks, f"case {case_idx} did not trigger CMP+Jcc fusion")
            total_fusions += prog.fusion_count
            if case_idx % 50 == 0:
                args = (-(1 << 63), -1, 0)
            else:
                args = (rng.randint(-1000, 1000), rng.randint(-1000, 1000), rng.randint(-1000, 1000))
            vm_res = prog.run_vm(*args)
            x64_res = prog(*args)
            self.assertEqual(
                x64_res,
                vm_res,
                f"fuzz case {case_idx} mismatch: args={args} vm={vm_res} x64={x64_res}",
            )

        self.assertEqual(len(fused_pairs_seen), 8)
        self.assertGreaterEqual(total_fusions, 2000)

    def test_06_contract_pass_and_counterexample_shrinking(self) -> None:
        @agi.contract(
            requires=lambda x: x >= 0,
            ensures=lambda x, res: res == x * (x + 1) // 2,
            domains=[(0, 200)],
            trials=128,
        )
        def tri_sum(n: int) -> int:
            s = 0
            for i in range(n + 1):
                s += i
            return s

        self.assertEqual(tri_sum(100), 5050)
        self.assertIsNotNone(tri_sum.contract_report)
        self.assertTrue(tri_sum.contract_report["passed"])
        self.assertTrue(tri_sum.contract_report["parity_checked"])

        # 故意构造在 x >= 10 时出错的函数，验证契约能发现并收缩出最小反例 (10,)
        with self.assertRaises(ContractViolationError) as ctx:
            @agi.contract(
                requires=lambda x: x >= 0,
                ensures=lambda x, res: res == x * 2,
                domains=[(0, 200)],
                trials=256,
            )
            def buggy_double(x: int) -> int:
                if x >= 10:
                    return x * 2 + 1
                return x * 2

        self.assertEqual(ctx.exception.counterexample, (10,))
        self.assertEqual(ctx.exception.result, 21)

    def test_07_sandbox_max_steps_timeout(self) -> None:
        def infinite_loop(x: int) -> int:
            while x >= 0:
                x += 1
            return x

        prog = agi.compile_vm(infinite_loop)
        with self.assertRaises(SandboxTimeoutError):
            prog.run_sandbox(0, max_steps=5000)

        # 正常有界函数在预算内应成功返回
        bounded = agi.compile_vm(_py_collatz_steps)
        self.assertEqual(bounded.run_sandbox(27, max_steps=100_000), _py_collatz_steps(27))

    def test_08_agib_v2_sha256_tamper_detection_and_audit(self) -> None:
        prog = agi.native_jit(_py_collatz_steps)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "collatz_v2.agib"
            prog.save_agib(path)
            self.assertIsNotNone(prog.agib_sha256)
            self.assertEqual(len(prog.agib_sha256 or ""), 64)

            loaded = CompiledProgram.load_agib(path, compile_x64=True)
            self.assertEqual(loaded.agib_sha256, prog.agib_sha256)
            self.assertEqual(loaded(27), _py_collatz_steps(27))

            # 篡改负载中的 1 个字节，必须触发 AgibIntegrityError
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 0xFF
            path.write_bytes(bytes(raw))
            with self.assertRaises(AgibIntegrityError):
                CompiledProgram.load_agib(path, compile_x64=True)

        ledger = agi.audit()
        self.assertEqual(ledger["version"], "5.1.0")
        self.assertTrue(ledger["native_vm_available"])
        self.assertTrue(ledger["x86_64_regalloc_jit_available"])
        self.assertTrue(ledger["sandbox_available"])
        self.assertTrue(ledger["qgraph_native"])
        self.assertTrue(ledger["brain_train_native"])
        self.assertTrue(any(p["name"] == "_py_collatz_steps" for p in ledger["registered_programs"]))

    def test_09_semantics_parity_and_compile_time_guards(self) -> None:
        """回归验收 B1-B6: Python floor 除/模、末尾落出返回、for/range 冻结与负步长、非法语法/类型显式拒绝、未初始化清零."""
        # B1: floor div & mod (含负数与 INT64_MIN // -1)
        def floor_div(a: int, b: int) -> int:
            return a // b

        def floor_mod(a: int, b: int) -> int:
            return a % b

        vm_d, x64_d = agi.compile_vm(floor_div), agi.native_jit(floor_div)
        vm_m, x64_m = agi.compile_vm(floor_mod), agi.native_jit(floor_mod)
        for a, b in ((-7, 2), (7, -2), (-7, -2), (7, 2), (-8, 2), (8, -2), (0, -3)):
            self.assertEqual(vm_d(a, b), a // b)
            self.assertEqual(x64_d(a, b), a // b)
            self.assertEqual(vm_m(a, b), a % b)
            self.assertEqual(x64_m(a, b), a % b)
        for a, b in ((7, 0), (-(1 << 63), -1)):
            self.assertEqual(vm_d(a, b), 0)
            self.assertEqual(x64_d(a, b), 0)
            self.assertEqual(vm_m(a, b), 0)
            self.assertEqual(x64_m(a, b), 0)

        # B2: 控制流跳到函数末尾时默认返回 0，不误返 r[0]
        def maybe_one(x: int) -> int:
            if x > 0:
                return 1

        self.assertEqual(agi.compile_vm(maybe_one)(-5), 0)
        self.assertEqual(agi.native_jit(maybe_one)(-5), 0)

        # B3: ~x 编译期显式拒绝，+x 正常
        def bit_not(x: int) -> int:
            return ~x

        with self.assertRaises(TypeError):
            agi.compile_vm(bit_not)

        # B4: range 负步长、循环结束保留末值、循环体修改 n 不改变边界
        def range_checks(n: int) -> int:
            s = 0
            for i in range(n, 0, -2):
                s += i
                n = 0
            return s * 100 + i

        ref = range_checks(10)
        self.assertEqual(agi.compile_vm(range_checks)(10), ref)
        self.assertEqual(agi.native_jit(range_checks)(10), ref)

        # B5: 混合返回类型 / 变量变型 / 浮点条件 / not float 均在编译期显式报错
        def mix_ret(x: int) -> float:
            if x > 0:
                return 1
            return 1.5

        def flip_type(x: int) -> int:
            a = 1.5
            a = x
            return a

        def float_cond(x: int) -> int:
            f = x / 2
            if f:
                return 1
            return 0

        def not_float(x: int) -> int:
            f = x / 2
            return not f

        for bad_fn in (mix_ret, flip_type, float_cond, not_float):
            with self.assertRaises(TypeError):
                agi.compile_vm(bad_fn)

        # B6: 未初始化浮点/整数槽在 VM 与 x64 均为 0
        def cond_float(n: int) -> float:
            if n > 0:
                a = 1.5
            return a

        # 编译期未初始化变量 a 会因先在 if 分支定义而被分配槽位，n<=0 时读未写槽位必须返回 0.0
        vm_cf = agi.compile_vm(cond_float)
        x64_cf = agi.native_jit(cond_float)
        self.assertEqual(vm_cf(0), 0.0)
        self.assertEqual(x64_cf(0), 0.0)
        self.assertEqual(x64_cf(1), 1.5)

    def test_10_malicious_bytecode_validation_and_sandbox_bounds(self) -> None:
        """回归验收 B7: 重算合法 SHA-256 的恶意 .agib（非法 op/越界 reg/越界常量/越界跳转/超量参数）必须被校验器拦截."""
        def _write_signed_agib(path: Path, n_args: int, code: list[tuple[int, int, int, int, int]], ci: list[int]) -> None:
            name_b = b"evil"
            payload = bytearray(struct.pack("<IIIIII", len(name_b), n_args, 0, len(code), len(ci), 0))
            payload += name_b
            for ins in code:
                payload += struct.pack("<BBBBi", *ins)
            for v in ci:
                payload += struct.pack("<q", v)
            digest = hashlib.sha256(bytes(payload)).digest()
            path.write_bytes(AGIB_MAGIC + digest + bytes(payload))

        malicious_cases = [
            ("bad_op", 1, [(99, 0, 0, 0, 0)], [0]),
            ("bad_reg", 1, [(OP_LOADI, 64, 0, 0, 0), (OP_RET_I, 0, 0, 0, 0)], [0]),
            ("bad_const", 1, [(OP_LOADI, 0, 0, 0, 99), (OP_RET_I, 0, 0, 0, 0)], [0]),
            ("bad_jmp", 1, [(OP_JZ, 0, 0, 0, 999), (OP_RET_I, 0, 0, 0, 0)], [0]),
            ("too_many_args", 65, [(OP_RET_I, 0, 0, 0, 0)], [0]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for label, n_args, code, ci in malicious_cases:
                p = Path(td) / f"{label}.agib"
                _write_signed_agib(p, n_args, code, ci)
                with self.assertRaises(ValueError, msg=f"malicious case {label} was not rejected"):
                    CompiledProgram.load_agib(p, compile_x64=True)

        # run_sandbox 必须拒绝 max_steps <= 0
        prog = agi.compile_vm(_py_collatz_steps)
        with self.assertRaises(ValueError):
            prog.run_sandbox(7, max_steps=0)
        with self.assertRaises(ValueError):
            prog.run_sandbox(7, max_steps=-10)

    def test_11_loop_else_range_overflow_and_edge_cases(self) -> None:
        """回归验收 N1/N2 及边界项: while/for-else 拒绝、INT64 两端 range 步进溢出不死循环、-0.0、常量溢出与坏 .agib."""
        # N1: while ... else 与 for ... else 必须编译期抛 SyntaxError
        def bad_while_else(n: int) -> int:
            while n > 0:
                n -= 1
            else:
                return 7
            return 1

        def bad_for_else(n: int) -> int:
            for i in range(n):
                if i == 3:
                    break
            else:
                return 9
            return 1

        with self.assertRaises(SyntaxError):
            agi.compile_vm(bad_while_else)
        with self.assertRaises(SyntaxError):
            agi.compile_vm(bad_for_else)

        # N2: INT64_MAX / INT64_MIN 两端 |step| > 1 不得回绕死循环
        def pos_step_edge(start: int, stop: int) -> int:
            c = 0
            for _ in range(start, stop, 2):
                c += 1
            return c

        def neg_step_edge(start: int, stop: int) -> int:
            c = 0
            for _ in range(start, stop, -2):
                c += 1
            return c

        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        vm_pos = agi.compile_vm(pos_step_edge)
        vm_neg = agi.compile_vm(neg_step_edge)
        self.assertEqual(vm_pos.run_sandbox(i64_max - 1, i64_max, max_steps=5000), 1)
        self.assertEqual(vm_neg.run_sandbox(i64_min + 1, i64_min, max_steps=5000), 1)

        # x64 路径放进带超时的子进程验证不会死循环
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "run_n2_x64.py"
            script.write_text(
                "import agiscript as agi\n"
                "def pos_e(a, b):\n"
                "    c = 0\n"
                "    for _ in range(a, b, 2):\n"
                "        c += 1\n"
                "    return c\n"
                "def neg_e(a, b):\n"
                "    c = 0\n"
                "    for _ in range(a, b, -2):\n"
                "        c += 1\n"
                "    return c\n"
                "jp = agi.native_jit(pos_e)\n"
                "jn = agi.native_jit(neg_e)\n"
                "mx = (1 << 63) - 1\n"
                "mn = -(1 << 63)\n"
                "assert jp(mx - 1, mx) == 1 and jn(mn + 1, mn) == 1\n"
            )
            proc = subprocess.run([sys.executable, str(script)], timeout=10, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"x64 N2 subprocess failed: {proc.stderr}")

        # 浮点 -0.0 保留符号位 & int64 超范围字面量显式抛 OverflowError
        def neg_zero() -> float:
            x = 0.0
            return -x

        self.assertEqual(math.copysign(1.0, agi.compile_vm(neg_zero)()), -1.0)
        self.assertEqual(math.copysign(1.0, agi.native_jit(neg_zero)()), -1.0)

        def huge_lit() -> int:
            return 1000000000000000000000000

        with self.assertRaises(OverflowError):
            agi.compile_vm(huge_lit)

        # .agib 截断与空代码拒绝
        with tempfile.TemporaryDirectory() as td:
            p_trunc = Path(td) / "trunc.agib"
            p_trunc.write_bytes(AGIB_MAGIC + b"\x00" * 10)
            with self.assertRaises(AgibIntegrityError):
                CompiledProgram.load_agib(p_trunc, compile_x64=True)

            p_empty = Path(td) / "empty.agib"
            payload = struct.pack("<IIIIII", 1, 0, 0, 0, 0, 0) + b"x"
            p_empty.write_bytes(AGIB_MAGIC + hashlib.sha256(payload).digest() + payload)
            with self.assertRaises(ValueError):
                CompiledProgram.load_agib(p_empty, compile_x64=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
