"""AGI Script 5.0 自研二进制寄存器 VM、进程内 x86_64 机器码编译器与无 GIL 高并发运行时 (agiscript.vm)."""

from __future__ import annotations

import ast
import ctypes
import hashlib
import inspect
import os
import random
import struct
import textwrap
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# OpCodes (must match src/kernels/agi_vm.cpp)
OP_NOP = 0
OP_LOADI = 1
OP_LOADF = 2
OP_MOV = 3
OP_MOVF = 4
OP_ADDI = 5
OP_SUBI = 6
OP_MULI = 7
OP_DIVI = 8
OP_MODI = 9
OP_ADD_IMM = 10
OP_ADDF = 11
OP_SUBF = 12
OP_MULF = 13
OP_DIVF = 14
OP_CMPLT = 15
OP_CMPLE = 16
OP_CMPEQ = 17
OP_CMPNE = 18
OP_CMPLTF = 19
OP_CMPLEF = 20
OP_JMP = 21
OP_JZ = 22
OP_JNZ = 23
OP_FOR_STEP = 24
OP_I2F = 25
OP_F2I = 26
OP_RET_I = 27
OP_RET_F = 28

AGIB_MAGIC_V1 = b"AGIB0001"
AGIB_MAGIC = b"AGIB0002"


class SandboxTimeoutError(RuntimeError):
    """Raised when AGI-VM sandbox execution exceeds max_steps budget."""


class AgibIntegrityError(ValueError):
    """Raised when a .agib v2 binary fails SHA-256 integrity verification."""


class ContractViolationError(AssertionError):
    """Raised when @agi.contract discovers a counterexample violating ensures."""

    def __init__(self, message: str, *, counterexample: tuple[int, ...], result: int | float) -> None:
        super().__init__(message)
        self.counterexample = counterexample
        self.result = result


_PROGRAM_REGISTRY: list[weakref.ref[Any]] = []


class _InstrC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("a", ctypes.c_uint8),
        ("b", ctypes.c_uint8),
        ("c", ctypes.c_uint8),
        ("imm", ctypes.c_int32),
    ]


_LIB: ctypes.CDLL | None = None
_LOADED = False
_LOAD_LOCK = threading.Lock()


def _load_native() -> ctypes.CDLL | None:
    global _LIB, _LOADED
    if _LOADED:
        return _LIB
    with _LOAD_LOCK:
        if _LOADED:
            return _LIB
        _LIB = _load_native_unlocked()
        _LOADED = True
        return _LIB


def _load_native_unlocked() -> ctypes.CDLL | None:
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = Path(__file__).resolve().parent / f"_agi_vm{ext}"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        ip = ctypes.POINTER(_InstrC)
        i64p = ctypes.POINTER(ctypes.c_int64)
        f64p = ctypes.POINTER(ctypes.c_double)
        vp = ctypes.c_void_p

        lib.agi_vm_exec_i64.argtypes = [ip, ctypes.c_int32, i64p, f64p, i64p, ctypes.c_int32]
        lib.agi_vm_exec_i64.restype = ctypes.c_int64

        if hasattr(lib, "agi_vm_exec_sandbox_i64"):
            lib.agi_vm_exec_sandbox_i64.argtypes = [
                ip,
                ctypes.c_int32,
                i64p,
                f64p,
                i64p,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.agi_vm_exec_sandbox_i64.restype = ctypes.c_int64

        lib.agi_vm_parallel_map_i64.argtypes = [
            ip, ctypes.c_int32, i64p, f64p, i64p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, i64p
        ]
        lib.agi_vm_parallel_map_i64.restype = ctypes.c_int

        if hasattr(lib, "agi_vm_validate_bytecode"):
            lib.agi_vm_validate_bytecode.argtypes = [ip, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
            lib.agi_vm_validate_bytecode.restype = ctypes.c_int32

        lib.agi_jit_compile_x64.argtypes = [ip, ctypes.c_int32, i64p, f64p]
        lib.agi_jit_compile_x64.restype = vp

        if hasattr(lib, "agi_jit_compile_x64_checked"):
            lib.agi_jit_compile_x64_checked.argtypes = [
                ip,
                ctypes.c_int32,
                i64p,
                ctypes.c_int32,
                f64p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.agi_jit_compile_x64_checked.restype = vp

        lib.agi_jit_free_x64.argtypes = [vp]
        lib.agi_jit_free_x64.restype = None

        lib.agi_jit_exec_x64.argtypes = [vp, i64p, ctypes.c_int32]
        lib.agi_jit_exec_x64.restype = ctypes.c_int64

        lib.agi_jit_parallel_map_x64.argtypes = [
            vp, i64p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, i64p
        ]
        lib.agi_jit_parallel_map_x64.restype = ctypes.c_int
        return lib
    except OSError:
        return None


def is_vm_available() -> bool:
    return _load_native() is not None


class _IRBuilder:
    """Compile a restricted Python AST function into AGI-VM 64-bit register bytecode."""

    def __init__(self, fdef: ast.FunctionDef) -> None:
        self.fdef = fdef
        self.code: list[tuple[int, int, int, int, int]] = []
        self.const_i: list[int] = []
        self.const_f: list[float] = []
        self.i_map: dict[int, int] = {}
        self.f_map: dict[float, int] = {}
        self.vars_i: dict[str, int] = {}
        self.vars_f: dict[str, int] = {}
        self.next_ireg = 0
        self.next_freg = 0
        self.loop_stack: list[tuple[list[int], list[int]]] = []  # (break_patches, continue_patches)
        self.ret_is_float = False
        self._ret_kind: str | None = None

        for arg in fdef.args.args:
            self.vars_i[arg.arg] = self._alloc_i()

    def _alloc_i(self) -> int:
        r = self.next_ireg
        if r >= 64:
            raise RuntimeError("AGI-VM 超出 64 整数寄存器上限")
        self.next_ireg += 1
        return r

    def _alloc_f(self) -> int:
        r = self.next_freg
        if r >= 64:
            raise RuntimeError("AGI-VM 超出 64 浮点寄存器上限")
        self.next_freg += 1
        return r

    def _const_i_idx(self, val: int) -> int:
        iv = int(val)
        if iv < -(1 << 63) or iv > (1 << 63) - 1:
            raise OverflowError(f"AGI-VM 整数常量超出 int64 范围: {iv}")
        if iv not in self.i_map:
            self.i_map[iv] = len(self.const_i)
            self.const_i.append(iv)
        return self.i_map[iv]

    def _const_f_idx(self, val: float) -> int:
        if val not in self.f_map:
            self.f_map[val] = len(self.const_f)
            self.const_f.append(float(val))
        return self.f_map[val]

    def emit(self, op: int, a: int = 0, b: int = 0, c: int = 0, imm: int = 0) -> int:
        idx = len(self.code)
        self.code.append((op, a, b, c, imm))
        return idx

    def patch(self, idx: int, target_pc: int) -> None:
        op, a, b, c, _ = self.code[idx]
        self.code[idx] = (op, a, b, c, target_pc)

    def compile(self) -> "CompiledProgram":
        for stmt in self.fdef.body:
            self._stmt(stmt)
        # 始终追加默认返回，避免控制流跳转到代码末尾时隐式落出返回 r[0]
        if self.ret_is_float:
            zf = self._alloc_f()
            self.emit(OP_LOADF, zf, 0, 0, self._const_f_idx(0.0))
            self.emit(OP_RET_F, zf)
        else:
            z = self._alloc_i()
            self.emit(OP_LOADI, z, 0, 0, self._const_i_idx(0))
            self.emit(OP_RET_I, z)
        return CompiledProgram(
            name=self.fdef.name,
            n_args=len(self.fdef.args.args),
            code=self.code,
            const_i=self.const_i,
            const_f=self.const_f,
            ret_is_float=self.ret_is_float,
        )

    def _expr(self, node: ast.AST) -> tuple[int, bool]:
        """Return (reg, is_float)."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                r = self._alloc_i()
                self.emit(OP_LOADI, r, 0, 0, self._const_i_idx(int(node.value)))
                return r, False
            if isinstance(node.value, int):
                r = self._alloc_i()
                self.emit(OP_LOADI, r, 0, 0, self._const_i_idx(node.value))
                return r, False
            if isinstance(node.value, float):
                r = self._alloc_f()
                self.emit(OP_LOADF, r, 0, 0, self._const_f_idx(node.value))
                return r, True
            raise TypeError(f"AGI-VM 暂不支持常量类型: {type(node.value)}")

        if isinstance(node, ast.Name):
            if node.id in self.vars_f:
                return self.vars_f[node.id], True
            if node.id in self.vars_i:
                return self.vars_i[node.id], False
            raise NameError(f"AGI-VM 未定义变量: {node.id}")

        if isinstance(node, ast.UnaryOp):
            reg, is_f = self._expr(node.operand)
            if isinstance(node.op, ast.USub):
                if is_f:
                    neg_one = self._alloc_f()
                    self.emit(OP_LOADF, neg_one, 0, 0, self._const_f_idx(-1.0))
                    out = self._alloc_f()
                    self.emit(OP_MULF, out, reg, neg_one)
                    return out, True
                z = self._alloc_i()
                self.emit(OP_LOADI, z, 0, 0, self._const_i_idx(0))
                out = self._alloc_i()
                self.emit(OP_SUBI, out, z, reg)
                return out, False
            if isinstance(node.op, ast.Not):
                if is_f:
                    raise TypeError("AGI-VM 暂不支持对 float 使用 not，请使用 x == 0.0")
                z = self._alloc_i()
                self.emit(OP_LOADI, z, 0, 0, self._const_i_idx(0))
                out = self._alloc_i()
                self.emit(OP_CMPEQ, out, reg, z)
                return out, False
            if isinstance(node.op, ast.UAdd):
                return reg, is_f
            raise TypeError(f"AGI-VM 暂不支持一元运算符: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            lr, lf = self._expr(node.left)
            rr, rf = self._expr(node.right)
            if isinstance(node.op, ast.Div) or lf or rf:
                if not lf:
                    tmp = self._alloc_f()
                    self.emit(OP_I2F, tmp, lr)
                    lr = tmp
                if not rf:
                    tmp = self._alloc_f()
                    self.emit(OP_I2F, tmp, rr)
                    rr = tmp
                out = self._alloc_f()
                op_map_f = {ast.Add: OP_ADDF, ast.Sub: OP_SUBF, ast.Mult: OP_MULF, ast.Div: OP_DIVF}
                op = op_map_f.get(type(node.op))
                if op is None:
                    raise TypeError(f"AGI-VM 浮点暂不支持运算符: {type(node.op).__name__}")
                self.emit(op, out, lr, rr)
                return out, True
            out = self._alloc_i()
            op_map_i = {
                ast.Add: OP_ADDI,
                ast.Sub: OP_SUBI,
                ast.Mult: OP_MULI,
                ast.FloorDiv: OP_DIVI,
                ast.Mod: OP_MODI,
            }
            op = op_map_i.get(type(node.op))
            if op is None:
                raise TypeError(f"AGI-VM 整数暂不支持运算符: {type(node.op).__name__}")
            self.emit(op, out, lr, rr)
            return out, False

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise SyntaxError("AGI-VM 暂不支持链式比较")
            lr, lf = self._expr(node.left)
            rr, rf = self._expr(node.comparators[0])
            op_node = node.ops[0]
            out = self._alloc_i()
            if lf or rf:
                if not lf:
                    tmp = self._alloc_f()
                    self.emit(OP_I2F, tmp, lr)
                    lr = tmp
                if not rf:
                    tmp = self._alloc_f()
                    self.emit(OP_I2F, tmp, rr)
                    rr = tmp
                if isinstance(op_node, ast.Lt):
                    self.emit(OP_CMPLTF, out, lr, rr)
                elif isinstance(op_node, ast.LtE):
                    self.emit(OP_CMPLEF, out, lr, rr)
                elif isinstance(op_node, ast.Gt):
                    self.emit(OP_CMPLTF, out, rr, lr)
                elif isinstance(op_node, ast.GtE):
                    self.emit(OP_CMPLEF, out, rr, lr)
                else:
                    raise TypeError(f"AGI-VM 浮点暂不支持比较: {type(op_node).__name__}")
                return out, False
            if isinstance(op_node, ast.Lt):
                self.emit(OP_CMPLT, out, lr, rr)
            elif isinstance(op_node, ast.LtE):
                self.emit(OP_CMPLE, out, lr, rr)
            elif isinstance(op_node, ast.Gt):
                self.emit(OP_CMPLT, out, rr, lr)
            elif isinstance(op_node, ast.GtE):
                self.emit(OP_CMPLE, out, rr, lr)
            elif isinstance(op_node, ast.Eq):
                self.emit(OP_CMPEQ, out, lr, rr)
            elif isinstance(op_node, ast.NotEq):
                self.emit(OP_CMPNE, out, lr, rr)
            else:
                raise TypeError(f"AGI-VM 整数暂不支持比较: {type(op_node).__name__}")
            return out, False

        raise TypeError(f"AGI-VM 暂不支持表达式: {ast.dump(node)}")

    def _stmt(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise SyntaxError("AGI-VM 仅支持单变量赋值")
            name = node.targets[0].id
            val_r, is_f = self._expr(node.value)
            if is_f:
                if name in self.vars_i:
                    raise TypeError(f"AGI-VM 暂不支持变量 {name!r} 从 int 切换为 float")
                dst = self.vars_f.get(name)
                if dst is None:
                    dst = self._alloc_f()
                    self.vars_f[name] = dst
                self.emit(OP_MOVF, dst, val_r)
            else:
                if name in self.vars_f:
                    raise TypeError(f"AGI-VM 暂不支持变量 {name!r} 从 float 切换为 int")
                dst = self.vars_i.get(name)
                if dst is None:
                    dst = self._alloc_i()
                    self.vars_i[name] = dst
                self.emit(OP_MOV, dst, val_r)
            return

        if isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name):
                raise SyntaxError("AGI-VM 仅支持单变量复合赋值")
            name = node.target.id
            val_r, is_f = self._expr(node.value)
            if name in self.vars_f:
                dst = self.vars_f[name]
                if not is_f:
                    tmp = self._alloc_f()
                    self.emit(OP_I2F, tmp, val_r)
                    val_r = tmp
                op = {ast.Add: OP_ADDF, ast.Sub: OP_SUBF, ast.Mult: OP_MULF, ast.Div: OP_DIVF}.get(type(node.op))
                if op is None:
                    raise TypeError(f"AGI-VM 浮点暂不支持复合赋值运算符: {type(node.op).__name__}")
                self.emit(op, dst, dst, val_r)
            elif name in self.vars_i:
                if is_f or isinstance(node.op, ast.Div):
                    raise TypeError(f"AGI-VM 暂不支持整数变量 {name!r} 与浮点做复合赋值")
                dst = self.vars_i[name]
                op = {ast.Add: OP_ADDI, ast.Sub: OP_SUBI, ast.Mult: OP_MULI, ast.FloorDiv: OP_DIVI, ast.Mod: OP_MODI}.get(type(node.op))
                if op is None:
                    raise TypeError(f"AGI-VM 整数暂不支持复合赋值运算符: {type(node.op).__name__}")
                self.emit(op, dst, dst, val_r)
            else:
                raise NameError(f"AGI-VM 未定义变量: {name}")
            return

        if isinstance(node, ast.If):
            cond_r, cond_f = self._expr(node.test)
            if cond_f:
                raise TypeError("AGI-VM if 条件暂不支持裸 float，请显式比较（如 x != 0.0）")
            jz_idx = self.emit(OP_JZ, cond_r, 0, 0, 0)
            for s in node.body:
                self._stmt(s)
            if node.orelse:
                jmp_end = self.emit(OP_JMP, 0, 0, 0, 0)
                self.patch(jz_idx, len(self.code))
                for s in node.orelse:
                    self._stmt(s)
                self.patch(jmp_end, len(self.code))
            else:
                self.patch(jz_idx, len(self.code))
            return

        if isinstance(node, ast.While):
            if node.orelse:
                raise SyntaxError("AGI-VM 暂不支持 while ... else 语句")
            loop_start = len(self.code)
            cond_r, cond_f = self._expr(node.test)
            if cond_f:
                raise TypeError("AGI-VM while 条件暂不支持裸 float，请显式比较（如 x != 0.0）")
            jz_exit = self.emit(OP_JZ, cond_r, 0, 0, 0)
            breaks: list[int] = []
            conts: list[int] = []
            self.loop_stack.append((breaks, conts))
            for s in node.body:
                self._stmt(s)
            self.loop_stack.pop()
            for ci in conts:
                self.patch(ci, loop_start)
            self.emit(OP_JMP, 0, 0, 0, loop_start)
            exit_pc = len(self.code)
            self.patch(jz_exit, exit_pc)
            for bi in breaks:
                self.patch(bi, exit_pc)
            return

        if isinstance(node, ast.For):
            if node.orelse:
                raise SyntaxError("AGI-VM 暂不支持 for ... else 语句")
            if (
                not isinstance(node.target, ast.Name)
                or not isinstance(node.iter, ast.Call)
                or not isinstance(node.iter.func, ast.Name)
                or node.iter.func.id != "range"
            ):
                raise SyntaxError("AGI-VM for 循环目前支持 for var in range(...)")
            r_args = node.iter.args
            if not (1 <= len(r_args) <= 3):
                raise SyntaxError("range() 需要 1 到 3 个参数")
            step_const: int | None = 1
            if len(r_args) == 1:
                start_src = self._alloc_i()
                self.emit(OP_LOADI, start_src, 0, 0, self._const_i_idx(0))
                stop_src, stop_f = self._expr(r_args[0])
                if stop_f:
                    raise TypeError("range() 参数必须为整数")
            elif len(r_args) == 2:
                start_src, start_f = self._expr(r_args[0])
                stop_src, stop_f = self._expr(r_args[1])
                if start_f or stop_f:
                    raise TypeError("range() 参数必须为整数")
            else:
                start_src, start_f = self._expr(r_args[0])
                stop_src, stop_f = self._expr(r_args[1])
                if start_f or stop_f:
                    raise TypeError("range() 参数必须为整数")
                s_node = r_args[2]
                if isinstance(s_node, ast.Constant) and isinstance(s_node.value, int) and not isinstance(s_node.value, bool):
                    step_const = int(s_node.value)
                elif (
                    isinstance(s_node, ast.UnaryOp)
                    and isinstance(s_node.op, ast.USub)
                    and isinstance(s_node.operand, ast.Constant)
                    and isinstance(s_node.operand.value, int)
                ):
                    step_const = -int(s_node.operand.value)
                else:
                    raise SyntaxError("AGI-VM range() 第 3 参数步长暂仅支持非零整数常量")
                if step_const == 0:
                    raise ValueError("range() arg 3 must not be zero")

            # 将 stop 与 step 冻结到独立寄存器，防止循环体修改变量影响 range 边界
            stop_r = self._alloc_i()
            self.emit(OP_MOV, stop_r, stop_src)
            step_r = self._alloc_i()
            self.emit(OP_LOADI, step_r, 0, 0, self._const_i_idx(step_const))
            idx_r = self._alloc_i()
            self.emit(OP_MOV, idx_r, start_src)

            var_name = node.target.id
            if var_name in self.vars_f:
                raise TypeError(f"AGI-VM 暂不支持循环变量 {var_name!r} 从 float 切换为 int")
            var_r = self.vars_i.get(var_name)
            if var_r is None:
                var_r = self._alloc_i()
                self.vars_i[var_name] = var_r

            cond_r = self._alloc_i()
            if step_const > 0:
                self.emit(OP_CMPLT, cond_r, idx_r, stop_r)
            else:
                self.emit(OP_CMPLT, cond_r, stop_r, idx_r)
            jz_exit = self.emit(OP_JZ, cond_r, 0, 0, 0)
            body_pc = len(self.code)
            # 仅在进入迭代时写入循环变量，保证循环结束后 var_r 保持最后一次迭代值（与 Python 一致）
            self.emit(OP_MOV, var_r, idx_r)
            breaks, conts = [], []
            self.loop_stack.append((breaks, conts))
            for s in node.body:
                self._stmt(s)
            self.loop_stack.pop()
            step_pc = len(self.code)
            for ci in conts:
                self.patch(ci, step_pc)
            ovf_exits: list[int] = []
            if step_const == 1:
                self.emit(OP_FOR_STEP, idx_r, step_r, stop_r, body_pc)
            elif step_const > 1:
                next_r = self._alloc_i()
                self.emit(OP_ADDI, next_r, idx_r, step_r)
                no_ovf = self._alloc_i()
                self.emit(OP_CMPLT, no_ovf, idx_r, next_r)
                ovf_exits.append(self.emit(OP_JZ, no_ovf, 0, 0, 0))
                self.emit(OP_MOV, idx_r, next_r)
                cond_back = self._alloc_i()
                self.emit(OP_CMPLT, cond_back, idx_r, stop_r)
                self.emit(OP_JNZ, cond_back, 0, 0, body_pc)
            elif step_const == -1:
                self.emit(OP_ADDI, idx_r, idx_r, step_r)
                cond_back = self._alloc_i()
                self.emit(OP_CMPLT, cond_back, stop_r, idx_r)
                self.emit(OP_JNZ, cond_back, 0, 0, body_pc)
            else:
                next_r = self._alloc_i()
                self.emit(OP_ADDI, next_r, idx_r, step_r)
                no_ovf = self._alloc_i()
                self.emit(OP_CMPLT, no_ovf, next_r, idx_r)
                ovf_exits.append(self.emit(OP_JZ, no_ovf, 0, 0, 0))
                self.emit(OP_MOV, idx_r, next_r)
                cond_back = self._alloc_i()
                self.emit(OP_CMPLT, cond_back, stop_r, idx_r)
                self.emit(OP_JNZ, cond_back, 0, 0, body_pc)
            exit_pc = len(self.code)
            self.patch(jz_exit, exit_pc)
            for oi in ovf_exits:
                self.patch(oi, exit_pc)
            for bi in breaks:
                self.patch(bi, exit_pc)
            return

        if isinstance(node, ast.Break):
            idx = self.emit(OP_JMP, 0, 0, 0, 0)
            self.loop_stack[-1][0].append(idx)
            return

        if isinstance(node, ast.Continue):
            idx = self.emit(OP_JMP, 0, 0, 0, 0)
            self.loop_stack[-1][1].append(idx)
            return

        if isinstance(node, ast.Return):
            if node.value is None:
                if self._ret_kind == "float":
                    raise TypeError("AGI-VM 暂不支持同一函数混合返回 float 与无值 return")
                self._ret_kind = "int"
                z = self._alloc_i()
                self.emit(OP_LOADI, z, 0, 0, self._const_i_idx(0))
                self.emit(OP_RET_I, z)
                return
            r, is_f = self._expr(node.value)
            kind = "float" if is_f else "int"
            if self._ret_kind is not None and self._ret_kind != kind:
                raise TypeError("AGI-VM 暂不支持同一函数混合返回 int 与 float")
            self._ret_kind = kind
            if is_f:
                self.ret_is_float = True
                self.emit(OP_RET_F, r)
            else:
                self.emit(OP_RET_I, r)
            return

        if isinstance(node, ast.Pass):
            return

        raise TypeError(f"AGI-VM 暂不支持语句: {ast.dump(node)}")


class CompiledProgram:
    """Executable AGI-VM binary bytecode + optional in-process x86_64 native machine code."""

    def __init__(
        self,
        name: str,
        n_args: int,
        code: list[tuple[int, int, int, int, int]],
        const_i: list[int],
        const_f: list[float],
        ret_is_float: bool = False,
        *,
        compile_x64: bool = False,
    ) -> None:
        lib = _load_native()
        if lib is None:
            raise RuntimeError("_agi_vm 原生运行时未加载，请先运行 make")
        self._lib = lib
        self.name = name
        self.n_args = n_args
        self.code = code
        self.const_i = const_i
        self.const_f = const_f
        self.ret_is_float = ret_is_float

        if not (0 <= n_args <= 64):
            raise ValueError(f"AGI-VM 参数个数越界: {n_args} (允许 0..64)")
        if not code:
            raise ValueError("AGI-VM 字节码不能为空")
        self._c_code = (_InstrC * len(code))(*(_InstrC(op, a, b, c, imm) for op, a, b, c, imm in code))
        if hasattr(lib, "agi_vm_validate_bytecode"):
            vrc = int(lib.agi_vm_validate_bytecode(self._c_code, len(code), len(const_i), len(const_f)))
            if vrc != 0:
                raise ValueError(f"非法 AGI-VM 字节码校验失败: rc={vrc}")
        self._c_ci = np.ascontiguousarray(const_i if const_i else [0], dtype=np.int64)
        self._c_cf = np.ascontiguousarray(const_f if const_f else [0.0], dtype=np.float64)
        self._x64_handle: int | None = None
        self.fusion_count: int = 0
        self.contract_report: dict[str, Any] | None = None
        self.agib_sha256: str | None = None
        if compile_x64:
            self.compile_native()
        _PROGRAM_REGISTRY.append(weakref.ref(self))

    @property
    def backend(self) -> str:
        return "x86_64-regalloc" if self._x64_handle else "agi-vm"

    def compile_native(self) -> None:
        if self._x64_handle:
            return
        i64p = ctypes.POINTER(ctypes.c_int64)
        f64p = ctypes.POINTER(ctypes.c_double)
        if hasattr(self._lib, "agi_jit_compile_x64_checked"):
            fc = ctypes.c_int32(0)
            h = self._lib.agi_jit_compile_x64_checked(
                self._c_code,
                len(self.code),
                self._c_ci.ctypes.data_as(i64p),
                len(self.const_i),
                self._c_cf.ctypes.data_as(f64p),
                len(self.const_f),
                ctypes.byref(fc),
            )
            self.fusion_count = int(fc.value)
        else:
            h = self._lib.agi_jit_compile_x64(
                self._c_code,
                len(self.code),
                self._c_ci.ctypes.data_as(i64p),
                self._c_cf.ctypes.data_as(f64p),
            )
        if not h:
            raise RuntimeError("进程内 x86_64 机器码编译失败")
        self._x64_handle = int(h)

    def __del__(self) -> None:
        h = getattr(self, "_x64_handle", None)
        lib = getattr(self, "_lib", None)
        if h and lib:
            try:
                lib.agi_jit_free_x64(ctypes.c_void_p(h))
            except Exception:
                pass
            self._x64_handle = None

    def _decode_ret(self, raw: int) -> int | float:
        if self.ret_is_float:
            return struct.unpack("<d", struct.pack("<q", raw))[0]
        return int(raw)

    def run_vm(self, *args: int) -> int | float:
        """强制使用 AGI-VM 寄存器字节码解释器执行（用于参考结果与差分对拍）."""
        arr = np.ascontiguousarray(args, dtype=np.int64)
        i64p = ctypes.POINTER(ctypes.c_int64)
        f64p = ctypes.POINTER(ctypes.c_double)
        raw = self._lib.agi_vm_exec_i64(
            self._c_code,
            len(self.code),
            self._c_ci.ctypes.data_as(i64p),
            self._c_cf.ctypes.data_as(f64p),
            arr.ctypes.data_as(i64p),
            len(arr),
        )
        return self._decode_ret(raw)

    def run_sandbox(self, *args: int, max_steps: int = 10_000_000) -> int | float:
        """带步数预算的确定性沙箱执行，超出 max_steps 抛出 SandboxTimeoutError 防死循环."""
        if max_steps <= 0:
            raise ValueError("max_steps 必须为正整数")
        if not hasattr(self._lib, "agi_vm_exec_sandbox_i64"):
            raise RuntimeError("当前 _agi_vm 原生库未导出 agi_vm_exec_sandbox_i64，请重新编译")
        arr = np.ascontiguousarray(args, dtype=np.int64)
        i64p = ctypes.POINTER(ctypes.c_int64)
        f64p = ctypes.POINTER(ctypes.c_double)
        status = ctypes.c_int32(0)
        raw = self._lib.agi_vm_exec_sandbox_i64(
            self._c_code,
            len(self.code),
            self._c_ci.ctypes.data_as(i64p),
            self._c_cf.ctypes.data_as(f64p),
            arr.ctypes.data_as(i64p),
            len(arr),
            int(max_steps),
            ctypes.byref(status),
        )
        if status.value == 1:
            raise SandboxTimeoutError(f"AGI-VM 沙箱超时: 函数 {self.name!r} 超出最大步数预算 {max_steps}")
        if status.value != 0:
            raise RuntimeError(f"AGI-VM 沙箱执行异常: status={status.value}")
        return self._decode_ret(raw)

    def __call__(self, *args: int) -> int | float:
        arr = np.ascontiguousarray(args, dtype=np.int64)
        i64p = ctypes.POINTER(ctypes.c_int64)
        if self._x64_handle:
            raw = self._lib.agi_jit_exec_x64(ctypes.c_void_p(self._x64_handle), arr.ctypes.data_as(i64p), len(arr))
            return self._decode_ret(raw)
        return self.run_vm(*args)

    def parallel_map(self, tasks_args: np.ndarray, *, threads: int = 0) -> np.ndarray:
        """无 GIL Work-Stealing 高并发批量执行 N 个微任务: 输入 (N, stride) int64 -> 输出 (N,) int64/float64."""
        arr = np.ascontiguousarray(tasks_args, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_tasks, stride = arr.shape
        out_raw = np.empty((n_tasks,), dtype=np.int64)
        i64p = ctypes.POINTER(ctypes.c_int64)
        if self._x64_handle:
            rc = self._lib.agi_jit_parallel_map_x64(
                ctypes.c_void_p(self._x64_handle),
                arr.ctypes.data_as(i64p),
                n_tasks,
                stride,
                int(threads),
                out_raw.ctypes.data_as(i64p),
            )
        else:
            f64p = ctypes.POINTER(ctypes.c_double)
            rc = self._lib.agi_vm_parallel_map_i64(
                self._c_code,
                len(self.code),
                self._c_ci.ctypes.data_as(i64p),
                self._c_cf.ctypes.data_as(f64p),
                arr.ctypes.data_as(i64p),
                n_tasks,
                stride,
                int(threads),
                out_raw.ctypes.data_as(i64p),
            )
        if rc != 0:
            raise RuntimeError(f"AGI-VM parallel_map 失败: rc={rc}")
        if self.ret_is_float:
            return out_raw.view(np.float64)
        return out_raw

    def _serialize_payload(self) -> bytes:
        name_b = self.name.encode("utf-8")
        buf = bytearray()
        buf += struct.pack("<IIIIII", len(name_b), self.n_args, int(self.ret_is_float), len(self.code), len(self.const_i), len(self.const_f))
        buf += name_b
        for op, a, b, c, imm in self.code:
            buf += struct.pack("<BBBBi", op, a, b, c, imm)
        for v in self.const_i:
            buf += struct.pack("<q", v)
        for v in self.const_f:
            buf += struct.pack("<d", v)
        return bytes(buf)

    def save_agib(self, path: str | Path) -> Path:
        """导出为独立 .agib v2 二进制字节码文件（含 SHA-256 完整性校验）."""
        p = Path(path)
        payload = self._serialize_payload()
        digest = hashlib.sha256(payload).digest()
        self.agib_sha256 = digest.hex()
        p.write_bytes(AGIB_MAGIC + digest + payload)
        return p

    @classmethod
    def load_agib(cls, path: str | Path, *, compile_x64: bool = True) -> "CompiledProgram":
        """直接加载 .agib 二进制字节码文件（v2 强制 SHA-256 校验，兼容 v1）."""
        data = Path(path).read_bytes()
        magic = data[:8]
        digest_hex: str | None = None
        if magic == AGIB_MAGIC:
            if len(data) < 8 + 32 + 24:
                raise AgibIntegrityError(".agib v2 文件截断或损坏")
            expected_digest = data[8:40]
            payload = data[40:]
            actual_digest = hashlib.sha256(payload).digest()
            if actual_digest != expected_digest:
                raise AgibIntegrityError(
                    f".agib SHA-256 校验失败: expected={expected_digest.hex()[:16]}..., actual={actual_digest.hex()[:16]}..."
                )
            digest_hex = actual_digest.hex()
            off = 0
        elif magic == AGIB_MAGIC_V1:
            payload = data[8:]
            off = 0
        else:
            raise ValueError("无效的 .agib 二进制文件头")
        if len(payload) < 24:
            raise AgibIntegrityError(".agib 负载头截断")
        name_len, n_args, ret_f, n_code, n_ci, n_cf = struct.unpack_from("<IIIIII", payload, off)
        off += 24
        expected_len = 24 + name_len + 8 * n_code + 8 * n_ci + 8 * n_cf
        if len(payload) != expected_len:
            raise AgibIntegrityError(f".agib 负载长度不匹配: actual={len(payload)}, expected={expected_len}")
        name = payload[off : off + name_len].decode("utf-8")
        off += name_len
        code = []
        for _ in range(n_code):
            code.append(struct.unpack_from("<BBBBi", payload, off))
            off += 8
        const_i = list(struct.unpack_from(f"<{n_ci}q", payload, off)) if n_ci else []
        off += 8 * n_ci
        const_f = list(struct.unpack_from(f"<{n_cf}d", payload, off)) if n_cf else []
        prog = cls(name, n_args, code, const_i, const_f, bool(ret_f), compile_x64=compile_x64)
        prog.agib_sha256 = digest_hex
        return prog


def compile_func(fn: Callable[..., Any], *, native_x64: bool = False) -> CompiledProgram:
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    fdef = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    prog = _IRBuilder(fdef).compile()
    if native_x64:
        prog.compile_native()
    return prog


def vm(fn: Callable[..., Any]) -> CompiledProgram:
    """@vm 装饰器：编译为自研寄存器字节码并在 AGI-VM 上无 GIL 运行."""
    return compile_func(fn, native_x64=False)


compile_vm = vm


def native_jit(fn: Callable[..., Any]) -> CompiledProgram:
    """@agi.native_jit 装饰器：进程内直接编译为 x86_64 机器码（零外部 g++，<0.1ms 冷编译）."""
    return compile_func(fn, native_x64=True)


def _shrink_counterexample(
    args: tuple[int, ...],
    fails: Callable[[tuple[int, ...]], tuple[bool, int | float]],
) -> tuple[tuple[int, ...], int | float]:
    """将发现的反例朝 0 方向二分收缩为最小可读反例."""
    cur = list(args)
    _, cur_res = fails(tuple(cur))
    for idx in range(len(cur)):
        val = cur[idx]
        if val == 0:
            continue
        # 先尝试直接归零
        cand = list(cur)
        cand[idx] = 0
        ok_fail, res = fails(tuple(cand))
        if ok_fail:
            cur[idx] = 0
            cur_res = res
            continue
        # 朝 0 方向二分收缩
        lo, hi = 0, val
        while abs(hi - lo) > 1:
            mid = (lo + hi) // 2 if hi > lo else -((-lo - hi) // 2)
            if mid == hi or mid == lo:
                break
            cand = list(cur)
            cand[idx] = mid
            ok_fail, res = fails(tuple(cand))
            if ok_fail:
                hi = mid
                cur[idx] = mid
                cur_res = res
            else:
                lo = mid
    return tuple(cur), cur_res


def verify_contract(
    prog: CompiledProgram,
    *,
    requires: Callable[..., bool] | None = None,
    ensures: Callable[..., bool] | None = None,
    domains: Sequence[tuple[int, int]] | None = None,
    trials: int = 256,
    seed: int = 42,
    max_steps: int = 200_000,
    check_parity: bool = True,
) -> dict[str, Any]:
    """对已编译程序执行契约验证（前置条件过滤 + 后置条件检查 + VM/x86_64 对拍 + 最小反例收缩）."""
    n_args = prog.n_args
    doms = list(domains) if domains is not None else [(-100, 100)] * n_args
    if len(doms) != n_args:
        raise ValueError(f"domains 长度 {len(doms)} 与函数参数个数 {n_args} 不匹配")

    rng = random.Random(seed)
    candidates: list[tuple[int, ...]] = []
    # 1. 固定边界种子
    edge_vals: list[list[int]] = []
    for lo, hi in doms:
        pts = [lo, hi, 0, 1, -1, 2, -2]
        edge_vals.append([v for v in dict.fromkeys(pts) if lo <= v <= hi] or [lo])
    for i in range(min(32, max(len(v) for v in edge_vals) if edge_vals else 0)):
        candidates.append(tuple(v[i % len(v)] for v in edge_vals))
    # 2. 随机采样
    for _ in range(trials):
        candidates.append(tuple(rng.randint(lo, hi) for lo, hi in doms))

    def _check_fails(arg_tuple: tuple[int, ...]) -> tuple[bool, int | float]:
        if requires is not None and not requires(*arg_tuple):
            return False, 0
        res_vm = prog.run_sandbox(*arg_tuple, max_steps=max_steps)
        if check_parity and prog._x64_handle:
            res_x64 = prog(*arg_tuple)
            if res_x64 != res_vm:
                return True, res_x64
        if ensures is not None and not ensures(*arg_tuple, res_vm):
            return True, res_vm
        return False, res_vm

    checked = 0
    for cand in candidates:
        if requires is not None and not requires(*cand):
            continue
        checked += 1
        res_vm = prog.run_sandbox(*cand, max_steps=max_steps)
        if check_parity and prog._x64_handle:
            res_x64 = prog(*cand)
            if res_x64 != res_vm:
                min_ce, min_res = _shrink_counterexample(cand, _check_fails)
                raise ContractViolationError(
                    f"契约对拍失败({prog.name}): VM={res_vm} != x86_64={res_x64}, 最小反例={min_ce}",
                    counterexample=min_ce,
                    result=min_res,
                )
        if ensures is not None and not ensures(*cand, res_vm):
            min_ce, min_res = _shrink_counterexample(cand, _check_fails)
            raise ContractViolationError(
                f"契约不满足({prog.name}): 最小反例={min_ce} -> result={min_res}",
                counterexample=min_ce,
                result=min_res,
            )

    report = {
        "passed": True,
        "checked": checked,
        "trials": trials,
        "seed": seed,
        "backend": prog.backend,
        "parity_checked": bool(check_parity and prog._x64_handle),
    }
    prog.contract_report = report
    return report


def contract(
    *,
    requires: Callable[..., bool] | None = None,
    ensures: Callable[..., bool] | None = None,
    domains: Sequence[tuple[int, int]] | None = None,
    trials: int = 256,
    seed: int = 42,
    max_steps: int = 200_000,
    native_x64: bool = True,
) -> Callable[[Callable[..., Any]], CompiledProgram]:
    """@agi.contract 装饰器：编译为原生程序并自动执行契约验证与最小反例搜索."""

    def _decorator(fn: Callable[..., Any]) -> CompiledProgram:
        prog = compile_func(fn, native_x64=native_x64)
        verify_contract(
            prog,
            requires=requires,
            ensures=ensures,
            domains=domains,
            trials=trials,
            seed=seed,
            max_steps=max_steps,
            check_parity=native_x64,
        )
        return prog

    return _decorator


def audit() -> dict[str, Any]:
    """返回 AGI Script 5.1 加速路径与验证状态的透明账本（借鉴 Rattle/AnTT 可信边界清单）."""
    lib = _load_native()
    qgraph_native = False
    brain_train_native = False
    try:
        from agiscript.qgraph import is_native_available as _qg_avail

        qgraph_native = bool(_qg_avail())
    except Exception:
        pass
    try:
        from agiscript.brain_train import is_native_available as _bt_avail

        brain_train_native = bool(_bt_avail())
    except Exception:
        pass

    alive_refs: list[weakref.ref[Any]] = []
    programs: list[dict[str, Any]] = []
    for ref in _PROGRAM_REGISTRY:
        prog = ref()
        if prog is None:
            continue
        alive_refs.append(ref)
        programs.append(
            {
                "name": prog.name,
                "backend": prog.backend,
                "n_args": prog.n_args,
                "n_instrs": len(prog.code),
                "ret_type": "float64" if prog.ret_is_float else "int64",
                "contract_verified": bool(prog.contract_report and prog.contract_report.get("passed")),
                "contract_checked": prog.contract_report.get("checked", 0) if prog.contract_report else 0,
                "agib_sha256": prog.agib_sha256,
            }
        )
    _PROGRAM_REGISTRY[:] = alive_refs

    return {
        "version": "5.1.0",
        "native_vm_available": lib is not None,
        "x86_64_regalloc_jit_available": bool(lib is not None and hasattr(lib, "agi_jit_compile_x64")),
        "sandbox_available": bool(lib is not None and hasattr(lib, "agi_vm_exec_sandbox_i64")),
        "qgraph_native": qgraph_native,
        "brain_train_native": brain_train_native,
        "registered_programs": programs,
    }
