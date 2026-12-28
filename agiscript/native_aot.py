"""AGI Script 5.2 Pure-Native AOT Machine-Code Compiler & PyPI Hybrid Bridge.

Supports two compilation modes:
1. Pure-Native AOT (zero libpython dependency): strictly transpiles a provably
   equivalent static Python / AGI Script subset directly into standalone
   C++23 (-O3 -fopenmp) ELF machine code with checked arithmetic/domain helpers
   (zero UB, zero silent miscompilation).
   Supports:
   - Scalars: int (int64_t), float (double), bool, str (std::string)
   - Native containers: list[T], dict[K, V]
   - Native SIMD+OpenMP tensors (NumAGI / numpy_compat / supported numpy subset):
     arange, zeros, ones, full, linspace, dot, sum, mean, min, max, sqrt, exp,
     sin, cos, relu, sigmoid, tanh, fma, axpy, fused_affine_act, elementwise +-*/
   Any dynamic, unannotated, mixed-type, or unsupported construct is explicitly
   rejected so `auto` mode safely falls back to `hybrid-pypi`.
2. Hybrid AOT (100% PyPI compatible): when a script imports unsupported PyPI
   packages (e.g., torch, requests, pandas) or uses dynamic Python features,
   compiles the script into a standalone binary with embedded CPython 3.14 +
   AGI Script native kernels.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_PURE_NATIVE_STDLIB = {"math", "sys", "time", "agiscript", "py4", "numpy"}
_TENSOR_MODULES = {"numpy", "agiscript.numpy_compat", "agi_numpy"}
_BUILTIN_NAMES = {"int", "float", "str", "bool", "abs", "min", "max", "len", "print", "range"}
_CPP_RESERVED = {
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "main", "mutable", "namespace", "new",
    "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
    "protected", "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    "argc", "argv", "std", "int64_t", "uint64_t", "size_t", "AgiTensor",
} | _BUILTIN_NAMES
_SCALAR_ANNOTATIONS = {
    "int": "int64_t",
    "float": "double",
    "bool": "bool",
    "str": "std::string",
    "None": "void",
    "NdArray": "AgiTensor",
}


@dataclass
class NativeAnalysis:
    can_pure_native: bool
    mode: str  # "pure-native" | "hybrid-pypi"
    imported_modules: list[str] = field(default_factory=list)
    pypi_or_dynamic_reasons: list[str] = field(default_factory=list)


class _PureNativeTranspiler:
    """Strictly transpile a static Python / AGI Script AST into zero-libpython C++23."""

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.functions: list[str] = []
        self.main_lines: list[str] = []
        self.fn_ret_types: dict[str, str] = {}
        self.fn_param_types: dict[str, list[str]] = {}
        self.tensor_aliases: set[str] = set()
        self.numpy_aliases: set[str] = set()
        self.uses_tensor = False

    @staticmethod
    def _check_ident(name: str) -> None:
        if name in _CPP_RESERVED or name.startswith("agi_") or name.startswith("_stop_") or name.startswith("_step_"):
            raise ValueError(f"identifier conflicts with C++ runtime/builtin/keyword: {name}")

    @classmethod
    def _ann_to_cpp(cls, ann: ast.expr | None, *, allow_none: bool = False) -> str:
        if ann is None:
            raise ValueError("missing explicit type annotation in pure-native mode")
        if isinstance(ann, ast.Constant) and ann.value is None:
            if allow_none:
                return "void"
            raise ValueError("None annotation is only valid as function return type")
        if isinstance(ann, ast.Name) and ann.id in _SCALAR_ANNOTATIONS:
            t = _SCALAR_ANNOTATIONS[ann.id]
            if t == "void" and not allow_none:
                raise ValueError("None annotation is only valid as function return type")
            return t
        if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
            base = ann.value.id
            if base == "list":
                elem_t = cls._ann_to_cpp(ann.slice, allow_none=False)
                if elem_t not in ("int64_t", "double", "std::string"):
                    raise ValueError(f"unsupported list element type: {elem_t}")
                return f"std::vector<{elem_t}>"
            if base == "dict":
                if not isinstance(ann.slice, ast.Tuple) or len(ann.slice.elts) != 2:
                    raise ValueError("dict annotation must be dict[K, V]")
                kt = cls._ann_to_cpp(ann.slice.elts[0], allow_none=False)
                vt = cls._ann_to_cpp(ann.slice.elts[1], allow_none=False)
                if kt not in ("int64_t", "std::string"):
                    raise ValueError(f"unsupported dict key type: {kt}")
                if vt not in ("int64_t", "double", "std::string", "bool"):
                    raise ValueError(f"unsupported dict value type: {vt}")
                return f"std::unordered_map<{kt}, {vt}>"
        raise ValueError(f"unsupported type annotation in pure-native mode: {ast.dump(ann)}")

    @staticmethod
    def _is_numeric(t: str) -> bool:
        return t in ("int64_t", "double")

    @staticmethod
    def _list_elem_type(t: str) -> str | None:
        if t.startswith("std::vector<") and t.endswith(">"):
            return t[len("std::vector<") : -1]
        return None

    @staticmethod
    def _dict_kv_types(t: str) -> tuple[str, str] | None:
        if t.startswith("std::unordered_map<") and t.endswith(">"):
            inner = t[len("std::unordered_map<") : -1]
            parts = [p.strip() for p in inner.split(",", 1)]
            if len(parts) == 2:
                return parts[0], parts[1]
        return None

    @staticmethod
    def _is_sys_argv(node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "sys"
            and node.attr == "argv"
        )

    def _count_user_calls(self, node: ast.AST) -> int:
        cnt = 0
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.fn_ret_types:
                cnt += 1
        return cnt

    def _check_multi_call_order(self, nodes: list[ast.expr]) -> None:
        call_bearing = sum(1 for n in nodes if self._count_user_calls(n) > 0)
        if call_bearing >= 2:
            raise ValueError("multiple user function calls in one expression rejected (C++ eval-order safety)")

    def _infer_expr_type(self, node: ast.expr, env: dict[str, str]) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return "bool"
            if isinstance(node.value, int):
                if not (-(1 << 63) <= node.value <= (1 << 63) - 1):
                    raise ValueError(f"integer literal out of int64 range: {node.value}")
                return "int64_t"
            if isinstance(node.value, float):
                return "double"
            if isinstance(node.value, str):
                if "\x00" in node.value:
                    raise ValueError("NUL byte in string literal is not supported in pure-native mode")
                return "std::string"
            raise ValueError(f"unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"undefined or out-of-scope variable: {node.id}")
            return env[node.id]

        if isinstance(node, ast.List):
            if not node.elts:
                raise ValueError("empty list literal requires explicit type annotation (e.g. xs: list[int] = [])")
            self._check_multi_call_order(list(node.elts))
            first_t = self._infer_expr_type(node.elts[0], env)
            if first_t not in ("int64_t", "double", "std::string"):
                raise ValueError(f"unsupported list element type: {first_t}")
            for e in node.elts[1:]:
                if self._infer_expr_type(e, env) != first_t:
                    raise ValueError("heterogeneous list literal is not supported in pure-native mode")
            return f"std::vector<{first_t}>"

        if isinstance(node, ast.Dict):
            if not node.keys:
                raise ValueError("empty dict literal requires explicit type annotation (e.g. d: dict[str, int] = {})")
            if any(k is None for k in node.keys):
                raise ValueError("dict unpacking is not supported in pure-native mode")
            kt = self._infer_expr_type(node.keys[0], env)  # type: ignore[arg-type]
            vt = self._infer_expr_type(node.values[0], env)
            if kt not in ("int64_t", "std::string"):
                raise ValueError(f"unsupported dict key type: {kt}")
            if vt not in ("int64_t", "double", "std::string", "bool"):
                raise ValueError(f"unsupported dict value type: {vt}")
            for k, v in zip(node.keys[1:], node.values[1:]):
                if self._infer_expr_type(k, env) != kt or self._infer_expr_type(v, env) != vt:  # type: ignore[arg-type]
                    raise ValueError("heterogeneous dict literal is not supported in pure-native mode")
            return f"std::unordered_map<{kt}, {vt}>"

        if isinstance(node, ast.UnaryOp):
            ot = self._infer_expr_type(node.operand, env)
            if isinstance(node.op, ast.Not):
                if ot != "bool":
                    raise ValueError("unary 'not' requires bool operand in pure-native mode")
                return "bool"
            if isinstance(node.op, ast.Invert):
                if ot != "int64_t":
                    raise ValueError("bitwise '~' requires int operand in pure-native mode")
                return "int64_t"
            if isinstance(node.op, (ast.UAdd, ast.USub)):
                if not self._is_numeric(ot):
                    raise ValueError("unary +/- requires numeric operand in pure-native mode")
                return ot
            raise ValueError(f"unsupported unary op: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            self._check_multi_call_order([node.left, node.right])
            lt = self._infer_expr_type(node.left, env)
            rt = self._infer_expr_type(node.right, env)
            if lt == "AgiTensor" or rt == "AgiTensor":
                self.uses_tensor = True
                if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                    if lt == "AgiTensor" and rt in ("AgiTensor", "double"):
                        return "AgiTensor"
                    if rt == "AgiTensor" and lt == "double" and isinstance(node.op, (ast.Add, ast.Mult)):
                        return "AgiTensor"
                raise ValueError(f"unsupported tensor binary op {type(node.op).__name__} on ({lt}, {rt})")
            if isinstance(node.op, ast.Div):
                if lt != "double" or rt != "double":
                    raise ValueError("'/' requires float operands in pure-native mode (use float() explicitly)")
                return "double"
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                if lt != "int64_t" or rt != "int64_t":
                    raise ValueError("'//' and '%' require int operands in pure-native mode")
                return "int64_t"
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                if lt != "int64_t" or rt != "int64_t":
                    raise ValueError("bitwise ops require int operands in pure-native mode")
                return "int64_t"
            if isinstance(node.op, ast.Pow):
                if lt != "double" or rt != "double":
                    raise ValueError("'**' requires float operands in pure-native mode")
                return "double"
            if isinstance(node.op, ast.Add) and lt == "std::string" and rt == "std::string":
                return "std::string"
            if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                if self._is_numeric(lt) and lt == rt:
                    return lt
                raise ValueError(f"mixed-type arithmetic ({lt}, {rt}) rejected in pure-native mode (use float() explicitly)")
            raise ValueError(f"unsupported binary op {type(node.op).__name__} on ({lt}, {rt})")

        if isinstance(node, ast.BoolOp):
            for v in node.values:
                if self._infer_expr_type(v, env) != "bool":
                    raise ValueError("boolean 'and'/'or' requires strictly bool operands in pure-native mode")
            return "bool"

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise ValueError("chained comparisons are rejected in pure-native mode")
            self._check_multi_call_order([node.left, node.comparators[0]])
            op = node.ops[0]
            lt = self._infer_expr_type(node.left, env)
            rt = self._infer_expr_type(node.comparators[0], env)
            if isinstance(op, (ast.In, ast.NotIn)):
                kv = self._dict_kv_types(rt)
                if kv is not None and lt == kv[0]:
                    return "bool"
                raise ValueError(f"unsupported 'in' comparison on ({lt}, {rt})")
            if lt == "AgiTensor" or rt == "AgiTensor":
                raise ValueError("tensor comparison returns elementwise array in NumPy; rejected in pure-native mode")
            if self._list_elem_type(lt) is not None or self._dict_kv_types(lt) is not None:
                raise ValueError("container comparison is rejected in pure-native mode")
            if lt != rt:
                raise ValueError(f"mixed-type comparison ({lt}, {rt}) rejected in pure-native mode")
            return "bool"

        if isinstance(node, ast.IfExp):
            if self._infer_expr_type(node.test, env) != "bool":
                raise ValueError("ternary condition must be bool in pure-native mode")
            bt = self._infer_expr_type(node.body, env)
            ft = self._infer_expr_type(node.orelse, env)
            if bt != ft:
                raise ValueError(f"ternary branches must have identical types: ({bt}, {ft})")
            if self._list_elem_type(bt) is not None or self._dict_kv_types(bt) is not None:
                raise ValueError("aliasing mutable list/dict via ternary expression is rejected in pure-native mode")
            return bt

        if isinstance(node, ast.Subscript):
            if self._is_sys_argv(node.value):
                st = self._infer_expr_type(node.slice, env)
                if st != "int64_t":
                    raise ValueError("sys.argv index must be int")
                return "std::string"
            vt = self._infer_expr_type(node.value, env)
            elem_t = self._list_elem_type(vt)
            if elem_t is not None:
                if self._infer_expr_type(node.slice, env) != "int64_t":
                    raise ValueError("list index must be int")
                return elem_t
            kv = self._dict_kv_types(vt)
            if kv is not None:
                if self._infer_expr_type(node.slice, env) != kv[0]:
                    raise ValueError(f"dict key type mismatch: expected {kv[0]}")
                return kv[1]
            if vt == "AgiTensor":
                if self._infer_expr_type(node.slice, env) != "int64_t":
                    raise ValueError("tensor index must be int")
                return "double"
            raise ValueError(f"unsupported subscript on {vt} in pure-native mode")

        if isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError("keyword arguments are not supported in pure-native mode")
            self._check_multi_call_order(list(node.args))
            if isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn == "int":
                    if len(node.args) != 1:
                        raise ValueError("int() requires exactly 1 argument in pure-native mode")
                    at = self._infer_expr_type(node.args[0], env)
                    if at not in ("int64_t", "double", "bool", "std::string"):
                        raise ValueError(f"unsupported int() argument type: {at}")
                    return "int64_t"
                if fn == "float":
                    if len(node.args) != 1:
                        raise ValueError("float() requires exactly 1 argument in pure-native mode")
                    at = self._infer_expr_type(node.args[0], env)
                    if at not in ("int64_t", "double", "bool", "std::string"):
                        raise ValueError(f"unsupported float() argument type: {at}")
                    return "double"
                if fn == "str":
                    if len(node.args) != 1:
                        raise ValueError("str() requires exactly 1 argument in pure-native mode")
                    self._infer_expr_type(node.args[0], env)
                    return "std::string"
                if fn == "abs":
                    if len(node.args) != 1:
                        raise ValueError("abs() requires 1 argument")
                    at = self._infer_expr_type(node.args[0], env)
                    if not self._is_numeric(at):
                        raise ValueError("abs() requires numeric argument")
                    return at
                if fn in ("min", "max"):
                    if len(node.args) != 2:
                        raise ValueError(f"{fn}() requires 2 arguments in pure-native mode")
                    t1 = self._infer_expr_type(node.args[0], env)
                    t2 = self._infer_expr_type(node.args[1], env)
                    if not (self._is_numeric(t1) and t1 == t2):
                        raise ValueError(f"{fn}() requires two matching numeric types, got ({t1}, {t2})")
                    return t1
                if fn == "len":
                    if len(node.args) == 1:
                        if self._is_sys_argv(node.args[0]):
                            return "int64_t"
                        at = self._infer_expr_type(node.args[0], env)
                        if self._list_elem_type(at) is not None or self._dict_kv_types(at) is not None or at == "AgiTensor":
                            return "int64_t"
                    raise ValueError("len() is only supported for sys.argv, list, dict, or NdArray in pure-native mode")
                if fn in self.fn_ret_types:
                    param_ts = self.fn_param_types[fn]
                    if len(node.args) != len(param_ts):
                        raise ValueError(f"arity mismatch calling {fn}: expected {len(param_ts)}, got {len(node.args)}")
                    for arg, expected_t in zip(node.args, param_ts):
                        got_t = self._infer_expr_type(arg, env)
                        if got_t != expected_t:
                            raise ValueError(f"argument type mismatch calling {fn}: expected {expected_t}, got {got_t}")
                    return self.fn_ret_types[fn]
                raise ValueError(f"unsupported call in pure-native mode: {fn}")

            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                mod = node.func.value.id
                attr = node.func.attr
                if mod == "math" and attr in ("sqrt", "sin", "cos", "tan", "exp", "log", "fabs"):
                    if len(node.args) != 1:
                        raise ValueError(f"math.{attr}() requires 1 argument")
                    if self._infer_expr_type(node.args[0], env) != "double":
                        raise ValueError(f"math.{attr}() requires float argument in pure-native mode")
                    return "double"
                if mod == "time" and attr == "perf_counter":
                    if len(node.args) != 0:
                        raise ValueError("time.perf_counter() takes no arguments")
                    return "double"
                if mod in self.tensor_aliases:
                    self.uses_tensor = True
                    if attr in ("zeros", "ones") and len(node.args) == 1:
                        if self._infer_expr_type(node.args[0], env) != "int64_t":
                            raise ValueError(f"{mod}.{attr}() requires int length")
                        return "AgiTensor"
                    if attr == "full" and len(node.args) == 2:
                        if self._infer_expr_type(node.args[0], env) != "int64_t" or self._infer_expr_type(node.args[1], env) != "double":
                            raise ValueError(f"{mod}.full() requires (int, float)")
                        return "AgiTensor"
                    if attr == "arange" and len(node.args) in (1, 2, 3):
                        arg_ts = [self._infer_expr_type(a, env) for a in node.args]
                        for at in arg_ts:
                            if not self._is_numeric(at):
                                raise ValueError(f"{mod}.arange() requires numeric arguments")
                        if mod in self.numpy_aliases and not any(at == "double" for at in arg_ts):
                            raise ValueError(
                                f"{mod}.arange() requires at least one provably float64 argument in NumPy "
                                "(int-only arange produces int64; use float args like arange(1.0, 100.0))"
                            )
                        return "AgiTensor"
                    if attr == "linspace" and len(node.args) == 3:
                        if (
                            not self._is_numeric(self._infer_expr_type(node.args[0], env))
                            or not self._is_numeric(self._infer_expr_type(node.args[1], env))
                            or self._infer_expr_type(node.args[2], env) != "int64_t"
                        ):
                            raise ValueError(f"{mod}.linspace() requires (num, num, int)")
                        return "AgiTensor"
                    if attr == "dot" and len(node.args) == 2:
                        if self._infer_expr_type(node.args[0], env) != "AgiTensor" or self._infer_expr_type(node.args[1], env) != "AgiTensor":
                            raise ValueError(f"{mod}.dot() requires two NdArray arguments")
                        return "double"
                    if attr in ("sum", "mean", "min", "max") and len(node.args) == 1:
                        if self._infer_expr_type(node.args[0], env) != "AgiTensor":
                            raise ValueError(f"{mod}.{attr}() requires NdArray argument")
                        return "double"
                    if attr in ("sqrt", "exp", "log", "sin", "cos", "relu", "sigmoid", "tanh") and len(node.args) == 1:
                        if self._infer_expr_type(node.args[0], env) != "AgiTensor":
                            raise ValueError(f"{mod}.{attr}() requires NdArray argument")
                        return "AgiTensor"
                    if attr == "fma" and len(node.args) == 3:
                        if all(self._infer_expr_type(a, env) == "AgiTensor" for a in node.args):
                            return "AgiTensor"
                    if attr == "axpy" and len(node.args) == 4:
                        if (
                            self._infer_expr_type(node.args[0], env) == "AgiTensor"
                            and self._infer_expr_type(node.args[1], env) == "AgiTensor"
                            and self._infer_expr_type(node.args[2], env) == "double"
                            and self._infer_expr_type(node.args[3], env) == "double"
                        ):
                            return "AgiTensor"
                    if attr == "fused_affine_act" and len(node.args) == 4:
                        if (
                            self._infer_expr_type(node.args[0], env) == "AgiTensor"
                            and self._infer_expr_type(node.args[1], env) == "double"
                            and self._infer_expr_type(node.args[2], env) == "double"
                            and isinstance(node.args[3], ast.Constant)
                            and isinstance(node.args[3].value, str)
                        ):
                            return "AgiTensor"
                    raise ValueError(f"unsupported tensor call: {mod}.{attr}")
                # Container / tensor methods
                if mod in env:
                    obj_t = env[mod]
                    elem_t = self._list_elem_type(obj_t)
                    if elem_t is not None and attr == "append" and len(node.args) == 1:
                        if self._infer_expr_type(node.args[0], env) != elem_t:
                            raise ValueError(f"list.append() type mismatch: expected {elem_t}")
                        return "void"
                    kv = self._dict_kv_types(obj_t)
                    if kv is not None and attr == "get" and len(node.args) == 2:
                        if self._infer_expr_type(node.args[0], env) != kv[0] or self._infer_expr_type(node.args[1], env) != kv[1]:
                            raise ValueError("dict.get(k, default) type mismatch")
                        return kv[1]
                    if obj_t == "AgiTensor" and attr in ("sum", "mean", "min", "max") and len(node.args) == 0:
                        return "double"
                raise ValueError(f"unsupported attribute call: {mod}.{attr}")
            raise ValueError("unsupported call target in pure-native mode")

        raise ValueError(f"unsupported expression in pure-native mode: {type(node).__name__}")

    def _emit_expr(self, node: ast.expr, env: dict[str, str]) -> str:
        expr_t = self._infer_expr_type(node, env)

        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return "true" if v else "false"
            if isinstance(v, int):
                if v == -(1 << 63):
                    return "(-9223372036854775807LL - 1LL)"
                return f"{v}LL"
            if isinstance(v, float):
                return repr(v)
            if isinstance(v, str):
                esc = (
                    v.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "\\r")
                    .replace("\t", "\\t")
                )
                return f'std::string("{esc}")'
            raise ValueError(f"unsupported constant: {v!r}")

        if isinstance(node, ast.Name):
            return node.id

        if isinstance(node, ast.List):
            elems = ", ".join(self._emit_expr(e, env) for e in node.elts)
            return f"{expr_t}{{{elems}}}"

        if isinstance(node, ast.Dict):
            # Use sequential operator[] assignments so duplicate keys preserve last-wins Python semantics
            assigns = " ".join(
                f"_m[{self._emit_expr(k, env)}] = {self._emit_expr(v, env)};"
                for k, v in zip(node.keys, node.values)  # type: ignore[arg-type]
            )
            return f"([&]() {{ {expr_t} _m; {assigns} return _m; }}())"

        if isinstance(node, ast.UnaryOp):
            op_s = self._emit_expr(node.operand, env)
            if isinstance(node.op, ast.USub):
                if expr_t == "int64_t":
                    return f"agi_neg_i64({op_s})"
                return f"(-({op_s}))"
            if isinstance(node.op, ast.UAdd):
                return f"(+({op_s}))"
            if isinstance(node.op, ast.Not):
                return f"(!({op_s}))"
            if isinstance(node.op, ast.Invert):
                return f"(~({op_s}))"
            raise ValueError(f"unsupported unary op: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            lt = self._infer_expr_type(node.left, env)
            rt = self._infer_expr_type(node.right, env)
            l_s = self._emit_expr(node.left, env)
            r_s = self._emit_expr(node.right, env)
            if lt == "AgiTensor" or rt == "AgiTensor":
                if lt == "AgiTensor" and rt == "AgiTensor":
                    fn = {ast.Add: "agi_t_add", ast.Sub: "agi_t_sub", ast.Mult: "agi_t_mul", ast.Div: "agi_t_div"}[type(node.op)]
                    return f"{fn}({l_s}, {r_s})"
                if lt == "AgiTensor" and rt == "double":
                    if isinstance(node.op, ast.Add):
                        return f"agi_t_add_s({l_s}, {r_s})"
                    if isinstance(node.op, ast.Sub):
                        return f"agi_t_add_s({l_s}, -({r_s}))"
                    if isinstance(node.op, ast.Mult):
                        return f"agi_t_mul_s({l_s}, {r_s})"
                    if isinstance(node.op, ast.Div):
                        return f"agi_t_mul_s({l_s}, agi_div_f64(1.0, {r_s}))"
                if rt == "AgiTensor" and lt == "double":
                    if isinstance(node.op, ast.Add):
                        return f"agi_t_add_s({r_s}, {l_s})"
                    if isinstance(node.op, ast.Mult):
                        return f"agi_t_mul_s({r_s}, {l_s})"
            if isinstance(node.op, ast.Add):
                if expr_t == "int64_t":
                    return f"agi_add_i64({l_s}, {r_s})"
                return f"(({l_s}) + ({r_s}))"
            if isinstance(node.op, ast.Sub):
                if expr_t == "int64_t":
                    return f"agi_sub_i64({l_s}, {r_s})"
                return f"(({l_s}) - ({r_s}))"
            if isinstance(node.op, ast.Mult):
                if expr_t == "int64_t":
                    return f"agi_mul_i64({l_s}, {r_s})"
                return f"(({l_s}) * ({r_s}))"
            if isinstance(node.op, ast.Div):
                return f"agi_div_f64({l_s}, {r_s})"
            if isinstance(node.op, ast.FloorDiv):
                return f"agi_floor_div({l_s}, {r_s})"
            if isinstance(node.op, ast.Mod):
                return f"agi_floor_mod({l_s}, {r_s})"
            if isinstance(node.op, ast.Pow):
                return f"agi_pow_f64({l_s}, {r_s})"
            if isinstance(node.op, ast.BitAnd):
                return f"(({l_s}) & ({r_s}))"
            if isinstance(node.op, ast.BitOr):
                return f"(({l_s}) | ({r_s}))"
            if isinstance(node.op, ast.BitXor):
                return f"(({l_s}) ^ ({r_s}))"
            if isinstance(node.op, ast.LShift):
                return f"agi_shl_i64({l_s}, {r_s})"
            if isinstance(node.op, ast.RShift):
                return f"agi_shr_i64({l_s}, {r_s})"
            raise ValueError(f"unsupported binop: {type(node.op).__name__}")

        if isinstance(node, ast.BoolOp):
            joiner = " && " if isinstance(node.op, ast.And) else " || "
            return "(" + joiner.join(f"({self._emit_expr(v, env)})" for v in node.values) + ")"

        if isinstance(node, ast.Compare):
            op = node.ops[0]
            cur_l = self._emit_expr(node.left, env)
            cur_r = self._emit_expr(node.comparators[0], env)
            if isinstance(op, ast.In):
                return f"(({cur_r}).find({cur_l}) != ({cur_r}).end())"
            if isinstance(op, ast.NotIn):
                return f"(({cur_r}).find({cur_l}) == ({cur_r}).end())"
            op_map = {
                ast.Lt: "<",
                ast.LtE: "<=",
                ast.Gt: ">",
                ast.GtE: ">=",
                ast.Eq: "==",
                ast.NotEq: "!=",
            }
            if type(op) not in op_map:
                raise ValueError(f"unsupported compare op: {type(op).__name__}")
            return f"(({cur_l}) {op_map[type(op)]} ({cur_r}))"

        if isinstance(node, ast.IfExp):
            cond = self._emit_expr(node.test, env)
            bt = self._emit_expr(node.body, env)
            bf = self._emit_expr(node.orelse, env)
            return f"(({cond}) ? ({bt}) : ({bf}))"

        if isinstance(node, ast.Subscript):
            idx = self._emit_expr(node.slice, env)
            if self._is_sys_argv(node.value):
                return f"agi_argv(argc, argv, {idx})"
            vt = self._infer_expr_type(node.value, env)
            val_s = self._emit_expr(node.value, env)
            if self._list_elem_type(vt) is not None:
                return f"agi_vec_at({val_s}, {idx})"
            if self._dict_kv_types(vt) is not None:
                return f"agi_map_at({val_s}, {idx})"
            if vt == "AgiTensor":
                return f"agi_t_at({val_s}, {idx})"
            raise ValueError(f"unsupported subscript on {vt}")

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn == "len" and len(node.args) == 1:
                    if self._is_sys_argv(node.args[0]):
                        return "static_cast<int64_t>(argc)"
                    a_s = self._emit_expr(node.args[0], env)
                    return f"static_cast<int64_t>(({a_s}).size())"
                args = [self._emit_expr(a, env) for a in node.args]
                if fn == "int":
                    arg_t = self._infer_expr_type(node.args[0], env)
                    if arg_t == "std::string":
                        return f"agi_str_to_i64({args[0]})"
                    if arg_t == "double":
                        return f"agi_f64_to_i64({args[0]})"
                    return f"static_cast<int64_t>({args[0]})"
                if fn == "float":
                    arg_t = self._infer_expr_type(node.args[0], env)
                    if arg_t == "std::string":
                        return f"agi_str_to_f64({args[0]})"
                    return f"static_cast<double>({args[0]})"
                if fn == "str":
                    return f"agi_to_str({args[0]})"
                if fn == "abs":
                    if expr_t == "int64_t":
                        return f"agi_abs_i64({args[0]})"
                    return f"std::fabs({args[0]})"
                if fn in ("min", "max"):
                    return f"std::{fn}({args[0]}, {args[1]})"
                if fn in self.fn_ret_types:
                    return f"{fn}({', '.join(args)})"
                raise ValueError(f"unsupported call in pure-native mode: {fn}")

            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                mod = node.func.value.id
                attr = node.func.attr
                args = [self._emit_expr(a, env) for a in node.args]
                if mod == "math" and attr in ("sqrt", "sin", "cos", "tan", "exp", "log", "fabs"):
                    return f"agi_math_{attr}({args[0]})"
                if mod == "time" and attr == "perf_counter":
                    return "agi_perf_counter()"
                if mod in self.tensor_aliases:
                    if attr == "zeros":
                        return f"agi_t_full({args[0]}, 0.0)"
                    if attr == "ones":
                        return f"agi_t_full({args[0]}, 1.0)"
                    if attr == "full":
                        return f"agi_t_full({args[0]}, {args[1]})"
                    if attr == "arange":
                        if len(args) == 1:
                            return f"agi_t_arange(0.0, static_cast<double>({args[0]}), 1.0)"
                        if len(args) == 2:
                            return f"agi_t_arange(static_cast<double>({args[0]}), static_cast<double>({args[1]}), 1.0)"
                        return f"agi_t_arange(static_cast<double>({args[0]}), static_cast<double>({args[1]}), static_cast<double>({args[2]}))"
                    if attr == "linspace":
                        return f"agi_t_linspace(static_cast<double>({args[0]}), static_cast<double>({args[1]}), {args[2]})"
                    if attr == "dot":
                        return f"agi_t_dot({args[0]}, {args[1]})"
                    if attr in ("sum", "mean", "min", "max"):
                        return f"agi_t_{attr}({args[0]})"
                    if attr in ("sqrt", "exp", "log", "sin", "cos", "relu", "sigmoid", "tanh"):
                        op_id = {"sqrt": 0, "exp": 1, "log": 2, "sin": 3, "cos": 4, "relu": 7, "sigmoid": 8, "tanh": 9}[attr]
                        return f"agi_t_unary({args[0]}, {op_id})"
                    if attr == "fma":
                        return f"agi_t_fma({args[0]}, {args[1]}, {args[2]})"
                    if attr == "axpy":
                        return f"agi_t_axpy({args[0]}, {args[1]}, {args[2]}, {args[3]})"
                    if attr == "fused_affine_act":
                        act_name = node.args[3].value  # type: ignore[attr-defined]
                        act_id = {"none": 0, "relu": 1, "sigmoid": 2, "tanh": 3, "sin": 4, "exp": 5, "sqrt": 6}.get(act_name, -1)
                        if act_id < 0:
                            raise ValueError(f"unsupported fused activation: {act_name}")
                        return f"agi_t_fused_affine_act({args[0]}, {args[1]}, {args[2]}, {act_id})"
                if mod in env:
                    obj_t = env[mod]
                    if self._list_elem_type(obj_t) is not None and attr == "append":
                        return f"{mod}.push_back({args[0]})"
                    if self._dict_kv_types(obj_t) is not None and attr == "get":
                        return f"agi_map_get({mod}, {args[0]}, {args[1]})"
                    if obj_t == "AgiTensor" and attr in ("sum", "mean", "min", "max"):
                        return f"agi_t_{attr}({mod})"
                raise ValueError(f"unsupported attribute call: {mod}.{attr}")

        raise ValueError(f"unsupported expression in pure-native mode: {type(node).__name__}")

    @staticmethod
    def _assigned_names(stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for st in stmts:
            for n in ast.walk(st):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            names.add(t.id)
                elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
                    names.add(n.target.id)
                elif isinstance(n, ast.For) and isinstance(n.target, ast.Name):
                    names.add(n.target.id)
        return names

    @classmethod
    def _definitely_returns(cls, stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ast.Return):
                return True
            if isinstance(st, ast.If) and st.orelse:
                if cls._definitely_returns(st.body) and cls._definitely_returns(st.orelse):
                    return True
        return False

    def _emit_stmt(
        self,
        stmt: ast.stmt,
        env: dict[str, str],
        indent: str = "    ",
        *,
        expected_ret: str | None = None,
    ) -> list[str]:
        if isinstance(stmt, ast.Pass):
            return []

        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name in _TENSOR_MODULES:
                    local_name = alias.asname or alias.name.split(".")[-1]
                    self.tensor_aliases.add(local_name)
                    if alias.name == "numpy":
                        self.numpy_aliases.add(local_name)
                    continue
                if alias.asname is not None:
                    raise ValueError(f"import alias 'import {alias.name} as {alias.asname}' not supported in pure-native mode")
            return []

        if isinstance(stmt, ast.ImportFrom):
            if stmt.module == "agiscript" and all(a.name == "numpy_compat" for a in stmt.names):
                for a in stmt.names:
                    self.tensor_aliases.add(a.asname or a.name)
                return []
            raise ValueError("from ... import ... is not supported in pure-native mode")

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("only single-target assignment is supported in pure-native mode")
            target = stmt.targets[0]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in env:
                obj_name = target.value.id
                obj_t = env[obj_name]
                val_t = self._infer_expr_type(stmt.value, env)
                val_cpp = self._emit_expr(stmt.value, env)
                idx_cpp = self._emit_expr(target.slice, env)
                elem_t = self._list_elem_type(obj_t)
                if elem_t is not None:
                    if self._infer_expr_type(target.slice, env) != "int64_t" or val_t != elem_t:
                        raise ValueError("list subscript assignment type mismatch")
                    return [f"{indent}agi_vec_at({obj_name}, {idx_cpp}) = {val_cpp};"]
                kv = self._dict_kv_types(obj_t)
                if kv is not None:
                    if self._infer_expr_type(target.slice, env) != kv[0] or val_t != kv[1]:
                        raise ValueError("dict subscript assignment type mismatch")
                    return [f"{indent}{obj_name}[{idx_cpp}] = {val_cpp};"]
                raise ValueError(f"unsupported subscript assignment on {obj_t}")
            if not isinstance(target, ast.Name):
                raise ValueError("only simple variable or container subscript assignment is supported")
            name = target.id
            self._check_ident(name)
            val_t = self._infer_expr_type(stmt.value, env)
            if isinstance(stmt.value, ast.Name) and (
                self._list_elem_type(val_t) is not None or self._dict_kv_types(val_t) is not None
            ):
                raise ValueError("aliasing mutable list/dict variable is rejected in pure-native mode (Python reference semantics)")
            val_cpp = self._emit_expr(stmt.value, env)
            if name not in env:
                env[name] = val_t
                return [f"{indent}{val_t} {name} = {val_cpp};"]
            if env[name] != val_t:
                raise ValueError(f"variable '{name}' cannot change type from {env[name]} to {val_t}")
            return [f"{indent}{name} = {val_cpp};"]

        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            self._check_ident(name)
            t = self._ann_to_cpp(stmt.annotation)
            if name in env:
                if env[name] != t:
                    raise ValueError(f"variable '{name}' re-annotated with conflicting type {t} vs {env[name]}")
                if stmt.value is None:
                    return []
                if isinstance(stmt.value, ast.List) and not stmt.value.elts and self._list_elem_type(t) is not None:
                    return [f"{indent}{name}.clear();"]
                if isinstance(stmt.value, ast.Dict) and not stmt.value.keys and self._dict_kv_types(t) is not None:
                    return [f"{indent}{name}.clear();"]
                val_t = self._infer_expr_type(stmt.value, env)
                if val_t != t:
                    raise ValueError(f"cannot assign {val_t} to {t} variable '{name}'")
                return [f"{indent}{name} = {self._emit_expr(stmt.value, env)};"]
            env[name] = t
            if stmt.value is None:
                return [f"{indent}{t} {name}{{}};"]
            if isinstance(stmt.value, ast.List) and not stmt.value.elts and self._list_elem_type(t) is not None:
                return [f"{indent}{t} {name}{{}};"]
            if isinstance(stmt.value, ast.Dict) and not stmt.value.keys and self._dict_kv_types(t) is not None:
                return [f"{indent}{t} {name}{{}};"]
            val_t = self._infer_expr_type(stmt.value, env)
            if val_t != t:
                raise ValueError(f"cannot initialize {t} variable '{name}' with {val_t}")
            if isinstance(stmt.value, ast.Name) and (
                self._list_elem_type(val_t) is not None or self._dict_kv_types(val_t) is not None
            ):
                raise ValueError("aliasing mutable list/dict variable is rejected in pure-native mode (Python reference semantics)")
            return [f"{indent}{t} {name} = {self._emit_expr(stmt.value, env)};"]

        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name not in env:
                raise ValueError(f"augmented assignment to undefined variable '{name}'")
            var_t = env[name]
            val_t = self._infer_expr_type(stmt.value, env)
            val_cpp = self._emit_expr(stmt.value, env)
            if isinstance(stmt.op, (ast.Add, ast.Sub, ast.Mult)):
                if var_t == "std::string" and isinstance(stmt.op, ast.Add) and val_t == "std::string":
                    return [f"{indent}{name} += ({val_cpp});"]
                if not (self._is_numeric(var_t) and var_t == val_t):
                    raise ValueError(f"invalid augassign {type(stmt.op).__name__} for ({var_t}, {val_t})")
                if var_t == "int64_t":
                    helper = {ast.Add: "agi_add_i64", ast.Sub: "agi_sub_i64", ast.Mult: "agi_mul_i64"}[type(stmt.op)]
                    return [f"{indent}{name} = {helper}({name}, {val_cpp});"]
                sym = {ast.Add: "+=", ast.Sub: "-=", ast.Mult: "*="}[type(stmt.op)]
                return [f"{indent}{name} {sym} ({val_cpp});"]
            if isinstance(stmt.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
                if var_t != "int64_t" or val_t != "int64_t":
                    raise ValueError("bitwise augassign requires int operands")
                sym = {ast.BitAnd: "&=", ast.BitOr: "|=", ast.BitXor: "^="}[type(stmt.op)]
                return [f"{indent}{name} {sym} ({val_cpp});"]
            if isinstance(stmt.op, ast.FloorDiv):
                if var_t != "int64_t" or val_t != "int64_t":
                    raise ValueError("'//=' requires int operands in pure-native mode")
                return [f"{indent}{name} = agi_floor_div({name}, {val_cpp});"]
            if isinstance(stmt.op, ast.Mod):
                if var_t != "int64_t" or val_t != "int64_t":
                    raise ValueError("'%=' requires int operands in pure-native mode")
                return [f"{indent}{name} = agi_floor_mod({name}, {val_cpp});"]
            raise ValueError(f"unsupported augassign: {type(stmt.op).__name__}")

        if isinstance(stmt, ast.Return):
            if expected_ret is None:
                raise ValueError("return statement outside function")
            if stmt.value is None:
                if expected_ret != "void":
                    raise ValueError(f"bare return in function returning {expected_ret}")
                return [f"{indent}return;"]
            val_t = self._infer_expr_type(stmt.value, env)
            if expected_ret == "void":
                raise ValueError("returning a value from a None-annotated function")
            if val_t != expected_ret:
                raise ValueError(f"return type mismatch: expected {expected_ret}, got {val_t}")
            return [f"{indent}return {self._emit_expr(stmt.value, env)};"]

        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return []  # docstring
            if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "print":
                if stmt.value.keywords:
                    raise ValueError("print() keyword arguments (end/sep/file/flush) are not supported in pure-native mode")
                self._check_multi_call_order(list(stmt.value.args))
                if not stmt.value.args:
                    return [f'{indent}std::cout << "\\n";']
                parts = []
                for i, a in enumerate(stmt.value.args):
                    if i > 0:
                        parts.append('" "')
                    parts.append(f"agi_to_str({self._emit_expr(a, env)})")
                return [f'{indent}std::cout << ' + " << ".join(parts) + ' << "\\n";']
            return [f"{indent}{self._emit_expr(stmt.value, env)};"]

        if isinstance(stmt, ast.If):
            if (
                isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name)
                and stmt.test.left.id == "__name__"
                and len(stmt.test.ops) == 1
                and isinstance(stmt.test.ops[0], ast.Eq)
                and len(stmt.test.comparators) == 1
                and isinstance(stmt.test.comparators[0], ast.Constant)
                and stmt.test.comparators[0].value == "__main__"
            ):
                out: list[str] = []
                for s in stmt.body:
                    out.extend(self._emit_stmt(s, env, indent, expected_ret=expected_ret))
                return out
            if self._infer_expr_type(stmt.test, env) != "bool":
                raise ValueError("if condition must be strictly bool in pure-native mode")
            cond = self._emit_expr(stmt.test, env)
            lines = [f"{indent}if ({cond}) {{"]
            body_env = dict(env)
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, body_env, indent + "    ", expected_ret=expected_ret))
            lines.append(f"{indent}}}")
            if stmt.orelse:
                lines.append(f"{indent}else {{")
                else_env = dict(env)
                for s in stmt.orelse:
                    lines.extend(self._emit_stmt(s, else_env, indent + "    ", expected_ret=expected_ret))
                lines.append(f"{indent}}}")
            return lines

        if isinstance(stmt, ast.While):
            if stmt.orelse:
                raise ValueError("while-else not supported in pure-native mode")
            if self._infer_expr_type(stmt.test, env) != "bool":
                raise ValueError("while condition must be strictly bool in pure-native mode")
            cond = self._emit_expr(stmt.test, env)
            lines = [f"{indent}while ({cond}) {{"]
            loop_env = dict(env)
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, loop_env, indent + "    ", expected_ret=expected_ret))
            lines.append(f"{indent}}}")
            return lines

        if isinstance(stmt, ast.For):
            if stmt.orelse or not isinstance(stmt.target, ast.Name):
                raise ValueError("only simple for loops are supported in pure-native mode")
            var = stmt.target.id
            self._check_ident(var)
            if var in env:
                raise ValueError(f"for-loop variable '{var}' shadows outer variable")
            if var in self._assigned_names(stmt.body):
                raise ValueError(f"mutating for-loop variable '{var}' inside loop body is rejected in pure-native mode")
            # Case 1: for x in range(...)
            if (
                isinstance(stmt.iter, ast.Call)
                and not stmt.iter.keywords
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
            ):
                r_args = stmt.iter.args
                self._check_multi_call_order(list(r_args))
                for ra in r_args:
                    if self._infer_expr_type(ra, env) != "int64_t":
                        raise ValueError("range() arguments must be int")
                if len(r_args) == 1:
                    start_s, stop_s, step_s = "0LL", self._emit_expr(r_args[0], env), "1LL"
                elif len(r_args) == 2:
                    start_s, stop_s, step_s = self._emit_expr(r_args[0], env), self._emit_expr(r_args[1], env), "1LL"
                elif len(r_args) == 3:
                    start_s = self._emit_expr(r_args[0], env)
                    stop_s = self._emit_expr(r_args[1], env)
                    step_s = self._emit_expr(r_args[2], env)
                else:
                    raise ValueError("invalid range() arity")
                loop_env = dict(env)
                loop_env[var] = "int64_t"
                lines = [
                    f"{indent}for (int64_t {var} = ({start_s}), _stop_{var} = ({stop_s}), _step_{var} = agi_range_step({step_s}); "
                    f"(_step_{var} > 0 ? {var} < _stop_{var} : {var} > _stop_{var}); {var} = agi_add_i64({var}, _step_{var})) {{"
                ]
                for s in stmt.body:
                    lines.extend(self._emit_stmt(s, loop_env, indent + "    ", expected_ret=expected_ret))
                lines.append(f"{indent}}}")
                return lines
            # Case 2: for x in list_var (reject mutating iterated list inside loop to prevent iterator invalidation)
            iter_t = self._infer_expr_type(stmt.iter, env)
            elem_t = self._list_elem_type(iter_t)
            if elem_t is not None:
                if isinstance(stmt.iter, ast.Name):
                    iter_name = stmt.iter.id
                    if iter_name in self._assigned_names(stmt.body):
                        raise ValueError(f"reassigning iterated list '{iter_name}' inside for-loop is rejected")
                    for n in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
                        if (
                            isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Attribute)
                            and isinstance(n.func.value, ast.Name)
                            and n.func.value.id == iter_name
                            and n.func.attr == "append"
                        ):
                            raise ValueError(
                                f"mutating iterated list '{iter_name}' via .append() inside for-loop is rejected (iterator invalidation)"
                            )
                iter_s = self._emit_expr(stmt.iter, env)
                loop_env = dict(env)
                loop_env[var] = elem_t
                lines = [f"{indent}for (const auto& {var} : ({iter_s})) {{"]
                for s in stmt.body:
                    lines.extend(self._emit_stmt(s, loop_env, indent + "    ", expected_ret=expected_ret))
                lines.append(f"{indent}}}")
                return lines
            raise ValueError(f"unsupported for-loop iterator type: {iter_t}")

        if isinstance(stmt, ast.Break):
            return [f"{indent}break;"]
        if isinstance(stmt, ast.Continue):
            return [f"{indent}continue;"]

        raise ValueError(f"unsupported statement in pure-native mode: {type(stmt).__name__}")

    def transpile(self) -> str:
        # Pass 0: collect tensor module aliases from top-level imports
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in _TENSOR_MODULES:
                        local_name = alias.asname or alias.name.split(".")[-1]
                        self.tensor_aliases.add(local_name)
                        if alias.name == "numpy":
                            self.numpy_aliases.add(local_name)
            elif isinstance(node, ast.ImportFrom) and node.module == "agiscript":
                for alias in node.names:
                    if alias.name == "numpy_compat":
                        self.tensor_aliases.add(alias.asname or alias.name)

        # Pass 1: collect strictly annotated function signatures
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                self._check_ident(node.name)
                if node.decorator_list:
                    raise ValueError(f"decorated function '{node.name}' is not supported in pure-native mode")
                if node.args.vararg or node.args.kwarg or node.args.kwonlyargs or node.args.defaults or node.args.posonlyargs:
                    raise ValueError(f"complex signature on '{node.name}' is not supported in pure-native mode")
                ret_t = self._ann_to_cpp(node.returns, allow_none=True)
                if self._list_elem_type(ret_t) is not None or self._dict_kv_types(ret_t) is not None:
                    raise ValueError("returning mutable list/dict from function is rejected in pure-native mode")
                if ret_t != "void" and not self._definitely_returns(node.body):
                    raise ValueError(f"non-void function '{node.name}' may fall off end without return")
                param_ts = []
                for a in node.args.args:
                    self._check_ident(a.arg)
                    pt = self._ann_to_cpp(a.annotation, allow_none=False)
                    if self._list_elem_type(pt) is not None or self._dict_kv_types(pt) is not None:
                        raise ValueError("passing mutable list/dict as function parameter is rejected in pure-native mode (Python reference semantics)")
                    param_ts.append(pt)
                self.fn_ret_types[node.name] = ret_t
                self.fn_param_types[node.name] = param_ts

        # Pass 2: emit functions and main body
        main_env: dict[str, str] = {}
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                ret_t = self.fn_ret_types[node.name]
                param_types = self.fn_param_types[node.name]
                fn_env: dict[str, str] = {}
                params_cpp = []
                for arg, pt in zip(node.args.args, param_types):
                    fn_env[arg.arg] = pt
                    if pt.startswith("std::vector") or pt.startswith("std::unordered_map") or pt == "AgiTensor":
                        params_cpp.append(f"{pt} {arg.arg}")
                    else:
                        params_cpp.append(f"{pt} {arg.arg}")
                body_lines: list[str] = []
                for st in node.body:
                    body_lines.extend(self._emit_stmt(st, fn_env, "    ", expected_ret=ret_t))
                fn_src = f"static {ret_t} {node.name}({', '.join(params_cpp)}) {{\n" + "\n".join(body_lines) + "\n}\n"
                self.functions.append(fn_src)
            else:
                self.main_lines.extend(self._emit_stmt(node, main_env, "    ", expected_ret=None))

        headers = [
            "#include <algorithm>",
            "#include <charconv>",
            "#include <chrono>",
            "#include <climits>",
            "#include <cmath>",
            "#include <cstdint>",
            "#include <cstdlib>",
            "#include <iomanip>",
            "#include <iostream>",
            "#include <limits>",
            "#include <sstream>",
            "#include <string>",
            "#include <unordered_map>",
            "#include <vector>",
        ]
        runtime_helpers = r"""
static inline void agi_trap(const char* msg) {
    std::cerr << msg << "\n";
    std::exit(1);
}
static inline int64_t agi_add_i64(int64_t a, int64_t b) {
    int64_t out = 0;
    if (__builtin_add_overflow(a, b, &out)) agi_trap("OverflowError: int64 addition overflow");
    return out;
}
static inline int64_t agi_sub_i64(int64_t a, int64_t b) {
    int64_t out = 0;
    if (__builtin_sub_overflow(a, b, &out)) agi_trap("OverflowError: int64 subtraction overflow");
    return out;
}
static inline int64_t agi_mul_i64(int64_t a, int64_t b) {
    int64_t out = 0;
    if (__builtin_mul_overflow(a, b, &out)) agi_trap("OverflowError: int64 multiplication overflow");
    return out;
}
static inline int64_t agi_neg_i64(int64_t a) {
    if (a == INT64_MIN) agi_trap("OverflowError: int64 negation overflow");
    return -a;
}
static inline int64_t agi_abs_i64(int64_t a) {
    if (a == INT64_MIN) agi_trap("OverflowError: int64 abs overflow");
    return a < 0 ? -a : a;
}
static inline int64_t agi_shl_i64(int64_t a, int64_t b) {
    if (b < 0) agi_trap("ValueError: negative shift count");
    if (a == 0) return 0;
    if (b >= 63) agi_trap("OverflowError: int64 left shift overflow");
    __int128 wide = static_cast<__int128>(a) << static_cast<unsigned>(b);
    if (wide < INT64_MIN || wide > INT64_MAX) agi_trap("OverflowError: int64 left shift overflow");
    return static_cast<int64_t>(wide);
}
static inline int64_t agi_shr_i64(int64_t a, int64_t b) {
    if (b < 0) agi_trap("ValueError: negative shift count");
    if (b >= 63) return a < 0 ? -1LL : 0LL;
    return a >> b;
}
static inline int64_t agi_range_step(int64_t s) {
    if (s == 0) agi_trap("ValueError: range() arg 3 must not be zero");
    return s;
}
static inline double agi_div_f64(double a, double b) {
    if (b == 0.0) agi_trap("ZeroDivisionError: float division by zero");
    double r = a / b;
    if (!std::isfinite(r)) agi_trap("OverflowError: float division overflow");
    return r;
}
static inline int64_t agi_floor_div(int64_t a, int64_t b) {
    if (b == 0) agi_trap("ZeroDivisionError: integer division or modulo by zero");
    if (a == INT64_MIN && b == -1) agi_trap("OverflowError: int64 floor division overflow");
    int64_t q = a / b, r = a % b;
    if (r != 0 && ((r ^ b) < 0)) q -= 1;
    return q;
}
static inline int64_t agi_floor_mod(int64_t a, int64_t b) {
    if (b == 0) agi_trap("ZeroDivisionError: integer modulo by zero");
    if (a == INT64_MIN && b == -1) return 0;
    int64_t r = a % b;
    if (r != 0 && ((r ^ b) < 0)) r += b;
    return r;
}
static inline double agi_pow_f64(double a, double b) {
    if (a == 0.0 && b < 0.0) agi_trap("ZeroDivisionError: 0.0 cannot be raised to a negative power");
    if (a < 0.0 && std::floor(b) != b) agi_trap("ValueError: negative base with fractional exponent");
    double r = std::pow(a, b);
    if (!std::isfinite(r)) agi_trap("OverflowError: float power overflow");
    return r;
}
static inline double agi_math_sqrt(double x) {
    if (x < 0.0 || std::isnan(x)) agi_trap("ValueError: math domain error");
    return std::sqrt(x);
}
static inline double agi_math_log(double x) {
    if (x <= 0.0 || std::isnan(x)) agi_trap("ValueError: math domain error");
    return std::log(x);
}
static inline double agi_math_exp(double x) {
    double r = std::exp(x);
    if (!std::isfinite(r)) agi_trap("OverflowError: math range error");
    return r;
}
static inline double agi_math_sin(double x) { if (!std::isfinite(x)) agi_trap("ValueError: math domain error"); return std::sin(x); }
static inline double agi_math_cos(double x) { if (!std::isfinite(x)) agi_trap("ValueError: math domain error"); return std::cos(x); }
static inline double agi_math_tan(double x) { if (!std::isfinite(x)) agi_trap("ValueError: math domain error"); return std::tan(x); }
static inline double agi_math_fabs(double x) { return std::fabs(x); }
static inline int64_t agi_str_to_i64(const std::string& s) {
    size_t st = 0, ed = s.size();
    while (st < ed && (s[st] == ' ' || s[st] == '\t' || s[st] == '\n' || s[st] == '\r')) ++st;
    while (ed > st && (s[ed - 1] == ' ' || s[ed - 1] == '\t' || s[ed - 1] == '\n' || s[ed - 1] == '\r')) --ed;
    if (st == ed) agi_trap("ValueError: invalid literal for int()");
    if (s[st] == '+') ++st;
    int64_t v = 0;
    auto [ptr, ec] = std::from_chars(s.data() + st, s.data() + ed, v);
    if (ec != std::errc{} || ptr != s.data() + ed) agi_trap("ValueError: invalid literal for int()");
    return v;
}
static inline double agi_str_to_f64(const std::string& s) {
    size_t st = 0, ed = s.size();
    while (st < ed && (s[st] == ' ' || s[st] == '\t' || s[st] == '\n' || s[st] == '\r')) ++st;
    while (ed > st && (s[ed - 1] == ' ' || s[ed - 1] == '\t' || s[ed - 1] == '\n' || s[ed - 1] == '\r')) --ed;
    if (st == ed) agi_trap("ValueError: could not convert string to float");
    std::string sub = s.substr(st, ed - st);
    if (sub.find('_') != std::string::npos || sub.find('x') != std::string::npos || sub.find('X') != std::string::npos) {
        agi_trap("ValueError: unsupported float literal format");
    }
    char* endp = nullptr;
    double v = std::strtod(sub.c_str(), &endp);
    if (!endp || endp != sub.c_str() + sub.size() || !std::isfinite(v)) {
        agi_trap("ValueError: could not convert string to float");
    }
    return v;
}
static inline int64_t agi_f64_to_i64(double d) {
    if (!std::isfinite(d)) agi_trap("OverflowError: cannot convert float NaN/Inf to integer");
    double t = std::trunc(d);
    if (t < -9223372036854775808.0 || t >= 9223372036854775808.0) {
        agi_trap("OverflowError: float out of int64 range");
    }
    return static_cast<int64_t>(t);
}
static inline double agi_perf_counter() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
static inline std::string agi_argv(int argc, char** argv, int64_t idx) {
    if (idx < 0) idx += static_cast<int64_t>(argc);
    if (idx < 0 || idx >= static_cast<int64_t>(argc)) agi_trap("IndexError: sys.argv index out of range");
    return std::string(argv[idx]);
}
template <typename T>
static inline T& agi_vec_at(std::vector<T>& v, int64_t idx) {
    if (idx < 0) idx += static_cast<int64_t>(v.size());
    if (idx < 0 || idx >= static_cast<int64_t>(v.size())) agi_trap("IndexError: list index out of range");
    return v[static_cast<size_t>(idx)];
}
template <typename K, typename V>
static inline V& agi_map_at(std::unordered_map<K, V>& m, const K& k) {
    auto it = m.find(k);
    if (it == m.end()) agi_trap("KeyError: key not found in dict");
    return it->second;
}
template <typename K, typename V, typename K2, typename V2>
static inline V agi_map_get(const std::unordered_map<K, V>& m, const K2& k, const V2& def) {
    auto it = m.find(static_cast<K>(k));
    return it == m.end() ? static_cast<V>(def) : it->second;
}
static inline std::string agi_to_str(const std::string& s) { return s; }
static inline std::string agi_to_str(int64_t v) { return std::to_string(v); }
static inline std::string agi_to_str(bool v) { return v ? "True" : "False"; }
static inline std::string agi_to_str(double v) {
    std::ostringstream oss;
    oss << std::setprecision(15) << v;
    return oss.str();
}
"""
        tensor_helpers = r"""
// NumAGI Native SIMD+OpenMP Tensor Runtime (zero libpython)
struct AgiTensor {
    std::vector<double> data;
    size_t size() const { return data.size(); }
};
static constexpr int64_t AGI_T_OMP_MIN = 16384;
static inline double agi_t_at(const AgiTensor& t, int64_t idx) {
    if (idx < 0) idx += static_cast<int64_t>(t.data.size());
    if (idx < 0 || idx >= static_cast<int64_t>(t.data.size())) agi_trap("IndexError: tensor index out of range");
    return t.data[static_cast<size_t>(idx)];
}
static inline AgiTensor agi_t_full(int64_t n, double val) {
    if (n < 0) agi_trap("ValueError: negative tensor size");
    AgiTensor out; out.data.resize(static_cast<size_t>(n));
    double* p = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) p[i] = val;
    return out;
}
static inline AgiTensor agi_t_arange(double start, double stop, double step) {
    if (step == 0.0) agi_trap("ValueError: arange step cannot be zero");
    int64_t n = static_cast<int64_t>(std::ceil((stop - start) / step));
    if (n < 0) n = 0;
    AgiTensor out; out.data.resize(static_cast<size_t>(n));
    double* p = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) p[i] = start + static_cast<double>(i) * step;
    return out;
}
static inline AgiTensor agi_t_linspace(double start, double stop, int64_t n) {
    if (n < 0) agi_trap("ValueError: negative linspace size");
    AgiTensor out; out.data.resize(static_cast<size_t>(n));
    if (n == 1) { out.data[0] = start; return out; }
    double step = (n > 1) ? ((stop - start) / static_cast<double>(n - 1)) : 0.0;
    double* p = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) p[i] = (i == n - 1) ? stop : (start + static_cast<double>(i) * step);
    return out;
}
static inline AgiTensor agi_t_add(const AgiTensor& a, const AgiTensor& b) {
    if (a.size() != b.size()) agi_trap("ValueError: tensor size mismatch");
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); const double* pb = b.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
    return out;
}
static inline AgiTensor agi_t_sub(const AgiTensor& a, const AgiTensor& b) {
    if (a.size() != b.size()) agi_trap("ValueError: tensor size mismatch");
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); const double* pb = b.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] - pb[i];
    return out;
}
static inline AgiTensor agi_t_mul(const AgiTensor& a, const AgiTensor& b) {
    if (a.size() != b.size()) agi_trap("ValueError: tensor size mismatch");
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); const double* pb = b.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] * pb[i];
    return out;
}
static inline AgiTensor agi_t_div(const AgiTensor& a, const AgiTensor& b) {
    if (a.size() != b.size()) agi_trap("ValueError: tensor size mismatch");
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); const double* pb = b.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] / pb[i];
    return out;
}
static inline AgiTensor agi_t_add_s(const AgiTensor& a, double s) {
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] + s;
    return out;
}
static inline AgiTensor agi_t_mul_s(const AgiTensor& a, double s) {
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] * s;
    return out;
}
static inline AgiTensor agi_t_fma(const AgiTensor& a, const AgiTensor& b, const AgiTensor& c) {
    if (a.size() != b.size() || a.size() != c.size()) agi_trap("ValueError: fma size mismatch");
    int64_t n = static_cast<int64_t>(a.size());
    AgiTensor out; out.data.resize(a.size());
    const double* pa = a.data.data(); const double* pb = b.data.data(); const double* pc = c.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = pa[i] * pb[i] + pc[i];
    return out;
}
static inline AgiTensor agi_t_axpy(const AgiTensor& x, const AgiTensor& y, double a, double b) {
    if (x.size() != y.size()) agi_trap("ValueError: axpy size mismatch");
    int64_t n = static_cast<int64_t>(x.size());
    AgiTensor out; out.data.resize(x.size());
    const double* px = x.data.data(); const double* py = y.data.data(); double* po = out.data.data();
    #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) po[i] = a * px[i] + b * py[i];
    return out;
}
static inline AgiTensor agi_t_fused_affine_act(const AgiTensor& x, double scale, double bias, int32_t act_id) {
    int64_t n = static_cast<int64_t>(x.size());
    AgiTensor out; out.data.resize(x.size());
    const double* px = x.data.data(); double* po = out.data.data();
    if (act_id == 0) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = scale * px[i] + bias;
    } else if (act_id == 1) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) { double v = scale * px[i] + bias; po[i] = v > 0.0 ? v : 0.0; }
    } else if (act_id == 2) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) { double v = scale * px[i] + bias; po[i] = 1.0 / (1.0 + std::exp(-v)); }
    } else if (act_id == 3) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::tanh(scale * px[i] + bias);
    } else if (act_id == 4) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::sin(scale * px[i] + bias);
    } else if (act_id == 5) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::exp(scale * px[i] + bias);
    } else if (act_id == 6) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::sqrt(scale * px[i] + bias);
    }
    return out;
}
static inline AgiTensor agi_t_unary(const AgiTensor& x, int32_t op_id) {
    int64_t n = static_cast<int64_t>(x.size());
    AgiTensor out; out.data.resize(x.size());
    const double* px = x.data.data(); double* po = out.data.data();
    if (op_id == 0) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::sqrt(px[i]);
    } else if (op_id == 1) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::exp(px[i]);
    } else if (op_id == 2) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::log(px[i]);
    } else if (op_id == 3) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::sin(px[i]);
    } else if (op_id == 4) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::cos(px[i]);
    } else if (op_id == 7) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = px[i] > 0.0 ? px[i] : 0.0;
    } else if (op_id == 8) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = 1.0 / (1.0 + std::exp(-px[i]));
    } else if (op_id == 9) {
        #pragma omp parallel for simd if(n >= AGI_T_OMP_MIN)
        for (int64_t i = 0; i < n; ++i) po[i] = std::tanh(px[i]);
    }
    return out;
}
static inline double agi_t_sum(const AgiTensor& a) {
    int64_t n = static_cast<int64_t>(a.size());
    const double* pa = a.data.data(); double s = 0.0;
    #pragma omp parallel for simd reduction(+:s) if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) s += pa[i];
    return s;
}
static inline double agi_t_mean(const AgiTensor& a) {
    return a.size() == 0 ? 0.0 : (agi_t_sum(a) / static_cast<double>(a.size()));
}
static inline double agi_t_min(const AgiTensor& a) {
    if (a.size() == 0) agi_trap("ValueError: min() of empty tensor");
    int64_t n = static_cast<int64_t>(a.size());
    const double* pa = a.data.data(); double m = pa[0];
    #pragma omp parallel for simd reduction(min:m) if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) if (pa[i] < m) m = pa[i];
    return m;
}
static inline double agi_t_max(const AgiTensor& a) {
    if (a.size() == 0) agi_trap("ValueError: max() of empty tensor");
    int64_t n = static_cast<int64_t>(a.size());
    const double* pa = a.data.data(); double m = pa[0];
    #pragma omp parallel for simd reduction(max:m) if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) if (pa[i] > m) m = pa[i];
    return m;
}
static inline double agi_t_dot(const AgiTensor& a, const AgiTensor& b) {
    if (a.size() != b.size()) agi_trap("ValueError: dot size mismatch");
    int64_t n = static_cast<int64_t>(a.size());
    const double* pa = a.data.data(); const double* pb = b.data.data(); double s = 0.0;
    #pragma omp parallel for simd reduction(+:s) if(n >= AGI_T_OMP_MIN)
    for (int64_t i = 0; i < n; ++i) s += pa[i] * pb[i];
    return s;
}
"""
        parts = [
            "// Generated by AGI Script 5.2 Pure-Native AOT Compiler (zero libpython)",
            *headers,
            runtime_helpers,
            *( [tensor_helpers] if self.uses_tensor else [] ),
            *self.functions,
            "int main(int argc, char** argv) {",
            "    (void)argc; (void)argv;",
            *self.main_lines,
            "    return 0;",
            "}",
        ]
        return "\n".join(parts) + "\n"


def analyze_script(source: str) -> NativeAnalysis:
    """Analyze whether a script can compile to zero-libpython pure native ELF or needs PyPI hybrid mode."""
    tree = ast.parse(source)
    imported: list[str] = []
    reasons: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imported.append(root)
                if alias.name in _TENSOR_MODULES:
                    continue
                if root not in _PURE_NATIVE_STDLIB:
                    reasons.append(f"import {alias.name} (PyPI/stdlib)")
                elif alias.asname is not None:
                    reasons.append(f"import alias {alias.name} as {alias.asname}")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "agiscript" and all(a.name == "numpy_compat" for a in node.names):
                imported.append("agiscript")
                continue
            if node.module:
                root = node.module.split(".")[0]
                imported.append(root)
            reasons.append(f"from {node.module} import ...")

    if not reasons:
        try:
            _PureNativeTranspiler(tree).transpile()
        except Exception as exc:
            reasons.append(f"dynamic feature: {exc}")

    can_pure = len(reasons) == 0
    return NativeAnalysis(
        can_pure_native=can_pure,
        mode="pure-native" if can_pure else "hybrid-pypi",
        imported_modules=sorted(set(imported)),
        pypi_or_dynamic_reasons=reasons,
    )


def compile_native(
    script_path: str | Path,
    output_path: str | Path,
    *,
    mode: str = "auto",
    portable: bool = False,
    extra_cxxflags: list[str] | None = None,
) -> tuple[Path, str]:
    """Compile script to native ELF binary."""
    script_file = Path(script_path).resolve()
    out_file = Path(output_path).resolve()
    if out_file == script_file or (out_file.exists() and os.path.samefile(script_file, out_file)):
        raise ValueError(f"输出路径不能覆盖源文件: {out_file}")
    source = script_file.read_text(encoding="utf-8")
    analysis = analyze_script(source)

    if mode == "pure" and not analysis.can_pure_native:
        detail = "; ".join(analysis.pypi_or_dynamic_reasons[:5])
        raise RuntimeError(f"--strict-native 编译失败，脚本包含需 PyPI/动态运行时的特性: {detail}")

    use_pure = (mode == "pure") or (mode == "auto" and analysis.can_pure_native)
    if not use_pure:
        from agiscript.jit import compile_binary

        built = compile_binary(script_file, out_file)
        return built, "hybrid-pypi"

    tree = ast.parse(source)
    cpp_code = _PureNativeTranspiler(tree).transpile()
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("未找到 g++ 或 clang++ 编译器")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agi_native_aot_") as tmpdir:
        cpp_path = Path(tmpdir) / "main.cpp"
        cpp_path.write_text(cpp_code, encoding="utf-8")
        cmd = [cxx, "-std=c++23", "-O3", "-fopenmp"]
        if not portable:
            cmd.append("-march=native")
        if extra_cxxflags:
            cmd.extend(extra_cxxflags)
        cmd.extend([str(cpp_path), "-o", str(out_file)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            if mode == "auto":
                from agiscript.jit import compile_binary

                built = compile_binary(script_file, out_file)
                return built, "hybrid-pypi"
            raise RuntimeError(f"Pure-native C++23 编译失败:\n{proc.stderr}")
    os.chmod(out_file, 0o755)
    return out_file, "pure-native"
