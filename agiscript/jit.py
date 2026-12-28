"""
DAXY AGI Script Native C++23 JIT & AOT Compiler Engine (agiscript.jit)
======================================================================
Compiles Python AST functions (scalars + zero-copy NumPy/Buffer arrays) and inline
C++23 kernels directly into -O3 -march=native -fopenmp shared libraries (.so) and
standalone ELF binaries.
Delivers true C++23/SIMD execution speed while releasing the GIL during native execution.
"""

from __future__ import annotations

import ast
import ctypes
import functools
import hashlib
import inspect
import os
import shutil
import subprocess
import tempfile
import textwrap
from contextlib import contextmanager

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None  # type: ignore[assignment]
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _resolve_cache_dir() -> Path:
    env_dir = os.environ.get("AGI_JIT_CACHE") or os.environ.get("PYTHON4_JIT_CACHE")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    for candidate in (Path.home() / ".cache" / "agiscript" / "jit", Path("/tmp/agi_jit_cache")):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            if os.access(candidate, os.W_OK):
                return candidate
        except OSError:
            continue
    fallback = Path(tempfile.gettempdir()) / f"agi_jit_cache_{os.getuid()}"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


CACHE_DIR = _resolve_cache_dir()

_LOADED_LIBS: dict[str, ctypes.CDLL] = {}

_PTR_TYPES: dict[str, tuple[str, Any, Any]] = {
    "float32*": ("float* __restrict", ctypes.POINTER(ctypes.c_float), ctypes.c_float),
    "float*": ("float* __restrict", ctypes.POINTER(ctypes.c_float), ctypes.c_float),
    "f32*": ("float* __restrict", ctypes.POINTER(ctypes.c_float), ctypes.c_float),
    "float64*": ("double* __restrict", ctypes.POINTER(ctypes.c_double), ctypes.c_double),
    "double*": ("double* __restrict", ctypes.POINTER(ctypes.c_double), ctypes.c_double),
    "f64*": ("double* __restrict", ctypes.POINTER(ctypes.c_double), ctypes.c_double),
    "int64*": ("long long* __restrict", ctypes.POINTER(ctypes.c_longlong), ctypes.c_longlong),
    "long long*": ("long long* __restrict", ctypes.POINTER(ctypes.c_longlong), ctypes.c_longlong),
    "i64*": ("long long* __restrict", ctypes.POINTER(ctypes.c_longlong), ctypes.c_longlong),
    "int32*": ("int32_t* __restrict", ctypes.POINTER(ctypes.c_int32), ctypes.c_int32),
    "int*": ("int32_t* __restrict", ctypes.POINTER(ctypes.c_int32), ctypes.c_int32),
    "i32*": ("int32_t* __restrict", ctypes.POINTER(ctypes.c_int32), ctypes.c_int32),
}


def _detect_buffer_ptr_tag(obj: Any) -> str | None:
    """Return canonical pointer type tag ('float32*', 'float64*', 'int64*', 'int32*') for buffer/ndarray objects."""
    dtype = getattr(obj, "dtype", None)
    if dtype is not None and hasattr(obj, "ctypes"):
        dt_name = str(dtype)
        if dt_name == "float32":
            return "float32*"
        if dt_name == "float64":
            return "float64*"
        if dt_name in ("int64", "uint64"):
            return "int64*"
        if dt_name in ("int32", "uint32"):
            return "int32*"
    typecode = getattr(obj, "typecode", None) or getattr(obj, "format", None)
    if typecode == "f":
        return "float32*"
    if typecode == "d":
        return "float64*"
    if typecode in ("q", "l", "Q", "L"):
        return "int64*"
    if typecode in ("i", "I"):
        return "int32*"
    return None


def _extract_buffer_ptr(obj: Any, ptr_tag: str) -> Any:
    """Extract a zero-copy ctypes pointer from a C-contiguous NumPy ndarray, array.array, bytearray, or memoryview."""
    _, ptr_t, elem_t = _PTR_TYPES[ptr_tag]
    flags = getattr(obj, "flags", None)
    if flags is not None and not getattr(flags, "c_contiguous", True):
        raise ValueError("Zero-copy @agi.jit requires a C-contiguous ndarray; call np.ascontiguousarray(arr) first")
    if hasattr(obj, "ctypes") and hasattr(obj.ctypes, "data_as"):
        return obj.ctypes.data_as(ptr_t)
    if hasattr(obj, "buffer_info"):
        addr, _ = obj.buffer_info()
        return ctypes.cast(addr, ptr_t)
    mv = memoryview(obj)
    if not mv.c_contiguous:
        raise ValueError("Zero-copy @agi.jit requires a C-contiguous buffer")
    buf_t = elem_t * (mv.nbytes // ctypes.sizeof(elem_t))
    return ctypes.cast(ctypes.byref(buf_t.from_buffer(mv)), ptr_t)


def _map_py_type_to_cpp(ann: Any) -> tuple[str, Any]:
    if isinstance(ann, str) and ann in _PTR_TYPES:
        cpp_t, ct, _ = _PTR_TYPES[ann]
        return cpp_t, ct
    if ann in (int, "int", "long", "int64"):
        return "long long", ctypes.c_longlong
    if ann in (float, "float", "double", "float64"):
        return "double", ctypes.c_double
    if ann in (bool, "bool"):
        return "bool", ctypes.c_bool
    if ann in (bytes, "bytes"):
        return "const char*", ctypes.c_char_p
    if ann is None or ann == "None":
        return "void", None
    return "long long", ctypes.c_longlong


class _ASTToCppTranspiler(ast.NodeVisitor):
    """Translates a Python function AST into an optimized C++23 / OpenMP SIMD function."""

    def __init__(
        self,
        func_name: str,
        arg_types: dict[str, str],
        ret_type: str,
        parallel: bool = False,
    ) -> None:
        self.func_name = func_name
        self.arg_types = arg_types
        self.ret_type = ret_type
        self.parallel = parallel
        self.local_vars: dict[str, str] = {}
        self.indent_level = 1
        self.lines: list[str] = []
        self._in_outer_loop = False

    def _indent(self) -> str:
        return "    " * self.indent_level

    def _infer_expr_type(self, node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                return "double"
            if isinstance(node.value, bool):
                return "bool"
            return "long long"
        if isinstance(node, ast.Name):
            if node.id in self.arg_types:
                t = self.arg_types[node.id]
                if "float*" in t or "double*" in t:
                    return "double"
                return t
            return self.local_vars.get(node.id, "long long")
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            arr_t = self.arg_types.get(node.value.id, "")
            if "float*" in arr_t or "double*" in arr_t:
                return "double"
            return "long long"
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                return "double"
            lt = self._infer_expr_type(node.left)
            rt = self._infer_expr_type(node.right)
            if lt == "double" or rt == "double":
                return "double"
            return "long long"
        if isinstance(node, ast.UnaryOp):
            return self._infer_expr_type(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn in ("float", "sqrt", "sin", "cos", "tan", "exp", "log", "pow"):
                return "double"
            if fn == "int":
                return "long long"
            if fn == self.func_name:
                return self.ret_type
        return "long long"

    def collect_locals(self, body: list[ast.stmt]) -> None:
        for stmt in ast.walk(ast.Module(body=body, type_ignores=[])):
            if isinstance(stmt, ast.Assign):
                val_type = self._infer_expr_type(stmt.value)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        name = target.id
                        if name not in self.arg_types and self.local_vars.get(name) != "double":
                            self.local_vars[name] = val_type
                    elif isinstance(target, ast.Tuple):
                        for elt in target.elts:
                            if isinstance(elt, ast.Name) and elt.id not in self.arg_types:
                                self.local_vars.setdefault(elt.id, "long long")
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                if name not in self.arg_types:
                    ann_name = ast.unparse(stmt.annotation)
                    cpp_t, _ = _map_py_type_to_cpp(ann_name)
                    self.local_vars[name] = cpp_t

    def transpile_function(self, node: ast.FunctionDef) -> str:
        self.collect_locals(node.body)
        loop_vars: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                loop_vars.add(sub.target.id)

        params = ", ".join(f"{t} {name}" for name, t in self.arg_types.items())
        header = [
            "#include <cmath>",
            "#include <cstdint>",
            "#include <algorithm>",
            "#include <omp.h>",
            "",
            f'extern "C" {self.ret_type} {self.func_name}({params}) {{',
        ]
        for var_name, var_type in self.local_vars.items():
            if var_name not in loop_vars:
                default_val = "0.0" if var_type == "double" else ("false" if var_type == "bool" else "0")
                header.append(f"    {var_type} {var_name} = {default_val};")

        for stmt in node.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            self.visit(stmt)

        header.extend(self.lines)
        header.append("}")
        return "\n".join(header)

    def expr(self, node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return "true" if node.value else "false"
            if isinstance(node.value, float):
                return repr(node.value)
            if isinstance(node.value, int):
                return f"{node.value}LL"
            if isinstance(node.value, str):
                return f'"{node.value}"'
            return "0"
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Subscript):
            base = self.expr(node.value)
            idx = self.expr(node.slice)
            return f"{base}[{idx}]"
        if isinstance(node, ast.UnaryOp):
            operand = self.expr(node.operand)
            if isinstance(node.op, ast.USub):
                return f"(-({operand}))"
            if isinstance(node.op, ast.UAdd):
                return f"(+({operand}))"
            if isinstance(node.op, ast.Not):
                return f"(!({operand}))"
            if isinstance(node.op, ast.Invert):
                return f"(~({operand}))"
        if isinstance(node, ast.BinOp):
            left = self.expr(node.left)
            right = self.expr(node.right)
            if isinstance(node.op, ast.Add):
                return f"({left} + {right})"
            if isinstance(node.op, ast.Sub):
                return f"({left} - {right})"
            if isinstance(node.op, ast.Mult):
                return f"({left} * {right})"
            if isinstance(node.op, ast.Div):
                return f"(static_cast<double>({left}) / static_cast<double>({right}))"
            if isinstance(node.op, ast.FloorDiv):
                return f"({left} / {right})"
            if isinstance(node.op, ast.Mod):
                return f"({left} % {right})"
            if isinstance(node.op, ast.Pow):
                return f"std::pow({left}, {right})"
            if isinstance(node.op, ast.BitAnd):
                return f"({left} & {right})"
            if isinstance(node.op, ast.BitOr):
                return f"({left} | {right})"
            if isinstance(node.op, ast.BitXor):
                return f"({left} ^ {right})"
            if isinstance(node.op, ast.LShift):
                return f"({left} << {right})"
            if isinstance(node.op, ast.RShift):
                return f"({left} >> {right})"
        if isinstance(node, ast.BoolOp):
            op_str = " && " if isinstance(node.op, ast.And) else " || "
            return "(" + op_str.join(self.expr(v) for v in node.values) + ")"
        if isinstance(node, ast.Compare):
            parts = []
            left = self.expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = self.expr(comp)
                op_map = {
                    ast.Eq: "==",
                    ast.NotEq: "!=",
                    ast.Lt: "<",
                    ast.LtE: "<=",
                    ast.Gt: ">",
                    ast.GtE: ">=",
                }
                cpp_op = op_map.get(type(op), "==")
                parts.append(f"({left} {cpp_op} {right})")
                left = right
            return "(" + " && ".join(parts) + ")"
        if isinstance(node, ast.IfExp):
            return f"(({self.expr(node.test)}) ? ({self.expr(node.body)}) : ({self.expr(node.orelse)}))"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [self.expr(a) for a in node.args]
            if fn == "abs":
                return f"std::abs({args[0]})"
            if fn == "min":
                return f"std::min({args[0]}, {args[1]})"
            if fn == "max":
                return f"std::max({args[0]}, {args[1]})"
            if fn in ("sqrt", "sin", "cos", "tan", "exp", "log", "floor", "ceil"):
                return f"std::{fn}({args[0]})"
            if fn == "int":
                return f"static_cast<long long>({args[0]})"
            if fn == "float":
                return f"static_cast<double>({args[0]})"
            return f"{fn}({', '.join(args)})"
        raise NotImplementedError(f"Unsupported AST expression in JIT: {ast.dump(node)}")

    def visit_Assign(self, node: ast.Assign) -> None:
        target = node.targets[0]
        if isinstance(target, (ast.Name, ast.Subscript)):
            self.lines.append(f"{self._indent()}{self.expr(target)} = {self.expr(node.value)};")
        elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
            tmp_names = []
            for idx, elt in enumerate(node.value.elts):
                t_type = self._infer_expr_type(elt)
                t_name = f"__tmp_swap_{idx}"
                tmp_names.append(t_name)
                self.lines.append(f"{self._indent()}{t_type} {t_name} = {self.expr(elt)};")
            for elt, t_name in zip(target.elts, tmp_names):
                if isinstance(elt, ast.Name):
                    self.lines.append(f"{self._indent()}{elt.id} = {t_name};")

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, (ast.Name, ast.Subscript)) and node.value is not None:
            self.lines.append(f"{self._indent()}{self.expr(node.target)} = {self.expr(node.value)};")

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, (ast.Name, ast.Subscript)):
            op_map = {
                ast.Add: "+=",
                ast.Sub: "-=",
                ast.Mult: "*=",
                ast.Div: "/=",
                ast.FloorDiv: "/=",
                ast.Mod: "%=",
                ast.BitAnd: "&=",
                ast.BitOr: "|=",
                ast.BitXor: "^=",
                ast.LShift: "<<=",
                ast.RShift: ">>=",
            }
            cpp_op = op_map.get(type(node.op), "+=")
            self.lines.append(f"{self._indent()}{self.expr(node.target)} {cpp_op} {self.expr(node.value)};")

    def visit_For(self, node: ast.For) -> None:
        if not (
            isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id in ("range", "xrange")
        ):
            raise NotImplementedError("JIT for-loop requires range() or xrange()")

        var = node.target.id
        rargs = [self.expr(a) for a in node.iter.args]
        if len(rargs) == 1:
            start, stop, step = "0LL", rargs[0], "1LL"
        elif len(rargs) == 2:
            start, stop, step = rargs[0], rargs[1], "1LL"
        else:
            start, stop, step = rargs[0], rargs[1], rargs[2]

        is_outer = not self._in_outer_loop
        if self.parallel and is_outer:
            reductions: list[str] = []
            has_while_or_break = False
            for sub in ast.walk(node):
                if isinstance(sub, (ast.While, ast.Break)):
                    has_while_or_break = True
                if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name) and isinstance(sub.op, ast.Add):
                    rvar = sub.target.id
                    if rvar in self.local_vars and rvar != var and rvar not in reductions:
                        reductions.append(rvar)
            red_clause = f" reduction(+:{','.join(reductions)})" if reductions else ""
            if has_while_or_break:
                self.lines.append(f"{self._indent()}#pragma omp parallel for schedule(dynamic, 512){red_clause}")
            else:
                self.lines.append(f"{self._indent()}#pragma omp parallel for simd schedule(static){red_clause}")

        cmp_op = "<" if not str(step).startswith("(-") else ">"
        self.lines.append(
            f"{self._indent()}for (long long {var} = {start}; {var} {cmp_op} {stop}; {var} += {step}) {{"
        )
        prev_outer = self._in_outer_loop
        self._in_outer_loop = True
        self.indent_level += 1
        for s in node.body:
            self.visit(s)
        self.indent_level -= 1
        self._in_outer_loop = prev_outer
        self.lines.append(f"{self._indent()}}}")

    def visit_While(self, node: ast.While) -> None:
        self.lines.append(f"{self._indent()}while ({self.expr(node.test)}) {{")
        self.indent_level += 1
        for s in node.body:
            self.visit(s)
        self.indent_level -= 1
        self.lines.append(f"{self._indent()}}}")

    def visit_If(self, node: ast.If) -> None:
        self.lines.append(f"{self._indent()}if ({self.expr(node.test)}) {{")
        self.indent_level += 1
        for s in node.body:
            self.visit(s)
        self.indent_level -= 1
        if node.orelse:
            self.lines.append(f"{self._indent()}}} else {{")
            self.indent_level += 1
            for s in node.orelse:
                self.visit(s)
            self.indent_level -= 1
        self.lines.append(f"{self._indent()}}}")

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is None:
            self.lines.append(f"{self._indent()}return;")
        else:
            self.lines.append(f"{self._indent()}return {self.expr(node.value)};")

    def visit_Break(self, node: ast.Break) -> None:
        self.lines.append(f"{self._indent()}break;")

    def visit_Continue(self, node: ast.Continue) -> None:
        self.lines.append(f"{self._indent()}continue;")

    def visit_Pass(self, node: ast.Pass) -> None:
        pass


@contextmanager
def _file_lock(lock_path: Path):
    with open(lock_path, "a+b") as lock_file:
        if _fcntl is not None:
            _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_UN)
        elif _msvcrt is not None:
            lock_file.seek(0)
            _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_UNLCK, 1)
        else:
            yield


def _build_jit_compile_cmd(cpp_path: Path, out_path: Path) -> list[str]:
    if os.name == "nt":
        if shutil.which("g++"):
            return [
                "g++", "-std=c++23", "-O3", "-march=native", "-ffast-math",
                "-fopenmp", "-shared", "-static-libgcc", "-static-libstdc++",
                str(cpp_path), "-o", str(out_path),
            ]
        if shutil.which("cl"):
            return [
                "cl", "/nologo", "/std:c++20", "/O2", "/openmp:experimental", "/LD",
                str(cpp_path), f"/Fe:{out_path}",
            ]
        raise RuntimeError("Windows JIT requires g++ (MinGW-w64) or cl.exe (MSVC) in PATH")
    return [
        "g++", "-std=c++23", "-O3", "-march=native", "-ffast-math",
        "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-o", str(out_path),
    ]


def compile_cpp_shared(cpp_source: str, func_name: str, arg_ctypes: list[Any], ret_ctype: Any) -> Callable[..., Any]:
    """Compile C++23 source string to a cached shared library (.so/.dll) with cross-platform file lock."""
    if os.name == "nt" and "__declspec(dllexport)" not in cpp_source:
        cpp_source = cpp_source.replace('extern "C" ', 'extern "C" __declspec(dllexport) ')
    ext = ".dll" if os.name == "nt" else ".so"
    digest = hashlib.sha256(cpp_source.encode("utf-8")).hexdigest()[:24]
    so_path = CACHE_DIR / f"agi_jit_{func_name}_{digest}{ext}"
    lock_path = CACHE_DIR / f"agi_jit_{func_name}_{digest}.lock"

    if not so_path.exists():
        with _file_lock(lock_path):
            if not so_path.exists():
                cpp_path = CACHE_DIR / f"agi_jit_{func_name}_{digest}.cpp"
                tmp_so = CACHE_DIR / f"agi_jit_{func_name}_{digest}.{os.getpid()}{ext}"
                cpp_path.write_text(cpp_source, encoding="utf-8")
                cmd = _build_jit_compile_cmd(cpp_path, tmp_so)
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"AGI Script C++23 JIT compilation failed:\n{proc.stderr}\nSource:\n{cpp_source}"
                    )
                os.replace(tmp_so, so_path)

    key = str(so_path)
    lib = _LOADED_LIBS.get(key)
    if lib is None:
        lib = ctypes.CDLL(key)
        _LOADED_LIBS[key] = lib

    cfunc = getattr(lib, func_name)
    cfunc.argtypes = arg_ctypes
    cfunc.restype = ret_ctype
    return cfunc


def _arg_specialization_token(arg: Any) -> Any:
    ptr_tag = _detect_buffer_ptr_tag(arg)
    if ptr_tag is not None:
        return ptr_tag
    return type(arg)


def jit(fn: Callable[..., Any] | None = None, *, parallel: bool = False) -> Any:
    """
    @agi.jit decorator: compiles Python functions to native C++23 machine code.
    Supports scalars AND zero-copy NumPy / array / memoryview buffers.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(func)
        src = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(src)
        fdef = next(n for n in tree.body if isinstance(n, ast.FunctionDef))

        specializations: dict[tuple[Any, ...], tuple[Callable[..., Any], list[str | None]]] = {}
        cpp_sources: dict[tuple[Any, ...], str] = {}

        def _build_specialization(runtime_tokens: tuple[Any, ...]) -> tuple[Callable[..., Any], list[str | None]]:
            arg_cpp_map: dict[str, str] = {}
            arg_ctypes: list[Any] = []
            ptr_tags: list[str | None] = []
            for idx, (param_name, param) in enumerate(sig.parameters.items()):
                ann = param.annotation
                tok = runtime_tokens[idx] if idx < len(runtime_tokens) else None
                if isinstance(tok, str) and tok in _PTR_TYPES:
                    ann = tok
                    ptr_tags.append(tok)
                elif isinstance(ann, str) and ann in _PTR_TYPES:
                    ptr_tags.append(ann)
                else:
                    if ann is inspect.Parameter.empty and tok is not None:
                        ann = tok
                    ptr_tags.append(None)
                cpp_t, ct = _map_py_type_to_cpp(ann)
                arg_cpp_map[param_name] = cpp_t
                arg_ctypes.append(ct)

            ret_ann = sig.return_annotation
            has_return_val = any(isinstance(s, ast.Return) and s.value is not None for s in ast.walk(fdef))
            if ret_ann is inspect.Parameter.empty:
                if not has_return_val:
                    ret_cpp, ret_ct = "void", None
                else:
                    ret_cpp = "long long"
                    ret_ct = ctypes.c_longlong
                    probe = _ASTToCppTranspiler(func.__name__, arg_cpp_map, "long long", parallel=parallel)
                    probe.collect_locals(fdef.body)
                    for sub in ast.walk(fdef):
                        if (
                            isinstance(sub, ast.Return)
                            and sub.value is not None
                            and probe._infer_expr_type(sub.value) == "double"
                        ):
                            ret_cpp = "double"
                            ret_ct = ctypes.c_double
                            break
            else:
                ret_cpp, ret_ct = _map_py_type_to_cpp(ret_ann)

            transpiler = _ASTToCppTranspiler(func.__name__, arg_cpp_map, ret_cpp, parallel=parallel)
            cpp_code = transpiler.transpile_function(fdef)
            cpp_sources[runtime_tokens] = cpp_code
            cfunc = compile_cpp_shared(cpp_code, func.__name__, arg_ctypes, ret_ct)
            return cfunc, ptr_tags

        @functools.wraps(func)
        def wrapper(*args: Any) -> Any:
            t_key = tuple(_arg_specialization_token(a) for a in args)
            spec_entry = specializations.get(t_key)
            if spec_entry is None:
                spec_entry = _build_specialization(t_key)
                specializations[t_key] = spec_entry
            cfunc, ptr_tags = spec_entry
            if any(ptr_tags):
                c_args = [
                    _extract_buffer_ptr(a, tag) if tag is not None else a
                    for a, tag in zip(args, ptr_tags, strict=False)
                ]
                return cfunc(*c_args)
            return cfunc(*args)

        wrapper.__py4_jit__ = True  # type: ignore[attr-defined]
        wrapper.__agi_jit__ = True  # type: ignore[attr-defined]
        wrapper.get_cpp_source = lambda *sample_types: (  # type: ignore[attr-defined]
            cpp_sources.get(sample_types)
            or (_build_specialization(sample_types) and cpp_sources[sample_types])
        )
        return wrapper

    if fn is not None:
        return decorator(fn)
    return decorator


def cpp_kernel(
    cpp_code: str,
    func_name: str,
    argtypes: list[str],
    restype: str = "int64",
) -> Callable[..., Any]:
    """Compile an inline C++23 / OpenMP kernel string and return a callable."""
    c_args = [_map_py_type_to_cpp(a)[1] for a in argtypes]
    _, c_ret = _map_py_type_to_cpp(restype)
    return compile_cpp_shared(cpp_code, func_name, c_args, c_ret)


def compile_binary(script_path: str | Path, output_path: str | Path) -> Path:
    """
    AOT-compile an AGI Script / Python 4.0 / Python 2 / Python 3 script into a standalone
    native C++23 ELF executable binary.
    """
    script_file = Path(script_path).resolve()
    out_file = Path(output_path).resolve()
    source_bytes = script_file.read_bytes()
    agi_root = str(Path(__file__).resolve().parent.parent)

    xor_key = 0xA7
    encoded_vals = ", ".join(f"0x{(b ^ xor_key):02x}" for b in source_bytes)

    cpp_wrapper = f"""#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

static const uint8_t ENC_SCRIPT[] = {{ {encoded_vals} }};
static const size_t ENC_LEN = sizeof(ENC_SCRIPT);
static const uint8_t XOR_KEY = 0x{xor_key:02x};

int main(int argc, char** argv) {{
    setenv("PYTHONPATH", "{agi_root}", 0);
    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;
    PyConfig_SetBytesArgv(&config, argc, argv);
    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {{
        Py_ExitStatusException(status);
    }}

    std::string code(ENC_LEN, '\\0');
    for (size_t i = 0; i < ENC_LEN; ++i) {{
        code[i] = static_cast<char>(ENC_SCRIPT[i] ^ XOR_KEY);
    }}

    PyObject* agi_mod = PyImport_ImportModule("agiscript");
    if (!agi_mod) {{
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }}
    PyObject* run_fn = PyObject_GetAttrString(agi_mod, "exec_universal_source");
    PyObject* args = PyTuple_Pack(2, PyUnicode_FromStringAndSize(code.data(), code.size()), PyUnicode_FromString("{script_file.name}"));
    PyObject* res = PyObject_CallObject(run_fn, args);
    int rc = 0;
    if (!res) {{
        PyErr_Print();
        rc = 1;
    }} else {{
        Py_DECREF(res);
    }}
    Py_XDECREF(args);
    Py_XDECREF(run_fn);
    Py_DECREF(agi_mod);
    Py_FinalizeEx();
    return rc;
}}
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".cpp", delete=False, encoding="utf-8") as tmp:
        tmp.write(cpp_wrapper)
        tmp_cpp = tmp.name

    try:
        inc = subprocess.check_output(["python3-config", "--includes"], text=True).strip().split()
        ldflags = subprocess.check_output(["python3-config", "--ldflags", "--embed"], text=True).strip().split()
        cmd = ["g++", "-std=c++23", "-O3", *inc, tmp_cpp, *ldflags, "-o", str(out_file)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to build standalone binary:\n{proc.stderr}")
        out_file.chmod(0o755)
        return out_file
    finally:
        if os.path.exists(tmp_cpp):
            os.unlink(tmp_cpp)
