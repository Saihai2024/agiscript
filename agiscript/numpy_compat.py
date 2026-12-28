"""NumAGI: Self-developed C++23 SIMD+OpenMP Native Tensor Engine & NumPy Compat Layer.

Provides `NdArray` and NumPy-compatible top-level functions (`arange`, `zeros`, `ones`,
`full`, `linspace`, `array`, `dot`, `matmul`, `sum`, `mean`, `min`, `max`, `var`, `std`,
`sqrt`, `exp`, `log`, `sin`, `cos`, `abs`, `relu`, `sigmoid`, `tanh`, `softmax`,
`layernorm`, `fma`, `axpy`, `fused_affine_act`) backed by `agiscript/_agi_tensor.so`.
"""

from __future__ import annotations

import builtins
import ctypes
import math
from pathlib import Path
from typing import Any, Sequence

_SO_PATH = Path(__file__).resolve().parent / "_agi_tensor.so"
_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _SO_PATH.exists():
        raise RuntimeError(f"NumAGI native kernel not built: {_SO_PATH} (run `make`)")
    lib = ctypes.CDLL(str(_SO_PATH))
    c_vp = ctypes.c_void_p
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_f64 = ctypes.c_double

    lib.agi_t_alloc.argtypes = [c_i64]
    lib.agi_t_alloc.restype = c_vp
    lib.agi_t_free.argtypes = [c_vp]
    lib.agi_t_free.restype = None
    lib.agi_t_fill.argtypes = [c_dp, c_i64, c_f64]
    lib.agi_t_arange.argtypes = [c_dp, c_i64, c_f64, c_f64]
    lib.agi_t_linspace.argtypes = [c_dp, c_i64, c_f64, c_f64]

    for fn in ("agi_t_add", "agi_t_sub", "agi_t_mul", "agi_t_div"):
        getattr(lib, fn).argtypes = [c_dp, c_dp, c_dp, c_i64]
    lib.agi_t_add_scalar.argtypes = [c_dp, c_f64, c_dp, c_i64]
    lib.agi_t_mul_scalar.argtypes = [c_dp, c_f64, c_dp, c_i64]
    lib.agi_t_div_scalar.argtypes = [c_dp, c_f64, c_dp, c_i64]
    lib.agi_t_fma.argtypes = [c_dp, c_dp, c_dp, c_dp, c_i64]
    lib.agi_t_axpy.argtypes = [c_dp, c_dp, c_dp, c_i64, c_f64, c_f64]
    lib.agi_t_fused_affine_act.argtypes = [c_dp, c_dp, c_i64, c_f64, c_f64, c_i32]
    lib.agi_t_unary.argtypes = [c_dp, c_dp, c_i64, c_i32]

    for fn in ("agi_t_sum", "agi_t_mean", "agi_t_min", "agi_t_max", "agi_t_var", "agi_t_l2_norm"):
        f = getattr(lib, fn)
        f.argtypes = [c_dp, c_i64]
        f.restype = c_f64
    lib.agi_t_dot.argtypes = [c_dp, c_dp, c_i64]
    lib.agi_t_dot.restype = c_f64

    lib.agi_t_transpose_2d.argtypes = [c_dp, c_dp, c_i64, c_i64]
    lib.agi_t_matmul.argtypes = [c_dp, c_dp, c_dp, c_i64, c_i64, c_i64]
    lib.agi_t_softmax.argtypes = [c_dp, c_dp, c_i64, c_i64]
    lib.agi_t_layernorm.argtypes = [c_dp, c_dp, c_i64, c_i64, c_f64]

    _LIB = lib
    return lib


_MAX_ELEMENTS = (1 << 50)


def _prod(shape: tuple[int, ...]) -> int:
    p = 1
    for d in shape:
        if d < 0:
            raise ValueError(f"negative dimension in shape: {shape}")
        p *= d
        if p > _MAX_ELEMENTS:
            raise MemoryError(f"requested array size exceeds int64/memory limit: {shape}")
    return p


class NdArray:
    """64-byte aligned native float64 multi-dimensional array (zero NumPy dependency)."""

    __slots__ = ("_ptr", "_size", "_shape", "_owner")

    def __init__(self, shape: tuple[int, ...], *, _ptr: int | None = None, _owner: NdArray | None = None) -> None:
        self._shape = tuple(int(d) for d in shape)
        self._size = _prod(self._shape)
        self._owner = _owner
        if _ptr is not None:
            self._ptr = _ptr
        else:
            lib = _load_lib()
            ptr = lib.agi_t_alloc(self._size)
            if not ptr:
                raise MemoryError(f"failed to allocate NdArray of size {self._size}")
            self._ptr = int(ptr)

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", 0)
        owner = getattr(self, "_owner", None)
        if ptr and owner is None and _LIB is not None:
            _LIB.agi_t_free(ctypes.c_void_p(ptr))
            self._ptr = 0

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return self._size

    @property
    def dtype(self) -> str:
        return "float64"

    @property
    def _cptr(self) -> Any:
        return ctypes.cast(ctypes.c_void_p(self._ptr), ctypes.POINTER(ctypes.c_double))

    def __len__(self) -> int:
        return self._shape[0] if self._shape else 0

    def reshape(self, *shape: Any) -> NdArray:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = tuple(int(x) for x in shape[0])
        else:
            new_shape = tuple(int(x) for x in shape)
        if _prod(new_shape) != self._size:
            raise ValueError(f"cannot reshape array of size {self._size} into shape {new_shape}")
        return NdArray(new_shape, _ptr=self._ptr, _owner=self._owner or self)

    @property
    def T(self) -> NdArray:
        if self.ndim != 2:
            raise ValueError("T requires 2D array")
        r, c = self._shape
        out = NdArray((c, r))
        _load_lib().agi_t_transpose_2d(self._cptr, out._cptr, r, c)
        return out

    def tolist(self) -> list[Any]:
        arr = (ctypes.c_double * self._size).from_address(self._ptr)
        flat = list(arr)
        if self.ndim <= 1:
            return flat
        if self.ndim == 2:
            r, c = self._shape
            return [flat[i * c : (i + 1) * c] for i in range(r)]
        raise ValueError(f"tolist() supports 1D/2D arrays, got ndim={self.ndim}")

    def __getitem__(self, idx: int) -> Any:
        if self.ndim == 1:
            if idx < 0:
                idx += self._size
            if idx < 0 or idx >= self._size:
                raise IndexError("index out of range")
            return float(self._cptr[idx])
        if self.ndim == 2:
            r, c = self._shape
            if idx < 0:
                idx += r
            if idx < 0 or idx >= r:
                raise IndexError("row index out of range")
            return NdArray((c,), _ptr=self._ptr + idx * c * 8, _owner=self._owner or self)
        raise IndexError("only 1D/2D indexing supported")

    def _binary(self, other: NdArray | float | int, op: str) -> NdArray:
        lib = _load_lib()
        if isinstance(other, NdArray):
            if other._shape != self._shape:
                raise ValueError(f"shape mismatch (broadcasting not supported): {self._shape} vs {other._shape}")
            out = NdArray(self._shape)
            getattr(lib, f"agi_t_{op}")(self._cptr, other._cptr, out._cptr, self._size)
            return out
        out = NdArray(self._shape)
        val = float(other)
        if op == "add":
            lib.agi_t_add_scalar(self._cptr, val, out._cptr, self._size)
        elif op == "sub":
            lib.agi_t_add_scalar(self._cptr, -val, out._cptr, self._size)
        elif op == "mul":
            lib.agi_t_mul_scalar(self._cptr, val, out._cptr, self._size)
        elif op == "div":
            lib.agi_t_div_scalar(self._cptr, val, out._cptr, self._size)
        return out

    def __add__(self, other: Any) -> NdArray: return self._binary(other, "add")
    def __radd__(self, other: Any) -> NdArray: return self._binary(other, "add")
    def __sub__(self, other: Any) -> NdArray: return self._binary(other, "sub")
    def __mul__(self, other: Any) -> NdArray: return self._binary(other, "mul")
    def __rmul__(self, other: Any) -> NdArray: return self._binary(other, "mul")
    def __truediv__(self, other: Any) -> NdArray: return self._binary(other, "div")

    def __matmul__(self, other: NdArray) -> NdArray:
        return matmul(self, other)

    def sum(self) -> float: return float(_load_lib().agi_t_sum(self._cptr, self._size))
    def mean(self) -> float: return float(_load_lib().agi_t_mean(self._cptr, self._size))
    def min(self) -> float: return float(_load_lib().agi_t_min(self._cptr, self._size))
    def max(self) -> float: return float(_load_lib().agi_t_max(self._cptr, self._size))
    def var(self) -> float: return float(_load_lib().agi_t_var(self._cptr, self._size))
    def std(self) -> float: return math.sqrt(self.var())
    def norm(self) -> float: return float(_load_lib().agi_t_l2_norm(self._cptr, self._size))

    def __repr__(self) -> str:
        preview = self.tolist()[:8] if self.ndim == 1 else self._shape
        return f"NdArray(shape={self._shape}, dtype=float64, preview={preview})"


def zeros(shape: int | tuple[int, ...]) -> NdArray:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    return NdArray(shp)


def ones(shape: int | tuple[int, ...]) -> NdArray:
    return full(shape, 1.0)


def full(shape: int | tuple[int, ...], fill_value: float) -> NdArray:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    out = NdArray(shp)
    _load_lib().agi_t_fill(out._cptr, out.size, float(fill_value))
    return out


def arange(start: float, stop: float | None = None, step: float = 1.0) -> NdArray:
    if stop is None:
        start, stop = 0.0, float(start)
    else:
        start, stop = float(start), float(stop)
    step = float(step)
    if step == 0.0:
        raise ValueError("arange() step must not be zero")
    n = builtins.max(0, int(math.ceil((stop - start) / step)))
    out = NdArray((n,))
    _load_lib().agi_t_arange(out._cptr, n, start, step)
    return out


def linspace(start: float, stop: float, num: int = 50) -> NdArray:
    out = NdArray((int(num),))
    _load_lib().agi_t_linspace(out._cptr, int(num), float(start), float(stop))
    return out


def array(data: Sequence[Any]) -> NdArray:
    if not data:
        return NdArray((0,))
    if isinstance(data[0], (list, tuple)):
        rows = len(data)
        cols = len(data[0])
        flat: list[float] = []
        for r_idx, row in enumerate(data):
            if not isinstance(row, (list, tuple)):
                raise ValueError(f"inhomogeneous nested sequence at row {r_idx}")
            if len(row) != cols:
                raise ValueError(f"jagged 2D sequence: row 0 has {cols} cols, row {r_idx} has {len(row)}")
            for x in row:
                if isinstance(x, (list, tuple)):
                    raise ValueError("array() supports up to 2D sequences")
                flat.append(float(x))
        out = NdArray((rows, cols))
    else:
        flat = []
        for idx, x in enumerate(data):
            if isinstance(x, (list, tuple)):
                raise ValueError(f"inhomogeneous sequence at index {idx}")
            flat.append(float(x))
        out = NdArray((len(flat),))
    if len(flat) != out.size:
        raise ValueError(f"internal size mismatch: {len(flat)} vs {out.size}")
    if flat:
        buf = (ctypes.c_double * len(flat))(*flat)
        ctypes.memmove(out._ptr, buf, len(flat) * 8)
    return out


def dot(a: NdArray, b: NdArray) -> float:
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"dot requires 1D arrays of equal shape, got {a.shape} and {b.shape}")
    return float(_load_lib().agi_t_dot(a._cptr, b._cptr, a.size))


def matmul(a: NdArray, b: NdArray) -> NdArray:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
    m, k = a.shape
    n = b.shape[1]
    out = NdArray((m, n))
    _load_lib().agi_t_matmul(a._cptr, b._cptr, out._cptr, m, k, n)
    return out


def _unary(a: NdArray, op_id: int) -> NdArray:
    out = NdArray(a.shape)
    _load_lib().agi_t_unary(a._cptr, out._cptr, a.size, op_id)
    return out


def sqrt(a: NdArray) -> NdArray: return _unary(a, 0)
def exp(a: NdArray) -> NdArray: return _unary(a, 1)
def log(a: NdArray) -> NdArray: return _unary(a, 2)
def sin(a: NdArray) -> NdArray: return _unary(a, 3)
def cos(a: NdArray) -> NdArray: return _unary(a, 4)
def abs(a: NdArray) -> NdArray: return _unary(a, 5)
def relu(a: NdArray) -> NdArray: return _unary(a, 7)
def sigmoid(a: NdArray) -> NdArray: return _unary(a, 8)
def tanh(a: NdArray) -> NdArray: return _unary(a, 9)


def fma(a: NdArray, b: NdArray, c: NdArray) -> NdArray:
    if not (a.shape == b.shape == c.shape):
        raise ValueError(f"fma shape mismatch: {a.shape}, {b.shape}, {c.shape}")
    out = NdArray(a.shape)
    _load_lib().agi_t_fma(a._cptr, b._cptr, c._cptr, out._cptr, a.size)
    return out


def axpy(x: NdArray, y: NdArray, a: float = 1.0, b: float = 1.0) -> NdArray:
    if x.shape != y.shape:
        raise ValueError(f"axpy shape mismatch: {x.shape} vs {y.shape}")
    out = NdArray(x.shape)
    _load_lib().agi_t_axpy(x._cptr, y._cptr, out._cptr, x.size, float(a), float(b))
    return out


def fused_affine_act(x: NdArray, scale: float, bias: float, act: str = "none") -> NdArray:
    act_map = {"none": 0, "relu": 1, "sigmoid": 2, "tanh": 3, "sin": 4, "exp": 5, "sqrt": 6}
    if act not in act_map:
        raise ValueError(f"unsupported activation: {act}")
    out = NdArray(x.shape)
    _load_lib().agi_t_fused_affine_act(x._cptr, out._cptr, x.size, float(scale), float(bias), act_map[act])
    return out


def softmax(x: NdArray) -> NdArray:
    out = NdArray(x.shape)
    rows, cols = (1, x.size) if x.ndim == 1 else x.shape
    _load_lib().agi_t_softmax(x._cptr, out._cptr, rows, cols)
    return out


def layernorm(x: NdArray, eps: float = 1e-5) -> NdArray:
    out = NdArray(x.shape)
    rows, cols = (1, x.size) if x.ndim == 1 else x.shape
    _load_lib().agi_t_layernorm(x._cptr, out._cptr, rows, cols, float(eps))
    return out


def sum(a: NdArray) -> float: return a.sum()
def mean(a: NdArray) -> float: return a.mean()
def min(a: NdArray) -> float: return a.min()
def max(a: NdArray) -> float: return a.max()
def var(a: NdArray) -> float: return a.var()
def std(a: NdArray) -> float: return a.std()
