"""AGI-Torch: PyTorch-like AI Training Acceleration Framework for AGI Script.

Backed by `agiscript/_agi_torch.so` (C++23 + AVX-512 + OpenMP, zero libpython).
Provides:
- `Tensor` & `Parameter` with 64-byte aligned float32 native memory and dynamic Autograd
- `no_grad()` context manager
- `F` (functional): linear, relu, gelu, silu, layer_norm, rms_norm, softmax,
  cross_entropy, mse_loss, embedding, scaled_dot_product_attention
- `nn`: Module, Sequential, Linear, ReLU, GELU, SiLU, LayerNorm, RMSNorm,
  Embedding, MultiheadAttention, TransformerBlock
- `optim`: SGD, AdamW (fused C++23 SIMD optimizer steps)
- `DataLoader`: lightweight batching & shuffling
"""

from __future__ import annotations

import ctypes
import math
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

_SO_PATH = Path(__file__).resolve().parent / "_agi_torch.so"
_LIB: ctypes.CDLL | None = None
_GRAD_ENABLED: bool = True


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _SO_PATH.exists():
        raise RuntimeError(f"AGI-Torch native kernel not built: {_SO_PATH} (run `make`)")
    lib = ctypes.CDLL(str(_SO_PATH))
    c_vp = ctypes.c_void_p
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float

    lib.agi_nn_alloc.argtypes = [c_i64]
    lib.agi_nn_alloc.restype = c_vp
    lib.agi_nn_free.argtypes = [c_vp]
    lib.agi_nn_free.restype = None
    lib.agi_nn_zero.argtypes = [c_fp, c_i64]
    lib.agi_nn_fill.argtypes = [c_fp, c_i64, c_f32]
    lib.agi_nn_copy.argtypes = [c_fp, c_fp, c_i64]

    lib.agi_nn_sgemm.argtypes = [c_fp, c_fp, c_fp, c_i64, c_i64, c_i64, c_i32, c_i32, c_f32, c_f32]

    for fn in ("agi_nn_add", "agi_nn_sub", "agi_nn_mul", "agi_nn_div"):
        getattr(lib, fn).argtypes = [c_fp, c_fp, c_fp, c_i64]
    lib.agi_nn_add_inplace.argtypes = [c_fp, c_fp, c_i64]
    lib.agi_nn_add_scalar.argtypes = [c_fp, c_f32, c_fp, c_i64]
    lib.agi_nn_mul_scalar.argtypes = [c_fp, c_f32, c_fp, c_i64]
    lib.agi_nn_sum.argtypes = [c_fp, c_i64]
    lib.agi_nn_sum.restype = c_f32
    lib.agi_nn_add_bias_row.argtypes = [c_fp, c_fp, c_i64, c_i64]
    lib.agi_nn_sum_rows_acc.argtypes = [c_fp, c_fp, c_i64, c_i64]

    lib.agi_nn_linear_fwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_i64, c_i64, c_i64]
    lib.agi_nn_linear_bwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_i64, c_i64, c_i64]

    for fn in ("agi_nn_relu_fwd", "agi_nn_gelu_fwd", "agi_nn_silu_fwd"):
        getattr(lib, fn).argtypes = [c_fp, c_fp, c_i64]
    for fn in ("agi_nn_relu_bwd", "agi_nn_gelu_bwd", "agi_nn_silu_bwd"):
        getattr(lib, fn).argtypes = [c_fp, c_fp, c_fp, c_i64]

    lib.agi_nn_layernorm_fwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_i64, c_i64, c_f32]
    lib.agi_nn_layernorm_bwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_i64, c_i64]
    lib.agi_nn_rmsnorm_fwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_i64, c_i64, c_f32]
    lib.agi_nn_rmsnorm_bwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_i64, c_i64]

    lib.agi_nn_softmax_fwd.argtypes = [c_fp, c_fp, c_i64, c_i64]
    lib.agi_nn_cross_entropy_fwd_bwd.argtypes = [c_fp, c_i64p, c_fp, c_i64, c_i64]
    lib.agi_nn_cross_entropy_fwd_bwd.restype = c_f32
    lib.agi_nn_mse_fwd_bwd.argtypes = [c_fp, c_fp, c_fp, c_i64]
    lib.agi_nn_mse_fwd_bwd.restype = c_f32

    lib.agi_nn_embedding_fwd.argtypes = [c_fp, c_i64p, c_fp, c_i64, c_i64]
    lib.agi_nn_embedding_bwd.argtypes = [c_fp, c_i64p, c_fp, c_i64, c_i64]

    lib.agi_nn_sdpa_fwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, c_i64, c_i64, c_i64, c_i32]
    lib.agi_nn_sdpa_bwd.argtypes = [c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_i64, c_i64, c_i64, c_i32]

    lib.agi_nn_sgd_step.argtypes = [c_fp, c_fp, c_fp, c_i64, c_f32, c_f32, c_f32]
    lib.agi_nn_adamw_step.argtypes = [c_fp, c_fp, c_fp, c_fp, c_i64, c_f32, c_f32, c_f32, c_f32, c_f32, c_i64]

    _LIB = lib
    return lib


class no_grad:
    """Context manager to disable autograd tape recording."""

    def __enter__(self) -> None:
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False

    def __exit__(self, *args: Any) -> None:
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev


def is_grad_enabled() -> bool:
    return _GRAD_ENABLED


def _prod(shape: tuple[int, ...]) -> int:
    p = 1
    for d in shape:
        if d < 0:
            raise ValueError(f"negative dimension in shape: {shape}")
        p *= d
    return p


def _fp(ptr: int | None) -> Any:
    if not ptr:
        return None
    return ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))


class Tensor:
    """64-byte aligned float32 Tensor with dynamic reverse-mode Autograd."""

    __slots__ = (
        "_ptr",
        "_size",
        "_shape",
        "_owner",
        "requires_grad",
        "grad",
        "_parents",
        "_backward_fn",
    )

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        requires_grad: bool = False,
        _ptr: int | None = None,
        _owner: Tensor | None = None,
    ) -> None:
        self._shape = tuple(int(d) for d in shape)
        self._size = _prod(self._shape)
        self._owner = _owner
        self.requires_grad = bool(requires_grad)
        self.grad: Tensor | None = None
        self._parents: tuple[Tensor, ...] = ()
        self._backward_fn: Callable[[], None] | None = None
        if _ptr is not None:
            self._ptr = _ptr
        else:
            lib = _load_lib()
            ptr = lib.agi_nn_alloc(self._size)
            if not ptr:
                raise MemoryError(f"failed to allocate Tensor of shape {self._shape}")
            self._ptr = int(ptr)

    def __del__(self) -> None:
        if getattr(self, "_owner", None) is None and getattr(self, "_ptr", 0):
            lib = _LIB
            if lib is not None:
                lib.agi_nn_free(ctypes.c_void_p(self._ptr))
            self._ptr = 0

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def numel(self) -> int:
        return self._size

    @property
    def data_ptr(self) -> int:
        return self._ptr

    def _cptr(self) -> Any:
        return ctypes.cast(self._ptr, ctypes.POINTER(ctypes.c_float))

    def _ensure_grad(self) -> Tensor:
        if self.grad is None:
            self.grad = Tensor(self._shape, requires_grad=False)
        return self.grad

    def zero_grad(self) -> None:
        if self.grad is not None:
            _load_lib().agi_nn_zero(self.grad._cptr(), self.grad._size)

    def detach(self) -> Tensor:
        return Tensor(self._shape, requires_grad=False, _ptr=self._ptr, _owner=self._owner or self)

    def clone(self) -> Tensor:
        out = Tensor(self._shape, requires_grad=False)
        _load_lib().agi_nn_copy(self._cptr(), out._cptr(), self._size)
        return out

    def reshape(self, *shape: int) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        inferred = list(shape)
        neg_idx = -1
        known = 1
        for i, d in enumerate(inferred):
            if d == -1:
                if neg_idx != -1:
                    raise ValueError("only one dimension can be -1")
                neg_idx = i
            else:
                known *= d
        if neg_idx != -1:
            if self._size % known != 0:
                raise ValueError(f"cannot reshape size {self._size} into {shape}")
            inferred[neg_idx] = self._size // known
        new_shape = tuple(inferred)
        if _prod(new_shape) != self._size:
            raise ValueError(f"cannot reshape size {self._size} into {new_shape}")
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(new_shape, requires_grad=req, _ptr=self._ptr, _owner=self._owner or self)
        if req:
            out._parents = (self,)
            def _bwd() -> None:
                if out.grad is not None:
                    g = self._ensure_grad()
                    _load_lib().agi_nn_add_inplace(g._cptr(), out.grad._cptr(), self._size)
            out._backward_fn = _bwd
        return out

    def item(self) -> float:
        if self._size != 1:
            raise ValueError(f"item() requires a 1-element tensor, got shape {self._shape}")
        return float(self._cptr()[0])

    def tolist(self) -> Any:
        buf = (ctypes.c_float * self._size).from_address(self._ptr)
        flat = [float(buf[i]) for i in range(self._size)]
        if not self._shape:
            return flat[0]
        def _nest(data: list[float], dims: tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return data
            stride = _prod(dims[1:])
            return [_nest(data[i * stride:(i + 1) * stride], dims[1:]) for i in range(dims[0])]
        return _nest(flat, self._shape)

    def numpy(self) -> Any:
        import numpy as np
        arr = np.ctypeslib.as_array(self._cptr(), shape=self._shape)
        return arr.copy()

    def backward(self, grad: Tensor | None = None) -> None:
        if not self.requires_grad:
            raise RuntimeError("cannot call backward() on a tensor with requires_grad=False")
        if grad is None:
            if self._size != 1:
                raise RuntimeError("grad must be specified for non-scalar tensors")
            g = self._ensure_grad()
            _load_lib().agi_nn_fill(g._cptr(), 1, 1.0)
        else:
            g = self._ensure_grad()
            _load_lib().agi_nn_add_inplace(g._cptr(), grad._cptr(), self._size)

        # Topological sort of autograd graph
        topo: list[Tensor] = []
        visited: set[int] = set()
        def _dfs(t: Tensor) -> None:
            tid = id(t)
            if tid in visited:
                return
            visited.add(tid)
            for p in t._parents:
                _dfs(p)
            topo.append(t)
        _dfs(self)
        for t in reversed(topo):
            if t._backward_fn is not None:
                t._backward_fn()

    # ---- Arithmetic operators ----
    def __add__(self, other: Tensor | float | int) -> Tensor:
        lib = _load_lib()
        if isinstance(other, (int, float)):
            req = _GRAD_ENABLED and self.requires_grad
            out = Tensor(self._shape, requires_grad=req)
            lib.agi_nn_add_scalar(self._cptr(), float(other), out._cptr(), self._size)
            if req:
                out._parents = (self,)
                def _bwd() -> None:
                    if out.grad is not None:
                        lib.agi_nn_add_inplace(self._ensure_grad()._cptr(), out.grad._cptr(), self._size)
                out._backward_fn = _bwd
            return out
        if self._shape != other._shape:
            raise ValueError(f"shape mismatch in add: {self._shape} vs {other._shape}")
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self._shape, requires_grad=req)
        lib.agi_nn_add(self._cptr(), other._cptr(), out._cptr(), self._size)
        if req:
            out._parents = (self, other)
            def _bwd() -> None:
                if out.grad is None:
                    return
                if self.requires_grad:
                    lib.agi_nn_add_inplace(self._ensure_grad()._cptr(), out.grad._cptr(), self._size)
                if other.requires_grad:
                    lib.agi_nn_add_inplace(other._ensure_grad()._cptr(), out.grad._cptr(), other._size)
            out._backward_fn = _bwd
        return out

    def __radd__(self, other: float | int) -> Tensor:
        return self.__add__(other)

    def __sub__(self, other: Tensor | float | int) -> Tensor:
        if isinstance(other, (int, float)):
            return self.__add__(-float(other))
        lib = _load_lib()
        if self._shape != other._shape:
            raise ValueError(f"shape mismatch in sub: {self._shape} vs {other._shape}")
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self._shape, requires_grad=req)
        lib.agi_nn_sub(self._cptr(), other._cptr(), out._cptr(), self._size)
        if req:
            out._parents = (self, other)
            def _bwd() -> None:
                if out.grad is None:
                    return
                if self.requires_grad:
                    lib.agi_nn_add_inplace(self._ensure_grad()._cptr(), out.grad._cptr(), self._size)
                if other.requires_grad:
                    tmp = Tensor(other._shape)
                    lib.agi_nn_mul_scalar(out.grad._cptr(), -1.0, tmp._cptr(), other._size)
                    lib.agi_nn_add_inplace(other._ensure_grad()._cptr(), tmp._cptr(), other._size)
            out._backward_fn = _bwd
        return out

    def __mul__(self, other: Tensor | float | int) -> Tensor:
        lib = _load_lib()
        if isinstance(other, (int, float)):
            s = float(other)
            req = _GRAD_ENABLED and self.requires_grad
            out = Tensor(self._shape, requires_grad=req)
            lib.agi_nn_mul_scalar(self._cptr(), s, out._cptr(), self._size)
            if req:
                out._parents = (self,)
                def _bwd() -> None:
                    if out.grad is not None:
                        tmp = Tensor(self._shape)
                        lib.agi_nn_mul_scalar(out.grad._cptr(), s, tmp._cptr(), self._size)
                        lib.agi_nn_add_inplace(self._ensure_grad()._cptr(), tmp._cptr(), self._size)
                out._backward_fn = _bwd
            return out
        if self._shape != other._shape:
            raise ValueError(f"shape mismatch in mul: {self._shape} vs {other._shape}")
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self._shape, requires_grad=req)
        lib.agi_nn_mul(self._cptr(), other._cptr(), out._cptr(), self._size)
        if req:
            out._parents = (self, other)
            def _bwd() -> None:
                if out.grad is None:
                    return
                if self.requires_grad:
                    tmp = Tensor(self._shape)
                    lib.agi_nn_mul(out.grad._cptr(), other._cptr(), tmp._cptr(), self._size)
                    lib.agi_nn_add_inplace(self._ensure_grad()._cptr(), tmp._cptr(), self._size)
                if other.requires_grad:
                    tmp = Tensor(other._shape)
                    lib.agi_nn_mul(out.grad._cptr(), self._cptr(), tmp._cptr(), other._size)
                    lib.agi_nn_add_inplace(other._ensure_grad()._cptr(), tmp._cptr(), other._size)
            out._backward_fn = _bwd
        return out

    def __rmul__(self, other: float | int) -> Tensor:
        return self.__mul__(other)

    def __matmul__(self, other: Tensor) -> Tensor:
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError(f"matmul expects 2D tensors, got {self._shape} and {other._shape}")
        M, K = self._shape
        K2, N = other._shape
        if K != K2:
            raise ValueError(f"matmul shape mismatch: {self._shape} @ {other._shape}")
        lib = _load_lib()
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor((M, N), requires_grad=req)
        lib.agi_nn_sgemm(self._cptr(), other._cptr(), out._cptr(), M, N, K, 0, 0, 1.0, 0.0)
        if req:
            out._parents = (self, other)
            def _bwd() -> None:
                if out.grad is None:
                    return
                if self.requires_grad:
                    lib.agi_nn_sgemm(out.grad._cptr(), other._cptr(), self._ensure_grad()._cptr(), M, K, N, 0, 1, 1.0, 1.0)
                if other.requires_grad:
                    lib.agi_nn_sgemm(self._cptr(), out.grad._cptr(), other._ensure_grad()._cptr(), K, N, M, 1, 0, 1.0, 1.0)
            out._backward_fn = _bwd
        return out

    def sum(self) -> Tensor:
        lib = _load_lib()
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor((1,), requires_grad=req)
        val = lib.agi_nn_sum(self._cptr(), self._size)
        lib.agi_nn_fill(out._cptr(), 1, float(val))
        if req:
            out._parents = (self,)
            def _bwd() -> None:
                if out.grad is not None:
                    gval = out.grad.item()
                    tmp = Tensor(self._shape)
                    lib.agi_nn_fill(tmp._cptr(), self._size, gval)
                    lib.agi_nn_add_inplace(self._ensure_grad()._cptr(), tmp._cptr(), self._size)
            out._backward_fn = _bwd
        return out

    def mean(self) -> Tensor:
        return self.sum() * (1.0 / max(1, self._size))

    def __repr__(self) -> str:
        return f"Tensor(shape={self._shape}, requires_grad={self.requires_grad})"


class Parameter(Tensor):
    """A Tensor marked as a learnable model parameter (requires_grad=True by default)."""

    def __init__(self, shape: tuple[int, ...], *, _ptr: int | None = None, _owner: Tensor | None = None) -> None:
        super().__init__(shape, requires_grad=True, _ptr=_ptr, _owner=_owner)


# ============================================================================
# Tensor Creation Helpers
# ============================================================================

def tensor(data: Any, *, requires_grad: bool = False) -> Tensor:
    """Create a Tensor from a Python nested list, NumPy array, or PyTorch tensor."""
    if isinstance(data, Tensor):
        t = data.clone()
        t.requires_grad = requires_grad
        return t
    if hasattr(data, "__array__") or type(data).__name__ == "ndarray":
        import numpy as np
        arr = np.ascontiguousarray(data, dtype=np.float32)
        t = Tensor(tuple(arr.shape), requires_grad=requires_grad)
        ctypes.memmove(t._ptr, arr.ctypes.data, arr.nbytes)
        return t
    # Pure Python nested list
    def _infer_shape(obj: Any) -> tuple[int, ...]:
        if isinstance(obj, (list, tuple)):
            if not obj:
                return (0,)
            return (len(obj),) + _infer_shape(obj[0])
        return ()
    def _flatten(obj: Any, acc: list[float]) -> None:
        if isinstance(obj, (list, tuple)):
            for x in obj:
                _flatten(x, acc)
        else:
            acc.append(float(obj))
    shape = _infer_shape(data)
    flat: list[float] = []
    _flatten(data, flat)
    t = Tensor(shape if shape else (1,), requires_grad=requires_grad)
    arr_c = (ctypes.c_float * len(flat))(*flat)
    ctypes.memmove(t._ptr, ctypes.addressof(arr_c), len(flat) * 4)
    return t


def zeros(*shape: int, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return Tensor(shape, requires_grad=requires_grad)


def ones(*shape: int, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    t = Tensor(shape, requires_grad=requires_grad)
    _load_lib().agi_nn_fill(t._cptr(), t._size, 1.0)
    return t


def randn(*shape: int, std: float = 1.0, requires_grad: bool = False, seed: int | None = None) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    n = _prod(shape)
    t = Tensor(shape, requires_grad=requires_grad)
    rng = random.Random(seed) if seed is not None else random
    buf = (ctypes.c_float * n)(*(rng.gauss(0.0, std) for _ in range(n)))
    ctypes.memmove(t._ptr, ctypes.addressof(buf), n * 4)
    return t


# ============================================================================
# Functional API (F)
# ============================================================================

class F:
    """Functional neural network operators backed by C++23 AVX-512 + OpenMP kernels."""

    @staticmethod
    def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        # x: [..., In], weight: [Out, In], bias: [Out]
        orig_shape = x.shape
        in_f = orig_shape[-1]
        out_f = weight.shape[0]
        M = x.numel // in_f
        lib = _load_lib()
        req = _GRAD_ENABLED and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
        out = Tensor(orig_shape[:-1] + (out_f,), requires_grad=req)
        lib.agi_nn_linear_fwd(x._cptr(), weight._cptr(), bias._cptr() if bias is not None else None, out._cptr(), M, in_f, out_f)
        if req:
            parents = [x, weight] + ([bias] if bias is not None else [])
            out._parents = tuple(parents)
            def _bwd() -> None:
                if out.grad is None:
                    return
                dx = x._ensure_grad()._cptr() if x.requires_grad else None
                dw = weight._ensure_grad()._cptr() if weight.requires_grad else None
                db = bias._ensure_grad()._cptr() if (bias is not None and bias.requires_grad) else None
                lib.agi_nn_linear_bwd(out.grad._cptr(), x._cptr(), weight._cptr(), dx, dw, db, M, in_f, out_f)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def relu(x: Tensor) -> Tensor:
        lib = _load_lib()
        req = _GRAD_ENABLED and x.requires_grad
        out = Tensor(x.shape, requires_grad=req)
        lib.agi_nn_relu_fwd(x._cptr(), out._cptr(), x.numel)
        if req:
            out._parents = (x,)
            def _bwd() -> None:
                if out.grad is not None:
                    lib.agi_nn_relu_bwd(out.grad._cptr(), x._cptr(), x._ensure_grad()._cptr(), x.numel)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def gelu(x: Tensor) -> Tensor:
        lib = _load_lib()
        req = _GRAD_ENABLED and x.requires_grad
        out = Tensor(x.shape, requires_grad=req)
        lib.agi_nn_gelu_fwd(x._cptr(), out._cptr(), x.numel)
        if req:
            out._parents = (x,)
            def _bwd() -> None:
                if out.grad is not None:
                    lib.agi_nn_gelu_bwd(out.grad._cptr(), x._cptr(), x._ensure_grad()._cptr(), x.numel)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def silu(x: Tensor) -> Tensor:
        lib = _load_lib()
        req = _GRAD_ENABLED and x.requires_grad
        out = Tensor(x.shape, requires_grad=req)
        lib.agi_nn_silu_fwd(x._cptr(), out._cptr(), x.numel)
        if req:
            out._parents = (x,)
            def _bwd() -> None:
                if out.grad is not None:
                    lib.agi_nn_silu_bwd(out.grad._cptr(), x._cptr(), x._ensure_grad()._cptr(), x.numel)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def layer_norm(x: Tensor, weight: Tensor | None = None, bias: Tensor | None = None, eps: float = 1e-5) -> Tensor:
        cols = x.shape[-1]
        rows = x.numel // cols
        lib = _load_lib()
        req = _GRAD_ENABLED and (
            x.requires_grad
            or (weight is not None and weight.requires_grad)
            or (bias is not None and bias.requires_grad)
        )
        out = Tensor(x.shape, requires_grad=req)
        mean_t = Tensor((rows,))
        rstd_t = Tensor((rows,))
        lib.agi_nn_layernorm_fwd(
            x._cptr(),
            weight._cptr() if weight is not None else None,
            bias._cptr() if bias is not None else None,
            out._cptr(), mean_t._cptr(), rstd_t._cptr(), rows, cols, float(eps),
        )
        if req:
            parents = [x] + ([weight] if weight is not None else []) + ([bias] if bias is not None else [])
            out._parents = tuple(parents)
            def _bwd() -> None:
                if out.grad is None:
                    return
                dx = x._ensure_grad()._cptr() if x.requires_grad else None
                dg = weight._ensure_grad()._cptr() if (weight is not None and weight.requires_grad) else None
                db = bias._ensure_grad()._cptr() if (bias is not None and bias.requires_grad) else None
                lib.agi_nn_layernorm_bwd(
                    out.grad._cptr(), x._cptr(),
                    weight._cptr() if weight is not None else None,
                    mean_t._cptr(), rstd_t._cptr(), dx, dg, db, rows, cols,
                )
            out._backward_fn = _bwd
        return out

    @staticmethod
    def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
        cols = x.shape[-1]
        rows = x.numel // cols
        lib = _load_lib()
        req = _GRAD_ENABLED and (x.requires_grad or (weight is not None and weight.requires_grad))
        out = Tensor(x.shape, requires_grad=req)
        rstd_t = Tensor((rows,))
        lib.agi_nn_rmsnorm_fwd(
            x._cptr(), weight._cptr() if weight is not None else None,
            out._cptr(), rstd_t._cptr(), rows, cols, float(eps),
        )
        if req:
            parents = [x] + ([weight] if weight is not None else [])
            out._parents = tuple(parents)
            def _bwd() -> None:
                if out.grad is None:
                    return
                dx = x._ensure_grad()._cptr() if x.requires_grad else None
                dg = weight._ensure_grad()._cptr() if (weight is not None and weight.requires_grad) else None
                lib.agi_nn_rmsnorm_bwd(
                    out.grad._cptr(), x._cptr(),
                    weight._cptr() if weight is not None else None,
                    rstd_t._cptr(), dx, dg, rows, cols,
                )
            out._backward_fn = _bwd
        return out

    @staticmethod
    def softmax(x: Tensor) -> Tensor:
        cols = x.shape[-1]
        rows = x.numel // cols
        out = Tensor(x.shape, requires_grad=False)
        _load_lib().agi_nn_softmax_fwd(x._cptr(), out._cptr(), rows, cols)
        return out

    @staticmethod
    def cross_entropy(logits: Tensor, targets: Sequence[int]) -> Tensor:
        # logits: [N, C], targets: [N] int64
        C = logits.shape[-1]
        N = logits.numel // C
        if len(targets) != N:
            raise ValueError(f"targets length {len(targets)} != batch size {N}")
        tgt_arr = (ctypes.c_int64 * N)(*(int(t) for t in targets))
        lib = _load_lib()
        req = _GRAD_ENABLED and logits.requires_grad
        dlogits = Tensor(logits.shape) if req else None
        loss_val = lib.agi_nn_cross_entropy_fwd_bwd(
            logits._cptr(), tgt_arr, dlogits._cptr() if dlogits is not None else None, N, C,
        )
        out = Tensor((1,), requires_grad=req)
        lib.agi_nn_fill(out._cptr(), 1, float(loss_val))
        if req and dlogits is not None:
            out._parents = (logits,)
            def _bwd() -> None:
                if out.grad is None:
                    return
                scale = out.grad.item()
                if scale == 1.0:
                    lib.agi_nn_add_inplace(logits._ensure_grad()._cptr(), dlogits._cptr(), logits.numel)
                else:
                    tmp = Tensor(logits.shape)
                    lib.agi_nn_mul_scalar(dlogits._cptr(), scale, tmp._cptr(), logits.numel)
                    lib.agi_nn_add_inplace(logits._ensure_grad()._cptr(), tmp._cptr(), logits.numel)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"mse_loss shape mismatch: {pred.shape} vs {target.shape}")
        lib = _load_lib()
        req = _GRAD_ENABLED and pred.requires_grad
        dpred = Tensor(pred.shape) if req else None
        loss_val = lib.agi_nn_mse_fwd_bwd(
            pred._cptr(), target._cptr(), dpred._cptr() if dpred is not None else None, pred.numel,
        )
        out = Tensor((1,), requires_grad=req)
        lib.agi_nn_fill(out._cptr(), 1, float(loss_val))
        if req and dpred is not None:
            out._parents = (pred,)
            def _bwd() -> None:
                if out.grad is None:
                    return
                scale = out.grad.item()
                if scale == 1.0:
                    lib.agi_nn_add_inplace(pred._ensure_grad()._cptr(), dpred._cptr(), pred.numel)
                else:
                    tmp = Tensor(pred.shape)
                    lib.agi_nn_mul_scalar(dpred._cptr(), scale, tmp._cptr(), pred.numel)
                    lib.agi_nn_add_inplace(pred._ensure_grad()._cptr(), tmp._cptr(), pred.numel)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def embedding(indices: Sequence[int], weight: Tensor, out_shape_prefix: tuple[int, ...] | None = None) -> Tensor:
        N = len(indices)
        D = weight.shape[1]
        idx_arr = (ctypes.c_int64 * N)(*(int(i) for i in indices))
        lib = _load_lib()
        req = _GRAD_ENABLED and weight.requires_grad
        out_shape = (out_shape_prefix + (D,)) if out_shape_prefix is not None else (N, D)
        out = Tensor(out_shape, requires_grad=req)
        lib.agi_nn_embedding_fwd(weight._cptr(), idx_arr, out._cptr(), N, D)
        if req:
            out._parents = (weight,)
            def _bwd() -> None:
                if out.grad is not None:
                    lib.agi_nn_embedding_bwd(out.grad._cptr(), idx_arr, weight._ensure_grad()._cptr(), N, D)
            out._backward_fn = _bwd
        return out

    @staticmethod
    def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, *, is_causal: bool = False) -> Tensor:
        # q, k, v: [BH, T, D]
        BH, T, D = q.shape
        lib = _load_lib()
        req = _GRAD_ENABLED and (q.requires_grad or k.requires_grad or v.requires_grad)
        out = Tensor((BH, T, D), requires_grad=req)
        p_buf = Tensor((BH, T, T))
        lib.agi_nn_sdpa_fwd(q._cptr(), k._cptr(), v._cptr(), out._cptr(), p_buf._cptr(), BH, T, D, 1 if is_causal else 0)
        if req:
            out._parents = (q, k, v)
            def _bwd() -> None:
                if out.grad is None:
                    return
                dq = q._ensure_grad()._cptr() if q.requires_grad else None
                dk = k._ensure_grad()._cptr() if k.requires_grad else None
                dv = v._ensure_grad()._cptr() if v.requires_grad else None
                lib.agi_nn_sdpa_bwd(
                    out.grad._cptr(), q._cptr(), k._cptr(), v._cptr(), p_buf._cptr(),
                    dq, dk, dv, BH, T, D, 1 if is_causal else 0,
                )
            out._backward_fn = _bwd
        return out


# ============================================================================
# nn.Module Hierarchy
# ============================================================================

class Module:
    """Base class for all neural network modules (PyTorch-compatible API)."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        seen: set[int] = set()
        def _collect(obj: Any) -> None:
            if isinstance(obj, Parameter):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    params.append(obj)
            elif isinstance(obj, Module):
                for v in obj.__dict__.values():
                    _collect(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _collect(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _collect(item)
        _collect(self)
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, seed: int | None = None) -> None:
        self.in_features = in_features
        self.out_features = out_features
        std = math.sqrt(2.0 / (in_features + out_features))
        w_init = randn(out_features, in_features, std=std, seed=seed)
        self.weight = Parameter((out_features, in_features))
        _load_lib().agi_nn_copy(w_init._cptr(), self.weight._cptr(), self.weight.numel)
        self.bias: Parameter | None = Parameter((out_features,)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x)


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x)


class SiLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x)


class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = Parameter((normalized_shape,))
        _load_lib().agi_nn_fill(self.weight._cptr(), normalized_shape, 1.0)
        self.bias = Parameter((normalized_shape,))

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.weight, self.bias, self.eps)


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.dim = dim
        self.eps = eps
        self.weight = Parameter((dim,))
        _load_lib().agi_nn_fill(self.weight._cptr(), dim, 1.0)

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.weight, self.eps)


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, *, seed: int | None = None) -> None:
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        w_init = randn(num_embeddings, embedding_dim, std=0.02, seed=seed)
        self.weight = Parameter((num_embeddings, embedding_dim))
        _load_lib().agi_nn_copy(w_init._cptr(), self.weight._cptr(), self.weight.numel)

    def forward(self, indices: Sequence[int], out_shape_prefix: tuple[int, ...] | None = None) -> Tensor:
        return F.embedding(indices, self.weight, out_shape_prefix=out_shape_prefix)


class TransformerBlock(Module):
    """Pre-LN Transformer block (RMSNorm + Causal Self-Attention + GELU FFN)."""

    def __init__(self, dim: int, ffn_dim: int, *, is_causal: bool = True, seed: int | None = None) -> None:
        self.dim = dim
        self.is_causal = is_causal
        s = seed if seed is not None else 42
        self.norm1 = RMSNorm(dim)
        self.wq = Linear(dim, dim, bias=False, seed=s)
        self.wk = Linear(dim, dim, bias=False, seed=s + 1)
        self.wv = Linear(dim, dim, bias=False, seed=s + 2)
        self.wo = Linear(dim, dim, bias=False, seed=s + 3)
        self.norm2 = RMSNorm(dim)
        self.w1 = Linear(dim, ffn_dim, seed=s + 4)
        self.w2 = Linear(ffn_dim, dim, seed=s + 5)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, D]
        h = self.norm1(x)
        q = self.wq(h)
        k = self.wk(h)
        v = self.wv(h)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        x = x + self.wo(attn)
        h2 = self.norm2(x)
        x = x + self.w2(F.gelu(self.w1(h2)))
        return x


# ============================================================================
# Optimizers (Fused C++23 SIMD)
# ============================================================================

class SGD:
    def __init__(self, params: Iterable[Parameter], lr: float = 1e-2, momentum: float = 0.0, weight_decay: float = 0.0) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self._vel: list[Tensor | None] = [Tensor(p.shape) if momentum != 0.0 else None for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        lib = _load_lib()
        for p, v in zip(self.params, self._vel):
            if p.grad is None:
                continue
            lib.agi_nn_sgd_step(
                p._cptr(), p.grad._cptr(), v._cptr() if v is not None else None,
                p.numel, self.lr, self.momentum, self.weight_decay,
            )


class AdamW:
    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._step = 0
        self._m = [Tensor(p.shape) for p in self.params]
        self._v = [Tensor(p.shape) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        self._step += 1
        lib = _load_lib()
        for p, m, v in zip(self.params, self._m, self._v):
            if p.grad is None:
                continue
            lib.agi_nn_adamw_step(
                p._cptr(), p.grad._cptr(), m._cptr(), v._cptr(),
                p.numel, self.lr, self.beta1, self.beta2, self.eps, self.weight_decay, self._step,
            )


# Namespace aliases matching PyTorch ergonomics
class nn:
    Module = Module
    Sequential = Sequential
    Linear = Linear
    ReLU = ReLU
    GELU = GELU
    SiLU = SiLU
    LayerNorm = LayerNorm
    RMSNorm = RMSNorm
    Embedding = Embedding
    TransformerBlock = TransformerBlock
    Parameter = Parameter


class optim:
    SGD = SGD
    AdamW = AdamW


__all__ = [
    "Tensor",
    "Parameter",
    "no_grad",
    "is_grad_enabled",
    "tensor",
    "zeros",
    "ones",
    "randn",
    "F",
    "nn",
    "optim",
    "Module",
    "Sequential",
    "Linear",
    "ReLU",
    "GELU",
    "SiLU",
    "LayerNorm",
    "RMSNorm",
    "Embedding",
    "TransformerBlock",
    "SGD",
    "AdamW",
]
