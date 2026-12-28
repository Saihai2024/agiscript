"""AGI Script 5.0 Brain 原生 C++23/OpenMP 训练与特征打包加速引擎 (agiscript.brain_train)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_LIB: ctypes.CDLL | None = None
_LOADED = False


class _CompactDaoParamsC(ctypes.Structure):
    _fields_ = [
        ("in_dim", ctypes.c_int32),
        ("hidden", ctypes.c_int32),
        ("ablate_yin", ctypes.c_int32),
        ("ablate_yang", ctypes.c_int32),
        ("ablate_proto", ctypes.c_int32),
        ("W1", ctypes.POINTER(ctypes.c_float)),
        ("b1", ctypes.POINTER(ctypes.c_float)),
        ("w_head", ctypes.POINTER(ctypes.c_float)),
        ("b_head", ctypes.POINTER(ctypes.c_float)),
        ("w_yin", ctypes.POINTER(ctypes.c_float)),
        ("b_yin", ctypes.POINTER(ctypes.c_float)),
        ("w_yang", ctypes.POINTER(ctypes.c_float)),
        ("b_yang", ctypes.POINTER(ctypes.c_float)),
    ]


def _load_native() -> ctypes.CDLL | None:
    global _LIB, _LOADED
    if os.environ.get("BRAIN_TRAIN_NATIVE") == "0":
        return None
    if _LOADED:
        return _LIB
    _LOADED = True
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = Path(__file__).resolve().parent / f"_brain_train_core{ext}"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        f32p = ctypes.POINTER(ctypes.c_float)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i64p = ctypes.POINTER(ctypes.c_int64)
        pp = ctypes.POINTER(_CompactDaoParamsC)

        lib.pack_choice_features_batch_f32.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            f32p,
            u8p,
            ctypes.c_int32,
            f32p,
        ]
        lib.pack_choice_features_batch_f32.restype = ctypes.c_int

        lib.compact_dao_forward_batch_f32.argtypes = [pp, ctypes.c_int64, f32p, f32p]
        lib.compact_dao_forward_batch_f32.restype = ctypes.c_int

        lib.compact_dao_train_step_f32.argtypes = [
            pp,
            pp,
            pp,
            ctypes.c_int64,
            ctypes.c_int32,
            f32p,
            i64p,
            f32p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.compact_dao_train_step_f32.restype = ctypes.c_float

        if hasattr(lib, "compact_dao_accum_fisher_f32"):
            lib.compact_dao_accum_fisher_f32.argtypes = [pp, pp, ctypes.c_int64, ctypes.c_int32, f32p, i64p]
            lib.compact_dao_accum_fisher_f32.restype = ctypes.c_int
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    return _load_native() is not None


def pack_choice_features_batch(
    raw_batch: np.ndarray,
    *,
    is_negated: np.ndarray | None = None,
    mode: str = "full",
) -> np.ndarray:
    """批量打包选择题相对竞争特征: 输入 (N, K, F) float32 -> 输出 (N, K, 4*F+2 或 3*F+2) float32."""
    arr = np.ascontiguousarray(raw_batch, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"raw_batch 应为 3 维 (N, K, F), 实际 {arr.shape}")
    n, k, f = arr.shape
    mode_id = 1 if mode == "compact_neg" else 0
    out_dim = (3 * f + 2) if mode_id == 1 else (4 * f + 2)
    out = np.empty((n, k, out_dim), dtype=np.float32)
    if n == 0:
        return out

    lib = _load_native()
    if lib is None:
        raise RuntimeError("_brain_train_core 原生内核未加载")

    f32p = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    if is_negated is not None:
        neg_arr = np.ascontiguousarray(is_negated, dtype=np.uint8).reshape(n)
        neg_ptr = neg_arr.ctypes.data_as(u8p)
    else:
        neg_ptr = u8p()

    rc = lib.pack_choice_features_batch_f32(
        n, k, f, arr.ctypes.data_as(f32p), neg_ptr, mode_id, out.ctypes.data_as(f32p)
    )
    if rc != 0:
        raise RuntimeError(f"pack_choice_features_batch_f32 失败: rc={rc}")
    return out


def _make_c_struct(
    arrays: dict[str, np.ndarray],
    in_dim: int,
    hidden: int,
    ablate_yin: bool,
    ablate_yang: bool,
    ablate_proto: bool,
) -> _CompactDaoParamsC:
    f32p = ctypes.POINTER(ctypes.c_float)
    return _CompactDaoParamsC(
        in_dim=in_dim,
        hidden=hidden,
        ablate_yin=int(ablate_yin),
        ablate_yang=int(ablate_yang),
        ablate_proto=int(ablate_proto),
        W1=arrays["W1"].ctypes.data_as(f32p),
        b1=arrays["b1"].ctypes.data_as(f32p),
        w_head=arrays["w_head"].ctypes.data_as(f32p),
        b_head=arrays["b_head"].ctypes.data_as(f32p),
        w_yin=arrays["w_yin"].ctypes.data_as(f32p),
        b_yin=arrays["b_yin"].ctypes.data_as(f32p),
        w_yang=arrays["w_yang"].ctypes.data_as(f32p),
        b_yang=arrays["b_yang"].ctypes.data_as(f32p),
    )


class NativeCompactDaoTrainer:
    """与 daxy_dao.brain2.cortex_dao.CompactDaoNet 逐比特同构的 C++23/OpenMP 融合训练器."""

    def __init__(
        self,
        in_dim: int,
        hidden: int = 32,
        *,
        ablate_yin: bool = False,
        ablate_yang: bool = False,
        ablate_proto: bool = False,
        seed: int = 0,
    ) -> None:
        lib = _load_native()
        if lib is None:
            raise RuntimeError("_brain_train_core 原生内核未加载")
        self._lib = lib
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.ablate_yin = bool(ablate_yin)
        self.ablate_yang = bool(ablate_yang)
        self.ablate_proto = bool(ablate_proto)
        self.step_idx = 0

        rng = np.random.default_rng(seed)
        lim1 = 1.0 / np.sqrt(max(in_dim, 1))
        lim2 = 1.0 / np.sqrt(max(hidden, 1))
        self.params = {
            "W1": np.ascontiguousarray(rng.uniform(-lim1, lim1, (hidden, in_dim)), dtype=np.float32),
            "b1": np.ascontiguousarray(rng.uniform(-lim1, lim1, (hidden,)), dtype=np.float32),
            "w_head": np.ascontiguousarray(rng.uniform(-lim2, lim2, (hidden,)), dtype=np.float32),
            "b_head": np.ascontiguousarray(rng.uniform(-lim2, lim2, (1,)), dtype=np.float32),
            "w_yin": np.zeros((hidden,), dtype=np.float32),
            "b_yin": np.zeros((1,), dtype=np.float32),
            "w_yang": np.zeros((hidden,), dtype=np.float32),
            "b_yang": np.zeros((1,), dtype=np.float32),
        }
        self.m_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._refresh_ptrs()

    def _refresh_ptrs(self) -> None:
        self._p_c = _make_c_struct(
            self.params, self.in_dim, self.hidden, self.ablate_yin, self.ablate_yang, self.ablate_proto
        )
        self._m_c = _make_c_struct(
            self.m_state, self.in_dim, self.hidden, self.ablate_yin, self.ablate_yang, self.ablate_proto
        )
        self._v_c = _make_c_struct(
            self.v_state, self.in_dim, self.hidden, self.ablate_yin, self.ablate_yang, self.ablate_proto
        )

    def load_from_torch(self, net) -> None:
        """从 PyTorch CompactDaoNet 拷贝权重 (用于精确对拍或热启动)."""
        sd = net.state_dict()
        self.params["W1"][:] = sd["fc1.weight"].detach().cpu().numpy().astype(np.float32)
        self.params["b1"][:] = sd["fc1.bias"].detach().cpu().numpy().astype(np.float32)
        self.params["w_head"][:] = sd["head.weight"].detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.params["b_head"][:] = sd["head.bias"].detach().cpu().numpy().reshape(1).astype(np.float32)
        self.params["w_yin"][:] = sd["yin.weight"].detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.params["b_yin"][:] = sd["yin.bias"].detach().cpu().numpy().reshape(1).astype(np.float32)
        self.params["w_yang"][:] = sd["yang.weight"].detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.params["b_yang"][:] = sd["yang.bias"].detach().cpu().numpy().reshape(1).astype(np.float32)
        for k in self.m_state:
            self.m_state[k].fill(0.0)
            self.v_state[k].fill(0.0)
        self.step_idx = 0

    def export_to_torch(self, net) -> None:
        """将训练好的原生权重写回 PyTorch CompactDaoNet."""
        import torch

        with torch.no_grad():
            net.fc1.weight.copy_(torch.from_numpy(self.params["W1"]))
            net.fc1.bias.copy_(torch.from_numpy(self.params["b1"]))
            net.head.weight.copy_(torch.from_numpy(self.params["w_head"].reshape(1, -1)))
            net.head.bias.copy_(torch.from_numpy(self.params["b_head"]))
            net.yin.weight.copy_(torch.from_numpy(self.params["w_yin"].reshape(1, -1)))
            net.yin.bias.copy_(torch.from_numpy(self.params["b_yin"]))
            net.yang.weight.copy_(torch.from_numpy(self.params["w_yang"].reshape(1, -1)))
            net.yang.bias.copy_(torch.from_numpy(self.params["b_yang"]))

    def forward(self, x: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.in_dim:
            raise ValueError(f"x 形状应为 (N, {self.in_dim}), 实际 {arr.shape}")
        out = np.empty((arr.shape[0],), dtype=np.float32)
        f32p = ctypes.POINTER(ctypes.c_float)
        rc = self._lib.compact_dao_forward_batch_f32(
            ctypes.byref(self._p_c), arr.shape[0], arr.ctypes.data_as(f32p), out.ctypes.data_as(f32p)
        )
        if rc != 0:
            raise RuntimeError(f"compact_dao_forward_batch_f32 失败: rc={rc}")
        return out

    def train_step(
        self,
        x_batch: np.ndarray,
        y_batch: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        lr: float = 3e-3,
        weight_decay: float = 0.12,
        max_grad_norm: float = 2.0,
        dropout: float = 0.0,
        rng_seed: int | None = None,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> float:
        """执行单步融合 Forward + CrossEntropy(含权重/Dropout) + Backward + GradClip + AdamW."""
        arr = np.ascontiguousarray(x_batch, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != self.in_dim:
            raise ValueError(f"x_batch 形状应为 (B, K, {self.in_dim}), 实际 {arr.shape}")
        b, k, _ = arr.shape
        yb = np.ascontiguousarray(y_batch, dtype=np.int64).reshape(b)
        self.step_idx += 1
        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        if sample_weights is not None:
            wb = np.ascontiguousarray(sample_weights, dtype=np.float32).reshape(b)
            w_ptr = wb.ctypes.data_as(f32p)
        else:
            w_ptr = f32p()
        seed_u64 = int(self.step_idx * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF) if rng_seed is None else (int(rng_seed) & 0xFFFFFFFFFFFFFFFF)
        return float(
            self._lib.compact_dao_train_step_f32(
                ctypes.byref(self._p_c),
                ctypes.byref(self._m_c),
                ctypes.byref(self._v_c),
                b,
                k,
                arr.ctypes.data_as(f32p),
                yb.ctypes.data_as(i64p),
                w_ptr,
                self.step_idx,
                float(lr),
                float(weight_decay),
                float(max_grad_norm),
                float(dropout),
                seed_u64,
                float(beta1),
                float(beta2),
                float(eps),
            )
        )

    def compute_fisher_from_groups(self, groups: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
        """使用 C++23/OpenMP 原生内核批量计算对角 EWC Fisher 信息矩阵."""
        fisher = {k: np.zeros_like(v) for k, v in self.params.items()}
        f_c = _make_c_struct(
            fisher, self.in_dim, self.hidden, self.ablate_yin, self.ablate_yang, self.ablate_proto
        )
        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        n_batches = 0
        for k_opt, (xg, yg) in groups.items():
            xg_c = np.ascontiguousarray(xg, dtype=np.float32)
            yg_c = np.ascontiguousarray(yg, dtype=np.int64)
            b_tot = len(yg_c)
            for st in range(0, b_tot, 128):
                xb = np.ascontiguousarray(xg_c[st : st + 128], dtype=np.float32)
                yb = np.ascontiguousarray(yg_c[st : st + 128], dtype=np.int64)
                bs = len(yb)
                rc = self._lib.compact_dao_accum_fisher_f32(
                    ctypes.byref(self._p_c),
                    ctypes.byref(f_c),
                    bs,
                    int(k_opt),
                    xb.ctypes.data_as(f32p),
                    yb.ctypes.data_as(i64p),
                )
                if rc != 0:
                    raise RuntimeError(f"compact_dao_accum_fisher_f32 失败: rc={rc}")
                n_batches += 1
        if n_batches > 0:
            inv = 1.0 / float(n_batches)
            for k in fisher:
                fisher[k] *= inv
        return fisher
