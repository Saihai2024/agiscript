"""Brain 1.0 decision core & native SIMD vector/tensor primitives in AGI Script.

    import agiscript.brain1 as b1
    core = b1.load("tiny")                 # tier name (latest real bundle) or a bundle directory
    out = core.forward([feat, ...])        # trajectory_extractor feature dicts -> probs / fail risk
    d = core.decide(messages, cwd=".")     # Anthropic-style messages -> {action, conf, abstain, ...}
    scores, idx = b1.cosine_topk(q, docs, k=8)  # C++23/OpenMP SIMD exact cosine Top-K
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_DEFAULT_SRC = Path.home() / "daxy-code" / "packages" / "daxy-dao" / "src"
_FP = C.POINTER(C.c_float)
_IP = C.POINTER(C.c_int32)
_CORE_LIB: C.CDLL | None = None
_CORE_TRIED = False


def _load_core_so() -> C.CDLL | None:
    global _CORE_LIB, _CORE_TRIED
    if _CORE_TRIED:
        return _CORE_LIB
    _CORE_TRIED = True
    so_path = Path(__file__).resolve().parent / "_brain1_core.so"
    if not so_path.is_file():
        return None
    try:
        lib = C.CDLL(str(so_path))
        lib.agi_l2_normalize_f32.restype = C.c_int
        lib.agi_l2_normalize_f32.argtypes = [_FP, C.c_int, C.c_int, C.c_float, C.c_int]
        lib.agi_sgemm_nt_f32.restype = C.c_int
        lib.agi_sgemm_nt_f32.argtypes = [_FP, _FP, _FP, C.c_int, C.c_int, C.c_int, C.c_int]
        lib.agi_cosine_topk_f32.restype = C.c_int
        lib.agi_cosine_topk_f32.argtypes = [
            _FP,
            C.c_int,
            _FP,
            C.c_int,
            C.c_int,
            C.c_int,
            _FP,
            _IP,
            C.c_int,
            C.c_int,
        ]
        _CORE_LIB = lib
    except (OSError, AttributeError):
        _CORE_LIB = None
    return _CORE_LIB


def l2_normalize(x: np.ndarray, eps: float = 1e-12, n_threads: int = 0) -> np.ndarray:
    """Return L2-normalized float32 matrix (n, d) or 1D vector (d,) using C++23 SIMD kernel."""
    arr = np.asarray(x, dtype=np.float32)
    was_1d = arr.ndim == 1
    mat = np.ascontiguousarray(arr.reshape(1, -1) if was_1d else arr, dtype=np.float32).copy()
    n, d = mat.shape
    lib = _load_core_so()
    if lib is not None and n > 0 and d > 0:
        lib.agi_l2_normalize_f32(mat.ctypes.data_as(_FP), int(n), int(d), float(eps), int(n_threads))
    else:
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), eps)
        mat /= norms
    return mat[0] if was_1d else mat


def sgemm_nt(a: np.ndarray, b: np.ndarray, n_threads: int = 0) -> np.ndarray:
    """Compute C = A @ B.T for float32 matrices A(M, K) and B(N, K) using register-tiled SIMD kernel."""
    ma = np.ascontiguousarray(a, dtype=np.float32)
    mb = np.ascontiguousarray(b, dtype=np.float32)
    if ma.ndim != 2 or mb.ndim != 2 or ma.shape[1] != mb.shape[1]:
        raise ValueError(f"sgemm_nt expects 2D arrays (M, K) and (N, K), got {ma.shape} and {mb.shape}")
    m, k = ma.shape
    n = mb.shape[0]
    out = np.empty((m, n), dtype=np.float32)
    lib = _load_core_so()
    if lib is not None and m > 0 and n > 0 and k > 0:
        lib.agi_sgemm_nt_f32(
            ma.ctypes.data_as(_FP),
            mb.ctypes.data_as(_FP),
            out.ctypes.data_as(_FP),
            int(m),
            int(n),
            int(k),
            int(n_threads),
        )
    else:
        np.matmul(ma, mb.T, out=out)
    return out


def cosine_topk(
    queries: np.ndarray,
    corpus: np.ndarray,
    k: int = 8,
    normalized: bool = False,
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Top-K cosine similarities and indices between queries and corpus."""
    q_arr = np.asarray(queries, dtype=np.float32)
    single_q = q_arr.ndim == 1
    q_mat = np.ascontiguousarray(q_arr.reshape(1, -1) if single_q else q_arr, dtype=np.float32)
    c_mat = np.ascontiguousarray(corpus, dtype=np.float32)
    if q_mat.ndim != 2 or c_mat.ndim != 2 or q_mat.shape[1] != c_mat.shape[1]:
        raise ValueError(f"cosine_topk dimension mismatch: queries={q_mat.shape}, corpus={c_mat.shape}")
    n_q, d = q_mat.shape
    n_c = c_mat.shape[0]
    k_eff = min(max(int(k), 1), n_c)
    scores = np.empty((n_q, k_eff), dtype=np.float32)
    indices = np.empty((n_q, k_eff), dtype=np.int32)
    lib = _load_core_so()
    if lib is not None and n_q > 0 and n_c > 0 and d > 0:
        lib.agi_cosine_topk_f32(
            q_mat.ctypes.data_as(_FP),
            int(n_q),
            c_mat.ctypes.data_as(_FP),
            int(n_c),
            int(d),
            int(k_eff),
            scores.ctypes.data_as(_FP),
            indices.ctypes.data_as(_IP),
            1 if normalized else 0,
            int(n_threads),
        )
    else:
        qn = q_mat if normalized else l2_normalize(q_mat)
        cn = c_mat if normalized else l2_normalize(c_mat)
        sims = qn @ cn.T
        order = np.argsort(-sims, axis=1)[:, :k_eff]
        indices[:] = order.astype(np.int32)
        scores[:] = np.take_along_axis(sims, order, axis=1)
    if single_q:
        return scores[0], indices[0]
    return scores, indices


def _dao():
    src = os.environ.get("DAXY_DAO_SRC") or str(_DEFAULT_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    from daxy_dao.brain1 import native, real_core, real_runtime, trajectory_extractor

    return native, real_core, real_runtime, trajectory_extractor


def native_enabled() -> bool:
    return _dao()[0].enabled()


class Brain1Core:
    def __init__(self, core: Any, abstain: dict[str, Any]) -> None:
        self.core, self.abstain = core, abstain

    @property
    def vocab(self) -> list[str]:
        return self.core.vocab

    @property
    def bundle_id(self) -> str:
        return self.core.manifest["bundleId"]

    def forward(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        _, rc, _, te = _dao()
        batch = rc.encode_features(features, self.core.vocab, te.MAX_TOKENS)
        out = rc.policy_forward(self.core.weights, self.core.spec, batch, self.core.temperature)
        return {"action_probs": out["action_probs"], "fail_risk": out["fail_risk"]}

    def decide(self, messages: list[dict[str, Any]], cwd: str | None = None) -> dict[str, Any] | None:
        _, _, rt, te = _dao()
        f = te.features_from_api_messages(messages)
        if f is None:
            return None
        out = self.forward([f])
        return rt.decide(
            out["action_probs"][0],
            out["fail_risk"][0],
            self.core,
            self.abstain,
            rt.current_episode(messages),
            cwd or os.getcwd(),
        )


def load(tier_or_dir: str | os.PathLike[str]) -> Brain1Core:
    _, rc, rt, _ = _dao()
    p = Path(tier_or_dir)
    if p.is_dir():
        core = rc.load_core(p)
        return Brain1Core(core, core.manifest.get("abstain") or rt._calibration_abstain(core))
    got = rt.RealCoreRuntime().load(str(tier_or_dir))
    if got is None:
        raise FileNotFoundError(f"no Brain1 bundle for tier {tier_or_dir!r}")
    return Brain1Core(*got)


__all__ = ["Brain1Core", "cosine_topk", "l2_normalize", "load", "native_enabled", "sgemm_nt"]
