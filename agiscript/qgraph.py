"""
AGI Script 5.0 图量子引擎 (agiscript.qgraph)
============================================
将传统的一维/序列比特模拟升级为基于图拓扑结构(Graph Topology)的图量子算法:
1. GraphState: 基于位压缩邻接表与局部补图变换 (Local Complementation) 的图量子态引擎,
   在 CPU 上以 O(d^2) 位并行运算精确模拟数千节点任意连接图的纠缠演化、稳定子与测量(MBQC)。
2. contract_ising_graph: 基于 Min-Fill 最小填充度树宽消元序的任意图张量网络精确缩并引擎,
   把原本需要 2^n 次传统比特枚举的图配分函数/振幅求和一步缩并到位。
3. qaoa_maxcut_expect: 利用量子算符在图上的局域光锥(Light-Cone Subgraph)缩并,
   无需构造 2^n 态矢量即可在毫秒级精确求得数万节点大图上的 p=1 QAOA Max-Cut 能量期望。
"""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_QGRAPH_LIB: ctypes.CDLL | None = None
_QGRAPH_LOADED = False


def _load_native_qgraph() -> ctypes.CDLL | None:
    global _QGRAPH_LIB, _QGRAPH_LOADED
    if os.environ.get("QGRAPH_NATIVE") == "0":
        return None
    if _QGRAPH_LOADED:
        return _QGRAPH_LIB
    _QGRAPH_LOADED = True
    ext = ".dll" if os.name == "nt" else ".so"
    so_path = Path(__file__).resolve().parent / f"_qgraph_core{ext}"
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.qaoa_maxcut_csr_f64
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
        ]
        fn.restype = ctypes.c_double
        if hasattr(lib, "qaoa_maxcut_edges_f64"):
            fn2 = lib.qaoa_maxcut_edges_f64
            fn2.argtypes = [
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
                ctypes.c_double,
            ]
            fn2.restype = ctypes.c_double
        if hasattr(lib, "contract_ising_f64"):
            fn3 = lib.contract_ising_f64
            fn3.argtypes = [
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
            ]
            fn3.restype = ctypes.c_int
        if hasattr(lib, "contract_ising_batch_fields_f64"):
            fn_ib = lib.contract_ising_batch_fields_f64
            fn_ib.argtypes = [
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
            ]
            fn_ib.restype = ctypes.c_int
        if hasattr(lib, "qaoa_maxcut_batch_edges_f64"):
            fn_qb = lib.qaoa_maxcut_batch_edges_f64
            fn_qb.argtypes = [
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            fn_qb.restype = ctypes.c_int
        if hasattr(lib, "graph_state_cz_batch"):
            lib.graph_state_cz_batch.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ]
            lib.graph_state_cz_batch.restype = ctypes.c_int
            lib.graph_state_local_complement.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32,
            ]
            lib.graph_state_local_complement.restype = None
            lib.graph_state_measure_z.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32, ctypes.c_int32,
            ]
            lib.graph_state_measure_z.restype = None
            lib.graph_state_edge_count.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.graph_state_edge_count.restype = ctypes.c_int64
        _QGRAPH_LIB = lib
    except OSError:
        _QGRAPH_LIB = None
    return _QGRAPH_LIB


def is_native_available() -> bool:
    return _load_native_qgraph() is not None


class GraphState:
    r"""
    n 节点图量子态 |G> = (∏_{(u,v)∈E} CZ_{uv}) |+>^{\otimes n}, 配合每个顶点的局部 Z 相位翻转标记。
    对应稳定子生成元: K_v = (-1)^{sign_v} X_v ∏_{u∈N(v)} Z_u。
    使用 Python 大整数作为位压缩邻接表, 支持数千节点图的 O(1) 边翻转与快速局部补图。
    """

    def __init__(self, n: int, edges: Iterable[tuple[int, int]] = ()) -> None:
        if n <= 0:
            raise ValueError("节点数必须为正整数")
        self.n = n
        native = _load_native_qgraph() if n >= 256 else None
        self._native = native if (native is not None and hasattr(native, "graph_state_cz_batch")) else None
        if self._native is not None:
            self._words = (n + 63) // 64
            self._bits = np.zeros((n, self._words), dtype=np.uint64)
            self._signs_bits = np.zeros(self._words, dtype=np.uint64)
            self._u64p = ctypes.POINTER(ctypes.c_uint64)
            self._i32p = ctypes.POINTER(ctypes.c_int32)
            if isinstance(edges, np.ndarray) and edges.ndim == 2 and edges.shape[1] >= 2:
                m = edges.shape[0]
                eu = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
                ev = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
            else:
                edge_list = edges if isinstance(edges, Sequence) else list(edges)
                m = len(edge_list)
                eu = np.fromiter((e[0] for e in edge_list), dtype=np.int32, count=m) if m else np.empty(0, dtype=np.int32)
                ev = np.fromiter((e[1] for e in edge_list), dtype=np.int32, count=m) if m else np.empty(0, dtype=np.int32)
            if m > 0:
                rc = self._native.graph_state_cz_batch(
                    n, self._words, self._bits.ctypes.data_as(self._u64p),
                    m, eu.ctypes.data_as(self._i32p), ev.ctypes.data_as(self._i32p),
                )
                if rc != 0:
                    raise ValueError("CZ 边包含非法节点编号或自环")
        else:
            self._words = 0
            self._bits = None
            self._signs_bits = None
            self.adj: list[int] = [0] * n
            self.signs: int = 0
            for u, v in edges:
                self.cz(u, v)

    def _check(self, u: int) -> None:
        if not (0 <= u < self.n):
            raise ValueError(f"非法节点编号 {u}")

    def copy(self) -> GraphState:
        g = GraphState(self.n)
        if self._native is not None and g._native is not None:
            g._bits = self._bits.copy()
            g._signs_bits = self._signs_bits.copy()
        else:
            g.adj = list(self.adj)
            g.signs = self.signs
        return g

    def has_edge(self, u: int, v: int) -> bool:
        self._check(u)
        self._check(v)
        if self._native is not None:
            return bool((int(self._bits[u, v >> 6]) >> (v & 63)) & 1)
        return bool((self.adj[u] >> v) & 1)

    def degree(self, u: int) -> int:
        self._check(u)
        if self._native is not None:
            return sum(int(w).bit_count() for w in self._bits[u])
        return self.adj[u].bit_count()

    @property
    def edge_count(self) -> int:
        if self._native is not None:
            return int(self._native.graph_state_edge_count(self.n, self._words, self._bits.ctypes.data_as(self._u64p)))
        return sum(row.bit_count() for row in self.adj) // 2

    def neighbors(self, u: int) -> list[int]:
        self._check(u)
        if self._native is not None:
            out: list[int] = []
            row = self._bits[u]
            for wi in range(self._words):
                mask = int(row[wi])
                base = wi << 6
                while mask:
                    lsb = mask & -mask
                    out.append(base + lsb.bit_length() - 1)
                    mask ^= lsb
            return out
        mask = self.adj[u]
        out = []
        while mask:
            lsb = mask & -mask
            out.append(lsb.bit_length() - 1)
            mask ^= lsb
        return out

    def cz(self, u: int, v: int) -> GraphState:
        """在节点 u, v 之间施加受控相位门 CZ (等价于翻转图边 (u, v))。"""
        u = int(u)
        v = int(v)
        self._check(u)
        self._check(v)
        if u == v:
            raise ValueError("CZ 需要两个不同节点")
        if self._native is not None:
            self._bits[u, v >> 6] ^= np.uint64(1 << (v & 63))
            self._bits[v, u >> 6] ^= np.uint64(1 << (u & 63))
            return self
        self.adj[u] ^= 1 << v
        self.adj[v] ^= 1 << u
        return self

    def z(self, u: int) -> GraphState:
        """在节点 u 施加 Pauli-Z, 翻转稳定子生成元 K_u 的符号。"""
        u = int(u)
        self._check(u)
        if self._native is not None:
            self._signs_bits[u >> 6] ^= np.uint64(1 << (u & 63))
            return self
        self.signs ^= 1 << u
        return self

    def x(self, u: int) -> GraphState:
        """在节点 u 施加 Pauli-X: X_u |G> = (-1)^{sign_u} (∏_{w∈N(u)} Z_w) |G> (忽略全局相位更新局部符号)。"""
        self._check(u)
        if self._native is not None:
            np.bitwise_xor(self._signs_bits, self._bits[u], out=self._signs_bits)
            return self
        self.signs ^= self.adj[u]
        return self

    def local_complement(self, v: int) -> GraphState:
        """
        对顶点 v 执行局部补图变换 τ_v(G): 翻转邻域 N(v) 内部的所有边。
        在图量子计算中对应局部 Clifford 操作 √(-iX_v) ⊗ ∏_{u∈N(v)} √(iZ_u) 的拓扑变换。
        """
        self._check(v)
        if self._native is not None:
            self._native.graph_state_local_complement(self.n, self._words, self._bits.ctypes.data_as(self._u64p), v)
            return self
        nb_mask = self.adj[v]
        cur = nb_mask
        while cur:
            lsb = cur & -cur
            u = lsb.bit_length() - 1
            self.adj[u] ^= nb_mask ^ lsb
            cur ^= lsb
        return self

    def measure_z(self, v: int, outcome: int | None = None, seed: int | None = None) -> tuple[int, GraphState]:
        """
        在计算基 Z 上测量节点 v (MBQC 图量子测量规则):
        - 断开 v 与所有邻居的边(投影到 |outcome>_v 后其余节点仍为纯图态);
        - 若测量结果为 1, 对原邻域 N(v) 全部施加 Z 门。
        注: 被测节点 v 随后处于 |0> 或 |1>, 不再属于 |+> 图态基底, 其孤立稳定子不再表示 X_v。
        """
        self._check(v)
        if outcome is None:
            rng = np.random.default_rng(seed)
            outcome = int(rng.integers(0, 2))
        elif outcome not in (0, 1):
            raise ValueError("outcome 必须是 0 或 1")
        if self._native is not None:
            self._native.graph_state_measure_z(
                self.n, self._words, self._bits.ctypes.data_as(self._u64p),
                self._signs_bits.ctypes.data_as(self._u64p), v, outcome,
            )
            return outcome, self
        nb = self.adj[v]
        cur = nb
        while cur:
            lsb = cur & -cur
            u = lsb.bit_length() - 1
            self.adj[u] &= ~(1 << v)
            cur ^= lsb
        self.adj[v] = 0

        if outcome == 1:
            self.signs ^= nb
        self.signs &= ~(1 << v)
        return outcome, self

    def _row_int(self, u: int) -> int:
        if self._native is None:
            return self.adj[u]
        return int.from_bytes(self._bits[u].tobytes(), "little")

    def _signs_int(self) -> int:
        if self._native is None:
            return self.signs
        return int.from_bytes(self._signs_bits.tobytes(), "little")

    def stabilizer_operator(self, subset: Iterable[int]) -> tuple[int, int, int]:
        """
        对子集 A ⊆ V 构造稳定子群元素 S_A = ∏_{v∈A} K_v, 化为标准张量积形式:
            S_A = phase * ⊗_{u=0}^{n-1} P_u
        其中在每个节点 u 上:
          - x_bit=1, z_bit=0 -> X
          - x_bit=0, z_bit=1 -> Z
          - x_bit=1, z_bit=1 -> Y  (注意 X Z = -i Y, 每出现一个 Y 产生额外因子 -i)
        返回 (phase, x_mask, z_mask), 其中 phase ∈ {+1, -1} (因为 A 内部边成对出现, (-i)^{2|E(A)|} = (-1)^{|E(A)|} 恒为实数 ±1!)。
        对该算符, 图态 |G> 满足 <G| (⊗ P_u) |G> = phase。
        """
        a_mask = 0
        for v in subset:
            self._check(v)
            a_mask ^= 1 << v

        z_mask = 0
        internal_edges = 0
        cur = a_mask
        while cur:
            lsb = cur & -cur
            u = lsb.bit_length() - 1
            cur ^= lsb
            row_u = self._row_int(u)
            z_mask ^= row_u
            internal_edges += (row_u & cur).bit_count()

        # 推导: ∏_{v∈A} ((-1)^{s_v} X_v ∏_{w∈N(v)} Z_w)
        # 1) 将所有 X_v (v∈A) 移到全部 Z 算符左侧: 每对相邻顶点 u<v ∈ A 交换一次 X 与 Z, 贡献 (-1)^{|E(A)|};
        # 2) 在每个 u ∈ A 且 z_u=1 的节点上合并 X_u Z_u = -i Y_u: 共 n_Y = |A ∩ Z| 个节点(必为偶数), 贡献 (-i)^{n_Y} = (-1)^{n_Y // 2}。
        y_count = (a_mask & z_mask).bit_count()
        sign_parity = ((self._signs_int() & a_mask).bit_count() + internal_edges + (y_count // 2)) & 1
        phase = -1 if sign_parity else 1
        return phase, a_mask, z_mask

    def to_statevector(self) -> np.ndarray:
        """小规模精确对拍用 (n <= 16): 生成完整的 2^n 精确量子态矢量。"""
        if self.n > 16:
            raise ValueError("to_statevector 仅用于 n <= 16 的精确对拍")
        dim = 1 << self.n
        idx = np.arange(dim, dtype=np.int64)
        phase_parity = np.zeros(dim, dtype=np.int8)
        for u in range(self.n):
            bu = ((idx >> (self.n - 1 - u)) & 1).astype(np.int8)
            if (self.signs >> u) & 1:
                phase_parity ^= bu
            for v in self.neighbors(u):
                if u < v:
                    bv = ((idx >> (self.n - 1 - v)) & 1).astype(np.int8)
                    phase_parity ^= bu & bv
        amp = np.where(phase_parity == 1, -1.0, 1.0) / math.sqrt(dim)
        return amp.astype(np.complex128)


@dataclass
class GraphContractionResult:
    value: float
    log_value: float
    treewidth_est: int
    num_nodes: int
    num_edges: int


def _min_fill_order(n: int, edges: Sequence[tuple[int, int]]) -> tuple[list[int], int]:
    """Min-Fill 最小填充度启发式求图消元序与诱导树宽上界。"""
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    remaining = set(range(n))
    order: list[int] = []
    width = 0
    while remaining:
        best_v = -1
        best_score = (10**18, 10**18)
        for v in remaining:
            nb = list(adj[v])
            deg = len(nb)
            fill = 0
            for i in range(deg):
                ui = nb[i]
                for j in range(i + 1, deg):
                    if nb[j] not in adj[ui]:
                        fill += 1
            score = (fill, deg)
            if score < best_score:
                best_score = score
                best_v = v
        nb = list(adj[best_v])
        width = max(width, len(nb))
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                adj[nb[i]].add(nb[j])
                adj[nb[j]].add(nb[i])
        for u in nb:
            adj[u].discard(best_v)
        adj[best_v].clear()
        remaining.remove(best_v)
        order.append(best_v)
    return order, width


def contract_ising_graph(
    n: int,
    couplings: Sequence[tuple[int, int, float]],
    fields: Sequence[float] | None = None,
    *,
    beta: float = 1.0,
) -> GraphContractionResult:
    """
    通过图张量网络缩并精确计算任意图的 Ising 配分函数:
        Z(β) = ∑_{s ∈ {-1, +1}^n} exp(β ∑_{(u,v)} J_{uv} s_u s_v + β ∑_v h_v s_v)
    自动维护每步张量的对数缩放因子 log_scale, 彻底避免 n=100+ 大图配分函数指数上溢 (inf),
    对树、梯子图、网格图、稀疏低树宽图可在毫秒级一步精确求出 Z 与 ln(Z)。
    """
    if n <= 0:
        raise ValueError("节点数必须为正整数")
    hs = None if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
    if hs is not None and len(hs) != n:
        raise ValueError("fields 长度必须等于节点数 n")

    native = _load_native_qgraph()
    if native is not None and hasattr(native, "contract_ising_f64"):
        m = len(couplings)
        if m > 0:
            edge_u = np.fromiter((c[0] for c in couplings), dtype=np.int32, count=m)
            edge_v = np.fromiter((c[1] for c in couplings), dtype=np.int32, count=m)
            edge_j = np.fromiter((float(c[2]) for c in couplings), dtype=np.float64, count=m)
            u_ptr = edge_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            v_ptr = edge_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            j_ptr = edge_j.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            non_self = int(np.count_nonzero(edge_u != edge_v))
        else:
            u_ptr = ctypes.POINTER(ctypes.c_int32)()
            v_ptr = ctypes.POINTER(ctypes.c_int32)()
            j_ptr = ctypes.POINTER(ctypes.c_double)()
            non_self = 0
        h_ptr = hs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if hs is not None else ctypes.POINTER(ctypes.c_double)()
        out_log = ctypes.c_double(0.0)
        out_tw = ctypes.c_int32(0)
        rc = native.contract_ising_f64(
            n, m, u_ptr, v_ptr, j_ptr, h_ptr, float(beta), ctypes.byref(out_log), ctypes.byref(out_tw)
        )
        if rc == -1:
            raise ValueError("非法边端点或参数")
        if rc == -2:
            raise ValueError("图诱导树宽过高 (>22), 精确张量缩并内存将超限")
        log_val = float(out_log.value)
        val = math.exp(log_val) if log_val < 709.0 else float("inf")
        return GraphContractionResult(
            value=val,
            log_value=log_val,
            treewidth_est=int(out_tw.value),
            num_nodes=n,
            num_edges=non_self,
        )

    if hs is None:
        hs = np.zeros(n, dtype=np.float64)

    log_scale = 0.0
    factors: list[tuple[tuple[int, ...], np.ndarray]] = []
    for v in range(n):
        x = float(beta * hs[v])
        ax = abs(x)
        log_scale += ax
        small = math.exp(-2.0 * ax)
        vec = np.array([1.0, small] if x >= 0.0 else [small, 1.0], dtype=np.float64)
        factors.append(((v,), vec))

    edge_pairs: list[tuple[int, int]] = []
    for u, v, j_uv in couplings:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"非法边端点 ({u}, {v})")
        if u == v:
            log_scale += beta * j_uv
            continue
        edge_pairs.append((u, v))
        x = float(beta * j_uv)
        ax = abs(x)
        log_scale += ax
        small = math.exp(-2.0 * ax)
        diag, off = (1.0, small) if x >= 0.0 else (small, 1.0)
        mat = np.array([[diag, off], [off, diag]], dtype=np.float64)
        factors.append(((u, v), mat))

    order, tw = _min_fill_order(n, edge_pairs)
    if tw > 26:
        raise ValueError(f"图诱导树宽过高 ({tw}), 精确张量缩并内存将超限")

    for v in order:
        involved = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        if not involved:
            continue
        union_vars = sorted({u for vars_, _ in involved for u in vars_})
        if len(union_vars) > len(_LETTERS):
            raise ValueError("局部团变量数超出 einsum 索引上限")
        var_to_ch = {u: _LETTERS[i] for i, u in enumerate(union_vars)}
        out_vars = tuple(u for u in union_vars if u != v)
        lhs = ",".join("".join(var_to_ch[u] for u in vars_) for vars_, _ in involved)
        rhs = "".join(var_to_ch[u] for u in out_vars)
        new_tensor = np.einsum(f"{lhs}->{rhs}", *(arr for _, arr in involved), optimize=True)
        m = float(np.max(np.abs(new_tensor)))
        if m > 0.0:
            log_scale += math.log(m)
            new_tensor = new_tensor / m
        factors.append((out_vars, new_tensor))

    mantissa = 1.0
    for vars_, arr in factors:
        assert not vars_
        mantissa *= float(arr)
    log_val = log_scale + math.log(mantissa) if mantissa > 0 else float("-inf")
    val = math.exp(log_val) if log_val < 709.0 else float("inf")
    return GraphContractionResult(
        value=val,
        log_value=log_val,
        treewidth_est=tw,
        num_nodes=n,
        num_edges=len(edge_pairs),
    )


def qaoa_maxcut_expect(
    n: int,
    edges: Sequence[tuple[int, int] | tuple[int, int, float]],
    gamma: float,
    beta: float,
) -> float:
    r"""
    计算任意带权无向图 G=(V,E) 上 p=1 层 QAOA 图量子线路的精确 Max-Cut 目标期望值:
        C = ∑_{(u,v)∈E} (w_{uv} / 2) * (I - Z_u Z_v)
        |ψ(γ,β)> = exp(-i β ∑_j X_j) exp(-i γ C) |+>^{\otimes n}
    利用图量子算符的局域光锥 (Light-Cone Subgraph) 缩并定理, 将 2^n 维量子态期望解析约化为
    每条边邻域与共同三角形的精确缩并, 可在毫秒级精确评估数万节点大图。
    """
    if n <= 0:
        raise ValueError("节点数必须为正整数")
    if len(edges) == 0:
        return 0.0

    native = _load_native_qgraph() if len(edges) >= 128 else None
    if native is not None and hasattr(native, "qaoa_maxcut_edges_f64"):
        m = len(edges)
        if isinstance(edges, np.ndarray) and edges.ndim == 2 and edges.shape[1] in (2, 3):
            raw_u = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
            raw_v = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
            raw_w = np.ascontiguousarray(edges[:, 2], dtype=np.float64) if edges.shape[1] == 3 else np.ones(m, dtype=np.float64)
        else:
            raw_u = np.fromiter((e[0] for e in edges), dtype=np.int32, count=m)
            raw_v = np.fromiter((e[1] for e in edges), dtype=np.int32, count=m)
            raw_w = np.fromiter((1.0 if len(e) == 2 else float(e[2]) for e in edges), dtype=np.float64, count=m)
        if (raw_u.min() < 0 or raw_u.max() >= n or raw_v.min() < 0 or raw_v.max() >= n):
            raise ValueError("非法边端点")
        i32p = ctypes.POINTER(ctypes.c_int32)
        f64p = ctypes.POINTER(ctypes.c_double)
        return float(
            native.qaoa_maxcut_edges_f64(
                n,
                m,
                raw_u.ctypes.data_as(i32p),
                raw_v.ctypes.data_as(i32p),
                raw_w.ctypes.data_as(f64p),
                float(gamma),
                float(beta),
            )
        )

    adj: list[dict[int, float]] = [{} for _ in range(n)]
    for e in edges:
        u, v, w = (e[0], e[1], 1.0) if len(e) == 2 else (e[0], e[1], float(e[2]))
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"非法边端点 ({u}, {v})")
        if u == v:
            continue
        adj[u][v] = adj[u].get(v, 0.0) + w
        adj[v][u] = adj[v].get(u, 0.0) + w

    norm_edges: list[tuple[int, int, float]] = []
    for u in range(n):
        for v, w in adj[u].items():
            if u < v:
                norm_edges.append((u, v, w))
    if not norm_edges:
        return 0.0

    # C = ∑ w_{uv}/2 (I - Z_u Z_v) => exp(-i γ C) ∝ ∏ exp(i (γ w_{uv}/2) Z_u Z_v)
    # 令 θ_{uv} = -γ w_{uv} (即 U_C = ∏ exp(-i (θ_{uv}/2) Z_u Z_v), 实际 U_C = ∏ exp(+i γ w_{uv}/2 Z_u Z_v)):
    # 标准解析解 (Ozaeta et al. / Farhi et al., U_B = ∏ exp(-i β X_j), U_C = ∏ exp(+i (γ w/2) Z_u Z_v)):
    # <Z_u Z_v> = -1/2 * sin(4β) * sin(γ w_{uv}) * (∏_{k∈N(u)\{v}} cos(γ w_{uk}) + ∏_{k∈N(v)\{u}} cos(γ w_{vk}))
    #             + 1/2 * sin^2(2β) * (∏_{k∉{u,v}} cos(γ (w_{uk} - w_{vk})) - ∏_{k∉{u,v}} cos(γ (w_{uk} + w_{vk})))
    s2b_sq = math.sin(2.0 * beta) ** 2
    s4b = math.sin(4.0 * beta)
    total = 0.0

    for u, v, w in norm_edges:
        common = set(adj[u]).intersection(adj[v])
        prod_u = 1.0
        for k, w_uk in adj[u].items():
            if k != v:
                prod_u *= math.cos(gamma * w_uk)
        prod_v = 1.0
        for k, w_vk in adj[v].items():
            if k != u:
                prod_v *= math.cos(gamma * w_vk)

        term1 = -0.5 * s4b * math.sin(gamma * w) * (prod_u + prod_v)

        prod_minus = 1.0
        prod_plus = 1.0
        for k, w_uk in adj[u].items():
            if k == v:
                continue
            if k in common:
                w_vk = adj[v][k]
                prod_minus *= math.cos(gamma * (w_uk - w_vk))
                prod_plus *= math.cos(gamma * (w_uk + w_vk))
            else:
                c = math.cos(gamma * w_uk)
                prod_minus *= c
                prod_plus *= c
        for k, w_vk in adj[v].items():
            if k == u or k in common:
                continue
            c = math.cos(gamma * w_vk)
            prod_minus *= c
            prod_plus *= c

        term2 = 0.5 * s2b_sq * (prod_minus - prod_plus)
        zz_uv = term1 + term2
        total += 0.5 * w * (1.0 - zz_uv)

    return total


def contract_ising_batch_fields(
    n: int,
    couplings: Sequence[tuple[int, int, float]],
    fields_batch: np.ndarray | Sequence[Sequence[float]],
    betas: np.ndarray | Sequence[float],
) -> np.ndarray:
    """共享同一耦合图拓扑, 批量计算多组 (fields, beta) 的 Ising 对数配分函数 ln Z.

    C++23 内核仅计算一次 Min-Fill 消元序并在 OpenMP 线程间复用, 返回 shape=(Q,) float64 数组。
    """
    if n <= 0:
        raise ValueError("节点数必须为正整数")
    fb = np.ascontiguousarray(fields_batch, dtype=np.float64)
    bt = np.ascontiguousarray(betas, dtype=np.float64).reshape(-1)
    q = len(bt)
    if q == 0:
        return np.empty(0, dtype=np.float64)
    if fb.ndim != 2 or fb.shape != (q, n):
        raise ValueError(f"fields_batch 形状应为 ({q}, {n}), 实际 {fb.shape}")

    native = _load_native_qgraph()
    if native is not None and hasattr(native, "contract_ising_batch_fields_f64"):
        m = len(couplings)
        if m > 0:
            edge_u = np.fromiter((c[0] for c in couplings), dtype=np.int32, count=m)
            edge_v = np.fromiter((c[1] for c in couplings), dtype=np.int32, count=m)
            edge_j = np.fromiter((float(c[2]) for c in couplings), dtype=np.float64, count=m)
            u_ptr = edge_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            v_ptr = edge_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            j_ptr = edge_j.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            u_ptr = ctypes.POINTER(ctypes.c_int32)()
            v_ptr = ctypes.POINTER(ctypes.c_int32)()
            j_ptr = ctypes.POINTER(ctypes.c_double)()
        out = np.empty(q, dtype=np.float64)
        out_tw = ctypes.c_int32(0)
        rc = native.contract_ising_batch_fields_f64(
            n,
            m,
            u_ptr,
            v_ptr,
            j_ptr,
            q,
            fb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(out_tw),
        )
        if rc == -1:
            raise ValueError("非法边端点或参数")
        if rc == -2:
            raise ValueError("图诱导树宽过高 (>22), 精确张量缩并内存将超限")
        return out

    return np.array(
        [contract_ising_graph(n, couplings, fb[i], beta=float(bt[i])).log_value for i in range(q)],
        dtype=np.float64,
    )


def qaoa_maxcut_batch(
    graphs: Sequence[tuple[int, Sequence[tuple[int, int] | tuple[int, int, float]], float, float]],
) -> np.ndarray:
    """批量计算多个带权无向图的 p=1 QAOA Max-Cut 期望值.

    每项为 (n_nodes, edges, gamma, beta), 返回 shape=(len(graphs),) float64 数组。
    """
    ng = len(graphs)
    if ng == 0:
        return np.empty(0, dtype=np.float64)
    native = _load_native_qgraph()
    if native is not None and hasattr(native, "qaoa_maxcut_batch_edges_f64"):
        n_arr = np.empty(ng, dtype=np.int32)
        offsets = np.empty(ng + 1, dtype=np.int64)
        gammas = np.empty(ng, dtype=np.float64)
        betas = np.empty(ng, dtype=np.float64)
        offsets[0] = 0
        total_m = 0
        for i, (n_i, edges_i, g_i, b_i) in enumerate(graphs):
            if n_i <= 0:
                raise ValueError("节点数必须为正整数")
            n_arr[i] = int(n_i)
            gammas[i] = float(g_i)
            betas[i] = float(b_i)
            total_m += len(edges_i)
            offsets[i + 1] = total_m
        raw_u = np.empty(total_m, dtype=np.int32)
        raw_v = np.empty(total_m, dtype=np.int32)
        raw_w = np.empty(total_m, dtype=np.float64)
        pos = 0
        for n_i, edges_i, _, _ in graphs:
            for e in edges_i:
                u = int(e[0])
                v = int(e[1])
                if not (0 <= u < n_i and 0 <= v < n_i):
                    raise ValueError(f"非法边端点 ({u}, {v})")
                raw_u[pos] = u
                raw_v[pos] = v
                raw_w[pos] = 1.0 if len(e) == 2 else float(e[2])
                pos += 1
        out = np.empty(ng, dtype=np.float64)
        i32p = ctypes.POINTER(ctypes.c_int32)
        i64p = ctypes.POINTER(ctypes.c_int64)
        f64p = ctypes.POINTER(ctypes.c_double)
        rc = native.qaoa_maxcut_batch_edges_f64(
            ng,
            n_arr.ctypes.data_as(i32p),
            offsets.ctypes.data_as(i64p),
            raw_u.ctypes.data_as(i32p),
            raw_v.ctypes.data_as(i32p),
            raw_w.ctypes.data_as(f64p),
            gammas.ctypes.data_as(f64p),
            betas.ctypes.data_as(f64p),
            out.ctypes.data_as(f64p),
        )
        if rc != 0:
            raise ValueError("qaoa_maxcut_batch_edges_f64 参数错误")
        return out

    return np.array([qaoa_maxcut_expect(n_i, edges_i, g_i, b_i) for n_i, edges_i, g_i, b_i in graphs], dtype=np.float64)
