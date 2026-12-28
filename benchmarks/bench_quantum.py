"""
AGI Script 5.0 Loop-Leap & Graph Quantum Benchmark Suite
========================================================
实测对比传统逐次迭代 / 指数级态矢量枚举 vs AGI Script 5.0 跃迁与图量子引擎:
1. Loop-Leap (@agi.qleap): O(n) 循环 -> 算子演化 U^n / 牛顿级数一步闭式
2. Graph Quantum Ising Contraction: 2^N 配分函数求和 -> Min-Fill 树宽张量缩并
3. Graph Quantum QAOA Max-Cut: 2^N 态矢量演化 -> 图局域光锥子图精确缩并
4. Graph State Stabilizer & MBQC: 2^N 态矢量 -> 位压缩邻接表与局部补图变换
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import agiscript as agi

HISTORY_FILE = Path(__file__).resolve().parent / "history.jsonl"


def raw_poly_mod_loop(n: int) -> int:
    s = 0
    for i in range(n):
        if i % 3 == 0 or i % 5 == 0:
            s += i * i + 3 * i + 1
    return s


@agi.qleap
def leap_poly_mod_loop(n: int) -> int:
    s = 0
    for i in range(n):
        if i % 3 == 0 or i % 5 == 0:
            s += i * i + 3 * i + 1
    return s


def brute_ising(n: int, edges: list[tuple[int, int, float]], beta: float) -> float:
    idx = np.arange(1 << n, dtype=np.int64)
    spins = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)) & 1)
    e = np.zeros(1 << n, dtype=np.float64)
    for u, v, j in edges:
        e += j * spins[:, u] * spins[:, v]
    return math.log(float(np.sum(np.exp(beta * e))))


def statevector_qaoa(n: int, edges: list[tuple[int, int, float]], gamma: float, beta: float) -> float:
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    z = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    c_diag = np.zeros(dim, dtype=np.float64)
    for u, v, w in edges:
        c_diag += 0.5 * w * (1.0 - z[:, u] * z[:, v])
    psi = np.exp(-1j * gamma * c_diag) / math.sqrt(dim)
    psi = psi.reshape((2,) * n)
    rx = np.array([[math.cos(beta), -1j * math.sin(beta)], [-1j * math.sin(beta), math.cos(beta)]], dtype=np.complex128)
    for q in range(n):
        psi = np.moveaxis(np.tensordot(rx, psi, ([1], [q])), 0, q)
    return float(np.sum((np.abs(psi.ravel()) ** 2) * c_diag))


def main() -> None:
    print("=" * 88)
    print(f"AGI Script {agi.__version__} — Loop-Leap & Graph Quantum Benchmark")
    print("=" * 88)

    # 1. Loop-Leap Benchmark
    n_ref = 2_000_000
    t0 = time.perf_counter()
    r_raw = raw_poly_mod_loop(n_ref)
    dt_raw = time.perf_counter() - t0

    leap_poly_mod_loop(10_000)  # warmup
    t0 = time.perf_counter()
    r_leap_ref = leap_poly_mod_loop(n_ref)
    dt_leap_ref = time.perf_counter() - t0
    assert r_raw == r_leap_ref

    n_huge = 2_000_000_000_000  # 2 万亿次迭代 (等效扩大 10^6 倍)
    t0 = time.perf_counter()
    r_huge = leap_poly_mod_loop(n_huge)
    dt_huge = time.perf_counter() - t0
    est_raw_huge = dt_raw * (n_huge / n_ref)

    print(f"[1] Loop-Leap (@agi.qleap)")
    print(f"  - N = {n_ref:,}: 传统循环 {dt_raw*1e3:.2f} ms vs @qleap {dt_leap_ref*1e3:.3f} ms ({dt_raw/dt_leap_ref:,.1f}x 实测加速)")
    print(f"  - N = {n_huge:,}: 传统循环按实测速率需 {est_raw_huge:,.1f} s vs @qleap {dt_huge*1e3:.3f} ms (等效 {est_raw_huge/dt_huge:,.0f}x, 结果位数={len(str(r_huge))})")

    # 2. Graph Tensor Network Ising Contraction
    n_small = 18
    ladder_18 = [(2 * r, 2 * r + 1, 0.4) for r in range(9)] + [
        (2 * r, 2 * (r + 1), 0.3) for r in range(8)
    ] + [(2 * r + 1, 2 * (r + 1) + 1, -0.25) for r in range(8)]
    t0 = time.perf_counter()
    lz_brute = brute_ising(n_small, ladder_18, 0.7)
    dt_brute = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_18 = agi.contract_ising_graph(n_small, ladder_18, beta=0.7)
    dt_tn18 = time.perf_counter() - t0
    assert abs(lz_brute - res_18.log_value) < 1e-10

    n_ladder = 100  # 2^100 ≈ 1.267e30 状态
    ladder_100 = [(2 * r, 2 * r + 1, 0.4) for r in range(50)] + [
        (2 * r, 2 * (r + 1), 0.3) for r in range(49)
    ] + [(2 * r + 1, 2 * (r + 1) + 1, -0.25) for r in range(49)]
    t0 = time.perf_counter()
    res_100 = agi.contract_ising_graph(n_ladder, ladder_100, beta=0.7)
    dt_tn100 = time.perf_counter() - t0

    print(f"[2] Graph Tensor Network (agi.contract_ising_graph)")
    print(f"  - 18 节点梯子图 (2^18 状态): 传统比特枚举 {dt_brute*1e3:.2f} ms vs 图缩并 {dt_tn18*1e3:.2f} ms ({dt_brute/dt_tn18:,.1f}x 实测加速)")
    print(f"  - 100 节点梯子图 (2^100 ≈ 1.27e30 状态, tw={res_100.treewidth_est}): 图缩并 {dt_tn100*1e3:.2f} ms, ln(Z)={res_100.log_value:.6f}")

    # 3. Graph Quantum QAOA Max-Cut
    n_q = 18
    q_edges = [(i, (i + 1) % n_q, 1.0) for i in range(n_q)] + [(i, (i + 2) % n_q, 0.6) for i in range(0, n_q, 2)]
    t0 = time.perf_counter()
    e_sv = statevector_qaoa(n_q, q_edges, 0.4, 0.3)
    dt_sv = time.perf_counter() - t0

    t0 = time.perf_counter()
    e_gq = agi.qaoa_maxcut_expect(n_q, q_edges, 0.4, 0.3)
    dt_gq = time.perf_counter() - t0
    assert abs(e_sv - e_gq) < 1e-9

    n_big_q = 20_000
    big_q_edges = [(i, (i + 1) % n_big_q, 1.0) for i in range(n_big_q)] + [(i, (i + 3) % n_big_q, 0.6) for i in range(0, n_big_q, 2)]
    t0 = time.perf_counter()
    e_20k = agi.qaoa_maxcut_expect(n_big_q, big_q_edges, 0.4, 0.3)
    dt_20k = time.perf_counter() - t0

    print(f"[3] Graph Quantum QAOA Max-Cut (agi.qaoa_maxcut_expect)")
    print(f"  - 18 量子比特图: 传统 2^18 态矢量 {dt_sv*1e3:.2f} ms vs 图局域光锥缩并 {dt_gq*1e3:.3f} ms ({dt_sv/dt_gq:,.0f}x 实测加速)")
    print(f"  - 20,000 量子比特图 (2^20000 希尔伯特空间): 图局域光锥缩并 {dt_20k*1e3:.2f} ms, <C>={e_20k:.4f}")

    # 4. Graph State 3000-node Topology Evolution
    t0 = time.perf_counter()
    gs = agi.GraphState(3000, [(i, (i + 1) % 3000) for i in range(3000)] + [(i, (i * 7 + 3) % 3000) for i in range(3000) if (i * 7 + 3) % 3000 != i])
    for v in range(0, 3000, 30):
        gs.local_complement(v)
    for v in range(5, 500, 25):
        gs.measure_z(v, outcome=1)
    dt_gs = time.perf_counter() - t0
    print(f"[4] GraphState 3,000 节点图态构建 + 100 次局部补图 + 20 次 MBQC 测量: {dt_gs*1e3:.2f} ms (剩余边数={gs.edge_count:,})")
    print("=" * 88)

    metrics = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": agi.__version__,
        "qleap_2m_ms": round(dt_leap_ref * 1e3, 4),
        "qleap_2t_ms": round(dt_huge * 1e3, 4),
        "ising_100_ms": round(dt_tn100 * 1e3, 4),
        "qaoa_18_ms": round(dt_gq * 1e3, 4),
        "qaoa_20k_ms": round(dt_20k * 1e3, 4),
        "graph_state_3k_ms": round(dt_gs * 1e3, 4),
    }
    if HISTORY_FILE.exists():
        lines = [ln for ln in HISTORY_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev = json.loads(lines[-1])
            print("[Iteration Delta vs Last Baseline]")
            for k in ("qleap_2m_ms", "qleap_2t_ms", "ising_100_ms", "qaoa_18_ms", "qaoa_20k_ms", "graph_state_3k_ms"):
                if k in prev and prev[k] > 0:
                    ratio = prev[k] / metrics[k]
                    print(f"  - {k}: {prev[k]:.3f} ms -> {metrics[k]:.3f} ms ({ratio:.2f}x)")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--record", action="store_true")
    args, _ = parser.parse_known_args()
    if args.record:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        print(f"[Recorded baseline to {HISTORY_FILE}]")


if __name__ == "__main__":
    main()
