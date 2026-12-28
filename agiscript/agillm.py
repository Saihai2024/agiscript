"""AGI-LLM: Graph-Quantum & Yin-Yang DAO Large Language Model Training Framework.

Integrates AGI Script 5.x native C++23 engines for LLM pretraining & continual learning:
1. AGI-Torch 2.0 (`agitorch`): RoPE, O(T)-memory Online-Softmax Flash-SDPA with GQA,
   TTLinear (Tensor-Train parameter compression), YinYangDaoLayer (Top-K dual-evidence
   sparse FFN), YinYangEvo optimizer, gradient accumulation, and SIMD gradient clipping.
2. Graph Quantum (`qgraph`): `GraphState` entanglement + `local_complement` 2-hop
   dynamic sparse attention mask, and `qaoa_maxcut_expect` frustration curriculum.
3. Sleep EWC Consolidation: diagonal Fisher information + C++23 `agi_nn_ewc_grad_acc`
   to prevent catastrophic forgetting during continual domain training.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from agiscript import agitorch as at
from agiscript.agitorch import (
    Embedding,
    F,
    FormulaOperator,
    Linear,
    Module,
    Parameter,
    RMSNorm,
    Tensor,
    TTLinear,
    YinYangDaoLayer,
    _load_lib,
    clip_grad_norm_,
    no_grad,
)
from agiscript.qgraph import GraphState, qaoa_maxcut_expect


@dataclass
class QuantumDAOLMConfig:
    vocab_size: int = 256
    dim: int = 64
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 128
    num_experts: int = 8
    top_k: int = 2
    lambda_yin: float = 0.5
    use_tt_linear: bool = True
    tt_rank: int = 16
    use_formula_operator: bool = False
    formula_hops: int = 8
    formula_depth: int = 3
    use_graph_quantum_mask: bool = True
    local_window: int = 16
    rope_theta: float = 10000.0
    seed: int = 42


def _reshape_bhtd(x: Tensor, B: int, T: int, H: int, D: int) -> Tensor:
    """Transpose [B, T, H*D] -> [B, H, T, D] with autograd support."""
    arr = x.numpy().reshape(B, T, H, D).transpose(0, 2, 1, 3)
    req = at.is_grad_enabled() and x.requires_grad
    out = at.tensor(arr, requires_grad=req)
    if req:
        out._parents = (x,)
        def _bwd() -> None:
            if out.grad is None:
                return
            g = np.ascontiguousarray(out.grad.numpy().transpose(0, 2, 1, 3).reshape(B, T, H * D), dtype=np.float32)
            g_t = at.tensor(g)
            _load_lib().agi_nn_add_inplace(x._ensure_grad()._cptr(), g_t._cptr(), x.numel)
        out._backward_fn = _bwd
    return out


def _reshape_bthd(x: Tensor, B: int, H: int, T: int, D: int) -> Tensor:
    """Transpose [B, H, T, D] -> [B, T, H*D] with autograd support."""
    arr = x.numpy().transpose(0, 2, 1, 3).reshape(B, T, H * D)
    req = at.is_grad_enabled() and x.requires_grad
    out = at.tensor(arr, requires_grad=req)
    if req:
        out._parents = (x,)
        def _bwd() -> None:
            if out.grad is None:
                return
            g = np.ascontiguousarray(out.grad.numpy().reshape(B, T, H, D).transpose(0, 2, 1, 3), dtype=np.float32)
            g_t = at.tensor(g)
            _load_lib().agi_nn_add_inplace(x._ensure_grad()._cptr(), g_t._cptr(), x.numel)
        out._backward_fn = _bwd
    return out


class GraphQuantumSparseMask:
    """Builds a [T, T] uint8 causal attention mask using GraphState entanglement
    and local_complement 2-hop topology expansion.
    """

    def __init__(self, seq_len: int, local_window: int = 16, anchor_stride: int = 8) -> None:
        self.seq_len = int(seq_len)
        self.local_window = max(1, int(local_window))
        self.anchor_stride = max(2, int(anchor_stride))
        edges: list[tuple[int, int]] = []
        for i in range(0, self.seq_len, self.anchor_stride):
            nxt = i + self.anchor_stride
            if nxt < self.seq_len:
                edges.append((i, nxt))
            skip = i + 2 * self.anchor_stride
            if skip < self.seq_len:
                edges.append((i, skip))
        self._base_edges = edges
        self.graph = GraphState(max(2, self.seq_len), edges)
        self._cached_mask: np.ndarray | None = None

    def build(self, seq_len: int | None = None) -> np.ndarray:
        T = self.seq_len if seq_len is None else int(seq_len)
        if self._cached_mask is not None and self._cached_mask.shape == (T, T):
            return self._cached_mask
        mask = np.zeros((T, T), dtype=np.uint8)
        # Evolve anchor nodes with local complementation to expose 2-hop long-range links
        g = GraphState(max(2, T), [(u, v) for u, v in self._base_edges if u < T and v < T])
        for a in range(self.anchor_stride, T, self.anchor_stride * 2):
            if a < T:
                g.local_complement(a)
        for i in range(T):
            lo = max(0, i - self.local_window + 1)
            mask[i, lo : i + 1] = 1
            mask[i, 0] = 1  # attention sink
            for nb in g.neighbors(i):
                if nb <= i:
                    mask[i, nb] = 1
            # Also include nearest preceding anchor's quantum neighbors
            anc = (i // self.anchor_stride) * self.anchor_stride
            if anc <= i:
                mask[i, anc] = 1
                for nb in g.neighbors(anc):
                    if nb <= i:
                        mask[i, nb] = 1
        self._cached_mask = mask
        return mask


class QuantumAttention(Module):
    """Grouped-Query Attention (GQA) + RoPE + Online-Softmax Flash-SDPA + Graph-Quantum Mask."""

    def __init__(self, cfg: QuantumDAOLMConfig, *, seed: int = 42) -> None:
        if cfg.dim % cfg.n_heads != 0:
            raise ValueError(f"dim ({cfg.dim}) must be divisible by n_heads ({cfg.n_heads})")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError(f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({cfg.n_kv_heads})")
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.rope_theta = cfg.rope_theta
        kv_dim = self.n_kv_heads * self.head_dim

        def _proj(in_f: int, out_f: int, s: int) -> Module:
            if cfg.use_tt_linear and cfg.tt_rank < min(in_f, out_f):
                return TTLinear(in_f, out_f, rank=cfg.tt_rank, bias=False, seed=s)
            return Linear(in_f, out_f, bias=False, seed=s)

        self.wq = _proj(cfg.dim, cfg.dim, seed)
        self.wk = _proj(cfg.dim, kv_dim, seed + 1)
        self.wv = _proj(cfg.dim, kv_dim, seed + 2)
        self.wo = _proj(cfg.dim, cfg.dim, seed + 3)
        self.gq_mask = (
            GraphQuantumSparseMask(cfg.max_seq_len, local_window=cfg.local_window)
            if cfg.use_graph_quantum_mask
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        B, T, _ = x.shape
        q = _reshape_bhtd(self.wq(x), B, T, self.n_heads, self.head_dim)
        k = _reshape_bhtd(self.wk(x), B, T, self.n_kv_heads, self.head_dim)
        v = _reshape_bhtd(self.wv(x), B, T, self.n_kv_heads, self.head_dim)
        q = F.rope(q, theta=self.rope_theta)
        k = F.rope(k, theta=self.rope_theta)
        mask = self.gq_mask.build(T) if self.gq_mask is not None else None
        out = F.flash_sdpa(q, k, v, mask=mask, is_causal=True)
        return self.wo(_reshape_bthd(out, B, self.n_heads, T, self.head_dim))


class RecursiveFormulaLayer(Module):
    """Recursive Formula Composition (f o f o ... o f): applies a single compact
    O(K*D) analytic FormulaOperator repeatedly for `depth` steps with learned
    residual scales, achieving deep nonlinear expressivity with tiny model size.
    """

    def __init__(self, dim: int, num_hops: int = 8, depth: int = 3, *, seed: int = 42) -> None:
        self.dim = dim
        self.depth = max(1, int(depth))
        self.norm = RMSNorm(dim)
        self.formula = FormulaOperator(dim, num_hops=num_hops, seed=seed)
        self.step_scales = [Parameter((1,)) for _ in range(self.depth)]
        lib = _load_lib()
        for sc in self.step_scales:
            lib.agi_nn_fill(sc._cptr(), 1, 1.0 / float(self.depth))

    def forward(self, x: Tensor) -> Tensor:
        for sc in self.step_scales:
            delta = self.formula(self.norm(x))
            x = x + delta * float(sc.item())
        return x


class QuantumDAOTransformerBlock(Module):
    """Quantum-DAO Block: Pre-RMSNorm + QuantumAttention(GQA/RoPE/Flash-SDPA)
    + YinYangDaoLayer (or RecursiveFormulaLayer when `use_formula_operator=True`).
    """

    def __init__(self, cfg: QuantumDAOLMConfig, *, seed: int = 42) -> None:
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = QuantumAttention(cfg, seed=seed)
        self.norm2 = RMSNorm(cfg.dim)
        self.use_formula = cfg.use_formula_operator
        if cfg.use_formula_operator:
            self.formula_ffn = RecursiveFormulaLayer(
                cfg.dim, num_hops=cfg.formula_hops, depth=cfg.formula_depth, seed=seed + 10,
            )
        else:
            self.dao = YinYangDaoLayer(
                cfg.dim,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                lambda_yin=cfg.lambda_yin,
                seed=seed + 10,
            )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        if self.use_formula:
            return self.formula_ffn(x)
        return self.dao(self.norm2(x))


class QuantumDAOLM(Module):
    """Autoregressive Causal Language Model built on AGI-Torch 2.0 + Graph-Quantum + Yin-Yang DAO."""

    def __init__(self, cfg: QuantumDAOLMConfig) -> None:
        self.cfg = cfg
        self.tok_emb = Embedding(cfg.vocab_size, cfg.dim, seed=cfg.seed)
        self.blocks = [
            QuantumDAOTransformerBlock(cfg, seed=cfg.seed + 100 * (i + 1))
            for i in range(cfg.n_layers)
        ]
        self.norm_f = RMSNorm(cfg.dim)
        if cfg.use_tt_linear and cfg.tt_rank < min(cfg.dim, cfg.vocab_size):
            self.lm_head: Module = TTLinear(cfg.dim, cfg.vocab_size, rank=cfg.tt_rank, bias=False, seed=cfg.seed + 999)
        else:
            self.lm_head = Linear(cfg.dim, cfg.vocab_size, bias=False, seed=cfg.seed + 999)

    def count_parameters(self) -> int:
        return sum(p.numel for p in self.parameters())

    def forward(self, token_ids: Sequence[Sequence[int]], targets: Sequence[Sequence[int]] | None = None) -> tuple[Tensor, Tensor | None]:
        B = len(token_ids)
        T = len(token_ids[0])
        flat_ids = [int(tok) for row in token_ids for tok in row]
        x = self.tok_emb(flat_ids, out_shape_prefix=(B, T))
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        logits = self.lm_head(x)  # [B, T, V]
        loss: Tensor | None = None
        if targets is not None:
            flat_tgt = [int(t) for row in targets for t in row]
            loss = F.cross_entropy(logits.reshape((B * T, self.cfg.vocab_size)), flat_tgt)
        return logits, loss

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int = 16) -> list[int]:
        ids = [int(t) for t in prompt_ids]
        with no_grad():
            for _ in range(max_new_tokens):
                ctx = ids[-self.cfg.max_seq_len :]
                logits, _ = self.forward([ctx])
                last = logits.numpy()[0, -1]
                ids.append(int(np.argmax(last)))
        return ids


class QAOACurriculumWeighter:
    """Computes sample curriculum weights via C++23 QAOA Max-Cut frustration on token co-occurrence graphs."""

    def __init__(self, gamma: float = 0.6, beta: float = 0.4, max_nodes: int = 32) -> None:
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.max_nodes = max(4, int(max_nodes))

    def score_sequence(self, token_ids: Sequence[int]) -> float:
        uniq = list(dict.fromkeys(int(t) for t in token_ids))[: self.max_nodes]
        if len(uniq) < 2:
            return 1.0
        idx = {t: i for i, t in enumerate(uniq)}
        edge_w: dict[tuple[int, int], float] = {}
        for a, b in zip(token_ids[:-1], token_ids[1:]):
            ia = idx.get(int(a))
            ib = idx.get(int(b))
            if ia is not None and ib is not None and ia != ib:
                u, v = (ia, ib) if ia < ib else (ib, ia)
                edge_w[(u, v)] = edge_w.get((u, v), 0.0) + 1.0
        if not edge_w:
            return 1.0
        edges = [(u, v, w) for (u, v), w in edge_w.items()]
        total_w = sum(w for _, _, w in edges)
        qaoa_cut = qaoa_maxcut_expect(len(uniq), edges, self.gamma, self.beta)
        frustration = max(0.0, min(1.0, qaoa_cut / max(1e-6, total_w)))
        return 0.5 + frustration  # weight in [0.5, 1.5]


class SleepEWCConsolidator:
    """Diagonal Fisher EWC consolidator backed by C++23 `agi_nn_ewc_grad_acc`."""

    def __init__(self, model: Module, ewc_lambda: float = 10.0) -> None:
        self.model = model
        self.ewc_lambda = float(ewc_lambda)
        self.anchors: list[Tensor] = []
        self.fisher: list[Tensor] = []

    def consolidate(self, batches: Sequence[tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]]) -> None:
        params = self.model.parameters()
        self.anchors = [p.clone() for p in params]
        self.fisher = [at.zeros(p.shape) for p in params]
        if not batches:
            return
        lib = _load_lib()
        for x_b, y_b in batches:
            self.model.zero_grad()
            _, loss = self.model(x_b, y_b)
            if loss is None:
                continue
            loss.backward()
            for p, f_t in zip(params, self.fisher):
                if p.grad is not None:
                    g_sq = at.tensor(p.grad.numpy() ** 2)
                    lib.agi_nn_add_inplace(f_t._cptr(), g_sq._cptr(), p.numel)
        inv_n = 1.0 / float(len(batches))
        for f_t in self.fisher:
            lib.agi_nn_scale_inplace(f_t._cptr(), f_t.numel, inv_n)
        self.model.zero_grad()

    def apply_penalty_grads(self) -> None:
        if not self.anchors:
            return
        lib = _load_lib()
        for p, anc, fis in zip(self.model.parameters(), self.anchors, self.fisher):
            if p.requires_grad:
                lib.agi_nn_ewc_grad_acc(
                    p._cptr(), anc._cptr(), fis._cptr(), p._ensure_grad()._cptr(), p.numel, self.ewc_lambda,
                )


class LLMTrainer:
    """Training loop with gradient accumulation, SIMD grad clipping, QAOA curriculum, and Sleep EWC."""

    def __init__(
        self,
        model: QuantumDAOLM,
        optimizer: Any,
        *,
        grad_accum_steps: int = 1,
        max_grad_norm: float = 1.0,
        curriculum: QAOACurriculumWeighter | None = None,
        ewc: SleepEWCConsolidator | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = float(max_grad_norm)
        self.curriculum = curriculum
        self.ewc = ewc
        self._micro_step = 0

    def train_step(self, x_batch: Sequence[Sequence[int]], y_batch: Sequence[Sequence[int]]) -> float:
        if self._micro_step == 0:
            self.optimizer.zero_grad()
        _, loss = self.model(x_batch, y_batch)
        assert loss is not None
        scale = 1.0 / float(self.grad_accum_steps)
        if self.curriculum is not None:
            w = sum(self.curriculum.score_sequence(seq) for seq in x_batch) / float(len(x_batch))
            scale *= w
        grad_out = at.tensor([scale])
        loss.backward(grad_out)
        self._micro_step += 1
        if self._micro_step >= self.grad_accum_steps:
            if self.ewc is not None:
                self.ewc.apply_penalty_grads()
            if self.max_grad_norm > 0.0:
                clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self._micro_step = 0
        return float(loss.item())


__all__ = [
    "QuantumDAOLMConfig",
    "GraphQuantumSparseMask",
    "QuantumAttention",
    "RecursiveFormulaLayer",
    "QuantumDAOTransformerBlock",
    "QuantumDAOLM",
    "QAOACurriculumWeighter",
    "SleepEWCConsolidator",
    "LLMTrainer",
]
