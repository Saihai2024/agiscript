"""AGI-Torch verification suite: numerical parity with PyTorch (forward + backward),
MLP & Transformer training convergence, and CPU training benchmark.
"""

from __future__ import annotations

import time
import unittest

import numpy as np
import torch
import torch.nn.functional as torch_F

from agiscript import agitorch as at


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


class TestAgiTorch(unittest.TestCase):
    def test_01_linear_and_activations_parity(self) -> None:
        rng = np.random.default_rng(123)
        x_np = rng.standard_normal((16, 32)).astype(np.float32)
        w_np = rng.standard_normal((24, 32)).astype(np.float32) * 0.2
        b_np = rng.standard_normal((24,)).astype(np.float32) * 0.1
        dy_np = rng.standard_normal((16, 24)).astype(np.float32)

        for act_name, at_fn, pt_fn in [
            ("relu", at.F.relu, torch_F.relu),
            ("gelu", at.F.gelu, torch_F.gelu),
            ("silu", at.F.silu, torch_F.silu),
        ]:
            with self.subTest(act=act_name):
                # AGI-Torch
                x = at.tensor(x_np, requires_grad=True)
                w = at.tensor(w_np, requires_grad=True)
                b = at.tensor(b_np, requires_grad=True)
                y = at_fn(at.F.linear(x, w, b))
                y.backward(at.tensor(dy_np))

                # PyTorch
                tx = torch.tensor(x_np, requires_grad=True)
                tw = torch.tensor(w_np, requires_grad=True)
                tb = torch.tensor(b_np, requires_grad=True)
                ty = pt_fn(torch_F.linear(tx, tw, tb))
                ty.backward(torch.tensor(dy_np))

                self.assertLess(_max_abs_diff(y.numpy(), ty.detach().numpy()), 1e-4)
                self.assertLess(_max_abs_diff(x.grad.numpy(), tx.grad.numpy()), 1e-4)
                self.assertLess(_max_abs_diff(w.grad.numpy(), tw.grad.numpy()), 1e-4)
                self.assertLess(_max_abs_diff(b.grad.numpy(), tb.grad.numpy()), 1e-4)

    def test_02_layernorm_and_rmsnorm_parity(self) -> None:
        rng = np.random.default_rng(456)
        x_np = rng.standard_normal((8, 64)).astype(np.float32)
        g_np = rng.standard_normal((64,)).astype(np.float32)
        b_np = rng.standard_normal((64,)).astype(np.float32)
        dy_np = rng.standard_normal((8, 64)).astype(np.float32)

        # LayerNorm
        x = at.tensor(x_np, requires_grad=True)
        g = at.tensor(g_np, requires_grad=True)
        b = at.tensor(b_np, requires_grad=True)
        y = at.F.layer_norm(x, g, b, eps=1e-5)
        y.backward(at.tensor(dy_np))

        tx = torch.tensor(x_np, requires_grad=True)
        tg = torch.tensor(g_np, requires_grad=True)
        tb = torch.tensor(b_np, requires_grad=True)
        ty = torch_F.layer_norm(tx, (64,), tg, tb, eps=1e-5)
        ty.backward(torch.tensor(dy_np))

        self.assertLess(_max_abs_diff(y.numpy(), ty.detach().numpy()), 1e-4)
        self.assertLess(_max_abs_diff(x.grad.numpy(), tx.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(g.grad.numpy(), tg.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(b.grad.numpy(), tb.grad.numpy()), 1e-4)

        # RMSNorm
        rx = at.tensor(x_np, requires_grad=True)
        rg = at.tensor(g_np, requires_grad=True)
        ry = at.F.rms_norm(rx, rg, eps=1e-6)
        ry.backward(at.tensor(dy_np))

        trx = torch.tensor(x_np, requires_grad=True)
        trg = torch.tensor(g_np, requires_grad=True)
        try_pt = trx * torch.rsqrt(trx.pow(2).mean(-1, keepdim=True) + 1e-6) * trg
        try_pt.backward(torch.tensor(dy_np))

        self.assertLess(_max_abs_diff(ry.numpy(), try_pt.detach().numpy()), 1e-4)
        self.assertLess(_max_abs_diff(rx.grad.numpy(), trx.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(rg.grad.numpy(), trg.grad.numpy()), 1e-4)

    def test_03_cross_entropy_embedding_sdpa_parity(self) -> None:
        rng = np.random.default_rng(789)
        # CrossEntropy
        logits_np = rng.standard_normal((12, 10)).astype(np.float32)
        targets = [int(i % 10) for i in range(12)]
        logits = at.tensor(logits_np, requires_grad=True)
        loss = at.F.cross_entropy(logits, targets)
        loss.backward()

        t_logits = torch.tensor(logits_np, requires_grad=True)
        t_loss = torch_F.cross_entropy(t_logits, torch.tensor(targets, dtype=torch.long))
        t_loss.backward()
        self.assertAlmostEqual(loss.item(), t_loss.item(), places=5)
        self.assertLess(_max_abs_diff(logits.grad.numpy(), t_logits.grad.numpy()), 1e-5)

        # Embedding
        emb_np = rng.standard_normal((20, 16)).astype(np.float32)
        idx = [1, 3, 1, 7, 19, 3]
        dy_emb = rng.standard_normal((6, 16)).astype(np.float32)
        w = at.tensor(emb_np, requires_grad=True)
        e = at.F.embedding(idx, w)
        e.backward(at.tensor(dy_emb))

        tw = torch.tensor(emb_np, requires_grad=True)
        te = torch_F.embedding(torch.tensor(idx, dtype=torch.long), tw)
        te.backward(torch.tensor(dy_emb))
        self.assertLess(_max_abs_diff(e.numpy(), te.detach().numpy()), 1e-5)
        self.assertLess(_max_abs_diff(w.grad.numpy(), tw.grad.numpy()), 1e-5)

        # Causal SDPA
        q_np = rng.standard_normal((4, 12, 16)).astype(np.float32)
        k_np = rng.standard_normal((4, 12, 16)).astype(np.float32)
        v_np = rng.standard_normal((4, 12, 16)).astype(np.float32)
        do_np = rng.standard_normal((4, 12, 16)).astype(np.float32)

        q = at.tensor(q_np, requires_grad=True)
        k = at.tensor(k_np, requires_grad=True)
        v = at.tensor(v_np, requires_grad=True)
        o = at.F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o.backward(at.tensor(do_np))

        tq = torch.tensor(q_np, requires_grad=True)
        tk = torch.tensor(k_np, requires_grad=True)
        tv = torch.tensor(v_np, requires_grad=True)
        to = torch_F.scaled_dot_product_attention(tq, tk, tv, is_causal=True)
        to.backward(torch.tensor(do_np))

        self.assertLess(_max_abs_diff(o.numpy(), to.detach().numpy()), 1e-4)
        self.assertLess(_max_abs_diff(q.grad.numpy(), tq.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(k.grad.numpy(), tk.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(v.grad.numpy(), tv.grad.numpy()), 1e-4)

    def test_04_adamw_and_mlp_training_convergence(self) -> None:
        rng = np.random.default_rng(42)
        X_np = rng.standard_normal((64, 16)).astype(np.float32)
        y_tgt = [int(np.argmax(X_np[i, :4])) for i in range(64)]

        model = at.nn.Sequential(
            at.nn.Linear(16, 64, seed=1),
            at.nn.GELU(),
            at.nn.LayerNorm(64),
            at.nn.Linear(64, 4, seed=2),
        )
        opt = at.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=1e-2)

        X = at.tensor(X_np)
        losses: list[float] = []
        for _ in range(40):
            opt.zero_grad()
            logits = model(X)
            loss = at.F.cross_entropy(logits, y_tgt)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        self.assertLess(losses[-1], losses[0] * 0.15)
        self.assertLess(losses[-1], 0.25)

    def test_05_transformer_block_training_and_benchmark(self) -> None:
        rng = np.random.default_rng(2026)
        B, T, D, FFN = 4, 32, 128, 256
        x_np = rng.standard_normal((B, T, D)).astype(np.float32)
        y_np = rng.standard_normal((B, T, D)).astype(np.float32)

        block = at.nn.TransformerBlock(D, FFN, is_causal=True, seed=7)
        opt = at.optim.AdamW(block.parameters(), lr=5e-3)
        x = at.tensor(x_np)
        y = at.tensor(y_np)

        # Warmup + convergence check
        first_loss = 0.0
        last_loss = 0.0
        t0 = time.perf_counter()
        steps = 15
        for step in range(steps):
            opt.zero_grad()
            out = block(x)
            loss = at.F.mse_loss(out, y)
            loss.backward()
            opt.step()
            if step == 0:
                first_loss = loss.item()
            last_loss = loss.item()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / steps
        self.assertLess(last_loss, first_loss * 0.5)
        print(f"\n[AGI-Torch] TransformerBlock(B={B},T={T},D={D}) step: {elapsed_ms:.2f} ms (loss {first_loss:.4f} -> {last_loss:.4f})")

    def test_06_graph_quantum_yinyang_dao_and_evo(self) -> None:
        rng = np.random.default_rng(2027)
        # 1. Graph Quantum Attention equals dense causal SDPA when window >= T
        q_np = rng.standard_normal((2, 10, 16)).astype(np.float32)
        k_np = rng.standard_normal((2, 10, 16)).astype(np.float32)
        v_np = rng.standard_normal((2, 10, 16)).astype(np.float32)
        do_np = rng.standard_normal((2, 10, 16)).astype(np.float32)
        q1, k1, v1 = at.tensor(q_np, requires_grad=True), at.tensor(k_np, requires_grad=True), at.tensor(v_np, requires_grad=True)
        o1 = at.F.graph_quantum_attention(q1, k1, v1, window=16, global_stride=16, is_causal=True)
        o1.backward(at.tensor(do_np))

        tq, tk, tv = torch.tensor(q_np, requires_grad=True), torch.tensor(k_np, requires_grad=True), torch.tensor(v_np, requires_grad=True)
        to = torch_F.scaled_dot_product_attention(tq, tk, tv, is_causal=True)
        to.backward(torch.tensor(do_np))
        self.assertLess(_max_abs_diff(o1.numpy(), to.detach().numpy()), 1e-4)
        self.assertLess(_max_abs_diff(q1.grad.numpy(), tq.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(k1.grad.numpy(), tk.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(v1.grad.numpy(), tv.grad.numpy()), 1e-4)

        # 2. TTLinear + YinYangDaoLayer + GraphQuantumDaoBlock + YinYangEvo convergence
        B, T, D = 4, 32, 64
        x = at.tensor(rng.standard_normal((B, T, D)).astype(np.float32))
        y = at.tensor(rng.standard_normal((B, T, D)).astype(np.float32))
        model = at.nn.Sequential(
            at.nn.TTLinear(D, D, rank=16, seed=1),
            at.nn.GraphQuantumDaoBlock(D, num_experts=16, top_k=4, window=8, global_stride=16, seed=2),
        )
        opt = at.optim.YinYangEvo(model.parameters(), lr=8e-3)
        first_loss = 0.0
        last_loss = 0.0
        for step in range(20):
            opt.zero_grad()
            loss = at.F.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            if step == 0:
                first_loss = loss.item()
            last_loss = loss.item()
        self.assertLess(last_loss, first_loss * 0.4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
