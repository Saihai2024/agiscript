"""AGI-LLM verification suite: RoPE & Flash-SDPA (GQA + sparse mask) parity with PyTorch,
Graph-Quantum sparse mask & QAOA curriculum, QuantumDAOLM training convergence, and Sleep EWC.
"""

from __future__ import annotations

import time
import unittest

import numpy as np
import torch
import torch.nn.functional as torch_F

from agiscript import agillm
from agiscript import agitorch as at


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def _rope_ref_torch(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    _, _, T, D = x.shape
    half = D // 2
    freqs = theta ** (-2.0 * torch.arange(half, dtype=torch.float32) / float(D))
    pos = torch.arange(T, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # [T, half]
    c = torch.cos(ang)[None, None, :, :]
    s = torch.sin(ang)[None, None, :, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


class TestAgiLLM(unittest.TestCase):
    def test_01_rope_forward_backward_parity(self) -> None:
        rng = np.random.default_rng(101)
        x_np = rng.standard_normal((2, 4, 16, 16)).astype(np.float32)
        dy_np = rng.standard_normal((2, 4, 16, 16)).astype(np.float32)

        x = at.tensor(x_np, requires_grad=True)
        y = at.F.rope(x, theta=10000.0)
        y.backward(at.tensor(dy_np))

        tx = torch.tensor(x_np, requires_grad=True)
        ty = _rope_ref_torch(tx, theta=10000.0)
        ty.backward(torch.tensor(dy_np))

        self.assertLess(_max_abs_diff(y.numpy(), ty.detach().numpy()), 1e-4)
        self.assertLess(_max_abs_diff(x.grad.numpy(), tx.grad.numpy()), 1e-4)

    def test_02_flash_sdpa_gqa_and_sparse_mask_parity(self) -> None:
        rng = np.random.default_rng(202)
        B, Hq, Hkv, T, D = 2, 4, 2, 16, 16
        q_np = rng.standard_normal((B, Hq, T, D)).astype(np.float32)
        k_np = rng.standard_normal((B, Hkv, T, D)).astype(np.float32)
        v_np = rng.standard_normal((B, Hkv, T, D)).astype(np.float32)
        do_np = rng.standard_normal((B, Hq, T, D)).astype(np.float32)

        gq_mask = agillm.GraphQuantumSparseMask(T, local_window=6, anchor_stride=4).build(T)
        self.assertEqual(gq_mask.shape, (T, T))
        # Causal property: upper triangle must be 0, diagonal & sink must be 1
        for i in range(T):
            self.assertEqual(int(gq_mask[i, i]), 1)
            self.assertEqual(int(gq_mask[i, 0]), 1)
            for j in range(i + 1, T):
                self.assertEqual(int(gq_mask[i, j]), 0)

        for use_mask in (False, True):
            with self.subTest(use_mask=use_mask):
                q = at.tensor(q_np, requires_grad=True)
                k = at.tensor(k_np, requires_grad=True)
                v = at.tensor(v_np, requires_grad=True)
                o = at.F.flash_sdpa(q, k, v, mask=gq_mask if use_mask else None, is_causal=True)
                o.backward(at.tensor(do_np))

                tq = torch.tensor(q_np, requires_grad=True)
                tk = torch.tensor(k_np, requires_grad=True)
                tv = torch.tensor(v_np, requires_grad=True)
                tk_rep = tk.repeat_interleave(Hq // Hkv, dim=1)
                tv_rep = tv.repeat_interleave(Hq // Hkv, dim=1)
                if use_mask:
                    attn_mask = torch.tensor(gq_mask.astype(bool))
                    to = torch_F.scaled_dot_product_attention(tq, tk_rep, tv_rep, attn_mask=attn_mask)
                else:
                    to = torch_F.scaled_dot_product_attention(tq, tk_rep, tv_rep, is_causal=True)
                to.backward(torch.tensor(do_np))

                self.assertLess(_max_abs_diff(o.numpy(), to.detach().numpy()), 1e-4)
                self.assertLess(_max_abs_diff(q.grad.numpy(), tq.grad.numpy()), 1e-4)
                self.assertLess(_max_abs_diff(k.grad.numpy(), tk.grad.numpy()), 1e-4)
                self.assertLess(_max_abs_diff(v.grad.numpy(), tv.grad.numpy()), 1e-4)

    def test_03_quantum_dao_lm_training_qaoa_and_compression(self) -> None:
        cfg_tt = agillm.QuantumDAOLMConfig(
            vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
            max_seq_len=32, num_experts=8, top_k=2, use_tt_linear=True, tt_rank=8,
            use_graph_quantum_mask=True, local_window=8, seed=7,
        )
        cfg_dense = agillm.QuantumDAOLMConfig(
            vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
            max_seq_len=32, num_experts=8, top_k=2, use_tt_linear=False,
            use_graph_quantum_mask=False, seed=7,
        )
        model_tt = agillm.QuantumDAOLM(cfg_tt)
        model_dense = agillm.QuantumDAOLM(cfg_dense)
        self.assertLess(model_tt.count_parameters(), model_dense.count_parameters())

        # Synthetic structured next-token sequences
        seqs = [
            [(i * 3 + t) % 64 for t in range(17)]
            for i in range(8)
        ]
        x_b1 = [s[:-1] for s in seqs[:4]]
        y_b1 = [s[1:] for s in seqs[:4]]
        x_b2 = [s[:-1] for s in seqs[4:]]
        y_b2 = [s[1:] for s in seqs[4:]]

        curriculum = agillm.QAOACurriculumWeighter()
        w_score = curriculum.score_sequence(x_b1[0])
        self.assertGreaterEqual(w_score, 0.5)
        self.assertLessEqual(w_score, 1.5)

        opt = at.optim.YinYangEvo(model_tt.parameters(), lr=2e-2, weight_decay=1e-3)
        trainer = agillm.LLMTrainer(
            model_tt, opt, grad_accum_steps=2, max_grad_norm=1.0, curriculum=curriculum,
        )

        t0 = time.perf_counter()
        losses: list[float] = []
        for _ in range(15):
            l1 = trainer.train_step(x_b1, y_b1)
            l2 = trainer.train_step(x_b2, y_b2)
            losses.append(0.5 * (l1 + l2))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

        self.assertLess(losses[-1], losses[0] * 0.55)
        gen = model_tt.generate(x_b1[0][:6], max_new_tokens=6)
        self.assertEqual(len(gen), 12)
        print(
            f"\n[AGI-LLM] QuantumDAOLM(TT={model_tt.count_parameters()} vs Dense={model_dense.count_parameters()}) "
            f"step: {dt_ms:.2f} ms (loss {losses[0]:.4f} -> {losses[-1]:.4f})"
        )

    def test_04_sleep_ewc_consolidation(self) -> None:
        cfg = agillm.QuantumDAOLMConfig(
            vocab_size=32, dim=32, n_layers=1, n_heads=2, n_kv_heads=1,
            max_seq_len=16, num_experts=4, top_k=2, use_tt_linear=True, tt_rank=8,
            use_graph_quantum_mask=True, local_window=8, seed=11,
        )
        model = agillm.QuantumDAOLM(cfg)
        opt = at.optim.YinYangEvo(model.parameters(), lr=3e-2)
        ewc = agillm.SleepEWCConsolidator(model, ewc_lambda=25.0)
        trainer = agillm.LLMTrainer(model, opt, max_grad_norm=1.0, ewc=ewc)

        # Domain A
        xa = [[(t + 1) % 16 for t in range(12)] for _ in range(2)]
        ya = [[(t + 2) % 16 for t in range(12)] for _ in range(2)]
        for _ in range(12):
            trainer.train_step(xa, ya)
        ewc.consolidate([(xa, ya)])
        self.assertTrue(any(float(np.sum(f.numpy())) > 0.0 for f in ewc.fisher))

        # Domain B continual adaptation with EWC active
        xb = [[16 + (t % 16) for t in range(12)] for _ in range(2)]
        yb = [[16 + ((t + 1) % 16) for t in range(12)] for _ in range(2)]
        loss_b_start = trainer.train_step(xb, yb)
        for _ in range(10):
            loss_b_end = trainer.train_step(xb, yb)
        self.assertLess(loss_b_end, loss_b_start)

    def test_05_formula_operator_parity_and_recursive_compression(self) -> None:
        rng = np.random.default_rng(303)
        M, D, K = 8, 32, 6
        x_np = rng.standard_normal((M, D)).astype(np.float32)
        a_np = rng.standard_normal((D,)).astype(np.float32) * 0.5
        b_np = rng.standard_normal((D,)).astype(np.float32) * 0.3
        w_np = rng.standard_normal((D,)).astype(np.float32)
        p_np = rng.standard_normal((D,)).astype(np.float32) * 0.5
        mw_np = rng.standard_normal((K, D)).astype(np.float32) * 0.4
        dy_np = rng.standard_normal((M, D)).astype(np.float32)

        # AGI-Torch FormulaOperator kernel
        x = at.tensor(x_np, requires_grad=True)
        a = at.tensor(a_np, requires_grad=True)
        b = at.tensor(b_np, requires_grad=True)
        w = at.tensor(w_np, requires_grad=True)
        p = at.tensor(p_np, requires_grad=True)
        mw = at.tensor(mw_np, requires_grad=True)
        y = at.F.formula_mix(x, a, b, w, p, mw)
        y.backward(at.tensor(dy_np))

        # PyTorch exact reference
        tx = torch.tensor(x_np, requires_grad=True)
        ta = torch.tensor(a_np, requires_grad=True)
        tb = torch.tensor(b_np, requires_grad=True)
        tw = torch.tensor(w_np, requires_grad=True)
        tp = torch.tensor(p_np, requires_grad=True)
        tmw = torch.tensor(mw_np, requires_grad=True)
        tz = ta * tx + tb * torch.sin(tw * tx + tp)
        ty = torch.zeros_like(tz)
        for k in range(K):
            sh = 0 if k == 0 else ((1 << (k - 1)) % D)
            ty = ty + tmw[k] * torch.roll(tz, shifts=-sh, dims=-1)
        ty.backward(torch.tensor(dy_np))

        self.assertLess(_max_abs_diff(y.numpy(), ty.detach().numpy()), 1e-4)
        self.assertLess(_max_abs_diff(x.grad.numpy(), tx.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(a.grad.numpy(), ta.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(b.grad.numpy(), tb.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(w.grad.numpy(), tw.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(p.grad.numpy(), tp.grad.numpy()), 1e-4)
        self.assertLess(_max_abs_diff(mw.grad.numpy(), tmw.grad.numpy()), 1e-4)

        # Recursive Formula LM vs Dense LM parameter compression & convergence
        cfg_formula = agillm.QuantumDAOLMConfig(
            vocab_size=64, dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
            max_seq_len=32, use_tt_linear=True, tt_rank=8,
            use_formula_operator=True, formula_hops=6, formula_depth=3,
            use_graph_quantum_mask=True, local_window=8, seed=19,
        )
        cfg_dense = agillm.QuantumDAOLMConfig(
            vocab_size=64, dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
            max_seq_len=32, num_experts=8, top_k=2, use_tt_linear=False,
            use_formula_operator=False, use_graph_quantum_mask=False, seed=19,
        )
        m_formula = agillm.QuantumDAOLM(cfg_formula)
        m_dense = agillm.QuantumDAOLM(cfg_dense)
        ratio = m_formula.count_parameters() / float(m_dense.count_parameters())
        self.assertLess(ratio, 0.25)  # >75% parameter reduction

        seqs = [[(i * 5 + t) % 64 for t in range(17)] for i in range(4)]
        xb = [s[:-1] for s in seqs]
        yb = [s[1:] for s in seqs]
        opt = at.optim.YinYangEvo(m_formula.parameters(), lr=2.5e-2, weight_decay=1e-3)
        trainer = agillm.LLMTrainer(m_formula, opt, max_grad_norm=1.0)
        losses = [trainer.train_step(xb, yb) for _ in range(18)]
        self.assertLess(losses[-1], losses[0] * 0.5)
        print(
            f"\n[AGI-LLM Formula] Params: {m_formula.count_parameters()} vs Dense {m_dense.count_parameters()} "
            f"({(1.0 - ratio) * 100:.1f}% smaller) | loss {losses[0]:.4f} -> {losses[-1]:.4f}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
