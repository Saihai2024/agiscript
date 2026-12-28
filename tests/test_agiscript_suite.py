"""
Comprehensive Verification Suite for DAXY AGI Script (tests/test_agiscript_suite.py)
"""

from __future__ import annotations

import platform
import ssl
import struct
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import agiscript as py4


def _top_level_cpu_work(n: int) -> int:
    s = 0
    for i in range(n):
        s += (i * i) ^ (i + 7)
    return s


class TestPython4Suite(unittest.TestCase):
    def test_01_version_identity(self) -> None:
        """Verify 5.0.0 version identity across sys and platform."""
        self.assertEqual(sys.version_info.major, 5)
        self.assertEqual(sys.version_info.minor, 0)
        self.assertEqual(sys.version_info.micro, 0)
        self.assertEqual(tuple(sys.version_info[:3]), (5, 0, 0))
        self.assertTrue(sys.version.startswith("5.0.0"))
        self.assertEqual(sys.hexversion, 0x050000F0)
        self.assertEqual(platform.python_version(), "5.0.0")
        self.assertEqual(platform.python_version_tuple(), ("5", "0", "0"))

    def test_02_cpp23_jit_and_native_kernels(self) -> None:
        """Verify @py4.jit AST-to-C++23 compiler and _py4_native C++23 OpenMP kernels."""

        @py4.jit(parallel=True)
        def count_primes_jit(limit: int) -> int:
            count = 0
            for n in range(2, limit + 1):
                is_p = 1
                i = 2
                while i * i <= n:
                    if n % i == 0:
                        is_p = 0
                        break
                    i += 1
                count += is_p
            return count

        # π(100000) == 9592
        res_jit = count_primes_jit(100_000)
        res_cpp = py4._py4_native.prime_count_cpp(100_000, 0)
        res_sieve = py4._py4_native.prime_sieve_cpp(100_000)
        self.assertEqual(res_jit, 9592)
        self.assertEqual(res_cpp, 9592)
        self.assertEqual(res_sieve, 9592)

        # Mandelbrot & Monte Carlo Pi
        m_iters = py4._py4_native.mandelbrot_cpp(200, 200, 128, 0)
        self.assertGreater(m_iters, 500_000)
        pi_est = py4._py4_native.monte_carlo_pi_cpp(5_000_000, 0, 42)
        self.assertAlmostEqual(pi_est, 3.14159, places=2)

        # Matrix multiplication f64
        n = 32
        mat_a = struct.pack(f"{n * n}d", *[float(i % 7 + 1) for i in range(n * n)])
        mat_b = struct.pack(f"{n * n}d", *[float((i * 3) % 5 + 1) for i in range(n * n)])
        out_bytes = py4._py4_native.matmul_f64_cpp(mat_a, mat_b, n, 4)
        out_vals = struct.unpack(f"{n * n}d", out_bytes)
        self.assertEqual(len(out_vals), n * n)
        # Verify row 0 col 0 manually
        a_row0 = [float(i % 7 + 1) for i in range(n)]
        b_col0 = [float(((k * n) * 3) % 5 + 1) for k in range(n)]
        expected_00 = sum(x * y for x, y in zip(a_row0, b_col0))
        self.assertAlmostEqual(out_vals[0], expected_00, places=6)

    def test_03_nogil_multicore_and_shared_memory(self) -> None:
        """Verify true multi-core execution (nogil, parallel_map, SharedArray)."""
        with py4.nogil() as cores:
            self.assertGreaterEqual(cores, 1)
            inputs = [50_000 + i * 100 for i in range(8)]
            results = py4.parallel_map(_top_level_cpu_work, inputs, workers=4)
            expected = [_top_level_cpu_work(x) for x in inputs]
            self.assertEqual(results, expected)

        with py4.SharedArray(16, dtype="float64") as shm_arr:
            for i in range(16):
                shm_arr[i] = i * 2.5
            self.assertEqual(shm_arr[4], 10.0)
            self.assertEqual(len(shm_arr.to_list()), 16)

    def test_04_universal_python2_and_python3_compatibility(self) -> None:
        """Verify Python 2 syntax, built-ins, dict C-API methods, and stdlib modules run seamlessly."""
        py2_code = """
import urllib2, urlparse, httplib, ConfigParser, cPickle, StringIO, cStringIO, Queue, SocketServer
import cookielib, Cookie, HTMLParser, UserDict, thread, commands, md5, sha

buf = StringIO.StringIO()
print >>buf, "hello", "python2", 42L
captured = buf.getvalue().strip()

d = {"alpha": 10, "beta": 20}
has_a = d.has_key("alpha")
items_list = sorted(list(d.iteritems()))
keys_list = sorted(list(d.iterkeys()))
vals_list = sorted(list(d.itervalues()))

# Octal 0755, inequality <>, backtick repr, unicode u"...", str.decode, bytes.encode
perm = 0755
fracs = [0.05, 1e05, 10.0755, 1e-05, 1E+05]
long_oct = 0755L
neq = (10 <> 20)
bt = `123`
s_decoded = " already_str ".decode("utf-8").strip()
b_encoded = b"raw_bytes".encode("utf-8")

# except E, e and raise E, msg
caught_msg = ""
try:
    raise ValueError, "legacy_py2_error"
except ValueError, err:
    caught_msg = str(err)

# xrange, cmp, sorted(cmp=...)
xr_sum = sum(xrange(10))
desc = sorted([1, 5, 3, 2, 4], cmp=lambda a, b: b - a)

# exec statement in dict
ns = {}
exec "dyn_val = 777" in ns
"""
        globs = py4.exec_universal_source(py2_code, "<py2_compat_test>")
        self.assertEqual(globs["captured"], "hello python2 42")
        self.assertTrue(globs["has_a"])
        self.assertEqual(globs["items_list"], [("alpha", 10), ("beta", 20)])
        self.assertEqual(globs["keys_list"], ["alpha", "beta"])
        self.assertEqual(globs["vals_list"], [10, 20])
        self.assertEqual(globs["perm"], 0o755)
        self.assertEqual(globs["fracs"], [0.05, 1e05, 10.0755, 1e-05, 1e05])
        self.assertEqual(globs["long_oct"], 0o755)
        self.assertTrue(globs["neq"])
        self.assertEqual(globs["bt"], "123")
        self.assertEqual(globs["s_decoded"], "already_str")
        self.assertEqual(globs["b_encoded"], b"raw_bytes")
        self.assertEqual(globs["caught_msg"], "legacy_py2_error")
        self.assertEqual(globs["xr_sum"], 45)
        self.assertEqual(globs["desc"], [5, 4, 3, 2, 1])
        self.assertEqual(globs["ns"]["dyn_val"], 777)

    def test_05_py2_module_import_hook(self) -> None:
        """Verify importing a .py file containing Python 2 syntax works via import hook."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mod_path = Path(tmpdir) / "legacy_py2_pkg.py"
            mod_path.write_text(
                'def greet(name):\n'
                '    try:\n'
                '        if name <> "":\n'
                '            return "Hi " + `name` + " octal=" + str(010)\n'
                '    except Exception, e:\n'
                '        return str(e)\n',
                encoding="utf-8",
            )
            sys.path.insert(0, tmpdir)
            try:
                import legacy_py2_pkg  # type: ignore[import-not-found]

                self.assertEqual(legacy_py2_pkg.greet("AGI"), "Hi 'AGI' octal=8")
            finally:
                sys.path.remove(tmpdir)

    def test_06_custom_tls_ja3_ja4_engine(self) -> None:
        """Verify custom TLS ClientHello wire packet construction, JA3/JA4 roundtrip, and ssl.SSLContext enhancement."""
        custom_ja3 = "771,4865-4866-4867-49195-49199,0-23-65281-10-11-35-16-5-13-51-45-43,29-23-24,0"
        prof = py4.TLSProfile.from_ja3(custom_ja3, name="custom_test", grease=True)
        self.assertEqual(prof.ja3_string(), custom_ja3)

        # Build wire ClientHello with GREASE enabled and parse it back
        wire_pkt = prof.build_client_hello("daxy.ai", seed=1080)
        parsed = py4.parse_client_hello(wire_pkt)
        self.assertEqual(parsed["sni"], "daxy.ai")
        self.assertEqual(parsed["alpn"], ["h2", "http/1.1"])
        self.assertTrue(parsed["has_grease"])
        # Even with GREASE injected on the wire, parsed JA3 string & hash match custom_ja3!
        self.assertEqual(parsed["ja3_string"], custom_ja3)
        self.assertEqual(parsed["ja3_hash"], prof.ja3_hash())
        self.assertTrue(parsed["ja4"].startswith("t13d"))

        # Test standard library ssl.SSLContext integration
        ctx = ssl.create_custom_context("chrome_154_yama", seed=2026)
        ja3_info = ctx.get_ja3()  # type: ignore[attr-defined]
        self.assertIn("chrome_154_yama", ja3_info["profile"])
        ctx.set_extension_order([0, 16, 10, 11, 13, 43, 51])  # type: ignore[attr-defined]
        wire2 = ctx.build_client_hello("saihai2024.github.io")  # type: ignore[attr-defined]
        parsed2 = py4.parse_client_hello(wire2)
        non_grease_exts = [e for e in parsed2["raw_extensions"] if not py4.tls.is_grease_value(e)]
        self.assertEqual(non_grease_exts, [0, 16, 10, 11, 13, 43, 51])

    def test_07_agi_script_features(self) -> None:
        """Verify AGI Script syntax: agent, tool def, pipe |>, null-safe ?., and exact decimal 0.1d."""
        agi_code = """
agent CodeAnalyst:
    goal = "Analyze repository performance"

    tool def compute_score(self, complexity: int, coverage: float) -> float:
        \"\"\"Calculate quality score from complexity and coverage.\"\"\"
        return round(coverage * 100.0 - complexity * 1.5, 2)

analyst = CodeAnalyst()
schemas = analyst.tool_schemas()
score = analyst.think("Evaluate module", action="compute_score", complexity=10, coverage=0.95)
ledger_digest = analyst.ledger_hash()

# Pipe operator |>
piped_val = [1, 2, 3, 4, 5] |> sum |> (lambda x: x * 10)

# Null-safe navigation ?.
profile_data = {"user": {"name": "Daxy", "meta": None}}
found_name = profile_data?.user?.name
missing_field = profile_data?.user?.meta?.non_existent?.deep

# Exact decimal literal 0.1d + 0.2d == 0.3d
exact_eq = (0.1d + 0.2d == 0.3d)
exact_val = 0.1d + 0.2d
"""
        ns = py4.exec_universal_source(agi_code, "<agi_script_test>")
        self.assertEqual(len(ns["schemas"]), 1)
        self.assertEqual(ns["schemas"][0]["name"], "compute_score")
        self.assertEqual(ns["score"], 80.0)
        self.assertEqual(len(ns["ledger_digest"]), 64)
        self.assertEqual(ns["piped_val"], 150)
        self.assertEqual(ns["found_name"], "Daxy")
        self.assertIsNone(ns["missing_field"])
        self.assertTrue(ns["exact_eq"])
        self.assertEqual(ns["exact_val"], Decimal("0.3"))

    def test_08_pain_point_remediations(self) -> None:
        """Verify @tco, @safe_defaults, cross-process det_hash, Const, @strict_private, and JSON5."""
        # 1. Tail Call Optimization (@tco) at 50,000 depth without RecursionError
        @py4.tco
        def sum_down(n: int, acc: int = 0) -> int:
            if n <= 0:
                return acc
            return sum_down(n - 1, acc + n)

        self.assertEqual(sum_down(50_000), 50_000 * 50_001 // 2)

        # 2. Safe Mutable Defaults (@safe_defaults)
        sd_ns = py4.exec_universal_source(
            "@safe_defaults\n"
            "def append_tag(tag: str, tags: list = []) -> list:\n"
            "    tags.append(tag)\n"
            "    return tags\n"
        )
        append_tag = sd_ns["append_tag"]
        self.assertEqual(append_tag("v1"), ["v1"])
        self.assertEqual(append_tag("v2"), ["v2"])  # Not ['v1', 'v2']!

        # 3. Cross-process deterministic hash regardless of PYTHONHASHSEED
        env1 = {**subprocess.os.environ, "PYTHONHASHSEED": "1"}
        env2 = {**subprocess.os.environ, "PYTHONHASHSEED": "99999"}
        py4_bin = str(Path(__file__).resolve().parent.parent / "bin" / "agi")
        h1 = subprocess.check_output(
            [py4_bin, "-c", "import py4; print(py4.det_hash('daxy_weights_v4'))"],
            env=env1,
            text=True,
        ).strip()
        h2 = subprocess.check_output(
            [py4_bin, "-c", "import py4; print(py4.det_hash('daxy_weights_v4'))"],
            env=env2,
            text=True,
        ).strip()
        self.assertEqual(h1, h2)

        # 4. True Const & @strict_private
        c = py4.Const()
        c.MAX_CORES = 16
        with self.assertRaises(py4.ConstError):
            c.MAX_CORES = 32

        @py4.strict_private
        class Vault:
            def __init__(self, secret: str) -> None:
                self.__secret = secret

            def reveal(self) -> str:
                return self.__secret

        v = Vault("top_secret_key")
        self.assertEqual(v.reveal(), "top_secret_key")
        with self.assertRaises(PermissionError):
            _ = v._Vault__secret  # type: ignore[attr-defined]

        # 5. JSON5 comments, trailing commas, and rich types
        raw_json5 = """
        {
            // Comment line
            "project": "python4.0",
            "tags": ["cpp23", "nogil", "tls",], /* trailing comma */
        }
        """
        parsed = py4.json_loads(raw_json5)
        self.assertEqual(parsed["project"], "python4.0")
        self.assertEqual(parsed["tags"], ["cpp23", "nogil", "tls"])

        @dataclass
        class BuildArtifact:
            name: str
            created: datetime
            features: py4.DeterministicSet

        art = BuildArtifact(
            name="python4.0",
            created=datetime(2026, 10, 23, 12, 0, tzinfo=UTC),
            features=py4.DeterministicSet(["jit", "nogil"]),
        )
        dumped = py4.json_dumps(art)
        self.assertIn('"2026-10-23T12:00:00+00:00"', dumped)

    def test_09_aot_standalone_binary_compiler(self) -> None:
        """Verify `python4 --compile-binary` compiles a script into a standalone native ELF binary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "hello_py4.py"
            bin_file = Path(tmpdir) / "hello_py4_bin"
            src_file.write_text(
                'import sys\n'
                'print "Compiled binary running on Python", sys.version_info.major, "|>", ([10, 20, 30] |> sum)\n',
                encoding="utf-8",
            )
            built = py4.compile_binary(src_file, bin_file)
            self.assertTrue(built.exists())
            out = subprocess.check_output([str(built)], text=True).strip()
            self.assertEqual(out, "Compiled binary running on Python 5 |> 60")

    def test_10_brain1_primitive(self) -> None:
        """Verify agiscript.brain1 load/forward/decide over a bundle, native kernel == numpy reference."""
        import json

        import numpy as np

        import agiscript.brain1 as b1

        b1._dao()
        from daxy_dao.brain1.real_core import (
            TIERS,
            CoreSpec,
            encode_features,
            numpy_forward,
            weights_digest,
        )
        from daxy_dao.brain1.trajectory_extractor import (
            HISTORY_K,
            MAX_TOKENS,
            features_from_api_messages,
        )

        vocab = ["<S>", "OTHER", "Bash", "Edit", "END_TURN", "Grep", "Read"]
        spec = CoreSpec(tier="tiny", n_actions=len(vocab), hist_k=HISTORY_K, **TIERS["tiny"])
        H, H2, d_in = spec.d_hidden, spec.d_hidden // 2, HISTORY_K * spec.d_hist + 30 + 2 * spec.d_text
        shapes = {"hist_emb": (len(vocab), spec.d_hist), "tok_emb": (spec.buckets + 1, spec.d_text), "W1": (d_in, H),
                  "b1": (H,), "W2": (H, H), "b2": (H,), "Wa": (H, len(vocab)), "ba": (len(vocab),),
                  "fail_act_emb": (len(vocab), 8), "Wf_z": (H, H2), "Wf_a": (8, H2), "bf1": (H2,), "wf2": (H2,),
                  "bf2": ()}
        rng = np.random.default_rng(7)
        w = {k: rng.normal(0, 0.2, s).astype(np.float32) for k, s in shapes.items()}
        w["tok_emb"][0] = 0
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "w.npz", **w)
            man = {"bundleId": "agi-test", "artifactDigest": weights_digest(w), "datasetId": "ds", "temperature": 1.2,
                   "weightsFile": "w.npz", "spec": spec.to_dict(), "actionVocab": vocab,
                   "gateG1": {"verdict": "PASS"}, "abstain": {"threshold": 0.99, "precision": 0.9, "coverage": 0.1}}
            (Path(d) / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
            core = b1.load(d)
        self.assertEqual(core.bundle_id, "agi-test")
        msgs = [{"role": "user", "content": "请读一下 src/a.py 看看"}]
        feats = [features_from_api_messages(msgs)] * 3
        out = core.forward(feats)
        ref = numpy_forward(w, spec, encode_features(feats, vocab, MAX_TOKENS), 1.2)
        self.assertEqual(out["action_probs"].shape, (3, len(vocab)))
        np.testing.assert_allclose(out["action_probs"], ref["action_probs"], atol=2e-5)
        dec = core.decide(msgs, cwd=tempfile.gettempdir())
        self.assertIn(dec["action"], vocab)
        self.assertIsNone(core.decide([]))
        self.assertIsInstance(b1.native_enabled(), bool)

    def test_11_zerocopy_array_jit_and_flock(self) -> None:
        """Verify @agi.jit zero-copy NumPy/Buffer array kernels (SIMD reduction & in-place mutation)."""
        import numpy as np

        @py4.jit(parallel=True)
        def vec_dot_f32(a: "float32*", b: "float32*", n: int) -> float:
            acc = 0.0
            for i in range(n):
                acc += a[i] * b[i]
            return acc

        @py4.jit(parallel=True)
        def vec_saxpy_inplace(y: "float32*", x: "float32*", alpha: float, n: int) -> None:
            for i in range(n):
                y[i] = y[i] + alpha * x[i]

        rng = np.random.default_rng(2026)
        a = rng.standard_normal(4096, dtype=np.float32)
        b = rng.standard_normal(4096, dtype=np.float32)
        got_dot = vec_dot_f32(a, b, len(a))
        expected_dot = float(np.dot(a, b))
        self.assertAlmostEqual(got_dot, expected_dot, places=2)

        y = a.copy()
        vec_saxpy_inplace(y, b, 2.5, len(y))
        np.testing.assert_allclose(y, a + 2.5 * b, atol=1e-5)

        # Non-contiguous strided views must raise ValueError instead of silently reading wrong memory
        with self.assertRaises(ValueError):
            vec_dot_f32(a[::2], b[::2], len(a) // 2)

    def test_12_native_vector_primitives(self) -> None:
        """Verify C++23/OpenMP SIMD l2_normalize, sgemm_nt, and cosine_topk primitives."""
        import numpy as np

        rng = np.random.default_rng(42)
        corpus = rng.standard_normal((512, 64), dtype=np.float32)
        queries = rng.standard_normal((4, 64), dtype=np.float32)

        normed = py4.l2_normalize(corpus)
        row_norms = np.linalg.norm(normed, axis=1)
        np.testing.assert_allclose(row_norms, np.ones(512, dtype=np.float32), atol=1e-5)

        prod = py4.sgemm_nt(queries, corpus)
        np.testing.assert_allclose(prod, queries @ corpus.T, atol=1e-4)

        scores, indices = py4.cosine_topk(queries, corpus, k=5)
        self.assertEqual(scores.shape, (4, 5))
        self.assertEqual(indices.shape, (4, 5))

        q_norm = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        c_norm = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
        ref_sims = q_norm @ c_norm.T
        ref_idx = np.argsort(-ref_sims, axis=1)[:, :5]
        ref_scores = np.take_along_axis(ref_sims, ref_idx, axis=1)
        np.testing.assert_array_equal(indices, ref_idx)
        np.testing.assert_allclose(scores, ref_scores, atol=1e-5)

        # Single query 1D vector fast path
        s1, i1 = py4.cosine_topk(queries[0], corpus, k=5)
        np.testing.assert_array_equal(i1, ref_idx[0])
        np.testing.assert_allclose(s1, ref_scores[0], atol=1e-5)

    def test_13_daemon_comm_protection(self) -> None:
        """Verify agi binary automatically sets /proc/self/comm != bare 'agi' to prevent earlyoom false kills."""
        agi_bin = str(Path(__file__).resolve().parent.parent / "bin" / "agi")
        comm_default = subprocess.check_output(
            [agi_bin, "-c", "import agiscript as agi; print(agi._py4_native.get_proc_comm())"],
            text=True,
        ).strip()
        self.assertEqual(comm_default, "agi-exec")
        self.assertNotEqual(comm_default, "agi")

        env_custom = {**subprocess.os.environ, "AGI_COMM": "daxy-daemon"}
        comm_custom = subprocess.check_output(
            [agi_bin, "-c", "import agiscript as agi; print(agi._py4_native.get_proc_comm())"],
            env=env_custom,
            text=True,
        ).strip()
        self.assertEqual(comm_custom, "daxy-daemon")

    def test_14_cli_stdin_heredoc_and_args(self) -> None:
        """Verify `agi - <arg1> <arg2> <<'EOF'` reads source from stdin and passes sys.argv[1:]."""
        agi_bin = str(Path(__file__).resolve().parent.parent / "bin" / "agi")
        src = "import sys\nval = 10 |> (lambda x: x + 5)\nprint(sys.argv[0], sys.argv[1], val)\n"
        out = subprocess.check_output(
            [agi_bin, "-", '{"prompt":"hello"}'],
            input=src,
            text=True,
        ).strip()
        self.assertEqual(out, '- {"prompt":"hello"} 15')

    def test_15_multiline_string_preservation(self) -> None:
        """Verify multi-line triple-quoted strings (HTML/JS backticks, ?., 20d, 023) are never corrupted."""
        raw_js = (
            '  document.querySelectorAll(`.sub-panel[data-group="${group}"]`);\n'
            "  const x = obj?.prop || '20d 2D 007x023 <> 123L';\n"
            "  // agent Demo:\n"
        )
        src = f'HTML = r"""\n{raw_js}"""\nres = 10 |> (lambda v: v * 2)\n'
        globs = py4.exec_universal_source(src, "<multiline_js_test>")
        self.assertEqual(globs["res"], 20)
        self.assertEqual(globs["HTML"].strip(), raw_js.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
