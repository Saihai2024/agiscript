"""
DAXY Python 4.0 Runtime Core (py4)
==================================
- Version: Python 4.0.0
- Native C++23 / OpenMP / SIMD JIT & AOT Compiler (`py4.jit`)
- True Multi-Core No-GIL Execution Engine (`py4.multicore`)
- Universal Python 2 + Python 3 Compatibility Layer (`py4.compat`)
- Deep Custom TLS / JA3 / JA4 / HTTP2 Engine (`py4.tls`)
- First-Class AGI Script Engine (`py4.agi`)
- Full Internet Pain-Point Remediation Suite (`py4.fixes`)
"""

from __future__ import annotations

import builtins
import platform
import sys
import types
from typing import Any, Dict, Optional

from py4 import _py4_native
from py4.agi import (
    AGIAgent,
    AGITool,
    agi_tool,
    cosine_similarity,
    install_agi_builtins,
    transpile_agi_source,
)
from py4.compat import (
    install_py2_py3_builtins,
    install_py2_stdlib_aliases,
    install_universal_import_hook,
    transpile_py2_source,
)
from py4.fixes import (
    Const,
    ConstError,
    DeterministicSet,
    det_hash,
    json_dumps,
    json_loads,
    safe_defaults,
    strict_private,
    tco,
)
from py4.jit import compile_binary, cpp_kernel, jit
from py4.multicore import CPU_COUNT, SharedArray, SubInterpreterPool, nogil, nogil_func, parallel_map
from py4.tls import (
    BUILTIN_TLS_PROFILES,
    TLSProfile,
    apply_profile_to_ssl_context,
    create_custom_context,
    get_tls_profile,
    install_ssl_customization,
    parse_client_hello,
)

__version__ = "4.0.0"
__version_info__ = (4, 0, 0, "final", 0)

_BOOTSTRAPPED = False


def transpile_universal_source(source: str) -> str:
    """
    Transpile a source string containing Python 2 constructs, Python 3 constructs,
    and/or Python 4.0 AGI Script constructs into executable Python 4.0 AST code.
    """
    step1 = transpile_py2_source(source)
    step2 = transpile_agi_source(step1)
    return step2


def compile_universal_source(source: str, filename: str = "<py4>", mode: str = "exec") -> types.CodeType:
    """Compile universal Py2/Py3/Py4/AGI source into a Python code object."""
    needs_agi = any(tok in source for tok in ("|>", "?.", "agent ", "tool def ", "pfor "))
    if not needs_agi:
        try:
            return compile(source, filename, mode)
        except SyntaxError:
            pass
    transpiled = transpile_universal_source(source)
    return compile(transpiled, filename, mode)


def exec_universal_source(
    source: str,
    filename: str = "<py4>",
    globs: Optional[Dict[str, Any]] = None,
    locs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile and execute universal Py2/Py3/Py4/AGI source."""
    code_obj = compile_universal_source(source, filename, "exec")
    if globs is None:
        globs = {"__name__": "__main__", "__file__": filename, "__builtins__": builtins}
    if locs is None:
        locs = globs
    exec(code_obj, globs, locs)
    return globs


def bootstrap_python4() -> None:
    """Activate all Python 4.0 runtime enhancements on the current interpreter."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True

    sys._base_cpython_version_info = tuple(sys.version_info)  # type: ignore[attr-defined]
    _py4_native.install_version_identity(4, 0, 0, "final", 0)
    platform.python_version = lambda: "4.0.0"  # type: ignore[assignment]
    platform.python_version_tuple = lambda: ("4", "0", "0")  # type: ignore[assignment]

    install_py2_py3_builtins()
    install_py2_stdlib_aliases()
    install_agi_builtins()
    install_ssl_customization()
    install_universal_import_hook()

    # Expose core Python 4.0 decorators in builtins for zero-import convenience
    builtins.jit = jit  # type: ignore[attr-defined]
    builtins.nogil = nogil  # type: ignore[attr-defined]
    builtins.tco = tco  # type: ignore[attr-defined]
    builtins.safe_defaults = safe_defaults  # type: ignore[attr-defined]
    builtins.det_hash = det_hash  # type: ignore[attr-defined]
    builtins.Const = Const  # type: ignore[attr-defined]


bootstrap_python4()

__all__ = [
    "__version__",
    "__version_info__",
    "bootstrap_python4",
    "transpile_universal_source",
    "compile_universal_source",
    "exec_universal_source",
    "jit",
    "cpp_kernel",
    "compile_binary",
    "nogil",
    "nogil_func",
    "parallel_map",
    "SubInterpreterPool",
    "SharedArray",
    "CPU_COUNT",
    "TLSProfile",
    "BUILTIN_TLS_PROFILES",
    "get_tls_profile",
    "create_custom_context",
    "apply_profile_to_ssl_context",
    "parse_client_hello",
    "AGIAgent",
    "AGITool",
    "agi_tool",
    "cosine_similarity",
    "tco",
    "safe_defaults",
    "det_hash",
    "DeterministicSet",
    "Const",
    "ConstError",
    "strict_private",
    "json_loads",
    "json_dumps",
    "_py4_native",
]
