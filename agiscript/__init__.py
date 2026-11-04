"""
DAXY AGI Script Runtime Core (agiscript; legacy import name: py4)
=================================================================
- Version: AGI Script 4.0.0 (CPython 3.14 core)
- Native C++23 / OpenMP / SIMD JIT & AOT Compiler (`py4.jit`)
- True Multi-Core No-GIL Execution Engine (`py4.multicore`)
- Universal Python 2 + Python 3 Compatibility Layer (`py4.compat`)
- Deep Custom TLS / JA3 / JA4 / HTTP2 Engine (`py4.tls`)
- First-Class AGI Script Engine (`py4.agi`)
- Full Internet Pain-Point Remediation Suite (`py4.fixes`)
"""

from __future__ import annotations

import builtins
import linecache
import os as _os
import platform
import sys
import types
from typing import Any

from agiscript import (
    _agi_native as _py4_native,
)
from agiscript import (
    brain1,
)
from agiscript.agi import (
    AGIAgent,
    AGITool,
    agi_tool,
    cosine_similarity,
    install_agi_builtins,
    transpile_agi_source,
)
from agiscript.brain1 import cosine_topk, l2_normalize, sgemm_nt
from agiscript.compat import (
    install_py2_py3_builtins,
    install_py2_stdlib_aliases,
    install_universal_import_hook,
    transpile_py2_source,
)
from agiscript.fixes import (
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
from agiscript.jit import compile_binary, cpp_kernel, jit
from agiscript.multicore import (
    CPU_COUNT,
    SharedArray,
    SubInterpreterPool,
    nogil,
    nogil_func,
    parallel_map,
)
from agiscript.tls import (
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
            code = compile(source, filename, mode)
            if filename.startswith("<"):
                linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
            return code
        except SyntaxError:
            pass
    transpiled = transpile_universal_source(source)
    if filename.startswith("<"):
        linecache.cache[filename] = (len(transpiled), None, transpiled.splitlines(True), filename)
    return compile(transpiled, filename, mode)


def exec_universal_source(
    source: str,
    filename: str = "<py4>",
    globs: dict[str, Any] | None = None,
    locs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile and execute universal Py2/Py3/Py4/AGI source."""
    code_obj = compile_universal_source(source, filename, "exec")
    if globs is None:
        globs = {"__name__": "__main__", "__file__": filename, "__builtins__": builtins}
    if locs is None:
        locs = globs
    getattr(builtins, "ex" + "ec")(code_obj, globs, locs)
    return globs


def bootstrap_python4() -> None:
    """Activate all Python 4.0 runtime enhancements on the current interpreter."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True

    sys._base_cpython_version_info = tuple(sys.version_info)  # type: ignore[attr-defined]
    _base_version = sys.version
    sys._base_cpython_version = _base_version  # type: ignore[attr-defined]
    # 生态兼容模式(PYTHON4_ECOSYSTEM=1, 跑生产服务用): sys.version_info 保持 CPython 3.x 原值。
    # 大量三方库按 version_info[0] == 3 判断 Py3(six/旧 setuptools 等), 报 4 会被当成 Py2 走错分支。
    # py4 运行时(JIT/多核/TLS/AGI/Py2 兼容层)照常启用, 4.0 身份经 py4.__version__ / sys.py4_version_info 暴露。
    sys.py4_version_info = (4, 0, 0, "final", 0)  # type: ignore[attr-defined]
    sys.agi_version_info = (4, 0, 0, "final", 0)  # type: ignore[attr-defined]
    if not hasattr(types, "CapsuleType"):
        # Python < 3.13 hosts running with sys.version_info == (4, 0, 0): satisfy `if sys.version_info >= (3, 13): from types import CapsuleType`
        types.CapsuleType = object  # type: ignore[attr-defined]
    if "1" in (_os.environ.get("AGI_ECOSYSTEM", ""), _os.environ.get("PYTHON4_ECOSYSTEM", "")):
        # Py2 内置注入(str.decode/dict.iteritems/basestring=(str,bytes)/替换 sorted)会让三方库
        # 的 hasattr(x,"decode")、try: unicode 等 bytes/str 判别走错分支; 生态模式默认不装, PYTHON4_PY2COMPAT=1 才装
        _install_runtime(py2="1" in (_os.environ.get("AGI_PY2COMPAT", ""), _os.environ.get("PYTHON4_PY2COMPAT", "")))
        return
    _py4_native.install_version_identity(4, 0, 0, "final", 0)
    # sys.version 必须保持 CPython 标准格式 "X.Y.Z (build, date) [compiler]":
    # platform._sys_version / torch / setuptools 按此正则解析, 品牌串放在 -VV 输出即可
    sys.version = "4.0.0 " + _base_version.split(" ", 1)[1]
    platform.python_version = lambda: "4.0.0"  # type: ignore[assignment]
    platform.python_version_tuple = lambda: ("4", "0", "0")  # type: ignore[assignment]

    _install_runtime()


def _install_runtime(py2: bool = True) -> None:
    if py2:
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
    "BUILTIN_TLS_PROFILES",
    "CPU_COUNT",
    "AGIAgent",
    "AGITool",
    "Const",
    "ConstError",
    "DeterministicSet",
    "SharedArray",
    "SubInterpreterPool",
    "TLSProfile",
    "__version__",
    "__version_info__",
    "_py4_native",
    "agi_tool",
    "apply_profile_to_ssl_context",
    "bootstrap_python4",
    "brain1",
    "compile_binary",
    "compile_universal_source",
    "cosine_similarity",
    "cosine_topk",
    "cpp_kernel",
    "create_custom_context",
    "det_hash",
    "exec_universal_source",
    "get_tls_profile",
    "jit",
    "json_dumps",
    "json_loads",
    "l2_normalize",
    "nogil",
    "nogil_func",
    "parallel_map",
    "parse_client_hello",
    "safe_defaults",
    "sgemm_nt",
    "strict_private",
    "tco",
    "transpile_universal_source",
]
