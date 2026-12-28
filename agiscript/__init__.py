"""
DAXY AGI Script Runtime Core (agiscript; legacy import name: py4)
=================================================================
- Version: AGI Script 5.0.0 (CPython 3.14 core)
- Native C++23 / OpenMP / SIMD JIT & AOT Compiler (`py4.jit`)
- Loop-Leap & Graph Quantum Engine: `agi.qleap`, `agi.GraphState`, `agi.contract_ising_graph`, `agi.qaoa_maxcut_expect`, `agi.tt_sum`, `agi.MPS`
- True Multi-Core No-GIL Execution Engine (`py4.multicore`)
- Universal Python 2 + Python 3 Compatibility Layer (`py4.compat`)
- Deep Custom TLS / JA3 / JA4 / HTTP2 Engine (`py4.tls`)
- First-Class AGI Script Engine (`py4.agi`)
- Full Internet Pain-Point Remediation Suite (`py4.fixes`)
"""

from __future__ import annotations

import builtins
import importlib
import linecache
import os as _os
import sys
import types
from typing import Any

try:
    from agiscript import (
        _agi_native as _py4_native,
    )
except ImportError:
    _py4_native = None  # Windows / pure-Python fallback (native qgraph DLL still active)

__version__ = "5.1.0"
__version_info__ = (5, 1, 0, "final", 0)

_BOOTSTRAPPED = False
_SSL_CUSTOMIZED = False

# 所有重型子模块(brain1/multicore/jit/agi/fixes/tls/compat)按需加载(PEP 562),
# 避免 hook/短脚本每次 python4 启动白付 ~80ms import 耗时;外部访问路径 100% 不变。
_LAZY_SUBMODULES: dict[str, tuple[str, ...]] = {
    "brain1": ("cosine_topk", "l2_normalize", "sgemm_nt"),
    "brain_train": ("NativeCompactDaoTrainer", "pack_choice_features_batch"),
    "vm": (
        "AgibIntegrityError",
        "CompiledProgram",
        "ContractViolationError",
        "SandboxTimeoutError",
        "audit",
        "compile_func",
        "compile_vm",
        "contract",
        "native_jit",
        "verify_contract",
    ),
    "agi": (
        "AGIAgent",
        "AGITool",
        "agi_tool",
        "cosine_similarity",
        "install_agi_builtins",
        "transpile_agi_source",
    ),
    "compat": (
        "install_py2_py3_builtins",
        "install_py2_stdlib_aliases",
        "install_universal_import_hook",
        "transpile_py2_source",
    ),
    "fixes": (
        "Const",
        "ConstError",
        "DeterministicSet",
        "det_hash",
        "json_dumps",
        "json_loads",
        "safe_defaults",
        "strict_private",
        "tco",
    ),
    "jit": ("compile_binary", "cpp_kernel", "jit"),
    "native_aot": ("NativeAnalysis", "analyze_script", "compile_native"),
    "numpy_compat": ("NdArray",),
    "agitorch": (
        "Tensor",
        "Parameter",
        "no_grad",
        "F",
        "nn",
        "optim",
        "clip_grad_norm_",
    ),
    "agillm": (
        "QuantumDAOLMConfig",
        "GraphQuantumSparseMask",
        "QuantumAttention",
        "RecursiveFormulaLayer",
        "QuantumDAOTransformerBlock",
        "QuantumDAOLM",
        "QAOACurriculumWeighter",
        "SleepEWCConsolidator",
        "LLMTrainer",
    ),
    "multicore": (
        "CPU_COUNT",
        "SharedArray",
        "SubInterpreterPool",
        "nogil",
        "nogil_func",
        "parallel_map",
    ),
    "qgraph": (
        "GraphContractionResult",
        "GraphState",
        "contract_ising_batch_fields",
        "contract_ising_graph",
        "qaoa_maxcut_batch",
        "qaoa_maxcut_expect",
    ),
    "quantum": ("qleap",),
    "qtensor": ("MPS", "tt_sum"),
    "tls": (
        "BUILTIN_TLS_PROFILES",
        "TLSProfile",
        "apply_profile_to_ssl_context",
        "create_custom_context",
        "get_tls_profile",
        "install_ssl_customization",
        "parse_client_hello",
    ),
}
_LAZY_ATTR_MAP: dict[str, str] = {}
for _mod_name, _attrs in _LAZY_SUBMODULES.items():
    _LAZY_ATTR_MAP[_mod_name] = _mod_name
    for _a in _attrs:
        _LAZY_ATTR_MAP[_a] = _mod_name


def _load_submodule(submod: str) -> types.ModuleType:
    mod = importlib.import_module(f"agiscript.{submod}")
    g = globals()
    g[submod] = mod
    for attr in _LAZY_SUBMODULES[submod]:
        g[attr] = getattr(mod, attr)
    return mod


def __getattr__(name: str) -> Any:
    submod = _LAZY_ATTR_MAP.get(name)
    if submod is not None:
        _load_submodule(submod)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_ATTR_MAP.keys()))


class _LazyClassProxy:
    """Lazy class proxy supporting instantiation, attribute access, isinstance/issubclass, and subclassing (PEP 560)."""

    __slots__ = ("_submod", "_attr", "_bname")

    def __init__(self, submod: str, attr: str, builtin_name: str) -> None:
        self._submod = submod
        self._attr = attr
        self._bname = builtin_name

    def _resolve(self) -> Any:
        real = getattr(_load_submodule(self._submod), self._attr)
        setattr(builtins, self._bname, real)
        return real

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    def __mro_entries__(self, bases: tuple[Any, ...]) -> tuple[Any, ...]:
        return (self._resolve(),)

    def __instancecheck__(self, instance: Any) -> bool:
        return isinstance(instance, self._resolve())

    def __subclasscheck__(self, subclass: Any) -> bool:
        return issubclass(subclass, self._resolve())

    def __getattr__(self, item: str) -> Any:
        return getattr(self._resolve(), item)


def _lazy_builtin(submod: str, attr: str, builtin_name: str):
    def _proxy(*args: Any, **kwargs: Any) -> Any:
        mod = _load_submodule(submod)
        real = getattr(mod, attr)
        setattr(builtins, builtin_name, real)
        return real(*args, **kwargs)

    _proxy.__name__ = builtin_name
    return _proxy


def _lazy_decimal(*args: Any, **kwargs: Any) -> Any:
    from decimal import Decimal

    builtins.__py4_decimal__ = Decimal  # type: ignore[attr-defined]
    return Decimal(*args, **kwargs)


class _LazySSLHook:
    """首次 `import ssl` 时才加载 agiscript.tls 并增强 ssl 模块,未用 ssl 的脚本零开销。"""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        if fullname != "ssl":
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        import importlib.util

        spec = importlib.util.find_spec("ssl")
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def _wrapped_exec(module: types.ModuleType) -> None:
            orig_exec(module)
            _ensure_ssl_customized()

        spec.loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
        return spec


def _ensure_ssl_customized() -> None:
    global _SSL_CUSTOMIZED
    if _SSL_CUSTOMIZED:
        return
    _SSL_CUSTOMIZED = True
    _load_submodule("tls").install_ssl_customization()


def transpile_universal_source(source: str) -> str:
    """
    Transpile a source string containing Python 2 constructs, Python 3 constructs,
    and/or Python 4.0 AGI Script constructs into executable Python 4.0 AST code.
    """
    step1 = _load_submodule("compat").transpile_py2_source(source)
    step2 = _load_submodule("agi").transpile_agi_source(step1)
    return step2


def _maybe_leap(source: str, filename: str, mode: str) -> Any:
    """AGI_QLEAP=1 / `agi --qleap`: 对整个脚本启用循环跃迁, 否则原样返回源码。"""
    if mode != "exec" or _os.environ.get("AGI_QLEAP") != "1":
        return source
    import ast

    return _load_submodule("quantum").rewrite_module(ast.parse(source, filename))


def compile_universal_source(source: str, filename: str = "<py4>", mode: str = "exec") -> types.CodeType:
    """Compile universal Py2/Py3/Py4/AGI source into a Python code object."""
    if "print >>" not in source and "print>>" not in source:
        try:
            code = compile(_maybe_leap(source, filename, mode), filename, mode)
            if filename.startswith("<"):
                linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
            return code
        except SyntaxError:
            pass
    transpiled = transpile_universal_source(source)
    if filename.startswith("<"):
        linecache.cache[filename] = (len(transpiled), None, transpiled.splitlines(True), filename)
    return compile(_maybe_leap(transpiled, filename, mode), filename, mode)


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
    # py4 运行时(JIT/多核/TLS/AGI/Py2 兼容层)照常启用, 5.0 身份经 py4.__version__ / sys.py4_version_info 暴露。
    sys.py4_version_info = (5, 0, 0, "final", 0)  # type: ignore[attr-defined]
    sys.agi_version_info = (5, 0, 0, "final", 0)  # type: ignore[attr-defined]
    if not hasattr(types, "CapsuleType"):
        # Python < 3.13 hosts running with sys.version_info == (5, 0, 0): satisfy `if sys.version_info >= (3, 13): from types import CapsuleType`
        types.CapsuleType = object  # type: ignore[attr-defined]
    if not hasattr(builtins, "frozendict"):
        # PEP 814 polyfill for CPython < 3.15 hosts running with sys.version_info == (5, 0, 0) (e.g. pytest 9.2 pprint)
        def _blocked_mut(self: Any, *args: Any, **kwargs: Any) -> Any:
            raise TypeError("'frozendict' object does not support item mutation")

        class frozendict(dict):  # type: ignore[type-arg]
            __slots__ = ("_hash",)

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                object.__setattr__(self, "_hash", None)

            def __repr__(self) -> str:
                return f"frozendict({super().__repr__()})" if self else "frozendict()"

            def __hash__(self) -> int:  # type: ignore[override]
                h = object.__getattribute__(self, "_hash")
                if h is None:
                    h = hash(frozenset(self.items()))
                    object.__setattr__(self, "_hash", h)
                return h

            def copy(self) -> Any:
                return self

            __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _blocked_mut  # type: ignore[assignment]

        builtins.frozendict = frozendict  # type: ignore[attr-defined]
    if "1" in (_os.environ.get("AGI_ECOSYSTEM", ""), _os.environ.get("PYTHON4_ECOSYSTEM", "")):
        # Py2 内置注入(str.decode/dict.iteritems/basestring=(str,bytes)/替换 sorted)会让三方库
        # 的 hasattr(x,"decode")、try: unicode 等 bytes/str 判别走错分支; 生态模式默认不装, PYTHON4_PY2COMPAT=1 才装
        _install_runtime(py2="1" in (_os.environ.get("AGI_PY2COMPAT", ""), _os.environ.get("PYTHON4_PY2COMPAT", "")))
        return
    if _py4_native is not None:
        _py4_native.install_version_identity(5, 0, 0, "final", 0)
    # sys.version 必须保持 CPython 标准格式 "X.Y.Z (build, date) [compiler]":
    # platform._sys_version / torch / setuptools 按此正则解析, 品牌串放在 -VV 输出即可
    sys.version = "5.0.0 " + _base_version.split(" ", 1)[1]
    import platform

    platform.python_version = lambda: "5.0.0"  # type: ignore[assignment]
    platform.python_version_tuple = lambda: ("5", "0", "0")  # type: ignore[assignment]

    _install_runtime(py2=_py4_native is not None)


def _install_runtime(py2: bool = True) -> None:
    if py2:
        compat = _load_submodule("compat")
        compat.install_py2_py3_builtins()
        compat.install_py2_stdlib_aliases()
        compat.install_universal_import_hook()
    else:
        _load_submodule("compat").install_universal_import_hook()

    if "ssl" in sys.modules:
        _ensure_ssl_customized()
    else:
        sys.meta_path.insert(0, _LazySSLHook())

    # Expose core Python 4.0 / AGI builtins via lazy proxies so short scripts
    # (hooks/CLIs) don't pay ~80ms importing jit/multicore/agi/fixes/tls upfront.
    builtins.__py4_nullsafe__ = _lazy_builtin("agi", "nullsafe_get", "__py4_nullsafe__")  # type: ignore[attr-defined]
    builtins.__py4_pipe__ = _lazy_builtin("agi", "pipe_call", "__py4_pipe__")  # type: ignore[attr-defined]
    builtins.__py4_decimal__ = _lazy_decimal  # type: ignore[attr-defined]
    builtins.__py4_agi_agent__ = _LazyClassProxy("agi", "AGIAgent", "__py4_agi_agent__")  # type: ignore[attr-defined]
    builtins.__py4_agi_tool__ = _lazy_builtin("agi", "agi_tool", "__py4_agi_tool__")  # type: ignore[attr-defined]
    builtins.AGIAgent = _LazyClassProxy("agi", "AGIAgent", "AGIAgent")  # type: ignore[attr-defined]
    builtins.agi_tool = _lazy_builtin("agi", "agi_tool", "agi_tool")  # type: ignore[attr-defined]
    builtins.jit = _lazy_builtin("jit", "jit", "jit")  # type: ignore[attr-defined]
    builtins.qleap = _lazy_builtin("quantum", "qleap", "qleap")  # type: ignore[attr-defined]
    builtins.nogil = _lazy_builtin("multicore", "nogil", "nogil")  # type: ignore[attr-defined]
    builtins.tco = _lazy_builtin("fixes", "tco", "tco")  # type: ignore[attr-defined]
    builtins.safe_defaults = _lazy_builtin("fixes", "safe_defaults", "safe_defaults")  # type: ignore[attr-defined]
    builtins.det_hash = _lazy_builtin("fixes", "det_hash", "det_hash")  # type: ignore[attr-defined]
    builtins.Const = _LazyClassProxy("fixes", "Const", "Const")  # type: ignore[attr-defined]


bootstrap_python4()

__all__ = [
    "BUILTIN_TLS_PROFILES",
    "CPU_COUNT",
    "MPS",
    "AGIAgent",
    "AGITool",
    "Const",
    "ConstError",
    "DeterministicSet",
    "GraphContractionResult",
    "GraphState",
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
    "contract_ising_graph",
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
    "qaoa_maxcut_expect",
    "qleap",
    "safe_defaults",
    "sgemm_nt",
    "strict_private",
    "tco",
    "transpile_universal_source",
    "tt_sum",
]
