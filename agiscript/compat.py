"""
Python 4.0 Universal Python 2 + Python 3 Compatibility Engine (py4.compat)
==========================================================================
Bridges the 15-year Python 2 / Python 3 schism so that Python 2.7 code,
Python 3.x code, and Python 4.0 code run side-by-side in the same interpreter:
- C-API level injection of `dict.iteritems`, `dict.iterkeys`, `dict.itervalues`,
  `dict.has_key`, `str.decode`, `bytes.encode`.
- Built-in support for `sorted(..., cmp=...)` and `list.sort(cmp=...)`.
- Built-in functions: `xrange`, `unicode`, `long`, `basestring`, `raw_input`,
  `cmp`, `reduce`, `reload`, `execfile`, `unichr`, `intern`, `apply`, `StandardError`.
- Complete Python 2 stdlib module table (`urllib2`, `urlparse`, `httplib`,
  `ConfigParser`, `cPickle`, `StringIO`, `cStringIO`, `Queue`, `SocketServer`,
  `cookielib`, `Cookie`, `HTMLParser`, `UserDict`, `thread`, `commands`, `md5`, `sha`).
- Source-level AST/Regex transpiler for Python 2 statements (`print`, `except E, e:`,
  `raise E, msg`, `exec code in g, l`, `0755` octals, `123L` longs, `<>`, backticks).
"""

from __future__ import annotations

import builtins
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import re
import sys
import types
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

_SOURCE_STRING_OR_COMMENT_RE = re.compile(
    r'''(?P<str>(?:[rRuUbBfF]{0,2})(?:"""[\s\S]*?"""|'''
    + r"""'''[\s\S]*?'''|"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'))|(?P<comment>#[^\r\n]*)"""
)


def _mask_multiline_strings(source: str) -> Tuple[str, List[str]]:
    """
    Mask multi-line triple-quoted string literals across the whole source
    before splitting into lines, so line-level transpilers never corrupt
    HTML/JS/SQL/docstrings embedded inside triple-quoted strings.
    """
    saved: List[str] = []

    def _repl(m: re.Match[str]) -> str:
        s = m.group("str")
        if s is None:
            return m.group(0)
        if len(s) >= 3 and s[:2].lower() == "ur" and s[2] in ('"', "'"):
            s = "r" + s[2:]
        if "\n" not in s and "\r" not in s:
            return s
        idx = len(saved)
        saved.append(s)
        return f'"__PY4_MLIT_{idx}__"'

    return _SOURCE_STRING_OR_COMMENT_RE.sub(_repl, source), saved


def _unmask_multiline_strings(source: str, saved: List[str]) -> str:
    for idx, val in enumerate(saved):
        source = source.replace(f'"__PY4_MLIT_{idx}__"', val)
    return source


def _mask_strings_and_comments(line: str) -> Tuple[str, List[str]]:
    """
    Replace string literals and comments in a single line with placeholders
    `__PY4_LIT_0__` so syntax regexes never corrupt strings or comments.
    """
    saved: List[str] = []
    pattern = re.compile(r'''("""[\s\S]*?"""|''' + r"""'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*$)""")

    def _repl(m: re.Match[str]) -> str:
        idx = len(saved)
        saved.append(m.group(0))
        return f"__PY4_LIT_{idx}__"

    masked = pattern.sub(_repl, line)
    return masked, saved


def _unmask_strings_and_comments(line: str, saved: List[str]) -> str:
    for idx, val in enumerate(saved):
        line = line.replace(f"__PY4_LIT_{idx}__", val)
    return line


def _transpile_single_masked_stmt(masked: str) -> str:
    # 5. except ExcType, e: -> except ExcType as e:
    masked = re.sub(
        r"^(\s*except\s+)([A-Za-z_][\w\.]*|\([^\)]+\))\s*,\s*([A-Za-z_]\w*)(\s*:.*)$",
        r"\1\2 as \3\4",
        masked,
    )

    # 6. raise ExcType, val, tb -> raise ExcType(val).with_traceback(tb)
    masked = re.sub(
        r"^(\s*(?:(?:if|elif|else|try|except|finally)\b[^:]*:\s*)?raise\s+)([A-Za-z_][\w\.]*)\s*,\s*([^,:#]+?)\s*,\s*([^:#]+?)(\s*(?:__PY4_LIT_\d+__)?)$",
        r"\1\2(\3).with_traceback(\4)\5",
        masked,
    )
    # raise ExcType, val -> raise ExcType(val)
    masked = re.sub(
        r"^(\s*(?:(?:if|elif|else|try|except|finally)\b[^:]*:\s*)?raise\s+)([A-Za-z_][\w\.]*)\s*,\s*([^:#]+?)(\s*(?:__PY4_LIT_\d+__)?)$",
        r"\1\2(\3)\4",
        masked,
    )

    # 7. exec code in globs, locs -> exec(code, globs, locs)
    masked = re.sub(
        r"^(\s*)exec\s+(.+?)\s+in\s+([^,:#]+?)\s*,\s*([^:#]+?)(\s*(?:__PY4_LIT_\d+__)?)$",
        r"\1exec(\2, \3, \4)\5",
        masked,
    )
    masked = re.sub(
        r"^(\s*)exec\s+(.+?)\s+in\s+([^:#]+?)(\s*(?:__PY4_LIT_\d+__)?)$",
        r"\1exec(\2, \3)\4",
        masked,
    )

    # 8. Python 2 print statements (also supports inline `if x: print y`)
    prefix_pat = r"^(\s*(?:(?:if|elif|else|for|while|try|except|finally)\b[^:]*:\s*)?)"
    m_redir = re.match(prefix_pat + r"print\s*>>\s*([^,]+?)\s*,\s*(.+?)(\s*(?:__PY4_LIT_\d+__)?)$", masked)
    if m_redir:
        indent, stream_expr, rest, comment_tail = m_redir.groups()
        rest_r = rest.rstrip()
        if rest_r.endswith(","):
            args_expr = rest_r[:-1].rstrip()
            masked = f'{indent}print({args_expr}, file={stream_expr}, end=" "){comment_tail}'
        else:
            masked = f"{indent}print({rest_r}, file={stream_expr}){comment_tail}"
    else:
        m_bare = re.match(prefix_pat + r"print(\s*(?:__PY4_LIT_\d+__)?)$", masked)
        if m_bare:
            indent, comment_tail = m_bare.groups()
            masked = f"{indent}print(){comment_tail}"
        else:
            m_print = re.match(prefix_pat + r"print\s+(?![=(])(.+?)(\s*(?:__PY4_LIT_\d+__)?)$", masked)
            if m_print:
                indent, expr_part, comment_tail = m_print.groups()
                expr_r = expr_part.rstrip()
                if expr_r.endswith(","):
                    inner = expr_r[:-1].rstrip()
                    masked = f'{indent}print({inner}, end=" "){comment_tail}'
                else:
                    masked = f"{indent}print({expr_r}){comment_tail}"
    return masked


def transpile_py2_line(line: str) -> str:
    """Transpile a single physical line of Python 2 syntax into Python 4.0 / 3.14 syntax."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return line

    # Normalize uR"..." / ur"..." raw unicode prefixes before masking
    line = re.sub(r'\b[uU][rR](["\'])', r"r\1", line)

    masked, saved = _mask_strings_and_comments(line)

    # 1. <> inequality operator -> !=
    masked = masked.replace("<>", "!=")

    # 2. Legacy long integer literals: 12345L or 0xFFL -> 12345 / 0xFF
    #    (先剥 L,否则 0755L 过不了下一步的八进制改写)
    masked = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[lL]\b", r"\1", masked)

    # 3. Legacy octal literals: 0755 -> 0o755 (not 00 or floats like 0.5)
    # 前面是 "."/字母数字、或指数 e±(1e-05)时不是独立字面量,不能改
    masked = re.sub(r"(?<![.\w])(?<![eE][-+])0([1-7][0-7]*)\b(?![.jJ])", r"0o\1", masked)

    # 4. Backtick repr: `expr` -> repr(expr)
    masked = re.sub(r"`([^`]+)`", r"repr(\1)", masked)

    if ";" in masked:
        parts = masked.split(";")
        masked = ";".join(_transpile_single_masked_stmt(p) for p in parts)
    else:
        masked = _transpile_single_masked_stmt(masked)

    return _unmask_strings_and_comments(masked, saved)


def transpile_py2_source(source: str) -> str:
    """Transpile Python 2 source code to Python 4.0 / 3.14 compatible source code."""
    masked_src, ml_saved = _mask_multiline_strings(source)
    lines = masked_src.splitlines(keepends=True)
    out_lines: List[str] = []
    for line in lines:
        ending = ""
        if line.endswith("\r\n"):
            ending = "\r\n"
            body = line[:-2]
        elif line.endswith("\n"):
            ending = "\n"
            body = line[:-1]
        else:
            body = line
        out_lines.append(transpile_py2_line(body) + ending)
    return _unmask_multiline_strings("".join(out_lines), ml_saved)


_orig_sorted = builtins.sorted


def _py4_sorted(iterable: Iterable[Any], key: Optional[Callable[[Any], Any]] = None, reverse: bool = False, cmp: Optional[Callable[[Any, Any], int]] = None) -> List[Any]:
    """Universal `sorted()` supporting both Python 2 `cmp=` and Python 3 `key=`."""
    if cmp is not None:
        key = functools.cmp_to_key(cmp)
    return _orig_sorted(iterable, key=key, reverse=reverse)


def _py4_cmp(a: Any, b: Any) -> int:
    return (a > b) - (a < b)


def _py4_execfile(filename: str, globs: Optional[Dict[str, Any]] = None, locs: Optional[Dict[str, Any]] = None) -> None:
    from agiscript import compile_universal_source

    with open(filename, "r", encoding="utf-8") as f:
        src = f.read()
    if globs is None:
        frame = sys._getframe(1)
        globs = frame.f_globals
        if locs is None:
            locs = frame.f_locals
    elif locs is None:
        locs = globs
    code_obj = compile_universal_source(src, filename, "exec")
    exec(code_obj, globs, locs)


def install_py2_py3_builtins() -> None:
    """Install C-level dict/str/bytes methods and Python 2 built-ins."""
    try:
        from agiscript import _agi_native as _py4_native

        _py4_native.enable_builtin_py2_methods()
    except Exception:
        pass

    builtins.xrange = range  # type: ignore[attr-defined]
    builtins.unicode = str  # type: ignore[attr-defined]
    builtins.unichr = chr  # type: ignore[attr-defined]
    builtins.long = int  # type: ignore[attr-defined]
    builtins.basestring = (str, bytes)  # type: ignore[attr-defined]
    builtins.raw_input = builtins.input  # type: ignore[attr-defined]
    builtins.cmp = _py4_cmp  # type: ignore[attr-defined]
    builtins.reduce = functools.reduce  # type: ignore[attr-defined]
    builtins.reload = importlib.reload  # type: ignore[attr-defined]
    builtins.intern = sys.intern  # type: ignore[attr-defined]
    builtins.execfile = _py4_execfile  # type: ignore[attr-defined]
    builtins.apply = lambda fn, args=(), kwargs=None: fn(*args, **(kwargs or {}))  # type: ignore[attr-defined]
    builtins.buffer = memoryview  # type: ignore[attr-defined]
    builtins.file = open  # type: ignore[attr-defined]
    builtins.StandardError = Exception  # type: ignore[attr-defined]
    builtins.sorted = _py4_sorted  # type: ignore[assignment]
    # CPython 3.14 compatibility shim for third-party libs (e.g. torch._dynamo)
    if not hasattr(builtins, "sentinel"):
        builtins.sentinel = object  # type: ignore[attr-defined]


def install_py2_stdlib_aliases() -> None:
    """Register all Python 2 standard library modules in `sys.modules`."""
    # 这些标准库只为建 Py2 别名表而导入(http/urllib/email 链约 50ms)。放在模块顶层时,生态模式
    # (PYTHON4_ECOSYSTEM=1,不装别名)下每个 python4 进程也照付,所以挪到真正要装别名时再导入。
    import _thread
    import collections
    import configparser
    import hashlib
    import html.entities
    import html.parser
    import http.client
    import http.cookiejar
    import http.cookies
    import io
    import pickle
    import queue
    import reprlib
    import socketserver
    import subprocess
    import urllib.error
    import urllib.parse
    import urllib.request

    sys.modules.setdefault("__builtin__", builtins)
    sys.modules.setdefault("cPickle", pickle)
    sys.modules.setdefault("Queue", queue)
    sys.modules.setdefault("SocketServer", socketserver)
    sys.modules.setdefault("urlparse", urllib.parse)
    sys.modules.setdefault("httplib", http.client)
    sys.modules.setdefault("cookielib", http.cookiejar)
    sys.modules.setdefault("Cookie", http.cookies)
    sys.modules.setdefault("HTMLParser", html.parser)
    sys.modules.setdefault("htmlentitydefs", html.entities)
    sys.modules.setdefault("thread", _thread)
    sys.modules.setdefault("dummy_thread", _thread)
    sys.modules.setdefault("repr", reprlib)

    # ConfigParser with SafeConfigParser alias
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser  # type: ignore[attr-defined]
    sys.modules.setdefault("ConfigParser", configparser)

    # StringIO & cStringIO
    if "StringIO" not in sys.modules:
        sio_mod = types.ModuleType("StringIO")
        sio_mod.StringIO = io.StringIO  # type: ignore[attr-defined]
        sys.modules["StringIO"] = sio_mod
        sys.modules["cStringIO"] = sio_mod

    # urllib2 composite module
    if "urllib2" not in sys.modules:
        u2 = types.ModuleType("urllib2")
        for attr in dir(urllib.request):
            if not attr.startswith("_"):
                setattr(u2, attr, getattr(urllib.request, attr))
        for attr in ("HTTPError", "URLError", "ContentTooShortError"):
            setattr(u2, attr, getattr(urllib.error, attr))
        u2.quote = urllib.parse.quote  # type: ignore[attr-defined]
        u2.unquote = urllib.parse.unquote  # type: ignore[attr-defined]
        u2.urlencode = urllib.parse.urlencode  # type: ignore[attr-defined]
        sys.modules["urllib2"] = u2

    # UserDict / UserList / UserString
    if "UserDict" not in sys.modules:
        ud = types.ModuleType("UserDict")
        ud.UserDict = collections.UserDict  # type: ignore[attr-defined]
        ud.IterableUserDict = collections.UserDict  # type: ignore[attr-defined]
        sys.modules["UserDict"] = ud
    if "UserList" not in sys.modules:
        ul = types.ModuleType("UserList")
        ul.UserList = collections.UserList  # type: ignore[attr-defined]
        sys.modules["UserList"] = ul
    if "UserString" not in sys.modules:
        us = types.ModuleType("UserString")
        us.UserString = collections.UserString  # type: ignore[attr-defined]
        sys.modules["UserString"] = us

    # commands module (Python 2 subprocess predecessor)
    if "commands" not in sys.modules:
        cmd_mod = types.ModuleType("commands")
        cmd_mod.getoutput = subprocess.getoutput  # type: ignore[attr-defined]
        cmd_mod.getstatusoutput = subprocess.getstatusoutput  # type: ignore[attr-defined]
        sys.modules["commands"] = cmd_mod

    # md5 and sha legacy modules
    if "md5" not in sys.modules:
        md5_mod = types.ModuleType("md5")
        md5_mod.new = hashlib.md5  # type: ignore[attr-defined]
        md5_mod.md5 = hashlib.md5  # type: ignore[attr-defined]
        sys.modules["md5"] = md5_mod
    if "sha" not in sys.modules:
        sha_mod = types.ModuleType("sha")
        sha_mod.new = hashlib.sha1  # type: ignore[attr-defined]
        sha_mod.sha = hashlib.sha1  # type: ignore[attr-defined]
        sys.modules["sha"] = sha_mod

    # typing.io / typing.re polyfill for third-party libs that mistakenly check `sys.version_info[1] > 5`
    # (when sys.version_info is (5, 0, 0), minor == 0 <= 5 triggers legacy Python 3.5 branches like antlr4)
    import typing

    if "typing.io" not in sys.modules:
        tio = types.ModuleType("typing.io")
        for _k in ("IO", "TextIO", "BinaryIO"):
            if hasattr(typing, _k):
                setattr(tio, _k, getattr(typing, _k))
        typing.io = tio  # type: ignore[attr-defined]
        sys.modules["typing.io"] = tio
    if "typing.re" not in sys.modules:
        tre = types.ModuleType("typing.re")
        for _k in ("Pattern", "Match"):
            if hasattr(typing, _k):
                setattr(tre, _k, getattr(typing, _k))
        typing.re = tre  # type: ignore[attr-defined]
        sys.modules["typing.re"] = tre


_AGISCRIPT_PKG_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


class Py4UniversalSourceLoader(importlib.machinery.SourceFileLoader):
    """
    Custom SourceFileLoader that transpiles Python 2 / Python 4 / AGI Script syntax
    on the fly whenever standard `compile()` encounters legacy or extended syntax.
    """

    def source_to_code(self, data: bytes | str, path: Any = "<string>", *, _optimize: int = -1) -> types.CodeType:
        if isinstance(data, bytes):
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = data.decode("latin-1")
        else:
            text = data

        # Fast path: if standard Python 3.14 syntax without Py4 extensions, compile directly
        needs_py4 = any(tok in text for tok in ("|>", "?.", "agent ", "tool def ", "pfor "))
        # 运行时自己的源码(agiscript/ 包内)是纯 Python 3.14,直接编译:agi.py 里本来就有 "agent " 等字面量,
        # 走转译会在 agiscript.agi 半初始化时重入导入它自己(AttributeError: ... 'AGIAgent')。
        # 有 __pycache__ 时用旧 .pyc 不经过这里，所以只在全新安装时暴露。
        if needs_py4 and os.path.abspath(str(path)).startswith(_AGISCRIPT_PKG_DIR):
            needs_py4 = False
        if not needs_py4:
            try:
                return compile(text, path, "exec", dont_inherit=True, optimize=_optimize)
            except SyntaxError:
                pass

        from agiscript import transpile_universal_source

        transpiled = transpile_universal_source(text)
        return compile(transpiled, path, "exec", dont_inherit=True, optimize=_optimize)


def install_universal_import_hook() -> None:
    """Install Py4UniversalSourceLoader into sys.path_hooks for .py, .py2, .py4, .agi files."""
    extensions = [".py", ".py2", ".py4", ".agi"]
    # 必须保留 CPython 原有的扩展模块(.so)与字节码(.pyc)加载器, 只把源码加载器换成转译版;
    # 否则 pydantic_core/torch/numpy 等所有 C 扩展都会 ModuleNotFoundError
    from importlib._bootstrap_external import _get_supported_file_loaders
    loader_details = [
        (Py4UniversalSourceLoader, extensions) if loader is importlib.machinery.SourceFileLoader else (loader, sfx)
        for loader, sfx in _get_supported_file_loaders()
    ]
    # Replace FileFinder in sys.path_hooks with universal loader
    for idx, hook in enumerate(sys.path_hooks):
        if "FileFinder" in repr(hook):
            sys.path_hooks[idx] = importlib.machinery.FileFinder.path_hook(*loader_details)
            break
    sys.path_importer_cache.clear()
