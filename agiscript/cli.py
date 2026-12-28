"""
AGI Script Command-Line Interface & REPL Driver (agiscript.cli)
===============================================================
Invoked by the native C++23 `agi` binary (legacy links: `python4` / `python4.0`).
Supports:
- `python4 --version` / `-V` / `-VV`
- `python4 -c "<code>"` (executes universal Py2 / Py3 / Py4 / AGI Script)
- `python4 -m <module> [args...]`
- `python4 --compile-binary <script.py> -o <output_binary>`
- `python4 <script.py | script.py2 | script.py4 | script.agi> [args...]`
- `agi --qleap <script | -c code>` (rewrite reducible range loops into closed form / O(log n))
- `python4` interactive REPL with Python 2/3/4 + AGI Script support
"""

from __future__ import annotations

import builtins
import os
import sys
from typing import List, Optional

import agiscript as py4


def _run_repl(banner: str) -> None:
    import code

    class Py4InteractiveConsole(code.InteractiveConsole):
        """Interactive REPL supporting Python 2, Python 3, Python 4.0, and AGI Script syntax."""

        def runsource(self, source: str, filename: str = "<input>", symbol: str = "single") -> bool:
            transpiled = py4.transpile_universal_source(source)
            return super().runsource(transpiled, filename=filename, symbol=symbol)

    console = Py4InteractiveConsole(locals={"__name__": "__main__", "py4": py4, "agi": py4})
    console.interact(banner=banner, exitmsg="")


def main(argv: Optional[List[str]] = None) -> int:
    py4.bootstrap_python4()
    args = list(sys.argv[1:] if argv is None else argv)

    legacy = os.path.basename(sys.argv[0] if sys.argv else "").startswith(("python4", "python5"))
    brand = "Python" if legacy else "AGI Script"
    if not args:
        if not sys.stdin.isatty():
            src = sys.stdin.read()
            sys.argv = [""]
            if "" not in sys.path:
                sys.path.insert(0, "")
            main_mod = sys.modules["__main__"]
            main_dict = main_mod.__dict__
            main_dict["__name__"] = "__main__"
            main_dict["__file__"] = "<stdin>"
            main_dict["__package__"] = None
            main_dict["__builtins__"] = builtins
            py4.exec_universal_source(src, "<stdin>", main_dict, main_dict)
            return 0
        banner = (
            f"{brand} {sys.version} on {sys.platform}\n"
            "Features: Native C++23/OpenMP JIT (@jit), Free-Threading MultiCore (nogil),\n"
            "          Universal Py2/Py3 Compatibility, Custom TLS/JA3/JA4 (py4.tls), AGI Script (.agi)"
        )
        _run_repl(banner)
        return 0

    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg in ("-V", "--version"):
            print(f"{brand} {py4.__version__}")
            return 0
        if arg == "-VV":
            print(f"{brand} {sys.version}")
            return 0
        if arg in ("-B", "-u", "-E", "-s", "-S", "-O", "-OO", "-I"):
            idx += 1
            continue
        if arg == "--qleap":
            os.environ["AGI_QLEAP"] = "1"
            idx += 1
            continue
        if arg in ("--compile-binary", "--compile-native", "--strict-native"):
            from pathlib import Path

            if idx + 1 >= len(args):
                sys.stderr.write(f"agi: {arg} requires a script path\n")
                return 2
            script_path = args[idx + 1]
            src_p = Path(script_path)
            out_path = src_p.with_suffix("") if src_p.suffix else Path(f"{script_path}.bin")
            if "-o" in args[idx + 2 :]:
                o_idx = args.index("-o", idx + 2)
                if o_idx + 1 < len(args):
                    out_path = Path(args[o_idx + 1])
            if arg == "--compile-binary":
                built = py4.compile_binary(script_path, out_path)
                print(f"[AGI Script AOT] Compiled hybrid ELF binary: {built}")
            else:
                aot_mode = "pure" if arg == "--strict-native" else "auto"
                built, actual_mode = py4.compile_native(script_path, out_path, mode=aot_mode)
                print(f"[AGI Script AOT:{actual_mode}] Compiled ELF binary: {built}")
            return 0
        if arg == "-c":
            if idx + 1 >= len(args):
                sys.stderr.write("Argument expected for the -c option\n")
                return 2
            code_str = args[idx + 1]
            sys.argv = ["-c", *args[idx + 2 :]]
            if "" not in sys.path:
                sys.path.insert(0, "")
            main_mod = sys.modules["__main__"]
            main_dict = main_mod.__dict__
            main_dict["__file__"] = "<string>"
            py4.exec_universal_source(code_str, "<string>", main_dict, main_dict)
            return 0
        if arg == "-m":
            import runpy

            if idx + 1 >= len(args):
                sys.stderr.write("Argument expected for the -m option\n")
                return 2
            mod_name = args[idx + 1]
            sys.argv = [mod_name, *args[idx + 2 :]]
            if os.getcwd() not in sys.path:
                sys.path.insert(0, os.getcwd())
            if mod_name == "pip":
                # Preserve base CPython version_info during pip execution so PyPI wheels match cp314
                base_vi = getattr(sys, "_base_cpython_version_info", (3, 14, 4, "final", 0))
                py4._py4_native.install_version_identity(base_vi[0], base_vi[1], base_vi[2], "final", 0)
            runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
            return 0
        if arg == "-":
            src = sys.stdin.read()
            sys.argv = ["-", *args[idx + 1 :]]
            if "" not in sys.path:
                sys.path.insert(0, "")
            main_mod = sys.modules["__main__"]
            main_dict = main_mod.__dict__
            main_dict["__name__"] = "__main__"
            main_dict["__file__"] = "<stdin>"
            main_dict["__package__"] = None
            main_dict["__builtins__"] = builtins
            py4.exec_universal_source(src, "<stdin>", main_dict, main_dict)
            return 0
        if arg in ("--sandbox", "--bench", "--x64", "--vm", "--info") or arg.startswith(("--sandbox=", "--bench=")):
            sys.stderr.write(f"agi: {arg} is only valid when executing a .agib binary via agi-run\n")
            return 2
        if arg.startswith("-"):
            idx += 1
            continue

        # Execute script file inside sys.modules["__main__"].__dict__
        script_file = os.path.abspath(arg)
        script_dir = os.path.dirname(script_file)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        sys.argv = args[idx:]
        with open(script_file, "r", encoding="utf-8") as f:
            src = f.read()
        main_mod = sys.modules["__main__"]
        main_dict = main_mod.__dict__
        main_dict["__name__"] = "__main__"
        main_dict["__file__"] = script_file
        main_dict["__package__"] = None
        main_dict["__spec__"] = None
        main_dict["__builtins__"] = builtins
        py4.exec_universal_source(src, script_file, main_dict, main_dict)
        return 0

    return 0


def entry_from_c() -> int:
    return main()


if __name__ == "__main__":
    raise SystemExit(main())
