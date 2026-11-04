"""Legacy import name for the AGI Script runtime (`agiscript`).

`import py4` / `from py4.tls import ...` keep working for code written against
Python 4.0; every submodule resolves to the same module object as `agiscript.*`.
"""
import sys as _sys

import agiscript as _agi
from agiscript import *  # noqa: F401,F403
from agiscript import __version__, __version_info__, _agi_native  # noqa: F401

_py4_native = _agi_native
for _name, _mod in list(_sys.modules.items()):
    if _name.startswith("agiscript."):
        _sys.modules["py4." + _name[len("agiscript."):]] = _mod
_sys.modules[__name__] = _agi
_agi._py4_native = _agi_native  # type: ignore[attr-defined]
