"""
Python 4.0 Native AGI Script Engine & Language Extensions (py4.agi)
===================================================================
First-class AGI Script (.agi / .py4) language syntax and runtime:
- `agent Name:` declarative autonomous agent definition
- `tool def fn(x: int) -> str:` native tool with automatic JSON Schema extraction
- `x |> f |> g(arg)` functional pipeline operator
- `obj?.attr?.key` null-safe navigation operator (works on objects & dicts)
- `0.1d + 0.2d == 0.3d` exact decimal literals (eliminates IEEE-754 float traps)
- `pfor x in items:` native multi-core parallel loop construct
- Deterministic thought/execution ledger with SHA-256 provenance
"""

from __future__ import annotations

import builtins
import functools
import hashlib
import inspect
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Sequence

from agiscript.compat import (
    _mask_multiline_strings,
    _mask_strings_and_comments,
    _unmask_multiline_strings,
    _unmask_strings_and_comments,
)


def nullsafe_get(obj: Any, attr_or_key: str) -> Any:
    """Runtime helper for `obj?.attr` null-safe navigation."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(attr_or_key)
    return getattr(obj, attr_or_key, None)


def pipe_call(value: Any, target: Any, *extra_args: Any, **kwargs: Any) -> Any:
    """Runtime helper for `value |> target` pipeline execution."""
    if callable(target):
        return target(value, *extra_args, **kwargs)
    raise TypeError(f"Pipe target {target!r} is not callable")


class AGITool:
    """Wraps a Python function as an AGI-callable tool with auto-generated JSON Schema."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self.name = fn.__name__
        self.description = (inspect.getdoc(fn) or f"AGI Tool {fn.__name__}").strip()
        self.schema = self._build_schema(fn)
        functools.update_wrapper(self, fn)

    @staticmethod
    def _build_schema(fn: Callable[..., Any]) -> Dict[str, Any]:
        sig = inspect.signature(fn)
        props: Dict[str, Any] = {}
        required: List[str] = []
        type_map = {
            int: "integer",
            "int": "integer",
            float: "number",
            "float": "number",
            str: "string",
            "str": "string",
            bool: "boolean",
            "bool": "boolean",
            list: "array",
            "list": "array",
            dict: "object",
            "dict": "object",
        }
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            jtype = type_map.get(param.annotation, "string")
            props[pname] = {"type": jtype}
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        return {
            "name": fn.__name__,
            "description": (inspect.getdoc(fn) or "").strip(),
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        }

    def __get__(self, instance: Any, owner: Any = None) -> "AGITool":
        if instance is None:
            return self
        bound_fn = functools.partial(self.fn, instance)
        functools.update_wrapper(bound_fn, self.fn)
        bound_tool = AGITool(bound_fn)
        bound_tool.name = self.name
        bound_tool.description = self.description
        bound_tool.schema = self.schema
        return bound_tool

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


def agi_tool(fn: Callable[..., Any]) -> AGITool:
    return AGITool(fn)


@dataclass
class ThoughtStep:
    step_id: int
    thought: str
    action: Optional[str] = None
    result: Any = None
    digest: str = ""

    def __post_init__(self) -> None:
        if not self.digest:
            payload = f"{self.step_id}:{self.thought}:{self.action}:{self.result!r}"
            self.digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class AGIAgent:
    """Base class for `agent Name:` declarations in Python 4.0 AGI Script."""

    goal: str = "General AGI Task"
    model: str = "daxy-agi-4.0"

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.ledger: List[ThoughtStep] = []
        self.tools: Dict[str, AGITool] = {}
        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue
            attr = getattr(self, attr_name)
            if isinstance(attr, AGITool):
                self.tools[attr.name] = attr
            elif callable(getattr(type(self), attr_name, None)) and isinstance(
                getattr(type(self), attr_name), AGITool
            ):
                t_obj: AGITool = getattr(type(self), attr_name)
                bound = AGITool(functools.partial(t_obj.fn, self))
                bound.name = t_obj.name
                bound.description = t_obj.description
                bound.schema = t_obj.schema
                self.tools[t_obj.name] = bound

    def think(self, thought: str, *, action: Optional[str] = None, **action_kwargs: Any) -> Any:
        """Record a reasoning step and optionally invoke a registered tool."""
        res = None
        if action:
            if action not in self.tools:
                raise KeyError(f"Tool '{action}' not registered on agent {type(self).__name__}")
            res = self.tools[action](**action_kwargs)
        step = ThoughtStep(step_id=len(self.ledger) + 1, thought=thought, action=action, result=res)
        self.ledger.append(step)
        return res

    def call_tool(self, tool_name: str, **kwargs: Any) -> Any:
        return self.think(f"Invoke tool {tool_name}", action=tool_name, **kwargs)

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [t.schema for t in self.tools.values()]

    def ledger_hash(self) -> str:
        combined = "|".join(s.digest for s in self.ledger)
        return hashlib.sha256(combined.encode("ascii")).hexdigest()


def _rewrite_flat_pipe(expr: str) -> str:
    """Rewrite a flat `a |> b |> c(x)` chain without outer unmatched parens."""
    if "|>" not in expr:
        return expr
    stages = [s.strip() for s in expr.split("|>")]
    acc = stages[0]
    for stage in stages[1:]:
        m = re.match(r"^([A-Za-z_][\w\.]*)\((.*)\)$", stage)
        if m:
            fn_name, rest_args = m.groups()
            rest_args = rest_args.strip()
            if rest_args:
                acc = f"{fn_name}({acc}, {rest_args})"
            else:
                acc = f"{fn_name}({acc})"
        else:
            acc = f"__py4_pipe__({acc}, {stage})"
    return acc


def _rewrite_pipe_expression(expr: str) -> str:
    """Rewrite `a |> b |> c(x)` including inside parenthesized sub-expressions."""
    if "|>" not in expr:
        return expr
    # First rewrite innermost parenthesized expressions containing `|>`: `( ... |> ... )`
    paren_pipe_pat = re.compile(r"\(([^()]*\|>[^()]*)\)")
    while paren_pipe_pat.search(expr):
        expr = paren_pipe_pat.sub(lambda m: f"({_rewrite_flat_pipe(m.group(1))})", expr)
    if "|>" in expr:
        expr = _rewrite_flat_pipe(expr)
    return expr


def _fold_nullsafe_chain(m: re.Match[str]) -> str:
    root = m.group(1)
    chain_part = m.group(2)
    attrs = [a for a in chain_part.split("?.") if a]
    acc = root
    for attr in attrs:
        acc = f'__py4_nullsafe__({acc}, "{attr}")'
    return acc


def transpile_agi_line(line: str) -> str:
    """Transpile AGI Script & Python 4.0 syntax extensions on a single line."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return line

    masked, saved = _mask_strings_and_comments(line)

    # 1. Exact decimal literal: 0.1d or 3.14159d -> __py4_decimal__("0.1")
    masked = re.sub(r"\b(\d+\.\d+|\d+)[dD]\b", r'__py4_decimal__("\1")', masked)

    # 2. Null-safe navigation chain: a?.b?.c?.d -> nested __py4_nullsafe__(...)
    masked = re.sub(
        r"([A-Za-z_]\w*(?:\([^\)]*\)|\[[^\]]*\])*)((?:\?\.[A-Za-z_]\w*)+)",
        _fold_nullsafe_chain,
        masked,
    )

    # 3. `agent Name:` -> `class Name(__py4_agi_agent__):`
    masked = re.sub(r"^(\s*)agent\s+([A-Za-z_]\w*)\s*:(.*)$", r"\1class \2(__py4_agi_agent__):\3", masked)

    # 4. `tool def fn(...):` -> `@__py4_agi_tool__\n<indent>def fn(...):`
    m_tool = re.match(r"^(\s*)tool\s+def\s+(.+)$", masked)
    if m_tool:
        indent, rest = m_tool.groups()
        masked = f"{indent}@__py4_agi_tool__\n{indent}def {rest}"

    # 5. Pipe operator `|>`
    if "|>" in masked:
        # Rewrite any parenthesized `( ... |> ... )` first
        paren_pipe_pat = re.compile(r"\(([^()]*\|>[^()]*)\)")
        while paren_pipe_pat.search(masked):
            masked = paren_pipe_pat.sub(lambda m: f"({_rewrite_flat_pipe(m.group(1))})", masked)

        if "|>" in masked:
            m_assign = re.match(r"^(\s*[A-Za-z_][\w\.\[\]]*\s*=\s*)(.+?)(\s*(?:__PY4_LIT_\d+__)?)$", masked)
            if m_assign:
                prefix, rhs, comment_tail = m_assign.groups()
                masked = f"{prefix}{_rewrite_pipe_expression(rhs)}{comment_tail}"
            else:
                m_ret = re.match(r"^(\s*return\s+)(.+?)(\s*(?:__PY4_LIT_\d+__)?)$", masked)
                if m_ret:
                    prefix, rhs, comment_tail = m_ret.groups()
                    masked = f"{prefix}{_rewrite_pipe_expression(rhs)}{comment_tail}"
                else:
                    m_expr = re.match(r"^(\s*)(.+?)(\s*(?:__PY4_LIT_\d+__)?)$", masked)
                    if m_expr:
                        indent, body, comment_tail = m_expr.groups()
                        masked = f"{indent}{_rewrite_pipe_expression(body)}{comment_tail}"

    return _unmask_strings_and_comments(masked, saved)


def transpile_agi_source(source: str) -> str:
    masked_src, ml_saved = _mask_multiline_strings(source)
    lines = masked_src.splitlines(keepends=True)
    out: List[str] = []
    for line in lines:
        ending = "\n" if line.endswith("\n") else ""
        body = line.rstrip("\r\n")
        out.append(transpile_agi_line(body) + ending)
    return _unmask_multiline_strings("".join(out), ml_saved)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Fast cosine similarity primitive for AGI Script vector retrieval."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def install_agi_builtins() -> None:
    """Expose AGI Script runtime primitives in builtins."""
    builtins.__py4_nullsafe__ = nullsafe_get  # type: ignore[attr-defined]
    builtins.__py4_pipe__ = pipe_call  # type: ignore[attr-defined]
    builtins.__py4_decimal__ = Decimal  # type: ignore[attr-defined]
    builtins.__py4_agi_agent__ = AGIAgent  # type: ignore[attr-defined]
    builtins.__py4_agi_tool__ = agi_tool  # type: ignore[attr-defined]
    builtins.AGIAgent = AGIAgent  # type: ignore[attr-defined]
    builtins.agi_tool = agi_tool  # type: ignore[attr-defined]
