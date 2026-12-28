"""
AGI Script 5.0 循环跃迁编译器 (agiscript.quantum)
================================================
把 `for _ in range(n)` 的循环体看成作用在状态向量上的演化算子 U, 直接求 U^n, 不逐次迭代:

1. 符号执行循环体, 得到每个变量的多项式更新式;
2. Carleman 提升: 把 i*i、i*x 等单项式并入状态, 非线性更新变成线性算子(量子算法解非线性 ODE 的同款手法);
3. 算子差分 (U-I)^k 归零时用牛顿级数一步求闭式, 否则对 U 重复平方(量子相位估计里 U^(2^k) 的经典对应)。

这是在 CPU 上运行的经典算法, 不是量子硬件。全程用整数/有理数精确运算, 结果与原循环逐位一致;
识别不出结构(依赖数据的分支、浮点、数组访问等)时原样执行原循环, 绝不近似。
"""

from __future__ import annotations

import ast
import builtins
import copy
import functools
import inspect
import sys
import textwrap
import types
from collections.abc import Callable
from fractions import Fraction
from math import comb, gcd
from typing import Any

MIN_TRIPS = 2048  # 单层循环低于此次数时直接跑原循环更划算
MIN_TRIPS_NESTED = 48
MAX_PERIOD = 1024
MAX_STATE = 48
MAX_TERMS = 400
MAX_DEGREE = 16
MAX_BITS = 65536


def _check_bits(x: Any) -> None:
    if isinstance(x, int) and x.bit_length() > MAX_BITS:
        raise Irreducible("整数位宽超限")

Mono = tuple[tuple[str, int], ...]
Poly = dict[Mono, Any]

_IDX = "#i"  # 外层循环变量在超步起点处的符号


class Irreducible(Exception):
    """循环没有可利用的代数结构。"""


class _NeedPeriod(Exception):
    def __init__(self, factor: int) -> None:
        self.factor = factor


# ---------------------------------------------------------------- 多项式


def _const(c: Any) -> Poly:
    return {(): c} if c else {}


def _sym(name: str) -> Poly:
    return {((name, 1),): 1}


def _is_const(p: Poly) -> bool:
    return not p or (len(p) == 1 and () in p)


def _add(a: Poly, b: Poly, scale: Any = 1) -> Poly:
    out = dict(a)
    for m, c in b.items():
        v = out.get(m, 0) + c * scale
        if v:
            out[m] = v
        else:
            out.pop(m, None)
    return out


def _mono_mul(a: Mono, b: Mono) -> Mono:
    if not a:
        return b
    if not b:
        return a
    d = dict(a)
    for v, e in b:
        d[v] = d.get(v, 0) + e
    return tuple(sorted(d.items()))


def _mul(a: Poly, b: Poly) -> Poly:
    if len(a) * len(b) > MAX_TERMS * 8:
        raise Irreducible("多项式项数过多")
    out: Poly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            m = _mono_mul(ma, mb)
            v = out.get(m, 0) + ca * cb
            if v:
                out[m] = v
            else:
                out.pop(m, None)
    if len(out) > MAX_TERMS or any(sum(e for _, e in m) > MAX_DEGREE for m in out):
        raise Irreducible("多项式次数过高")
    return out


def _pow(a: Poly, k: int) -> Poly:
    out = _const(1)
    for _ in range(k):
        out = _mul(out, a)
    return out


def _subst(p: Poly, env: dict[str, Poly], mod: int | None = None) -> Poly:
    """把 p 中的变量替换为 env 里的多项式; mod 给定时系数按模约简。"""
    out: Poly = {}
    for mono, c in p.items():
        term = _const(c)
        for v, e in mono:
            term = _mul(term, _pow(env.get(v) if v in env else _sym(v), e))
        out = _add(out, term)
    if mod is not None:
        out = {m: r for m, c in out.items() if (r := c % mod)}
    return out


def _eval(p: Poly, vals: dict[str, int]) -> Any:
    total: Any = 0
    for mono, c in p.items():
        for v, e in mono:
            c = c * vals[v] ** e
        total += c
    return total


def _vars(p: Poly) -> set[str]:
    return {v for mono in p for v, _ in mono}


def _binom_poly(n: Poly, k: int) -> Poly:
    out = _const(1)
    for j in range(k):
        out = _mul(out, _add(n, _const(j), -1))
        out = {m: Fraction(c) / (j + 1) for m, c in out.items()}
    return out


# ---------------------------------------------------------------- 符号执行
# 值 = (多项式, tag)。tag: None 精确 | (m, True) 等于 poly % m | (m, False) 仅与 poly 模 m 同余

Tag = tuple[int, bool] | None
Val = tuple[Poly, Tag]
_POISON = "poison"


class _Executor:
    def __init__(self, lookup: Callable[[str], int], start: int, step: int, period: int, trips: int) -> None:
        self.lookup = lookup
        self.start, self.step, self.period, self.trips = start, step, period, trips
        self.ranges: list[tuple[str, Poly, Poly]] = []  # 外层到内层: (符号, 首值, 末值)
        self.uid = 0

    def _join(self, a: Tag, b: Tag) -> Tag:
        if a is None and b is None:
            return None
        ma, mb = (a or b)[0], (b or a)[0]  # type: ignore[index]
        if ma != mb:
            raise Irreducible("混用了不同的模数")
        return (ma, False)

    def _int_const(self, v: Val, what: str) -> int:
        p, tag = v
        if tag is not None or not _is_const(p):
            raise Irreducible(what)
        c = p.get((), 0)
        if isinstance(c, Fraction):
            if c.denominator != 1:
                raise Irreducible("出现非整数")
            c = c.numerator
        return c

    def residue(self, p: Poly, c: int) -> int | None:
        """p 只含外层循环变量时, 在当前相位上 p % c 是常数。"""
        if _vars(p) - {_IDX} or any(isinstance(k, Fraction) for k in p.values()):
            return None
        span = self.period * self.step
        if span % c:
            factor = abs(c) // gcd(span, c)
            if self.period * factor > min(MAX_PERIOD, self.trips // 2):
                return None
            raise _NeedPeriod(factor)
        return _eval(p, {_IDX: self.start}) % c

    def mod(self, a: Val, c: int) -> Val:
        p, tag = a
        if c == 0:
            raise Irreducible("模数为 0")
        if _is_const(p) and tag is None:
            return _const(self._int_const(a, "")  % c), None
        if any(isinstance(k, Fraction) for k in p.values()):
            raise Irreducible("对有理系数取模")
        if tag is None:
            r = self.residue(p, c)
            if r is not None:
                return _const(r), None
        elif tag[0] != c:
            raise Irreducible("混用了不同的模数")
        return {m: r for m, k in p.items() if (r := k % c)}, (c, True)

    def expr(self, node: ast.expr, env: dict[str, Any]) -> Val:
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise Irreducible("含非整数常量")
            return _const(node.value), None
        if isinstance(node, ast.Name):
            v = env.get(node.id)
            if v is None:
                return _const(self.lookup(node.id)), None
            if v == _POISON:
                raise Irreducible(f"内层循环结束后读取了 {node.id}")
            return v
        if isinstance(node, ast.UnaryOp):
            p, tag = self.expr(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return p, tag
            if isinstance(node.op, ast.USub):
                return {m: -c for m, c in p.items()}, (tag[0], False) if tag else None
            raise Irreducible("不支持的一元运算")
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.test(node.test, env) else node.orelse, env)
        if isinstance(node, ast.BinOp):
            a = self.expr(node.left, env)
            b = self.expr(node.right, env)
            op = node.op
            if isinstance(op, (ast.Add, ast.Sub)):
                return _add(a[0], b[0], 1 if isinstance(op, ast.Add) else -1), self._join(a[1], b[1])
            if isinstance(op, ast.Mult):
                return _mul(a[0], b[0]), self._join(a[1], b[1])
            c = self._int_const(b, "右操作数依赖循环状态")
            if isinstance(op, ast.Mod):
                return self.mod(a, c)
            if isinstance(op, ast.Pow) and 0 <= c <= MAX_DEGREE:
                return _pow(a[0], c), self._join(a[1], None) if a[1] else None
            if isinstance(op, ast.LShift) and 0 <= c <= 4096:
                return _mul(a[0], _const(1 << c)), self._join(a[1], None) if a[1] else None
            if isinstance(op, ast.BitAnd) and c >= 0 and c & (c + 1) == 0:
                return self.mod(a, c + 1)
            if isinstance(op, ast.RShift) and 0 <= c <= 4096:
                op, c = ast.FloorDiv(), 1 << c
            if isinstance(op, ast.FloorDiv) and c != 0 and a[1] is None:
                if _is_const(a[0]):
                    return _const(self._int_const(a, "") // c), None
                r = self.residue(a[0], c)
                if r is not None:
                    q = _add(a[0], _const(r), -1)
                    return {m: _norm(Fraction(k, c)) for m, k in q.items()}, None
        raise Irreducible(f"不支持的表达式 {type(node).__name__}")

    def test(self, node: ast.expr, env: dict[str, Any]) -> bool:
        if isinstance(node, ast.BoolOp):
            want_all = isinstance(node.op, ast.And)
            for v in node.values:
                if self.test(v, env) != want_all:
                    return not want_all
            return want_all
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not self.test(node.operand, env)
        why = "分支条件依赖循环状态"
        if isinstance(node, ast.Compare):
            left = self._int_const(self.expr(node.left, env), why)
            for op, rhs in zip(node.ops, node.comparators):
                right = self._int_const(self.expr(rhs, env), why)
                fn = _CMP.get(type(op))
                if fn is None:
                    raise Irreducible("不支持的比较")
                if not fn(left, right):
                    return False
                left = right
            return True
        return self._int_const(self.expr(node, env), why) != 0

    def block(self, body: list[ast.stmt], env: dict[str, Any]) -> None:
        for st in body:
            if isinstance(st, ast.Assign):
                for target in st.targets:
                    if isinstance(target, ast.Tuple):
                        vals = [self.expr(e, env) for e in st.value.elts]  # type: ignore[attr-defined]
                        for t, v in zip(target.elts, vals):
                            env[t.id] = v  # type: ignore[attr-defined]
                    else:
                        env[target.id] = self.expr(st.value, env)  # type: ignore[attr-defined]
            elif isinstance(st, ast.AugAssign):
                left = ast.Name(st.target.id, ast.Load())  # type: ignore[union-attr]
                env[left.id] = self.expr(ast.BinOp(left, st.op, st.value), env)
            elif isinstance(st, ast.If):
                self.block(st.body if self.test(st.test, env) else st.orelse, env)
            elif isinstance(st, ast.For):
                self.inner_for(st, env)

    # 内层循环: 对每个变量 v 求 v∘F^N, F 为内层循环体, N 为迭代次数多项式
    def inner_for(self, node: ast.For, env: dict[str, Any]) -> None:
        bounds = []
        for a in node.iter.args:  # type: ignore[attr-defined]
            p, tag = self.expr(a, env)
            if tag is not None:
                raise Irreducible("内层循环边界含取模")
            bounds.append(p)
        start, stop = (_const(0), bounds[0]) if len(bounds) == 1 else bounds[:2]
        step = self._int_const((bounds[2], None), "内层步长不是常数") if len(bounds) == 3 else 1
        if step == 0:
            raise Irreducible("步长为 0")
        n = _add(stop, start, -1)
        if _is_const(n):
            span = self._int_const((n, None), "")
            n = _const(max(0, -(-span // step)))
        elif step in (1, -1):
            n = {m: c * step for m, c in n.items()}
            if self.lower_bound(n) < 0:
                raise Irreducible("无法证明内层循环次数非负")
        else:
            raise Irreducible("内层步长不为 ±1 且边界可变")
        idx = node.target.id  # type: ignore[attr-defined]
        if not n:
            return

        self.uid += 1
        isym = f"#j{self.uid}"
        assigned = _assigned(node.body)
        if idx in assigned:
            raise Irreducible("循环体改写了循环变量")
        alias = {
            v: f"#s{self.uid}.{v}"
            for v in assigned
            if (v in env and env[v] != _POISON) or (v not in env and self.bound(v))
        }
        inner_env: dict[str, Any] = {k: v for k, v in env.items()}
        for v, s in alias.items():
            inner_env[v] = (_sym(s), None)
        for v in assigned - set(alias):
            inner_env[v] = _POISON
        inner_env[idx] = (_sym(isym), None)
        last = _add(start, _mul(_add(n, _const(1), -1), _const(step)))
        lo_b, hi_b = (start, last) if step > 0 else (last, start)
        self.ranges.append((isym, lo_b, hi_b))
        self.block(node.body, inner_env)
        self.ranges.pop()

        flow: dict[str, Poly] = {isym: _add(_sym(isym), _const(step))}
        poisoned: set[str] = set()
        for v in assigned:
            out = inner_env[v]
            if out == _POISON or v not in alias:
                poisoned.add(v)
            elif out[1] is not None:
                raise Irreducible("内层循环含取模累积")
            else:
                flow[alias[v]] = out[0]
        entry: dict[str, Poly] = {isym: start}
        for v, s in alias.items():
            cur = env[v] if v in env else (_const(self.lookup(v)), None)
            if cur == _POISON:
                poisoned.add(v)
            elif cur[1] is not None:
                raise Irreducible("内层循环含取模累积")
            else:
                entry[s] = cur[0]
        results: dict[str, Any] = {}
        for v, s in alias.items():
            if v in poisoned:
                continue
            res = self.iterate(_sym(s), flow, n)
            if any(x.startswith("#s") and x in alias.values() and x not in entry for x in _vars(res)):
                raise Irreducible("读取了未定义的变量")
            results[v] = ({m: _norm(c) for m, c in _subst(res, entry).items()}, None)
        # 只在内层里赋值、且不依赖旧值的临时变量: 若循环至少跑 1 次, 末值取最后一次迭代的状态
        at_least_once = self.lower_bound(n) >= 1
        if at_least_once:
            nm1 = _add(n, _const(1), -1)
            end_state: dict[str, Poly] = {isym: last}
            for v, s in alias.items():
                if v not in poisoned:
                    res_nm1 = self.iterate(_sym(s), flow, nm1)
                    end_state[s] = {m: _norm(c) for m, c in _subst(res_nm1, entry).items()}
            for v in list(poisoned):
                out = inner_env[v]
                if out != _POISON and out[1] is None:
                    results[v] = ({m: _norm(c) for m, c in _subst(out[0], end_state).items()}, None)
                    poisoned.remove(v)
        env.update(results)
        for v in poisoned:
            env[v] = _POISON
        env[idx] = (last, None) if at_least_once else _POISON

    def bound(self, name: str) -> bool:
        try:
            self.lookup(name)
        except Irreducible:
            return False
        return True

    def iterate(self, p: Poly, flow: dict[str, Poly], n: Poly) -> Poly:
        delta, out = p, dict(p)
        for k in range(1, MAX_DEGREE + 1):
            delta = _add(_subst(delta, flow), delta, -1)
            if not delta:
                return out
            out = _add(out, _mul(_binom_poly(n, k), delta))
        if not _is_const(n):
            raise Irreducible("内层循环不是多项式型且次数可变")
        # 固定次数: 对流映射做重复平方
        t, acc, sq = self._int_const((n, None), ""), p, flow
        while t:
            if t & 1:
                acc = _subst(acc, sq)
            t >>= 1
            if t:
                sq = {v: _subst(q, sq) for v, q in sq.items()}
        return acc

    def lower_bound(self, p: Poly) -> Any:
        """仿射函数在各层循环取值范围上的下界(逐层代入端点)。"""
        for sym, lo, hi in reversed(self.ranges):
            c = p.get(((sym, 1),), 0)
            if any(sym in dict(m) for m in p if m != ((sym, 1),)):
                raise Irreducible("内层循环边界不是仿射的")
            if c:
                p = _add(_add(p, _sym(sym), -c), lo if c > 0 else hi, c)
        if _is_const(p):
            return p.get((), 0)
        raise Irreducible("内层循环边界不是仿射的")


def _norm(c: Any) -> Any:
    return c.numerator if isinstance(c, Fraction) and c.denominator == 1 else c


_CMP: dict[type, Callable[[int, int], bool]] = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}


# ---------------------------------------------------------------- 求 U^n


def _evolve(p: Poly, flow: dict[str, Poly], vals: dict[str, int], n: int, mod: int | None) -> int:
    """把观测量 p 沿流映射 flow 演化 n 步后, 在初值 vals 上求值。"""
    basis: dict[Mono, int] = {}
    rows: list[Poly] = []
    todo = list(p)
    while todo:
        m = todo.pop()
        if m in basis:
            continue
        if len(basis) >= MAX_STATE or sum(e for _, e in m) > MAX_DEGREE:
            raise Irreducible("状态空间不封闭(混沌或非线性递推)")
        basis[m] = len(rows)
        row = _subst({m: 1}, flow, mod)
        rows.append(row)
        todo.extend(x for x in row if x not in basis)
    mat = [{basis[m]: c for m, c in row.items()} for row in rows]
    vec = [_eval({m: 1}, vals) for m in basis]
    if mod is not None:
        vec = [x % mod for x in vec]

    def finish(v: list[Any]) -> int:
        total = sum(c * v[basis[m]] for m, c in p.items())
        if mod is not None:
            return total % mod
        if isinstance(total, Fraction):
            if total.denominator != 1:
                raise Irreducible("结果不是整数")
            total = total.numerator
        _check_bits(total)
        return total

    # (U-I)^k v = 0 时 U^n v = Σ C(n,k)(U-I)^k v
    acc, w = list(vec), vec
    for k in range(1, len(mat) + 1):
        w = [sum(c * w[j] for j, c in row.items()) - w[i] for i, row in enumerate(mat)]
        if mod is not None:
            w = [x % mod for x in w]
        if not any(w):
            return finish(acc)
        b = comb(n, k)
        acc = [a + b * x for a, x in zip(acc, w)]

    v, t = vec, n
    while True:
        if t & 1:
            v = [sum(c * v[j] for j, c in row.items()) for row in mat]
            if mod is not None:
                v = [x % mod for x in v]
            else:
                for x in v:
                    _check_bits(x)
        t >>= 1
        if not t:
            return finish(v)
        sq = []
        for row in mat:
            r: dict[int, Any] = {}
            for j, c in row.items():
                for jj, cc in mat[j].items():
                    val = r.get(jj, 0) + c * cc
                    if mod is None:
                        _check_bits(val)
                    r[jj] = val
            sq.append({j: c % mod for j, c in r.items()} if mod is not None else r)
        mat = sq


def _solve(body: list[ast.stmt], idx: str, assigned: set[str], lookup: Callable[[str], int], rng: range) -> dict[str, int]:
    step, trips = rng.step, _trips(rng)
    if idx in assigned:
        raise Irreducible("循环体改写了循环变量")

    def initial(name: str) -> int:
        return lookup(name)

    state: dict[str, int] = {}
    for v in assigned:
        try:
            state[v] = initial(v)
        except Irreducible:
            pass

    def run_concrete(i: int) -> None:
        """用同一套语义把循环体跑一次具体数值。"""
        ex = _Executor(lookup_const, i, step, 1, 1)
        env: dict[str, Any] = {v: (_const(state[v]), None) if v in state else _POISON for v in assigned}
        env[idx] = (_const(i), None)
        ex.block(body, env)
        for v in assigned:
            if env[v] == _POISON:
                state.pop(v, None)
            else:
                cval = ex._int_const(env[v], "数值执行失败")
                _check_bits(cval)
                state[v] = cval

    def lookup_const(name: str) -> int:
        if name in assigned:
            raise Irreducible(f"{name} 未定义")
        return lookup(name)

    # 先具体执行一次, 让只在循环体内定义的临时变量有值; 末次也具体执行, 得到内层循环变量的末值
    first = rng.start
    run_concrete(first)
    done, remaining = 1, trips - 2

    period, tags = 1, {}
    for _ in range(24):
        start = first + done * step
        end_idx = start + (remaining - 1) * step
        ex = _Executor(lookup_const, start, step, period, remaining)
        ex.ranges = [(_IDX, _const(min(start, end_idx)), _const(max(start, end_idx)))]
        env = {v: (_sym(v), tags.get(v)) if v in state else _POISON for v in assigned}
        try:
            for phase in range(period):
                env[idx] = (_add(_sym(_IDX), _const(phase * step)), None)
                ex.block(body, env)
        except _NeedPeriod as e:
            period *= e.factor
            continue
        new_tags = {}
        for v in assigned:
            if env[v] == _POISON or env[v][1] is None:
                continue
            m, canonical = env[v][1]
            if not canonical:
                raise Irreducible(f"{v} 由取模后的值累加, 无精确闭式")
            new_tags[v] = (m, True)
        # 归纳前提: 带模变量在起点处已约简; 不满足就先具体执行几步
        dirty = [v for v, (m, _) in new_tags.items() if v in state and state[v] % m != state[v]]
        if dirty:
            if done > len(assigned) + 1:
                raise Irreducible("取模变量无法约简")
            run_concrete(start)
            done, remaining, tags = done + 1, remaining - 1, {}
            continue
        if new_tags == tags:
            break
        tags = new_tags
    else:
        raise Irreducible("模式分析不收敛")

    flow = {v: env[v][0] for v in assigned if env[v] != _POISON and v in state}
    flow[_IDX] = _add(_sym(_IDX), _const(period * step))
    blocks, rest = divmod(remaining, period)
    vals = {**state, _IDX: start}
    out: dict[str, int] = {}
    for v in assigned:
        if env[v] == _POISON or v not in state:
            state.pop(v, None)
            continue
        mod = tags[v][0] if v in tags else None
        reach, todo = set(), [v]
        while todo:
            x = todo.pop()
            if x in reach:
                continue
            reach.add(x)
            if x not in flow:
                raise Irreducible(f"{x} 的值跨迭代依赖内层循环")
            todo.extend(_vars(flow[x]))
        out[v] = _evolve(_sym(v), flow, vals, blocks, mod)
    state.update(out)
    for r in range(rest + 1):
        run_concrete(start + (blocks * period + r) * step)
    return state


def _trips(rng: range) -> int:
    return max(0, -((rng.start - rng.stop) // rng.step))


# ---------------------------------------------------------------- 静态检查与 AST 改写


def _assigned(body: list[ast.stmt]) -> set[str]:
    return {n.id for st in body for n in ast.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _is_range_for(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and isinstance(node.iter, ast.Call)
        and isinstance(node.iter.func, ast.Name)
        and node.iter.func.id in ("range", "xrange")
        and not node.iter.keywords
        and 1 <= len(node.iter.args) <= 3
        and not any(isinstance(a, ast.Starred) for a in node.iter.args)
    )


def _static_reason(body: list[ast.stmt]) -> str | None:
    for st in body:
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.Assign):
            for t in st.targets:
                if isinstance(t, ast.Name):
                    continue
                if (
                    isinstance(t, ast.Tuple)
                    and all(isinstance(e, ast.Name) for e in t.elts)
                    and isinstance(st.value, ast.Tuple)
                    and len(st.value.elts) == len(t.elts)
                ):
                    if len(st.targets) == 1:
                        continue
                return f"第 {st.lineno} 行: 赋值目标不是简单变量"
        elif isinstance(st, ast.AugAssign):
            if not isinstance(st.target, ast.Name):
                return f"第 {st.lineno} 行: 赋值目标不是简单变量"
        elif isinstance(st, ast.If):
            why = _static_reason(st.body) or _static_reason(st.orelse)
            if why:
                return why
            continue
        elif _is_range_for(st) and not st.orelse:  # type: ignore[attr-defined]
            why = _static_reason(st.body)  # type: ignore[attr-defined]
            if why:
                return why
            continue
        else:
            return f"第 {st.lineno} 行: 不支持的语句 {type(st).__name__}"
        for n in ast.walk(st):
            if isinstance(n, (ast.Call, ast.Subscript, ast.Attribute, ast.NamedExpr)):
                return f"第 {st.lineno} 行: 含 {type(n).__name__}, 可能有副作用"
    return None


class _Site:
    """一个被改写的循环。"""

    def __init__(self, node: ast.For, outputs: list[str]) -> None:
        self.body = node.body
        self.idx = node.target.id  # type: ignore[attr-defined]
        self.line = node.lineno
        self.assigned = _assigned(node.body)
        self.outputs = outputs
        nested = any(isinstance(n, ast.For) for st in node.body for n in ast.walk(st))
        self.threshold = MIN_TRIPS_NESTED if nested else MIN_TRIPS
        self.leaps = 0
        self.misses = 0
        self.reason: str | None = None

    def run(self, rng: Any, frame: types.FrameType) -> tuple[int, ...] | None:
        if self.misses >= 3 or type(rng) is not range:
            return None
        trips = _trips(rng)
        if trips < self.threshold:
            return None
        loc, glob, code = frame.f_locals, frame.f_globals, frame.f_code
        own = set(code.co_varnames) | set(code.co_cellvars) | set(code.co_freevars)

        def lookup(name: str) -> int:
            if name in loc:
                v = loc[name]
            elif name not in own and name in glob:
                v = glob[name]
            else:
                raise Irreducible(f"{name} 未定义")
            if type(v) is not int:
                raise Irreducible(f"{name} 不是 int")
            return v

        try:
            if any(n.id in loc or n.id in glob for n in self._range_names()):
                raise Irreducible("range 被重新定义")
            # 状态变量若已绑定到非 int(如浮点), 必须走原循环
            own_types = [loc[v] if v in loc else glob.get(v) for v in self.assigned if v in loc or v not in own]
            if any(v is not None and type(v) is not int for v in own_types):
                raise Irreducible("状态变量不是 int")
            state = _solve(self.body, self.idx, self.assigned, lookup, rng)
            state[self.idx] = rng.start + (trips - 1) * rng.step
            result = tuple(state[v] for v in self.outputs)
        except (Irreducible, _NeedPeriod) as e:
            self.misses += 1
            self.reason = str(e)
            return None
        except KeyError as e:
            self.misses += 1
            self.reason = f"{e.args[0]} 的末值无法确定"
            return None
        self.leaps += 1
        self.misses = 0
        self.reason = None
        return result

    def _range_names(self) -> list[ast.Name]:
        return [
            n.iter.func  # type: ignore[misc]
            for st in self.body
            for n in ast.walk(st)
            if isinstance(n, ast.For) and n.iter.func.id == "range"  # type: ignore[attr-defined]
        ]


_SITES: list[_Site] = []


def _leap_hook(site_id: int, rng: Any) -> tuple[int, ...] | None:
    return _SITES[site_id].run(rng, sys._getframe(1))


builtins.__agi_leap__ = _leap_hook  # type: ignore[attr-defined]


class _Rewriter(ast.NodeTransformer):
    def __init__(self, tree: ast.AST) -> None:
        self.scope: ast.AST = tree
        self.sites: list[_Site] = []
        self.skipped: list[tuple[int, str]] = []

    def _visit_scope(self, node: Any) -> Any:
        prev, self.scope = self.scope, node
        self.generic_visit(node)
        self.scope = prev
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope

    def visit_For(self, node: ast.For) -> Any:
        why = "不是 range() 循环" if not _is_range_for(node) else "带 else 子句" if node.orelse else _static_reason(node.body)
        if why:
            self.skipped.append((node.lineno, why))
            self.generic_visit(node)
            return node
        original = copy.deepcopy(node)
        assigned = _assigned(node.body)
        inside = {id(n) for n in ast.walk(node)}
        # 只在本循环内使用的内层循环变量不必回写
        local_only: set[str] = set()
        if isinstance(self.scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            shared = {n for s in ast.walk(self.scope) if isinstance(s, (ast.Global, ast.Nonlocal)) for n in s.names}
            uses_locals = any(isinstance(n, ast.Name) and n.id in ("locals", "vars", "eval", "exec") for n in ast.walk(self.scope))
            outside = {n.id for n in ast.walk(self.scope) if isinstance(n, ast.Name) and id(n) not in inside}
            if not uses_locals:
                local_only = assigned - shared - outside
        outputs = sorted((assigned | {original.target.id}) - local_only)  # type: ignore[attr-defined]
        site = _Site(original, outputs)
        site_id = len(_SITES)
        _SITES.append(site)
        self.sites.append(site)
        self.generic_visit(node)

        rng, res = f"__agi_rng{site_id}", f"__agi_res{site_id}"
        make = ast.Assign([ast.Name(rng, ast.Store())], node.iter)
        call = ast.Assign(
            [ast.Name(res, ast.Store())],
            ast.Call(ast.Name("__agi_leap__", ast.Load()), [ast.Constant(site_id), ast.Name(rng, ast.Load())], []),
        )
        node.iter = ast.Name(rng, ast.Load())
        store = ast.Assign(
            [ast.Tuple([ast.Name(v, ast.Store()) for v in outputs], ast.Store())], ast.Name(res, ast.Load())
        )
        test = ast.Compare(ast.Name(res, ast.Load()), [ast.Is()], [ast.Constant(None)])
        out = [make, call, ast.If(test, [node], [store])]
        return [ast.fix_missing_locations(ast.copy_location(s, original)) for s in out]


def rewrite_module(tree: ast.Module) -> ast.Module:
    """改写整个模块里的所有可跃迁循环(`agi --qleap` 使用)。"""
    return ast.fix_missing_locations(_Rewriter(tree).visit(tree))


def _find_code(code: types.CodeType, name: str) -> types.CodeType:
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            if c.co_name == name:
                return c
            try:
                return _find_code(c, name)
            except LookupError:
                pass
    raise LookupError(name)


def qleap(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    @agi.qleap: 把函数里有代数结构的 range 循环从 O(n) 变成 O(log n) 或 O(1), 结果逐位精确。
    `fn.qleap_report()` 返回每个循环是跃迁还是回退, 以及回退原因。
    """
    lines, first = inspect.getsourcelines(func)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    fdef = tree.body[0]
    if not isinstance(fdef, ast.FunctionDef):
        raise TypeError("@qleap 只支持普通 def 函数")
    ast.increment_lineno(tree, first - 1)
    fdef.decorator_list = []
    rw = _Rewriter(tree)
    rw.visit(tree)
    free = func.__code__.co_freevars
    if free:  # 用外层函数声明自由变量, 编译后重新绑定到原来的 cell
        outer = ast.parse("def __agi_outer__():\n    pass").body[0]
        assert isinstance(outer, ast.FunctionDef)
        outer.args.args = [ast.arg(v) for v in free]
        outer.body = [fdef]
        tree.body = [outer]
    ast.fix_missing_locations(tree)
    code = _find_code(compile(tree, func.__code__.co_filename, "exec"), func.__name__)
    cells = dict(zip(free, func.__closure__ or ()))
    new = types.FunctionType(
        code, func.__globals__, func.__name__, func.__defaults__, tuple(cells[v] for v in code.co_freevars)
    )
    new.__kwdefaults__ = func.__kwdefaults__
    functools.update_wrapper(new, func)

    def report() -> list[dict[str, Any]]:
        rows = [{"line": s.line, "leaps": s.leaps, "fallback": s.reason} for s in rw.sites]
        rows += [{"line": ln, "leaps": 0, "fallback": why} for ln, why in rw.skipped]
        return sorted(rows, key=lambda r: r["line"])

    new.qleap_report = report  # type: ignore[attr-defined]
    return new
