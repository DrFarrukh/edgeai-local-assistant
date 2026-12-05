"""Structured math operations via sympy (the default, safest math tool).

The model passes an operation + expression(s); we compute with sympy and return
LaTeX. No code execution. Operations: solve, simplify, factor, expand, derivative,
integral, eval, simplify_frac.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

logger = logging.getLogger(__name__)

_X, _Y, _T = sp.symbols("x y t")
_NS: Dict[str, Any] = {
    "x": _X, "y": _Y, "t": _T,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos,
    "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "Abs": sp.Abs, "abs": sp.Abs, "pi": sp.pi, "e": sp.E, "E": sp.E, "oo": sp.oo,
}
_TF = standard_transformations + (convert_xor, implicit_multiplication_application)


def _parse(expr: str) -> sp.Expr:
    if not expr or len(expr) > 400:
        raise ValueError("expression empty or too long")
    if any(tok in expr for tok in ("__", "'", '"', "[", "]", "{", "}", ";", "lambda", "import")):
        raise ValueError("disallowed characters")
    s = expr.strip()
    if "=" in s and "==" not in s:
        lhs, rhs = s.split("=", 1)
        return sp.Eq(
            parse_expr(lhs, local_dict=_NS, transformations=_TF),
            parse_expr(rhs, local_dict=_NS, transformations=_TF),
        )
    return parse_expr(s, local_dict=_NS, transformations=_TF)


def solve_math(op: str, expr: str, expr2: Optional[str] = None, var: str = "x") -> Optional[Dict[str, Any]]:
    """Run a sympy operation. Returns {"latex": [...], "plain": "..."} or None."""
    try:
        op = (op or "solve").lower()
        var_sym = {"x": _X, "y": _Y, "t": _T}.get(var, _X)
        e = _parse(expr)
        results: list = []
        if op == "solve":
            eq = e if isinstance(e, sp.Eq) else sp.Eq(e, 0)
            results = [sp.solve(eq, var_sym)]
        elif op == "simplify":
            results = [sp.simplify(e)]
        elif op == "factor":
            results = [sp.factor(e)]
        elif op == "expand":
            results = [sp.expand(e)]
        elif op in ("derivative", "diff"):
            results = [sp.diff(e, var_sym)]
        elif op in ("integral", "integrate"):
            results = [sp.integrate(e, var_sym)]
        elif op == "eval":
            results = [sp.N(e, 12)]
        else:
            raise ValueError(f"unknown op {op}")
        plain = "; ".join(str(r) for r in results)
        latex = [sp.latex(r) for r in results]
        return {"latex": latex, "plain": plain}
    except Exception as exc:
        logger.warning("solve_math failed: %s", exc)
        return None
