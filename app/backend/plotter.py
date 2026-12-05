"""Safe, model-driven math plotting and evaluation (sympy-powered).

The model does NOT run code. It passes a *structured* request: an expression or
equation, a range, and a plot kind. We parse it with sympy using a restricted
namespace (math functions only, no builtins/attributes/calls to arbitrary names)
and render a matplotlib PNG.

Returns a data URL (data:image/png;base64,...) for inline display.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
from typing import Any, Dict, Optional

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

logger = logging.getLogger(__name__)

_MAX_LEN = 400
_MAX_POINTS = 4000

_X, _Y, _T = sp.symbols("x y t")

# Restricted namespace: only these names resolve. Anything else is rejected.
_NAMESPACE: Dict[str, Any] = {
    "x": _X, "y": _Y, "t": _T,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos,
    "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "ln": sp.log, "log10": lambda z: sp.log(z, 10),
    "Abs": sp.Abs, "abs": sp.Abs, "sign": sp.sign, "floor": sp.floor, "ceiling": sp.ceiling,
    "pi": sp.pi, "e": sp.E, "E": sp.E, "oo": sp.oo,
    "Min": sp.Min, "Max": sp.Max, "factorial": sp.factorial,
}

# Convert ^ to ** and allow "2x", "2 sin(x)" style implicit multiplication.
_TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)


def _parse(expr: str) -> sp.Expr:
    """Parse a math string safely with sympy (restricted namespace)."""
    if not expr or len(expr) > _MAX_LEN:
        raise ValueError("expression empty or too long")
    # Reject anything that smells like code (attribute access, dunders, strings).
    if any(tok in expr for tok in ("__", "'", '"', "[", "]", "{", "}", ";", "lambda", "import")):
        raise ValueError("disallowed characters in expression")
    if "=" in expr and "==" not in expr:
        lhs, rhs = expr.split("=", 1)
        lhs_e = parse_expr(lhs, local_dict=_NAMESPACE, transformations=_TRANSFORMS, evaluate=True)
        rhs_e = parse_expr(rhs, local_dict=_NAMESPACE, transformations=_TRANSFORMS, evaluate=True)
        return sp.expand(lhs_e - rhs_e)
    return parse_expr(expr, local_dict=_NAMESPACE, transformations=_TRANSFORMS, evaluate=True)


def _to_numpy(expr: sp.Expr, syms: tuple, modules="numpy"):
    return sp.lambdify(syms, expr, modules=modules)


def _safe_range(lo: Any, hi: Any, default=(-10.0, 10.0)) -> tuple[float, float]:
    try:
        a = float(lo) if lo is not None else default[0]
        b = float(hi) if hi is not None else default[1]
    except Exception:
        return default
    if not (math.isfinite(a) and math.isfinite(b)) or a >= b or (b - a) > 1e6:
        return default
    return a, b


def render_plot(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Render a plot request to a Plotly figure dict (JSON-serializable).

    kinds:
      - "function":   expr = f(x) over [xmin, xmax]
      - "implicit":   expr/equation such as "x^2 + y^2 = 100" (draws expr=0)
      - "parametric": xexpr, yexpr in t over [tmin, tmax]
    """
    import plotly.graph_objects as go

    kind = str(req.get("kind") or "function").lower()
    title = str(req.get("title") or "").strip()[:120]
    xmin, xmax = _safe_range(req.get("xmin"), req.get("xmax"))
    try:
        fig = go.Figure()
        if kind == "implicit":
            expr = _parse(str(req.get("expr") or req.get("equation") or ""))
            f = _to_numpy(expr, (_X, _Y))
            n = 400
            xs = np.linspace(xmin, xmax, n)
            ys = np.linspace(xmin, xmax, n)
            X, Y = np.meshgrid(xs, ys)
            with np.errstate(all="ignore"):
                F = f(X, Y)
            # Contour of F=0 (single level -> the curve).
            fig.add_trace(go.Contour(x=xs, y=ys, z=F, contours={"type": "constraint", "operation": "=", "value": 0},
                                     colorscale=[[0, "#4285f4"], [1, "#4285f4"]], showscale=False,
                                     line={"width": 3}, hoverinfo="skip", name=""))
            fig.update_xaxes(range=[xmin, xmax])
            fig.update_yaxes(range=[xmin, xmax], scaleanchor="x", scaleratio=1)
        elif kind == "parametric":
            xexpr = _parse(str(req.get("xexpr") or req.get("expr") or ""))
            yexpr = _parse(str(req.get("yexpr") or "sin(t)"))
            tmin, tmax = _safe_range(req.get("tmin"), req.get("tmax"), default=(0.0, 2 * math.pi))
            t = np.linspace(tmin, tmax, _MAX_POINTS)
            fig.add_trace(go.Scatter(x=_to_numpy(xexpr, (_T,))(t), y=_to_numpy(yexpr, (_T,))(t),
                                     mode="lines", line={"color": "#4285f4", "width": 3}, hoverinfo="skip"))
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
        else:  # function
            expr = _parse(str(req.get("expr") or ""))
            xs = np.linspace(xmin, xmax, _MAX_POINTS)
            with np.errstate(all="ignore"):
                ys = _to_numpy(expr, (_X,))(xs)
            ys = np.where(np.isfinite(ys), ys, np.nan)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": "#4285f4", "width": 3}))
        fig.update_layout(
            title=title or None,
            margin={"l": 40, "r": 20, "t": 40 if title else 20, "b": 30},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            template="plotly_dark",
            showlegend=False,
            height=360,
        )
        return json.loads(fig.to_json())
    except Exception as exc:  # parse errors, unsafe input, rendering issues
        logger.warning("Plot rejected/failed: %s", exc)
        return None
