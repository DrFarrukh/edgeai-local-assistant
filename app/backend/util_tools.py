"""Small deterministic 'superpower' tools: calculator, date/time, unit conversion.

All pure-Python (no network), so answers like "17% of 3,240,000", "days until
Dec 25", or "5 miles in km" are exact rather than guessed by the model.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---- calculator ------------------------------------------------------------

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
    "floor": math.floor, "ceil": math.ceil, "round": round,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def calculate(expr: str) -> Optional[Dict[str, Any]]:
    """Evaluate a safe arithmetic expression. Returns {"value", "display"} or None."""
    if not expr or len(expr) > 200:
        return None
    s = expr.strip().lower()
    # Support "x% of y" -> "x/100*y".
    import re

    m = re.fullmatch(r"\s*([0-9.]+)\s*%\s*of\s*([0-9.,]+)\s*", s)
    if m:
        try:
            pct = float(m.group(1))
            val = float(m.group(2).replace(",", ""))
            res = val * pct / 100.0
            return {"value": res, "display": _fmt(res)}
        except Exception:
            return None
    s = s.replace(",", "").replace("%", "/100").replace("×", "*").replace("÷", "/").replace("^", "**")
    try:
        tree = ast.parse(s, mode="eval")
        val = _eval(tree.body)
        if isinstance(val, complex):
            return None
        return {"value": val, "display": _fmt(val)}
    except Exception:
        return None


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported")


def _fmt(v: float) -> str:
    if isinstance(v, float):
        if v.is_integer():
            return f"{int(v):,}"
        return f"{v:,.6f}".rstrip("0").rstrip(".")
    return f"{v:,}"


# ---- date/time -------------------------------------------------------------

def datetime_tool(op: str = "now", date1: str = "", date2: str = "") -> Optional[Dict[str, str]]:
    """Date/time helper. op: now|today|days_between|add_days."""
    try:
        now = datetime.now().astimezone()
        today = now.date()
        op = (op or "now").lower()
        if op == "now":
            return {"answer": now.strftime("%A, %d %B %Y, %H:%M %Z")}
        if op == "today":
            return {"answer": today.strftime("%A, %d %B %Y")}

        def parse(d: str) -> date:
            d = (d or "").strip()
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%B %d, %Y", "%d %B %Y"):
                try:
                    return datetime.strptime(d, fmt).date()
                except ValueError:
                    continue
            raise ValueError(f"unparseable date: {d}")

        if op == "days_between":
            d1 = parse(date1) if date1 else today
            d2 = parse(date2)
            n = (d2 - d1).days
            return {"answer": f"{abs(n)} days between {d1.isoformat()} and {d2.isoformat()}"
                              + (" (that date is in the past)" if n < 0 else "")}
        if op == "add_days":
            d1 = parse(date1) if date1 else today
            n = int(float(date2 or 0))
            out = d1 + timedelta(days=n)
            return {"answer": f"{d1.isoformat()} + {n} days = {out.strftime('%A, %d %B %Y')}"}
        return None
    except Exception as exc:
        logger.warning("datetime_tool failed: %s", exc)
        return None


# ---- unit conversion -------------------------------------------------------

_LEN = {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "mi": 1609.344,
        "ft": 0.3048, "in": 0.0254, "yd": 0.9144}
_MASS = {"kg": 1.0, "g": 0.001, "mg": 1e-6, "lb": 0.45359237, "oz": 0.028349523125, "t": 1000.0}
_VOL = {"l": 1.0, "ml": 0.001, "gal": 3.785411784, "qt": 0.946352946, "cup": 0.2365882365}
_SPEED = {"kmh": 1.0, "mph": 1.609344, "ms": 3.6, "km/h": 1.0, "m/s": 3.6}
_TEMP = {"c", "f", "k"}


def convert(value: float, frm: str, to: str) -> Optional[Dict[str, str]]:
    """Convert a value between units (length, mass, volume, speed, temperature)."""
    try:
        v = float(value)
        f = (frm or "").strip().lower()
        t = (to or "").strip().lower()
        if f in _TEMP and t in _TEMP:
            c = v if f == "c" else (v - 32) * 5 / 9 if f == "f" else v - 273.15
            out = c if t == "c" else c * 9 / 5 + 32 if t == "f" else c + 273.15
            return {"answer": f"{_fmt(v)}°{f.upper()} = {_fmt(out)}°{t.upper()}"}
        for table in (_LEN, _MASS, _VOL, _SPEED):
            if f in table and t in table:
                out = v * table[f] / table[t]
                return {"answer": f"{_fmt(v)} {frm} = {_fmt(out)} {to}"}
        return None
    except Exception as exc:
        logger.warning("convert failed: %s", exc)
        return None
