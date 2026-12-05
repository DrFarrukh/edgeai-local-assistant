"""Sandboxed execution of small, model-written Python (opt-in math/code tool).

NOT a hard security boundary. Mitigations:
  - runs in a separate `python -I` process (isolated: ignores PYTHON* env & user site)
  - `cwd` forced to a throwaway temp dir
  - wall-clock timeout + output cap
  - a preamble that removes the most obvious escape hatches (socket, subprocess,
    os.system/popen, destructive file writes) — best-effort, defence in depth.

Returns {"ok", "output", "latex", "error"}.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from typing import Any, Dict

logger = logging.getLogger(__name__)

_TIMEOUT = 12
_MAX_OUTPUT = 8000

_PREAMBLE = r"""
import builtins, sys
# --- best-effort lockdown of common escape hatches -------------------------
try:
    import socket as _s
    _s.socket = None; _s.create_connection = None; _s.getaddrinfo = None
except Exception:
    pass
for _name in ("system", "popen", "remove", "unlink", "rmdir", "removedirs", "rename",
              "chmod", "chown", "kill", "fork", "execv", "execve", "spawnl"):
    try:
        import os as _os
        if hasattr(_os, _name):
            setattr(_os, _name, None)
    except Exception:
        pass
try:
    import subprocess as _sub
    _sub.Popen = None; _sub.run = None; _sub.call = None; _sub.check_output = None
except Exception:
    pass
try:
    import shutil as _sh
    _sh.rmtree = None
except Exception:
    pass
_real_open = builtins.open
def _safe_open(file, mode="r", *a, **k):
    # allow reading only; block write/append/exec
    if any(c in str(mode) for c in "wax+"):
        raise PermissionError("file writes are disabled in the sandbox")
    return _real_open(file, mode, *a, **k)
builtins.open = _safe_open
# --- end lockdown ----------------------------------------------------------

import sympy as sp  # noqa: E402
import numpy as np   # noqa: E402

__result__ = None
__user_error__ = None
"""

_EPILOGUE = r"""
import json as _json, sympy as _sp
_out = []
_plot_b64 = None
# If the user code produced a matplotlib figure, capture it in-memory (no disk).
try:
    import matplotlib.pyplot as _plt
    if _plt.get_fignums():
        import io as _io, base64 as _b64
        _buf = _io.BytesIO()
        _plt.savefig(_buf, format="png", dpi=110, bbox_inches="tight")
        _plot_b64 = _b64.b64encode(_buf.getvalue()).decode("ascii")
        _plt.close("all")
except Exception:
    pass
try:
    _r = __result__
    if isinstance(_r, (_sp.Basic, list, tuple, set)):
        try:
            _out.append({"latex": _sp.latex(_r if not isinstance(_r, set) else list(_r))})
        except Exception:
            pass
    elif _r is not None:
        _out.append({"latex": _sp.latex(_r)})
except Exception:
    pass
print("\n__SANDBOX_JSON__" + _json.dumps({"results": _out, "plot": _plot_b64}))
"""


def run_python(code: str) -> Dict[str, Any]:
    """Execute `code` in the sandbox; return stdout + any LaTeX result."""
    code = (code or "").strip()
    if not code:
        return {"ok": False, "output": "", "latex": [], "error": "empty code"}
    if len(code) > 8000:
        return {"ok": False, "output": "", "latex": [], "error": "code too long"}

    program = _PREAMBLE + "\n" + code + "\n" + _EPILOGUE
    try:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", program],
                capture_output=True,
                text=True,
                timeout=_TIMEOUT,
                cwd=tmp,
                env={"PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg"},
            )
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": "", "latex": [], "error": f"timed out after {_TIMEOUT}s"}
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "output": "", "latex": [], "error": str(exc)}

    raw = proc.stdout or ""
    err = (proc.stderr or "")[:_MAX_OUTPUT]
    latex: list[str] = []
    plot_b64 = None
    # Extract the trailing JSON block BEFORE truncating (it may carry a large
    # base64 plot), then cap only the human-facing output.
    marker = "__SANDBOX_JSON__"
    out = raw
    if marker in raw:
        head, _, tail = raw.rpartition(marker)
        out = head
        try:
            import json

            payload = json.loads(tail.strip().splitlines()[0])
            latex = [r["latex"] for r in payload.get("results", []) if r.get("latex")]
            plot_b64 = payload.get("plot")
        except Exception:
            pass
    out = out[:_MAX_OUTPUT]
    ok = proc.returncode == 0
    return {
        "ok": ok,
        "output": out.strip(),
        "latex": latex,
        "plot": plot_b64,
        "error": None if ok else (err.strip().splitlines()[-1] if err.strip() else "execution failed"),
    }
