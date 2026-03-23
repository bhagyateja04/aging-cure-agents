"""
Execute a Jupyter notebook and capture results as an agent-style report.
Uses in-process execution (no Jupyter kernel) to avoid "No such kernel named python3".
"""

from __future__ import annotations

import io
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def run_notebook(
    notebook_path: Path | str,
    cwd: Optional[Path] = None,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    """
    Execute a Jupyter notebook in-process (no kernel) and return a report dict.
    - findings: str (stdout)
    - cure_solutions, new_ideas, improvements: lists
    - success: bool, error: str | None
    """
    path = Path(notebook_path)
    if not path.is_file() or path.suffix != ".ipynb":
        logger.warning("Invalid notebook path: %s (cwd=%s)", path, Path.cwd())
        return {
            "findings": f"Notebook not found or invalid: {path}",
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "error": "Invalid notebook path",
        }
    work_dir = Path(cwd or path.parent).resolve()

    try:
        import nbformat
    except ImportError:
        return {
            "findings": "nbformat not installed; pip install nbformat",
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "error": "nbformat not installed",
        }

    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    old_cwd = os.getcwd()
    try:
        sys.stdout = stdout_capture
        os.chdir(work_dir)
        with open(path, encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        _execute_notebook_inprocess(nb)
    except Exception as e:
        logger.warning("Notebook execution failed for %s: %s", path.name, e)
        return {
            "findings": stdout_capture.getvalue() or str(e),
            "cure_solutions": [],
            "new_ideas": [],
            "improvements": [],
            "success": False,
            "error": str(e),
        }
    finally:
        sys.stdout = old_stdout
        os.chdir(old_cwd)

    out_text = stdout_capture.getvalue()
    findings = out_text[:8000] if out_text else "Notebook executed; no stdout captured."
    return {
        "findings": findings,
        "cure_solutions": _extract_cure_like(findings),
        "new_ideas": _extract_ideas(findings),
        "improvements": _extract_improvements(findings),
        "success": True,
        "error": None,
    }


def _execute_notebook_inprocess(nb: Any) -> None:
    """Run each code cell in the current Python process. No Jupyter kernel."""
    namespace: dict[str, Any] = {}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        source = cell.source
        if isinstance(source, list):
            source = "".join(source)
        source = source.strip()
        if not source:
            continue
        try:
            exec(compile(source, f"<cell {cell.get('id', '')}>", "exec"), namespace)
        except Exception as e:
            # Log but continue; last error may appear in stdout
            print(f"[Notebook cell error: {e}]", file=sys.stdout)


def _extract_cure_like(text: str) -> list[str]:
    ideas = []
    for line in text.splitlines():
        line = line.strip()
        if not line or len(line) < 20:
            continue
        if any(k in line.lower() for k in ("predict", "model", "accuracy", "auc", "risk", "outcome", "efficacy")):
            ideas.append(line[:500])
        if len(ideas) >= 5:
            break
    return ideas[:5]


def _extract_ideas(text: str) -> list[str]:
    ideas = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) > 30 and any(k in line.lower() for k in ("suggest", "recommend", "improve", "feature")):
            ideas.append(line[:300])
    return ideas[:3]


def _extract_improvements(text: str) -> list[str]:
    return _extract_ideas(text)
