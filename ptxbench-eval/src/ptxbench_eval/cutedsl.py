"""CuTeDSL source reference and CPU-only submission preflight."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .python_kernel import validation_error as validation_error


def source_snapshot(root: Path) -> dict[str, Any]:
    """Describe the read-only mount without validating the source tree."""
    if not root.is_dir():
        raise ValueError(f"cutedsl_source is not a directory: {root}")

    # The version is only a prompt hint. Never import the mounted code.
    try:
        init = (root / "cutlass/__init__.py").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        init = ""
    match = re.search(r"""^__version__\s*=\s*["']([\w.+-]+)["']""", init, re.MULTILINE)
    return {
        "source": str(root.resolve()),
        "workspace_path": "cutedsl",
        "version": match.group(1) if match else None,
    }
