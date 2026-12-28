"""Every notebook parses, compiles, has no stored error and no hardcoded key."""
import ast
import re
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(p for p in ROOT.rglob("*.ipynb")
                   if not any(part.startswith(".") or part == "venv"
                              for part in p.relative_to(ROOT).parts))
SECRET = re.compile(r"['\"][0-9a-f]{32}['\"]|['\"][0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}['\"]")


def test_notebooks_found():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook(path):
    nb = nbformat.read(path, as_version=nbformat.NO_CONVERT)
    nbformat.validate(nb)
    for i, cell in enumerate(nb.cells):
        assert not SECRET.search(cell.source), f"possible API key in cell {i}"
        if cell.cell_type != "code":
            continue
        ast.parse(re.sub(r"(?m)^\s*[%!].*$", "", cell.source), filename=f"{path.name}[{i}]")
        assert all(o.output_type != "error" for o in cell.outputs), f"error output in cell {i}"
