"""Every script still starts, and every import inside the project points at something real."""

import ast
import importlib
from pathlib import Path

import pytest

from tests.conftest import REPO, load_script

SCRIPTS = sorted([*REPO.glob("scripts/**/*.py"), REPO / "app" / "run.py"])
CODE = sorted({*SCRIPTS, *(REPO / "src").rglob("*.py"), *(REPO / "app").rglob("*.py")})


@pytest.mark.parametrize("path", [p for p in SCRIPTS if p.stem != "log_mlflow"], ids=lambda p: p.stem)
def test_script_loads(path):  # log_mlflow runs in its own container, where MLflow is installed
    assert callable(load_script(path.stem).main)


@pytest.mark.parametrize("path", CODE, ids=lambda p: str(p.relative_to(REPO)))
def test_project_imports_exist(path):
    """Also checks imports written inside functions, which only fail when that line runs."""
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in ("omnibarta", "app"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                if not hasattr(module, alias.name):
                    importlib.import_module(f"{node.module}.{alias.name}")
