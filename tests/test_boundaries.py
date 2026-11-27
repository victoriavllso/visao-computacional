"""The pipelines stay independent: each runs without loading another.

The classical back pipeline (vision/back), the learned one (vision/back_ml)
and the front one (vision/front) share only vision/common (OCR, text rules,
result types, the ONNX detector). Two checks: importing a pipeline in a
fresh interpreter loads no other (indirect imports count), and no import
statement in a pipeline's files names another (imports inside functions
count). Only the callers above the pipelines (evaluation, app, training)
and back_ml/hybrid.py, which combines two results it is given, see more
than one.
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src"
PIPELINES = ("vision.back", "vision.back_ml", "vision.front")
# What each package may not import.
FORBIDDEN = {
    "vision.back": {"vision.back_ml", "vision.front"},
    "vision.back_ml": {"vision.back", "vision.front"},
    "vision.front": {"vision.back", "vision.back_ml"},
    "vision.common": set(PIPELINES),
}


def loaded(*modules):
    """The vision.* modules (and pytesseract) loaded by importing `modules`."""
    code = (
        f"import sys; sys.path.insert(0, {str(SRC)!r})\n"
        + "".join(f"import {m}\n" for m in modules)
        + "import json; print(json.dumps(sorted(m for m in sys.modules"
        " if m.startswith('vision.') or m == 'pytesseract')))"
    )
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(json.loads(output.stdout))


def under(modules, package):
    """The modules in `package` (vision.back does not contain vision.back_ml)."""
    return {m for m in modules if m == package or m.startswith(package + ".")}


def modules_of(package):
    folder = SRC / Path(*package.split("."))
    modules = [f"{package}.{p.stem}" for p in sorted(folder.glob("[!_]*.py"))]
    assert modules, f"no modules in {folder}"
    return modules


@pytest.mark.parametrize("package", list(FORBIDDEN))
def test_importing_a_package_loads_no_other_pipeline(package):
    modules = loaded(*modules_of(package))
    for other in FORBIDDEN[package]:
        assert under(modules, other) == set(), f"{package} loads {other}"


def test_tesseract_is_the_classical_pipeline_s_only():
    assert "pytesseract" not in loaded(*modules_of("vision.back_ml"))
    assert "pytesseract" not in loaded(*modules_of("vision.common"))


def imported_names(path):
    """Every module an import statement of the file names, at any depth."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize("package", list(FORBIDDEN))
def test_no_import_statement_names_another_pipeline(package):
    folder = SRC / Path(*package.split("."))
    found = []
    for path in sorted(folder.glob("*.py")):
        for name in set(imported_names(path)):
            found += [
                f"{path.name}: {name}"
                for other in FORBIDDEN[package]
                if name == other or name.startswith(other + ".")
            ]
    assert found == []
