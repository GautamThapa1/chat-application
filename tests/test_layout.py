"""The repository's package layout: which folders exist and who may import whom."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD_PATHS = ("backend.service", "backend/service", "tests.service", "tests/service")
# Plans and specs are a record of how the code got here; they keep the old names.
HISTORY = ("docs/superpowers/plans/", "docs/superpowers/specs/")


def _tracked_text_files() -> list[Path]:
    names = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    files = []
    for name in names:
        if name.startswith(HISTORY) or name == "tests/test_layout.py":
            continue
        path = ROOT / name
        if path.is_file():
            files.append(path)
    return files


def test_no_backend_service_package_remains():
    assert not (ROOT / "backend" / "service").exists()
    mentions = []
    for path in _tracked_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary files
        if any(old in text for old in OLD_PATHS):
            mentions.append(str(path.relative_to(ROOT)))
    assert mentions == []


def _imported_modules(path: Path) -> list[str]:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
    return names


def _foreign_backend_imports(package: str) -> list[str]:
    """Imports of other backend packages from `package`'s code (tests excluded)."""
    folder = ROOT / "backend" / package
    assert folder.is_dir(), f"backend/{package} is missing"
    found = []
    for path in folder.rglob("*.py"):
        if path.name.startswith("test_"):
            continue
        for module in _imported_modules(path):
            if module.startswith("backend.") and not module.startswith(f"backend.{package}"):
                found.append(f"{path.relative_to(ROOT)}: {module}")
    return found


def test_llm_imports_nothing_from_backend():
    assert _foreign_backend_imports("llm") == []
