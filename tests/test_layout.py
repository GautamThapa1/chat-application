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


# Who may import whom. Services (auth, chat) never import each other; shared
# code (the LLM library, sqlcipher, internal_auth, db_backup) imports no service.
ALLOWED = {
    "backend.llm": (),
    "backend.sqlcipher": (),
    "backend.internal_auth": (),
    "backend.text_match": (),
    "backend.s3_store": (),
    "backend.db_backup": ("backend.sqlcipher", "backend.s3_store"),
    "backend.auth": ("backend.sqlcipher", "backend.internal_auth", "backend.db_backup",
                     "backend.generated"),
    "backend.chat": ("backend.llm", "backend.sqlcipher", "backend.internal_auth",
                     "backend.db_backup", "backend.generated"),
    "backend.records": ("backend.sqlcipher", "backend.internal_auth", "backend.db_backup",
                        "backend.generated", "backend.text_match"),
    # RAG makes its own embeddings, so it may use those two parts of the library.
    "backend.rag": ("backend.sqlcipher", "backend.internal_auth", "backend.db_backup",
                    "backend.generated", "backend.llm.embeddings", "backend.llm.chunking",
                    "backend.llm.gemini_keys", "backend.llm.api_keys",
                    "backend.text_match"),
    "backend.orchestrator": ("backend.generated", "backend.llm"),
}


def _code_files(name: str) -> list[Path]:
    path = ROOT / Path(*name.split("."))
    if path.is_dir():
        return [p for p in path.rglob("*.py") if not p.name.startswith("test_")]
    return [path.with_suffix(".py")]


def test_packages_import_only_what_the_table_allows():
    stray = []
    for package, allowed in ALLOWED.items():
        for path in _code_files(package):
            for module in _imported_modules(path):
                if not module.startswith("backend.") or module.startswith(package):
                    continue
                if not module.startswith(allowed or ("\0",)):
                    stray.append(f"{path.relative_to(ROOT)}: {module}")
    assert stray == []


def test_every_backend_package_is_in_the_table():
    names = {p.name for p in (ROOT / "backend").iterdir()
             if (p.is_dir() and (p / "__init__.py").exists()) or p.suffix == ".py"}
    known = {name.split(".")[1] for name in ALLOWED} | {"generated", "proto"}
    assert {n.removesuffix(".py") for n in names if n != "__init__.py"} <= known


def test_chat_has_no_sql_on_record_tables():
    """Journal entries and tracker records live in records (backend/records)."""
    import re

    sql = re.compile(r"\b(?:FROM|INTO|UPDATE|TABLE|JOIN)\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?"
                     r"(journal_details|journal_entries|tracker_records|tracker_amounts)\b",
                     re.IGNORECASE)
    found = [
        f"{path.relative_to(ROOT)}: {match}"
        for path in _code_files("backend.chat")
        for match in sql.findall(path.read_text())
    ]
    assert found == []


# Clients that reach the internet. Only the orchestrator may use them (plan 3);
# google.genai *types* are plain data and allowed. The shared backend/db_backup.py
# (S3) is the one exception the services still use: each restores its own
# database at startup, before the orchestrator runs.
OUTSIDE_CLIENTS = ("google.genai.Client", "tavily", "httpx", "pywebpush", "boto3", "requests",
                   "qdrant_client")
# RAG is the exception among the services: Gemini (embeddings) and Qdrant.
RAG_CLIENTS = ("google.genai.Client", "qdrant_client")


def _client_imports(package: str, clients: tuple[str, ...]) -> list[str]:
    import ast

    found = []
    for path in _code_files(package):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
                if node.module == "google":
                    names += [f"google.{a.name}.Client" for a in node.names
                              if a.name == "genai"]
            for name in names:
                if name.startswith(clients):
                    found.append(f"{path.relative_to(ROOT)}: {name}")
    return found


def test_services_import_no_outside_client():
    assert [item for service in ("auth", "chat", "records")
            for item in _client_imports(f"backend.{service}", OUTSIDE_CLIENTS)] == []


def test_rag_reaches_only_gemini_and_qdrant():
    others = tuple(name for name in OUTSIDE_CLIENTS if name not in RAG_CLIENTS)
    assert _client_imports("backend.rag", others) == []


def test_only_rag_imports_qdrant():
    assert [item for package in ("backend.orchestrator", "backend.llm")
            for item in _client_imports(package, ("qdrant_client",))] == []


def test_chat_does_not_call_records():
    """Plan 2b: the web app answers cards and serves the library's records
    port itself, so chat holds no records client."""
    callers = [str(path.relative_to(ROOT)) for path in _code_files("backend.chat")
               if any(m.startswith("backend.generated.records_pb2")
                      or m == "backend.generated" and "records_pb2" in path.read_text()
                      for m in _imported_modules(path))]
    assert callers == []


def test_chat_has_no_sql_on_item_tables():
    """Notes, memories, tasks and their reminders, vectors, push subscriptions
    and Undo cards live in records (plan 2b). Chat still creates the old
    tables (unread, dropped one release later) but runs no query on them."""
    import re

    tables = ("items", "item_vectors", "item_embedding_jobs", "item_embedding_dedupe",
              "tasks", "task_reminders", "push_subscriptions", "reply_changes")
    query = re.compile(r"\b(?:FROM|INTO|UPDATE|JOIN)\s+(" + "|".join(tables) + r")\b",
                       re.IGNORECASE)
    found = [f"{path.relative_to(ROOT)}: {match}"
             for path in _code_files("backend.chat") if path.name != "db.py"
             for match in query.findall(path.read_text())]
    # db.py may create and upgrade the old tables (init_db and the schema
    # helpers it calls), nothing else.
    import ast

    db_path = ROOT / "backend/chat/db.py"
    schema = {"init_db", "_allow_journal_items", "_preserve_unowned_table"}
    for node in ast.parse(db_path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name not in schema:
            found += [f"backend/chat/db.py:{node.name}: {match}"
                      for match in query.findall(ast.get_source_segment(db_path.read_text(),
                                                                        node))]
    assert found == []


def test_chat_calls_no_other_service():
    """Chat answers the web app; it calls neither records nor auth."""
    callers = [str(path.relative_to(ROOT)) for path in _code_files("backend.chat")
               for module in _imported_modules(path)
               if module.startswith(("backend.generated.records_pb2_grpc",
                                     "backend.generated.auth_pb2_grpc"))
               or "RecordsServiceStub" in path.read_text()
               or "AuthServiceStub" in path.read_text()]
    assert callers == []
