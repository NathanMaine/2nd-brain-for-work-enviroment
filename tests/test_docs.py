"""Documentation coverage: every public surface must be documented, every link must resolve.

Fails when a route, setting, MCP tool, CLI command, script command, node type or edge type
is added without documentation, or when a relative Markdown link or anchor breaks.
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _markdown_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "*.md", "**/*.md"], cwd=ROOT,
                         capture_output=True, text=True, check=False).stdout.split()
    files = {ROOT / f for f in out}
    files |= set(ROOT.glob("*.md")) | set(DOCS.glob("*.md"))
    return sorted(f for f in files if f.exists() and ".github" not in f.parts)


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------

def _routes() -> list[tuple[str, str]]:
    from fastapi.routing import APIRoute
    from forge.api.main import app

    found = []
    for route in app.routes:
        if isinstance(route, APIRoute) and route.include_in_schema:
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                found.append((method, route.path))
    return found


@pytest.mark.parametrize("method,path", _routes())
def test_every_route_documented(method, path):
    doc = _read("docs/API_REFERENCE.md")
    assert f"`{method} {path}" in doc or (f"{method} {path}" in doc) or (
        path.startswith("/api/graph/") and f"`{method} {path}`" in doc
    ), f"{method} {path} missing from docs/API_REFERENCE.md"


# ---------------------------------------------------------------------------
# Environment variables
# ---------------------------------------------------------------------------

_ENV_PATTERNS = [
    re.compile(r'os\.environ\.get\(\s*"([A-Z][A-Z0-9_]+)"'),
    re.compile(r'_bool\(\s*"([A-Z][A-Z0-9_]+)"'),
]
_SHELL_USER_VARS = re.compile(r'\$\{([A-Z][A-Z0-9_]+):-')


def _env_vars() -> list[str]:
    names: set[str] = set()
    for path in list((ROOT / "forge").rglob("*.py")) + [ROOT / "examples" / "kb.py",
                                                         ROOT / "scripts" / "smoke_test.py"]:
        text = path.read_text(encoding="utf-8")
        for pattern in _ENV_PATTERNS:
            names.update(pattern.findall(text))
    for rel in ("scripts/models.sh", "docker-compose.yml"):
        names.update(_SHELL_USER_VARS.findall(_read(rel)))
    names.discard("HOME")
    return sorted(names)


@pytest.mark.parametrize("name", _env_vars())
def test_every_setting_documented(name):
    assert f"`{name}`" in _read("docs/CONFIGURATION.md"), f"{name} missing from docs/CONFIGURATION.md"


def test_env_example_only_names_documented_settings():
    documented = _read("docs/CONFIGURATION.md")
    for name in re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", _read(".env.example"), re.M):
        assert f"`{name}`" in documented, f".env.example mentions undocumented {name}"


# ---------------------------------------------------------------------------
# MCP tools, CLI commands, script commands
# ---------------------------------------------------------------------------

def _mcp_tools() -> list[str]:
    from forge.mcp.tools import TOOL_DEFINITIONS
    return [t["name"] for t in TOOL_DEFINITIONS]


@pytest.mark.parametrize("tool", _mcp_tools())
def test_every_mcp_tool_documented(tool):
    assert f"`{tool}`" in _read("docs/MCP_TOOLS.md"), f"MCP tool {tool} missing from docs/MCP_TOOLS.md"


def test_mcp_tool_count_matches_docs():
    count = len(_mcp_tools())
    assert f"the {count} MCP tools" in _read("docs/ARCHITECTURE.md")


def _kb_commands() -> list[str]:
    return re.findall(r'sub\.add_parser\("([a-z-]+)"', _read("examples/kb.py"))


@pytest.mark.parametrize("command", _kb_commands())
def test_every_cli_command_documented(command):
    guide = _read("docs/USER_GUIDE.md")
    assert re.search(rf"kb\.py {re.escape(command)}\b", guide), f"kb.py {command} missing from docs/USER_GUIDE.md"


def _models_commands() -> list[str]:
    case_block = _read("scripts/models.sh").split('case "${1:-}" in', 1)[1]
    return [c for c in re.findall(r"^\s+([a-z]+)\)", case_block, re.M)]


@pytest.mark.parametrize("command", _models_commands())
def test_every_models_command_documented(command):
    docs = _read("docs/SETUP.md") + _read("docs/OPERATIONS.md") + _read("docs/CONFIGURATION.md")
    assert f"scripts/models.sh {command}" in docs, f"scripts/models.sh {command} undocumented"


# ---------------------------------------------------------------------------
# Graph vocabulary
# ---------------------------------------------------------------------------

def _types():
    from forge.graph.models import EdgeType, NodeType
    return [("node", t.value) for t in NodeType] + [("edge", t.value) for t in EdgeType]


@pytest.mark.parametrize("kind,value", _types())
def test_every_graph_type_documented(kind, value):
    assert f"`{value}`" in _read("docs/GRAPH_ALGORITHMS.md"), f"{kind} type {value} undocumented"


# ---------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------

_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def _anchor(heading: str) -> str:
    text = re.sub(r"`", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    anchors, in_code = set(), False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and line.startswith("#"):
            anchors.add(_anchor(line.lstrip("#")))
    return anchors


def _links():
    for md in _markdown_files():
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
        for target in _LINK.findall(text):
            if re.match(r"^[a-z]+:", target):
                continue
            yield pytest.param(md, target, id=f"{md.relative_to(ROOT)}->{target}")


@pytest.mark.parametrize("md,target", list(_links()))
def test_relative_links_resolve(md, target):
    file_part, _, anchor = target.partition("#")
    dest = (md.parent / file_part).resolve() if file_part else md
    assert dest.exists(), f"{md.relative_to(ROOT)} links to missing {target}"
    if anchor and dest.suffix == ".md":
        assert anchor in _anchors(dest), f"{md.relative_to(ROOT)}: anchor #{anchor} not in {dest.name}"


# Docs that a copy of the repository keeps private and the README does not link, one file name per line.
# The file is optional and absent from the public copy.
_INTERNAL_LIST = ROOT / "tests" / "internal_docs.txt"
INTERNAL_DOCS = set(_INTERNAL_LIST.read_text().split()) if _INTERNAL_LIST.exists() else set()


def test_readme_indexes_every_doc():
    readme = _read("README.md")
    for doc in DOCS.glob("*.md"):
        if doc.name in INTERNAL_DOCS:
            continue
        assert f"(docs/{doc.name})" in readme, f"README.md does not link docs/{doc.name}"
