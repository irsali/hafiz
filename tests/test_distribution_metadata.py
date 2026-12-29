"""The public face of the package: PyPI name, MCP Registry entry, llms.txt.

These files are read by registries and crawlers, not by hafiz. They go stale
silently — a version bump that misses ``server.json`` only shows up when a
registry publish is rejected — so the cheap checks live here instead.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
SERVER = json.loads((ROOT / "server.json").read_text())
README = (ROOT / "README.md").read_text()


def test_distribution_is_not_the_taken_pypi_name():
    # `hafiz` on PyPI is an unrelated project; installing it gives the wrong tool.
    assert PYPROJECT["name"] == "hafiz-memory"


def test_command_names_survive_the_rename():
    scripts = PYPROJECT["scripts"]
    assert scripts["hafiz"] == "hafiz.cli:main"
    # `uvx --from "hafiz-memory[mcp]" hafiz-memory mcp` needs this alias.
    assert scripts["hafiz-memory"] == scripts["hafiz"]


def test_installed_version_lookup_uses_the_distribution_name():
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version(PYPROJECT["name"])
    except PackageNotFoundError:  # running from a tree that was never installed
        return
    assert installed == PYPROJECT["version"]


def test_server_json_matches_pyproject():
    package = SERVER["packages"][0]
    assert package["registryType"] == "pypi"
    assert package["identifier"] == PYPROJECT["name"]
    assert package["version"] == PYPROJECT["version"] == SERVER["version"]
    assert package["transport"] == {"type": "stdio"}


def test_server_json_runs_the_mcp_subcommand_with_its_extra():
    package = SERVER["packages"][0]
    assert package["runtimeHint"] == "uvx"
    assert {"type": "named", "name": "--from", "value": f"{PYPROJECT['name']}[mcp]"} in package[
        "runtimeArguments"
    ]
    assert package["packageArguments"] == [{"type": "positional", "value": "mcp"}]
    assert "mcp" in PYPROJECT["optional-dependencies"]


def test_server_json_limits():
    # Registry limits: description <= 100 chars, name is namespace/server.
    assert len(SERVER["description"]) <= 100
    assert re.fullmatch(r"[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+", SERVER["name"])
    assert SERVER["name"].startswith("io.github.irsali/")


def test_readme_carries_the_registry_ownership_marker():
    # PyPI ownership check: `mcp-name: <name>` on its own line or in a comment.
    assert f"<!-- mcp-name: {SERVER['name']} -->" in README


def test_llms_txt_links_resolve_to_files_in_the_repo():
    text = (ROOT / "llms.txt").read_text()
    assert text.startswith("# Hafiz\n")
    targets = re.findall(r"\(https://github\.com/irsali/hafiz/blob/main/([^)]+)\)", text)
    assert targets
    for rel in targets:
        assert (ROOT / rel).is_file(), f"llms.txt links to missing {rel}"


def test_readme_documents_every_agent_it_lists():
    for command in (
        "hafiz agent install claude-code",
        "hafiz agent install cursor",
        "hafiz agent install github-copilot",
        "hafiz agent install codex",
        "hafiz agent install hermes",
    ):
        assert command in README


def test_migrations_ship_inside_the_package():
    """``hafiz init`` runs Alembic, so the wheel must contain the migrations.

    The wheel packages ``hafiz/`` only. When the migrations sat in a repo-root
    ``alembic/`` folder, a PyPI install looked for them in ``site-packages/alembic``
    (the unrelated Alembic library) and ``hafiz init`` died on first run — while every
    editable install, the only kind anyone develops on, kept working.
    """
    import hafiz
    from hafiz.core.database import _alembic_config

    package_dir = Path(hafiz.__file__).resolve().parent
    script_dir = Path(_alembic_config("sqlite:///x.db").get_main_option("script_location"))
    assert script_dir.resolve().is_relative_to(package_dir)
    assert (script_dir / "env.py").is_file()
    assert any((script_dir / "versions").glob("0001_*.py"))
