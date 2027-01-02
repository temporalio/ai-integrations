from __future__ import annotations

from pathlib import Path

import pytest

import matrix
from conftest import make_python_plugin


def test_matrix_is_ubuntu_min_max_plus_macos_and_windows_at_max() -> None:
    m = matrix.build_matrix(["3.11", "3.12", "3.15"])
    assert [(e["os"], e["runtime"]) for e in m["include"]] == [
        ("ubuntu-latest", "3.11"), ("ubuntu-latest", "3.15"), ("macos-latest", "3.15"), ("windows-latest", "3.15"),
    ]
    dist_cells = [e for e in m["include"] if e["dist"]]
    assert dist_cells == [{"os": "ubuntu-latest", "runtime": "3.15", "dist": True}]


def test_single_version_still_covers_three_operating_systems() -> None:
    assert [e["os"] for e in matrix.build_matrix(["3.12"])["include"]] == ["ubuntu-latest", "macos-latest", "windows-latest"]


def test_java_boot_variants_have_one_artifact_producer() -> None:
    cells = matrix.build_matrix(["17", "21"], ["4.0.8", "4.1.1"])["include"]
    assert len(cells) == 8
    assert {(c["runtime"], c["os"]) for c in cells} == {
        ("17", "ubuntu-latest"), ("21", "ubuntu-latest"), ("21", "macos-latest"), ("21", "windows-latest")}
    assert [c["spring_boot"] for c in cells if c["dist"]] == ["4.0.8"]


def test_errors() -> None:
    with pytest.raises(ValueError):
        matrix.build_matrix([])


def test_cli_reads_plugin_toml(tmp_path: Path) -> None:
    d = make_python_plugin(tmp_path, "fakeplug")
    out = tmp_path / "out"
    result = matrix.main(["--plugin-dir", str(d), "--github-output", str(out)])
    assert result["include"][0]["runtime"] == "3.11"
    assert out.read_text().startswith('matrix={"include":')


def test_cli_preserves_go_patch_floor_and_selects_all_platforms(tmp_path: Path) -> None:
    plugin = tmp_path / "go" / "fakeplug"
    plugin.mkdir(parents=True)
    (plugin / "plugin.toml").write_text('[ci]\nruntime-versions = ["1.26.6", "1.27"]\n')
    result = matrix.main(["--plugin-dir", str(plugin)])
    assert [(cell["os"], cell["runtime"]) for cell in result["include"]] == [
        ("ubuntu-latest", "1.26.6"),
        ("ubuntu-latest", "1.27"),
        ("macos-latest", "1.27"),
        ("windows-latest", "1.27"),
    ]
    assert [cell["runtime"] for cell in result["include"] if cell["dist"]] == ["1.27"]
    assert matrix.main(["--plugin-dir", str(plugin), "--deps", "latest"]) == result


def test_latest_dependencies_can_require_newer_go_toolchains(tmp_path: Path) -> None:
    (tmp_path / "plugin.toml").write_text(
        '[ci]\nruntime-versions = ["1.26.10", "1.27"]\nlatest-runtime-versions = ["1.26.12", "1.27"]\n'
    )
    args = ["--plugin-dir", str(tmp_path)]
    assert matrix.main(args + ["--deps", "locked"]) == matrix.build_matrix(["1.26.10", "1.27"])
    assert matrix.main(args + ["--deps", "latest"]) == matrix.build_matrix(["1.26.12", "1.27"])


def test_dotnet_runtimes_select_all_platforms_with_dist_on_ubuntu(tmp_path: Path) -> None:
    # The generator is runtime-agnostic: for .NET the entries are runtimes, the last one the SDK channel
    # global.json pins, and each cell installs its runtime next to that SDK.
    plugin = tmp_path / "dotnet" / "fakedotnet"
    plugin.mkdir(parents=True)
    (plugin / "plugin.toml").write_text('[ci]\nruntime-versions = ["10.0"]\n')
    result = matrix.main(["--plugin-dir", str(plugin)])
    assert [(cell["os"], cell["runtime"], cell["dist"]) for cell in result["include"]] == [
        ("ubuntu-latest", "10.0", True), ("macos-latest", "10.0", False), ("windows-latest", "10.0", False),
    ]
    (plugin / "plugin.toml").write_text('[ci]\nruntime-versions = ["10.0", "11.0"]\n')
    result = matrix.main(["--plugin-dir", str(plugin)])
    assert len(result["include"]) == 4
    assert [cell["runtime"] for cell in result["include"] if cell["dist"]] == ["11.0"]
