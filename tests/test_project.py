"""Test ProjectBase."""

import json
from pathlib import Path

from koyo.project import ProjectBase


def test_project_dir_gets_suffix(tmp_path: Path) -> None:
    project = ProjectBase(tmp_path / "data")
    assert project.project_dir == tmp_path / "data.project"
    assert project.project_dir.is_dir()


def test_project_dir_with_suffix_is_kept(tmp_path: Path) -> None:
    assert ProjectBase(tmp_path / "data.project").project_dir == tmp_path / "data.project"


def test_existing_project_without_suffix_is_opened_in_place(tmp_path: Path) -> None:
    project_dir = tmp_path / "shared"
    project_dir.mkdir()
    (project_dir / ProjectBase.BASE_FILENAME).write_text(json.dumps({}))
    project = ProjectBase(project_dir)
    assert project.project_dir == project_dir
    assert not (tmp_path / "shared.project").exists()


def test_directory_without_config_gets_suffix(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    assert ProjectBase(tmp_path / "plain").project_dir == tmp_path / "plain.project"
