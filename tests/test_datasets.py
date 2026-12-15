"""Unit tests: dataset YAML path resolution."""
from pathlib import Path

import yaml

from blindnav.datasets import resolved_data_yaml


def test_relative_path_becomes_absolute(tmp_path, monkeypatch):
    cfg = tmp_path / "d.yaml"
    cfg.write_text("path: datasets/indoor\ntrain: train/images\nval: valid/images\nnames:\n  0: person\n")
    monkeypatch.chdir(tmp_path)
    out = resolved_data_yaml(cfg, out_dir=tmp_path / "runs")
    data = yaml.safe_load(Path(out).read_text())
    assert Path(data["path"]).is_absolute()
    assert Path(data["path"]) == (tmp_path / "datasets" / "indoor").resolve()
    assert data["train"] == "train/images" and data["names"] == {0: "person"}


def test_absolute_path_is_kept(tmp_path):
    cfg = tmp_path / "d.yaml"
    target = (tmp_path / "somewhere").resolve()
    cfg.write_text(f"path: {target.as_posix()}\ntrain: t\nval: v\nnames:\n  0: a\n")
    data = yaml.safe_load(Path(resolved_data_yaml(cfg, out_dir=tmp_path / "o")).read_text())
    assert Path(data["path"]) == target


def test_repo_dataset_yaml_resolves_and_lists_six_classes(monkeypatch, tmp_path):
    repo = Path(__file__).parent.parent
    monkeypatch.chdir(repo)
    data = yaml.safe_load(Path(resolved_data_yaml(repo / "data" / "indoor.yaml", out_dir=tmp_path)).read_text())
    assert data["path"].replace("\\", "/").endswith("datasets/indoor")
    assert list(data["names"].values()) == ["backpack", "chair", "door", "person", "table", "trash_can"]
