"""Dataset-config helpers (pure Python, no ML imports, easy to test)."""
from pathlib import Path
from typing import Union

import yaml


def resolved_data_yaml(data_path: Union[str, Path], out_dir: Union[str, Path] = "runs") -> str:
    """Write a copy of a YOLO dataset YAML whose `path:` is absolute, and return the copy's path.

    Ultralytics resolves a RELATIVE `path:` against its own global `datasets_dir` setting (which may point at
    a different project's folder), not against the current directory. Making it absolute avoids that.
    A relative path is taken relative to the current working directory (run from the repo root).
    """
    cfg = yaml.safe_load(Path(data_path).read_text())
    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    cfg["path"] = str(root)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "data_resolved.yaml"
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(target)
