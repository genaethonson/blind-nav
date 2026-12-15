"""Count images and labeled instances per class in each split (a table for your report).

    python scripts/class_counts.py
    python scripts/class_counts.py --root datasets/indoor --config data/indoor.yaml

Also flags label lines that are polygons (more than 5 numbers) instead of plain boxes.
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml

SPLITS = ("train", "valid", "test")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="datasets/indoor")
    p.add_argument("--config", default="data/indoor.yaml")
    args = p.parse_args()

    names = {int(k): v for k, v in yaml.safe_load(Path(args.config).read_text())["names"].items()}
    inst = {s: Counter() for s in SPLITS}
    imgs = {s: Counter() for s in SPLITS}
    polygons = Counter()
    n_images = Counter()

    for s in SPLITS:
        label_dir = Path(args.root) / s / "labels"
        files = sorted(label_dir.glob("*.txt"))
        n_images[s] = len(files)
        for f in files:
            seen = set()
            for line in f.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                cls = int(parts[0])
                inst[s][cls] += 1
                seen.add(cls)
                if len(parts) > 5:
                    polygons[s] += 1
            for cls in seen:
                imgs[s][cls] += 1

    header = f"{'class':<12}" + "".join(f"{s + ' inst':>12}{s + ' img':>10}" for s in SPLITS)
    print(header)
    print("-" * len(header))
    for idx in sorted(names):
        row = f"{names[idx]:<12}"
        for s in SPLITS:
            row += f"{inst[s][idx]:>12}{imgs[s][idx]:>10}"
        print(row)
    print("-" * len(header))
    print(f"{'label files':<12}" + "".join(f"{n_images[s]:>12}{'':>10}" for s in SPLITS))
    if polygons:
        print("\nPolygon label lines (not plain boxes): " +
              ", ".join(f"{s}: {polygons[s]}" for s in SPLITS if polygons[s]))
        print("Detection training uses their bounding boxes; the 'segments' warning is harmless.")


if __name__ == "__main__":
    main()
