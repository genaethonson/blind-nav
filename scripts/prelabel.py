"""Draft YOLO labels with the pretrained COCO model so you only have to CORRECT them.

COCO knows person, chair, table, backpack. It does NOT know door, whiteboard or trash can: label those by hand.
Always review the drafts; they will contain mistakes and misses.

    python scripts/prelabel.py --images datasets_stage/train
    python scripts/prelabel.py --images datasets_stage/valid
    python scripts/prelabel.py --images datasets_stage/test

Writes a <image>.txt next to each image (YOLO format: class x_center y_center width height, normalised), plus
classes.txt and data.yaml in the folder, which Roboflow can read when you upload images and labels together.
Class numbers follow data/indoor.yaml.
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

# COCO class name -> our class NAME. The class number is looked up from data/indoor.yaml,
# so this keeps working if the class order changes.
COCO_TO_NAME = {"person": "person", "chair": "chair", "dining table": "table", "backpack": "backpack"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--conf", type=float, default=0.5, help="higher = fewer but safer draft boxes")
    p.add_argument("--config", default="data/indoor.yaml")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    folder = Path(args.images)
    names = yaml.safe_load(Path(args.config).read_text())["names"]
    name_to_idx = {v: int(k) for k, v in names.items()}
    coco_to_ours = {c: name_to_idx[n] for c, n in COCO_TO_NAME.items() if n in name_to_idx}
    (folder / "classes.txt").write_text("\n".join(names[i] for i in sorted(names)) + "\n")
    (folder / "data.yaml").write_text(yaml.safe_dump({"names": {int(k): v for k, v in names.items()}}))

    model = YOLO(args.model)
    images = sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.png")))
    written = skipped = 0
    for img in images:
        label = img.with_suffix(".txt")
        if label.exists() and not args.overwrite:
            skipped += 1
            continue
        result = model.predict(str(img), conf=args.conf, verbose=False)[0]
        lines = []
        for cls, box in zip(result.boxes.cls.int().tolist(), result.boxes.xywhn.tolist()):
            ours = coco_to_ours.get(result.names[cls])
            if ours is not None:
                x, y, w, h = box
                lines.append(f"{ours} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        label.write_text("\n".join(lines) + ("\n" if lines else ""))
        written += 1
    print(f"{len(images)} images: wrote {written} label files, skipped {skipped} existing.")


if __name__ == "__main__":
    main()
