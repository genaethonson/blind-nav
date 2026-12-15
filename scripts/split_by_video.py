"""Assign whole VIDEOS to train / valid / test and copy their frames into split folders.

Frames from one video are near-duplicates, so they must never be spread across splits (that inflates test
accuracy). Frame names must look like <video>_<index>.jpg, which scripts/extract_frames.py produces.

    python scripts/split_by_video.py --frames frames --out datasets_stage
    python scripts/split_by_video.py --test-videos classroom3 hallway1      # choose test videos yourself

Writes datasets_stage/{train,valid,test}/ and datasets_stage/splits.csv (keep it for your report).
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def video_id(path: Path) -> str:
    return path.stem.rsplit("_", 1)[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default="frames")
    p.add_argument("--out", default="datasets_stage")
    p.add_argument("--valid", type=float, default=0.15, help="fraction of videos for validation")
    p.add_argument("--test", type=float, default=0.15, help="fraction of videos for test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-videos", nargs="*", default=[], help="video names (stems) forced into test")
    p.add_argument("--valid-videos", nargs="*", default=[], help="video names (stems) forced into valid")
    args = p.parse_args()

    groups = defaultdict(list)
    for f in sorted(Path(args.frames).glob("*.jpg")):
        groups[video_id(f)].append(f)
    if not groups:
        raise SystemExit(f"No .jpg frames found in {args.frames}")

    videos = sorted(groups)
    unknown = [v for v in args.test_videos + args.valid_videos if v not in groups]
    if unknown:
        raise SystemExit(f"Unknown video names: {unknown}. Available: {videos}")

    assign = {v: "test" for v in args.test_videos}
    assign.update({v: "valid" for v in args.valid_videos})
    rest = [v for v in videos if v not in assign]
    random.Random(args.seed).shuffle(rest)

    n_test = max(0, round(len(videos) * args.test) - len(args.test_videos))
    n_valid = max(0, round(len(videos) * args.valid) - len(args.valid_videos))
    if not args.test_videos:
        n_test = max(1, n_test)
    if not args.valid_videos:
        n_valid = max(1, n_valid)
    for v in rest[:n_test]:
        assign[v] = "test"
    for v in rest[n_test:n_test + n_valid]:
        assign[v] = "valid"
    for v in rest[n_test + n_valid:]:
        assign[v] = "train"

    out = Path(args.out)
    counts = defaultdict(int)
    rows = []
    for v in videos:
        split = assign[v]
        dest = out / split
        dest.mkdir(parents=True, exist_ok=True)
        for f in groups[v]:
            shutil.copy2(f, dest / f.name)
        counts[split] += len(groups[v])
        rows.append((v, split, len(groups[v])))

    with open(out / "splits.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "split", "frames"])
        w.writerows(rows)

    print(f"{len(videos)} videos -> " + ", ".join(
        f"{s}: {sum(1 for v in videos if assign[v] == s)} videos / {counts[s]} frames"
        for s in ("train", "valid", "test")))
    print(f"Wrote {out / 'splits.csv'}")


if __name__ == "__main__":
    main()
