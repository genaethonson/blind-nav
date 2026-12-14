"""Extract still frames from videos. Frame names start with the video name so you can split
train/valid/test BY VIDEO (avoids near-duplicate frames leaking across splits).

    python scripts/extract_frames.py --videos raw_video --out frames --every 15
"""
import argparse
from pathlib import Path

import cv2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", default="raw_video")
    p.add_argument("--out", default="frames")
    p.add_argument("--every", type=int, default=15, help="keep one frame every N (15 = 0.5 s at 30 fps)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.videos).glob("*.*")):
        cap = cv2.VideoCapture(str(path))
        i = saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                cv2.imwrite(str(out / f"{path.stem}_{i:06d}.jpg"), frame)
                saved += 1
            i += 1
        cap.release()
        print(f"{path.name}: {saved} frames")


if __name__ == "__main__":
    main()
