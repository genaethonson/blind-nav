# Dataset plan

Classes (see `data/indoor.yaml`): person, chair, table, door, whiteboard, backpack, trash_can.

## Sources
1. **Your own footage (most valuable).** Film the demo classroom, hallways and a couple of other rooms at chest
   height in portrait, with different lighting and crowding. Use `scripts/extract_frames.py`.
2. **Roboflow Universe.** Search for classroom, indoor, door, whiteboard and chair datasets. Export as YOLOv8 and
   remap class names to match `data/indoor.yaml`. Check each dataset's license.
3. **Open Images (optional).** Can be filtered by class with the FiftyOne library. Verify the exact class names
   first (for example whether "Whiteboard" and a trash-can class exist) before relying on it.

The assignment stresses a large dataset and high performance: aim for several thousand labeled images in total, with
a few hundred instances per class, and keep a large share from the demo environment.

## Rules that protect your results
- **Split by scene or video, not by random frame.** Neighbouring frames are near-duplicates; a random split leaks
  them across train and test and inflates mAP.
- Label every visible instance, and be consistent (the whole door including frame, the whole tabletop, and so on).
- Keep a test split that is never used for tuning; `train/train.py` reports metrics on it.
- Record the dataset version (Roboflow version number or cloud bucket path) with `--dataset-version`.
- Keep a short table of images per class and per split in your report.

## Layout
```
datasets/indoor/{train,valid,test}/{images,labels}
```
`datasets/` is git-ignored; store the data in cloud storage.
