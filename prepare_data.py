r"""
Converts the BDD100K dataset (Kaggle: solesensei/solesensei_bdd100k) into
YOLO format so we can fine-tune a detector on it.

Note on classes: BDD100K doesn't actually have cone/barrier/stop_sign labels.
Checked this directly by scanning the label json - the real categories are:
person, rider, car, truck, bus, train, motor, bike, traffic light, traffic sign
(plus drivable area / lane which are segmentation, not boxes, so we skip those).

Since there's no dedicated stop sign class, "traffic sign" is used as a stand-in
for it here. It's not perfect (traffic sign covers every kind of road sign, not
just stop signs) but it's the closest thing available without pulling in another
dataset. Worth mentioning as a limitation in the writeup.

Usage:
    python prepare_data.py --bdd_root /home/shivansh/Documents/archive --out_dir data/yolo_dataset

The --bdd_root should be the folder that contains both bdd100k/ (images) and
bdd100k_labels_release/ (json labels) - the script walks the whole tree to
find them, so it doesn't matter exactly how deep they're nested.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

CLASSES = ["person", "rider", "car", "truck", "bus", "train",
           "motor", "bike", "traffic light", "stop sign"]

CATEGORY_TO_ID = {
    "person": 0, "rider": 1, "car": 2, "truck": 3, "bus": 4, "train": 5,
    "motor": 6, "bike": 7, "traffic light": 8, "traffic sign": 9,
}


def find_dataset_files(root):
    train_json = val_json = train_imgs = val_imgs = None

    for dirpath, _, files in os.walk(root):
        for f in files:
            if f == "bdd100k_labels_images_train.json":
                train_json = os.path.join(dirpath, f)
            elif f == "bdd100k_labels_images_val.json":
                val_json = os.path.join(dirpath, f)
        p = dirpath.replace("\\", "/")
        if p.endswith("100k/train"):
            train_imgs = dirpath
        elif p.endswith("100k/val"):
            val_imgs = dirpath

    if not all([train_json, val_json, train_imgs, val_imgs]):
        raise FileNotFoundError(f"Couldn't find the dataset files under {root}, "
                                 f"double check the folder was extracted properly")

    print("found:")
    print(" train json:", train_json)
    print(" val json:  ", val_json)
    print(" train imgs:", train_imgs)
    print(" val imgs:  ", val_imgs)
    return train_json, val_json, train_imgs, val_imgs


def index_images(img_dir):
    # some kaggle re-uploads nest images an extra level or two deep, so just
    # walk the whole thing and match by filename instead of assuming a flat folder
    idx = {}
    for dirpath, _, files in os.walk(img_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".png", ".jpeg")) and f not in idx:
                idx[f] = os.path.join(dirpath, f)
    return idx


def convert(json_path, img_dir, out_dir):
    labels_dir = Path(out_dir, "labels")
    images_dir = Path(out_dir, "images")
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {json_path} ...")
    with open(json_path) as f:
        records = json.load(f)
    print(f"{len(records)} records loaded, converting...")

    img_index = index_images(img_dir)

    n_ok = 0
    for i, rec in enumerate(records):
        if i % 10000 == 0 and i:
            print(f"  {i}/{len(records)}")

        name = rec["name"]
        lines = []
        for obj in rec.get("labels", []):
            cat = obj.get("category")
            box = obj.get("box2d")
            if cat not in CATEGORY_TO_ID or not box:
                continue
            cls_id = CATEGORY_TO_ID[cat]
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
            cx, cy = (x1 + x2) / 2 / 1280, (y1 + y2) / 2 / 720
            w, h = (x2 - x1) / 1280, (y2 - y1) / 720
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        if not lines:
            continue

        src = img_index.get(name)
        if not src:
            continue

        dst = images_dir / name
        if not dst.exists():
            try:
                os.symlink(os.path.abspath(src), dst)
            except OSError:
                shutil.copy2(src, dst)

        (labels_dir / name.replace(".jpg", ".txt")).write_text("\n".join(lines))
        n_ok += 1

    print(f"done: {n_ok} images with labels")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bdd_root", required=True)
    parser.add_argument("--out_dir", default="data/yolo_dataset")
    args = parser.parse_args()

    train_json, val_json, train_imgs, val_imgs = find_dataset_files(args.bdd_root)

    print("\n--- train split ---")
    convert(train_json, train_imgs, os.path.join(args.out_dir, "train"))
    print("\n--- val split ---")
    convert(val_json, val_imgs, os.path.join(args.out_dir, "val"))

    # data.yaml - use absolute paths, ultralytics gets confused by relative
    # ones here since it resolves them relative to the yaml file's own folder
    train_path = os.path.abspath(os.path.join(args.out_dir, "train", "images"))
    val_path = os.path.abspath(os.path.join(args.out_dir, "val", "images"))
    yaml_text = f"train: {train_path}\nval: {val_path}\nnc: {len(CLASSES)}\nnames: {CLASSES}\n"
    Path(args.out_dir, "data.yaml").write_text(yaml_text)
    print(f"\nwrote {args.out_dir}/data.yaml")


if __name__ == "__main__":
    main()
