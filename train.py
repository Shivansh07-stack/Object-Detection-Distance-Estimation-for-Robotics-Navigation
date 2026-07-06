"""
Fine-tunes YOLOv8n (pretrained on COCO) on our BDD100K data.

Starting from a pretrained model instead of training from scratch since we
don't have anywhere near enough data/compute for that, and the backbone
already knows generic shapes/edges/textures which transfers over fine.
"""

import argparse
import glob
import os

import torch
from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = args.device or (0 if torch.cuda.is_available() else "cpu")
    print("training on:", device)

    model = YOLO("yolov8n.pt")
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        freeze=10,       # keep early backbone layers frozen, only tuning the rest
        lr0=0.001,
        patience=15,
        optimizer="AdamW",
        project="runs",
        name="nav_detector",
    )

    # grab whatever best.pt got saved and export it to onnx
    save_dir = getattr(model.trainer, "save_dir", None)
    best_path = None
    if save_dir:
        cand = os.path.join(save_dir, "weights", "best.pt")
        if os.path.exists(cand):
            best_path = cand
    if not best_path:
        matches = glob.glob("runs/**/best.pt", recursive=True)
        if matches:
            best_path = max(matches, key=os.path.getmtime)

    if best_path:
        print("exporting", best_path, "to onnx")
        YOLO(best_path).export(format="onnx", imgsz=args.imgsz)
    else:
        print("couldn't find best.pt automatically, export it manually if needed")
