"""
Runs detection on an image (or video), works out a rough distance for each
box, and draws it on. Output labels look like "Cone, 1.5m" as requested.

Usage:
    python detect.py --input test.jpg --weights yolov8n.pt --out result.jpg
    python detect.py --input test.mp4 --weights runs/nav_detector/weights/best.pt --out result.mp4
"""

import argparse
import time

import cv2
from ultralytics import YOLO

from distance import estimate_focal_length, get_distance

COLORS = {
    "cone": (0, 140, 255),
    "barrier": (0, 0, 220),
    "stop sign": (0, 0, 220),
}
DEFAULT_COLOR = (0, 255, 0)


def draw_box(frame, class_name, box, dist_m):
    x1, y1, x2, y2 = [int(v) for v in box]
    color = COLORS.get(class_name.lower(), DEFAULT_COLOR)
    label = f"{class_name.title()}, {dist_m:.1f}m"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ly = max(y1 - th - base - 4, 0)
    cv2.rectangle(frame, (x1, ly), (x1 + tw + 6, ly + th + base + 4), color, -1)
    cv2.putText(frame, label, (x1 + 3, ly + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def process_frame(frame, model, focal_length, conf, keep_classes):
    results = model.predict(frame, conf=conf, verbose=False)[0]
    names = results.names
    detections = []

    for box in results.boxes:
        cls_name = names[int(box.cls.item())].lower()
        if keep_classes and cls_name not in keep_classes:
            continue
        xyxy = box.xyxy[0].tolist()
        dist = get_distance(cls_name, xyxy, focal_length)
        draw_box(frame, cls_name, xyxy, dist)
        detections.append((cls_name, dist, float(box.conf.item())))

    return detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--out", default="result.jpg")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--classes", nargs="+", default=None,
                         help="only keep these classes, or omit to keep everything")
    args = parser.parse_args()

    model = YOLO(args.weights)
    keep_classes = set(c.lower() for c in args.classes) if args.classes else None

    is_video = args.input.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))

    if not is_video:
        frame = cv2.imread(args.input)
        if frame is None:
            raise FileNotFoundError(args.input)
        h, w = frame.shape[:2]
        focal_length = estimate_focal_length(w)

        t0 = time.time()
        detections = process_frame(frame, model, focal_length, args.conf, keep_classes)
        print(f"found {len(detections)} objects in {(time.time()-t0)*1000:.0f}ms")
        for cls_name, dist, conf in detections:
            print(f"  {cls_name}: {dist}m (conf {conf:.2f})")

        cv2.imwrite(args.out, frame)
        print("saved to", args.out)

    else:
        cap = cv2.VideoCapture(args.input)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        focal_length = estimate_focal_length(w)

        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        n_frames, total_time = 0, 0.0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()
            process_frame(frame, model, focal_length, args.conf, keep_classes)
            total_time += time.time() - t0
            writer.write(frame)
            n_frames += 1

        cap.release()
        writer.release()
        print(f"processed {n_frames} frames, avg fps: {n_frames/total_time:.1f}")
        print("saved to", args.out)


if __name__ == "__main__":
    main()
