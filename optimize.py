"""
Edge deployment optimization: export to ONNX, quantize to int8, and compare
FPS before/after. This is the "make it run on weaker hardware" part of the
assignment.

Usage:
    python optimize.py --weights runs/nav_detector/weights/best.pt
"""

import argparse
import os
import time

import numpy as np
from ultralytics import YOLO


def export_onnx(weights, imgsz=640):
    model = YOLO(weights)
    path = model.export(format="onnx", imgsz=imgsz)
    print("exported:", path)
    return path


def quantize(onnx_path):
    from onnxruntime.quantization import quantize_dynamic, QuantType

    out_path = onnx_path.replace(".onnx", ".int8.onnx")
    quantize_dynamic(model_input=onnx_path, model_output=out_path, weight_type=QuantType.QUInt8)

    fp32_mb = os.path.getsize(onnx_path) / 1e6
    int8_mb = os.path.getsize(out_path) / 1e6
    print(f"fp32: {fp32_mb:.1f}MB -> int8: {int8_mb:.1f}MB "
          f"({(1 - int8_mb/fp32_mb)*100:.0f}% smaller)")
    return out_path


def benchmark(weights, imgsz=640, n=30):
    model = YOLO(weights)
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(5):  # warmup
        model.predict(dummy, verbose=False)

    t0 = time.time()
    for _ in range(n):
        model.predict(dummy, verbose=False)
    dt = time.time() - t0

    fps = n / dt
    print(f"{weights}: {fps:.1f} fps ({dt/n*1000:.1f} ms/frame)")
    return fps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="path to trained .pt model")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    print("--- benchmarking original pytorch model ---")
    benchmark(args.weights, args.imgsz)

    print("\n--- exporting to onnx ---")
    onnx_path = export_onnx(args.weights, args.imgsz)
    benchmark(onnx_path, args.imgsz)

    print("\n--- quantizing to int8 ---")
    int8_path = quantize(onnx_path)
    benchmark(int8_path, args.imgsz)
