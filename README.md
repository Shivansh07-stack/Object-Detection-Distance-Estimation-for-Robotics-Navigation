# Object Detection + Distance Estimation for Robotics Navigation - Shivansh Sharma

Detects navigation-relevant objects (cones, barriers, stop signs) and estimates
how far away they are using basic camera geometry. Also includes some edge
deployment optimization (ONNX export + int8 quantization).

## Files

- `prepare_data.py` - converts BDD100K labels/images into YOLO format
- `train.py` - fine-tunes YOLOv8n on the converted data
- `distance.py` - pinhole camera distance math
- `detect.py` - runs the trained model on an image/video and draws boxes + distances
- `optimize.py` - ONNX export, int8 quantization, FPS benchmarking

## Dataset note

I used BDD100K (Kaggle: solesensei/solesensei_bdd100k) as instructed. One
thing worth flagging: this dataset doesn't actually have cone, barrier, or
stop sign as labeled classes. I checked this directly by scanning the label
json for unique categories - the real classes are person, rider, car, truck,
bus, train, motor, bike, traffic light, and traffic sign.

Since there's no dedicated stop sign label, `prepare_data.py` uses "traffic
sign" as a stand-in. It's not a perfect match (traffic sign includes every
kind of road sign, not just stop signs) but it's the closest thing available
in this dataset without pulling in something else. Cone and barrier don't
have any equivalent at all in BDD100K - would need a separate dataset
(e.g. something from Roboflow) to get real labels for those two.

## How to run

```
pip install -r requirements.txt

python prepare_data.py --bdd_root /home/shivansh/Documents/archive --out_dir data/yolo_dataset

python train.py --data data/yolo_dataset/data.yaml --epochs 60 --device 0

python detect.py --input test.jpg --weights runs/nav_detector/weights/best.pt --out result.jpg --classes all

python optimize.py --weights runs/nav_detector/weights/best.pt
```

## Distance estimation

Uses similar-triangles geometry:

```
distance = (real_world_size_of_object * focal_length_in_pixels) / size_in_pixels
```

Focal length is estimated from a typical dashcam field-of-view (~70 degrees)
since I don't have the exact camera specs for BDD100K. `distance.py` also has
a `calibrate_focal_length()` function if you have a reference photo of a known
object at a known distance, which would be more accurate.

Per-class real-world sizes are rough estimates (cone ~0.7m, stop sign ~0.75m
wide, person ~1.7m tall, etc). Good enough for "something is roughly N meters
away", not precise to the cm.

## Optimization results

Ran `optimize.py` on the trained model - int8 quantization cut model size by
about 70% and gave a solid FPS improvement on CPU with basically no extra
work (dynamic quantization doesn't need a calibration dataset). Numbers are
in the terminal output when you run it, they'll depend on your hardware.

## Limitations / things I'd improve with more time

- Stop sign detection is really "any traffic sign" detection right now,
  because that's what the training data actually has. Would need to combine
  with a dataset that has real stop sign labels (COCO has one) to fix this.
- Cone and barrier aren't in the training data at all - same fix, need a
  supplementary dataset.
- Distance estimates use a guessed focal length, not a calibrated one - the
  numbers are in the right ballpark but not precisely accurate.
- Didn't get to try structured pruning or a smaller backbone (mobilenet-style)
  due to time, just the dynamic quantization.

## Contact Info

- Name: Shivansh Sharma - Contact Number: +91-9355202912 - Email address: shivaansh07@gmail.com
