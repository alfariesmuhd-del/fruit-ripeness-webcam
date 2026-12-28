"""Take labelled photos in your own box:  python3 capture.py banana ripe --count 20"""
import argparse
import time
from pathlib import Path

import cv2

from ripeness import FRUITS, STAGES, camera_options, find_fruit, open_camera, shrink, snap, use_white_card

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("fruit", choices=FRUITS)
p.add_argument("stage", choices=STAGES)
p.add_argument("--count", type=int, default=10)
p.add_argument("--out", default="dataset")
camera_options(p)
a = p.parse_args()

folder = Path(a.out) / a.fruit / a.stage
folder.mkdir(parents=True, exist_ok=True)
cam = open_camera(a.camera, a.exposure, a.white_balance)
print("Put ONE fruit in the box. Turn or move it between photos.")
for i in range(a.count):
    input(f"Photo {i + 1} of {a.count}: press Enter ")
    img = snap(cam)
    if a.white_card:
        try:
            img = use_white_card(img)
        except RuntimeError as e:
            print("  Not saved:", e)
            continue
    n = len(find_fruit(shrink(img)))
    if n != 1:
        print(f"  Found {n} fruits instead of 1, so this photo was not saved. Check the light and background.")
        continue
    name = folder / f"box_{time.time_ns()}.jpg"
    cv2.imwrite(str(name), img)
    print("  Saved", name)
