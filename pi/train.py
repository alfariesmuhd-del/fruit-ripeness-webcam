"""Train on your photos:  python3 train.py dataset

Folder names decide the label. Both of these work, also inside train/ or test/ folders:
  dataset/banana/ripe/1.jpg        dataset/Unripe_Mango/1.jpg
"""
import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from ripeness import FRUITS, STAGES, describe, find_fruit, shrink, whole_photo

# folder words -> stage. Edit this if your dataset uses other names.
WORDS = {
    "unripe": "unripe", "green": "unripe", "raw": "unripe", "immature": "unripe",
    "starting": "starting", "startingtoripen": "starting", "earlyripe": "starting", "partiallyripe": "starting",
    "partialripe": "starting", "halfripe": "starting", "semiripe": "starting", "turning": "starting",
    "ripe": "ripe", "mature": "ripe", "yellow": "ripe",
    "overripe": "overripe", "rotten": "overripe",
}


def label_of(path, root):
    parts = [re.sub(r"[^a-z]", "", x.lower()) for x in path.relative_to(root).parts[:-1]]
    fruit = next((f for f in FRUITS if any(f in x for x in parts)), None)
    for x in reversed(parts):
        word = re.sub("|".join(f + "s?" for f in ("bananas", "mangoes", "mangos", "banana", "mango")), "", x)
        if word in WORDS:
            return fruit, WORDS[word], path.parent.name
    return fruit, None, path.parent.name


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("dataset")
p.add_argument("--out", default="model.joblib")
p.add_argument("--limit", type=int, default=1500, help="most photos to use per class (default 1500)")
a = p.parse_args()

root = Path(a.dataset)
files, unknown, mapping, seen = {}, Counter(), {}, set()
for f in sorted(root.rglob("*")):
    if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        continue
    fruit, stage, folder = label_of(f, root)
    if not fruit or not stage:
        unknown[str(f.parent.relative_to(root))] += 1
        continue
    digest = hashlib.md5(f.read_bytes()).digest()
    if digest in seen:      # the same photo twice would make the score look better than it is
        continue
    seen.add(digest)
    files.setdefault(f"{fruit}_{stage}", []).append(f)
    mapping[f"{fruit}: {folder}"] = stage

if unknown:
    print("Not used, because the folder name gives no fruit or stage (rename it or edit WORDS):")
    for k, n in unknown.items():
        print(f"  {k}: {n} photos")
if len(files) < 2:
    raise SystemExit("Need photos for at least two classes.")
print("How I read your folders:")
for k, v in mapping.items():
    print(f"  {k} -> {v}")
for fruit in FRUITS:
    have = [s for s in STAGES if f"{fruit}_{s}" in files]
    if have and len(have) < 4:
        print(f"WARNING: no {fruit} photos for {', '.join(s for s in STAGES if s not in have)}. That stage can never be detected.")

X, y, fallback = [], [], 0
rng = np.random.default_rng(1)
for label, paths in files.items():
    if len(paths) < 10:
        raise SystemExit(f"{label} has only {len(paths)} photos. Use at least 10, and aim for 100 or more.")
    if len(paths) > a.limit:
        paths = [paths[i] for i in rng.choice(len(paths), a.limit, replace=False)]
    for f in paths:
        img = cv2.imread(str(f))
        if img is None:
            print("  Cannot read", f)
            continue
        img = shrink(img)
        fruit = find_fruit(img)
        if fruit:
            mask = max(fruit, key=lambda m: cv2.countNonZero(m[0]))[0]
        else:
            mask, fallback = whole_photo(img), fallback + 1
        X.append(describe(img, mask))
        y.append(label)
    print(f"  {label}: {len(paths)} photos")
X, y = np.array(X), np.array(y)
if fallback:
    print(f"{fallback} of {len(y)} photos had no clean outline, so I used the middle of the picture.")


def new_model():
    return ExtraTreesClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=1)


Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=1)
test = new_model().fit(Xa, ya)
guess = test.predict(Xb)
print("\nScore on photos it had not seen:")
print(classification_report(yb, guess, zero_division=0))
print("Confusion matrix, rows = true, columns = predicted:", ", ".join(test.classes_))
print(confusion_matrix(yb, guess, labels=test.classes_))
joblib.dump(new_model().fit(X, y), a.out, compress=3)
print("\nSaved", a.out)
