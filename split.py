
"""Per-student Food-101 split (students and instructor run the SAME script).
Usage: python split.py config/<roll>.json /path/to/food-101 [out_dir]
Writes train.txt (70%) and test.txt (20%) as lines 'class/image_id'.
The remaining 10% is reserved by the instructor and must not be used.
"""

import sys
import json
import random
from pathlib import Path


def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [
        line.strip()
        for line in open(meta / "classes.txt")
        if line.strip()
    ]

    per = {c: [] for c in classes}

    for name in ("train.txt", "test.txt"):
        for line in open(meta / name):
            if line.strip():
                per[line.strip().split("/")[0]].append(line.strip())

    train, test, reserved = [], [], []

    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)

        a = round(len(ids) * tr)
        b = round(len(ids) * (tr + te))

        train += ids[:a]
        test += ids[a:b]
        reserved += ids[b:]

    return train, test, reserved


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")

    train, test, _ = split(
        cfg["seed"],
        sys.argv[2],
        cfg["train_frac"],
        cfg["test_frac"]
    )

    (out / "train.txt").write_text("\n".join(train))
    (out / "test.txt").write_text("\n".join(test))

    print(f"train={len(train)} test={len(test)}")
