"""Food-101 training notebook (runs on Kaggle, GPU T4 x2).

First run  (no model.pt in any input dataset): ImageNet ResNet-50 -> train on all of train.txt.
Later runs (model.pt present in the checkpoint dataset): load it, train 5 epochs on
           batch CSV rows + 30,000 random train.txt images.
Writes /kaggle/working/model.pt and /kaggle/working/metrics.json.
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

SEED = 1871576398
STUDENT_ID = "FA23-BCS-016"
FIRST_EPOCHS = 13        # spec: 15-20, but train_minutes must land in 30-90 -> lower if > 90
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE = 30000
BATCH_SIZE = 64
LR_FIRST = 3e-4
LR_RETRAIN = 1e-4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

N_GPU = torch.cuda.device_count()
print("Number of GPUs:", N_GPU)                       # required in the log
for i in range(N_GPU):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))
assert N_GPU >= 2, "Need GPU T4 x2"
device = torch.device("cuda:0")

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")


def find_one(pattern):
    m = sorted(INPUT.rglob(pattern))
    return m[0] if m else None


train_file = find_one("train.txt")
test_file = find_one("test.txt")
model_file = find_one("model.pt")
batch_files = sorted(INPUT.rglob("batch_*.csv"))
batch_file = batch_files[-1] if batch_files else None
assert train_file and test_file, "train.txt / test.txt missing from training-data dataset"

RETRAIN = model_file is not None
print("Mode:", "RETRAIN" if RETRAIN else "FIRST RUN")
if RETRAIN:
    assert batch_file is not None, "retrain needs a batch_*.csv"
    print("Model:", model_file, "| Batch:", batch_file)

# ---- index Food-101 images:  "class/imageid" -> path ------------------------
print("Indexing images...")
image_map = {}
for p in INPUT.rglob("*.jpg"):
    image_map[f"{p.parent.name}/{p.stem}"] = p
print("Images indexed:", len(image_map))


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip()]


train_ids = read_ids(train_file)
test_ids = read_ids(test_file)

if RETRAIN:
    ckpt = torch.load(model_file, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
else:
    ckpt = None
    class_names = sorted({i.split("/")[0] for i in train_ids})
class_to_idx = {c: i for i, c in enumerate(class_names)}
print("Classes:", len(class_names))


def records_from_ids(ids):
    return [(image_map[i], class_to_idx[i.split("/")[0]]) for i in ids]


test_records = records_from_ids(test_ids)

if RETRAIN:
    rows = list(csv.DictReader(open(batch_file, encoding="utf-8")))
    batch_records = [(image_map[r["image_id"].strip()], class_to_idx[r["label"].strip()]) for r in rows]
    extra = random.Random(SEED).sample(train_ids, min(RETRAIN_SAMPLE, len(train_ids)))
    train_records = batch_records + records_from_ids(extra)
    EPOCHS, LR = RETRAIN_EPOCHS, LR_RETRAIN
    batch_name = batch_file.stem                      # e.g. batch_01
    print("Batch rows:", len(batch_records), "| extra train rows:", len(extra))
else:
    train_records = records_from_ids(train_ids)
    EPOCHS, LR = FIRST_EPOCHS, LR_FIRST
    batch_name = "none"
print("Train images:", len(train_records), "| Test images:", len(test_records))

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), norm])
test_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), norm])


class FoodDS(Dataset):
    def __init__(self, recs, tf):
        self.recs, self.tf = recs, tf

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        p, y = self.recs[i]
        with Image.open(p) as im:
            return self.tf(im.convert("RGB")), y


train_loader = DataLoader(FoodDS(train_records, train_tf), batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
test_loader = DataLoader(FoodDS(test_records, test_tf), batch_size=128, shuffle=False,
                         num_workers=4, pin_memory=True)

# ---- model -----------------------------------------------------------------
net = resnet50(weights=None if RETRAIN else ResNet50_Weights.IMAGENET1K_V2)
net.fc = nn.Linear(net.fc.in_features, len(class_names))
if RETRAIN:
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in ckpt["model_state_dict"].items()})
model = nn.DataParallel(net).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * len(train_loader))
scaler = torch.amp.GradScaler("cuda")

# ---- train -----------------------------------------------------------------
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    e0, loss_sum, n = time.time(), 0.0, 0
    for x, y in train_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        loss_sum += loss.item() * x.size(0)
        n += x.size(0)
    print(f"Epoch {epoch}/{EPOCHS} loss={loss_sum / n:.4f} time={(time.time() - e0) / 60:.2f} min", flush=True)

# ---- evaluate on test.txt only ----------------------------------------------
model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
accuracy = correct / total
run_minutes = round((time.time() - t0) / 60, 2)
print("Test accuracy:", accuracy, "| run minutes:", run_minutes)

# ---- gpus / train_minutes describe the FIRST run: keep them on retrain -------
if RETRAIN:
    prev = {}
    prev_metrics = model_file.parent / "metrics.json"
    if prev_metrics.exists():
        prev = json.load(open(prev_metrics))
    gpus = prev.get("gpus", ckpt.get("gpus", N_GPU))
    train_minutes = prev.get("train_minutes", ckpt.get("train_minutes", run_minutes))
    prev_ver = str(prev.get("model_version", ckpt.get("model_version", "build-1")))
    try:
        model_version = f"build-{int(prev_ver.split('-')[-1]) + 1}"
    except ValueError:
        model_version = "build-2"
else:
    gpus, train_minutes, model_version = N_GPU, run_minutes, "build-1"

torch.save({"model_state_dict": model.module.state_dict(), "class_names": class_names,
            "accuracy": accuracy, "student_id": STUDENT_ID, "model_version": model_version,
            "gpus": gpus, "train_minutes": train_minutes}, OUTPUT / "model.pt")

metrics = {"accuracy": accuracy, "model_version": model_version, "trained_on_batch": batch_name,
           "gpus": gpus, "train_minutes": train_minutes, "student_id": STUDENT_ID}
json.dump(metrics, open(OUTPUT / "metrics.json", "w"), indent=4)
print(json.dumps(metrics, indent=4))
