
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from torchvision import transforms
from torchvision.models import resnet50

# ----------------------------------
# Paths and device
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pt"
METRICS_PATH = BASE_DIR / "metrics.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------
# Load metrics
# ----------------------------------

with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)

# ----------------------------------
# Load trained model package
# ----------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

class_names = checkpoint["class_names"]

model = resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# ----------------------------------
# Image preprocessing
# ----------------------------------

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ----------------------------------
# FastAPI application
# ----------------------------------

app = FastAPI(
    title="Food-101 Classification API",
    description="ResNet-50 food image classification",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Food-101 API is running",
        "model_version": metrics["model_version"]
    }


@app.get("/accuracy")
def get_accuracy():
    return {
        "accuracy": metrics["accuracy"],
        "model_version": metrics["model_version"],
        "trained_on_batch": metrics["trained_on_batch"],
        "gpus": metrics["gpus"],
        "train_minutes": metrics["train_minutes"],
        "student_id": metrics["student_id"]
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        image_bytes = await image.read()

        from io import BytesIO

        pil_image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        input_tensor = transform(pil_image).unsqueeze(0).to(device)

        with torch.inference_mode():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted_index = torch.max(
                probabilities, dim=1
            )

        return {
            "label": class_names[predicted_index.item()],
            "confidence": round(confidence.item(), 6)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Image prediction failed: {str(e)}"
        )
