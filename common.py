# own implementation of common utilities
import json
import os

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "images")
RESULTS_DIR = os.path.join(HERE, "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Same pipeline as the starter code, split so that we can edit pixels in [0, 1].
crop = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
normalize = transforms.Normalize(mean=MEAN, std=STD)


def load_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    return model.eval().to(DEVICE)


def load_labels():
    with open(os.path.join(HERE, "imagenet_class_index.json")) as f:
        class_idx = json.load(f)
    return [class_idx[str(k)][1] for k in range(len(class_idx))]


def load_samples():
    """Return (file name, 3x224x224 tensor in [0, 1]) for each image."""
    samples = []
    for file_name in sorted(os.listdir(SAMPLES_DIR)):
        image = Image.open(os.path.join(SAMPLES_DIR, file_name)).convert("RGB")
        samples.append((file_name, crop(image)))
    return samples
