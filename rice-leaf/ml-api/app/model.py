import torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms

DEVICE = torch.device("cpu")

checkpoint = torch.load("models/rice_leaf_model.pth", map_location=DEVICE)

CLASS_NAMES = checkpoint["class_names"]
NUM_CLASSES = checkpoint["num_classes"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
