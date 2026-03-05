import torch
import torch.nn.functional as F
from PIL import Image
from .model import model, transform, CLASS_NAMES, DEVICE

def predict_image(image: Image.Image):
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return {
        "label": CLASS_NAMES[predicted.item()],
        "confidence": round(confidence.item(), 4)
    }
