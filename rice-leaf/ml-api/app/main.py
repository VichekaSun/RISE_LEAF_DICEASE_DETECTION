from fastapi import FastAPI, UploadFile, File
from PIL import Image
from datetime import datetime
import pytz
from fastapi.middleware.cors import CORSMiddleware

from .predict import predict_image
from .crud import save_prediction

CAMBODIA_TZ = pytz.timezone("Asia/Phnom_Penh")

app = FastAPI(title="Rice Leaf Disease API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")

    result = predict_image(image)

    created_at = datetime.now(CAMBODIA_TZ)

    save_prediction(
        result["label"],
        result["confidence"],
        created_at
    )

    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "created_at": created_at.isoformat()
    }
