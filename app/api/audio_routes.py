from fastapi import APIRouter, File, UploadFile, HTTPException
from app.utils.helpers import api_response
from app.model.source.audio_analysis_utils.predict import predict
from app.model.source import config

import os
import random

router = APIRouter()

UPLOAD_FOLDER = config.INPUT_FOLDER_PATH

# Allowed audio extensions
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}

@router.post("/api/audio/predict", tags=["Predict"])
async def audio_predict(file: UploadFile = File(...)):
    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # Extract extension
    base_name, ext = os.path.splitext(file.filename)

    # Check if it's an audio file
    if ext.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only audio files are allowed (.mp3, .wav, .ogg, .flac, .m4a)")

    # Sanitize filename (remove spaces)
    new_base_name = base_name.replace(" ", "_")
    new_file_name = f"{new_base_name}_{random.randint(1000, 9999)}{ext}"

    file_path = os.path.join(UPLOAD_FOLDER, new_file_name)

    # Save uploaded file
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # Call prediction function
    result = predict(new_file_name)

    return api_response(200, "Audio Sentiment Prediction", result)
