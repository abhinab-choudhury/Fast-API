from fastapi import APIRouter, Request, File, UploadFile, HTTPException
from app.utils.helpers import api_response
from app.model.source import config

from app.model.source.face_emotion_utils.utils import find_filename_match
from app.model.source.audio_face_combined.predict import predict_video

import os
import random

router = APIRouter()

UPLOAD_FOLDER = config.INPUT_FOLDER_PATH

# Allowed video extensions
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}

@router.post("/api/audio_video/predict", tags=["Predict"])
async def audio_video_predict(request: Request, file: UploadFile = File(...)):
    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # Extract filename and extension
    base_name, ext = os.path.splitext(file.filename)

    # Check if file extension is allowed
    if ext.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid file format. Allowed formats: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )

    # Replace spaces and add unique ID
    new_base_name = base_name.replace(" ", "_")
    new_file_name = f"{new_base_name}_{random.randint(1000, 9999)}{ext}"

    file_path = os.path.join(UPLOAD_FOLDER, new_file_name)

    # Save uploaded file
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # Run prediction
    video_name = find_filename_match(new_file_name, config.INPUT_FOLDER_PATH)
    print("video_path", video_name)
    result = predict_video(video_name)
    print(result)

    return api_response(200, "Audio & Video Sentiment Prediction", data=result)
