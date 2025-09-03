import sys
import app.model.source as app_source

sys.modules["source"] = app_source

import torch
import numpy as np
import app.model.source.audio_analysis_utils.utils as utils
import app.model.source.config as config
import app.model.source.audio_analysis_utils.preprocess_data as data
from app.model.source.audio_analysis_utils.model import CustomModel


def predict(input_file_name, model_save_path=config.AUDIO_MODEL_SAVE_PATH):
    audio_file = utils.find_filename_match(input_file_name, config.INPUT_FOLDER_PATH)
    audio_file_only = audio_file.split(config.INPUT_FOLDER_PATH)[1]
    
    print(f"audio_file: {audio_file_only}")

    best_hyperparameters = utils.load_dict_from_json(config.AUDIO_BEST_HP_JSON_SAVE_PATH)
    print(f"Best hyperparameters, {best_hyperparameters}")

    # Clean the audio file
    data.clean_single(
        audio_file,
        save_path=config.OUTPUT_FOLDER_PATH + audio_file_only.replace('.wav', '_clean.wav'),
        print_flag=True
    )
    print("audio_file_cleaned")

    # Extract features
    extracted_mfcc = utils.extract_mfcc(
        config.OUTPUT_FOLDER_PATH + audio_file_only.replace('.wav', '_clean.wav'),
        N_FFT=best_hyperparameters['N_FFT'],
        NUM_MFCC=best_hyperparameters['NUM_MFCC'],
        HOP_LENGTH=best_hyperparameters['HOP_LENGTH']
    )
    print(f"extracted_mfcc: {extracted_mfcc.shape}")

    # Reshape to fit pytorch model
    extracted_mfcc = np.repeat(extracted_mfcc[np.newaxis, np.newaxis, :, :], 3, axis=1)
    print(f"Reshaped extracted_mfcc: {extracted_mfcc.shape}")

    # Convert to tensor
    extracted_mfcc = torch.from_numpy(extracted_mfcc).float().to(config.device)

    # Load the model (with alias in place)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(model_save_path, weights_only=False, map_location=device)
    model.to(config.device).eval()

    prediction = model(extracted_mfcc)
    prediction = torch.nn.functional.softmax(prediction, dim=1)
    prediction_numpy = prediction[0].cpu().detach().numpy()
    print(f"prediction: {prediction_numpy}")

    # Get predicted label
    predicted_label = float(max(prediction_numpy))  # convert to float to avoid numpy.float32 issues
    emotion = config.EMOTION_INDEX[prediction_numpy.tolist().index(predicted_label)]
    print(f"Predicted emotion: {emotion} {round(predicted_label, 2)}")

    ret_string = utils.get_softmax_probs_string(
        prediction_numpy, list(config.EMOTION_INDEX.values())
    )
    print(f"\n\n\nPrediction labels:\n{ret_string}")

    # Return as object (dict)
    return {
        "emotion": emotion,
        "confidence": round(predicted_label, 2),
        "labels": ret_string
    }

