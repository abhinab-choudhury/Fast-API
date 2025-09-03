import cv2
import numpy as np
import os
import csv
import librosa
import torch

import app.model.source.audio_face_combined.utils as combined_utils
import app.model.source.audio_face_combined.combined_config as combined_config
import app.model.source.audio_face_combined.preprocess_main as combined_preprocess_main
import app.model.source.audio_face_combined.model as model

import app.model.source.audio_analysis_utils.utils as audio_utils
import app.model.source.audio_analysis_utils.transcribe_audio as transcribe_audio

import app.model.source.face_emotion_utils.utils as face_utils

import app.model.source.config as config


def apply_bounding_box(image, prediction_softmax, tl_xy, br_xy):
    annotated_image = image.copy()

    prediction_index = list(prediction_softmax).index(max(prediction_softmax))
    pred_string = f"{config.EMOTION_INDEX[prediction_index]} : {round(max(prediction_softmax) * 100, 2)}%"

    face_input = annotated_image.copy()
    face_input = cv2.rectangle(face_input, tl_xy, br_xy, (0, 255, 0), max(face_input.shape[0] // 500, 1))
    cv2.putText(img=face_input,
                text=pred_string,
                org=(tl_xy[0], round(tl_xy[1] * 0.9)),
                fontFace=cv2.QT_FONT_NORMAL,
                fontScale=max(face_input.shape[0] // 1000, 1),
                color=(0, 255, 0),
                thickness=max(face_input.shape[0] // 500, 1))

    cv2.imshow("Video ", face_input)
    wait_time = round(round(1000 / combined_config.FRAME_RATE))
    cv2.waitKey(wait_time)


def predict_video(
    video_path,
    video_buffer_folder=config.MAIN_PATH + "VideoBufferFolder" + os.sep,
    model_save_path=config.AUDIO_FACE_COMBINED_MODEL_SAVE_PATH
):
    show_image = False
    response = {}

    video_buffer_folder = video_buffer_folder + video_path.split(os.sep)[-1].split(".")[0] + os.sep
    video_name = video_path.split(os.sep)[-1]

    # Convert to videos of x secs
    durations, filename_list = combined_utils.split_video_into_equal_parts(video_path, video_buffer_folder)

    # Load tuned hyperparameters
    audio_best_hyperparameters = face_utils.load_dict_from_json(config.AUDIO_BEST_HP_JSON_SAVE_PATH)
    combined_best_hyperparameters = face_utils.load_dict_from_json(config.AUDIO_FACE_COMBINED_BEST_HP_JSON_SAVE_PATH)

    result, valid_file_list, invalid_file_list = combined_preprocess_main.preprocess_videos(
        N_FFT=audio_best_hyperparameters["N_FFT"],
        NUM_MFCC=audio_best_hyperparameters["NUM_MFCC"],
        HOP_LENGTH=audio_best_hyperparameters["HOP_LENGTH"],
        original_videos_folder=[video_buffer_folder],
        print_flag=False,
        predict_mode=True,
        show_img=show_image,
    )

    # Load model
    combined_model = torch.load(model_save_path, weights_only=False, map_location=config.device)
    combined_model.to(config.device).eval()

    # Get processed features
    frames_face_lands_X, frames_face_images_X, extracted_mfcc_list, text_sentiment_X, Y = result
    Y = np.array([0])  # Dummy Y
    frames_face_images_X = frames_face_images_X / 255.0

    if frames_face_images_X.shape[1] != 3:
        frames_face_images_X = frames_face_images_X[:, :, np.newaxis, :, :]
        frames_face_images_X = np.repeat(frames_face_images_X, 3, axis=2)

    # Convert to torch tensors
    frames_face_images_X = torch.from_numpy(frames_face_images_X).float().to(config.device)
    frames_face_lands_X = torch.from_numpy(frames_face_lands_X).float().to(config.device)
    extracted_mfcc_list = torch.from_numpy(extracted_mfcc_list).float().to(config.device)
    text_sentiment_X = torch.from_numpy(text_sentiment_X).float().to(config.device)

    # Predictions
    predictions = combined_model(frames_face_images_X, frames_face_lands_X, extracted_mfcc_list, text_sentiment_X)
    predictions = torch.nn.functional.softmax(predictions, dim=1).detach().cpu().numpy()

    sum_probs = [0] * len(predictions[0])
    titles = list(config.EMOTION_INDEX.values())
    segment_results = []

    for i in range(len(predictions)):
        start = int(valid_file_list[i].split('.')[0])
        dur_i = start
        durations[dur_i][0] = f"{int(durations[dur_i][0] / 60)}:{int(durations[dur_i][0] % 60)}"
        durations[dur_i][1] = f"{int(durations[dur_i][1] / 60)}:{int(durations[dur_i][1] % 60)}"

        probs_dict = {titles[j]: round(float(predictions[i][j]), 3) for j in range(len(predictions[i]))}

        for j in range(len(predictions[i])):
            sum_probs[j] += predictions[i][j]

        segment_results.append({
            "file": valid_file_list[i],
            "start": durations[dur_i][0],
            "end": durations[dur_i][1],
            "probabilities": probs_dict
        })

    # Average probabilities
    overall_probs = {titles[i]: round(float((sum_probs[i] / len(predictions))), 3) for i in range(len(sum_probs))}

    # Transcription
    transcribe_audio.init()
    audio_utils.convert_video_to_audio(video_path, config.OUTPUT_FOLDER_PATH + "audio.wav")
    audio, _ = librosa.load(config.OUTPUT_FOLDER_PATH + "audio.wav")
    video_transcript = transcribe_audio.transcribe_audio(audio=audio)

    common_words = transcribe_audio.find_common_words(video_transcript)

    try:
        os.remove(config.OUTPUT_FOLDER_PATH + "audio.wav")
    except:
        pass

    transcribe_audio.delete_models()

    # Final JSON response
    response = {
        "video_name": video_name,
        "segments": segment_results,
        "overall_prediction": overall_probs,
        "transcript": video_transcript,
        "common_words": [{"word": w[0], "frequency": w[1]} for w in common_words]
    }

    return response
