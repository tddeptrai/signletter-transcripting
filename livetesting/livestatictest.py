import mediapipe as mp
from pathlib import Path
import json, os
import cv2
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processing import (
    Normaliser,
    StaticLetterClassifier,
    RFClassifier,
    KNNClassifier,
    LandmarkMLPClassifier,
)

MODEL_PATH = PROJECT_ROOT / "models"

MODEL_FILES = {
    "svm": MODEL_PATH / "static_letter_3d_svm.joblib",
    "rf": MODEL_PATH / "static_letter_rf.joblib",
    "knn": MODEL_PATH / "static_letter_knn.joblib",
    "mlp": MODEL_PATH / "static_letter_mlp.joblib",
}


import time
import cv2
import mediapipe as mp
from pathlib import Path
import joblib

task_file = Path(__file__).resolve().parents[1] / "processing" / "hand_landmarker.task"

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(task_file)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)

cap = cv2.VideoCapture(0)
normaliser = Normaliser()
last_timestamp_ms = -1
cur_handlandmarks = 0


base_model = MODEL_FILES['svm']
model_bundle = joblib.load(str(base_model))
loaded_model = model_bundle["classifier"]
curPredictions = None
if not cap.isOpened():
    raise IOError("Cannot open webcam")

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = max(
            last_timestamp_ms + 1,
            int(time.monotonic() * 1000),
        )
        last_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        if cur_handlandmarks != len(result.hand_landmarks):
            print(f"Detected {len(result.hand_landmarks)} hand(s)")
            cur_handlandmarks = len(result.hand_landmarks)
        inputs = []
        for i in range(len(result.hand_landmarks)):
            feature_vector, angle = normaliser.normalize_3d_landmarks(result.hand_landmarks[i])
            inputs.append(feature_vector)
        if len(inputs)> 0:
            predictions = loaded_model.predict(inputs)
            if curPredictions != predictions[0]:
                print(predictions[0])
                curPredictions =  predictions[0]


        cv2.putText(
            frame,
            f"Hands detected: {len(result.hand_landmarks)}\n",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Live Static Sign Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q") or cv2.waitKey(1) & 0xFF == ord("Q"):
            break
cap.release()
cv2.destroyAllWindows()



