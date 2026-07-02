import sys
sys.path = [p for p in sys.path if "mnt/mediapipe" not in p]

import cv2
import mediapipe as mp
import numpy as np
import os
import argparse
import urllib.request
import time

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ================= 模型 =================
HAND_MODEL = "hand_landmarker.task"
GESTURE_MODEL = "gesture_recognizer.task"

# ================= 下载 =================
def ensure_model(path, url):
    if os.path.exists(path):
        return path
    print(f"[INFO] 下载 {path}")
    urllib.request.urlretrieve(url, path)
    return path


# ================= 创建模型 =================
def create_hand_detector(model_path):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )
    return vision.HandLandmarker.create_from_options(options)


def create_gesture_recognizer(model_path):
    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )
    return vision.GestureRecognizer.create_from_options(options)


# ================= 画图 =================
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_all(img, hand_result, gesture_result):
    h, w = img.shape[:2]

    for i in range(len(hand_result.hand_landmarks)):
        lm_list = hand_result.hand_landmarks[i]

        pts = [(int(lm.x*w), int(lm.y*h)) for lm in lm_list]

        # ===== 连接线 =====
        for s,e in HAND_CONNECTIONS:
            cv2.line(img, pts[s], pts[e], (0,255,255), 2)

        # ===== 点 =====
        for x,y in pts:
            cv2.circle(img, (x,y), 4, (0,255,0), -1)

        # ===== bbox =====
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

        x1, y1 = max(0,min(xs)-20), max(0,min(ys)-20)
        x2, y2 = min(w,max(xs)+20), min(h,max(ys)+20)

        cv2.rectangle(img, (x1,y1), (x2,y2), (255,200,0), 2)

        # ===== 手势 =====
        if gesture_result and i < len(gesture_result.gestures):
            gestures = gesture_result.gestures[i]
            if gestures:
                g = gestures[0]
                text = f"{g.category_name} {g.score:.2f}"
                cv2.putText(img, text, (x1, y1-10),
                            FONT, 0.8, (0,255,255), 2)

    return img


# ================= 摄像头 =================
def run_camera():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("camera error")
        return

    hand_model = ensure_model(
        HAND_MODEL,
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

    gesture_model = ensure_model(
        GESTURE_MODEL,
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
    )

    with create_hand_detector(hand_model) as hand_detector, \
         create_gesture_recognizer(gesture_model) as gesture_recognizer:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = int(time.time()*1000)

            # ===== 两个模型 =====
            hand_result = hand_detector.detect_for_video(mp_image, ts)
            gesture_result = gesture_recognizer.recognize_for_video(mp_image, ts)

            # ===== 可视化 =====
            vis = draw_all(frame.copy(), hand_result, gesture_result)

            cv2.imshow("gesture + hand", vis)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


# ================= main =================
if __name__ == "__main__":
    run_camera()