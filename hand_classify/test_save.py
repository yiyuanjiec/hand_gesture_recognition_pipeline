#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import copy
import argparse
from collections import deque
import time
import os

import cv2 as cv
import numpy as np
import mediapipe as mp
import onnxruntime as ort


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)

    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.7)

    parser.add_argument("--confidence_threshold", type=float, default=0.5)

    # 新增：CSV保存路径
    parser.add_argument(
        "--csv_path",
        type=str,
        default="/home/spring/hand/data/21point/negative.csv",
        help="保存实时采集的21点坐标CSV路径"
    )

    return parser.parse_args()


def main():
    args = get_args()

    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    onnx_path = "hand_classify/model/keypoint_classifier_rock1.onnx"
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    label_path = "/home/spring/hand/hand_classify/model/keypoint_classifier_label.csv"
    with open(label_path, encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f)]

    print(f"标签数量: {len(labels)}")

    CONF_THRES = args.confidence_threshold

    # ===============================
    # 初始化CSV
    # 第一列label，后面x0,y0...x20,y20
    # ===============================
    csv_path = args.csv_path
    need_header = not os.path.exists(csv_path)

    if need_header:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            header = ["label"]
            for i in range(21):
                header += [f"x{i}", f"y{i}"]
            writer.writerow(header)

    fps_counter = deque(maxlen=10)
    last_time = time.time()

    current_label = "no_gesture"
    current_landmark_flat = None
    current_confidence = 0.0

    while True:
        now = time.time()
        fps_counter.append(1.0 / (now - last_time + 1e-6))
        last_time = now

        key = cv.waitKey(1) & 0xFF
        if key == 27:
            break

        ret, image = cap.read()
        if not ret:
            break

        # image = cv.flip(image, 1)
        image = cv.rotate(image, cv.ROTATE_90_COUNTERCLOCKWISE)
        debug_image = copy.deepcopy(image)

        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        current_label = "no_gesture"
        current_landmark_flat = None
        current_confidence = 0.0

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                # 归一化后的42维坐标，用于模型和CSV保存
                pre_processed = pre_process_landmark(landmark_list)

                input_tensor = np.array(pre_processed, dtype=np.float32)
                input_tensor = input_tensor.reshape(1, 1, 1, 42)

                pred = session.run([output_name], {input_name: input_tensor})[0]

                raw_id = int(np.argmax(pred[0]))
                raw_conf = float(np.max(pred[0]))

                if raw_conf < CONF_THRES:
                    hand_sign_id = 0
                    confidence = raw_conf
                else:
                    hand_sign_id = raw_id
                    confidence = raw_conf

                current_label = labels[hand_sign_id]
                current_landmark_flat = pre_processed.tolist()
                current_confidence = confidence

                debug_image = draw_bounding_rect(debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image,
                    brect,
                    current_label,
                    confidence
                )

        # ===============================
        # 按 s 保存一行CSV
        # ===============================
        if key == ord("s"):
            if current_landmark_flat is not None:
                with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
                    writer = csv.writer(f)
                    writer.writerow([current_label] + current_landmark_flat)

                print(f"保存成功: {current_label}, conf={current_confidence:.3f}")
            else:
                print("没有检测到手，未保存")

        avg_fps = np.mean(fps_counter)
        cv.putText(debug_image, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv.putText(debug_image, "Press S to save CSV, ESC to exit",
                   (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7,
                   (0, 255, 255), 2)

        cv.imshow("Static Hand Gesture CSV Collector", debug_image)

    cap.release()
    cv.destroyAllWindows()


def calc_bounding_rect(image, landmarks):
    w, h = image.shape[1], image.shape[0]
    pts = []
    for lm in landmarks.landmark:
        x = min(int(lm.x * w), w - 1)
        y = min(int(lm.y * h), h - 1)
        pts.append([x, y])
    pts = np.array(pts)
    x, y, w, h = cv.boundingRect(pts)
    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    w, h = image.shape[1], image.shape[0]
    return [[
        min(int(lm.x * w), w - 1),
        min(int(lm.y * h), h - 1)
    ] for lm in landmarks.landmark]


def pre_process_landmark(landmark_list):
    temp = copy.deepcopy(landmark_list)

    base_x, base_y = temp[0]
    for i in range(len(temp)):
        temp[i][0] -= base_x
        temp[i][1] -= base_y

    max_v = max(abs(v) for p in temp for v in p)
    max_v = max_v if max_v != 0 else 1

    for i in range(len(temp)):
        temp[i][0] /= max_v
        temp[i][1] /= max_v

    return np.array(temp, dtype=np.float32).flatten()


def draw_bounding_rect(image, brect):
    cv.rectangle(image, (brect[0], brect[1]),
                 (brect[2], brect[3]), (0, 255, 0), 2)
    return image


def draw_landmarks(image, points):
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17)
    ]

    for s, e in connections:
        cv.line(image, tuple(points[s]), tuple(points[e]), (255, 255, 255), 2)

    for x, y in points:
        cv.circle(image, (x, y), 3, (0, 0, 255), -1)

    return image


def draw_info_text(image, brect, text, conf):
    color = (0, 255, 0) if conf > 0.7 else (0, 0, 255)

    cv.rectangle(image,
                 (brect[0], brect[1] - 30),
                 (brect[2], brect[1]),
                 (0, 0, 0), -1)

    cv.putText(image,
               f"{text} ({conf:.2f})",
               (brect[0] + 5, brect[1] - 8),
               cv.FONT_HERSHEY_SIMPLEX,
               0.6,
               color,
               2)

    return image


if __name__ == "__main__":
    main()