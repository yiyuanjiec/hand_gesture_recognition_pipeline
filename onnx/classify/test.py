#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import copy
import argparse
from collections import deque
import time
import sys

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

    # 新增：无手势相关参数
    parser.add_argument("--confidence_threshold", type=float, default=0.5,
                        help="低于此置信度的预测强制设为无手势")
    parser.add_argument("--smooth_window", type=int, default=1,
                        help="连续多少帧相同手势才确认输出")

    # 摄像头画面旋转 (0/90/180/270)
    parser.add_argument("--rotate", type=int, default=270, choices=[0, 90, 180, 270],
                        help="摄像头画面旋转角度")

    return parser.parse_args()


def main():
    args = get_args()

    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    # ===============================
    # 固定 6 FPS
    # ===============================
    TARGET_FPS = 3
    FRAME_INTERVAL = 1.0 / TARGET_FPS
    last_frame_time = time.time()

    # ===============================
    # MediaPipe Hands
    # ===============================
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    # ===============================
    # ONNX 模型加载 (4帧输入)
    # ===============================
    onnx_path = "/home/spring/hand/hand_classify/model/dynamic.onnx"
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # ===============================
    # 标签
    # ===============================
    label_path = "/home/spring/hand/onnx/classify/dymanic_label.csv"
    with open(label_path, encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f)]
    NUM_CLASSES = len(labels)
    NO_GESTURE_ID = 0  # 假设“no_gesture”在索引8，请根据实际 csv 调整
    print(f"标签数量: {NUM_CLASSES}, 无手势索引: {NO_GESTURE_ID}")

    # ===============================
    # 4帧序列缓存
    # ===============================
    SEQUENCE_LENGTH = 4
    sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)

    # ===============================
    # 时序平滑与阈值
    # ===============================
    CONFIDENCE_THRESHOLD = args.confidence_threshold
    SMOOTH_WINDOW = args.smooth_window
    prediction_history = deque(maxlen=SMOOTH_WINDOW)  # 存储最近N帧的预测手势ID

    # ===============================
    # FPS 计算辅助
    # ===============================
    fps_counter = deque(maxlen=10)
    frame_start_time = time.time()

    while True:
        # 严格控制 6FPS
        now = time.time()
        elapsed = now - last_frame_time
        if elapsed < FRAME_INTERVAL:
            time.sleep(FRAME_INTERVAL - elapsed)
        last_frame_time = time.time()

        # 记录真实帧间隔用于 FPS 显示
        cycle_time = time.time() - frame_start_time
        frame_start_time = time.time()
        fps_counter.append(1.0 / cycle_time if cycle_time > 0 else 0)

        key = cv.waitKey(1)
        if key == 27:
            break

        ret, image = cap.read()
        if not ret:
            break

        # 摄像头画面旋转
        image = rotate_image(image, args.rotate)

        image = cv.flip(image, 1)
        debug_image = copy.deepcopy(image)

        rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rgb_image.flags.writeable = False
        results = hands.process(rgb_image)
        rgb_image.flags.writeable = True

        # ===============================
        # 默认：无手势
        # ===============================
        hand_sign_id = NO_GESTURE_ID
        confidence = 0.0

        if results.multi_hand_landmarks is not None:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_processed = pre_process_landmark(landmark_list)

                # 添加到4帧缓存
                sequence_buffer.append(pre_processed.flatten())   # (21,2) → (42,)

                # 凑够 4 帧再推理
                if len(sequence_buffer) == SEQUENCE_LENGTH:
                    input_tensor = np.array(sequence_buffer, dtype=np.float32)  # (8, 42)
                    input_tensor = np.expand_dims(input_tensor, axis=0)         # (1, 8, 42)
                    input_tensor = np.expand_dims(input_tensor, axis=1)         # (1, 1, 8, 42)

                    pred = session.run([output_name], {input_name: input_tensor})[0]
                    raw_class = np.argmax(pred[0])
                    raw_conf = np.max(pred[0])

                    # ===============================
                    # 核心逻辑：无手势优先与平滑
                    # ===============================
                    if raw_conf < CONFIDENCE_THRESHOLD:
                        # 置信度不足 → 强制无手势
                        current_gesture = NO_GESTURE_ID
                        confidence = raw_conf  # 可显示低置信度
                    else:
                        current_gesture = raw_class
                        confidence = raw_conf

                    # 时序平滑：多数投票
                    prediction_history.append(current_gesture)
                    # 只有历史窗口内所有预测一致，才采纳该手势，否则显示无手势
                    if len(prediction_history) == SMOOTH_WINDOW and \
                       all(x == prediction_history[0] for x in prediction_history):
                        hand_sign_id = prediction_history[0]
                        # 置信度可取窗口内的平均或最大，这里取最大
                        confidence = raw_conf   # 由于只有窗口一致才采纳，置信度可用最新值
                    else:
                        hand_sign_id = NO_GESTURE_ID
                        confidence = 0.0
                else:
                    # 缓存未满，保持无手势
                    hand_sign_id = NO_GESTURE_ID
                    confidence = 0.0

                # 绘制（始终用当前决定的 hand_sign_id 和 confidence）
                debug_image = draw_bounding_rect(debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image,
                    brect,
                    handedness,
                    labels[hand_sign_id],
                    confidence
                )
        # else:
        #     # 手消失 → 清空所有缓存和历史
        #     sequence_buffer.clear()
        #     prediction_history.clear()
            # hand_sign_id 保持 NO_GESTURE_ID, confidence=0

        # 显示 FPS 和状态信息
        avg_fps = np.mean(fps_counter) if fps_counter else 0
        cv.putText(debug_image, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv.putText(debug_image, f"Buff: {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                   (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv.imshow("Hand Gesture (8Frame | 6FPS | NoGesture-First)", debug_image)

    cap.release()
    cv.destroyAllWindows()


def rotate_image(image, angle):
    """旋转图像，支持 0/90/180/270 度"""
    if angle == 0:
        return image
    elif angle == 90:
        return cv.rotate(image, cv.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv.rotate(image, cv.ROTATE_180)
    elif angle == 270:
        return cv.rotate(image, cv.ROTATE_90_COUNTERCLOCKWISE)
    return image


def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    points = []
    for landmark in landmarks.landmark:
        x = min(int(landmark.x * image_width), image_width - 1)
        y = min(int(landmark.y * image_height), image_height - 1)
        points.append([x, y])
    points = np.array(points)
    x, y, w, h = cv.boundingRect(points)
    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for landmark in landmarks.landmark:
        x = min(int(landmark.x * image_width), image_width - 1)
        y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([x, y])
    return landmark_point


def pre_process_landmark(landmark_list):
    temp = copy.deepcopy(landmark_list)
    base_x, base_y = temp[0]
    for i in range(len(temp)):
        temp[i][0] -= base_x
        temp[i][1] -= base_y

    max_value = max(abs(num) for point in temp for num in point)
    if max_value == 0:
        max_value = 1

    for i in range(len(temp)):
        temp[i][0] /= max_value
        temp[i][1] /= max_value

    return np.array(temp, dtype=np.float32)


def draw_bounding_rect(image, brect):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]), (0, 255, 0), 2)
    return image


def draw_landmarks(image, landmark_point):
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]
    for s, e in connections:
        cv.line(image, tuple(landmark_point[s]), tuple(landmark_point[e]), (255,255,255), 2)
    for x, y in landmark_point:
        cv.circle(image, (x, y), 4, (0, 0, 255), -1)
    return image


def draw_info_text(image, brect, handedness, text, conf):
    # 如果是无手势且置信度低，可以改变显示颜色
    color = (0, 255, 0) if conf > 0.7 else (0, 0, 255)
    info_text = f"{text} ({conf:.2f})"
    cv.rectangle(image, (brect[0], brect[1]-30), (brect[2], brect[1]), (0,0,0), -1)
    cv.putText(image, info_text, (brect[0]+5, brect[1]-8),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image


if __name__ == "__main__":
    main()