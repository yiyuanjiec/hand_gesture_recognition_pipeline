#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import csv
import copy
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import mediapipe as mp
import onnxruntime as ort


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", type=str, default="/home/spring/hand/data/20260624/20260624/image",
                        help="输入图片文件夹，会递归扫描子文件夹")
    parser.add_argument("--output_dir", type=str, default="/home/spring/hand/data/20260624/20260624/output",
                        help="输出文件夹，保存绘制后的非 no_gesture 图片")
    parser.add_argument("--csv_path", type=str, default="/home/spring/hand/data/20260624/20260624/gesture_keypoints.csv",
                        help="输出CSV路径")

    parser.add_argument("--onnx_path", type=str,
                        default="/home/spring/hand/hand_classify/model/keypoint_classifier_rock.onnx")
    parser.add_argument("--label_path", type=str,
                        default="/home/spring/hand/hand_classify/model/keypoint_classifier_label.csv")

    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.7)
    parser.add_argument("--confidence_threshold", type=float, default=0.5)

    return parser.parse_args()


def main():
    args = get_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    image_paths = [
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in image_exts
    ]

    print(f"发现图片数量: {len(image_paths)}")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    session = ort.InferenceSession(
        args.onnx_path,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    with open(args.label_path, encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f)]

    print(f"标签数量: {len(labels)}")
    print(f"标签列表: {labels}")

    csv_path = Path(args.csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "image_path",
        "output_path",
        "label",
        "confidence"
    ]

    for i in range(21):
        header += [f"x{i}", f"y{i}"]

    saved_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for idx, image_path in enumerate(image_paths, start=1):
            image = cv.imread(str(image_path))

            if image is None:
                print(f"[跳过] 无法读取: {image_path}")
                continue

            debug_image = copy.deepcopy(image)

            rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            if not results.multi_hand_landmarks:
                continue

            hand_landmarks = results.multi_hand_landmarks[0]

            brect = calc_bounding_rect(debug_image, hand_landmarks)
            landmark_list = calc_landmark_list(debug_image, hand_landmarks)
            pre_processed = pre_process_landmark(landmark_list)

            input_tensor = np.array(pre_processed, dtype=np.float32)
            input_tensor = input_tensor.reshape(1, 1, 1, 42)

            pred = session.run([output_name], {input_name: input_tensor})[0]

            raw_id = int(np.argmax(pred[0]))
            raw_conf = float(np.max(pred[0]))

            if raw_conf < args.confidence_threshold:
                label = "no_gesture"
                confidence = raw_conf
            else:
                label = labels[raw_id]
                confidence = raw_conf

            if label == "no_gesture":
                continue

            debug_image = draw_bounding_rect(debug_image, brect)
            debug_image = draw_landmarks(debug_image, landmark_list)
            debug_image = draw_info_text(debug_image, brect, label, confidence)

            relative_path = image_path.relative_to(input_dir)
            save_path = output_dir / relative_path
            save_path.parent.mkdir(parents=True, exist_ok=True)

            cv.imwrite(str(save_path), debug_image)

            row = [
                str(image_path),
                str(save_path),
                label,
                f"{confidence:.6f}"
            ]

            for x, y in landmark_list:
                row += [x, y]

            writer.writerow(row)
            saved_count += 1

            print(f"[{idx}/{len(image_paths)}] 保存: {label} {confidence:.3f} -> {save_path}")

    hands.close()

    print("处理完成")
    print(f"非 no_gesture 保存数量: {saved_count}")
    print(f"CSV保存路径: {csv_path}")


def calc_bounding_rect(image, landmarks):
    w, h = image.shape[1], image.shape[0]
    pts = []

    for lm in landmarks.landmark:
        x = min(max(int(lm.x * w), 0), w - 1)
        y = min(max(int(lm.y * h), 0), h - 1)
        pts.append([x, y])

    pts = np.array(pts)
    x, y, bw, bh = cv.boundingRect(pts)

    return [x, y, x + bw, y + bh]


def calc_landmark_list(image, landmarks):
    w, h = image.shape[1], image.shape[0]
    landmark_point = []

    for lm in landmarks.landmark:
        x = min(max(int(lm.x * w), 0), w - 1)
        y = min(max(int(lm.y * h), 0), h - 1)
        landmark_point.append([x, y])

    return landmark_point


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
    cv.rectangle(
        image,
        (brect[0], brect[1]),
        (brect[2], brect[3]),
        (0, 255, 0),
        2
    )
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

    y1 = max(brect[1] - 30, 0)

    cv.rectangle(
        image,
        (brect[0], y1),
        (brect[2], brect[1]),
        (0, 0, 0),
        -1
    )

    cv.putText(
        image,
        f"{text} ({conf:.2f})",
        (brect[0] + 5, max(brect[1] - 8, 15)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    return image


if __name__ == "__main__":
    main()