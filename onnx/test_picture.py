import cv2
import copy
import csv
import math
import numpy as np
import onnxruntime as ort
import argparse
import os
from pathlib import Path

# =========================================================
# 路径配置（请根据实际路径修改）
# =========================================================
DETECT_MODEL = "/home/spring/hand/onnx/detect/yolov5_best.onnx"
LANDMARK_MODEL = "/home/spring/hand/onnx/landmark/landmark_224.onnx"
GESTURE_MODEL = "/home/spring/hand/onnx/classify/hand_new.onnx"
LABEL_PATH = "/home/spring/hand/onnx/classify/keypoint_classifier_label.csv"

# =========================================================
# 参数配置
# =========================================================
DETECT_SIZE = 320
LANDMARK_SIZE = 224

CONF_THRES = 0.6
IOU_THRES = 0.45

ROI_EXPAND_RATIO = 1.5

# 手势识别需要的连续帧数（单图模式下复制帧数）
GESTURE_HISTORY_LEN = 8

# 手势类型分组与置信度阈值（保留原逻辑）
DYNAMIC_GESTURES = {"wave"}
STATIC_GESTURES = {"no_gesture", "fist", "like", "middle_finger", "mute", "ok", "palm", "peace", "call","heart", "right", "left"}
DEFAULT_CONF_THRESH = 0.5
DYNAMIC_CONF_THRESH = 0.5
STATIC_CONF_THRESH = 0.5

# Wave手势往复运动检测参数（单图无效，保留代码）
WAVE_MOTION_HISTORY_LEN = 20
WAVE_MIN_MOTION_THRESHOLD = 15
WAVE_MIN_DIRECTION_CHANGES = 3

# =========================================================
# ONNX 会话初始化
# =========================================================
detect_session = ort.InferenceSession(DETECT_MODEL, providers=["CPUExecutionProvider"])
landmark_session = ort.InferenceSession(LANDMARK_MODEL, providers=["CPUExecutionProvider"])
gesture_session = ort.InferenceSession(GESTURE_MODEL, providers=["CPUExecutionProvider"])

detect_input_name = detect_session.get_inputs()[0].name
landmark_input_name = landmark_session.get_inputs()[0].name
gesture_input_name = gesture_session.get_inputs()[0].name
gesture_output_name = gesture_session.get_outputs()[0].name

# =========================================================
# 加载手势标签
# =========================================================
with open(LABEL_PATH, encoding="utf-8-sig") as f:
    gesture_labels = [row[0] for row in csv.reader(f)]

# =========================================================
# 手骨架连接定义
# =========================================================
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

# =========================================================
# 工具函数（修复后的预处理，确保尺寸精确）
# =========================================================
def preprocess_detect(img, img_size):
    h0, w0 = img.shape[:2]
    scale = img_size / max(h0, w0)
    new_w = int(round(w0 * scale))
    new_h = int(round(h0 * scale))
    resized = cv2.resize(img, (new_w, new_h))
    dw_total = img_size - new_w
    dh_total = img_size - new_h
    left = dw_total // 2
    right = dw_total - left
    top = dh_total // 2
    bottom = dh_total - top
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(114,114,114))
    padded = padded[:,:,::-1].transpose(2,0,1)
    padded = np.ascontiguousarray(padded).astype(np.float32) / 255.0
    return padded[np.newaxis, :], scale, left, top, w0, h0

def preprocess_landmark(img):
    img = cv2.resize(img, (LANDMARK_SIZE, LANDMARK_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img[np.newaxis, ...]

def xywh2xyxy(x):
    y = np.zeros_like(x)
    y[:,0] = x[:,0] - x[:,2]/2
    y[:,1] = x[:,1] - x[:,3]/2
    y[:,2] = x[:,0] + x[:,2]/2
    y[:,3] = x[:,1] + x[:,3]/2
    return y

def non_max_suppression(prediction, conf_thres=0.5, iou_thres=0.45):
    boxes = prediction[:, :4]
    scores = prediction[:, 4]
    classes = prediction[:, 5]
    mask = scores > conf_thres
    boxes = boxes[mask]
    scores = scores[mask]
    classes = classes[mask]
    if len(boxes) == 0:
        return [], [], []
    boxes = xywh2xyxy(boxes)
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf_thres, iou_thres)
    if len(indices) > 0:
        indices = indices.flatten()
        return boxes[indices], scores[indices], classes[indices]
    return [], [], []

def pre_process_gesture_frame(landmark_list):
    temp = copy.deepcopy(landmark_list)
    base_x, base_y = temp[0]
    for i in range(len(temp)):
        temp[i][0] -= base_x
        temp[i][1] -= base_y
    temp = np.array(temp, dtype=np.float32)
    max_val = np.max(np.abs(temp))
    if max_val == 0:
        max_val = 1
    temp = temp / max_val
    return temp.flatten()

def draw_landmarks(image, landmark_point):
    for s, e in HAND_CONNECTIONS:
        cv2.line(image, tuple(landmark_point[s]), tuple(landmark_point[e]), (255,255,255), 2)
    for x, y in landmark_point:
        cv2.circle(image, (x,y), 4, (0,0,255), -1)
    return image

def rotate_frame(image, angle):
    if angle == 0:
        return image
    elif angle == -90 or angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == -180 or angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == -270 or angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h))

def get_adaptive_roi(frame, x1, y1, x2, y2, expand_ratio=1.5):
    h0, w0 = frame.shape[:2]
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0 or box_h <= 0:
        return None, None, None, None
    cx = x1 + box_w / 2
    cy = y1 + box_h / 2
    side = max(box_w, box_h) * expand_ratio
    half = side / 2
    crop_x1 = max(0, int(cx - half))
    crop_y1 = max(0, int(cy - half))
    crop_x2 = min(w0, int(cx + half))
    crop_y2 = min(h0, int(cy + half))
    roi = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    crop_h, crop_w = roi.shape[:2]
    x_off, y_off = 0, 0
    if crop_h != crop_w:
        max_side = max(crop_h, crop_w)
        padded = np.zeros((max_side, max_side, 3), dtype=np.uint8)
        y_off = (max_side - crop_h) // 2
        x_off = (max_side - crop_w) // 2
        padded[y_off:y_off+crop_h, x_off:x_off+crop_w] = roi
        roi = padded
    return roi, crop_x1, crop_y1, (x_off, y_off, roi.shape[1], roi.shape[0])

def rotate_image(image, angle):
    h, w = image.shape[:2]
    center = (w//2, h//2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w,h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return rotated, M

def inverse_rotate_points(points, M_inv):
    result = []
    for x, y in points:
        p = np.array([x, y, 1.0])
        dst = np.dot(M_inv, p)
        result.append([dst[0], dst[1]])
    return result

def calc_hand_angle(landmarks):
    wrist = landmarks[0]
    middle = landmarks[9]
    dx = middle[0] - wrist[0]
    dy = middle[1] - wrist[1]
    angle = math.degrees(math.atan2(dy, dx))
    return angle

def detect_wave_motion(motion_history):
    """单图模式下无效，保留函数体"""
    return False, 0, 0

# =========================================================
# 单张图片处理（支持手势识别）
# =========================================================
def process_single_image(image_path, rotate_angle=0):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"  [Error] Cannot read image: {image_path}")
        return None, None, None

    frame = rotate_frame(frame, rotate_angle)
    debug_image = copy.deepcopy(frame)

    # 检测
    img_input, scale, left_pad, top_pad, w0, h0 = preprocess_detect(frame, DETECT_SIZE)
    outputs = detect_session.run(None, {detect_input_name: img_input})
    pred = outputs[0][0]
    boxes, scores, classes = non_max_suppression(pred, CONF_THRES, IOU_THRES)

    if len(boxes) == 0:
        print(f"  No hand detected in {os.path.basename(image_path)}")
        return "no_gesture", 0.0, debug_image

    # 取置信度最高的手
    best_idx = np.argmax(scores)
    box = boxes[best_idx]
    x1, y1, x2, y2 = box
    x1 = int((x1 - left_pad) / scale)
    y1 = int((y1 - top_pad) / scale)
    x2 = int((x2 - left_pad) / scale)
    y2 = int((y2 - top_pad) / scale)
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(w0, x2); y2 = min(h0, y2)

    # ROI
    roi, crop_x1, crop_y1, offsets = get_adaptive_roi(frame, x1, y1, x2, y2, ROI_EXPAND_RATIO)
    if roi is None:
        print(f"  ROI extraction failed in {os.path.basename(image_path)}")
        return "roi_failed", 0.0, debug_image

    x_off, y_off, roi_w, roi_h = offsets

    # 关键点旋转对齐（无历史，旋转角度0）
    rotation_angle = 0
    rotated_roi, rot_M = rotate_image(roi, rotation_angle)
    rot_M_inv = cv2.invertAffineTransform(rot_M)

    landmark_input = preprocess_landmark(rotated_roi)
    landmark_outputs = landmark_session.run(None, {landmark_input_name: landmark_input})
    pts = landmark_outputs[0][0]

    landmark_points_rotated = []
    for i in range(21):
        px_roi = pts[i*3] * roi_w / LANDMARK_SIZE - x_off
        py_roi = pts[i*3+1] * roi_h / LANDMARK_SIZE - y_off
        landmark_points_rotated.append([px_roi, py_roi])

    landmark_points_unrotated = inverse_rotate_points(landmark_points_rotated, rot_M_inv)

    landmark_points_raw = []
    for px_roi, py_roi in landmark_points_unrotated:
        px = px_roi + crop_x1
        py = py_roi + crop_y1
        landmark_points_raw.append([px, py])

    landmark_points = np.array(landmark_points_raw, dtype=np.int32).tolist()

    # 可配置参数：添加噪声的标准差
    NOISE_STD = 0.02  # 高斯噪声标准差

    # 在手势识别部分（替换原有的复制逻辑）
    current_frame_feat = pre_process_gesture_frame(landmark_points)  # 形状 (42,)
    history_landmarks = []
    for _ in range(GESTURE_HISTORY_LEN):
        noise = np.random.normal(0, NOISE_STD, size=current_frame_feat.shape)
        noisy_feat = current_frame_feat + noise
        # 可选：裁剪到合理范围，防止溢出（归一化特征通常在 [-1,1] 之间，噪声后可能略超出）
        noisy_feat = np.clip(noisy_feat, -1.5, 1.5)
        history_landmarks.append(noisy_feat.astype(np.float32))

    input_tensor = np.array(history_landmarks, dtype=np.float32)[np.newaxis, np.newaxis, ...]

    pred_gesture = gesture_session.run([gesture_output_name], {gesture_input_name: input_tensor})[0]
    gesture_id = np.argmax(pred_gesture[0])
    confidence = np.max(pred_gesture[0])
    gesture_name = gesture_labels[gesture_id]

    # 动态手势（wave）的运动验证（单图无效，直接跳过）
    if gesture_name in DYNAMIC_GESTURES:
        # 单图无法验证运动，保持原识别结果，但可给出警告（可选）
        pass

    # 绘制结果
    cv2.rectangle(debug_image, (x1, y1), (x2, y2), (255,0,0), 2)
    debug_image = draw_landmarks(debug_image, landmark_points)
    text = f"{gesture_name} ({confidence:.2f})"
    cv2.putText(debug_image, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    return gesture_name, confidence, debug_image

# =========================================================
# 批量处理文件夹
# =========================================================
def process_folder(folder_path, rotate_angle=0, save_images=False, output_folder=None, result_csv=None):
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    image_files = []
    for ext in img_exts:
        image_files.extend(Path(folder_path).glob(f"*{ext}"))
        image_files.extend(Path(folder_path).glob(f"*{ext.upper()}"))

    if not image_files:
        print(f"No image files found in {folder_path}")
        return

    if save_images:
        if output_folder is None:
            output_folder = os.path.join(folder_path, "annotated")
        os.makedirs(output_folder, exist_ok=True)
        print(f"Annotated images will be saved to: {output_folder}")

    results = []
    print(f"Processing {len(image_files)} images...")

    for img_path in sorted(image_files):
        print(f"  {img_path.name} ... ", end='', flush=True)
        gesture, conf, annotated_img = process_single_image(str(img_path), rotate_angle)
        if gesture is None:
            print("Failed")
            continue
        results.append([str(img_path), gesture, f"{conf:.4f}"])
        print(f"{gesture} ({conf:.2f})")

        if save_images and annotated_img is not None:
            out_path = os.path.join(output_folder, img_path.name)
            cv2.imwrite(out_path, annotated_img)

    # 保存 CSV
    if result_csv:
        with open(result_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "gesture", "confidence"])
            writer.writerows(results)
        print(f"\nResults saved to {result_csv}")

    # 统计
    print("\n=== Summary ===")
    from collections import Counter
    counter = Counter([r[1] for r in results])
    for gesture, count in counter.most_common():
        print(f"  {gesture}: {count}")

# =========================================================
# 主入口
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch hand gesture recognition on folder images")
    parser.add_argument("--folder", type=str, required=True, help="Path to folder containing images")
    parser.add_argument("--rotate", type=int, default=0, help="Rotate angle for images (default: 0)")
    parser.add_argument("--save", action="store_true", help="Save annotated images to output folder")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save annotated images (default: folder/annotated)")
    parser.add_argument("--csv", type=str, default=None, help="Path to save CSV results (default: folder/results.csv)")
    args = parser.parse_args()

    if args.csv is None:
        args.csv = os.path.join(args.folder, "results.csv")
    if args.save and args.output_dir is None:
        args.output_dir = os.path.join(args.folder, "annotated")

    process_folder(
        folder_path=args.folder,
        rotate_angle=args.rotate,
        save_images=args.save,
        output_folder=args.output_dir,
        result_csv=args.csv
    )