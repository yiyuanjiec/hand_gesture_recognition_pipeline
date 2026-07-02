import cv2
import copy
import csv
import math
import numpy as np
import onnxruntime as ort

# =========================================================
# 路径配置
# =========================================================
DETECT_MODEL = "/home/spring/hand/onnx/detect/yolov5_best.onnx"
LANDMARK_MODEL = "/home/spring/hand/onnx/landmark/landmark_224.onnx"
GESTURE_MODEL = "/home/spring/hand/onnx/classify/hand_classify.onnx"
LABEL_PATH = "/home/spring/hand/onnx/classify/keypoint_classifier_label.csv"

# =========================================================
# 参数配置
# =========================================================
DETECT_SIZE = 320
LANDMARK_SIZE = 224

CONF_THRES = 0.6
IOU_THRES = 0.45

ROI_EXPAND_RATIO = 1.5
SMOOTHING_FACTOR_BOX = 0.6
SMOOTHING_FACTOR_LM = 0.5

# 连续帧手势验证参数
GESTURE_CONFIRM_FRAMES = 1  # 需要连续1帧认定为同一手势才输出
# 手势类型分组与置信度阈值
DYNAMIC_GESTURES = {"wave"}  # 替换为您的动态手势标签
STATIC_GESTURES = {"no_gesture", "fist", "like", "middle_finger", "mute", "ok", "palm", "peace", "call","heart", "right", "left"}  # 替换为您的静态手势标签

DEFAULT_CONF_THRESH = 0.5          # 默认阈值
DYNAMIC_CONF_THRESH = 0.5          # 动态手势阈值（可更低）
STATIC_CONF_THRESH = 0.5           # 静态手势阈值（更严格）

# =========================================================
# Wave手势往复运动检测参数
# =========================================================
WAVE_MOTION_HISTORY_LEN = 20        # 用于检测wave的历史帧数
WAVE_MIN_MOTION_THRESHOLD = 15      # 最小运动距离阈值（像素）
WAVE_MIN_DIRECTION_CHANGES = 3      # 最小方向改变次数，用于检测往复运动
# 摄像头角度修正参数（度数）
# 可选值: 0, -90, -180, -270 (或 90, 180, 270)
CAMERA_ROTATE_ANGLE = -90  # 可调节值，-90表示顺时针旋转90度

# 摄像头FPS设置（可调）
CAMERA_FPS = 6  # 摄像头帧率，单位：帧/秒

# =========================================================
# ONNX
# =========================================================
detect_session = ort.InferenceSession(
    DETECT_MODEL,
    providers=["CPUExecutionProvider"]
)

landmark_session = ort.InferenceSession(
    LANDMARK_MODEL,
    providers=["CPUExecutionProvider"]
)

gesture_session = ort.InferenceSession(
    GESTURE_MODEL,
    providers=["CPUExecutionProvider"]
)

detect_input_name = detect_session.get_inputs()[0].name
landmark_input_name = landmark_session.get_inputs()[0].name
gesture_input_name = gesture_session.get_inputs()[0].name
gesture_output_name = gesture_session.get_outputs()[0].name

# =========================================================
# 标签
# =========================================================
with open(LABEL_PATH, encoding="utf-8-sig") as f:
    gesture_labels = [row[0] for row in csv.reader(f)]

# =========================================================
# 手骨架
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
# 检测预处理
# =========================================================
def preprocess_detect(img, img_size):

    h0, w0 = img.shape[:2]

    r = img_size / max(h0, w0)

    new_unpad = (
        int(round(w0 * r)),
        int(round(h0 * r))
    )

    dw = img_size - new_unpad[0]
    dh = img_size - new_unpad[1]

    dw /= 2
    dh /= 2

    resized = cv2.resize(img, new_unpad)

    padded = cv2.copyMakeBorder(
        resized,
        int(dh),
        int(dh),
        int(dw),
        int(dw),
        cv2.BORDER_CONSTANT,
        value=(114,114,114)
    )

    padded = padded[:,:,::-1].transpose(2,0,1)

    padded = np.ascontiguousarray(padded).astype(np.float32) / 255.0

    return padded[np.newaxis,:], r, dw, dh, w0, h0

# =========================================================
# landmark preprocess
# =========================================================
def preprocess_landmark(img):

    img = cv2.resize(img, (LANDMARK_SIZE, LANDMARK_SIZE))

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = img.astype(np.float32) / 255.0

    return img[np.newaxis, ...]

# =========================================================
# xywh -> xyxy
# =========================================================
def xywh2xyxy(x):

    y = np.zeros_like(x)

    y[:,0] = x[:,0] - x[:,2]/2
    y[:,1] = x[:,1] - x[:,3]/2
    y[:,2] = x[:,0] + x[:,2]/2
    y[:,3] = x[:,1] + x[:,3]/2

    return y

# =========================================================
# NMS
# =========================================================
def non_max_suppression(prediction,
                        conf_thres=0.5,
                        iou_thres=0.45):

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

    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores.tolist(),
        conf_thres,
        iou_thres
    )

    if len(indices) > 0:

        indices = indices.flatten()

        return (
            boxes[indices],
            scores[indices],
            classes[indices]
        )

    return [], [], []

# =========================================================
# Gesture preprocess
# =========================================================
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

# =========================================================
# draw
# =========================================================
def draw_landmarks(image, landmark_point):

    for s, e in HAND_CONNECTIONS:

        cv2.line(
            image,
            tuple(landmark_point[s]),
            tuple(landmark_point[e]),
            (255,255,255),
            2
        )

    for x, y in landmark_point:

        cv2.circle(
            image,
            (x,y),
            4,
            (0,0,255),
            -1
        )

    return image

# =========================================================
# 摄像头帧旋转
# =========================================================
def rotate_frame(image, angle):
    """
    旋转帧图像
    angle: 旋转角度
           0: 不旋转
        -90: 顺时针旋转90度
       -180: 旋转180度
       -270: 逆时针旋转90度 (等同于270)
    """
    if angle == 0:
        return image
    elif angle == -90 or angle == 270:
        # 顺时针旋转90度
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == -180 or angle == 180:
        # 旋转180度
        return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == -270 or angle == 90:
        # 逆时针旋转90度
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        # 其他角度使用warpAffine处理
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h))

# =========================================================
# ROI crop
# =========================================================
def get_adaptive_roi(frame,
                     x1,
                     y1,
                     x2,
                     y2,
                     expand_ratio=1.5):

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

    if crop_h != crop_w:

        max_side = max(crop_h, crop_w)

        padded = np.zeros(
            (max_side, max_side, 3),
            dtype=np.uint8
        )

        y_off = (max_side - crop_h) // 2
        x_off = (max_side - crop_w) // 2

        padded[
            y_off:y_off+crop_h,
            x_off:x_off+crop_w
        ] = roi

        roi = padded

    else:

        x_off = 0
        y_off = 0

    return roi, crop_x1, crop_y1, (
        x_off,
        y_off,
        roi.shape[1],
        roi.shape[0]
    )

# =========================================================
# ROI rotation
# =========================================================
def rotate_image(image, angle):

    h, w = image.shape[:2]

    center = (w//2, h//2)

    M = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        M,
        (w,h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0,0,0)
    )

    return rotated, M

# =========================================================
# inverse rotate points
# =========================================================
def inverse_rotate_points(points, M_inv):

    result = []

    for x, y in points:

        p = np.array([x, y, 1.0])

        dst = np.dot(M_inv, p)

        result.append([dst[0], dst[1]])

    return result

# =========================================================
# calc hand angle
# =========================================================
def calc_hand_angle(landmarks):

    wrist = landmarks[0]
    middle = landmarks[9]

    dx = middle[0] - wrist[0]
    dy = middle[1] - wrist[1]

    angle = math.degrees(
        math.atan2(dy, dx)
    )

    return angle

# =========================================================
# detect wave reciprocating motion
# =========================================================
def detect_wave_motion(motion_history):
    """
    检测是否有往复运动（wave手势必须有）
    motion_history: 包含过去多帧手部关键点的列表
    返回: (是否检测到往复运动, 方向改变次数, 平均运动距离)
    """
    if len(motion_history) < 3:
        return False, 0, 0
    
    # 计算每帧之间的运动向量（用wrist和middle_finger的运动）
    motion_vectors = []
    for i in range(1, len(motion_history)):
        prev_landmarks = motion_history[i-1]
        curr_landmarks = motion_history[i]
        
        # 计算手腕到中指方向的运动
        prev_wrist = prev_landmarks[0]
        prev_middle = prev_landmarks[9]
        curr_wrist = curr_landmarks[0]
        curr_middle = curr_landmarks[9]
        
        # 使用中指指尖作为主要动作点
        prev_finger = prev_landmarks[12]  # 中指指尖
        curr_finger = curr_landmarks[12]
        
        # 计算运动向量
        dx = curr_finger[0] - prev_finger[0]
        dy = curr_finger[1] - prev_finger[1]
        
        motion_distance = np.sqrt(dx*dx + dy*dy)
        
        if motion_distance > 0.1:  # 避免噪声
            # 计算运动方向（简化为主要方向）
            if abs(dx) > abs(dy):
                direction = 1 if dx > 0 else -1  # 1:右, -1:左
            else:
                direction = 2 if dy > 0 else -2  # 2:下, -2:上
            
            motion_vectors.append((direction, motion_distance))
    
    if len(motion_vectors) < 2:
        return False, 0, 0
    
    # 计算方向改变次数（往复运动的标志）
    direction_changes = 0
    total_motion = 0
    
    for i in range(1, len(motion_vectors)):
        prev_dir, prev_dist = motion_vectors[i-1]
        curr_dir, curr_dist = motion_vectors[i]
        
        total_motion += curr_dist
        
        # 如果方向改变（考虑同一轴的往复）
        if (prev_dir * curr_dir) < 0:  # 符号相反表示方向改变
            direction_changes += 1
    
    avg_motion = total_motion / len(motion_vectors) if motion_vectors else 0
    
    # 判定标准：需要至少2次方向改变，且有足够的运动距离
    has_reciprocating_motion = (
        direction_changes >= WAVE_MIN_DIRECTION_CHANGES and
        avg_motion > WAVE_MIN_MOTION_THRESHOLD
    )
    
    return has_reciprocating_motion, direction_changes, avg_motion

# =========================================================
# Main
# =========================================================
cap = cv2.VideoCapture(0)

# 设置摄像头FPS
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

# 计算每帧的延迟时间（毫秒）
frame_delay = int(1000 / CAMERA_FPS)

prev_box = None
prev_landmarks = None

GESTURE_HISTORY_LEN = 8
history_landmarks = []

# Wave手势的运动历史记录
wave_motion_history = []  # 存储landmarks用于运动检测

# 手势识别结果历史
gesture_history = []  # 存储最近帧的手势ID
confirmed_gesture_name = "no_gesture"  # 确认输出的手势
confirmed_gesture_confidence = 0.5  # 确认输出的置信度

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # 摄像头角度修正
    frame = rotate_frame(frame, CAMERA_ROTATE_ANGLE)

    debug_image = copy.deepcopy(frame)

    # =====================================================
    # detect
    # =====================================================
    img_input, ratio, dw, dh, w0, h0 = preprocess_detect(
        frame,
        DETECT_SIZE
    )

    outputs = detect_session.run(
        None,
        {detect_input_name: img_input}
    )

    pred = outputs[0][0]

    boxes, scores, classes = non_max_suppression(
        pred,
        CONF_THRES,
        IOU_THRES
    )

    if len(boxes) > 0:
        # ---- 交互手选择逻辑 (替代简单取最大置信度) ----
        if len(boxes) == 1:
            selected_idx = 0
        else:
            # 计算面积 (xyxy 格式)
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            # 按面积降序排序
            sorted_idx = np.argsort(-areas)
            idx0 = sorted_idx[0]
            idx1 = sorted_idx[1]

            # 取前两个的面积与垂直中心
            area0 = areas[idx0]
            area1 = areas[idx1]
            cy0 = (boxes[idx0, 1] + boxes[idx0, 3]) / 2.0
            cy1 = (boxes[idx1, 1] + boxes[idx1, 3]) / 2.0

            # 启发式规则：次大面积不小于最大面积的60%，且次大手在最大手上方 -> 选上方的手
            print("area1/area0 ratio:", area1/area0, "cy1:", cy1, "cy0:", cy0)
            if area1 >= area0 * 0.60 and cy1 < cy0:
                selected_idx = idx1
            else:
                selected_idx = idx0

        # 只保留选中的那只手
        boxes = boxes[selected_idx:selected_idx+1]
        scores = scores[selected_idx:selected_idx+1]
        classes = classes[selected_idx:selected_idx+1]

        # 之后继续使用 boxes[0], scores[0], classes[0] 作为唯一目标
        box = boxes[0]
        score = scores[0]
        # 注意：classes 若后续未使用可忽略，但保留对应关系
        # ... 后续原有逻辑保持不变 ...

        x1, y1, x2, y2 = box

        x1 = int((x1 - dw) / ratio)
        y1 = int((y1 - dh) / ratio)
        x2 = int((x2 - dw) / ratio)
        y2 = int((y2 - dh) / ratio)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w0, x2)
        y2 = min(h0, y2)

        # =================================================
        # EMA smooth box
        # =================================================
        if prev_box is None:

            smooth_box = np.array(
                [x1,y1,x2,y2],
                dtype=np.float32
            )

        else:

            smooth_box = (
                (1 - SMOOTHING_FACTOR_BOX) * prev_box +
                SMOOTHING_FACTOR_BOX * np.array(
                    [x1,y1,x2,y2],
                    dtype=np.float32
                )
            )

        prev_box = smooth_box.copy()

        x1_s, y1_s, x2_s, y2_s = smooth_box.astype(int)

        # =================================================
        # ROI crop
        # =================================================
        roi, crop_x1, crop_y1, offsets = get_adaptive_roi(
            frame,
            x1_s,
            y1_s,
            x2_s,
            y2_s,
            ROI_EXPAND_RATIO
        )

        if roi is None:
            continue

        x_off, y_off, roi_w, roi_h = offsets

        # =================================================
        # auto rotate ROI
        # =================================================
        rotation_angle = 0

        if prev_landmarks is not None:

            try:

                angle = calc_hand_angle(
                    prev_landmarks
                )

                rotation_angle = angle + 90

            except:

                rotation_angle = 0

        rotated_roi, rot_M = rotate_image(
            roi,
            rotation_angle
        )

        rot_M_inv = cv2.invertAffineTransform(rot_M)

        # =================================================
        # landmark inference
        # =================================================
        landmark_input = preprocess_landmark(
            rotated_roi
        )

        landmark_outputs = landmark_session.run(
            None,
            {landmark_input_name: landmark_input}
        )

        pts = landmark_outputs[0][0]

        # =================================================
        # landmark mapping
        # =================================================
        landmark_points_rotated = []

        for i in range(21):

            px_roi = (
                pts[i * 3] *
                roi_w / LANDMARK_SIZE -
                x_off
            )

            py_roi = (
                pts[i * 3 + 1] *
                roi_h / LANDMARK_SIZE -
                y_off
            )

            landmark_points_rotated.append(
                [px_roi, py_roi]
            )

        # =================================================
        # inverse rotate
        # =================================================
        landmark_points_unrotated = inverse_rotate_points(
            landmark_points_rotated,
            rot_M_inv
        )

        # =================================================
        # map back
        # =================================================
        landmark_points_raw = []

        for px_roi, py_roi in landmark_points_unrotated:

            px = px_roi + crop_x1
            py = py_roi + crop_y1

            landmark_points_raw.append([px, py])

        # =================================================
        # landmark EMA
        # =================================================
        if prev_landmarks is None:

            smooth_landmarks = np.array(
                landmark_points_raw,
                dtype=np.float32
            )

        else:

            smooth_landmarks = (
                (1 - SMOOTHING_FACTOR_LM) *
                prev_landmarks +
                SMOOTHING_FACTOR_LM *
                np.array(
                    landmark_points_raw,
                    dtype=np.float32
                )
            )

        prev_landmarks = smooth_landmarks.copy()

        landmark_points = (
            smooth_landmarks.astype(int).tolist()
        )

        # =================================================
        # gesture
        # =================================================
        # 累积8帧的landmark特征用于手势识别
        current_frame_feat = pre_process_gesture_frame(
            landmark_points
        )

        history_landmarks.append(
            current_frame_feat
        )

        if len(history_landmarks) > GESTURE_HISTORY_LEN:
            history_landmarks.pop(0)
        
        # 追踪wave手势的运动历史（原始坐标）
        wave_motion_history.append(
            landmark_points
        )
        
        if len(wave_motion_history) > WAVE_MOTION_HISTORY_LEN:
            wave_motion_history.pop(0)

        # 当累积满8帧时，进行手势判定
        if len(history_landmarks) == GESTURE_HISTORY_LEN:

            input_tensor = np.array(
                history_landmarks,
                dtype=np.float32
            )

            input_tensor = np.expand_dims(
                input_tensor,
                axis=0
            )

            input_tensor = np.expand_dims(
                input_tensor,
                axis=1
            )

            pred_gesture = gesture_session.run(
                [gesture_output_name],
                {gesture_input_name: input_tensor}
            )[0]

            gesture_id = np.argmax(
                pred_gesture[0]
            )

            confidence = np.max(
                pred_gesture[0]
            )

            gesture_name = gesture_labels[
                gesture_id
            ]

            # =================================================
            # 添加到手势历史
            # =================================================
            gesture_history.append(gesture_id)
            if len(gesture_history) > GESTURE_CONFIRM_FRAMES:
                gesture_history.pop(0)

            # =================================================
            # 连续3次判定
            # =================================================
            if len(gesture_history) == GESTURE_CONFIRM_FRAMES:
                if all(g == gesture_history[0] for g in gesture_history):
                    candidate_id = gesture_history[0]
                    candidate_name = gesture_labels[candidate_id]
                    candidate_conf = confidence  # 当前帧的置信度

                    # 根据手势类型选择合适阈值
                    if candidate_name in DYNAMIC_GESTURES:
                        required_conf = DYNAMIC_CONF_THRESH
                    elif candidate_name in STATIC_GESTURES:
                        required_conf = STATIC_CONF_THRESH
                    else:
                        required_conf = DEFAULT_CONF_THRESH

                    # 对wave手势进行额外的运动检测
                    wave_motion_valid = True
                    if candidate_name == "wave":
                        wave_motion_valid, direction_changes, avg_motion = detect_wave_motion(
                            wave_motion_history
                        )
                        # 如果wave手势没有检测到往复运动，则视为无效
                        if not wave_motion_valid:
                            candidate_name = "no_gesture"
                            candidate_conf = 0.0

                    # 判定手势的有效性
                    if candidate_conf >= required_conf and candidate_name != "no_gesture":
                        # 置信度足够且不是no_gesture，更新为该手势
                        confirmed_gesture_name = candidate_name
                        confirmed_gesture_confidence = candidate_conf
                    else:
                        # 置信度不足或为no_gesture，返回no_gesture
                        confirmed_gesture_name = "no_gesture"
                        confirmed_gesture_confidence = 0.0
                else:
                    # 连续不一致，保持上一个确认手势
                    pass

        else:

            gesture_name = "no_gesture"
            confidence = 0.0
            # 帧数不足8帧时，不进行判定，gesture_history保持不变

        # =================================================
        # draw
        # =================================================
        cv2.rectangle(
            debug_image,
            (x1_s, y1_s),
            (x2_s, y2_s),
            (255,0,0),
            2
        )

        debug_image = draw_landmarks(
            debug_image,
            landmark_points
        )

        # 使用确认的手势显示
        text = f"{confirmed_gesture_name} {confirmed_gesture_confidence:.2f}"

        cv2.putText(
            debug_image,
            text,
            (x1_s, y1_s - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,255,255),
            2
        )

    else:

        prev_box = None
        prev_landmarks = None
        history_landmarks = []  # 清除landmark历史，从新开始累积8帧
        wave_motion_history = []  # 清除wave运动历史
        gesture_history = []  # 重置手势历史
        confirmed_gesture_name = "no_gesture"  # 重置确认的手势
        confirmed_gesture_confidence = 0.0

    cv2.imshow(
        "Hand Pipeline",
        debug_image
    )

    key = cv2.waitKey(frame_delay)

    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()