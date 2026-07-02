"""
实时手势识别推理脚本 — ONNX模型 + MediaPipe + 摄像头
输入维度：(N, 1, 1, 42) — 21个手部关键点 × 2个坐标值

依赖：
    pip install onnxruntime mediapipe opencv-python numpy

用法：
    python infer_realtime_onnx.py                    # 使用默认摄像头
    python infer_realtime_onnx.py --camera-id 0      # 指定摄像头ID
    python infer_realtime_onnx.py --model path/to/model.onnx  # 指定模型路径
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import os
from typing import List, Tuple, Optional

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None


# ─── 配置 ─────────────────────────────────────────────────────────────────────

# 模型配置
DEFAULT_MODEL_PATH = '/home/spring/hand/hand_classify/model/keypoint_classifier_rock.onnx'
HAND_LANDMARKER_PATH = '/home/spring/hand/handGesture/hand_landmarker.task'

# 手势类别
GESTURE_NAMES = [
    "no_gesture",
    "fist",
    "like",
    "middle_finger",
    "mute",
    "ok",
    "palm",
    "peace",
    "call",
    "heart",
    "left",
    "right",
    "rock"
]

# 可视化配置
LANDMARK_RADIUS = 6
LANDMARK_COLOR = (0, 255, 0)        # 绿色
CONNECTION_COLOR = (255, 200, 0)    # 青黄色
CONNECTION_WIDTH = 2
BBOX_COLOR = (0, 200, 255)          # 橙色
BBOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.0
FONT_THICKNESS = 2

# 手部21个关键点的连接关系
HAND_CONNECTIONS = [
    (0, 1),  (1, 2),  (2, 3),  (3, 4),      # 拇指
    (0, 5),  (5, 6),  (6, 7),  (7, 8),      # 食指
    (0, 9),  (9, 10), (10, 11), (11, 12),   # 中指
    (0, 13), (13, 14), (14, 15), (15, 16),  # 无名指
    (0, 17), (17, 18), (18, 19), (19, 20),  # 小指
    (5, 9), (9, 13), (13, 17),              # 掌心连接
]


# ─── MediaPipe 手部检测 ────────────────────────────────────────────────────────

def get_hand_landmarks(frame: np.ndarray, hand_detector) -> List:
    """
    使用MediaPipe提取手部关键点
    
    Args:
        frame: 输入图像 (H, W, 3)
        hand_detector: MediaPipe HandLandmarker
        
    Returns:
        landmarks: 列表，每个元素是 (21, 2) 的numpy数组，表示21个关键点的(x, y)坐标
    """
    # 转换为RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 创建MediaPipe图像对象
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    # 检测手部
    detection_result = hand_detector.detect(mp_image)
    
    landmarks_list = []
    
    # 提取每只手的关键点
    for hand_landmarks in detection_result.hand_landmarks:
        landmarks = []
        for landmark in hand_landmarks:
            landmarks.append([landmark.x, landmark.y])
        landmarks_list.append(np.array(landmarks, dtype=np.float32))
    
    return landmarks_list


# ─── 数据预处理 ────────────────────────────────────────────────────────────────

def preprocess_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    预处理手部关键点，转换为模型输入格式(1, 1, 1, 42)
    
    Args:
        landmarks: (21, 2) 的关键点数组
        
    Returns:
        (1, 1, 1, 42) 的预处理数据
    """
    # 展平为42维向量
    flattened = landmarks.flatten().astype(np.float32)  # (42,)
    
    # 转换为 (1, 1, 1, 42) 格式（适应模型输入）
    data = flattened.reshape(1, 1, 1, 42)
    
    return data


# ─── 模型推理 ─────────────────────────────────────────────────────────────────

class GestureClassifier:
    """手势分类器 — 支持ONNX和HDF5格式"""
    
    def __init__(self, model_path: str):
        """
        初始化分类器（自动检测模型格式）
        
        Args:
            model_path: ONNX或HDF5模型文件路径
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        self.model_path = model_path
        self.model_type = 'onnx' if model_path.endswith('.onnx') else 'hdf5'
        self.session = None
        self.model = None
        
        if self.model_type == 'onnx':
            if ort is None:
                raise ImportError("ONNX Runtime not installed. Run: pip install onnxruntime")
            print(f"[INFO] 加载ONNX模型: {model_path}")
            self.session = ort.InferenceSession(
                model_path,
                providers=['CPUExecutionProvider']
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
        else:
            if tf is None:
                raise ImportError("TensorFlow not installed. Run: pip install tensorflow")
            print(f"[INFO] 加载HDF5模型: {model_path}")
            self.model = tf.keras.models.load_model(model_path)
    
    def predict(self, landmarks: np.ndarray) -> Tuple[int, float]:
        """
        对关键点进行分类
        
        Args:
            landmarks: (21, 2) 的关键点数组
            
        Returns:
            (predicted_class, confidence): 预测类别索引和置信度
        """
        # 预处理
        data = preprocess_landmarks(landmarks)
        
        if self.model_type == 'onnx':
            # ONNX推理
            output = self.session.run(
                [self.output_name],
                {self.input_name: data}
            )[0]  # (1, 13)
        else:
            # Keras推理
            output = self.model.predict(data, verbose=0)  # (1, 13)
        
        # 获取预测结果
        pred_class = np.argmax(output[0])
        confidence = float(np.max(output[0]))
        
        return int(pred_class), confidence


# ─── 可视化 ────────────────────────────────────────────────────────────────────

def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray, h: int, w: int) -> None:
    """
    在帧上绘制手部关键点和连接线
    
    Args:
        frame: 输入帧
        landmarks: (21, 2) 的关键点，坐标为[0, 1]范围
        h, w: 帧的高和宽
    """
    # 将归一化坐标转换为像素坐标
    points = (landmarks * np.array([w, h])).astype(np.int32)
    
    # 绘制连接线
    for start, end in HAND_CONNECTIONS:
        if 0 <= start < 21 and 0 <= end < 21:
            pt1 = tuple(points[start])
            pt2 = tuple(points[end])
            cv2.line(frame, pt1, pt2, CONNECTION_COLOR, CONNECTION_WIDTH)
    
    # 绘制关键点
    for point in points:
        cv2.circle(frame, tuple(point), LANDMARK_RADIUS, LANDMARK_COLOR, -1)
        cv2.circle(frame, tuple(point), LANDMARK_RADIUS, (255, 255, 255), 1)


def draw_gesture_label(frame: np.ndarray, gesture_name: str, confidence: float, y_offset: int = 30) -> None:
    """
    在帧上绘制手势标签和置信度
    
    Args:
        frame: 输入帧
        gesture_name: 手势名称
        confidence: 置信度
        y_offset: 标签距离顶部的像素距离
    """
    text = f"{gesture_name} ({confidence:.2%})"
    
    # 获取文本大小
    text_size = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)[0]
    
    # 绘制背景矩形
    x, y = 10, y_offset
    cv2.rectangle(frame, (x - 5, y - 25), (x + text_size[0] + 5, y + 5), (0, 0, 0), -1)
    
    # 绘制文本
    cv2.putText(frame, text, (x, y), FONT, FONT_SCALE, (0, 255, 0), FONT_THICKNESS)


def draw_info(frame: np.ndarray) -> None:
    """在帧上绘制操作提示"""
    info = "Press 'q' to quit | 'r' to reset"
    cv2.putText(frame, info, (10, frame.shape[0] - 10), FONT, 0.6, (255, 255, 255), 1)


# ─── 主程序 ────────────────────────────────────────────────────────────────────

def main(args):
    # 初始化MediaPipe
    print("[INFO] 初始化 MediaPipe Hand Landmarker...")
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    
    if not os.path.exists(args.hand_landmarker):
        print(f"[ERROR] Hand Landmarker 模型文件不存在: {args.hand_landmarker}")
        return
    
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.hand_landmarker),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )
    hand_detector = HandLandmarker.create_from_options(options)
    
    # 初始化分类模型
    try:
        classifier = GestureClassifier(args.model)
        print("[INFO] 模型加载成功！")
    except Exception as e:
        print(f"[ERROR] 模型加载失败: {e}")
        return
    
    # 打开摄像头
    print(f"[INFO] 打开摄像头 (ID: {args.camera_id})...")
    cap = cv2.VideoCapture(args.camera_id)
    
    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 {args.camera_id}")
        return
    
    # 获取摄像头参数
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"[INFO] 摄像头: {frame_width}x{frame_height} @ {fps:.1f}fps")
    print("[INFO] 按 'q' 退出，'r' 重置\n")
    
    # 推理循环
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] 读取帧失败")
            break
        
        frame_count += 1
        h, w = frame.shape[:2]
        
        # 检测手部关键点
        landmarks_list = get_hand_landmarks(frame, hand_detector)
        
        # 处理检测到的每只手
        for hand_idx, landmarks in enumerate(landmarks_list):
            # 分类
            gesture_idx, confidence = classifier.predict(landmarks)
            gesture_name = GESTURE_NAMES[gesture_idx]
            
            # 绘制关键点
            draw_landmarks(frame, landmarks, h, w)
            
            # 绘制标签
            y_offset = 30 + hand_idx * 50
            draw_gesture_label(frame, gesture_name, confidence, y_offset)
            
            print(f"[Frame {frame_count:04d}] Hand {hand_idx + 1}: {gesture_name} ({confidence:.2%})")
        
        # 如果没有检测到手
        if len(landmarks_list) == 0:
            cv2.putText(
                frame, "No hand detected",
                (10, 30), FONT, FONT_SCALE, (0, 0, 255), FONT_THICKNESS
            )
        
        # 绘制操作提示
        draw_info(frame)
        
        # 显示帧
        cv2.imshow("Hand Gesture Recognition (ONNX)", frame)
        
        # 处理键盘事件
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[INFO] 退出推理")
            break
        elif key == ord('r'):
            print("[INFO] 重置")
    
    # 清理资源
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] 推理完成")


# ─── 命令行参数 ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="实时手势识别推理脚本 — 支持ONNX/HDF5模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python infer_realtime_onnx.py
  python infer_realtime_onnx.py --camera-id 0
  python infer_realtime_onnx.py --model /path/to/model.hdf5
  python infer_realtime_onnx.py --model /path/to/model.onnx
  python infer_realtime_onnx.py --hand-landmarker /path/to/hand_landmarker.task
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f'ONNX/HDF5模型路径 (默认: {DEFAULT_MODEL_PATH})'
    )
    
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='摄像头ID (默认: 0)'
    )
    
    parser.add_argument(
        '--hand-landmarker',
        type=str,
        default=HAND_LANDMARKER_PATH,
        help=f'MediaPipe Hand Landmarker模型路径 (默认: {HAND_LANDMARKER_PATH})'
    )
    
    args = parser.parse_args()
    
    main(args)
