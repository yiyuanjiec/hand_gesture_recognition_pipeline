"""
MediaPipe Hand Landmark Detection — 纯 Tasks API 版
兼容 mediapipe >= 0.10.21（已移除 solutions 模块）

依赖：
    pip install mediapipe opencv-python numpy

模型（首次运行自动下载）：
    hand_landmarker.task

用法：
    python demo.py                              # 处理默认 test 文件夹
    python demo.py --input path/to/image.jpg    # 单张图片
    python demo.py --input path/to/folder       # 批量文件夹
    python demo.py --camera                     # 摄像头实时检测
    python demo.py --camera --camera-id 1       # 指定摄像头
"""
import sys
# 移除可能污染路径的 mediapipe 源码目录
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

# ─── 模型配置 ────────────────────────────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker_lastest.task"
)

# ─── 手部 21 关键点连接关系（替代 solutions.hands.HAND_CONNECTIONS）────────────
# 与官方完全一致：https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
HAND_CONNECTIONS = [
    (0, 1),  (1, 2),  (2, 3),  (3, 4),   # 拇指
    (0, 5),  (5, 6),  (6, 7),  (7, 8),   # 食指
    (0, 9),  (9, 10), (10, 11),(11, 12),  # 中指
    (0, 13), (13, 14),(14, 15),(15, 16),  # 无名指
    (0, 17), (17, 18),(18, 19),(19, 20),  # 小指
    (5, 9),  (9, 13), (13, 17),           # 掌心横向连接
]

# 关键点名称（按索引 0-20）
LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]

# ─── 可视化参数 ───────────────────────────────────────────────────────────────

LANDMARK_RADIUS    = 5
LANDMARK_COLOR     = (0, 255, 0)       # 关键点：绿色
LANDMARK_BORDER    = (255, 255, 255)   # 关键点描边：白色
CONNECTION_COLOR   = (255, 200, 0)     # 连接线：青黄色
CONNECTION_WIDTH   = 2
BBOX_COLOR         = (0, 200, 255)     # 边界框：橙色
BBOX_THICKNESS     = 2
COLOR_LEFT         = (100, 180, 255)   # 左手标签：浅蓝
COLOR_RIGHT        = (100, 255, 150)   # 右手标签：浅绿
FONT               = cv2.FONT_HERSHEY_SIMPLEX


# ─── 模型自动下载 ─────────────────────────────────────────────────────────────

def ensure_model(model_path: str = MODEL_PATH) -> str:
    """若模型文件不存在则自动下载"""
    if os.path.exists(model_path):
        return model_path
    print(f"[INFO] 正在下载模型到 {model_path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("[INFO] 模型下载完成")
    except Exception as e:
        raise RuntimeError(
            f"模型下载失败：{e}\n请手动下载：\n  wget {MODEL_URL}"
        )
    return model_path


# ─── 检测器工厂 ───────────────────────────────────────────────────────────────

def create_image_detector(model_path: str, num_hands: int = 2,
                          min_det_conf: float = 0.5) -> vision.HandLandmarker:
    """创建 IMAGE 模式检测器（静态图片 / 批量处理用）"""
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_det_conf,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_video_detector(model_path: str, num_hands: int = 2,
                          min_det_conf: float = 0.5) -> vision.HandLandmarker:
    """创建 VIDEO 模式检测器（摄像头 / 视频流用，支持跨帧追踪）"""
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_det_conf,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


# ─── 可视化（纯 OpenCV，无 solutions 依赖）───────────────────────────────────

def draw_hands(bgr_image: np.ndarray, result) -> np.ndarray:
    """
    在图像上绘制：连接线 → 关键点 → 边界框 → 左/右手标签
    输入原始 BGR 图，返回标注后的副本。
    """
    annotated = bgr_image.copy()
    h, w = annotated.shape[:2]

    for hand_idx in range(len(result.hand_landmarks)):
        lm_list    = result.hand_landmarks[hand_idx]   # 归一化坐标列表（0~1）
        handedness = result.handedness[hand_idx][0]    # Category 对象
        side       = handedness.category_name          # "Left" / "Right"
        label_color = COLOR_LEFT if side == "Left" else COLOR_RIGHT

        # 像素坐标
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]

        # ── 1. 连接线 ────────────────────────────────────────────────────────
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(annotated, pts[start_idx], pts[end_idx],
                     CONNECTION_COLOR, CONNECTION_WIDTH, cv2.LINE_AA)

        # ── 2. 关键点圆圈 ────────────────────────────────────────────────────
        for px, py in pts:
            cv2.circle(annotated, (px, py),
                       LANDMARK_RADIUS + 2, LANDMARK_BORDER, -1)   # 白色描边
            cv2.circle(annotated, (px, py),
                       LANDMARK_RADIUS, LANDMARK_COLOR, -1)         # 绿色填充

        # ── 3. 边界框 ────────────────────────────────────────────────────────
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        pad = 18
        x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        x2, y2 = min(w, max(xs) + pad), min(h, max(ys) + pad)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)

        # ── 4. 标签（Left / Right + 置信度）────────────────────────────────
        label = f"{side}  {handedness.score:.0%}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 1)
        ty = y1 - 8 if y1 - th - 12 >= 0 else y2 + th + 8
        cv2.rectangle(annotated,
                      (x1, ty - th - 4), (x1 + tw + 6, ty + 4),
                      (0, 0, 0), -1)
        cv2.putText(annotated, label, (x1 + 3, ty),
                    FONT, 0.6, label_color, 1, cv2.LINE_AA)

    return annotated


# ─── 控制台打印关键点 ─────────────────────────────────────────────────────────

def zprint_landmarks(result, source_name: str):
    """打印每只手的 21 个关键点信息"""
    if not result.hand_landmarks:
        print(f"[{source_name}] 未检测到手掌")
        return

    print(f"\n[{source_name}] 检测到 {len(result.hand_landmarks)} 只手")
    for i, (lm_list, handedness) in enumerate(
            zip(result.hand_landmarks, result.handedness)):
        side  = handedness[0].category_name
        score = handedness[0].score
        print(f"\n  ── 手 {i + 1}：{side}（置信度 {score:.2%}）")
        print(f"  {'No.':<4} {'名称':<25} {'x':>8} {'y':>8} {'z':>10}")
        print(f"  {'─' * 58}")
        for j, lm in enumerate(lm_list):
            name = LANDMARK_NAMES[j] if j < len(LANDMARK_NAMES) else f"LM_{j}"
            print(f"  {j:<4} {name:<25} {lm.x:>8.4f} {lm.y:>8.4f} {lm.z:>10.6f}")


# ─── 单张图片 ─────────────────────────────────────────────────────────────────

def detect_image(detector: vision.HandLandmarker,
                 image_path: str,
                 output_path: str = None,
                 verbose: bool = True):
    """检测单张图片并可选保存标注结果"""
    bgr = cv2.imread(image_path)
    if bgr is None:
        print(f"[ERROR] 无法读取：{image_path}")
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if verbose:
        print_landmarks(result, os.path.basename(image_path))

    if output_path:
        annotated = draw_hands(bgr, result)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, annotated)
        if verbose:
            print(f"  → 已保存：{output_path}")

    return result


# ─── 批量文件夹 ───────────────────────────────────────────────────────────────

def process_folder(detector: vision.HandLandmarker,
                   input_folder: str,
                   output_folder: str = None,
                   verbose: bool = True):
    """批量处理文件夹内所有图片"""
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    files = sorted(f for f in os.listdir(input_folder)
                   if f.lower().endswith(exts))

    if not files:
        print(f"[WARN] {input_folder} 中未找到图片")
        return

    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    print(f"[INFO] 找到 {len(files)} 张图片，开始处理...\n{'=' * 60}")
    for fname in files:
        inp = os.path.join(input_folder, fname)
        out = os.path.join(output_folder, f"detected_{fname}") if output_folder else None
        print("=" * 60)
        detect_image(detector, inp, out, verbose=verbose)

    print("=" * 60)
    print(f"[DONE] 完成，结果保存至：{output_folder or '（未指定输出目录）'}")


# ─── 摄像头实时 ───────────────────────────────────────────────────────────────

def run_camera(model_path: str, camera_id: int = 0, num_hands: int = 2):
    """
    摄像头实时手部关键点检测（VIDEO 模式）
    按 Q 退出，按 S 保存截图
    """
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"[ERROR] 无法打开摄像头 ID={camera_id}")

    print(f"[INFO] 摄像头已启动（ID={camera_id}）  Q=退出  S=截图")
    screenshot_idx = 0
    prev_t = time.time()

    with create_video_detector(model_path, num_hands) as detector:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break

            bgr = cv2.flip(bgr, 1)                              # 水平镜像
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO 模式需要单调递增时间戳（毫秒）
            ts_ms = int(time.time() * 1000)
            result = detector.detect_for_video(mp_image, ts_ms)

            annotated = draw_hands(bgr, result)

            # FPS 显示
            cur_t = time.time()
            fps = 1.0 / max(cur_t - prev_t, 1e-6)
            prev_t = cur_t
            cv2.putText(annotated, f"FPS: {fps:.1f}",
                        (10, 32), FONT, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

            # 手的数量显示
            cv2.putText(annotated, f"Hands: {len(result.hand_landmarks)}",
                        (10, 64), FONT, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Hand Landmark Detection  [Q=quit  S=screenshot]", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                path = f"screenshot_{screenshot_idx:03d}.jpg"
                cv2.imwrite(path, annotated)
                print(f"[INFO] 截图已保存：{path}")
                screenshot_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] 摄像头已关闭")


# ─── 入口 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MediaPipe Hand Landmark Detection")
    parser.add_argument("--input",      default=None,
                        help="图片路径或文件夹路径（留空则使用默认 test 文件夹）")
    parser.add_argument("--output",     default=None,
                        help="输出路径（图片或文件夹，留空则自动生成）")
    parser.add_argument("--camera",     action="store_true",
                        help="启动摄像头实时检测")
    parser.add_argument("--camera-id",  type=int, default=0,
                        help="摄像头设备 ID（默认 0）")
    parser.add_argument("--num-hands",  type=int, default=2,
                        help="最多检测几只手（默认 2）")
    parser.add_argument("--model",      default=MODEL_PATH,
                        help=f"模型文件路径（默认 {MODEL_PATH}）")
    parser.add_argument("--no-verbose", action="store_true",
                        help="不打印关键点坐标详情")
    args = parser.parse_args()

    model_path = ensure_model(args.model)

    # 摄像头模式
    if args.camera:
        run_camera(model_path, camera_id=args.camera_id, num_hands=args.num_hands)
        return

    # 创建静态图片检测器
    detector = create_image_detector(model_path, num_hands=args.num_hands)
    verbose  = not args.no_verbose

    # 单张图片
    if args.input and os.path.isfile(args.input):
        out = args.output or os.path.join(
            os.path.dirname(args.input),
            "detected_" + os.path.basename(args.input)
        )
        detect_image(detector, args.input, out, verbose=verbose)
        return

    # 文件夹批处理
    folder = args.input or "/mnt/mediapipe/val"
    if not os.path.isdir(folder):
        print(f"[ERROR] 路径不存在：{folder}")
        return

    out_folder = args.output or os.path.join(folder, "results")
    process_folder(detector, folder, out_folder, verbose=verbose)


if __name__ == "__main__":
    main()