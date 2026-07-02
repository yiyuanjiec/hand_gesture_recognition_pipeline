import cv2
import numpy as np
import mediapipe as mp
import argparse
import os
from pathlib import Path

# =========================================================
# MediaPipe 初始化
# =========================================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# 手部关键点连接关系（MediaPipe 预定义，共20条连接线）
# 官方索引: 0-手腕, 1-5拇指, 6-10食指, 11-15中指, 16-20无名指, 21-25小指
# 但我们使用预定义的 HAND_CONNECTIONS 更方便
HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS

# 21个关键点的名称（仅用于参考）
LANDMARK_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_finger_mcp", "pinky_finger_pip", "pinky_finger_dip", "pinky_finger_tip"
]

# =========================================================
# 绘制函数（自定义样式，更显眼）
# =========================================================
def draw_landmarks_custom(image, landmarks, connections, landmark_color=(0,255,0), connection_color=(255,255,255)):
    """
    自定义绘制手部关键点和连接线
    landmarks: list of (x, y) 像素坐标
    """
    h, w = image.shape[:2]
    
    # 绘制连接线
    for connection in connections:
        start_idx = connection[0]
        end_idx = connection[1]
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            start_point = (int(landmarks[start_idx][0] * w), int(landmarks[start_idx][1] * h))
            end_point = (int(landmarks[end_idx][0] * w), int(landmarks[end_idx][1] * h))
            cv2.line(image, start_point, end_point, connection_color, 2)
    
    # 绘制关键点
    for idx, lm in enumerate(landmarks):
        cx, cy = int(lm[0] * w), int(lm[1] * h)
        cv2.circle(image, (cx, cy), 5, landmark_color, -1)
        # 可选：在关键点旁边显示序号
        # cv2.putText(image, str(idx), (cx+5, cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,0,0), 1)
    
    return image

# =========================================================
# 摄像头实时检测模式
# =========================================================
def run_camera():
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            # 水平翻转，使画面更自然
            frame = cv2.flip(frame, 1)
            # BGR 转 RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            # 绘制结果
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # 使用 MediaPipe 内置绘制（简洁）
                    # mp_drawing.draw_landmarks(
                    #     frame, hand_landmarks, HAND_CONNECTIONS,
                    #     mp_drawing_styles.get_default_hand_landmarks_style(),
                    #     mp_drawing_styles.get_default_hand_connections_style()
                    # )
                    
                    # 使用自定义绘制（更醒目）
                    landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
                    draw_landmarks_custom(frame, landmarks, HAND_CONNECTIONS)
            
            cv2.imshow("MediaPipe Hands - Press ESC to exit", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
    
    cap.release()
    cv2.destroyAllWindows()

# =========================================================
# 单张图片处理模式
# =========================================================
def process_image(image_path, output_path=None, display=True):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Cannot read image {image_path}")
        return
    
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5) as hands:
        results = hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            print(f"Detected {len(results.multi_hand_landmarks)} hand(s) in {os.path.basename(image_path)}")
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # 获取21个关键点的归一化坐标
                landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
                print(f"  Hand {idx+1}:")
                for i, (x, y) in enumerate(landmarks):
                    print(f"    {LANDMARK_NAMES[i]}: ({x:.3f}, {y:.3f})")
                
                # 绘制
                draw_landmarks_custom(image, landmarks, HAND_CONNECTIONS)
        else:
            print(f"No hand detected in {os.path.basename(image_path)}")
    
    # 保存或显示
    if output_path:
        cv2.imwrite(output_path, image)
        print(f"Annotated image saved to {output_path}")
    if display:
        cv2.imshow("Hand Landmarks", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# =========================================================
# 批量处理文件夹模式
# =========================================================
def process_folder(folder_path, output_dir=None, save_annotated=True):
    # 支持的图片扩展名
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    image_files = []
    for ext in img_exts:
        image_files.extend(Path(folder_path).glob(f"*{ext}"))
        image_files.extend(Path(folder_path).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No image files found in {folder_path}")
        return
    
    if save_annotated:
        if output_dir is None:
            output_dir = os.path.join(folder_path, "mediapipe_annotated")
        os.makedirs(output_dir, exist_ok=True)
        print(f"Annotated images will be saved to: {output_dir}")
    
    with mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5) as hands:
        for img_path in sorted(image_files):
            print(f"Processing {img_path.name}...")
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
                    draw_landmarks_custom(image, landmarks, HAND_CONNECTIONS)
            
            if save_annotated:
                out_path = os.path.join(output_dir, img_path.name)
                cv2.imwrite(out_path, image)
            else:
                # 仅显示
                cv2.imshow("Press any key for next", image)
                cv2.waitKey(0)
                cv2.destroyWindow("Press any key for next")
    
    if save_annotated:
        print(f"All annotated images saved to {output_dir}")

# =========================================================
# 主入口
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hand Landmark Detection using MediaPipe")
    parser.add_argument("--mode", type=str, default="camera", choices=["camera", "image", "folder"],
                        help="Mode: camera, image, or folder")
    parser.add_argument("--image", type=str, help="Path to a single image file (if mode=image)")
    parser.add_argument("--folder", type=str, help="Path to folder containing images (if mode=folder)")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save annotated images (folder mode)")
    parser.add_argument("--save", action="store_true", help="Save annotated image in image mode")
    args = parser.parse_args()
    
    if args.mode == "camera":
        run_camera()
    elif args.mode == "image":
        if not args.image:
            print("Please specify --image <path>")
        else:
            output_path = None
            if args.save:
                output_path = f"annotated_{os.path.basename(args.image)}"
            process_image(args.image, output_path, display=True)
    elif args.mode == "folder":
        if not args.folder:
            print("Please specify --folder <path>")
        else:
            process_folder(args.folder, args.output_dir, save_annotated=True)
    else:
        print("Invalid mode. Use camera, image, or folder.")