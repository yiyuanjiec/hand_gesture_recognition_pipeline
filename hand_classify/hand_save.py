import cv2
import os
import time
import numpy as np

# ===================== 配置参数 =====================
FPS = 24               # 固定6帧每秒
FRAME_WIDTH = 320      # 画面宽度
FRAME_HEIGHT = 320    # 画面高度
SAVE_FRAMES_DIR = "/home/spring/hand/data/images/20260605_negative2"  # 每帧截图保存文件夹
SAVE_VIDEO_PATH = "/home/spring/hand/data/20260605_negative.mp4"  # 输出视频路径
# ====================================================

# 角度控制变量
rotation_angle = 270    # 旋转角度 (0, 90, 180, 270)
flip_horizontal = False  # 水平翻转
flip_vertical = False    # 垂直翻转
brightness = 0        # 亮度调整 (-100 ~ 100)
contrast = 1.0        # 对比度调整 (0.5 ~ 3.0)

def apply_angle_adjustments(frame):
    """应用角度和图像处理调整"""
    # 1. 旋转
    if rotation_angle == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotation_angle == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotation_angle == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    # 2. 翻转
    if flip_horizontal or flip_vertical:
        flip_code = -1  # 两个都翻转
        if flip_horizontal and not flip_vertical:
            flip_code = 1  # 水平翻转
        elif flip_vertical and not flip_horizontal:
            flip_code = 0  # 垂直翻转
        frame = cv2.flip(frame, flip_code)
    
    # 3. 亮度调整
    if brightness != 0:
        frame = cv2.convertScaleAbs(frame, alpha=1, beta=brightness)
    
    # 4. 对比度调整
    if contrast != 1.0:
        frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=0)
    
    return frame

def print_controls():
    """打印控制帮助信息"""
    print("\n" + "="*50)
    print("摄像头角度控制 - 快捷键说明")
    print("="*50)
    print("旋转控制:")
    print("  R - 顺时针旋转 90°")
    print("  L - 逆时针旋转 90°")
    print("  0 - 重置旋转角度")
    print("\n翻转控制:")
    print("  H - 水平翻转")
    print("  V - 垂直翻转")
    print("\n亮度/对比度:")
    print("  + - 增加亮度")
    print("  - - 减少亮度")
    print("  [ - 降低对比度")
    print("  ] - 提高对比度")
    print("\n其他:")
    print("  I - 显示当前设置信息")
    print("  Q - 退出录制")
    print("="*50 + "\n")

# 创建保存帧的文件夹
os.makedirs(SAVE_FRAMES_DIR, exist_ok=True)

# 打开摄像头
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

# 视频编码器 & 写入器
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(SAVE_VIDEO_PATH, fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))

frame_count = 0
interval = 1.0 / FPS  # 每帧间隔时间
last_time = time.time()

print_controls()
print(f"开始录制 {FPS} FPS，按相应快捷键调整摄像头角度...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 控制严格6FPS
    now = time.time()
    if now - last_time < interval:
        continue
    last_time = now

    # 应用角度和图像处理调整
    processed_frame = apply_angle_adjustments(frame.copy())

    # 1. 写入视频
    out.write(processed_frame)

    # 2. 保存单帧截图
    frame_path = os.path.join(SAVE_FRAMES_DIR, f"frame_{frame_count:06d}.jpg")
    cv2.imwrite(frame_path, processed_frame)
    frame_count += 1

    # 显示信息
    info_text = f"Rotation: {rotation_angle}° | H-flip: {flip_horizontal} | V-flip: {flip_vertical} | Brightness: {brightness} | Contrast: {contrast:.1f}"
    cv2.putText(processed_frame, info_text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imshow("6FPS Recorder | Press 'I' for help | Press 'q' to quit", processed_frame)

    # 按键处理
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q') or key == 27:  # q 或 ESC 退出
        break
    elif key == ord('r') or key == ord('R'):  # 顺时针旋转 90°
        rotation_angle = (rotation_angle + 90) % 360
        print(f"✓ 旋转至 {rotation_angle}°")
    elif key == ord('l') or key == ord('L'):  # 逆时针旋转 90°
        rotation_angle = (rotation_angle - 90) % 360
        print(f"✓ 旋转至 {rotation_angle}°")
    elif key == ord('0'):  # 重置旋转角度
        rotation_angle = 0
        print("✓ 旋转角度已重置为 0°")
    elif key == ord('h') or key == ord('H'):  # 水平翻转
        flip_horizontal = not flip_horizontal
        print(f"✓ 水平翻转: {flip_horizontal}")
    elif key == ord('v') or key == ord('V'):  # 垂直翻转
        flip_vertical = not flip_vertical
        print(f"✓ 垂直翻转: {flip_vertical}")
    elif key == ord('+') or key == ord('='):  # 增加亮度
        brightness = min(brightness + 10, 100)
        print(f"✓ 亮度: {brightness}")
    elif key == ord('-') or key == ord('_'):  # 减少亮度
        brightness = max(brightness - 10, -100)
        print(f"✓ 亮度: {brightness}")
    elif key == ord('['):  # 降低对比度
        contrast = max(contrast - 0.1, 0.5)
        print(f"✓ 对比度: {contrast:.1f}")
    elif key == ord(']'):  # 提高对比度
        contrast = min(contrast + 0.1, 3.0)
        print(f"✓ 对比度: {contrast:.1f}")
    elif key == ord('i') or key == ord('I'):  # 显示帮助信息
        print_controls()

# 释放资源
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"录制结束！")
print(f"视频已保存：{SAVE_VIDEO_PATH}")
print(f"每帧截图保存在：{SAVE_FRAMES_DIR}，共 {frame_count} 帧")
print(f"\n最终设置信息:")
print(f"  旋转角度: {rotation_angle}°")
print(f"  水平翻转: {flip_horizontal}")
print(f"  垂直翻转: {flip_vertical}")
print(f"  亮度: {brightness}")
print(f"  对比度: {contrast:.1f}")