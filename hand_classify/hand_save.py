import cv2
import os
import time

# ===================== 配置参数 =====================
FPS = 6               # 固定6帧每秒
FRAME_WIDTH = 320      # 画面宽度
FRAME_HEIGHT = 320    # 画面高度
SAVE_FRAMES_DIR = "/home/spring/hand/hand_save_6fps/image   "  # 每帧截图保存文件夹
SAVE_VIDEO_PATH = "/home/spring/hand/hand_save_6fps/video/record_6fps.mp4"  # 输出视频路径
# ====================================================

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

print(f"开始录制 {FPS} FPS，按 q 退出录制...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 控制严格6FPS
    now = time.time()
    if now - last_time < interval:
        continue
    last_time = now

    # 1. 写入视频
    out.write(frame)

    # 2. 保存单帧截图
    frame_path = os.path.join(SAVE_FRAMES_DIR, f"frame_{frame_count:06d}.jpg")
    cv2.imwrite(frame_path, frame)
    frame_count += 1

    # 显示画面
    cv2.imshow("6FPS Recorder | Press q to quit", frame)

    # 按 q 或 ESC 退出
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

# 释放资源
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"录制结束！")
print(f"视频已保存：{SAVE_VIDEO_PATH}")
print(f"每帧截图保存在：{SAVE_FRAMES_DIR}，共 {frame_count} 帧")