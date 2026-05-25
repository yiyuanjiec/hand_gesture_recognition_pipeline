import cv2
import os
from datetime import datetime

# 创建保存目录
save_dir = "/home/spring/hand/image2/image3"
os.makedirs(save_dir, exist_ok=True)

# 打开摄像头（0是默认摄像头）
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

print("按 's' 拍照，按 'q' 退出")

while True:
    ret, frame = cap.read()
    if not ret:
        print("读取画面失败")
        break

    # 显示预览
    cv2.imshow("Camera Preview", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        # 生成时间戳文件名
        filename = datetime.now().strftime("%Y%m%d_%H%M%S.jpg")
        filepath = os.path.join(save_dir, filename)

        # 保存图片
        cv2.imwrite(filepath, frame)
        print(f"已保存: {filepath}")

    elif key == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()