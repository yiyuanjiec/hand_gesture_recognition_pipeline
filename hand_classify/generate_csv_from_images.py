import os
import csv
import copy
import cv2 as cv
import numpy as np
import mediapipe as mp

# =============================
# 配置路径
# =============================
image_folder = "/home/spring/hand/hand_save_6fps/image"   # 图片文件夹
csv_output = "/home/spring/hand/data/21point/wave6.csv"
label = 12

# =============================
# 关键点预处理（与你训练一致）
# =============================
def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    # 转相对坐标
    base_x, base_y = temp_landmark_list[0][0], temp_landmark_list[0][1]

    for i in range(len(temp_landmark_list)):
        temp_landmark_list[i][0] -= base_x
        temp_landmark_list[i][1] -= base_y

    # 归一化
    max_value = max(
        abs(num)
        for point in temp_landmark_list
        for num in point
    )

    if max_value == 0:
        return None

    for i in range(len(temp_landmark_list)):
        temp_landmark_list[i][0] /= max_value
        temp_landmark_list[i][1] /= max_value

    # 展平为42维
    return np.array(temp_landmark_list, dtype=np.float32).flatten()

# =============================
# 提取关键点
# =============================
def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    for landmark in landmarks.landmark:
        x = min(int(landmark.x * image_width), image_width - 1)
        y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point.append([x, y])

    return landmark_point

# =============================
# 主程序
# =============================
def main():
    mp_hands = mp.solutions.hands

    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.7
    )

    image_files = [
        f for f in os.listdir(image_folder)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    # ======================
    # 【修复】按文件名数字排序
    # ======================
    image_files.sort(key=lambda x: int(''.join(filter(str.isdigit, x))))

    count = 0

    with open(csv_output, 'w', newline='') as f:
        writer = csv.writer(f)

        for img_name in image_files:
            img_path = os.path.join(image_folder, img_name)

            image = cv.imread(img_path)

            if image is None:
                print(f"无法读取: {img_name}")
                continue

            rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)

            results = hands.process(rgb_image)

            if results.multi_hand_landmarks is None:
                print(f"未检测到手: {img_name}")
                continue

            hand_landmarks = results.multi_hand_landmarks[0]

            landmark_list = calc_landmark_list(image, hand_landmarks)

            processed = pre_process_landmark(landmark_list)

            if processed is None:
                print(f"归一化失败: {img_name}")
                continue

            # 第一列标签
            row = [label] + processed.tolist()

            writer.writerow(row)

            count += 1
            print(f"已处理 {count}: {img_name}")

    print(f"\n完成，共生成 {count} 条数据")
    print(f"CSV保存至: {csv_output}")

if __name__ == "__main__":
    main()