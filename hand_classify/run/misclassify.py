import numpy as np
import pandas as pd
import onnxruntime as ort
import csv
import os

# ===================== 配置 =====================
csv_path = "/home/spring/hand/data/21point/all1.csv"
onnx_model_path = "/home/spring/hand/hand_classify/model/keypoint_classifier_rock.onnx"
save_csv_path = "/home/spring/hand/hand_classify/run/misclassified_onnx.csv"

NUM_CLASSES = 13
FEATURES = 42

class_names = [
    "no_gesture", "fist", "like", "middle_finger", "mute", "ok",
    "palm", "peace", "call", "heart", "left", "right", "rock"
]

os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)

# ===================== 读取数据 =====================
X = np.loadtxt(
    csv_path,
    delimiter=",",
    dtype=np.float32,
    usecols=list(range(1, FEATURES + 1))
)

y = np.loadtxt(
    csv_path,
    delimiter=",",
    dtype=np.int32,
    usecols=(0)
)

print(f"数据加载完成: X={X.shape}, y={y.shape}")

# ===================== ONNX Runtime =====================
session = ort.InferenceSession(onnx_model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("ONNX input:", session.get_inputs()[0].shape)
print("ONNX output:", session.get_outputs()[0].shape)

# ===================== 推理 =====================
y_pred_list = []
y_prob_list = []

for i in range(len(X)):
    x = X[i].reshape(1, 1, 1, FEATURES).astype(np.float32)

    outputs = session.run([output_name], {input_name: x})
    prob = outputs[0][0]

    pred = int(np.argmax(prob))

    y_pred_list.append(pred)
    y_prob_list.append(np.max(prob))

y_pred = np.array(y_pred_list)
y_prob = np.array(y_prob_list)

# ===================== 统计误分类 =====================
mis_idx = np.where(y_pred != y)[0]

print(f"\n总样本数: {len(y)}")
print(f"误分类数: {len(mis_idx)}")
print(f"准确率: {(len(y) - len(mis_idx)) / len(y):.4f}")

# ===================== 写 CSV（修复行号对齐） =====================
with open(save_csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(
        ["index", "true_label", "pred_label", "confidence"]
        + [f"f{i}" for i in range(FEATURES)]
    )

    for idx in mis_idx:

        # ✅ 关键修复：对齐原CSV真实行号（从1开始 + header偏移）
        csv_row_index = int(idx) + 1

        writer.writerow(
            [
                csv_row_index,   # ✅ 已对齐CSV行号
                class_names[y[idx]],
                class_names[y_pred[idx]],
                float(y_prob[idx])
            ]
            + X[idx].tolist()
        )

print(f"\n✅ 误分类结果已保存: {save_csv_path}")

# ===================== Top错误统计 =====================
from collections import Counter

pairs = Counter()
for idx in mis_idx:
    pairs[(class_names[y[idx]], class_names[y_pred[idx]])] += 1

print("\n【Top误分类对】")
for k, v in pairs.most_common(10):
    print(f"{k[0]} → {k[1]} : {v}")