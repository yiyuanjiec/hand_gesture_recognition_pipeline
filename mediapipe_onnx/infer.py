import json
import numpy as np
import torch

from model import KeyPointClassifier


def preprocess(kp):
    kp = np.array(kp, dtype=np.float32)

    # 若输入是(21,2)
    if kp.shape[1] == 2:
        conf = np.ones((21, 1), dtype=np.float32)
        kp = np.concatenate([kp, conf], axis=1)

    kp[:, :2] -= kp[0, :2]

    scale = np.max(np.linalg.norm(kp[:, :2], axis=1))
    kp[:, :2] /= (scale + 1e-6)

    return torch.tensor(kp).unsqueeze(0)


def predict(kp):
    with open("label_map.json", "r") as f:
        label_map = json.load(f)

    idx_to_label = {
        v: k for k, v in label_map.items()
    }

    model = KeyPointClassifier(len(label_map))
    model.load_state_dict(
        torch.load("best_model.pth", map_location="cpu")
    )

    model.eval()

    x = preprocess(kp)

    with torch.no_grad():
        output = model(x)
        pred = output.argmax(1).item()

    return idx_to_label[pred]


if __name__ == "__main__":
    sample = np.random.rand(21, 3)

    result = predict(sample)

    print("预测结果:", result)