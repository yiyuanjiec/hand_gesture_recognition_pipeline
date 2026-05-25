import json
import numpy as np
import torch
from torch.utils.data import Dataset


class HandGestureDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path, "r") as f:
            self.data = json.load(f)

        self.samples = []

        # 自动提取所有类别
        all_labels = set()
        for sample in self.data.values():
            all_labels.update(sample["labels"])

        self.label_map = {
            label: idx
            for idx, label in enumerate(sorted(all_labels))
        }

        # 构造训练样本
        for sample in self.data.values():
            labels = sample["labels"]
            landmarks = sample["hand_landmarks"]

            for hand_kp, label in zip(landmarks, labels):
                self.samples.append(
                    (hand_kp, self.label_map[label])
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        kp, label = self.samples[idx]

        kp = np.array(kp, dtype=np.float32)   # (21,2)

        # 添加 confidence=1
        conf = np.ones((21, 1), dtype=np.float32)
        kp = np.concatenate([kp, conf], axis=1)   # (21,3)

        # 只归一化 x,y
        kp[:, :2] = kp[:, :2] - kp[0, :2]

        scale = np.max(np.linalg.norm(kp[:, :2], axis=1))
        kp[:, :2] = kp[:, :2] / (scale + 1e-6)

        return torch.tensor(kp), torch.tensor(label)