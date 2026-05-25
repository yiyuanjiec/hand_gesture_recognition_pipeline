import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class GestureDataset(Dataset):
    def __init__(self, static_csv, dynamic_csv, window_size=8):

        self.window_size = window_size
        self.samples = []

        # =========================
        # 静态数据
        # =========================
        static_df = pd.read_csv(static_csv)

        static_labels = static_df.iloc[:, 0].values
        static_data = static_df.iloc[:, 1:].values.astype(np.float32)

        for i in range(len(static_df)):
            label = static_labels[i]

            frame = static_data[i].reshape(21, 2)

            window = np.repeat(frame[None, ...], window_size, axis=0)

            self.samples.append((window, label))

        # =========================
        # 动态数据
        # =========================
        dynamic_df = pd.read_csv(dynamic_csv)

        dynamic_labels = dynamic_df.iloc[:, 0].values
        dynamic_data = dynamic_df.iloc[:, 1:].values.astype(np.float32)

        grouped = {}

        for i in range(len(dynamic_df)):
            grouped.setdefault(dynamic_labels[i], []).append(dynamic_data[i])

        for label, seq in grouped.items():
            seq = np.array(seq).reshape(len(seq), 21, 2)

            if len(seq) < window_size:
                continue

            for i in range(len(seq) - window_size + 1):
                window = seq[i:i + window_size]
                self.samples.append((window, label))

        # label mapping
        labels = sorted(list(set([s[1] for s in self.samples])))
        self.label_map = {l:i for i,l in enumerate(labels)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        window, label = self.samples[idx]

        window = torch.tensor(window, dtype=torch.float32)  # (8,21,2)

        # Δ feature
        diff = torch.zeros_like(window)
        diff[1:] = window[1:] - window[:-1]

        x = torch.cat([window, diff], dim=-1)  # (8,21,4)

        y = torch.tensor(self.label_map[label], dtype=torch.long)

        return x, y
    
class GestureModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.embedding = nn.Linear(21 * 4, 128)

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.attn = nn.Linear(256, 1)

        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x: (B, 8, 21, 4)
        B, T, J, C = x.shape

        x = x.view(B, T, J * C)

        x = self.embedding(x)

        out, _ = self.lstm(x)

        w = torch.softmax(self.attn(out), dim=1)
        out = torch.sum(w * out, dim=1)

        return self.fc(out)    
def train(static_csv, dynamic_csv, epochs=50, batch_size=32, lr=1e-3):

        dataset = GestureDataset(static_csv, dynamic_csv)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = GestureModel(num_classes=len(dataset.label_map)).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        for epoch in range(epochs):

            total_loss = 0
            correct = 0
            total = 0

            for x, y in dataloader:
                x, y = x.to(device), y.to(device)

                pred = model(x)
                loss = criterion(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                _, p = torch.max(pred, 1)
                correct += (p == y).sum().item()
                total += y.size(0)

            print(f"Epoch {epoch+1}/{epochs}")
            print(f"Loss: {total_loss:.4f} Acc: {correct/total:.4f}")

        torch.save(model.state_dict(), "gesture_bilstm.pth")
        print("Saved -> gesture_bilstm.pth")
    
if __name__ == "__main__":
    train(
        static_csv="/home/spring/hand/data/21point/output_50.csv",
        dynamic_csv="/home/spring/hand/data/21point/dynamic_move.csv"
    )