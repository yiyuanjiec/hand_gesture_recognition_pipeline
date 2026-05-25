import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import HandGestureDataset
from model import KeyPointClassifier


# =====================
# 配置
# =====================
JSON_PATH = "data/train.json"
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3


def evaluate(model, loader, device):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for kp, label in loader:
            kp = kp.to(device)
            label = label.to(device)

            outputs = model(kp)
            loss = criterion(outputs, label)

            total_loss += loss.item()

            pred = outputs.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)

    acc = 100 * correct / total
    loss = total_loss / len(loader)

    return loss, acc


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dataset = HandGestureDataset(JSON_PATH)

    # 保存类别映射
    with open("label_map.json", "w") as f:
        json.dump(dataset.label_map, f, indent=4)

    num_classes = len(dataset.label_map)

    # 划分训练/验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = KeyPointClassifier(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    best_acc = 0

    print(f"类别数: {num_classes}")
    print(f"总样本数: {len(dataset)}")
    print("开始训练...\n")

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for kp, label in train_loader:
            kp = kp.to(device)
            label = label.to(device)

            outputs = model(kp)

            loss = criterion(outputs, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            pred = outputs.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        train_acc = 100 * correct / total
        train_loss = total_loss / len(train_loader)

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            device
        )

        print(
            f"Epoch {epoch+1:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                model.state_dict(),
                "best_model.pth"
            )

    print(f"\n训练完成，最佳验证精度: {best_acc:.2f}%")


if __name__ == "__main__":
    main()