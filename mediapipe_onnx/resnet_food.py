import os
import glob
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==================================================
# Device
# ==================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ==================================================
# Dataset
# ==================================================
class FoodDataset(Dataset):
    def __init__(self, files, train=True):
        self.files = files
        self.train = train

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.RandomResizedCrop(128, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.1),
                transforms.RandomRotation(20),
                transforms.ColorJitter(
                    brightness=0.25,
                    contrast=0.25,
                    saturation=0.25,
                    hue=0.05
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.08, 0.08),
                    shear=10
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        if self.train:
            label = int(os.path.basename(path).split("_")[0])
            return img, label
        else:
            img_id = int(os.path.splitext(os.path.basename(path))[0])
            return img, img_id


# ==================================================
# File paths
# ==================================================
train_files = glob.glob("food/training/*.jpg")
val_files   = glob.glob("food/validation/*.jpg")
test_files  = sorted(
    glob.glob("food/testing/*.jpg"),
    key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
)

# ==================================================
# DataLoader
# ==================================================
train_loader = DataLoader(
    FoodDataset(train_files, train=True),
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    FoodDataset(val_files, train=True),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    FoodDataset(test_files, train=False),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# ==================================================
# ResNet18
# ==================================================
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride,
            padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7,
            stride=2, padding=3,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Linear(512, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def _make_layer(self, in_c, out_c, blocks, stride):
        layers = []
        layers.append(BasicBlock(in_c, out_c, stride))
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.gap(x)
        x = torch.flatten(x, 1)

        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# ==================================================
# Model
# ==================================================
model = ResNet18(num_classes=11).to(device)

# Label Smoothing
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# AdamW + L2
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=5e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# ==================================================
# Train
# ==================================================
epochs = 120
patience = 8
best_acc = 0
wait = 0
best_weights = copy.deepcopy(model.state_dict())

train_loss_list = []
val_loss_list = []
train_acc_list = []
val_acc_list = []

for epoch in range(epochs):
    # ------------------------------
    # Train
    # ------------------------------
    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(imgs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_acc = correct / total

    # ------------------------------
    # Validation
    # ------------------------------
    model.eval()

    running_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = running_loss / len(val_loader)
    val_acc = correct / total

    scheduler.step(val_acc)

    train_loss_list.append(train_loss)
    val_loss_list.append(val_loss)
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

    print(
        f"Epoch {epoch+1:02d} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_acc:.4f} | "
        f"Val Loss {val_loss:.4f} | "
        f"Val Acc {val_acc:.4f}"
    )

    # EarlyStopping
    if val_acc > best_acc:
        best_acc = val_acc
        wait = 0
        best_weights = copy.deepcopy(model.state_dict())
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping")
            break

# Load best model
model.load_state_dict(best_weights)

# ==================================================
# Plot Loss / Accuracy
# ==================================================
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(train_loss_list, label="Train Loss")
plt.plot(val_loss_list, label="Val Loss")
plt.title("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_acc_list, label="Train Acc")
plt.plot(val_acc_list, label="Val Acc")
plt.title("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()

# ==================================================
# Confusion Matrix
# ==================================================
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)

        outputs = model(imgs)
        preds = outputs.argmax(dim=1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(11))
)
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix")
plt.show()

# ==================================================
# CSV Submission
# ==================================================
results = []

with torch.no_grad():
    for imgs, ids in test_loader:
        imgs = imgs.to(device)

        outputs = model(imgs)
        preds = outputs.argmax(dim=1).cpu().numpy()

        for i, p in zip(ids.numpy(), preds):
            results.append([i, p])

submission = pd.DataFrame(
    results,
    columns=["Id", "Category"]
)

submission.to_csv("submission.csv", index=False)
print("submission.csv saved")