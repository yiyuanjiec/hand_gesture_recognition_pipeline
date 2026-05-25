import torch
import torch.nn as nn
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
        B, T, J, C = x.shape  # (B,8,21,4)

        x = x.view(B, T, J * C)

        x = self.embedding(x)

        out, _ = self.lstm(x)

        w = torch.softmax(self.attn(out), dim=1)
        out = torch.sum(w * out, dim=1)

        return self.fc(out)
def export_onnx(model_path="/home/spring/hand/hand_save_6fps/train_test/gesture_bilstm.pth",
                onnx_path="/home/spring/hand/hand_save_6fps/train_test/gesture.onnx",
                num_classes=13):

    device = torch.device("cpu")

    model = GestureModel(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    dummy_input = torch.randn(1, 8, 21, 4)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"}
        },
        opset_version=12
    )

    print("Exported to:", onnx_path)


if __name__ == "__main__":
    export_onnx()