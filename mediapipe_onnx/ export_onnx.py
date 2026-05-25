import torch
import json

from model import KeyPointClassifier


MODEL_PATH = "best_model.pth"
ONNX_PATH = "best_model.onnx"
LABEL_MAP = "label_map.json"


def main():
    with open(LABEL_MAP, "r") as f:
        label_map = json.load(f)

    num_classes = len(label_map)

    model = KeyPointClassifier(num_classes)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu")
    )

    model.eval()

    dummy_input = torch.randn(1, 21, 3)

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )

    print(f"ONNX模型已保存: {ONNX_PATH}")


if __name__ == "__main__":
    main() 