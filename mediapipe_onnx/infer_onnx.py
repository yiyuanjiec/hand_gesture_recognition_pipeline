import json
import numpy as np
import onnxruntime as ort


MODEL_PATH = "best_model.onnx"
LABEL_MAP = "label_map.json"


def preprocess(kp):
    kp = np.array(kp, dtype=np.float32)

    # 如果输入是(21,2)，补置信度
    if kp.shape[1] == 2:
        conf = np.ones((21, 1), dtype=np.float32)
        kp = np.concatenate([kp, conf], axis=1)

    # 归一化
    kp[:, :2] -= kp[0, :2]

    scale = np.max(np.linalg.norm(kp[:, :2], axis=1))
    kp[:, :2] /= (scale + 1e-6)

    return kp[np.newaxis, :, :].astype(np.float32)


def predict(kp):
    with open(LABEL_MAP, "r") as f:
        label_map = json.load(f)

    idx_to_label = {
        v: k for k, v in label_map.items()
    }

    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    x = preprocess(kp)

    output = session.run(
        [output_name],
        {input_name: x}
    )[0]

    pred = np.argmax(output, axis=1)[0]

    return idx_to_label[pred]


if __name__ == "__main__":
    sample = np.random.rand(21, 3)

    result = predict(sample)

    print("预测结果:", result)