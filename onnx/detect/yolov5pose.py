import cv2
import numpy as np
import os
import argparse
import onnxruntime as ort
from glob import glob


# =========================
# ✋ 7个手部关键点定义
# =========================
KPT_NAMES = [
    "wrist",
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
    "palm_center"
]

SKELETON = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5),
    (0, 6),
    (2, 6),
    (3, 6)
]


# =========================
# preprocess
# =========================
def preprocess(img, img_size):
    h, w = img.shape[:2]

    img_resized = cv2.resize(img, (img_size, img_size))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img = img_rgb.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)

    return img, (h, w)


# =========================
# draw keypoints
# =========================
def draw_kpts(img, kpts, conf_thres=0.5):
    for i, (x, y, c) in enumerate(kpts):
        if c < conf_thres:
            continue
        x, y = int(x), int(y)
        cv2.circle(img, (x, y), 4, (0, 255, 0), -1)
        cv2.putText(img, str(i), (x+2, y+2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

    for a, b in SKELETON:
        if kpts[a][2] > conf_thres and kpts[b][2] > conf_thres:
            x1, y1 = int(kpts[a][0]), int(kpts[a][1])
            x2, y2 = int(kpts[b][0]), int(kpts[b][1])
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

    return img


# =========================
# inference
# =========================
def infer(session, img):
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: img})
    return outputs


# =========================
# postprocess (核心修复版本)
# =========================
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def postprocess(outputs, conf_thres=0.3):
    """
    outputs: 3个head（P3/P4/P5）
    每个shape类似:
    (1, H, W, (5 + cls + kpts))
    """

    detections = []

    # =========================
    # 逐个 head decode
    # =========================
    for out in outputs:

        out = out[0]  # remove batch

        h, w, c = out.shape

        # YOLO grid decode
        for i in range(h):
            for j in range(w):

                pred = out[i, j]

                obj = sigmoid(pred[4])

                if obj < conf_thres:
                    continue

                cls_score = sigmoid(pred[5])
                score = obj * cls_score

                if score < conf_thres:
                    continue

                # =========================
                # bbox
                # =========================
                x = sigmoid(pred[0])
                y = sigmoid(pred[1])
                bw = sigmoid(pred[2])
                bh = sigmoid(pred[3])

                # =========================
                # 7 keypoints (21 values)
                # =========================
                kpts = []
                kpt = pred[6:]

                for k in range(7):
                    kx = sigmoid(kpt[k*3])
                    ky = sigmoid(kpt[k*3+1])
                    kc = sigmoid(kpt[k*3+2])
                    kpts.append((kx, ky, kc))

                detections.append([x, y, bw, bh, score, kpts])

    return detections

# =========================
# image inference
# =========================
def run_image(session, path, img_size):

    img = cv2.imread(path)
    inp, orig = preprocess(img, img_size)

    outputs = infer(session, inp)
    results = postprocess(outputs, orig, img_size)

    for bbox, conf, kpts in results:
        x1, y1, x2, y2 = map(int, bbox)

        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        img = draw_kpts(img, kpts)

    cv2.imshow("hand pose", img)
    cv2.waitKey(0)


# =========================
# folder batch
# =========================
def run_folder(session, folder, img_size):

    imgs = glob(os.path.join(folder, "*.jpg"))

    for p in imgs:
        img = cv2.imread(p)
        inp, orig = preprocess(img, img_size)

        outputs = infer(session, inp)
        results = postprocess(outputs, orig, img_size)

        for bbox, conf, kpts in results:
            x1, y1, x2, y2 = map(int, bbox)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            img = draw_kpts(img, kpts)

        cv2.imshow("batch", img)
        cv2.waitKey(1)


# =========================
# camera
# =========================
def run_camera(session, img_size):

    cap = cv2.VideoCapture(0)

    while True:
        ret, img = cap.read()
        if not ret:
            break

        inp, orig = preprocess(img, img_size)

        outputs = infer(session, inp)
        results = postprocess(outputs, orig, img_size)

        for bbox, conf, kpts in results:
            x1, y1, x2, y2 = map(int, bbox)

            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
            img = draw_kpts(img, kpts)

        cv2.imshow("camera", img)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# =========================
# main
# =========================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolov5pose.onnx")
    parser.add_argument("--source", type=str, default="camera")
    parser.add_argument("--img-size", type=int, default=640)

    opt = parser.parse_args()

    session = ort.InferenceSession(
        opt.model,
        providers=["CPUExecutionProvider"]
    )

    if opt.source == "camera":
        run_camera(session, opt.img_size)

    elif os.path.isdir(opt.source):
        run_folder(session, opt.source, opt.img_size)

    else:
        run_image(session, opt.source, opt.img_size)