import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from tqdm import tqdm


FILE = Path(__file__).resolve()
DEFAULT_MODEL = FILE.with_name("best.onnx")
INPUT_SIZE = (640, 640)
NC = 1
NKPT = 7
CLASS_NAMES = ["hand"]
STRIDES = np.array([8, 16, 32, 64], dtype=np.float32)
ANCHORS = np.array(
    [
        [[10, 13], [16, 30], [33, 23]],
        [[30, 61], [62, 45], [59, 119]],
        [[116, 90], [156, 198], [373, 326]],
    ],
    dtype=np.float32,
)
STRIDES = STRIDES[: len(ANCHORS)]


parser = argparse.ArgumentParser()
parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL), help="ONNX model path")
parser.add_argument("--source", type=str, default=None, help="camera index/video path, e.g. 0")
parser.add_argument("--img-path", type=str, default="./sample_ips.txt", help="image list txt for offline inference")
parser.add_argument("--dst-path", type=str, default="./sample_ops_onnxrt", help="offline output directory")
parser.add_argument("--conf-thres", type=float, default=0.25, help="confidence threshold")
parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
parser.add_argument("--kpt-thres", type=float, default=0.5, help="keypoint confidence threshold")
parser.add_argument("--draw-index", action="store_true", help="draw keypoint indices for debugging")
parser.add_argument("--providers", nargs="+", default=None, help="onnxruntime providers")
args = parser.parse_args()


palette = np.array(
    [
        [255, 128, 0],
        [255, 153, 51],
        [255, 178, 102],
        [230, 230, 0],
        [255, 153, 255],
        [153, 204, 255],
        [255, 102, 255],
        [255, 51, 255],
        [102, 178, 255],
        [51, 153, 255],
        [255, 153, 153],
        [255, 102, 102],
        [255, 51, 51],
        [153, 255, 153],
        [102, 255, 102],
        [51, 255, 51],
        [0, 255, 0],
        [0, 0, 255],
        [255, 0, 0],
        [255, 255, 255],
    ],
    dtype=np.uint8,
)

pose_kpt_color = np.array(
    [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [255, 0, 255],
        [0, 255, 255],
        [255, 128, 0],
    ],
    dtype=np.uint8,
)
radius = 4


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def xywh2xyxy(x):
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / (area1 + area2 - inter + 1e-6)


def nms_numpy(boxes, scores, iou_thres):
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thres]
    return np.array(keep, dtype=np.int64)


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]  # height, width
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, (r, r), (dw, dh)


def preprocess(img):
    resized, ratio, pad = letterbox(img, INPUT_SIZE)
    blob = resized[:, :, ::-1].astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(blob), img.shape[:2], ratio, pad


def make_session(model_path, providers=None):
    if providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = set(onnxruntime.get_available_providers())
        providers = [p for p in providers if p in available]
    try:
        session = onnxruntime.InferenceSession(model_path, providers=providers)
    except RuntimeError as e:
        if providers != ["CPUExecutionProvider"] and "CUDA" in str(e):
            print("warning: CUDA provider failed, fallback to CPUExecutionProvider")
            session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        else:
            raise
    return session, session.get_inputs()[0].name


def decode_outputs(outputs):
    decoded = []
    for i, out in enumerate(outputs):
        if out.ndim != 5:
            continue
        bs, na, ny, nx, no = out.shape
        assert bs == 1 and na == 3 and no == 6 + NKPT * 3, out.shape
        if i >= len(ANCHORS):
            raise ValueError("model has more output layers than configured anchors: {}".format(len(outputs)))

        yv, xv = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        grid = np.stack((xv, yv), axis=-1).reshape(1, 1, ny, nx, 2).astype(np.float32)
        anchor = ANCHORS[i].reshape(1, na, 1, 1, 2)
        stride = STRIDES[i]

        det = sigmoid(out[..., :6])
        xy = (det[..., 0:2] * 2.0 - 0.5 + grid) * stride
        wh = (det[..., 2:4] * 2.0) ** 2 * anchor
        obj_cls = det[..., 4:6]

        kpts = out[..., 6:].copy()
        kpts[..., 0::3] = (kpts[..., 0::3] * 2.0 - 0.5 + grid[..., 0:1]) * stride
        kpts[..., 1::3] = (kpts[..., 1::3] * 2.0 - 0.5 + grid[..., 1:2]) * stride
        kpts[..., 2::3] = sigmoid(kpts[..., 2::3])

        pred = np.concatenate((xy, wh, obj_cls, kpts), axis=-1)
        decoded.append(pred.reshape(-1, no))

    if decoded:
        return np.concatenate(decoded, axis=0)

    pred = outputs[0]
    return pred[0] if pred.ndim == 3 else pred


def post_process(outputs, img_shape, conf_thres=0.25, iou_thres=0.45):
    pred = decode_outputs(outputs)
    scores = pred[:, 4] * pred[:, 5]
    keep = scores > conf_thres
    if not keep.any():
        return np.zeros((0, 6 + NKPT * 3), dtype=np.float32)

    pred = pred[keep]
    scores = scores[keep]
    boxes = xywh2xyxy(pred[:, :4])
    keep = nms_numpy(boxes, scores, iou_thres)

    det = np.concatenate(
        (
            boxes[keep],
            scores[keep, None],
            np.zeros((len(keep), 1), dtype=np.float32),
            pred[keep, 6:],
        ),
        axis=1,
    )

    frame_h, frame_w, ratio, pad = img_shape
    gain = ratio[0]
    padw, padh = pad
    det[:, [0, 2]] -= padw
    det[:, [1, 3]] -= padh
    det[:, 6::3] -= padw
    det[:, 7::3] -= padh
    det[:, [0, 2, 6, 9, 12, 15, 18, 21, 24]] /= gain
    det[:, [1, 3, 7, 10, 13, 16, 19, 22, 25]] /= gain
    det[:, [0, 2]] = det[:, [0, 2]].clip(0, frame_w - 1)
    det[:, [1, 3]] = det[:, [1, 3]].clip(0, frame_h - 1)
    det[:, 6::3] = det[:, 6::3].clip(0, frame_w - 1)
    det[:, 7::3] = det[:, 7::3].clip(0, frame_h - 1)
    return det


def plot_skeleton_kpts(im, kpts, kpt_thres=0.5, steps=3, draw_index=False):
    num_kpts = len(kpts) // steps
    for kid in range(num_kpts):
        r, g, b = pose_kpt_color[kid % len(pose_kpt_color)]
        x_coord, y_coord = kpts[steps * kid], kpts[steps * kid + 1]
        conf = kpts[steps * kid + 2]
        if conf > kpt_thres:
            cv2.circle(im, (int(x_coord), int(y_coord)), radius, (int(b), int(g), int(r)), -1)
            if draw_index:
                cv2.putText(im, str(kid + 1), (int(x_coord) + 4, int(y_coord) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def draw_detections(img, det, kpt_thres=0.5, draw_index=False):
    for row in det:
        x1, y1, x2, y2, score, cls = row[:6]
        kpts = row[6:]
        color = (0, 255, 0)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = "{} {:.2f}".format(CLASS_NAMES[int(cls)], score)
        cv2.putText(img, label, (int(x1), max(0, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        plot_skeleton_kpts(img, kpts, kpt_thres=kpt_thres, draw_index=draw_index)
    return img


def infer_frame(session, input_name, frame, conf_thres, iou_thres):
    blob, shape, ratio, pad = preprocess(frame)
    outputs = session.run(None, {input_name: blob})
    return post_process(outputs, (shape[0], shape[1], ratio, pad), conf_thres=conf_thres, iou_thres=iou_thres)


def run_camera():
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("failed to open source: {}".format(args.source))

    session, input_name = make_session(args.model_path, args.providers)
    print("model: {}".format(args.model_path))
    print("source: {}  providers: {}".format(args.source, session.get_providers()))
    print("press q or ESC to quit")

    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        det = infer_frame(session, input_name, frame, args.conf_thres, args.iou_thres)
        frame = draw_detections(frame, det, kpt_thres=args.kpt_thres, draw_index=args.draw_index)

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, "FPS: {:.1f}".format(fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("YOLO Pose ONNX", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image_list():
    os.makedirs(args.dst_path, exist_ok=True)
    session, input_name = make_session(args.model_path, args.providers)
    img_file_list = [x.strip() for x in open(args.img_path) if x.strip()]
    for img_file in tqdm(img_file_list):
        img = cv2.imread(img_file)
        if img is None:
            print("warning: failed to read {}".format(img_file))
            continue
        det = infer_frame(session, input_name, img, args.conf_thres, args.iou_thres)
        out = draw_detections(img, det, kpt_thres=args.kpt_thres, draw_index=args.draw_index)
        dst_file = os.path.join(args.dst_path, os.path.basename(img_file))
        cv2.imwrite(dst_file, out)


def main():
    if args.source is not None:
        run_camera()
    else:
        run_image_list()


if __name__ == "__main__":
    main()
