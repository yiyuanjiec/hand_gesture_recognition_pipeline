#!/usr/bin/env python3
"""Hand detection, 21-landmark estimation, and gesture classification.

Dependencies:
    pip install onnxruntime opencv-python numpy

For GPU inference, install onnxruntime-gpu instead of onnxruntime and pass
--device cuda. The script falls back to CPU if CUDA is unavailable.
"""

import argparse
import ast
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


# Gesture class order used to train hand_classify.onnx.
GESTURE_LABELS = {
    0: "no_gesture",
    1: "fist",
    2: "like",
    3: "middle_finger",
    4: "mute",
    5: "ok",
    6: "palm",
    7: "peace",
    8: "call",
    9: "heart",
    10: "right",
    11: "left",
    12: "rock",
}

# MediaPipe's standard 21-point topology.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _fixed_int(value) -> Optional[int]:
    return int(value) if isinstance(value, (int, np.integer)) and value > 0 else None


class OnnxModel:
    def __init__(self, model_path: str, device: str = "cpu", debug: bool = False):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        available = ort.get_available_providers()
        providers = []
        if device == "cuda" and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        elif device == "cuda":
            print("[WARN] CUDAExecutionProvider is unavailable; using CPU.")
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.inputs = self.session.get_inputs()
        self.outputs = self.session.get_outputs()
        self.input_name = self.inputs[0].name
        self.output_names = [x.name for x in self.outputs]
        self.debug = debug
        self._printed_runtime_shapes = False
        if debug:
            print(f"[MODEL] {path}")
            print("  providers:", self.session.get_providers())
            print("  inputs:", [(x.name, x.shape, x.type) for x in self.inputs])
            print("  outputs:", [(x.name, x.shape, x.type) for x in self.outputs])

    def infer(self, tensor: np.ndarray) -> List[np.ndarray]:
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        if self.debug and not self._printed_runtime_shapes:
            print(f"[RUNTIME] input {self.input_name}: {tensor.shape}; outputs: "
                  f"{[(n, x.shape) for n, x in zip(self.output_names, outputs)]}")
            self._printed_runtime_shapes = True
        return outputs


def letterbox(image: np.ndarray, new_shape: Tuple[int, int], color=(114, 114, 114)):
    """Resize with unchanged aspect ratio; return image, ratio, (left, top)."""
    h, w = image.shape[:2]
    nh, nw = new_shape
    ratio = min(nw / w, nh / h)
    rw, rh = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    dw, dh = nw - rw, nh - rh
    left, top = int(round(dw / 2 - 0.1)), int(round(dh / 2 - 0.1))
    right, bottom = dw - left, dh - top
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
    return padded, ratio, (left, top)


def box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    inter = np.prod(np.maximum(rb - lt, 0.0), axis=1)
    a = np.prod(np.maximum(box[2:] - box[:2], 0.0))
    b = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0.0), axis=1)
    return inter / np.maximum(a + b - inter, 1e-7)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[box_iou_one_to_many(boxes[i], boxes[rest]) <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class HandDetector(OnnxModel):
    """YOLOv5Pose detector supporting raw feature heads and decoded predictions."""
    def __init__(self, model_path: str, input_size: int, conf_thres: float,
                 iou_thres: float, max_hands: int, anchors: Sequence[Sequence[float]],
                 num_keypoints: int = 7, device: str = "cpu", debug: bool = False):
        super().__init__(model_path, device, debug)
        shape = self.inputs[0].shape
        self.in_h = _fixed_int(shape[-2]) or input_size
        self.in_w = _fixed_int(shape[-1]) or input_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.max_hands = max_hands
        self.num_keypoints = num_keypoints
        a = np.asarray(anchors, dtype=np.float32)
        if a.shape != (3, 6):
            raise ValueError("--det_anchors must contain 3 groups of 6 numbers")
        self.anchors = a.reshape(3, 3, 2)

    def _decode_raw_heads(self, outputs: List[np.ndarray]) -> np.ndarray:
        """Decode YOLOv5 heads. Tune anchors/format if the export was customized."""
        heads = sorted([x for x in outputs if x.ndim == 4],
                       key=lambda x: x.shape[-2] * x.shape[-1], reverse=True)
        if not heads:
            raise ValueError("No 4-D YOLO feature heads found")
        decoded = []
        for level, out in enumerate(heads):
            if level >= len(self.anchors):
                break
            _, channels, gh, gw = out.shape
            na = 3
            if channels % na:
                raise ValueError(f"Raw head channels {channels} are not divisible by {na}")
            no = channels // na
            expected_min = 6 + self.num_keypoints * 3
            if no < expected_min:
                raise ValueError(f"Per-anchor width {no} < expected {expected_min}")
            p = out.reshape(1, na, no, gh, gw).transpose(0, 1, 3, 4, 2)[0]
            yy, xx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            grid = np.stack((xx, yy), axis=-1)[None].astype(np.float32)
            stride_xy = np.array([self.in_w / gw, self.in_h / gh], np.float32)
            xy = (sigmoid(p[..., 0:2]) * 2.0 - 0.5 + grid) * stride_xy
            wh = (sigmoid(p[..., 2:4]) * 2.0) ** 2 * self.anchors[level, :, None, None]
            obj = sigmoid(p[..., 4:5])
            cls = sigmoid(p[..., 5:6])  # This model has one hand class.
            kraw = p[..., 6:6 + self.num_keypoints * 3].reshape(na, gh, gw,
                                                                 self.num_keypoints, 3)
            # Standard YOLOv5Pose raw-keypoint decode. Customized exports may differ.
            kxy = (kraw[..., :2] * 2.0 - 0.5 + grid[..., None, :]) * stride_xy
            kc = sigmoid(kraw[..., 2:3])
            row = np.concatenate((xy, wh, obj, cls,
                                  np.concatenate((kxy, kc), axis=-1).reshape(na, gh, gw, -1)),
                                 axis=-1)
            decoded.append(row.reshape(-1, row.shape[-1]))
        return np.concatenate(decoded, axis=0)

    def _select_decoded_output(self, outputs: List[np.ndarray]) -> np.ndarray:
        candidates = []
        min_width = 6 + self.num_keypoints * 3
        for out in outputs:
            x = np.asarray(out)
            if x.ndim == 3 and x.shape[0] == 1:
                x = x[0]
            if x.ndim == 2:
                if x.shape[0] <= 128 and x.shape[1] > x.shape[0] and x.shape[0] >= min_width:
                    x = x.T
                if x.shape[1] >= min_width:
                    candidates.append(x)
        if not candidates:
            shapes = [x.shape for x in outputs]
            raise ValueError(f"Cannot identify decoded detector output; output shapes={shapes}")
        return max(candidates, key=lambda x: x.shape[0])

    def detect(self, image: np.ndarray):
        padded, ratio, (pad_x, pad_y) = letterbox(image, (self.in_h, self.in_w))
        tensor = padded[:, :, ::-1].transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
        outputs = self.infer(tensor)
        pred = self._decode_raw_heads(outputs) if any(x.ndim == 4 for x in outputs) \
            else self._select_decoded_output(outputs)
        if pred.shape[1] < 6:
            raise ValueError(f"Invalid detector prediction shape: {pred.shape}")
        # Expected layout: xywh, objectness, class confidence(s), then 7*(x,y,conf).
        kpt_width = self.num_keypoints * 3
        kpt_start = pred.shape[1] - kpt_width
        if kpt_start < 6:
            raise ValueError(f"Detector row width cannot contain keypoints: {pred.shape}")
        class_scores = pred[:, 5:kpt_start]
        score = pred[:, 4] * (class_scores.max(axis=1) if class_scores.size else 1.0)
        valid = np.isfinite(pred).all(axis=1) & (score >= self.conf_thres)
        pred, score = pred[valid], score[valid]
        if not len(pred):
            return []
        boxes = np.empty((len(pred), 4), np.float32)
        boxes[:, :2] = pred[:, :2] - pred[:, 2:4] / 2
        boxes[:, 2:] = pred[:, :2] + pred[:, 2:4] / 2
        keep = nms(boxes, score, self.iou_thres)[:self.max_hands]
        h, w = image.shape[:2]
        results = []
        for i in keep:
            box = boxes[i].copy()
            box[[0, 2]] = (box[[0, 2]] - pad_x) / ratio
            box[[1, 3]] = (box[[1, 3]] - pad_y) / ratio
            box[[0, 2]] = np.clip(box[[0, 2]], 0, w - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, h - 1)
            kpts = pred[i, kpt_start:kpt_start + kpt_width].reshape(-1, 3).copy()
            kpts[:, 0] = np.clip((kpts[:, 0] - pad_x) / ratio, 0, w - 1)
            kpts[:, 1] = np.clip((kpts[:, 1] - pad_y) / ratio, 0, h - 1)
            results.append({"box": box, "score": float(score[i]), "keypoints7": kpts})
        return results


def crop_hand_roi(image: np.ndarray, box: np.ndarray, scale: float):
    h, w = image.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = max(2.0, box[2] - box[0]), max(2.0, box[3] - box[1])
    # Square crop avoids geometric distortion of MediaPipe's hand input.
    side = max(bw, bh) * scale
    x1, y1 = max(0, int(math.floor(cx - side / 2))), max(0, int(math.floor(cy - side / 2)))
    x2, y2 = min(w, int(math.ceil(cx + side / 2))), min(h, int(math.ceil(cy + side / 2)))
    if x2 <= x1 or y2 <= y1:
        return None, None
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def estimate_rotation_from_keypoints7(
        keypoints7: np.ndarray, kpt_conf: float) -> Optional[float]:
    """Return the OpenCV rotation that aligns wrist -> middle MCP with ROI +Y."""
    kpts = np.asarray(keypoints7, dtype=np.float32)
    if kpts.ndim != 2 or kpts.shape[0] < 5 or kpts.shape[1] < 3:
        return None

    # This detector's seven points are a subset of the MediaPipe hand landmarks:
    # keypoints7[0] = hand landmark 0 (wrist)
    # keypoints7[4] = hand landmark 9 (middle finger MCP)
    # In particular, keypoints7[2] is thumb MCP and must not be used here.
    if (not np.isfinite(kpts[[0, 4], :3]).all() or
            kpts[0, 2] < kpt_conf or kpts[4, 2] < kpt_conf):
        return None

    wrist = kpts[0, :2]
    middle_mcp = kpts[4, :2]
    dx = float(middle_mcp[0] - wrist[0])
    dy = float(middle_mcp[1] - wrist[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None

    current_angle = math.degrees(math.atan2(dy, dx))
    target_angle = 90.0
    # MediaPipe's +90-degree target is the mathematical +Y direction. In image
    # coordinates that is ROI -Y (up). OpenCV transforms a vector angle as
    # output_angle = current_angle - rotation, so solving
    # current_angle - rotation = -target_angle gives the rotation below.
    return current_angle + target_angle


def crop_hand_roi_mediapipe_like(
        image: np.ndarray, box: np.ndarray, keypoints7: np.ndarray,
        roi_scale: float, kpt_conf: float, shift_y: float = -0.5):
    """Create a rotated square hand ROI and its ROI-to-image affine map."""
    rotation = estimate_rotation_from_keypoints7(keypoints7, kpt_conf)
    if rotation is None:
        return None, None, {"reason": "rotation unavailable"}

    box = np.asarray(box, dtype=np.float32).reshape(-1)
    if box.size < 4 or not np.isfinite(box[:4]).all():
        return None, None, {"reason": "invalid box"}
    cx = float((box[0] + box[2]) / 2.0)
    cy = float((box[1] + box[3]) / 2.0)
    bw = float(box[2] - box[0])
    bh = float(box[3] - box[1])
    if bw <= 1.0 or bh <= 1.0 or not np.isfinite(roi_scale) or roi_scale <= 0:
        return None, None, {"reason": "invalid box"}

    # RectTransformationCalculator shifts using the pre-scale rectangle, then
    # applies square_long and scale_x/scale_y to obtain the output rectangle.
    base_side = max(bw, bh)
    side = base_side * float(roi_scale)
    if not np.isfinite(side) or side <= 1.0:
        return None, None, {"reason": "invalid ROI size"}
    side_int = max(2, int(round(side)))

    # Shift along the rotated rectangle's local +Y axis, not the image's raw Y.
    theta = math.radians(rotation)
    local_y_axis_in_image = np.array(
        [-math.sin(theta), math.cos(theta)], dtype=np.float32)
    shift = float(shift_y) * base_side
    cx_shifted = cx + float(local_y_axis_in_image[0]) * shift
    cy_shifted = cy + float(local_y_axis_in_image[1]) * shift

    image_to_roi = cv2.getRotationMatrix2D(
        (cx_shifted, cy_shifted), rotation, 1.0)
    image_to_roi[0, 2] += side_int / 2.0 - cx_shifted
    image_to_roi[1, 2] += side_int / 2.0 - cy_shifted
    roi = cv2.warpAffine(
        image, image_to_roi, (side_int, side_int),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    roi_to_image = cv2.invertAffineTransform(image_to_roi)
    debug = {
        "angle": float(rotation),
        "center": (float(cx_shifted), float(cy_shifted)),
        "side": float(side),
        "base_side": float(base_side),
        "shift_pixels": float(shift),
        "shift_y": float(shift_y),
    }
    return roi, roi_to_image, debug


class HandLandmark(OnnxModel):
    def __init__(self, model_path: str, fallback_size: int, normalization: str,
                 output_index: int, device: str = "cpu", debug: bool = False):
        super().__init__(model_path, device, debug)
        shape = self.inputs[0].shape
        self.in_h = _fixed_int(shape[-2]) or fallback_size
        self.in_w = _fixed_int(shape[-1]) or fallback_size
        self.normalization = normalization
        self.output_index = output_index

    def _find_landmarks(self, outputs: List[np.ndarray]) -> np.ndarray:
        # --landmark_output_index is the explicit escape hatch when multiple 63-value
        # outputs exist (e.g. image landmarks and world landmarks).
        ordered = list(enumerate(outputs))
        if self.output_index >= 0:
            if self.output_index >= len(outputs):
                raise ValueError(f"landmark output index {self.output_index} out of range")
            ordered = [(self.output_index, outputs[self.output_index])]
        for _, out in ordered:
            x = np.asarray(out)
            if x.size == 63:
                return x.reshape(21, 3).astype(np.float32)
            if x.ndim >= 2 and x.shape[-2:] == (21, 3):
                return x.reshape(-1, 21, 3)[0].astype(np.float32)
            if x.size == 42:
                xy = x.reshape(21, 2).astype(np.float32)
                return np.column_stack((xy, np.zeros(21, np.float32)))
        raise ValueError("Cannot find 21 landmarks in outputs: " +
                         str([x.shape for x in outputs]))

    def predict(self, roi: np.ndarray,
                roi_box: Optional[Tuple[int, int, int, int]] = None,
                roi_to_image: Optional[np.ndarray] = None) -> np.ndarray:
        if roi_to_image is None and roi_box is None:
            raise ValueError("either roi_to_image or roi_box must be provided")
        resized = cv2.resize(roi, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        tensor = resized[:, :, ::-1].transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
        # MediaPipe conversions vary: use --landmark_norm minus_one_one if required.
        if self.normalization == "minus_one_one":
            tensor = tensor * 2.0 - 1.0
        points = self._find_landmarks(self.infer(tensor))
        # Common exports emit pixel coordinates in model-input space. Some emit 0..1.
        normalized_xy = np.nanmax(np.abs(points[:, :2])) <= 2.0
        if roi_to_image is not None:
            rh, rw = roi.shape[:2]
            if normalized_xy:
                points[:, 0] *= rw
                points[:, 1] *= rh
                points[:, 2] *= max(rw, rh)
            else:
                points[:, 0] = points[:, 0] / self.in_w * rw
                points[:, 1] = points[:, 1] / self.in_h * rh
                points[:, 2] *= max(rw / self.in_w, rh / self.in_h)
            affine = np.asarray(roi_to_image, dtype=np.float32)
            if affine.shape != (2, 3) or not np.isfinite(affine).all():
                raise ValueError("roi_to_image must be a finite 2x3 affine matrix")
            points[:, :2] = cv2.transform(points[None, :, :2], affine)[0]
        else:
            x1, y1, x2, y2 = roi_box
            rw, rh = x2 - x1, y2 - y1
            if normalized_xy:
                points[:, 0] = x1 + points[:, 0] * rw
                points[:, 1] = y1 + points[:, 1] * rh
                points[:, 2] *= max(rw, rh)
            else:
                points[:, 0] = x1 + points[:, 0] / self.in_w * rw
                points[:, 1] = y1 + points[:, 1] / self.in_h * rh
                points[:, 2] *= max(rw / self.in_w, rh / self.in_h)
        return points


class GestureClassifier(OnnxModel):
    def __init__(self, model_path: str, device="cpu", debug=False):
        super().__init__(model_path, device, debug)
        self.input_shape = self.inputs[0].shape
        fixed = [_fixed_int(x) for x in self.input_shape]
        self.feature_dim = next((x for x in reversed(fixed) if x in (42, 63)), None)
        if self.feature_dim is None:
            product = math.prod(x for x in fixed if x is not None)
            self.feature_dim = product if product in (42, 63) else 42

    @staticmethod
    def _features(points: np.ndarray, dims: int) -> np.ndarray:
        p = np.asarray(points, np.float32)
        if p.shape[0] != 21:
            raise ValueError(f"Classifier needs 21 points, got {p.shape}")
        if p.shape[1] < dims:
            p = np.pad(p, ((0, 0), (0, dims - p.shape[1])))
        p = p[:, :dims] - p[0, :dims]
        flat = p.reshape(-1)
        scale = float(np.max(np.abs(flat)))
        return (flat / scale if scale > 1e-7 else flat).astype(np.float32)

    def predict(self, points: np.ndarray):
        dims = 3 if self.feature_dim == 63 else 2
        features = self._features(points, dims)
        shape = []
        for i, d in enumerate(self.input_shape):
            value = _fixed_int(d)
            shape.append(value if value is not None else (features.size if i == len(self.input_shape)-1 else 1))
        try:
            tensor = features.reshape(shape)
        except ValueError as exc:
            raise ValueError(f"Classifier expects {self.input_shape}, generated "
                             f"{features.shape} ({features.size} features)") from exc
        logits = np.asarray(self.infer(tensor)[0], np.float32).reshape(-1)
        if not logits.size:
            raise ValueError("Classifier returned an empty output")
        # Treat output as probabilities only if it already forms a probability vector.
        if np.all(logits >= 0) and np.all(logits <= 1) and abs(float(logits.sum()) - 1) < 1e-3:
            probs = logits
        else:
            e = np.exp(logits - np.max(logits))
            probs = e / np.maximum(e.sum(), 1e-12)
        idx = int(np.argmax(probs))
        return idx, float(probs[idx])


def draw_hand(image: np.ndarray, result: dict, kpt_conf: float):
    box = result["box"].astype(int)
    cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), (0, 200, 255), 2)
    for x, y, c in result["keypoints7"]:
        if c >= kpt_conf:
            cv2.circle(image, (int(x), int(y)), 3, (255, 0, 255), -1)
    points = result.get("landmarks21")
    if points is not None:
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, tuple(points[a, :2].astype(int)),
                     tuple(points[b, :2].astype(int)), (0, 255, 0), 2, cv2.LINE_AA)
        for x, y in points[:, :2]:
            cv2.circle(image, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    label = result.get("label")
    text = f"Hand {result['score']:.2f}" if label is None else f"Gesture: {label} {result['cls_score']:.2f}"
    ty = max(18, int(box[1]) - 8)
    cv2.putText(image, text, (int(box[0]), ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2, cv2.LINE_AA)


def process_frame(image: np.ndarray, detector: HandDetector,
                  landmark: HandLandmark, classifier: GestureClassifier,
                  roi_scale: float, kpt_conf: float,
                  disable_aligned_roi: bool = False,
                  roi_shift_y: float = -0.5):
    vis = image.copy()
    results = detector.detect(image)
    for result in results:
        try:
            roi = None
            roi_to_image = None
            if not disable_aligned_roi:
                try:
                    roi, roi_to_image, roi_debug = crop_hand_roi_mediapipe_like(
                        image=image,
                        box=result["box"],
                        keypoints7=result["keypoints7"],
                        roi_scale=roi_scale,
                        kpt_conf=kpt_conf,
                        shift_y=roi_shift_y,
                    )
                except (cv2.error, TypeError, ValueError, OverflowError) as exc:
                    # A malformed detection must not prevent the legacy crop fallback.
                    roi, roi_to_image = None, None
                    roi_debug = {"reason": f"aligned ROI failed: {exc}"}
                result["roi_debug"] = roi_debug

            if roi is not None and roi.size > 0 and roi_to_image is not None:
                points = landmark.predict(roi, roi_to_image=roi_to_image)
            else:
                roi, roi_box = crop_hand_roi(image, result["box"], roi_scale)
                if roi is None or roi.size == 0:
                    raise ValueError("empty ROI")
                points = landmark.predict(roi, roi_box=roi_box)
            class_id, cls_score = classifier.predict(points)
            result.update(landmarks21=points, class_id=class_id,
                          cls_score=cls_score,
                          label=GESTURE_LABELS.get(class_id, f"class_{class_id}"))
        except Exception as exc:
            result["error"] = str(exc)
            print(f"[WARN] hand pipeline failed: {exc}", file=sys.stderr)
        draw_hand(vis, result, kpt_conf)
    return vis, results


def result_text(results: list) -> str:
    if not results:
        return "no hand detected"
    parts = []
    for i, r in enumerate(results):
        if "label" in r:
            parts.append(f"hand{i}: {r['label']} ({r['cls_score']:.3f}), det={r['score']:.3f}")
        else:
            parts.append(f"hand{i}: det={r['score']:.3f}, error={r.get('error', 'no classification')}")
    return "; ".join(parts)


def rotate_frame(frame, angle):
    """
    angle: 0, 90, 180, 270
    """
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def run_camera(args, detector, landmark, classifier):
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera_id}")

    smoothed_fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] camera frame read failed", file=sys.stderr)
                break

            # Rotate camera frame before inference
            frame = rotate_frame(frame, getattr(args, "rotate", 0))

            start = time.perf_counter()

            vis, _ = process_frame(
                frame,
                detector,
                landmark,
                classifier,
                args.roi_scale,
                args.kpt_conf_thres,
                args.disable_aligned_roi,
                args.roi_shift_y,
            )

            fps = 1.0 / max(time.perf_counter() - start, 1e-6)
            smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps

            cv2.putText(
                vis,
                f"FPS: {smoothed_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow("Hand Gesture Inference - press q to quit", vis)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_image_folder(args, detector, landmark, classifier):
    image_dir = Path(args.image_dir)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {image_dir}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )
    if not paths:
        print(f"[WARN] no supported images in {image_dir}")
        return
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"[WARN] cannot read {path}; skipped", file=sys.stderr)
            continue
        try:
            vis, results = process_frame(image, detector, landmark, classifier,
                                         args.roi_scale, args.kpt_conf_thres,
                                         args.disable_aligned_roi,
                                         args.roi_shift_y)
        except Exception as exc:
            print(f"{path.name}: ERROR: {exc}", file=sys.stderr)
            vis, results = image, []
        # Preserve the image's directory structure relative to the input root.
        destination = output_dir / path.relative_to(image_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), vis):
            print(f"[WARN] failed to write {destination}", file=sys.stderr)
        print(f"{path}: {result_text(results)} -> {destination}")


def parse_anchors(text: str):
    try:
        value = ast.literal_eval(text)
        return value
    except (ValueError, SyntaxError) as exc:
        raise argparse.ArgumentTypeError(f"invalid anchors: {exc}") from exc


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mode", required=True, choices=("camera", "image_folder"))
    parser.add_argument("--det_model", required=True)
    parser.add_argument("--landmark_model", required=True)
    parser.add_argument("--cls_model", required=True)
    parser.add_argument("--image_dir")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--camera_id", type=int, default=0)
    parser.add_argument("--rotate",type=int,default=0,choices=[0, 90, 180, 270],help="Rotate camera frame by angle: 0, 90, 180, or 270 degrees")
    parser.add_argument("--det_input_size", type=int, default=640)
    parser.add_argument("--landmark_input_size", type=int, default=224)
    parser.add_argument("--conf_thres", type=float, default=0.4)
    parser.add_argument("--iou_thres", type=float, default=0.45)
    parser.add_argument("--kpt_conf_thres", type=float, default=0.4)
    parser.add_argument("--max_hands", type=int, default=1)
    parser.add_argument("--roi_scale", type=float, default=1.5)
    parser.add_argument(
        "--disable_aligned_roi", action="store_true",
        help="Disable MediaPipe-like rotated ROI alignment and use axis-aligned square crop.")
    parser.add_argument(
        "--roi_shift_y", type=float, default=0.0,
        help="Shift ROI center along local rotated Y axis, MediaPipe default is -0.5.")
    parser.add_argument("--num_det_keypoints", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--landmark_norm", choices=("zero_one", "minus_one_one"), default="zero_one",
                        help="landmark input normalization; change if required by the export")
    parser.add_argument("--landmark_output_index", type=int, default=0,
                        help="landmark output node index; -1 enables automatic search")
    parser.add_argument("--det_anchors", type=parse_anchors,
                        default=[[10, 13, 16, 30, 33, 23],
                                 [30, 61, 62, 45, 59, 119],
                                 [116, 90, 156, 198, 373, 326]],
                        help="Python list of YOLO anchor groups; tune for a custom model")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.mode == "image_folder" and not args.image_dir:
        parser.error("--image_dir is required in image_folder mode")
    if args.max_hands < 1 or args.roi_scale <= 0:
        parser.error("--max_hands must be >=1 and --roi_scale must be >0")
    return args


def main():
    args = parse_args()
    detector = HandDetector(args.det_model, args.det_input_size, args.conf_thres,
                            args.iou_thres, args.max_hands, args.det_anchors,
                            args.num_det_keypoints, args.device, args.debug)
    landmark = HandLandmark(args.landmark_model, args.landmark_input_size,
                            args.landmark_norm, args.landmark_output_index,
                            args.device, args.debug)
    classifier = GestureClassifier(args.cls_model, args.device, args.debug)
    if args.mode == "camera":
        run_camera(args, detector, landmark, classifier)
    else:
        run_image_folder(args, detector, landmark, classifier)


if __name__ == "__main__":
    main()
