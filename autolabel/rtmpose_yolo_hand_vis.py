#!/usr/bin/env python3
"""Run RTMPose hand top-down inference from YOLO bbox txt labels.

The input image list is a txt file with one image path per line.  For each
image, the script finds the YOLO label file by replacing the first ``images``
path component with ``labels`` and changing the suffix to ``.txt``.
"""

import argparse
import os
import os.path as osp
import sys
import warnings

import cv2
import numpy as np


IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')

HAND_LINKS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

FINGER_COLORS = (
    (0, 0, 255),
    (0, 128, 255),
    (0, 200, 0),
    (255, 128, 0),
    (255, 0, 255),
)

YOLO_LABEL_KPT_INDICES = (0, 1, 2, 5, 9, 13, 17)


def parse_args():
    parser = argparse.ArgumentParser(
        description='RTMPose hand keypoint inference from YOLO bbox labels')
    parser.add_argument(
        'image_list',
        help='Txt file containing one image path per line')
    parser.add_argument(
        '--config',
        default='',
        help='MMPose RTMPose hand config file. If omitted, the script tries '
        'to read meta["cfg"] from the checkpoint.')
    parser.add_argument(
        '--checkpoint',
        default='rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.pth',
        help='RTMPose checkpoint path')
    parser.add_argument(
        '--out-dir',
        default='rtmpose_yolo_vis',
        help='Directory for visualization images')
    parser.add_argument(
        '--out-txt-dir',
        default='rtmpose_yolo_labels',
        help='Directory for generated YOLO pose txt files')
    parser.add_argument(
        '--label-root',
        default='',
        help='Optional labels root. If set, labels are resolved by keeping the '
        'path after the images component under this root.')
    parser.add_argument(
        '--device',
        default='cuda:0',
        help='Inference device, for example cuda:0 or cpu')
    parser.add_argument(
        '--mmpose-root',
        default='',
        help='Optional MMPose 1.x repo root to prepend to PYTHONPATH')
    parser.add_argument(
        '--kpt-thr',
        type=float,
        default=0.3,
        help='Keypoint score threshold for drawing')
    parser.add_argument(
        '--bbox-thr',
        type=float,
        default=0.0,
        help='YOLO bbox confidence threshold. Lines without confidence use 1.0')
    parser.add_argument(
        '--class-id',
        default='',
        help='Only use this YOLO class id. Empty means use all classes')
    return parser.parse_args()


def read_image_list(list_file):
    list_dir = osp.dirname(osp.abspath(list_file))
    images = []
    with open(list_file, 'r') as f:
        for line_no, line in enumerate(f, 1):
            path = line.strip()
            if not path or path.startswith('#'):
                continue
            if not path.lower().endswith(IMG_EXTS):
                warnings.warn(f'Skip non-image path at {list_file}:{line_no}: {path}')
                continue
            if not osp.isabs(path):
                candidate = osp.join(list_dir, path)
                path = candidate if osp.exists(candidate) else path
            images.append(path)
    return images


def replace_path_component(path, old, new):
    parts = osp.normpath(path).split(os.sep)
    if old in parts:
        parts = list(parts)
        parts[parts.index(old)] = new
        if parts[0] == '':
            return os.sep + osp.join(*parts[1:])
        return osp.join(*parts)
    return path.replace(old, new, 1)


def path_after_component(path, component):
    parts = osp.normpath(path).split(os.sep)
    if component not in parts:
        return None
    idx = parts.index(component)
    if idx + 1 >= len(parts):
        return None
    return osp.join(*parts[idx + 1:])


def infer_label_path(image_path, label_root=''):
    if label_root:
        rel = path_after_component(image_path, 'images')
        if rel is None:
            rel = osp.basename(image_path)
        return osp.join(label_root, osp.splitext(rel)[0] + '.txt')
    label_path = replace_path_component(image_path, 'images', 'labels')
    return osp.splitext(label_path)[0] + '.txt'


def read_yolo_labels(label_file, image_w, image_h, bbox_thr=0.0, class_id=''):
    if not osp.isfile(label_file):
        warnings.warn(f'Label file not found: {label_file}')
        return []

    labels = []
    with open(label_file, 'r') as f:
        for line_no, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 5:
                warnings.warn(f'Skip bad label at {label_file}:{line_no}')
                continue
            if class_id and parts[0] != class_id:
                continue
            try:
                cx, cy, bw, bh = map(float, parts[1:5])
                conf = float(parts[5]) if len(parts) > 5 else 1.0
            except ValueError:
                warnings.warn(f'Skip non-numeric label at {label_file}:{line_no}')
                continue
            if conf < bbox_thr:
                continue

            x1 = max((cx - bw / 2.0) * image_w, 0.0)
            y1 = max((cy - bh / 2.0) * image_h, 0.0)
            x2 = min((cx + bw / 2.0) * image_w, float(image_w - 1))
            y2 = min((cy + bh / 2.0) * image_h, float(image_h - 1))
            if x2 <= x1 or y2 <= y1:
                warnings.warn(f'Skip invalid bbox at {label_file}:{line_no}')
                continue
            labels.append({
                'class_id': parts[0],
                'bbox_norm': [cx, cy, bw, bh],
                'bbox_xyxy': [x1, y1, x2, y2],
            })

    return labels


def labels_to_bboxes(labels):
    if not labels:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray([label['bbox_xyxy'] for label in labels],
                      dtype=np.float32)


def import_mmpose(repo_root):
    if repo_root:
        sys.path.insert(0, osp.abspath(repo_root))
    try:
        from mmpose.apis import inference_topdown, init_model
    except ImportError as exc:
        raise RuntimeError(
            'This script needs MMPose 1.x. Install a compatible MMPose/MMCV/'
            'MMEngine stack, or run it inside that environment.'
        ) from exc
    return init_model, inference_topdown


def load_config(config_file, checkpoint_file):
    if config_file:
        return config_file

    import torch
    from mmengine.config import Config

    checkpoint = torch.load(checkpoint_file, map_location='cpu')
    cfg_text = checkpoint.get('meta', {}).get('cfg')
    if not cfg_text:
        raise RuntimeError(
            'No --config was given, and this checkpoint does not contain '
            'meta["cfg"]. Please pass --config explicitly.')
    cfg = Config.fromstring(cfg_text, file_format='.py')
    sanitize_local_file_backend(cfg)
    return cfg


def sanitize_local_file_backend(obj):
    """Replace checkpoint configs that use Petrel/S3 with local disk IO."""
    if hasattr(obj, '_cfg_dict'):
        sanitize_local_file_backend(obj._cfg_dict)
        return
    if isinstance(obj, dict):
        if obj.get('backend') == 'petrel':
            obj.clear()
            obj['backend'] = 'disk'
        for key in list(obj.keys()):
            sanitize_local_file_backend(obj[key])
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            sanitize_local_file_backend(item)


def data_sample_to_numpy(sample):
    pred = sample.pred_instances
    keypoints = pred.keypoints
    scores = pred.keypoint_scores
    if hasattr(keypoints, 'detach'):
        keypoints = keypoints.detach().cpu().numpy()
    if hasattr(scores, 'detach'):
        scores = scores.detach().cpu().numpy()
    keypoints = np.asarray(keypoints)
    scores = np.asarray(scores)
    if keypoints.ndim == 3:
        keypoints = keypoints[0]
    if scores.ndim == 2:
        scores = scores[0]
    return keypoints, scores


def draw_pose(image, bboxes, pose_results, kpt_thr):
    canvas = image.copy()
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox.astype(int).tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)

    for sample in pose_results:
        keypoints, scores = data_sample_to_numpy(sample)
        for link_idx, (i, j) in enumerate(HAND_LINKS):
            if i not in YOLO_LABEL_KPT_INDICES or j not in YOLO_LABEL_KPT_INDICES:
                continue
            if i >= len(scores) or j >= len(scores):
                continue
            if scores[i] < kpt_thr or scores[j] < kpt_thr:
                continue
            color = FINGER_COLORS[min(link_idx // 4, len(FINGER_COLORS) - 1)]
            pt1 = tuple(np.round(keypoints[i]).astype(int).tolist())
            pt2 = tuple(np.round(keypoints[j]).astype(int).tolist())
            cv2.line(canvas, pt1, pt2, color, 2, cv2.LINE_AA)
        for idx in YOLO_LABEL_KPT_INDICES:
            if idx >= len(keypoints):
                continue
            x, y = keypoints[idx]
            if idx >= len(scores) or scores[idx] < kpt_thr:
                continue
            cv2.circle(canvas, (int(round(x)), int(round(y))), 3,
                       (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(x)), int(round(y))), 2,
                       (0, 0, 0), -1, cv2.LINE_AA)
    return canvas


def out_path_for_image(out_dir, image_path):
    rel = path_after_component(image_path, 'images')
    if rel is None:
        rel = osp.basename(image_path)
    return osp.join(out_dir, osp.splitext(rel)[0] + '.jpg')


def out_txt_path_for_image(out_txt_dir, image_path):
    rel = path_after_component(image_path, 'images')
    if rel is None:
        rel = osp.basename(image_path)
    return osp.join(out_txt_dir, osp.splitext(rel)[0] + '.txt')


def format_float(value):
    return f'{value:.6f}'.rstrip('0').rstrip('.')


def yolo_keypoint_values(sample, image_w, image_h, kpt_thr):
    keypoints, scores = data_sample_to_numpy(sample)
    values = []
    for idx in YOLO_LABEL_KPT_INDICES:
        if idx >= len(keypoints):
            values.extend(['0', '0', '0'])
            continue
        x, y = keypoints[idx]
        score = scores[idx] if idx < len(scores) else 0.0
        if score < kpt_thr:
            values.extend(['0', '0', '0'])
            continue
        x_norm = min(max(float(x) / float(image_w), 0.0), 1.0)
        y_norm = min(max(float(y) / float(image_h), 0.0), 1.0)
        values.extend([format_float(x_norm), format_float(y_norm), '2'])
    return values


def write_yolo_pose_txt(out_file, labels, pose_results, image_w, image_h,
                        kpt_thr):
    os.makedirs(osp.dirname(out_file), exist_ok=True)
    lines = []
    for label, sample in zip(labels, pose_results):
        bbox_values = [format_float(v) for v in label['bbox_norm']]
        kpt_values = yolo_keypoint_values(sample, image_w, image_h, kpt_thr)
        lines.append(' '.join([label['class_id'], *bbox_values, *kpt_values]))
    with open(out_file, 'w') as f:
        if lines:
            f.write('\n'.join(lines) + '\n')


def main():
    args = parse_args()
    init_model, inference_topdown = import_mmpose(args.mmpose_root)
    pose_config = load_config(args.config, args.checkpoint)
    model = init_model(pose_config, args.checkpoint, device=args.device)

    images = read_image_list(args.image_list)
    os.makedirs(args.out_dir, exist_ok=True)

    for image_path in images:
        image = cv2.imread(image_path)
        if image is None:
            warnings.warn(f'Could not read image: {image_path}')
            continue

        height, width = image.shape[:2]
        label_file = infer_label_path(image_path, args.label_root)
        yolo_labels = read_yolo_labels(
            label_file, width, height, args.bbox_thr, args.class_id)
        bboxes = labels_to_bboxes(yolo_labels)
        pose_results = []
        if len(bboxes) > 0:
            pose_results = inference_topdown(model, image_path, bboxes=bboxes)

        out_txt_file = out_txt_path_for_image(args.out_txt_dir, image_path)
        write_yolo_pose_txt(out_txt_file, yolo_labels, pose_results, width,
                            height, args.kpt_thr)

        vis = draw_pose(image, bboxes, pose_results, args.kpt_thr)
        out_file = out_path_for_image(args.out_dir, image_path)
        os.makedirs(osp.dirname(out_file), exist_ok=True)
        cv2.imwrite(out_file, vis)
        print(f'{image_path} -> {out_file}, {out_txt_file}  '
              f'boxes={len(bboxes)} poses={len(pose_results)}')


if __name__ == '__main__':
    main()
