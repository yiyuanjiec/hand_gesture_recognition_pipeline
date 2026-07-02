#!/usr/bin/env python3
"""
将手部关键点JSON标注转换为YOLO格式TXT（按图片分割）。

支持两种输出：

1. 有21个关键点：
  class(0) cx cy w h x1 y1 x2 y2 ... x21 y21

2. 只有box框，没有21点：
  class(0) cx cy w h
"""

import json
from pathlib import Path
import argparse


def convert_json_to_yolo_split(json_path: Path, output_root: Path):
    """
    将JSON文件中每张图片的标注转换为单独的TXT文件。
    输出目录：output_root/<json_stem>/
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    folder_name = json_path.stem
    out_dir = output_root / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for image_id, item in data.items():
        bboxes = item.get("bboxes", [])
        landmarks = item.get("hand_landmarks", [])

        lines = []

        for idx, bbox in enumerate(bboxes):
            if len(bbox) != 4:
                print(
                    f"警告: {json_path.name} 图片 {image_id} 第 {idx} 个 bbox 长度不为4，跳过。"
                )
                continue

            # -----------------------------
            # HaGRID: [x,y,w,h]
            # YOLO : [cx,cy,w,h]
            # -----------------------------
            x, y, w, h = bbox
            cx = x + w / 2
            cy = y + h / 2

            parts = [
                "0",
                f"{cx:.6f}",
                f"{cy:.6f}",
                f"{w:.6f}",
                f"{h:.6f}"
            ]

            # 如果存在对应的21点，就追加关键点
            if idx < len(landmarks):
                lmks = landmarks[idx]

                if lmks is not None and len(lmks) == 21:
                    valid_lmks = True

                    for pt in lmks:
                        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                            print(
                                f"警告: {json_path.name} 图片 {image_id} 第 {idx} 个目标关键点格式错误，只输出box。"
                            )
                            valid_lmks = False
                            break

                    if valid_lmks:
                        for pt in lmks:
                            parts.extend([
                                f"{pt[0]:.6f}",
                                f"{pt[1]:.6f}"
                            ])
                else:
                    print(
                        f"提示: {json_path.name} 图片 {image_id} 第 {idx} 个目标没有完整21点，只输出box。"
                    )
            else:
                print(
                    f"提示: {json_path.name} 图片 {image_id} 第 {idx} 个目标没有对应关键点，只输出box。"
                )

            lines.append(" ".join(parts))

        out_file = out_dir / f"{image_id}.txt"
        with open(out_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        print(f"已生成: {out_file}")


def main():
    parser = argparse.ArgumentParser(
        description="批量将JSON手部标注转换为YOLO格式，支持仅box或box+21点"
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="包含JSON文件的输入文件夹路径"
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        default=None,
        help="输出根目录，默认为输入目录下的 yolo_labels 文件夹"
    )
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    if not input_path.is_dir():
        raise ValueError(f"输入路径不存在或不是文件夹: {input_path}")

    if args.output_dir:
        output_root = Path(args.output_dir)
    else:
        output_root = input_path / "yolo_labels"

    output_root.mkdir(parents=True, exist_ok=True)

    json_files = list(input_path.glob("*.json"))
    if not json_files:
        print(f"在 {input_path} 中没有找到JSON文件。")
        return

    for json_file in json_files:
        try:
            convert_json_to_yolo_split(json_file, output_root)
        except Exception as e:
            print(f"处理文件 {json_file.name} 时出错: {e}")

    print("转换完成！")


if __name__ == "__main__":
    main()