import numpy as np
import onnxruntime as ort
import argparse
import csv
from pathlib import Path

def load_labels(label_path):
    labels = []
    with open(label_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            labels.append(row[0])
    return labels

def main():
    parser = argparse.ArgumentParser(description="Hand gesture classification from CSV features")
    parser.add_argument("--csv", required=True, help="Input CSV file (42 features per row)")
    parser.add_argument("--model", required=True, help="ONNX gesture model path")
    parser.add_argument("--label_csv", default=None, help="Label mapping CSV")
    parser.add_argument("--output", default=None, help="Output CSV file")
    parser.add_argument("--feat_start", type=int, default=0, help="First feature column index")
    parser.add_argument("--feat_end", type=int, default=42, help="Last feature column index (exclusive)")
    parser.add_argument("--prob", action="store_true", help="Output probabilities")
    parser.add_argument("--header", action="store_true", help="CSV has a header row (skip first row)")
    args = parser.parse_args()

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    labels = None
    if args.label_csv:
        labels = load_labels(args.label_csv)
        print(f"Loaded {len(labels)} labels: {labels}")

    rows = []
    with open(args.csv, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        if args.header:
            header_row = next(reader, None)
            if header_row:
                rows.append(header_row)  # 保留表头行
        for row in reader:
            rows.append(row)

    out_rows = []
    for i, row in enumerate(rows):
        if i == 0 and args.header:
            # 表头行：添加预测列名
            new_row = row + ["predicted_gesture"]
            if args.prob and labels:
                new_row += [f"prob_{label}" for label in labels]
            out_rows.append(new_row)
            continue

        # 数据行
        feat_cols = row[args.feat_start:args.feat_end]
        if len(feat_cols) != 42:
            print(f"Warning: row {i} has {len(feat_cols)} features, expected 42. Skipping.")
            out_rows.append(row + ["error"])
            continue
        try:
            feat = np.array(feat_cols, dtype=np.float32).reshape(-1)
        except ValueError:
            print(f"Warning: row {i} contains non-numeric values. Skipping.")
            out_rows.append(row + ["error"])
            continue

        seq = np.tile(feat, (8, 1))  # 复制8帧
        input_tensor = seq[np.newaxis, np.newaxis, ...]  # (1,1,8,42)
        pred = sess.run([output_name], {input_name: input_tensor})[0]
        pred_class = np.argmax(pred[0])
        gesture_name = labels[pred_class] if labels else str(pred_class)

        new_row = row + [gesture_name]
        if args.prob and labels:
            probs = pred[0].tolist()
            new_row += [f"{p:.4f}" for p in probs]
        out_rows.append(new_row)

    output_path = args.output if args.output else Path(args.csv).with_suffix('.predicted.csv')
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(out_rows)

    print(f"Prediction completed. Results saved to {output_path}")

if __name__ == "__main__":
    main()