import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = "/home/spring/hand/hand_classify/run/misclassified_onnx.csv"   # 改成你的csv路径

SKELETON = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]


class CSVViewer:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)

        self.deleted_count = 0
        self.idx = 0
        self.total = len(self.df)

        self.feature_cols = [
            c for c in self.df.columns
            if str(c).startswith("f")
        ]

        if len(self.feature_cols) % 2 != 0:
            raise ValueError("f特征列数量不是偶数，无法reshape成(x,y)")

        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.draw()
        plt.show()

    def get_points(self, row):
        sample_idx = row["index"]
        true_label = row["true_label"]
        pred_label = row["pred_label"]
        confidence = float(row["confidence"])

        coords = row[self.feature_cols].astype(float).values
        pts = coords.reshape(-1, 2)

        return sample_idx, true_label, pred_label, confidence, pts

    def draw(self):
        self.ax.clear()

        if len(self.df) == 0:
            self.ax.set_title("No samples left")
            self.fig.canvas.draw_idle()
            return

        row = self.df.iloc[self.idx]
        sample_idx, true_label, pred_label, confidence, pts = self.get_points(row)

        x = pts[:, 0]
        y = pts[:, 1]

        self.ax.scatter(x, y, s=50)

        for i, (px, py) in enumerate(pts):
            self.ax.text(px, py, str(i), fontsize=8)

        for a, b in SKELETON:
            if a < len(pts) and b < len(pts):
                self.ax.plot(
                    [pts[a, 0], pts[b, 0]],
                    [pts[a, 1], pts[b, 1]]
                )

        self.ax.set_title(
            f"CSV row {self.idx + 1}/{self.total} | index={sample_idx}\n"
            f"true_label={true_label} | pred_label={pred_label} | "
            f"confidence={confidence:.4f}\n"
            f"deleted={self.deleted_count} | "
            f"[←/→] switch | [Space/d] delete | [s] save | [Esc] exit"
        )

        self.ax.grid(True)
        self.ax.set_aspect("equal")
        self.ax.invert_yaxis()
        self.fig.canvas.draw_idle()

    def delete_current(self):
        if len(self.df) == 0:
            return

        row = self.df.iloc[self.idx]

        print(
            f"Deleted: csv_row={self.idx + 1}, "
            f"index={row['index']}, "
            f"true={row['true_label']}, "
            f"pred={row['pred_label']}, "
            f"conf={row['confidence']}"
        )

        self.df = self.df.drop(self.df.index[self.idx]).reset_index(drop=True)
        self.deleted_count += 1
        self.total = len(self.df)

        if self.total == 0:
            self.draw()
            return

        if self.idx >= self.total:
            self.idx = self.total - 1

        self.draw()

    def save_csv(self):
        out_path = self.csv_path.replace(".csv", "_filtered.csv")
        self.df.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

    def on_key(self, event):
        if event.key == "right":
            self.idx = (self.idx + 1) % self.total
            self.draw()

        elif event.key == "left":
            self.idx = (self.idx - 1) % self.total
            self.draw()

        elif event.key == " " or event.key == "space" or event.key == "d":
            self.delete_current()

        elif event.key == "s":
            self.save_csv()

        elif event.key == "escape":
            plt.close()


if __name__ == "__main__":
    CSVViewer(CSV_PATH)