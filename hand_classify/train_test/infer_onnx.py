import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from collections import deque
session = ort.InferenceSession("/home/spring/hand/hand_save_6fps/train_test/gesture.onnx")
input_name = session.get_inputs()[0].name
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]
def get_hand_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return None

    lm = result.multi_hand_landmarks[0]

    pts = []
    for p in lm.landmark:
        pts.append([p.x, p.y])  # 归一化2D

    return np.array(pts, dtype=np.float32)  # (21,2)
def draw_hand(frame, pts):
    h, w, _ = frame.shape

    points = []

    for x, y in pts:
        px = int(x * w)
        py = int(y * h)
        points.append((px, py))

        cv2.circle(frame, (px, py), 4, (0,255,0), -1)

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255,0,0), 2)

    return frame
window = deque(maxlen=8)
pred_history = deque(maxlen=5)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    pts = get_hand_landmarks(frame)

    if pts is not None:
        frame = draw_hand(frame, pts)
        window.append(pts)

    # =========================
    # 8帧判断
    # =========================
    if len(window) == 8:

        seq = np.array(window)  # (8,21,2)

        # ===== Δ特征 =====
        diff = np.zeros_like(seq)
        diff[1:] = seq[1:] - seq[:-1]

        x = np.concatenate([seq, diff], axis=-1)  # (8,21,4)

        x = x.astype(np.float32)
        x = x[np.newaxis, ...]  # (1,8,21,4)

        # =========================
        # ONNX推理
        # =========================
        pred = session.run(None, {input_name: x})[0]
        label = int(np.argmax(pred))

        pred_history.append(label)

        # =========================
        # 防抖（多数投票）
        # =========================
        final_label = max(set(pred_history), key=pred_history.count)

        # =========================
        # 显示
        # =========================
        cv2.putText(frame,
                    f"Gesture: {final_label}",
                    (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0,255,0),
                    3)

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()