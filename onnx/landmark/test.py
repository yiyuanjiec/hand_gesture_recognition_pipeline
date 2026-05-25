import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp

# ===================== ONNX模型 =====================
LM_PATH = "/home/spring/hand/HGR/hand_landmarker/landmark_224.onnx"

sess = ort.InferenceSession(LM_PATH)
input_name = sess.get_inputs()[0].name

# 模型输入尺寸
W, H = 224, 224

# ===================== MediaPipe检测 =====================
mp_hands = mp.solutions.hands
detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6
)

# ===================== 21点骨架 =====================
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

# ===================== 预处理 =====================
def preprocess(img):
    img = cv2.resize(img, (W, H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img[np.newaxis, ...]

# ===================== 画骨架 =====================
def draw_hand(image, points):
    # 画线
    for s, e in HAND_CONNECTIONS:
        cv2.line(image, points[s], points[e], (0, 0, 0), 6)
        cv2.line(image, points[s], points[e], (255, 255, 255), 2)

    # 画点
    for i, (x, y) in enumerate(points):
        r = 8 if i in [4, 8, 12, 16, 20] else 5
        cv2.circle(image, (x, y), r, (255, 255, 255), -1)
        cv2.circle(image, (x, y), r, (0, 0, 0), 1)

    return image


# ===================== 摄像头 =====================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    ih, iw = frame.shape[:2]

    # 转RGB给MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        # ===================== 1. 计算手框 =====================
        xs = [lm.x for lm in hand.landmark]
        ys = [lm.y for lm in hand.landmark]

        x1 = max(int(min(xs) * iw) - 30, 0)
        y1 = max(int(min(ys) * ih) - 30, 0)
        x2 = min(int(max(xs) * iw) + 30, iw)
        y2 = min(int(max(ys) * ih) + 30, ih)

        roi = frame[y1:y2, x1:x2]

        if roi.size > 0:

            # ===================== 2. ONNX推理 =====================
            inp = preprocess(roi)
            outputs = sess.run(None, {input_name: inp})

            pts = outputs[0][0]  # (63,)

            # ===================== 3. 转成21点 =====================
            points = []

            for i in range(21):
                x = int(pts[i * 3] * (x2 - x1) / W + x1)
                y = int(pts[i * 3 + 1] * (y2 - y1) / H + y1)

                points.append((x, y))

            # ===================== 4. 画骨架 =====================
            frame = draw_hand(frame, points)

            # 画检测框
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    cv2.imshow("ONNX Hand Landmarks", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()