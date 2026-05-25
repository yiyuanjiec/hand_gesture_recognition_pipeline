import cv2
import numpy as np
import onnxruntime as ort

# ===================== 模型 =====================
PALM_PATH = "/home/spring/hand/HGR/palm.onnx"
LM_PATH = "/home/spring/hand/HGR/hand_landmarker/landmark_320.onnx"

palm_sess = ort.InferenceSession(PALM_PATH)
lm_sess = ort.InferenceSession(LM_PATH)

palm_input = palm_sess.get_inputs()[0].name
lm_input = lm_sess.get_inputs()[0].name

# landmark输入尺寸
W, H = 224, 224

# ===================== 骨架 =====================
CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

def preprocess(img):
    img = cv2.resize(img, (W, H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img[np.newaxis, ...]

def draw(points, img):
    for s, e in CONN:
        cv2.line(img, points[s], points[e], (0,0,0), 5)
        cv2.line(img, points[s], points[e], (255,255,255), 2)

    for x, y in points:
        cv2.circle(img, (x,y), 5, (0,255,0), -1)

# ===================== 摄像头 =====================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # ===================== 1. palm检测 =====================
    palm_in = preprocess(frame)
    palm_out = palm_sess.run(None, {palm_input: palm_in})

    # ⚠️ 假设输出是 bbox: [x1,y1,x2,y2]
    # （不同模型可能需要你print确认）
    box = palm_out[0][0]

    x1 = int(box[0] * w)
    y1 = int(box[1] * h)
    x2 = int(box[2] * w)
    y2 = int(box[3] * h)

    x1, y1 = max(0,x1), max(0,y1)
    x2, y2 = min(w,x2), min(h,y2)

    roi = frame[y1:y2, x1:x2]

    if roi.size > 0:

        # ===================== 2. landmark =====================
        lm_in = preprocess(roi)
        lm_out = lm_sess.run(None, {lm_input: lm_in})

        pts = lm_out[0][0]  # (63,)

        points = []

        for i in range(21):
            px = int(pts[i*3] * (x2-x1) / W + x1)
            py = int(pts[i*3+1] * (y2-y1) / H + y1)
            points.append((px, py))

        # ===================== 3. 画图 =====================
        draw(points, frame)

        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)

    cv2.imshow("Palm + Landmark ONNX", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()