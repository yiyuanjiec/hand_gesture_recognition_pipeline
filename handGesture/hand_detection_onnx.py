import cv2
import numpy as np
import onnxruntime as ort
import argparse

import cv2
import numpy as np
import onnxruntime as ort


# ===============================
# 正确 BlazePalm anchors（2016）
# ===============================
import numpy as np

import numpy as np

# def generate_anchors():
#     anchors = []
#
#     strides = [8, 16]
#     anchors_per_layer = [2, 6]
#     input_size = 192
#
#     for stride, num_anchor in zip(strides, anchors_per_layer):
#         fm_size = input_size // stride
#
#         for y in range(fm_size):
#             for x in range(fm_size):
#                 cx = (x + 0.5) / fm_size
#                 cy = (y + 0.5) / fm_size
#
#                 for _ in range(num_anchor):
#                     anchors.append([cx, cy, 1.0, 1.0])
#
#     anchors = np.array(anchors, dtype=np.float32)
#     print("anchors:", anchors.shape)  # (2016, 4)
#
#     return anchors

def generate_anchors():
    anchors = []

    strides = [8, 16]
    anchors_per_layer = [2, 6]
    input_size = 192

    for stride, num_anchor in zip(strides, anchors_per_layer):
        fm_size = input_size // stride

        for y in range(fm_size):
            for x in range(fm_size):
                cx = (x + 0.5) / fm_size
                cy = (y + 0.5) / fm_size

                s = stride / input_size   # ⭐ 关键

                for _ in range(num_anchor):
                    anchors.append([cx, cy, s, s])  # ⭐ 改这里

    anchors = np.array(anchors, dtype=np.float32)
    return anchors

# ===============================
# NMS
# ===============================
def nms(boxes, scores, iou_th=0.3):
    boxes = np.array(boxes)
    scores = np.array(scores)

    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]

    areas = (x2-x1)*(y2-y1)
    order = scores.argsort()[::-1]

    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2-xx1)
        h = np.maximum(0, yy2-yy1)

        inter = w*h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou < iou_th)[0]
        order = order[inds + 1]

    return keep


# ===============================
# BlazePalm Detector（修复版）
# ===============================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def decode_kps(regress, anchor):
    ax, ay, aw, ah = anchor
    kps = []

    for j in range(7):
        kx = regress[4 + 2*j]
        ky = regress[4 + 2*j + 1]

        x = kx / 192.0 + ax
        y = ky / 192.0 + ay

        kps.append([x, y])

    return np.array(kps)


def compute_rotation(kps):
    wrist = kps[0]
    middle = kps[2]

    dx = middle[0] - wrist[0]
    dy = middle[1] - wrist[1]

    angle = np.arctan2(dy, dx)

    # ===== MediaPipe对齐：让手“竖直” =====
    rotation = angle - np.pi / 2

    return rotation


def compute_roi(kps, angle):
    wrist = kps[0]
    middle = kps[2]

    # center
    cx = (wrist[0] + middle[0]) / 2
    cy = (wrist[1] + middle[1]) / 2

    # size
    dx = middle[0] - wrist[0]
    dy = middle[1] - wrist[1]
    dist = np.sqrt(dx*dx + dy*dy)

    size = dist * 2.3   # ⭐ 推荐

    # 沿方向微调
    shift_x = np.sin(angle) * size * 0.1
    shift_y = -np.cos(angle) * size * 0.1

    cx += shift_x
    cy += shift_y

    return cx, cy, size


def get_rotated_box(cx, cy, size, angle):
    # 返回 ROI 四个角点（归一化坐标）
    cos = np.cos(angle)
    sin = np.sin(angle)

    half = size / 2

    pts = [
        [-half, -half],
        [ half, -half],
        [ half,  half],
        [-half,  half],
    ]

    rotated = []
    for x, y in pts:
        rx = x * cos - y * sin + cx
        ry = x * sin + y * cos + cy
        rotated.append([rx, ry])

    return np.array(rotated)

def compute_roi_size(kps, dx, dy):
    # 手方向单位向量
    norm = np.sqrt(dx*dx + dy*dy) + 1e-6
    ux = dx / norm
    uy = dy / norm

    # 垂直方向
    vx = -uy
    vy = ux

    proj_main = []
    proj_ortho = []

    for x, y in kps:
        proj_main.append(x * ux + y * uy)
        proj_ortho.append(x * vx + y * vy)

    length = max(proj_main) - min(proj_main)   # 手指方向长度
    width  = max(proj_ortho) - min(proj_ortho) # 手掌宽度

    return length, width

class PalmDetector:
    def __init__(self, model):
        self.sess = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
        self.input = self.sess.get_inputs()[0].name
        self.anchors = generate_anchors()

    def preprocess(self, img):
        h, w = img.shape[:2]

        im = cv2.resize(img, (192, 192))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)  # ⚠️必须RGB
        im = im.astype(np.float32) / 255.0

        im = np.expand_dims(im, 0)

        return im, (h, w)

    def infer(self, img):
        inp, shape = self.preprocess(img)
        out = self.sess.run(None, {self.input: inp})

        regress = out[0][0]  # [2016,18]
        scores = out[1][0]  # [2016,1]

        assert len(regress) == len(self.anchors)

        boxes = []
        confs = []
        kps_all = []

        # ===== 1. decode =====
        for i in range(len(scores)):

            raw_score = np.clip(scores[i][0], -100, 100)
            score = sigmoid(raw_score)

            if score < 0.8:
                continue

            dx, dy, dw, dh = regress[i][:4]
            ax, ay, aw, ah = self.anchors[i]

            # ===== 正确 BlazePalm decode =====
            cx = dx / 192.0 + ax
            cy = dy / 192.0 + ay
            w = dw / 192.0
            h = dh / 192.0

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            x1 = np.clip(x1, 0, 1)
            y1 = np.clip(y1, 0, 1)
            x2 = np.clip(x2, 0, 1)
            y2 = np.clip(y2, 0, 1)

            kps = decode_kps(regress[i], self.anchors[i])

            boxes.append([x1, y1, x2, y2])
            confs.append(score)
            kps_all.append(kps)

        if len(boxes) == 0:
            return []

        keep = nms(boxes, confs)

        h_img, w_img = shape
        results = []

        # ===== 2. ROI计算 =====
        # ===== 2. ROI计算（完全对齐MediaPipe）=====
        # ===== 2. ROI计算（改进版）=====
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            kps = kps_all[i]

            # ===== 1. palm box =====
            px1 = int(x1 * w_img)
            py1 = int(y1 * h_img)
            px2 = int(x2 * w_img)
            py2 = int(y2 * h_img)

            # ===== 2. 关键点 =====
            wrist = kps[0]
            middle = kps[2]

            # ===== 3. 手方向 =====
            dx = middle[0] - wrist[0]
            dy = middle[1] - wrist[1]

            angle = np.arctan2(dy, dx)
            rotation = np.pi / 2 - angle  # MediaPipe对齐

            # ===== ⭐ 4. center（向手指偏移）=====
            shift = 1.0  # ⭐ 从0.5提升到0.6
            cx = wrist[0] + dx * shift
            cy = wrist[1] + dy * shift

            # ===== ⭐ 5. size（核心升级：沿方向计算）=====
            length, width = compute_roi_size(kps, dx, dy)

            # ===== 6. 构造旋转ROI =====
            cos = np.cos(rotation)
            sin = np.sin(rotation)

            forward_scale = 1.2  # ⭐ 手指方向
            backward_scale = 1.1  # ⭐ 手腕方向
            side_scale = 1.2  # ⭐ 横向

            half_w = width * side_scale
            half_l_forward = length * forward_scale
            half_l_backward = length * backward_scale

            pts = np.array([
                [-half_w, -half_l_backward],  # 左后
                [half_w, -half_l_backward],  # 右后
                [half_w, half_l_forward],  # 右前（手指）
                [-half_w, half_l_forward],  # 左前
            ])

            # 旋转 + 平移
            roi_pts = []
            for x, y in pts:
                rx = x * cos - y * sin + cx
                ry = x * sin + y * cos + cy
                roi_pts.append([rx, ry])

            roi_pts = np.array(roi_pts)

            # ===== 7. 转像素坐标 =====
            roi_pts[:, 0] *= w_img
            roi_pts[:, 1] *= h_img

            # ===== 8. 外接矩形 =====
            rx1 = int(np.min(roi_pts[:, 0]))
            ry1 = int(np.min(roi_pts[:, 1]))
            rx2 = int(np.max(roi_pts[:, 0]))
            ry2 = int(np.max(roi_pts[:, 1]))

            results.append({
                "score": confs[i],
                "box": [px1, py1, px2, py2],
                "boxFromRoi": [rx1, ry1, rx2, ry2],
                "rotated_roi": roi_pts.astype(int).tolist(),
                "kps": (kps * [w_img, h_img]).astype(int).tolist()
            })
        return results


# ===============================
# BlazeHand
# ===============================
class HandLandmark:
    def __init__(self,model):
        self.sess = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
        self.input = self.sess.get_inputs()[0].name

    def preprocess(self,img):
        h,w = img.shape[:2]
        im = cv2.resize(img,(224,224))
        im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        im = im.astype(np.float32)/255.
        im = (im-0.5)/0.5
        im = np.expand_dims(im,0)
        return im,(h,w)

    def infer(self,img):
        inp,shape = self.preprocess(img)
        out = self.sess.run(None,{self.input:inp})

        lm = out[0].reshape(21,3)  # [63]
        presence = out[1][0][0]

        if presence<0.5:
            return None

        h,w = shape
        pts=[]
        for x,y,z in lm:
            pts.append((int(x),int(y),z))

        return pts


# ===============================
# draw
# ===============================
CONN=[
(0,1),(1,2),(2,3),(3,4),
(0,5),(5,6),(6,7),(7,8),
(0,9),(9,10),(10,11),(11,12),
(0,13),(13,14),(14,15),(15,16),
(0,17),(17,18),(18,19),(19,20),
(5,9),(9,13),(13,17)
]

def draw(img,pts):
    for x,y,_ in pts:
        cv2.circle(img,(x,y),3,(0,255,0),-1)
    for i,j in CONN:
        cv2.line(img,pts[i][:2],pts[j][:2],(255,200,0),2)


# ===============================
# pipeline
# ===============================
def run_image(det,land,img_path):
    img=cv2.imread(img_path)

    boxes=det.infer(img)

    for x1,y1,x2,y2,_ in boxes:
        roi=img[y1:y2,x1:x2]
        if roi.size==0:
            continue

        pts=land.infer(roi)
        if pts is None:
            continue

        pts=[(x+x1,y+y1,z) for x,y,z in pts]

        draw(img,pts)
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,255),2)

    cv2.imshow("res",img)
    cv2.waitKey(0)

def order_points(pts):
    pts = np.array(pts, dtype=np.float32)

    # 左上 = x+y 最小
    # 右下 = x+y 最大
    s = pts.sum(axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]

    # 右上 = x-y 最小
    # 左下 = x-y 最大
    diff = np.diff(pts, axis=1)
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    return np.array([tl, tr, br, bl], dtype=np.float32)

def crop_rotated_roi(img, roi_pts, out_size=224):
    pts = np.array(roi_pts, dtype=np.float32)

    # ⭐ 排序（关键！！）
    pts = order_points(pts)

    dst = np.array([
        [0, 0],
        [out_size - 1, 0],
        [out_size - 1, out_size - 1],
        [0, out_size - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(img, M, (out_size, out_size))

    return crop, M

def run_cam(det, land):
    cap = cv2.VideoCapture(1)

    while True:
        ret, img = cap.read()
        if not ret:
            break

        results = det.infer(img)

        for res in results:
            score = res["score"]
            x1, y1, x2, y2 = res["box"]
            rx1, ry1, rx2, ry2 = res["boxFromRoi"]
            kps = res["kps"]

            # ===== 4. rotated ROI（蓝）=====
            if "rotated_roi" in res:
                pts = np.array(res["rotated_roi"], dtype=np.int32)
                cv2.polylines(img, [pts], True, (255, 0, 0), 2)

                # ===== 5. crop ROI =====
                # ===== 5. crop ROI =====
                crop, M = crop_rotated_roi(img, pts)

                if crop is None or crop.size == 0:
                    continue

                # ===== ⭐ 显示 crop（新增）=====
                h_crop, w_crop = crop.shape[:2]
                display_size = 150
                scale = display_size / max(h_crop, w_crop)

                new_w = int(w_crop * scale)
                new_h = int(h_crop * scale)

                crop_small = cv2.resize(crop, (new_w, new_h))
                img[0:new_h, 0:new_w] = crop_small

                # ===== 6. landmark =====
                pts_land = land.infer(crop)

                if pts_land is None:
                    continue

                # ===== 7. 坐标反变换回原图 =====
                M_inv = np.linalg.inv(M)

                mapped = []
                for x, y, z in pts_land:
                    src = np.array([x, y, 1.0])
                    dst = M_inv @ src
                    dst /= dst[2]

                    mapped.append((int(dst[0]), int(dst[1]), z))

                # ===== 8. 画关键点 =====
                draw(img, mapped)

            # ===== 9. score =====

            # ===== 1. palm box（黄）=====
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

            # ===== 2. ROI box（绿）=====
            cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)

            # ===== 3. 关键点（红）=====
            for (kx, ky) in kps:
                cv2.circle(img, (kx, ky), 3, (0, 0, 255), -1)
            cv2.putText(
                img,
                f"{score:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

        cv2.imshow("cam", img)

        if cv2.waitKey(1) == 27:
            break

    cap.release()



# ===============================
# main
# ===============================
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--det",required=True)
    parser.add_argument("--land",required=True)
    parser.add_argument("--img",default=None)
    parser.add_argument("--cam",action="store_true")

    args=parser.parse_args()

    det=PalmDetector(args.det)
    land=HandLandmark(args.land)

    if args.cam:
        run_cam(det,land)
    else:
        run_image(det,land,args.img)