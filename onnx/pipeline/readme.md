infer_hand_gesture.py

  模型适配：

  - 检测器：3 个 YOLOv5Pose 原始特征头
  - Landmark：[1,63]，输入 [1,3,224,224]
  - 分类器：输入 [1,1,1,42]，输出 13 类

  摄像头运行：

  python infer_hand_gesture.py \
    --mode camera \
    --det_model A17.0.2.onnx \
    --landmark_model hand_landmarks.onnx \
    --cls_model hand_classify.onnx \
    --camera_id 0 \
    --debug

  文件夹运行：

  python infer_hand_gesture.py \
    --mode image_folder \
    --det_model A17.0.2.onnx \
    --landmark_model hand_landmarks.onnx \
    --cls_model hand_classify.onnx \
    --image_dir ./images \
    --output_dir ./outputs

  注意事项：

  - 修改脚本顶部的 GESTURE_LABELS，使类别顺序与训练标签一致。
  - 当前检测器使用标准 YOLOv5 anchors；若框位置异常，需要通过 --det_anchors 传入
    训练时的 anchors。

  - Landmark 异常时尝试 --landmark_norm minus_one_one。
  - 模型包含两个 63 维输出，默认选第 0 个；可用 --landmark_output_index 调整。
  - 多手检测可设置 --max_hands 2。