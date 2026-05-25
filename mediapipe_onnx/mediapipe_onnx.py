import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. 加载官方模型
base_options=python.BaseOptions(model_asset_path='hand_landmarker.task')
options=vision.HandLandmarkerOptions(base_options=base_options)
detector=vision.HandLandmarker.create_from_options(options)

# 2. 导出ONNX（需MediaPipe≥0.10.14）
detector.export_to_onnx('hand_landmarker.onnx')