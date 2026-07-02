import tf2onnx

tf2onnx.convert.from_tflite(
    "gesture/hand_landmarks_detector.tflite",
    output_path="onnx/hand_landmarks.onnx",
    opset=11
)