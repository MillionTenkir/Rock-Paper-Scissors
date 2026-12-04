import torch
from model import build_gesture_model

MODEL_PATH = "models/gesture_mobilenetv2.pth"
ONNX_PATH = "models/gesture_mobilenetv2.onnx"

model = build_gesture_model(num_classes=3, freeze_backbone=True)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    input_names=["input"],
    output_names=["logits"],
    opset_version=14,
    dynamo=False,
)

print(f"Exported single-file model to {ONNX_PATH}")