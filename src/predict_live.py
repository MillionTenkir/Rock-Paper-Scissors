import time
import cv2
import torch
from PIL import Image
from torchvision import transforms

from dataset import IMAGENET_MEAN, IMAGENET_STD
from model import build_gesture_model

# setup of the device and class labels
CLASSES = ["paper", "rock", "scissors"]
MODEL_PATH = "models/gesture_mobilenetv2.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load the trained model and weights
model = build_gesture_model(num_classes=len(CLASSES), freeze_backbone=True)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# we should follow the exact pipeline for validation
preprocess = transforms.Compose([
    transforms.CenterCrop(400),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

# START CAM LIVE
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

print("Live inference started! Hold your hand inside the center box. Press 'q' to quit.")
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror the frame just like during data collection
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert OpenCV BGR image -> RGB PIL Image for torchvision transforms
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_frame)

    # Preprocess and add batch dimension: [3, 224, 224] -> [1, 3, 224, 224]
    input_tensor = preprocess(pil_img).unsqueeze(0).to(device)

    # 5. Forward pass (no gradients needed during inference)
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]  # Convert raw logits -> % probabilities
        confidence, pred_idx = torch.max(probabilities, dim=0)

    pred_label = CLASSES[pred_idx.item()].upper()
    conf_pct = confidence.item() * 100

    # Calculate FPS
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time)
    prev_time = curr_time

    # 6. Draw the 400x400 CenterCrop guide box so you know what the model actually sees
    box_size = 400
    x1 = max(0, (w - box_size) // 2)
    y1 = max(0, (h - box_size) // 2)
    cv2.rectangle(frame, (x1, y1), (x1 + box_size, y1 + box_size), (255, 200, 0), 2)

    # Display prediction, confidence, and individual class probabilities
    color = (0, 255, 0) if conf_pct > 75 else (0, 165, 255)
    cv2.putText(frame, f"Prediction: {pred_label} ({conf_pct:.1f}%)", (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    probs_text = (
        f"Paper: {probabilities[0]*100:.0f}% | "
        f"Rock: {probabilities[1]*100:.0f}% | "
        f"Scissors: {probabilities[2]*100:.0f}% | FPS: {fps:.1f}"
    )
    cv2.putText(frame, probs_text, (15, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Live Rock-Paper-Scissors Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()