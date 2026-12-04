import json
import torch
import matplotlib.pyplot as plt
from dataset import get_dataloaders
from model import build_gesture_model

# load the data
with open("models/training_history.json", "r") as f:
    history = json.load(f)

epochs = range(1, len(history["train_loss"]) + 1)

#plot training vs validation and accuracy
fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12,5))
ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss")
ax1.plot(epochs, history["val_loss"], "o-", label="Validation Loss")
ax1.set_title("Loss Over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-Entropy Loss")
ax1.legend()
ax1.grid(True)

ax2.plot(epochs, history["train_acc"], "o-", label="Train Accuracy")
ax2.plot(epochs, history["val_acc"], "o-", label="Validation Accuracy")
ax2.set_title("Accuracy Over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig("assets/learning_curves.png", dpi=150)
print("Saved learning curve plot to assets/learning_curves.png")


# 3. Build a Confusion Matrix on the Validation Set
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, val_loader, class_names = get_dataloaders(batch_size=16)

model = build_gesture_model(num_classes=len(class_names), freeze_backbone=True)
model.load_state_dict(torch.load("models/gesture_mobilenetv2.pth", map_location=device))
model = model.to(device)
model.eval()

num_classes = len(class_names)
confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, dim=1)
        for true_label, pred_label in zip(labels, preds):
            confusion[true_label.item(), pred_label.item()] += 1

print("\nConfusion Matrix (Rows = Actual, Columns = Predicted):")
header = "Actual \\ Pred | " + " | ".join(f"{name:>8}" for name in class_names)
print(header)
print("-" * len(header))
for idx, name in enumerate(class_names):
    row_vals = " | ".join(f"{confusion[idx, col].item():>8}" for col in range(num_classes))
    print(f"{name:>13} | {row_vals}")