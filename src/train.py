import os
import json
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import build_gesture_model

BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 0.0003
MODEL_SAVE_PATH = "models/gesture_mobilenetv2.pth"
HISTORY_SAVE_PATH = "models/training_history.json"

# check device processor
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Trainind on device: {device}")

# load data and build model
train_loader, val_loader, class_names = get_dataloaders(batch_size=BATCH_SIZE)
model = build_gesture_model(num_classes=len(class_names), freeze_backbone=True)
model = model.to(device)

# loss function and optimizer
criterion = nn.CrossEntropyLoss()

# so now I will need to pass only the trainable data
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

# we will need to keep track of mertics per epoch so that we can plot learning curves.
history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "classes": class_names
}

best_val_acc = 0.0
os.makedirs("models", exist_ok=True)

# Build the training and validation
for epoch in range(1, EPOCHS + 1):
    # --- PHASE A: TRAINING ---
    model.train()  # Enables Dropout layers
    running_train_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Step 1: Clear old gradients from the previous batch
        optimizer.zero_grad()

        # Step 2: Forward pass (compute predictions)
        outputs = model(images)

        # Step 3: Compute how wrong the predictions were
        loss = criterion(outputs, labels)

        # Step 4: Backpropagation (compute gradients via chain rule)
        loss.backward()

        # Step 5: Update weights using the computed gradients
        optimizer.step()

        # Track batch statistics
        running_train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, dim=1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

    epoch_train_loss = running_train_loss / total_train
    epoch_train_acc = (correct_train / total_train) * 100

    # --- PHASE B: VALIDATION ---
    model.eval()  # Disables Dropout so predictions are deterministic
    running_val_loss = 0.0
    correct_val = 0
    total_val = 0

    # Disable gradient tracking during validation (saves memory and speeds up inference)
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, dim=1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    epoch_val_loss = running_val_loss / total_val
    epoch_val_acc = (correct_val / total_val) * 100

    # Record metrics
    history["train_loss"].append(epoch_train_loss)
    history["train_acc"].append(epoch_train_acc)
    history["val_loss"].append(epoch_val_loss)
    history["val_acc"].append(epoch_val_acc)

    print(
        f"Epoch [{epoch:02d}/{EPOCHS:02d}] | "
        f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.1f}% | "
        f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.1f}%"
    )

    # Save checkpoint whenever validation accuracy reaches a new high
    if epoch_val_acc >= best_val_acc:
        best_val_acc = epoch_val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)

# Save metrics history to JSON for Day 5 plotting
with open(HISTORY_SAVE_PATH, "w") as f:
    json.dump(history, f, indent=2)

print(f"\nTraining complete! Best Validation Accuracy: {best_val_acc:.1f}%")
print(f"Saved best weights to {MODEL_SAVE_PATH}")