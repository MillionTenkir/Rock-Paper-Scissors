import torch
import torch.nn as nn
from torchvision import models

def build_gesture_model(num_classes=3, freeze_backbone=True):
    # Will need mobilenetV2 because it has pretrained imagenet weights
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights= weights)

    # Fix the backpropagation from overwriting the pretrained edge filter
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
            for param in model.features[-3:].parameters():
                param.requires_grad = True
    
    # Inspect and replace final classification head.False
    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(128, num_classes),
    )

    return model

# Security check when running the file directly
if __name__ == "__main__":
    model = build_gesture_model(num_classes = 3, freeze_backbone=True)

    # add counter
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")


    dummy_batch = torch.randn(16,3,224,224)
    output_logits = model(dummy_batch)

    print("Input shape: ", dummy_batch.shape)   # Expected: [16, 3, 224, 224]
    print("Output shape:", output_logits.shape) # Expected: [16, 3]
    print("Sample raw output (logits) for image 0:", output_logits[0].detach())