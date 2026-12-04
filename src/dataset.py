import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD =[0.229, 0.224, 0.225]

def get_dataloaders(data_dir="data", batch_size=16, img_size=224):
    train_transforms = transforms.Compose([
        transforms.CenterCrop(400),
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    # validation
    val_transforms = transforms.Compose([
        transforms.CenterCrop(400),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    # label folders
    train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=train_transforms)
    val_dataset = datasets.ImageFolder(root=f"{data_dir}/val", transform=val_transforms)

    # data loader group images into mini batches and shuffle training data every epoch
    train_loader = DataLoader(train_dataset, batch_size= batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size= batch_size, shuffle=False)

    return train_loader, val_loader, train_dataset.classes


# Quick sanity check when running this file directly
if __name__ == "__main__":
    train_loader, val_loader, class_names = get_dataloaders()

    print("Class mapping:", {name: idx for idx, name in enumerate(class_names)})
    print(f"Total training images: {len(train_loader.dataset)}")
    print(f"Total validation images: {len(val_loader.dataset)}")

    # Grab one mini-batch of images and labels to inspect their tensor shapes
    images, labels = next(iter(train_loader))
    print("Batch image tensor shape:", images.shape)  # Expected: [16, 3, 224, 224]
    print("Batch labels tensor:", labels)
    print("Min/Max pixel values after normalization:", round(images.min().item(), 2), round(images.max().item(), 2))