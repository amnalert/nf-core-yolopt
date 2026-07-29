import torch
import torchvision.models as models
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import argparse
import os
import time

parser = argparse.ArgumentParser()

parser.add_argument("--model", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--num-classes", type=int, required=True)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--workers", type=int, default=0)
parser.add_argument("--run-idx", required=True)

args = parser.parse_args()

MODEL_CONFIGS = {
    # Vision Transformer
    "vit_b_16": {
        "classifier": "heads.head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "vit_b_32": {
        "classifier": "heads.head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "vit_l_16": {
        "classifier": "heads.head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "vit_l_32": {
        "classifier": "heads.head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "vit_h_14": {
        "classifier": "heads.head",
        "img_size": 224,
        "weights": "DEFAULT",
    },

    # Swin
    "swin_t": {
        "classifier": "head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "swin_s": {
        "classifier": "head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "swin_b": {
        "classifier": "head",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "swin_v2_t": {
        "classifier": "head",
        "img_size": 256,
        "weights": "DEFAULT",
    },
    "swin_v2_s": {
        "classifier": "head",
        "img_size": 256,
        "weights": "DEFAULT",
    },
    "swin_v2_b": {
        "classifier": "head",
        "img_size": 256,
        "weights": "DEFAULT",
    },

    # MaxViT
    "maxvit_t": {
        "classifier": "classifier.5",
        "img_size": 224,
        "weights": "DEFAULT",
    },

    # ConvNeXt (not technically a transformer, but similar usage)
    "convnext_tiny": {
        "classifier": "classifier.2",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "convnext_small": {
        "classifier": "classifier.2",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "convnext_base": {
        "classifier": "classifier.2",
        "img_size": 224,
        "weights": "DEFAULT",
    },
    "convnext_large": {
        "classifier": "classifier.2",
        "img_size": 224,
        "weights": "DEFAULT",
    },
}

def main():
    print("Models loading...")
    available_models = [
        name for name in dir(models)
        if not name.startswith("_")
    ]
    if args.model not in available_models:
        raise ValueError(
            f"{args.model} not found in torchvision.models"
        )

    num_classes = args.num_classes
    model_fn = getattr(models, args.model)
    model = model_fn(weights="DEFAULT")

    if hasattr(model, "heads"):
        # Vision Transformer
        in_features = model.heads.head.in_features
        model.heads.head = torch.nn.Linear(
            in_features,
            num_classes
        )
    elif hasattr(model, "head"):
        # Swin Transformer
        in_features = model.head.in_features
        model.head = torch.nn.Linear(
            in_features,
            num_classes
        )
    else:
        raise ValueError(
            f"Unknown classifier structure for {args.model}"
        )

    print("Transforms loading...")

    train_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ])

    print("Data loading...")

    train_dataset = ImageFolder(
        os.path.join(args.dataset, "train"),
        transform=train_transform
    )

    val_dataset = ImageFolder(
        os.path.join(args.dataset, "val"),
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    print("Loading loss function...")
    criterion = torch.nn.CrossEntropyLoss()

    print("Loading optimizer...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05
    )

    print("Loading device...")
    dv = "cpu"
    if (torch.cuda.is_available()):
        print("Cuda available! Using gpu.")
        dv = "cuda"
    device = torch.device(dv)
    model.to(device)

    print("Beginning training loop...")
    best_accuracy = 0.0
    for epoch in range(100):
        start_time = time.perf_counter()

        # Training
        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                pred = outputs.argmax(1)

                correct += (pred == labels).sum().item()
                total += labels.size(0)

        accuracy = correct / total
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        print(
            f"Epoch {epoch+1:3d}/100 | "
            f"Loss: {avg_loss:.4f} | "
            f"Time: {execution_time:.4f}"
        )

        # Saving
        if accuracy > best_accuracy:
            print(f"^^^^^ New best! ^^^^^")

            best_accuracy = accuracy
            
            model_base = args.model
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "accuracy": accuracy,
            }, f"{args.run_idx}_{model_base}.pt")

if __name__ == "__main__":
    main()