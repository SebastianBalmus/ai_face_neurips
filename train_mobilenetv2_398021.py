# run with:
#     python train_mobilenetv2_398021.py \
#   --model="mobilenet_v2" \
#   --batch_size=256 \
#   --epochs=20 \
#   --loss_function="CrossEntropyLoss" \
#   --augment="True" \
#   --pretrained="no" \
#   --train_path="dataset/combined"

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    auc,
)
import argparse
from aim import Run


class CustomDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]["Image Path"]
        image = Image.open(img_path).convert("RGB")
        label = self.dataframe.iloc[idx]["Target"]

        if self.transform:
            image = self.transform(image)

        return image, label


def set_seed(seed=42):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)

# set model, batch size, image size, epochs, learning rate, weight decay, number of classes as parameters when running from cli
parser = argparse.ArgumentParser(
    description="Train a model model on AI-Face-FairnessBench"
)

parser.add_argument(
    "--model",
    type=str,
    required=True,
    help="Model architecture from torchvision.models (e.g., resnet18, mobilenet_v3_large)",
)
parser.add_argument(
    "--batch_size", type=int, default=512, help="Batch size for training"
)
parser.add_argument(
    "--img_size", type=int, default=224, help="Image size (height and width)"
)
parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
parser.add_argument(
    "--loss_function",
    type=str,
    default="CrossEntropyLoss",
    help="Loss function to use (e.g., BCEWithLogitsLoss, CrossEntropyLoss)",
)
parser.add_argument(
    "--learning_rate", type=float, default=1e-4, help="Learning rate for optimizer"
)
parser.add_argument(
    "--weight_decay", type=float, default=1e-4, help="Weight decay for optimizer"
)
parser.add_argument(
    "--num_classes", type=int, default=2, help="Number of output classes"
)
parser.add_argument(
    "--train_path",
    type=str,
    default="dataset",
    help="Path to the folder with the train and val csv.",
)
parser.add_argument(
    "--augment", type=bool, default=False, help="Use data augmentation for training"
)
parser.add_argument(
    "--pretrained",
    type=str,
    default="IMAGENET1K_V1",
    help="Use pretrained weights from ImageNet, type no if not.",
)


class RGB2YUV:
    def __call__(self, img):
        return img.convert("YCbCr")


class AddGaussianNoise(torch.nn.Module):
    def __init__(self, mean=0.0, std=0.05, p=0.5):
        super().__init__()
        self.mean = mean
        self.std = std
        self.p = p

    def forward(self, img):
        if torch.rand(1) < self.p:
            noise = torch.randn_like(img) * self.std + self.mean
            img = img + noise
            img = torch.clamp(img, 0.0, 1.0)
        return img


transform = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize((224, 224)),
        RGB2YUV(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=[0.502, 0.390, 0.344], std=[0.267, 0.233, 0.227]
        ),
    ]
)

aug_transform = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize((224, 224)),
        RGB2YUV(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.RandomRotation(degrees=15),
        torchvision.transforms.RandomHorizontalFlip(p=0.5),
        torchvision.transforms.RandomAutocontrast(p=0.5),
        torchvision.transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15
        ),
        torchvision.transforms.RandomPerspective(distortion_scale=0.25, p=1),
        torchvision.transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.5, 3)),
        AddGaussianNoise(mean=0.0, std=0.03, p=0.5),
        torchvision.transforms.Normalize(
            mean=[0.502, 0.390, 0.344], std=[0.267, 0.233, 0.227]
        ),
    ]
)

args = parser.parse_args()

run = Run(repo=".")

run["parameters"] = {
    "model": args.model,
    "batch_size": args.batch_size,
    "img_size": args.img_size,
    "epochs": args.epochs,
    "loss_function": args.loss_function,
    "learning_rate": args.learning_rate,
    "weight_decay": args.weight_decay,
    "num_classes": args.num_classes,
    "train_path": args.train_path,
    "augment": args.augment,
    "pretrained": args.pretrained,
}

output_dir = f"models/{args.model}_{args.loss_function}_lr{args.learning_rate}_wd{args.weight_decay}_bs{args.batch_size}_ep{args.epochs}_{'aug' if args.augment else 'noaug'}_{'pretrained' if args.pretrained != 'no' else 'no_pretrained'}"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

train_dataset = pd.read_csv(os.path.join(args.train_path, "train.csv"))
val_dataset = pd.read_csv(os.path.join(args.train_path, "val.csv"))

if args.augment:
    train_data = CustomDataset(train_dataset, transform=aug_transform)
    print("Using data augmentation for training.")
else:
    train_data = CustomDataset(train_dataset, transform=transform)

val_data = CustomDataset(val_dataset, transform=transform)

train_loader = DataLoader(
    train_data, batch_size=args.batch_size, shuffle=True, num_workers=16
)
val_loader = DataLoader(
    val_data, batch_size=args.batch_size, shuffle=False, num_workers=16
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(model, optimizer, epochs, scheduler, device, criterion):
    best_val_acc = 0.0
    metrics = pd.DataFrame(
        columns=[
            "epoch",
            "train_loss",
            "train_acc",
            "val_acc",
            "pr_auc_ap",
            "pr_auc_trapz",
            "roc_auc",
            "eer",
            "eer_threshold",
        ]
    )

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for idx, (inputs, labels) in enumerate(tqdm(train_loader)):
            if args.loss_function == "CrossEntropyLoss":
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                epoch_loss = running_loss / len(train_data)
                epoch_acc = running_corrects.double() / len(train_data)

            elif args.loss_function == "BCEWithLogitsLoss":  # BCEWithLogitsLoss
                inputs = inputs.to(device)
                labels = labels.float().to(device).unsqueeze(1)

                optimizer.zero_grad()
                logits = model(inputs)  # [B,1] raw scores
                loss = criterion(logits, labels)  # works now
                loss.backward()
                optimizer.step()

                # accuracy / preds
                probs = torch.sigmoid(logits)  # [B,1]
                preds = (probs >= 0.5).long()  # [B,1]
                running_corrects += (preds.squeeze(1) == labels.squeeze(1).long()).sum()

                epoch_loss = loss.item()  # running_loss / len(train_data)
                epoch_acc = running_corrects.double() / len(train_data)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}")

        model.eval()
        val_running_corrects = 0
        all_val_labels = []
        all_val_preds = []

        if args.loss_function == "CrossEntropyLoss":
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)

                    val_running_corrects += torch.sum(preds == labels.data)
                    all_val_labels.extend(labels.cpu().numpy())
                    all_val_preds.extend(
                        torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                    )
            val_epoch_acc = val_running_corrects.double() / len(val_data)
            print(f"Validation Acc: {val_epoch_acc:.4f}")
        elif args.loss_function == "BCEWithLogitsLoss":
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs = inputs.to(device)

                    labels = labels.float().to(device).unsqueeze(1)
                    outputs = model(inputs)  # [B,1] raw scores
                    probs = torch.sigmoid(outputs)  # [B,1]
                    preds = (probs >= 0.5).long()  # [B,1]
                    val_running_corrects += (
                        preds.squeeze(1) == labels.squeeze(1).long()
                    ).sum()
                    all_val_labels.extend(labels.cpu().numpy())
                    all_val_preds.extend(probs.cpu().numpy())

            val_epoch_acc = val_running_corrects.double() / len(val_data)
            print(f"Validation Acc: {val_epoch_acc:.4f}")

        run.track(epoch_loss, name="train/loss", epoch=epoch)
        run.track(epoch_acc.item(), name="train/accuracy", epoch=epoch)
        run.track(val_epoch_acc.item(), name="val/accuracy", epoch=epoch)
        run.track(scheduler.get_last_lr()[0], name="learning_rate", epoch=epoch)

        # PR AUC (Average Precision)
        pr_ap = average_precision_score(all_val_labels, all_val_preds)

        # Trapezoidal PR area (optional; different from AP)
        precision, recall, _ = precision_recall_curve(all_val_labels, all_val_preds)
        pr_auc_trapz = auc(recall, precision)  # x=recall (monotonic), y=precision

        # ROC AUC
        fpr, tpr, _ = roc_curve(all_val_labels, all_val_preds)
        roc_auc = auc(fpr, tpr)  # or: roc_auc_score(all_test_labels, all_test_preds)

        # equal error rate (EER)
        fnr = 1 - tpr
        eer_threshold = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]

        val_acc = val_running_corrects.double() / len(val_data)
        print(
            f"Metrics at epoch {epoch}: Val Acc: {val_acc:.4f}, PR AUC (AP): {pr_ap:.4f}, PR AUC (trapz): {pr_auc_trapz:.4f}, ROC AUC: {roc_auc:.4f}, EER: {eer:.4f} at threshold {eer_threshold:.4f}"
        )

        metrics = pd.concat(
            [
                metrics,
                pd.DataFrame(
                    {
                        "epoch": [epoch],
                        "train_loss": [epoch_loss],
                        "train_acc": [epoch_acc.item()],
                        "val_acc": [val_acc.item()],
                        "pr_auc_ap": [pr_ap],
                        "pr_auc_trapz": [pr_auc_trapz],
                        "roc_auc": [roc_auc],
                        "eer": [eer],
                        "eer_threshold": [eer_threshold],
                    }
                ),
            ],
            ignore_index=True,
        )

        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), output_dir + f"/best_{args.model}_model.pth")

        torch.save(
            model.state_dict(), output_dir + f"/epoch{epoch}_{args.model}_model.pth"
        )

        scheduler.step(
            metrics=(
                val_epoch_acc
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                else None
            )
        )

    metrics.to_csv(os.path.join(output_dir, "training_metrics.csv"), index=False)
    print("Training complete. Best validation accuracy: {:.4f}".format(best_val_acc))


def predict_test(model, device, batch_size):
    test_csv_path = "/home/bogdan/ai_face_neurips/ici_innolabs/dataset/test.csv"
    test_dataset = pd.read_csv(test_csv_path)
    test_data = CustomDataset(test_dataset, transform=transform)
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=16
    )

    print("Evaluating on test set...")
    model.eval()
    test_running_corrects = 0
    all_test_labels = []
    all_test_preds = []

    if args.loss_function == "CrossEntropyLoss":
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)

                test_running_corrects += torch.sum(preds == labels.data)
                all_test_labels.extend(labels.cpu().numpy())
                all_test_preds.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())
    else:  # BCEWithLogitsLoss
        with torch.no_grad():
            for inputs, labels in test_loader:

                inputs = inputs.to(device)
                labels = labels.float().to(device).unsqueeze(1)
                outputs = model(inputs)  # [B,1] raw scores
                probs = torch.sigmoid(outputs)  # [B,1]
                preds = (probs >= 0.5).long()  # [B,1]
                test_running_corrects += (
                    preds.squeeze(1) == labels.squeeze(1).long()
                ).sum()
                all_test_labels.extend(labels.cpu().numpy())
                all_test_preds.extend(probs.cpu().numpy())

    # test_acc = test_running_corrects.double() / len(test_data)
    # print(f'Final Test Acc: {test_acc:.4f}')

    # PR AUC (Average Precision)
    pr_ap = average_precision_score(all_test_labels, all_test_preds)
    print(f"Test PR (Average Precision): {pr_ap:.4f}")

    # Trapezoidal PR area (optional; different from AP)
    precision, recall, _ = precision_recall_curve(all_test_labels, all_test_preds)
    pr_auc_trapz = auc(recall, precision)  # x=recall (monotonic), y=precision
    print(f"Test PR AUC (trapezoid): {pr_auc_trapz:.4f}")

    # ROC AUC
    fpr, tpr, _ = roc_curve(all_test_labels, all_test_preds)
    roc_auc = auc(fpr, tpr)  # or: roc_auc_score(all_test_labels, all_test_preds)
    print(f"Test ROC AUC: {roc_auc:.4f}")

    # equal error rate (EER)
    fnr = 1 - tpr
    eer_threshold = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    print(f"Test EER: {eer:.4f} at threshold {eer_threshold:.4f}")

    test_acc = test_running_corrects.double() / len(test_data)
    print(f"Final Test Acc: {test_acc:.4f}")

    # export results to txt file
    with open(os.path.join(output_dir, "test_results.txt"), "w") as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Test PR (Average Precision): {pr_ap:.4f}\n")
        f.write(f"Test PR AUC (trapezoid): {pr_auc_trapz:.4f}\n")
        f.write(f"Test ROC AUC: {roc_auc:.4f}\n")
        f.write(f"Test EER: {eer:.4f} at threshold {eer_threshold:.4f}\n")

    all_labels = pd.Series(all_test_labels, name="Actual")
    if args.loss_function == "CrossEntropyLoss":
        all_preds = pd.Series(all_test_preds, name="Predicted")
    else:
        all_preds = pd.Series([pred[0] for pred in all_test_preds], name="Predicted")
    results = pd.concat([all_labels, all_preds], axis=1)

    with open(os.path.join(output_dir, "submitted_scores.txt"), "w") as f:
        for idx, row in test_dataset.iterrows():
            f.write(
                f"{row['Image Path'].replace('/media/Datasets', '')}\t{results.iloc[idx]['Predicted']:.5f}\n"
            )
    print("Test predictions saved to", os.path.join(output_dir, "submitted_scores.txt"))


def main():
    if args.model.startswith("mobilenet_v3"):
        if args.pretrained != "no":
            model = models.__dict__[args.model](weights=args.pretrained)
        else:
            model = models.__dict__[args.model]()
        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features, args.num_classes
        )  # Binary classification
    elif args.model.startswith("resnet") or args.model.startswith("shufflenet"):
        if args.pretrained != "no":
            model = models.__dict__[args.model](weights=args.pretrained)
        else:
            model = models.__dict__[args.model]()
        model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    elif args.model.startswith("vit"):
        if args.pretrained != "no":
            model = models.__dict__[args.model](weights=args.pretrained)
        else:
            model = models.__dict__[args.model]()
        model.heads.head = nn.Linear(model.heads.head.in_features, args.num_classes)
    elif args.model.startswith("mobilenet_v2"):
        if args.pretrained != "no":
            model = models.__dict__[args.model](weights=args.pretrained)
        else:
            model = models.__dict__[args.model]()
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, args.num_classes
        )
        # model.load_state_dict(torch.load(f"{output_dir}_ep5/best_mobilenet_v2_model.pth"))
        # print("Loaded pretrained mobilenet_v2 model from mobilenet v2 epoch 5")
    elif args.model.startswith("efficientnet"):
        if args.pretrained != "no":
            model = models.__dict__[args.model](weights=args.pretrained)
        else:
            model = models.__dict__[args.model]()
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, args.num_classes
        )
    elif args.model.startswith("maxvit"):
        if args.pretrained != "no":
            model = models.__dict__[args.model](weights=args.pretrained)
        else:
            model = models.__dict__[args.model]()
        model.fc = nn.Linear(2048, args.num_classes)

        print("Loaded pretrained maxvit model from epoch 14")

    else:
        raise ValueError("Unsupported model architecture")
    model = model.to(device)

    if args.loss_function == "BCEWithLogitsLoss":
        criterion = nn.BCEWithLogitsLoss()
    elif args.loss_function == "CrossEntropyLoss":
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError("Unsupported loss function")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    # plateauau scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.1, patience=3
    )

    train(
        model=model,
        optimizer=optimizer,
        epochs=args.epochs,
        scheduler=scheduler,
        device=device,
        criterion=criterion,
    )

    predict_test(model, device, args.batch_size)


if __name__ == "__main__":
    main()
