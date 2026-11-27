import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class HDS_SDS_Dataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224))

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


def collect_samples_by_subject(data_av_dir, max_per_class=2500):
    class_dirs = [("HDS", 0), ("SDS", 1)]
    groups_by_label = {0: [], 1: []}

    for folder_name, label in class_dirs:
        root_cls = os.path.join(data_av_dir, folder_name)
        if not os.path.isdir(root_cls):
            continue

        subjects = sorted(
            [d for d in os.listdir(root_cls) if os.path.isdir(os.path.join(root_cls, d))]
        )
        cls_groups = []
        for subj in subjects:
            subj_path = os.path.join(root_cls, subj)
            imgs = []
            for r, _, fs in os.walk(subj_path):
                for f in fs:
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        imgs.append(os.path.join(r, f))
            if imgs:
                cls_groups.append((f"{folder_name}_{subj}", label, sorted(imgs)))

        random.Random(SEED).shuffle(cls_groups)
        if max_per_class:
            total = 0
            limited = []
            for g in cls_groups:
                if total + len(g[2]) > max_per_class and limited:
                    break
                limited.append(g)
                total += len(g[2])
            cls_groups = limited

        groups_by_label[label] = cls_groups

    return groups_by_label


def split_groups(grp_list, train_ratio=0.8):
    cut = max(1, int(len(grp_list) * train_ratio))
    train_samples = [(p, g[1]) for g in grp_list[:cut] for p in g[2]]
    val_samples = [(p, g[1]) for g in grp_list[cut:] for p in g[2]]
    return train_samples, val_samples


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            targets = labels.to(device).unsqueeze(1)
            probs = model(images)
            loss = criterion(probs, targets)
            total_loss += loss.item() * images.size(0)
            all_probs.extend(probs.squeeze(1).cpu().numpy().tolist())
            all_targets.extend(labels.numpy().tolist())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_targets, preds)
    prec = precision_score(all_targets, preds, zero_division=0)
    rec = recall_score(all_targets, preds, zero_division=0)
    f1 = f1_score(all_targets, preds, zero_division=0)
    return avg_loss, acc, prec, rec, f1


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 الجهاز المستخدم: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_av_dir = os.path.join(base_dir, "data_av")
    out_dir = os.path.join(base_dir, "outputs_av")
    os.makedirs(out_dir, exist_ok=True)

    groups_by_label = collect_samples_by_subject(data_av_dir, max_per_class=2500)
    hds_train, hds_val = split_groups(groups_by_label[0], 0.8)
    sds_train, sds_val = split_groups(groups_by_label[1], 0.8)

    train_samples = hds_train + sds_train
    val_samples = hds_val + sds_val
    random.Random(SEED).shuffle(train_samples)

    print(f"📊 عدد عينات التدريب (Train): {len(train_samples)} | عدد عينات التحقق (Val): {len(val_samples)}")
    if len(train_samples) == 0 or len(val_samples) == 0:
        print("❌ لا توجد عينات كافية في data_av.")
        return

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(HDS_SDS_Dataset(train_samples, train_transform), batch_size=32, shuffle=True)
    val_loader = DataLoader(HDS_SDS_Dataset(val_samples, val_transform), batch_size=32, shuffle=False)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(model.fc.in_features, 1),
        nn.Sigmoid(),
    )
    model = model.to(device)

    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    epochs = 8
    best_score = -1.0
    best_metrics = {}
    model_save_path = os.path.join(base_dir, "avdd_depression_model.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            targets = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            probs = model(images)
            loss = criterion(probs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        avg_train_loss = train_loss / len(train_loader.dataset)
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, criterion, device)
        combined_score = 0.5 * val_acc + 0.5 * val_f1
        scheduler.step(combined_score)

        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}"
        )

        if combined_score >= best_score:
            best_score = combined_score
            best_metrics = {
                "best_epoch": epoch,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "val_loss": round(float(val_loss), 4),
                "accuracy": round(float(val_acc), 4),
                "precision": round(float(val_prec), 4),
                "recall": round(float(val_rec), 4),
                "f1": round(float(val_f1), 4),
            }
            torch.save(model.state_dict(), model_save_path)

    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"\n✅ تم تحديث أفضل أوزان للصور في: {model_save_path}")
    print("🏆 أفضل نتائج التحقق (Visual):", best_metrics)


if __name__ == "__main__":
    main()