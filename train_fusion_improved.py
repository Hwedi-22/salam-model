import json
import os
import random
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_image_samples(data_av_dir, max_per_class=800):
    samples = []
    for folder_name, label in [("HDS", 0), ("SDS", 1)]:
        root_cls = os.path.join(data_av_dir, folder_name)
        if not os.path.isdir(root_cls):
            continue
        cls_imgs = []
        for r, _, fs in os.walk(root_cls):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    cls_imgs.append(os.path.join(r, f))
        random.Random(SEED).shuffle(cls_imgs)
        if max_per_class:
            cls_imgs = cls_imgs[:max_per_class]
        samples.extend([(p, label) for p in cls_imgs])
    random.Random(SEED).shuffle(samples)
    return samples


def load_text_samples(data_dir, max_per_class=800):
    frames = []
    for fname in ["arabic_depression_clean.csv", "english_depression_clean.csv"]:
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
        text_col = "text" if "text" in df.columns else (str_cols[0] if str_cols else df.columns[0])
        label_col = "label" if "label" in df.columns else [c for c in df.columns if c != text_col][0]

        sub = df[[text_col, label_col]].dropna().copy()
        sub.columns = ["text", "label"]
        sub["text"] = sub["text"].astype(str).str.strip()
        sub = sub[sub["text"].str.len() >= 5]
        sub["label"] = pd.to_numeric(sub["label"], errors="coerce")
        sub = sub[sub["label"].isin([0, 1])]
        sub["label"] = sub["label"].astype(int)
        frames.append(sub)

    if not frames:
        return []

    all_df = pd.concat(frames, ignore_index=True)
    zeros = all_df[all_df["label"] == 0].sample(
        n=min(max_per_class, int((all_df["label"] == 0).sum())), random_state=SEED
    )
    ones = all_df[all_df["label"] == 1].sample(
        n=min(max_per_class, int((all_df["label"] == 1).sum())), random_state=SEED
    )
    balanced = pd.concat([zeros, ones], ignore_index=True).sample(frac=1.0, random_state=SEED)
    return list(zip(balanced["text"].tolist(), balanced["label"].tolist()))


def get_text_scores(texts, base_dir):
    ar_path = os.path.join(base_dir, "outputs_ar", "baseline_model.joblib")
    en_path = os.path.join(base_dir, "outputs_en", "baseline_model.joblib")
    ar_bundle = joblib.load(ar_path) if os.path.exists(ar_path) else None
    en_bundle = joblib.load(en_path) if os.path.exists(en_path) else None

    scores = []
    for txt in texts:
        has_ar = any("\u0600" <= ch <= "\u06ff" for ch in txt)
        bundle = ar_bundle if (has_ar and ar_bundle is not None) else (en_bundle or ar_bundle)
        if bundle is None:
            scores.append(0.5)
            continue
        probs = bundle["pipeline"].predict_proba([txt])[0]
        classes = list(bundle["pipeline"].classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        scores.append(float(probs[pos_idx]))
    return np.array(scores, dtype=np.float32)


def get_image_scores(img_paths, base_dir, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(model.fc.in_features, 1),
        nn.Sigmoid(),
    )
    pth_path = os.path.join(base_dir, "avdd_depression_model.pth")
    if os.path.exists(pth_path):
        state = torch.load(pth_path, map_location=device)
        model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    scores = []
    batch = []
    batch_size = 32

    def flush():
        if not batch:
            return
        inp = torch.stack(batch).to(device)
        with torch.no_grad():
            out = model(inp).squeeze(1).cpu().numpy()
        scores.extend(out.tolist())
        batch.clear()

    for p in img_paths:
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            im = Image.new("RGB", (224, 224))
        batch.append(tfm(im))
        if len(batch) >= batch_size:
            flush()
    flush()

    return np.array(scores, dtype=np.float32)


class FusionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def train_one_fold(X_tr, y_tr, X_va, y_va, device, epochs=30):
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)),
        batch_size=32,
        shuffle=True,
    )
    model = FusionClassifier().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_probs = model(torch.tensor(X_va, dtype=torch.float32).to(device)).squeeze(1).cpu().numpy()
        val_loss = float(nn.BCELoss()(torch.tensor(val_probs), torch.tensor(y_va, dtype=torch.float32)).item())

    preds = (val_probs >= 0.5).astype(int)
    return {
        "val_loss": val_loss,
        "accuracy": float(accuracy_score(y_va, preds)),
        "precision": float(precision_score(y_va, preds, zero_division=0)),
        "recall": float(recall_score(y_va, preds, zero_division=0)),
        "f1": float(f1_score(y_va, preds, zero_division=0)),
        "state_dict": model.state_dict(),
    }


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_av_dir = os.path.join(base_dir, "data_av")
    data_dir = os.path.join(base_dir, "data")
    out_dir = os.path.join(base_dir, "outputs_fusion")
    os.makedirs(out_dir, exist_ok=True)

    img_samples = collect_image_samples(data_av_dir, max_per_class=800)
    txt_samples = load_text_samples(data_dir, max_per_class=800)

    imgs_0 = [p for p, y in img_samples if y == 0]
    imgs_1 = [p for p, y in img_samples if y == 1]
    txts_0 = [t for t, y in txt_samples if y == 0]
    txts_1 = [t for t, y in txt_samples if y == 1]

    k0 = min(len(imgs_0), len(txts_0))
    k1 = min(len(imgs_1), len(txts_1))
    if k0 < 10 or k1 < 10:
        print("❌ بيانات غير كافية لتدريب الـ Fusion.")
        return

    paired_imgs = imgs_0[:k0] + imgs_1[:k1]
    paired_txts = txts_0[:k0] + txts_1[:k1]
    paired_labels = np.array([0] * k0 + [1] * k1, dtype=np.int64)

    idx = np.arange(len(paired_labels))
    random.Random(SEED).shuffle(idx)
    paired_imgs = [paired_imgs[i] for i in idx]
    paired_txts = [paired_txts[i] for i in idx]
    paired_labels = paired_labels[idx]

    print(f"🔄 جاري استخراج الدرجات لـ {len(paired_labels)} زوج (صورة + نص)...")
    v_scores = get_image_scores(paired_imgs, base_dir, device)
    t_scores = get_text_scores(paired_txts, base_dir)
    X = np.stack([v_scores, t_scores], axis=1)
    y = paired_labels

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_results = []
    best_fold_acc = -1.0
    best_state = None

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        res = train_one_fold(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], device=device, epochs=30)
        fold_results.append(res)
        print(
            f"Fold {fold}/5 | Val Loss: {res['val_loss']:.4f} | "
            f"Acc: {res['accuracy']:.4f} | F1: {res['f1']:.4f}"
        )
        if res["accuracy"] >= best_fold_acc:
            best_fold_acc = res["accuracy"]
            best_state = res["state_dict"]

    X_tr_s, X_va_s, y_tr_s, y_va_s = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    holdout_res = train_one_fold(X_tr_s, y_tr_s, X_va_s, y_va_s, device=device, epochs=30)

    weights_path = os.path.join(out_dir, "salam_fusion_model.pth")
    torch.save(best_state or holdout_res["state_dict"], weights_path)

    summary = {
        "total_pairs": int(len(y)),
        "cv_5fold_mean_accuracy": round(float(np.mean([r["accuracy"] for r in fold_results])), 4),
        "cv_5fold_std_accuracy": round(float(np.std([r["accuracy"] for r in fold_results])), 4),
        "cv_5fold_mean_f1": round(float(np.mean([r["f1"] for r in fold_results])), 4),
        "stratified_val_samples": int(len(y_va_s)),
        "stratified_val_loss": round(holdout_res["val_loss"], 4),
        "stratified_val_accuracy": round(holdout_res["accuracy"], 4),
        "stratified_val_precision": round(holdout_res["precision"], 4),
        "stratified_val_recall": round(holdout_res["recall"], 4),
        "stratified_val_f1": round(holdout_res["f1"], 4),
    }

    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ تم تدريب وتقييم الـ Fusion بـ 5-Fold CV و Stratified Split!")
    print(f"💾 الأوزان محفوظة في: {weights_path}")
    print("🏆 ملخص نتائج الـ Fusion:", summary)


if __name__ == "__main__":
    main()