import argparse
import os
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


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


def get_image_score(img_path, base_dir, device):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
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
    im = Image.open(img_path).convert("RGB")
    inp = tfm(im).unsqueeze(0).to(device)
    with torch.no_grad():
        score = float(model(inp).item())
    return score


def get_text_score(text, base_dir):
    ar_path = os.path.join(base_dir, "outputs_ar", "baseline_model.joblib")
    en_path = os.path.join(base_dir, "outputs_en", "baseline_model.joblib")
    ar_bundle = joblib.load(ar_path) if os.path.exists(ar_path) else None
    en_bundle = joblib.load(en_path) if os.path.exists(en_path) else None

    has_ar = any("\u0600" <= ch <= "\u06ff" for ch in text)
    bundle = ar_bundle if (has_ar and ar_bundle is not None) else (en_bundle or ar_bundle)
    if bundle is None:
        return 0.5
    probs = bundle["pipeline"].predict_proba([text])[0]
    classes = list(bundle["pipeline"].classes_)
    pos_idx = classes.index(1) if 1 in classes else -1
    return float(probs[pos_idx])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="مسار الصورة")
    parser.add_argument("--text", required=True, help="النص المراد تحليله")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fusion_weights_path = os.path.join(base_dir, "outputs_fusion", "salam_fusion_model.pth")

    img_score = get_image_score(args.image, base_dir, device)
    txt_score = get_text_score(args.text, base_dir)

    fusion_model = FusionClassifier().to(device)
    if os.path.exists(fusion_weights_path):
        fusion_model.load_state_dict(torch.load(fusion_weights_path, map_location=device))
    fusion_model.eval()

    x = torch.tensor([[img_score, txt_score]], dtype=torch.float32).to(device)
    with torch.no_grad():
        fused_score = float(fusion_model(x).item())

    label_pred = "مؤشرات ضيق/اكتئاب (1)" if fused_score >= 0.5 else "لا توجد مؤشرات قوية (0)"

    print("\n" + "=" * 48)
    print("📊 نتيجة التنبؤ المتكامل لمشروع SALAM Multimodal:")
    print(f"🖼️ نسبة احتمال الصور (Visual Score): {img_score:.4f}")
    print(f"📝 نسبة احتمال النص (Text Score):   {txt_score:.4f}")
    print(f"🔗 النتيجة المدمجة (Fusion Score): {fused_score:.4f}")
    print(f"🏷️ التصنيف: {label_pred}")
    print("=" * 48 + "\n")


if __name__ == "__main__":
    main()