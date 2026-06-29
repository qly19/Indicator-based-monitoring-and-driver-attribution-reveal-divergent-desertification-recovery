"""
详细模型评估：ViT + MLP 的 per-class metrics + confusion matrix
加载已训练的模型，生成论文所需的完整评估结果
"""
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             classification_report)

sys.path.insert(0, str(Path(__file__).parent))

from src.config import PATCHES_DIR, RESULTS_DIR, VIT_CONFIG, TRAIN_CONFIG, DESERT_CLASSES
from src.training.dataset import get_dataloaders
from src.models.vit_classifier import ViTSegmentor
from src.models.pixel_mlp import PixelMLP
from src.training.trainer import get_class_weights


@torch.no_grad()
def full_evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(y.numpy())

    preds = np.concatenate([p.reshape(-1) for p in all_preds])
    labels = np.concatenate([l.reshape(-1) for l in all_labels])

    oa = accuracy_score(labels, preds)
    kappa = cohen_kappa_score(labels, preds)
    f1_macro = f1_score(labels, preds, average='macro', zero_division=0)
    f1_weighted = f1_score(labels, preds, average='weighted', zero_division=0)
    precision = precision_score(labels, preds, average=None, zero_division=0, labels=[0,1,2,3])
    recall = recall_score(labels, preds, average=None, zero_division=0, labels=[0,1,2,3])
    f1_per = f1_score(labels, preds, average=None, zero_division=0, labels=[0,1,2,3])
    cm = confusion_matrix(labels, preds, labels=[0,1,2,3])

    return {
        "oa": float(oa), "kappa": float(kappa),
        "f1_macro": float(f1_macro), "f1_weighted": float(f1_weighted),
        "per_class": {
            DESERT_CLASSES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1_per[i]),
                "support": int(cm[i].sum()),
            } for i in range(4)
        },
        "confusion_matrix": cm.tolist(),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, _, test_loader = get_dataloaders(PATCHES_DIR, batch_size=64, num_workers=4)
    print(f"Test patches: {len(test_loader.dataset)}")

    results = {}

    # ViT
    vit_path = RESULTS_DIR / "models" / "vit_best.pth"
    if vit_path.exists():
        print("\n--- ViT ---")
        model = ViTSegmentor(**VIT_CONFIG).to(device)
        model.load_state_dict(torch.load(vit_path, weights_only=True, map_location=device))
        metrics = full_evaluate(model, test_loader, device)
        results["ViT"] = metrics
        print(f"OA={metrics['oa']:.4f} Kappa={metrics['kappa']:.4f} F1={metrics['f1_macro']:.4f}")
        print("Per-class F1:", {k: f"{v['f1']:.4f}" for k, v in metrics['per_class'].items()})
        print("Confusion Matrix:")
        for row in metrics['confusion_matrix']:
            print(f"  {row}")
        del model
        torch.cuda.empty_cache()

    # MLP
    mlp_path = RESULTS_DIR / "models" / "mlp_best.pth"
    if mlp_path.exists():
        print("\n--- MLP ---")
        model = PixelMLP(in_features=20, num_classes=4).to(device)
        model.load_state_dict(torch.load(mlp_path, weights_only=True, map_location=device))
        metrics = full_evaluate(model, test_loader, device)
        results["MLP"] = metrics
        print(f"OA={metrics['oa']:.4f} Kappa={metrics['kappa']:.4f} F1={metrics['f1_macro']:.4f}")
        print("Per-class F1:", {k: f"{v['f1']:.4f}" for k, v in metrics['per_class'].items()})
        print("Confusion Matrix:")
        for row in metrics['confusion_matrix']:
            print(f"  {row}")
        del model
        torch.cuda.empty_cache()

    # RF (quick rerun for per-class metrics)
    print("\n--- RF ---")
    from sklearn.ensemble import RandomForestClassifier
    from src.models.baselines import flatten_patches_to_pixels

    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    train_labels = np.load(PATCHES_DIR / "train_labels.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    test_labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    from src.models.baselines import subsample
    X_train, y_train = flatten_patches_to_pixels(train_data, train_labels)
    X_train, y_train = subsample(X_train, y_train, 500000)
    X_test, y_test = flatten_patches_to_pixels(test_data, test_labels)
    X_test, y_test = subsample(X_test, y_test, 500000)

    clf = RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    oa = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    precision = precision_score(y_test, y_pred, average=None, zero_division=0, labels=[0,1,2,3])
    recall_arr = recall_score(y_test, y_pred, average=None, zero_division=0, labels=[0,1,2,3])
    f1_per = f1_score(y_test, y_pred, average=None, zero_division=0, labels=[0,1,2,3])
    cm = confusion_matrix(y_test, y_pred, labels=[0,1,2,3])

    results["RF"] = {
        "oa": float(oa), "kappa": float(kappa),
        "f1_macro": float(f1_macro), "f1_weighted": float(f1_weighted),
        "per_class": {
            DESERT_CLASSES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall_arr[i]),
                "f1": float(f1_per[i]),
                "support": int(cm[i].sum()),
            } for i in range(4)
        },
        "confusion_matrix": cm.tolist(),
        "feature_importance": dict(zip(
            [f"T{t}_{name}" for t in range(5) for name in ["NDVI","Albedo","LST","TGSI"]],
            clf.feature_importances_.tolist()
        )),
    }

    print(f"OA={oa:.4f} Kappa={kappa:.4f} F1={f1_macro:.4f}")
    print("Per-class F1:", {DESERT_CLASSES[i]: f"{f1_per[i]:.4f}" for i in range(4)})

    # Feature importance summary
    imp = clf.feature_importances_.reshape(5, 4)  # (5 time steps, 4 indicators)
    imp_by_indicator = imp.sum(axis=0)
    print("\nFeature importance by indicator:")
    for i, name in enumerate(["NDVI", "Albedo", "LST", "TGSI"]):
        print(f"  {name}: {imp_by_indicator[i]:.4f} ({imp_by_indicator[i]/imp_by_indicator.sum()*100:.1f}%)")

    # Save
    save_path = RESULTS_DIR / "tables" / "model_comparison.json"
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {save_path}")


if __name__ == "__main__":
    main()
