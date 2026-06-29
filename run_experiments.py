"""
一键运行全部实验
1. ViT 训练与评估
2. MLP 训练与评估
3. RF / SVM / CART 基线对比
"""
import sys
import json
import time
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import PATCHES_DIR, RESULTS_DIR, VIT_CONFIG, TRAIN_CONFIG, DESERT_CLASSES
from src.training.dataset import get_dataloaders
from src.training.trainer import train_model, evaluate, get_class_weights
from src.models.vit_classifier import ViTSegmentor
from src.models.pixel_mlp import PixelMLP


def run_vit_experiment(train_loader, val_loader, test_loader, device):
    """实验：ViT 分类器"""
    print("\n" + "=" * 60)
    print("实验: ViT Segmentor")
    print("=" * 60)

    model = ViTSegmentor(**VIT_CONFIG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}")

    save_path = RESULTS_DIR / "models" / "vit_best.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model, history = train_model(model, train_loader, val_loader, TRAIN_CONFIG, device, save_path)

    # 测试集评估
    import torch.nn as nn
    weights = get_class_weights(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    test_metrics = evaluate(model, test_loader, criterion, device)

    print(f"\n[Test] OA={test_metrics['oa']:.4f}  Kappa={test_metrics['kappa']:.4f}  F1={test_metrics['f1_macro']:.4f}")
    print("Confusion Matrix:")
    print(test_metrics["confusion_matrix"])

    return {"model": "ViT", "oa": test_metrics["oa"], "kappa": test_metrics["kappa"],
            "f1": test_metrics["f1_macro"], "history": history}


def run_mlp_experiment(train_loader, val_loader, test_loader, device):
    """实验：Pixel MLP"""
    print("\n" + "=" * 60)
    print("实验: Pixel MLP")
    print("=" * 60)

    model = PixelMLP(in_features=20, num_classes=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}")

    save_path = RESULTS_DIR / "models" / "mlp_best.pth"

    model, history = train_model(model, train_loader, val_loader, TRAIN_CONFIG, device, save_path)

    import torch.nn as nn
    weights = get_class_weights(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    test_metrics = evaluate(model, test_loader, criterion, device)

    print(f"\n[Test] OA={test_metrics['oa']:.4f}  Kappa={test_metrics['kappa']:.4f}  F1={test_metrics['f1_macro']:.4f}")
    print("Confusion Matrix:")
    print(test_metrics["confusion_matrix"])

    return {"model": "MLP", "oa": test_metrics["oa"], "kappa": test_metrics["kappa"],
            "f1": test_metrics["f1_macro"], "history": history}


def run_sklearn_experiments():
    """实验：RF / SVM / CART"""
    print("\n" + "=" * 60)
    print("实验: 传统机器学习基线 (RF / SVM / CART)")
    print("=" * 60)

    from src.models.baselines import (
        train_random_forest, train_svm, train_cart,
        evaluate_sklearn_model, flatten_patches_to_pixels
    )

    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    train_labels = np.load(PATCHES_DIR / "train_labels.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    test_labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    results = []
    for name, train_fn in [("RF", train_random_forest), ("CART", train_cart), ("SVM", train_svm)]:
        print(f"\n--- {name} ---")
        t0 = time.time()
        clf = train_fn(train_data, train_labels)
        train_time = time.time() - t0
        print(f"  训练耗时: {train_time:.1f}s")

        metrics = evaluate_sklearn_model(clf, test_data, test_labels, class_names=DESERT_CLASSES)
        print(f"  OA={metrics['oa']:.4f}  Kappa={metrics['kappa']:.4f}")
        print(metrics["report"])

        results.append({"model": name, "oa": metrics["oa"], "kappa": metrics["kappa"],
                        "train_time": train_time})

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    # 数据加载
    print(f"\n加载数据: {PATCHES_DIR}")
    train_loader, val_loader, test_loader = get_dataloaders(
        PATCHES_DIR,
        batch_size=TRAIN_CONFIG["batch_size"],
        num_workers=TRAIN_CONFIG["num_workers"],
    )
    print(f"Train: {len(train_loader.dataset)} patches")
    print(f"Val:   {len(val_loader.dataset)} patches")
    print(f"Test:  {len(test_loader.dataset)} patches")

    all_results = []

    # 1. ViT
    vit_result = run_vit_experiment(train_loader, val_loader, test_loader, device)
    all_results.append(vit_result)

    # 2. MLP
    mlp_result = run_mlp_experiment(train_loader, val_loader, test_loader, device)
    all_results.append(mlp_result)

    # 3. 传统ML
    sklearn_results = run_sklearn_experiments()
    all_results.extend(sklearn_results)

    # 汇总
    print("\n" + "=" * 60)
    print("全部实验结果汇总")
    print("=" * 60)
    print(f"{'Model':<10} {'OA':>8} {'Kappa':>8} {'F1':>8}")
    print("-" * 36)
    for r in all_results:
        f1 = r.get("f1", "-")
        f1_str = f"{f1:.4f}" if isinstance(f1, float) else f1
        print(f"{r['model']:<10} {r['oa']:>8.4f} {r['kappa']:>8.4f} {f1_str:>8}")

    # 保存结果
    save_results = []
    for r in all_results:
        save_r = {k: v for k, v in r.items() if k != "history"}
        save_r = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                  for k, v in save_r.items()}
        save_results.append(save_r)

    results_path = RESULTS_DIR / "tables" / "experiment_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(save_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {results_path}")


if __name__ == "__main__":
    main()
