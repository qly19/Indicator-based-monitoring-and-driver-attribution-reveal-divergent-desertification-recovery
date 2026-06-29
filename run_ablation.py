"""
实验3: 指标消融实验
- 单指标 (NDVI-only, Albedo-only, LST-only, TGSI-only)
- 三指标 (去掉每个指标)
- 四指标 (全部)
使用 RF 统一测试，证明四指标融合的必要性
"""
import sys
import json
import time
import numpy as np
from pathlib import Path
from itertools import combinations

sys.path.insert(0, str(Path(__file__).parent))

from src.config import PATCHES_DIR, RESULTS_DIR, DESERT_CLASSES

INDICATOR_NAMES = ["NDVI", "Albedo", "LST", "TGSI"]


def flatten_for_rf(data, labels, max_samples=500000):
    """将 (N,5,4,64,64) patches 展开为像素级特征"""
    N = data.shape[0]
    # (N, 5, 4, 64, 64) -> (N, 64, 64, 20)
    X_all = data.transpose(0, 3, 4, 1, 2).reshape(-1, 20)  # (N*64*64, 20)
    y_all = labels.reshape(-1)

    if len(X_all) > max_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_all), max_samples, replace=False)
        X_all = X_all[idx]
        y_all = y_all[idx]

    return X_all, y_all


def select_channels(X, indicator_indices):
    """从20通道中选取指定指标的通道 (每指标5个时间步)"""
    channels = []
    for i in indicator_indices:
        channels.extend([i + t * 4 for t in range(5)])  # 5年 × 选中指标
    return X[:, channels]


def run_ablation():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

    print("加载数据...")
    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    train_labels = np.load(PATCHES_DIR / "train_labels.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    test_labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    print("展开像素...")
    X_train, y_train = flatten_for_rf(train_data, train_labels, max_samples=300000)
    X_test, y_test = flatten_for_rf(test_data, test_labels, max_samples=200000)
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    results = []

    # 实验配置：指标组合
    experiments = []

    # 单指标
    for i in range(4):
        experiments.append(([i], f"{INDICATOR_NAMES[i]}-only"))

    # 双指标
    for combo in combinations(range(4), 2):
        name = "+".join(INDICATOR_NAMES[i] for i in combo)
        experiments.append((list(combo), name))

    # 三指标 (去掉一个)
    for i in range(4):
        indices = [j for j in range(4) if j != i]
        name = f"w/o {INDICATOR_NAMES[i]}"
        experiments.append((indices, name))

    # 四指标
    experiments.append(([0, 1, 2, 3], "All 4 indicators"))

    print(f"\n共 {len(experiments)} 组实验\n")
    print(f"{'Experiment':<25} {'#Feat':>6} {'OA':>8} {'Kappa':>8} {'F1':>8} {'Time':>6}")
    print("-" * 65)

    for indices, name in experiments:
        X_tr = select_channels(X_train, indices)
        X_te = select_channels(X_test, indices)

        t0 = time.time()
        clf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
        clf.fit(X_tr, y_train)
        elapsed = time.time() - t0

        y_pred = clf.predict(X_te)
        oa = accuracy_score(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

        print(f"{name:<25} {X_tr.shape[1]:>6} {oa:>8.4f} {kappa:>8.4f} {f1:>8.4f} {elapsed:>5.1f}s")
        results.append({
            "name": name, "indicators": [INDICATOR_NAMES[i] for i in indices],
            "n_features": X_tr.shape[1], "oa": float(oa), "kappa": float(kappa), "f1": float(f1)
        })

    # 保存
    save_path = RESULTS_DIR / "tables" / "ablation_results.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {save_path}")

    return results


if __name__ == "__main__":
    run_ablation()
