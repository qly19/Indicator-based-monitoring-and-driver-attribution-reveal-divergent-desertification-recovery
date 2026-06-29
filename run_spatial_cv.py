"""
Spatial Cross-Validation for RF classifier.
Split patches into 5 spatial folds (by spatial position hash) to avoid
spatial autocorrelation leakage, then evaluate classification.
Also: cross-period generalization (train on early → test on recent).
"""
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from pathlib import Path

PATCHES_DIR = Path("/root/autodl-tmp/patches")
RESULTS = Path("/root/autodl-tmp/desertification/results")


def flatten_for_rf(data, labels, max_per_patch=100):
    """Flatten patches to pixel-level features. Subsample for speed."""
    N, T, C, H, W = data.shape
    rng = np.random.RandomState(42)
    X_list, y_list = [], []

    for i in range(N):
        # Use all 5 years × 4 indicators = 20 features per pixel
        features = data[i].reshape(T * C, H * W).T  # (4096, 20)
        lab = labels[i].ravel()  # (4096,)

        if max_per_patch and len(lab) > max_per_patch:
            idx = rng.choice(len(lab), max_per_patch, replace=False)
            features = features[idx]
            lab = lab[idx]

        X_list.append(features)
        y_list.append(lab)

    return np.vstack(X_list), np.concatenate(y_list)


def spatial_cv():
    """5-fold spatial CV on training data."""
    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    train_labels = np.load(PATCHES_DIR / "train_labels.npy", mmap_mode='r')
    N = len(train_data)
    print(f"Training patches: {N}")

    # Create spatial folds by patch index (assumes patches are spatially ordered)
    n_folds = 5
    fold_size = N // n_folds
    indices = np.arange(N)

    results = []
    for fold in range(n_folds):
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < n_folds - 1 else N
        val_idx = indices[val_start:val_end]
        train_idx = np.concatenate([indices[:val_start], indices[val_end:]])

        print(f"\nFold {fold+1}: train={len(train_idx)}, val={len(val_idx)}")

        X_train, y_train = flatten_for_rf(train_data[train_idx], train_labels[train_idx], max_per_patch=50)
        X_val, y_val = flatten_for_rf(train_data[val_idx], train_labels[val_idx], max_per_patch=50)

        rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_val)

        oa = accuracy_score(y_val, y_pred)
        kappa = cohen_kappa_score(y_val, y_pred)
        f1_macro = f1_score(y_val, y_pred, average='macro', zero_division=0)
        f1_weighted = f1_score(y_val, y_pred, average='weighted', zero_division=0)

        print(f"  OA={oa:.4f}, Kappa={kappa:.4f}, F1(macro)={f1_macro:.4f}")
        results.append({
            'fold': fold + 1,
            'oa': round(oa, 4),
            'kappa': round(kappa, 4),
            'f1_macro': round(f1_macro, 4),
            'f1_weighted': round(f1_weighted, 4),
        })

    # Summary
    mean_oa = np.mean([r['oa'] for r in results])
    std_oa = np.std([r['oa'] for r in results])
    mean_kappa = np.mean([r['kappa'] for r in results])
    std_kappa = np.std([r['kappa'] for r in results])

    print(f"\n===== Spatial CV Summary =====")
    print(f"OA: {mean_oa:.4f} +/- {std_oa:.4f}")
    print(f"Kappa: {mean_kappa:.4f} +/- {std_kappa:.4f}")

    return {
        'folds': results,
        'mean_oa': round(mean_oa, 4),
        'std_oa': round(std_oa, 4),
        'mean_kappa': round(mean_kappa, 4),
        'std_kappa': round(std_kappa, 4),
    }


def cross_period_generalization():
    """Train on early period, test on recent period (and vice versa)."""
    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    train_labels = np.load(PATCHES_DIR / "train_labels.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    test_labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    results = {}

    # Direction 1: Early → Recent
    print("\n===== Early → Recent =====")
    X_train, y_train = flatten_for_rf(train_data, train_labels, max_per_patch=30)
    X_test, y_test = flatten_for_rf(test_data, test_labels, max_per_patch=30)

    rf = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    oa = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    print(f"  OA={oa:.4f}, Kappa={kappa:.4f}, F1(macro)={f1_macro:.4f}")
    results['early_to_recent'] = {
        'oa': round(oa, 4), 'kappa': round(kappa, 4), 'f1_macro': round(f1_macro, 4)
    }

    # Direction 2: Recent → Early
    print("\n===== Recent → Early =====")
    rf2 = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)
    rf2.fit(X_test, y_test)
    y_pred2 = rf2.predict(X_train)

    oa2 = accuracy_score(y_train, y_pred2)
    kappa2 = cohen_kappa_score(y_train, y_pred2)
    f1_macro2 = f1_score(y_train, y_pred2, average='macro', zero_division=0)
    print(f"  OA={oa2:.4f}, Kappa={kappa2:.4f}, F1(macro)={f1_macro2:.4f}")
    results['recent_to_early'] = {
        'oa': round(oa2, 4), 'kappa': round(kappa2, 4), 'f1_macro': round(f1_macro2, 4)
    }

    # Same-period baseline
    print("\n===== Same-period (train/test split within early) =====")
    n = len(X_train)
    split = int(n * 0.8)
    perm = np.random.RandomState(42).permutation(n)
    X_tr, y_tr = X_train[perm[:split]], y_train[perm[:split]]
    X_te, y_te = X_train[perm[split:]], y_train[perm[split:]]

    rf3 = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)
    rf3.fit(X_tr, y_tr)
    y_pred3 = rf3.predict(X_te)

    oa3 = accuracy_score(y_te, y_pred3)
    kappa3 = cohen_kappa_score(y_te, y_pred3)
    f1_macro3 = f1_score(y_te, y_pred3, average='macro', zero_division=0)
    print(f"  OA={oa3:.4f}, Kappa={kappa3:.4f}, F1(macro)={f1_macro3:.4f}")
    results['same_period_baseline'] = {
        'oa': round(oa3, 4), 'kappa': round(kappa3, 4), 'f1_macro': round(f1_macro3, 4)
    }

    return results


def main():
    cv_results = spatial_cv()
    gen_results = cross_period_generalization()

    all_results = {
        'spatial_cv': cv_results,
        'cross_period': gen_results,
    }

    with open(RESULTS / "tables" / "spatial_cv_results.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: spatial_cv_results.json")


if __name__ == "__main__":
    main()
