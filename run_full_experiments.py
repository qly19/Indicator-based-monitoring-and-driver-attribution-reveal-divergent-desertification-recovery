"""
补充实验：支撑二区论文的完整实验体系
=============================================
实验1: 荒漠化转移矩阵 (哪些等级之间在转化)
实验2: 阈值敏感性分析 (伪标签鲁棒性验证)
实验3: 像元稳定性分析 (稳定好转 vs 波动好转)
实验4: 空间自相关分析 (Moran's I)
实验5: 指标间耦合关系 (NDVI-Albedo-LST-TGSI时序相关)
实验6: 景观破碎度分析 (斑块密度等景观指标)
实验7: 好转/退化像元的指标特征差异
"""
import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

PATCHES_DIR = Path("/root/autodl-tmp/patches")
RESULTS = Path("/root/autodl-tmp/desertification/results")
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# 归一化参数 (反归一化用)
NORM = {
    "ndvi":   {"p1": 0.14176, "p99": 0.76624},
    "albedo": {"p1": 0.12414, "p99": 0.33330},
    "lst":    {"p1": 9.74952, "p99": 25.11080},
    "tgsi":   {"p1": 0.16734, "p99": 0.29967},
}

CLASS_NAMES = ["非荒漠化", "轻度", "中度", "重度"]


def denorm(data_norm, indicator):
    """反归一化"""
    p1, p99 = NORM[indicator]["p1"], NORM[indicator]["p99"]
    return data_norm * (p99 - p1) + p1


def classify_pixel(ndvi, albedo, tgsi):
    """基于阈值的荒漠化分类 (原始值)"""
    scores = np.zeros_like(ndvi, dtype=np.float32)
    # NDVI score (weight 0.4)
    s_ndvi = np.where(ndvi > 0.4, 0, np.where(ndvi > 0.2, 1, np.where(ndvi > 0.1, 2, 3)))
    # Albedo score (weight 0.3)
    s_alb = np.where(albedo < 0.18, 0, np.where(albedo < 0.25, 1, np.where(albedo < 0.32, 2, 3)))
    # TGSI score (weight 0.3)
    s_tgsi = np.where(tgsi < 0.05, 0, np.where(tgsi < 0.12, 1, np.where(tgsi < 0.18, 2, 3)))
    score = 0.4 * s_ndvi + 0.3 * s_alb + 0.3 * s_tgsi
    label = np.round(score).astype(int)
    label = np.clip(label, 0, 3)
    return label


def load_data():
    """加载所有数据"""
    splits = {}
    for name in ["train", "val", "test"]:
        data = np.load(PATCHES_DIR / f"{name}_data.npy", mmap_mode='r')
        labels = np.load(PATCHES_DIR / f"{name}_labels.npy", mmap_mode='r')
        splits[name] = (data, labels)
    return splits


# ==========================================
# 实验1: 荒漠化转移矩阵
# ==========================================
def exp1_transition_matrix(splits):
    """计算5年窗口内首年→末年的等级转移矩阵"""
    print("\n" + "=" * 60)
    print("实验1: 荒漠化等级转移矩阵")
    print("=" * 60)

    results = {}
    for split_name, (data, labels) in splits.items():
        N = min(data.shape[0], 3000)  # 采样加速
        rng = np.random.RandomState(42)
        idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)

        # 用首年和末年指标重新分类
        first_year = data[idx, 0]  # (N, 4, 64, 64)
        last_year = data[idx, -1]

        # 反归一化
        indicators = ["ndvi", "albedo", "lst", "tgsi"]
        first_raw = {ind: denorm(first_year[:, i], ind) for i, ind in enumerate(indicators)}
        last_raw = {ind: denorm(last_year[:, i], ind) for i, ind in enumerate(indicators)}

        label_first = classify_pixel(first_raw["ndvi"], first_raw["albedo"], first_raw["tgsi"])
        label_last = classify_pixel(last_raw["ndvi"], last_raw["albedo"], last_raw["tgsi"])

        # 转移矩阵 4x4
        matrix = np.zeros((4, 4), dtype=np.int64)
        for i in range(4):
            for j in range(4):
                matrix[i, j] = int(((label_first == i) & (label_last == j)).sum())

        total = matrix.sum()
        matrix_pct = (matrix / total * 100).round(2)

        print(f"\n--- {split_name} (N={N} patches) ---")
        print(f"{'From \\ To':<12}", end="")
        for c in CLASS_NAMES:
            print(f"{c:>8}", end="")
        print()
        for i in range(4):
            print(f"{CLASS_NAMES[i]:<12}", end="")
            for j in range(4):
                print(f"{matrix_pct[i,j]:>7.2f}%", end="")
            print()

        # 好转/退化/稳定统计
        improved = sum(matrix[i, j] for i in range(4) for j in range(i) if i > 0)
        degraded = sum(matrix[i, j] for i in range(4) for j in range(i+1, 4))
        stable = sum(matrix[i, i] for i in range(4))

        print(f"\n好转像元: {improved/total*100:.2f}%  退化像元: {degraded/total*100:.2f}%  稳定像元: {stable/total*100:.2f}%")

        results[split_name] = {
            "matrix": matrix.tolist(),
            "matrix_pct": matrix_pct.tolist(),
            "improved_pct": round(improved/total*100, 2),
            "degraded_pct": round(degraded/total*100, 2),
            "stable_pct": round(stable/total*100, 2),
        }

    with open(TABLES / "transition_matrix.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'transition_matrix.json'}")
    return results


# ==========================================
# 实验2: 阈值敏感性分析
# ==========================================
def exp2_threshold_sensitivity(splits):
    """阈值 ±10%, ±20% 变动对分类结果的影响"""
    print("\n" + "=" * 60)
    print("实验2: 阈值敏感性分析")
    print("=" * 60)

    from sklearn.metrics import accuracy_score, cohen_kappa_score

    data, labels = splits["test"]
    N = min(2000, data.shape[0])
    rng = np.random.RandomState(42)
    idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)

    # 取最后一年的指标
    test_data = data[idx, -1]  # (N, 4, 64, 64)
    test_labels = labels[idx]  # (N, 64, 64)

    indicators = ["ndvi", "albedo", "lst", "tgsi"]
    raw = {ind: denorm(test_data[:, i], ind) for i, ind in enumerate(indicators)}

    # 原始阈值
    base_thresholds = {
        "ndvi": [0.4, 0.2, 0.1],
        "albedo": [0.18, 0.25, 0.32],
        "tgsi": [0.05, 0.12, 0.18],
    }

    results = []
    perturbations = [("baseline", 1.0), ("-20%", 0.8), ("-10%", 0.9),
                     ("+10%", 1.1), ("+20%", 1.2)]

    for pert_name, factor in perturbations:
        # 调整阈值
        ndvi_th = [t * factor for t in base_thresholds["ndvi"]]
        alb_th = [t * factor for t in base_thresholds["albedo"]]
        tgsi_th = [t * factor for t in base_thresholds["tgsi"]]

        ndvi = raw["ndvi"]
        albedo = raw["albedo"]
        tgsi = raw["tgsi"]

        s_ndvi = np.where(ndvi > ndvi_th[0], 0, np.where(ndvi > ndvi_th[1], 1, np.where(ndvi > ndvi_th[2], 2, 3)))
        s_alb = np.where(albedo < alb_th[0], 0, np.where(albedo < alb_th[1], 1, np.where(albedo < alb_th[2], 2, 3)))
        s_tgsi = np.where(tgsi < tgsi_th[0], 0, np.where(tgsi < tgsi_th[1], 1, np.where(tgsi < tgsi_th[2], 2, 3)))
        score = 0.4 * s_ndvi + 0.3 * s_alb + 0.3 * s_tgsi
        pred = np.clip(np.round(score).astype(int), 0, 3)

        # 与baseline标签比较一致性
        flat_pred = pred.reshape(-1)
        flat_ref = test_labels.reshape(-1)

        if pert_name == "baseline":
            baseline_pred = flat_pred.copy()
            oa_vs_label = accuracy_score(flat_ref, flat_pred)
            kappa_vs_label = cohen_kappa_score(flat_ref, flat_pred)
            print(f"  Baseline vs stored labels: OA={oa_vs_label:.4f} Kappa={kappa_vs_label:.4f}")

        oa = accuracy_score(baseline_pred, flat_pred) if pert_name != "baseline" else 1.0
        kappa = cohen_kappa_score(baseline_pred, flat_pred) if pert_name != "baseline" else 1.0

        # 各类别占比
        class_dist = {CLASS_NAMES[c]: float((flat_pred == c).mean() * 100) for c in range(4)}

        print(f"  {pert_name:>8}: OA={oa:.4f}  Kappa={kappa:.4f}  分布: " +
              "  ".join(f"{k}={v:.1f}%" for k, v in class_dist.items()))

        results.append({
            "perturbation": pert_name, "factor": factor,
            "oa_vs_baseline": round(float(oa), 4),
            "kappa_vs_baseline": round(float(kappa), 4),
            "class_distribution": class_dist,
        })

    with open(TABLES / "threshold_sensitivity.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'threshold_sensitivity.json'}")
    return results


# ==========================================
# 实验3: 像元时序稳定性分析
# ==========================================
def exp3_pixel_stability(splits):
    """分析5年窗口内像元等级的稳定性"""
    print("\n" + "=" * 60)
    print("实验3: 像元时序稳定性分析")
    print("=" * 60)

    results = {}
    for split_name, (data, labels) in splits.items():
        N = min(2000, data.shape[0])
        rng = np.random.RandomState(42)
        idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)
        sample = data[idx]  # (N, 5, 4, 64, 64)

        indicators = ["ndvi", "albedo", "lst", "tgsi"]

        # 逐年分类
        yearly_labels = []
        for t in range(5):
            raw = {ind: denorm(sample[:, t, i], ind) for i, ind in enumerate(indicators)}
            lbl = classify_pixel(raw["ndvi"], raw["albedo"], raw["tgsi"])
            yearly_labels.append(lbl)
        yearly_labels = np.stack(yearly_labels, axis=0)  # (5, N, 64, 64)

        # 统计每个像元5年内等级变化次数
        changes = np.zeros((N, 64, 64), dtype=np.int32)
        for t in range(1, 5):
            changes += (yearly_labels[t] != yearly_labels[t-1]).astype(np.int32)

        # 分类: 完全稳定(0次变化), 基本稳定(1次), 波动(2次), 频繁波动(3-4次)
        stable = (changes == 0).mean() * 100
        mostly_stable = (changes == 1).mean() * 100
        volatile = (changes == 2).mean() * 100
        highly_volatile = (changes >= 3).mean() * 100

        # 好转/退化趋势
        trend = yearly_labels[-1].astype(int) - yearly_labels[0].astype(int)
        improving = (trend < 0).mean() * 100  # 等级降低=好转
        degrading = (trend > 0).mean() * 100
        no_change = (trend == 0).mean() * 100

        # 交叉分析: 好转且稳定 vs 好转但波动
        stable_improve = ((trend < 0) & (changes <= 1)).mean() * 100
        volatile_improve = ((trend < 0) & (changes >= 2)).mean() * 100

        print(f"\n--- {split_name} ---")
        print(f"  稳定性: 完全稳定={stable:.1f}%  基本稳定={mostly_stable:.1f}%  "
              f"波动={volatile:.1f}%  频繁波动={highly_volatile:.1f}%")
        print(f"  趋势: 好转={improving:.1f}%  退化={degrading:.1f}%  无变化={no_change:.1f}%")
        print(f"  好转质量: 稳定好转={stable_improve:.1f}%  波动好转={volatile_improve:.1f}%")

        results[split_name] = {
            "stability": {
                "fully_stable": round(stable, 2),
                "mostly_stable": round(mostly_stable, 2),
                "volatile": round(volatile, 2),
                "highly_volatile": round(highly_volatile, 2),
            },
            "trend": {
                "improving": round(improving, 2),
                "degrading": round(degrading, 2),
                "no_change": round(no_change, 2),
            },
            "improvement_quality": {
                "stable_improvement": round(stable_improve, 2),
                "volatile_improvement": round(volatile_improve, 2),
            }
        }

    with open(TABLES / "pixel_stability.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'pixel_stability.json'}")
    return results


# ==========================================
# 实验4: 空间自相关分析 (Moran's I)
# ==========================================
def exp4_spatial_autocorrelation(splits):
    """计算荒漠化分布的空间自相关 (Moran's I)"""
    print("\n" + "=" * 60)
    print("实验4: 空间自相关分析 (Moran's I)")
    print("=" * 60)

    results = {}
    for split_name, (data, labels) in splits.items():
        N = min(500, data.shape[0])
        rng = np.random.RandomState(42)
        idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)
        sample_labels = labels[idx]  # (N, 64, 64)

        morans = []
        for i in range(N):
            lab = sample_labels[i].astype(float)
            n = lab.size
            mean = lab.mean()
            if lab.std() == 0:
                continue

            # Queen contiguity on 64x64 grid
            deviation = lab - mean
            numerator = 0.0
            w_sum = 0
            for r in range(64):
                for c in range(64):
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 64 and 0 <= nc < 64:
                                numerator += deviation[r, c] * deviation[nr, nc]
                                w_sum += 1

            denominator = (deviation ** 2).sum()
            if denominator > 0:
                moran_i = (n / w_sum) * (numerator / denominator)
                morans.append(float(moran_i))

            if len(morans) >= 100:  # 采样100个patch
                break

        mean_moran = np.mean(morans)
        std_moran = np.std(morans)
        print(f"  {split_name}: Moran's I = {mean_moran:.4f} ± {std_moran:.4f} (N={len(morans)} patches)")

        results[split_name] = {
            "mean_morans_i": round(mean_moran, 4),
            "std_morans_i": round(std_moran, 4),
            "n_patches": len(morans),
        }

    with open(TABLES / "spatial_autocorrelation.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'spatial_autocorrelation.json'}")
    return results


# ==========================================
# 实验5: 指标间时序耦合关系
# ==========================================
def exp5_indicator_coupling(splits):
    """分析NDVI与其他指标的时序相关性"""
    print("\n" + "=" * 60)
    print("实验5: 指标间时序耦合关系")
    print("=" * 60)

    indicators = ["ndvi", "albedo", "lst", "tgsi"]
    results = {}

    for split_name, (data, labels) in splits.items():
        N = min(3000, data.shape[0])
        rng = np.random.RandomState(42)
        idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)
        sample = data[idx]  # (N, 5, 4, 64, 64)

        # 计算每个patch每年的指标均值
        means = np.zeros((N, 5, 4))
        for t in range(5):
            for c in range(4):
                means[:, t, c] = denorm(sample[:, t, c], indicators[c]).mean(axis=(1, 2))

        # 指标间相关系数矩阵 (跨时间维度)
        # 对每个patch计算5年内指标间的相关
        corr_matrix = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                corrs = []
                for p in range(N):
                    ts_i = means[p, :, i]
                    ts_j = means[p, :, j]
                    if ts_i.std() > 0 and ts_j.std() > 0:
                        c = np.corrcoef(ts_i, ts_j)[0, 1]
                        if not np.isnan(c):
                            corrs.append(c)
                corr_matrix[i, j] = np.mean(corrs) if corrs else 0

        print(f"\n--- {split_name} ---")
        print(f"{'':>10}", end="")
        for ind in indicators:
            print(f"{ind:>10}", end="")
        print()
        for i, ind_i in enumerate(indicators):
            print(f"{ind_i:>10}", end="")
            for j in range(4):
                print(f"{corr_matrix[i,j]:>10.4f}", end="")
            print()

        # 逐年指标均值趋势
        grand_means = means.mean(axis=0)  # (5, 4)
        print(f"\n  逐年指标均值:")
        for t in range(5):
            vals = "  ".join(f"{indicators[c]}={grand_means[t,c]:.4f}" for c in range(4))
            print(f"    T{t}: {vals}")

        # 变化率
        slopes = {}
        for c in range(4):
            ts = grand_means[:, c]
            slope = (ts[-1] - ts[0]) / 4  # 4年间隔
            pct_change = (ts[-1] - ts[0]) / ts[0] * 100 if ts[0] != 0 else 0
            slopes[indicators[c]] = {"slope_per_year": round(float(slope), 6),
                                      "total_change_pct": round(float(pct_change), 2)}
            print(f"    {indicators[c]}: 变化率={slope:.6f}/年, 总变化={pct_change:.2f}%")

        results[split_name] = {
            "correlation_matrix": {
                indicators[i]: {indicators[j]: round(float(corr_matrix[i,j]), 4) for j in range(4)}
                for i in range(4)
            },
            "temporal_means": {f"T{t}": {indicators[c]: round(float(grand_means[t,c]), 4) for c in range(4)} for t in range(5)},
            "change_rates": slopes,
        }

    with open(TABLES / "indicator_coupling.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'indicator_coupling.json'}")
    return results


# ==========================================
# 实验6: 景观破碎度分析
# ==========================================
def exp6_landscape_metrics(splits):
    """计算荒漠化斑块的景观格局指标"""
    print("\n" + "=" * 60)
    print("实验6: 景观格局指标分析")
    print("=" * 60)

    from scipy import ndimage

    results = {}
    for split_name, (data, labels) in splits.items():
        N = min(2000, data.shape[0])
        rng = np.random.RandomState(42)
        idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)
        sample_labels = labels[idx]

        metrics_per_class = {c: {"patch_count": [], "mean_patch_size": [], "edge_density": []}
                            for c in range(4)}

        for i in range(N):
            lab = sample_labels[i]
            total_pixels = 64 * 64

            for c in range(4):
                mask = (lab == c).astype(int)
                if mask.sum() == 0:
                    continue

                # 斑块数量
                labeled_array, num_patches = ndimage.label(mask)
                metrics_per_class[c]["patch_count"].append(num_patches)

                # 平均斑块大小
                if num_patches > 0:
                    mean_size = mask.sum() / num_patches
                    metrics_per_class[c]["mean_patch_size"].append(float(mean_size))

                # 边缘密度 (边界像元 / 总像元)
                eroded = ndimage.binary_erosion(mask)
                edge = mask.astype(int) - eroded.astype(int)
                edge_density = edge.sum() / total_pixels
                metrics_per_class[c]["edge_density"].append(float(edge_density))

        print(f"\n--- {split_name} ---")
        print(f"{'类别':<10} {'斑块数':>8} {'均斑块大小':>12} {'边缘密度':>10}")
        split_result = {}
        for c in range(4):
            m = metrics_per_class[c]
            if m["patch_count"]:
                np_mean = np.mean(m["patch_count"])
                ps_mean = np.mean(m["mean_patch_size"])
                ed_mean = np.mean(m["edge_density"])
                print(f"{CLASS_NAMES[c]:<10} {np_mean:>8.1f} {ps_mean:>12.1f} {ed_mean:>10.4f}")
                split_result[CLASS_NAMES[c]] = {
                    "mean_patch_count": round(float(np_mean), 2),
                    "mean_patch_size": round(float(ps_mean), 2),
                    "mean_edge_density": round(float(ed_mean), 4),
                }
        results[split_name] = split_result

    with open(TABLES / "landscape_metrics.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'landscape_metrics.json'}")
    return results


# ==========================================
# 实验7: 好转/退化像元的指标特征差异
# ==========================================
def exp7_change_indicator_profile(splits):
    """对比好转像元与退化像元的指标特征差异"""
    print("\n" + "=" * 60)
    print("实验7: 好转/退化像元指标特征对比")
    print("=" * 60)

    indicators = ["ndvi", "albedo", "lst", "tgsi"]
    results = {}

    for split_name, (data, labels) in splits.items():
        N = min(3000, data.shape[0])
        rng = np.random.RandomState(42)
        idx = rng.choice(data.shape[0], N, replace=False) if data.shape[0] > N else np.arange(N)
        sample = data[idx]

        # 首年和末年分类
        first_raw = {ind: denorm(sample[:, 0, i], ind) for i, ind in enumerate(indicators)}
        last_raw = {ind: denorm(sample[:, -1, i], ind) for i, ind in enumerate(indicators)}

        label_first = classify_pixel(first_raw["ndvi"], first_raw["albedo"], first_raw["tgsi"])
        label_last = classify_pixel(last_raw["ndvi"], last_raw["albedo"], last_raw["tgsi"])

        trend = label_last.astype(int) - label_first.astype(int)

        # 分三组
        groups = {
            "improved": trend < 0,
            "stable": trend == 0,
            "degraded": trend > 0,
        }

        print(f"\n--- {split_name} ---")
        split_result = {}
        for group_name, mask in groups.items():
            n_pixels = mask.sum()
            if n_pixels == 0:
                continue

            profile = {}
            print(f"\n  {group_name} (n={n_pixels:,} pixels):")
            for ind in indicators:
                first_vals = first_raw[ind][mask]
                last_vals = last_raw[ind][mask]
                delta = last_vals.mean() - first_vals.mean()
                profile[ind] = {
                    "first_mean": round(float(first_vals.mean()), 4),
                    "last_mean": round(float(last_vals.mean()), 4),
                    "delta": round(float(delta), 4),
                    "first_std": round(float(first_vals.std()), 4),
                }
                print(f"    {ind}: {first_vals.mean():.4f} → {last_vals.mean():.4f}  (Δ={delta:+.4f})")

            split_result[group_name] = {"n_pixels": int(n_pixels), "indicators": profile}

        results[split_name] = split_result

    with open(TABLES / "change_indicator_profile.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n已保存: {TABLES / 'change_indicator_profile.json'}")
    return results


# ==========================================
# 主流程
# ==========================================
def main():
    print("加载数据...")
    splits = load_data()
    for name, (d, l) in splits.items():
        print(f"  {name}: data={d.shape}, labels={l.shape}")

    all_results = {}

    all_results["transition"] = exp1_transition_matrix(splits)
    all_results["threshold"] = exp2_threshold_sensitivity(splits)
    all_results["stability"] = exp3_pixel_stability(splits)
    all_results["moran"] = exp4_spatial_autocorrelation(splits)
    all_results["coupling"] = exp5_indicator_coupling(splits)
    all_results["landscape"] = exp6_landscape_metrics(splits)
    all_results["change_profile"] = exp7_change_indicator_profile(splits)

    print("\n" + "=" * 60)
    print("全部7组补充实验完成！")
    print(f"结果保存在: {TABLES}")
    print("=" * 60)


if __name__ == "__main__":
    main()
