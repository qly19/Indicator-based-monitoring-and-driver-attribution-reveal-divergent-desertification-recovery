"""生成补充实验的论文图表"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

TABLES = Path("/root/autodl-tmp/desertification/results/tables")
FIGURES = Path("/root/autodl-tmp/desertification/results/figures")

CLASS_NAMES = ['Non-desert.', 'Slight', 'Moderate', 'Severe']


def fig_transition_matrix():
    """转移矩阵热力图"""
    data = json.load(open(TABLES / "transition_matrix.json"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    titles = {'train': 'Early Period (2004-2016)', 'val': 'Middle Period (2017-2018)',
              'test': 'Recent Period (2019-2023)'}

    for ax, (split, title) in zip(axes, titles.items()):
        matrix = np.array(data[split]["matrix_pct"])
        im = ax.imshow(matrix, cmap='YlOrRd', vmin=0, vmax=60)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, fontsize=9, rotation=30)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        ax.set_xlabel('To', fontsize=11)
        ax.set_ylabel('From', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')

        for i in range(4):
            for j in range(4):
                val = matrix[i, j]
                if val > 0.01:
                    color = 'white' if val > 30 else 'black'
                    ax.text(j, i, f'{val:.1f}%', ha='center', va='center', fontsize=9, color=color)

        plt.colorbar(im, ax=ax, shrink=0.8, label='%')

    # Add summary bar below
    fig.text(0.15, -0.02,
             f"Early: Improved {data['train']['improved_pct']}% | Stable {data['train']['stable_pct']}% | Degraded {data['train']['degraded_pct']}%",
             fontsize=9, color='#2d8c3c')
    fig.text(0.55, -0.02,
             f"Recent: Improved {data['test']['improved_pct']}% | Stable {data['test']['stable_pct']}% | Degraded {data['test']['degraded_pct']}%",
             fontsize=9, color='#d64541')

    plt.suptitle('Desertification Class Transition Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "fig_transition_matrix.png")
    plt.close()
    print(f"Saved: {FIGURES / 'fig_transition_matrix.png'}")


def fig_threshold_sensitivity():
    """阈值敏感性分析图"""
    data = json.load(open(TABLES / "threshold_sensitivity.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    perts = [d['perturbation'] for d in data]
    oas = [d['oa_vs_baseline'] for d in data]
    kappas = [d['kappa_vs_baseline'] for d in data]

    colors = ['#3498db', '#e74c3c', '#f39c12', '#f39c12', '#e74c3c']
    x = np.arange(len(perts))

    ax1.bar(x, oas, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(perts, fontsize=11)
    ax1.set_ylabel('OA (vs baseline)', fontsize=12)
    ax1.set_ylim(0.6, 1.05)
    ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5)
    ax1.set_title('(a) Classification Consistency', fontsize=13, fontweight='bold')
    for i, v in enumerate(oas):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    # Class distribution shift
    for c_idx, (cls, color) in enumerate(zip(['Slight', 'Moderate', 'Severe'],
                                              ['#a8d96c', '#f5d76e', '#d64541'])):
        cn = ['轻度', '中度', '重度'][c_idx]
        vals = [d['class_distribution'][cn] for d in data]
        ax2.plot(perts, vals, '-o', color=color, label=cls, linewidth=2, markersize=6)

    ax2.set_ylabel('Area Proportion (%)', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.set_title('(b) Class Distribution Shift', fontsize=13, fontweight='bold')
    ax2.grid(alpha=0.3)

    plt.suptitle('Threshold Sensitivity Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "fig_threshold_sensitivity.png")
    plt.close()
    print(f"Saved: {FIGURES / 'fig_threshold_sensitivity.png'}")


def fig_pixel_stability():
    """像元稳定性分析图"""
    data = json.load(open(TABLES / "pixel_stability.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    splits = ['train', 'val', 'test']
    labels_split = ['Early\n(2004-2016)', 'Middle\n(2017-2018)', 'Recent\n(2019-2023)']

    # Stability stacked bar
    cats = ['fully_stable', 'mostly_stable', 'volatile', 'highly_volatile']
    cat_labels = ['Fully stable', 'Mostly stable', 'Volatile', 'Highly volatile']
    colors = ['#2d8c3c', '#a8d96c', '#f5d76e', '#d64541']

    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for cat, label, color in zip(cats, cat_labels, colors):
        vals = [data[s]['stability'][cat] for s in splits]
        ax1.bar(x, vals, bottom=bottom, label=label, color=color, alpha=0.85, width=0.5)
        for i, v in enumerate(vals):
            if v > 5:
                ax1.text(i, bottom[i] + v/2, f'{v:.1f}%', ha='center', va='center', fontsize=8)
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_split, fontsize=10)
    ax1.set_ylabel('Pixel Proportion (%)', fontsize=11)
    ax1.legend(fontsize=9, loc='upper right')
    ax1.set_title('(a) Temporal Stability of Classification', fontsize=12, fontweight='bold')

    # Improvement quality
    for i, s in enumerate(splits):
        stable_imp = data[s]['improvement_quality']['stable_improvement']
        volatile_imp = data[s]['improvement_quality']['volatile_improvement']
        total_imp = data[s]['trend']['improving']
        deg = data[s]['trend']['degrading']

        ax2.bar(i - 0.15, stable_imp, 0.3, color='#2d8c3c', alpha=0.8,
                label='Stable improvement' if i == 0 else '')
        ax2.bar(i + 0.15, volatile_imp, 0.3, color='#f5d76e', alpha=0.8,
                label='Volatile improvement' if i == 0 else '')

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_split, fontsize=10)
    ax2.set_ylabel('Pixel Proportion (%)', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.set_title('(b) Quality of Improvement', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    plt.suptitle('Pixel-level Temporal Stability Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "fig_pixel_stability.png")
    plt.close()
    print(f"Saved: {FIGURES / 'fig_pixel_stability.png'}")


def fig_indicator_coupling():
    """指标耦合关系图"""
    data = json.load(open(TABLES / "indicator_coupling.json"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    indicators = ['ndvi', 'albedo', 'lst', 'tgsi']
    ind_labels = ['NDVI', 'Albedo', 'LST', 'TGSI']

    titles = {'train': 'Early (2004-2016)', 'val': 'Middle (2017-2018)', 'test': 'Recent (2019-2023)'}

    for ax, (split, title) in zip(axes, titles.items()):
        corr = data[split]['correlation_matrix']
        matrix = np.array([[corr[i][j] for j in indicators] for i in indicators])

        im = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(ind_labels, fontsize=10)
        ax.set_yticklabels(ind_labels, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')

        for i in range(4):
            for j in range(4):
                val = matrix[i, j]
                color = 'white' if abs(val) > 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=10, color=color)

        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle('Inter-indicator Temporal Correlation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "fig_indicator_correlation.png")
    plt.close()
    print(f"Saved: {FIGURES / 'fig_indicator_correlation.png'}")


def fig_change_profile():
    """好转/退化像元指标特征对比"""
    data = json.load(open(TABLES / "change_indicator_profile.json"))

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    indicators = ['ndvi', 'albedo', 'lst', 'tgsi']
    ind_labels = ['NDVI', 'Albedo', 'LST (°C)', 'TGSI']

    # Use train data (largest sample)
    train = data['train']
    groups = ['improved', 'stable', 'degraded']
    group_labels = ['Improved', 'Stable', 'Degraded']
    colors = ['#2d8c3c', '#3498db', '#d64541']

    for ax, ind, label in zip(axes, indicators, ind_labels):
        x = np.arange(len(groups))
        width = 0.35

        first_vals = [train[g]['indicators'][ind]['first_mean'] for g in groups]
        last_vals = [train[g]['indicators'][ind]['last_mean'] for g in groups]

        bars1 = ax.bar(x - width/2, first_vals, width, label='First year', color='#bdc3c7', edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, last_vals, width, label='Last year', edgecolor='black', linewidth=0.5,
                       color=[colors[i] for i in range(len(groups))])

        ax.set_xticks(x)
        ax.set_xticklabels(group_labels, fontsize=10)
        ax.set_title(label, fontsize=12, fontweight='bold')
        if ind == indicators[0]:
            ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

        # Add delta annotations
        for i, g in enumerate(groups):
            delta = train[g]['indicators'][ind]['delta']
            y_pos = max(first_vals[i], last_vals[i])
            ax.annotate(f'Δ={delta:+.4f}', xy=(i, y_pos), xytext=(i, y_pos * 1.02),
                       ha='center', fontsize=8, color=colors[i], fontweight='bold')

    plt.suptitle('Indicator Profiles: Improved vs Stable vs Degraded Pixels', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "fig_change_profile.png")
    plt.close()
    print(f"Saved: {FIGURES / 'fig_change_profile.png'}")


def fig_landscape():
    """景观格局指标图"""
    data = json.load(open(TABLES / "landscape_metrics.json"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    splits = ['train', 'val', 'test']
    labels_split = ['Early', 'Middle', 'Recent']
    classes = ['轻度', '中度', '重度']
    class_en = ['Slight', 'Moderate', 'Severe']
    colors = ['#a8d96c', '#f5d76e', '#d64541']

    x = np.arange(len(splits))
    width = 0.25

    # Patch count
    for i, (cls, cls_en, color) in enumerate(zip(classes, class_en, colors)):
        vals = [data[s].get(cls, {}).get('mean_patch_count', 0) for s in splits]
        ax1.bar(x + i*width - width, vals, width, label=cls_en, color=color, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_split)
    ax1.set_ylabel('Mean Patch Count')
    ax1.set_title('(a) Number of Patches', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)

    # Mean patch size
    for i, (cls, cls_en, color) in enumerate(zip(classes, class_en, colors)):
        vals = [data[s].get(cls, {}).get('mean_patch_size', 0) for s in splits]
        ax2.bar(x + i*width - width, vals, width, label=cls_en, color=color, alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_split)
    ax2.set_ylabel('Mean Patch Size (pixels)')
    ax2.set_title('(b) Mean Patch Size', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)

    # Edge density
    for i, (cls, cls_en, color) in enumerate(zip(classes, class_en, colors)):
        vals = [data[s].get(cls, {}).get('mean_edge_density', 0) for s in splits]
        ax3.bar(x + i*width - width, vals, width, label=cls_en, color=color, alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels_split)
    ax3.set_ylabel('Edge Density')
    ax3.set_title('(c) Edge Density', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)

    plt.suptitle('Landscape Pattern Metrics by Desertification Level', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "fig_landscape_metrics.png")
    plt.close()
    print(f"Saved: {FIGURES / 'fig_landscape_metrics.png'}")


if __name__ == "__main__":
    fig_transition_matrix()
    fig_threshold_sensitivity()
    fig_pixel_stability()
    fig_indicator_coupling()
    fig_change_profile()
    fig_landscape()
    print("\nAll supplementary figures generated!")
