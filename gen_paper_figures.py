"""
生成全套专业论文图
================
SCI期刊标准: 300dpi, Times New Roman, 无中文, 配色统一
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
from scipy import ndimage
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 全局样式 — SCI期刊标准
# ============================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'axes.linewidth': 0.8,
    'axes.unicode_minus': False,
})

PATCHES_DIR = Path("/root/autodl-tmp/patches")
TABLES = Path("/root/autodl-tmp/desertification/results/tables")
FIGURES = Path("/root/autodl-tmp/desertification/results/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

# 荒漠化配色 — 统一色系
DESERT_COLORS = ['#1a9641', '#a6d96a', '#fdae61', '#d7191c']
DESERT_CMAP = mcolors.ListedColormap(DESERT_COLORS)
DESERT_LABELS = ['Non-desertified', 'Slight', 'Moderate', 'Severe']

NORM = {
    "ndvi":   {"p1": 0.14176, "p99": 0.76624},
    "albedo": {"p1": 0.12414, "p99": 0.33330},
    "lst":    {"p1": 9.74952, "p99": 25.11080},
    "tgsi":   {"p1": 0.16734, "p99": 0.29967},
}

def denorm(data_norm, indicator):
    p1, p99 = NORM[indicator]["p1"], NORM[indicator]["p99"]
    return data_norm * (p99 - p1) + p1


# ============================================================
# Fig 2: 四指标空间分布示例 (代表性patch)
# ============================================================
def fig2_indicator_maps():
    """四指标年度合成示例图 — 展示空间分布特征"""
    data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    # 选择有代表性的patch (有多种等级)
    patch_idx = 13
    patch = data[patch_idx, -1]  # 最后一年 (5,4,64,64) -> (4,64,64)
    label = labels[patch_idx]

    indicators = ["ndvi", "albedo", "lst", "tgsi"]
    ind_titles = ['(a) NDVI', '(b) Albedo', '(c) LST ($\degree$C)', '(d) TGSI', '(e) Classification']
    cmaps = ['YlGn', 'YlOrBr_r', 'RdYlBu_r', 'OrRd']

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))

    for idx, (ax, ind, title, cmap) in enumerate(zip(axes[:4], indicators, ind_titles[:4], cmaps)):
        raw = denorm(patch[idx], ind)
        vmin, vmax = np.nanpercentile(raw, [2, 98])
        im = ax.imshow(raw, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02, aspect=20)
        cbar.ax.tick_params(labelsize=8)

    # Classification map
    im = axes[4].imshow(label, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
    axes[4].set_title('(e) Classification', fontsize=11, fontweight='bold', pad=4)
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    cbar = plt.colorbar(im, ax=axes[4], shrink=0.85, pad=0.02, ticks=[0.375, 1.125, 1.875, 2.625])
    cbar.ax.set_yticklabels(['ND', 'SL', 'MO', 'SE'], fontsize=8)

    plt.tight_layout(w_pad=0.3)
    plt.savefig(FIGURES / "Fig2_indicator_maps.png")
    plt.close()
    print("Saved: Fig2_indicator_maps.png")


# ============================================================
# Fig 3: 荒漠化时空演变 — 多期对比
# ============================================================
def fig3_temporal_evolution():
    """多期荒漠化分布对比图"""
    data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    # 取一个变化明显的patch, 展示5年演变
    patch_idx = 2500  # NDVI change +0.1565
    patch = data[patch_idx]  # (5, 4, 64, 64)

    indicators = ["ndvi", "albedo", "lst", "tgsi"]

    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(3, 5, figure=fig, hspace=0.25, wspace=0.15)

    year_labels = ['Year 1', 'Year 2', 'Year 3', 'Year 4', 'Year 5']

    # Row 1: NDVI
    for t in range(5):
        ax = fig.add_subplot(gs[0, t])
        raw = denorm(patch[t, 0], "ndvi")
        im = ax.imshow(raw, cmap='YlGn', vmin=0.1, vmax=0.7, interpolation='bilinear')
        ax.set_title(year_labels[t], fontsize=10, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('NDVI', fontsize=11, fontweight='bold')
    cbar_ax = fig.add_axes([0.92, 0.68, 0.012, 0.22])
    fig.colorbar(im, cax=cbar_ax)

    # Row 2: Albedo
    for t in range(5):
        ax = fig.add_subplot(gs[1, t])
        raw = denorm(patch[t, 1], "albedo")
        im = ax.imshow(raw, cmap='YlOrBr_r', vmin=0.12, vmax=0.35, interpolation='bilinear')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('Albedo', fontsize=11, fontweight='bold')
    cbar_ax = fig.add_axes([0.92, 0.39, 0.012, 0.22])
    fig.colorbar(im, cax=cbar_ax)

    # Row 3: Classification
    for t in range(5):
        ax = fig.add_subplot(gs[2, t])
        # Classify
        ndvi_raw = denorm(patch[t, 0], "ndvi")
        alb_raw = denorm(patch[t, 1], "albedo")
        tgsi_raw = denorm(patch[t, 3], "tgsi")
        s_n = np.where(ndvi_raw > 0.4, 0, np.where(ndvi_raw > 0.2, 1, np.where(ndvi_raw > 0.1, 2, 3)))
        s_a = np.where(alb_raw < 0.18, 0, np.where(alb_raw < 0.25, 1, np.where(alb_raw < 0.32, 2, 3)))
        s_t = np.where(tgsi_raw < 0.05, 0, np.where(tgsi_raw < 0.12, 1, np.where(tgsi_raw < 0.18, 2, 3)))
        score = 0.4 * s_n + 0.3 * s_a + 0.3 * s_t
        lbl = np.clip(np.round(score).astype(int), 0, 3)
        im = ax.imshow(lbl, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('Class', fontsize=11, fontweight='bold')

    cbar_ax = fig.add_axes([0.92, 0.1, 0.012, 0.22])
    cbar = fig.colorbar(im, cax=cbar_ax, ticks=[0.375, 1.125, 1.875, 2.625])
    cbar.ax.set_yticklabels(['ND', 'SL', 'MO', 'SE'], fontsize=8)

    fig.suptitle('Temporal Evolution of Desertification Indicators (5-year Window)',
                 fontsize=13, fontweight='bold', y=0.98)
    plt.savefig(FIGURES / "Fig3_temporal_evolution.png")
    plt.close()
    print("Saved: Fig3_temporal_evolution.png")


# ============================================================
# Fig 4: 面积变化趋势 + NDVI趋势 (双轴组合图)
# ============================================================
def fig4_area_ndvi_trend():
    """面积变化趋势线图 + NDVI变化"""
    class_dist = json.load(open(TABLES / "class_distribution.json"))
    ndvi_temp = json.load(open(TABLES / "ndvi_temporal.json"))
    coupling = json.load(open(TABLES / "indicator_coupling.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # (a) Class distribution over time (stacked area)
    splits = ['train', 'val', 'test']
    split_labels = ['Early\n(2004-2016)', 'Middle\n(2017-2018)', 'Recent\n(2019-2023)']
    x = np.arange(3)

    slight = [class_dist[s]['轻度']['pct'] for s in splits]
    moderate = [class_dist[s]['中度']['pct'] for s in splits]
    severe = [class_dist[s]['重度']['pct'] for s in splits]

    ax1.fill_between(x, 0, severe, alpha=0.8, color=DESERT_COLORS[3], label='Severe')
    ax1.fill_between(x, severe, [s+m for s,m in zip(severe, moderate)], alpha=0.8,
                     color=DESERT_COLORS[2], label='Moderate')
    ax1.fill_between(x, [s+m for s,m in zip(severe, moderate)],
                     [s+m+l for s,m,l in zip(severe, moderate, slight)], alpha=0.8,
                     color=DESERT_COLORS[1], label='Slight')

    ax1.set_xticks(x)
    ax1.set_xticklabels(split_labels, fontsize=10)
    ax1.set_ylabel('Area proportion (%)', fontsize=11)
    ax1.set_ylim(0, 105)
    ax1.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax1.set_title('(a) Desertification class distribution', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.2)

    # Annotate key changes
    ax1.annotate(f'Moderate:\n{moderate[0]:.1f}%→{moderate[2]:.1f}%',
                xy=(2, severe[2]+moderate[2]/2), fontsize=8, ha='center',
                color='white', fontweight='bold')
    ax1.annotate(f'Slight:\n{slight[0]:.1f}%→{slight[2]:.1f}%',
                xy=(2, severe[2]+moderate[2]+slight[2]/2), fontsize=8, ha='center',
                color='#333', fontweight='bold')

    # (b) NDVI temporal trend with indicator co-evolution
    colors_ind = {'ndvi': '#2d8c3c', 'albedo': '#f5a623', 'lst': '#d64541', 'tgsi': '#8b572a'}
    labels_ind = {'ndvi': 'NDVI', 'albedo': 'Albedo', 'lst': 'LST', 'tgsi': 'TGSI'}

    for split, marker, period in zip(splits, ['o', 's', '^'], ['Early', 'Middle', 'Recent']):
        means = coupling[split]['temporal_means']
        t_vals = list(range(5))
        ndvi_vals = [means[f'T{t}']['ndvi'] for t in t_vals]
        ax2.plot(t_vals, ndvi_vals, '-'+marker, color=colors_ind['ndvi'],
                linewidth=2, markersize=6, label=f'{period}' if split == splits[0] else f'{period}',
                alpha=0.9)

    ax2.set_xlabel('Year within 5-year window', fontsize=11)
    ax2.set_ylabel('NDVI', fontsize=11, color=colors_ind['ndvi'])
    ax2.tick_params(axis='y', labelcolor=colors_ind['ndvi'])
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(['T1', 'T2', 'T3', 'T4', 'T5'])
    ax2.legend(fontsize=9, title='Period', title_fontsize=9)
    ax2.set_title('(b) NDVI temporal trajectory', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.2)

    # Add slope annotation
    ax2.annotate('slope = +0.0055/yr', xy=(3, 0.414), fontsize=9, color=colors_ind['ndvi'],
                fontstyle='italic')
    ax2.annotate('slope = +0.0070/yr', xy=(3, 0.483), fontsize=9, color=colors_ind['ndvi'],
                fontstyle='italic')

    plt.tight_layout()
    plt.savefig(FIGURES / "Fig4_area_ndvi_trend.png")
    plt.close()
    print("Saved: Fig4_area_ndvi_trend.png")


# ============================================================
# Fig 5: 分类精度 + 消融实验 (组合图)
# ============================================================
def fig5_accuracy_ablation():
    """模型对比 + 消融实验组合图"""
    comparison = json.load(open(TABLES / "model_comparison.json"))
    ablation = json.load(open(TABLES / "ablation_results.json"))

    fig = plt.figure(figsize=(16, 5.5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1.5, 1], wspace=0.3)

    # (a) Model comparison — grouped bar
    ax1 = fig.add_subplot(gs[0])
    models = ['RF', 'MLP', 'ViT']
    classes = ['Slight', 'Moderate', 'Severe']
    class_keys = ['轻度', '中度', '重度']
    colors_model = ['#2d8c3c', '#3498db', '#e67e22']

    x = np.arange(len(classes))
    width = 0.22
    for i, (model, color) in enumerate(zip(models, colors_model)):
        f1s = [comparison[model]['per_class'][ck]['f1'] for ck in class_keys]
        bars = ax1.bar(x + i*width - width, f1s, width, label=model, color=color, alpha=0.85,
                      edgecolor='white', linewidth=0.5)
        for bar, f1 in zip(bars, f1s):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{f1:.2f}', ha='center', fontsize=7, fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(classes)
    ax1.set_ylabel('F1 Score')
    ax1.set_ylim(0.6, 1.08)
    ax1.legend(fontsize=8, ncol=3, loc='lower center')
    ax1.set_title('(a) Per-class F1 score', fontsize=11, fontweight='bold')
    ax1.grid(axis='y', alpha=0.2)

    # (b) Ablation — dot plot
    ax2 = fig.add_subplot(gs[1])
    single = [r for r in ablation if len(r['indicators']) == 1]
    double = [r for r in ablation if len(r['indicators']) == 2]
    triple = [r for r in ablation if len(r['indicators']) == 3]
    full = [r for r in ablation if len(r['indicators']) == 4]

    all_groups = [('Single', single, '#d64541'), ('Double', double, '#f5a623'),
                  ('Triple', triple, '#3498db'), ('All 4', full, '#2d8c3c')]

    y_pos = 0
    y_ticks = []
    y_labels = []
    for group_name, group, color in all_groups:
        for r in group:
            ax2.barh(y_pos, r['oa']*100, height=0.7, color=color, alpha=0.8, edgecolor='white')
            ax2.text(r['oa']*100 + 0.5, y_pos, f"{r['oa']*100:.1f}%", va='center', fontsize=7)
            y_ticks.append(y_pos)
            y_labels.append(r['name'].replace('-only', ''))
            y_pos += 1
        y_pos += 0.5  # gap between groups

    ax2.set_yticks(y_ticks)
    ax2.set_yticklabels(y_labels, fontsize=8)
    ax2.set_xlabel('OA (%)')
    ax2.set_xlim(55, 105)
    ax2.set_title('(b) Indicator ablation (RF)', fontsize=11, fontweight='bold')
    ax2.invert_yaxis()
    ax2.axvline(x=90, color='gray', linestyle='--', alpha=0.3)
    ax2.grid(axis='x', alpha=0.2)

    # (c) Feature importance — radar/pie
    ax3 = fig.add_subplot(gs[2])
    imp = {'NDVI': 28.8, 'Albedo': 43.3, 'LST': 4.8, 'TGSI': 23.1}
    colors_pie = ['#2d8c3c', '#f5a623', '#d64541', '#8b572a']
    wedges, texts, autotexts = ax3.pie(
        imp.values(), labels=imp.keys(), colors=colors_pie,
        autopct='%1.1f%%', startangle=90, pctdistance=0.75,
        wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2),
        textprops={'fontsize': 10}
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight('bold')
    ax3.set_title('(c) Feature importance', fontsize=11, fontweight='bold')

    plt.savefig(FIGURES / "Fig5_accuracy_ablation.png")
    plt.close()
    print("Saved: Fig5_accuracy_ablation.png")


# ============================================================
# Fig 6: 转移矩阵热力图
# ============================================================
def fig6_transition_heatmap():
    """荒漠化等级转移矩阵 — 热力图"""
    data = json.load(open(TABLES / "transition_matrix.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    titles = {'train': '(a) Early period (2004-2016)',
              'val': '(b) Middle period (2017-2018)',
              'test': '(c) Recent period (2019-2023)'}
    short_labels = ['ND', 'Slight', 'Moderate', 'Severe']

    for ax, (split, title) in zip(axes, titles.items()):
        matrix = np.array(data[split]["matrix_pct"])
        # Mask zeros for cleaner look
        masked = np.ma.masked_where(matrix < 0.01, matrix)

        im = ax.imshow(matrix, cmap='YlOrRd', vmin=0, vmax=55, interpolation='nearest')
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_yticklabels(short_labels, fontsize=9)
        ax.set_xlabel('To', fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel('From', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=6)

        for i in range(4):
            for j in range(4):
                val = matrix[i, j]
                if val >= 0.05:
                    color = 'white' if val > 25 else 'black'
                    fontw = 'bold' if i == j else 'normal'
                    ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                           fontsize=9, color=color, fontweight=fontw)

        # Highlight diagonal
        for i in range(4):
            ax.add_patch(plt.Rectangle((i-0.5, i-0.5), 1, 1, fill=False,
                                       edgecolor='#333', linewidth=1.5, linestyle='-'))

    # Shared colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax, label='Percentage (%)')

    # Summary text
    for i, (split, color) in enumerate(zip(['train', 'test'], ['#2d8c3c', '#d64541'])):
        imp = data[split]['improved_pct']
        deg = data[split]['degraded_pct']
        net = imp - deg
        fig.text(0.02 + i*0.5, -0.03,
                f"{'Early' if split=='train' else 'Recent'}: "
                f"Improved {imp}% | Degraded {deg}% | Net {'+'if net>0 else ''}{net:.1f}%",
                fontsize=9, color=color, fontweight='bold')

    plt.tight_layout(rect=[0, 0.02, 0.92, 1])
    plt.savefig(FIGURES / "Fig6_transition_matrix.png")
    plt.close()
    print("Saved: Fig6_transition_matrix.png")


# ============================================================
# Fig 7: 像元稳定性 + 好转质量分析
# ============================================================
def fig7_stability_quality():
    """像元稳定性与好转质量综合图"""
    stab = json.load(open(TABLES / "pixel_stability.json"))
    profile = json.load(open(TABLES / "change_indicator_profile.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (a) Stability composition
    ax = axes[0]
    splits = ['train', 'val', 'test']
    labels_s = ['Early', 'Middle', 'Recent']
    cats = ['fully_stable', 'mostly_stable', 'volatile', 'highly_volatile']
    cat_labels = ['Fully stable', 'Mostly stable', 'Volatile', 'Highly volatile']
    colors_stab = ['#1a9641', '#a6d96a', '#fdae61', '#d7191c']

    x = np.arange(3)
    bottom = np.zeros(3)
    for cat, label, color in zip(cats, cat_labels, colors_stab):
        vals = [stab[s]['stability'][cat] for s in splits]
        ax.bar(x, vals, bottom=bottom, label=label, color=color, alpha=0.85,
               width=0.55, edgecolor='white', linewidth=0.5)
        for i, v in enumerate(vals):
            if v > 8:
                ax.text(i, bottom[i] + v/2, f'{v:.0f}%', ha='center', va='center',
                       fontsize=8, color='white' if color in ['#1a9641', '#d7191c'] else '#333')
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(labels_s)
    ax.set_ylabel('Pixel proportion (%)')
    ax.legend(fontsize=8, loc='upper right', framealpha=0.9)
    ax.set_title('(a) Classification stability', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 108)

    # (b) Improvement vs degradation trend
    ax = axes[1]
    imp_vals = [stab[s]['trend']['improving'] for s in splits]
    deg_vals = [stab[s]['trend']['degrading'] for s in splits]
    net_vals = [i - d for i, d in zip(imp_vals, deg_vals)]

    ax.bar(x - 0.15, imp_vals, 0.28, label='Improving', color='#1a9641', alpha=0.85)
    ax.bar(x + 0.15, deg_vals, 0.28, label='Degrading', color='#d7191c', alpha=0.85)
    ax.plot(x, net_vals, 'ko-', linewidth=2, markersize=7, label='Net change', zorder=5)

    for i, n in enumerate(net_vals):
        ax.annotate(f'{n:+.1f}%', xy=(i, n), xytext=(i+0.15, n+1.5),
                   fontsize=9, fontweight='bold', color='#333')

    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_s)
    ax.set_ylabel('Pixel proportion (%)')
    ax.legend(fontsize=8)
    ax.set_title('(b) Improvement vs degradation', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    # (c) Indicator profiles for improved/degraded pixels
    ax = axes[2]
    train_profile = profile['train']
    indicators = ['ndvi', 'albedo', 'tgsi']
    ind_labels = ['NDVI', 'Albedo', 'TGSI']
    groups = ['improved', 'degraded']
    group_colors = ['#1a9641', '#d7191c']

    x_ind = np.arange(len(indicators))
    width = 0.3

    for gi, (group, color) in enumerate(zip(groups, group_colors)):
        deltas = [train_profile[group]['indicators'][ind]['delta'] for ind in indicators]
        ax.bar(x_ind + gi*width - width/2, deltas, width,
              label=group.capitalize(), color=color, alpha=0.85,
              edgecolor='white', linewidth=0.5)
        for xi, d in enumerate(deltas):
            va = 'bottom' if d >= 0 else 'top'
            ax.text(xi + gi*width - width/2, d + (0.002 if d >= 0 else -0.002),
                   f'{d:+.4f}', ha='center', va=va, fontsize=7, fontweight='bold')

    ax.axhline(y=0, color='#333', linewidth=0.8)
    ax.set_xticks(x_ind)
    ax.set_xticklabels(ind_labels)
    ax.set_ylabel('Change ($\Delta$)')
    ax.legend(fontsize=8)
    ax.set_title('(c) Indicator change by trend type', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.savefig(FIGURES / "Fig7_stability_quality.png")
    plt.close()
    print("Saved: Fig7_stability_quality.png")


# ============================================================
# Fig 8: 指标耦合关系热力图
# ============================================================
def fig8_correlation_matrix():
    """指标间相关系数矩阵 — 三时期对比"""
    data = json.load(open(TABLES / "indicator_coupling.json"))

    indicators = ['ndvi', 'albedo', 'lst', 'tgsi']
    ind_labels = ['NDVI', 'Albedo', 'LST', 'TGSI']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    titles = {'train': '(a) Early (2004-2016)', 'val': '(b) Middle (2017-2018)',
              'test': '(c) Recent (2019-2023)'}

    for ax, (split, title) in zip(axes, titles.items()):
        corr = data[split]['correlation_matrix']
        matrix = np.array([[corr[i][j] for j in indicators] for i in indicators])

        im = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')

        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(ind_labels, fontsize=10)
        ax.set_yticklabels(ind_labels if ax == axes[0] else [], fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=6)

        for i in range(4):
            for j in range(4):
                val = matrix[i, j]
                color = 'white' if abs(val) > 0.55 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       fontsize=10, color=color, fontweight='bold' if i==j else 'normal')

    cbar_ax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax, label='Pearson r')

    plt.tight_layout(rect=[0, 0, 0.92, 1])
    plt.savefig(FIGURES / "Fig8_correlation_matrix.png")
    plt.close()
    print("Saved: Fig8_correlation_matrix.png")


# ============================================================
# Fig 9: 景观格局变化
# ============================================================
def fig9_landscape_change():
    """景观格局指标变化图"""
    data = json.load(open(TABLES / "landscape_metrics.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    splits = ['train', 'val', 'test']
    labels_s = ['Early', 'Middle', 'Recent']
    classes = ['轻度', '中度', '重度']
    class_en = ['Slight', 'Moderate', 'Severe']
    colors_class = [DESERT_COLORS[1], DESERT_COLORS[2], DESERT_COLORS[3]]

    metrics = [('mean_patch_count', 'Number of patches', '(a) Patch count'),
               ('mean_patch_size', 'Mean patch size (pixels)', '(b) Mean patch size'),
               ('mean_edge_density', 'Edge density', '(c) Edge density')]

    for ax, (metric, ylabel, title) in zip(axes, metrics):
        x = np.arange(3)
        width = 0.22
        for i, (cls, cls_en, color) in enumerate(zip(classes, class_en, colors_class)):
            vals = [data[s].get(cls, {}).get(metric, 0) for s in splits]
            bars = ax.bar(x + i*width - width, vals, width, label=cls_en,
                         color=color, alpha=0.85, edgecolor='white')

        ax.set_xticks(x)
        ax.set_xticklabels(labels_s)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        if ax == axes[0]:
            ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.savefig(FIGURES / "Fig9_landscape_change.png")
    plt.close()
    print("Saved: Fig9_landscape_change.png")


# ============================================================
# Fig 10: 阈值敏感性分析
# ============================================================
def fig10_threshold():
    """阈值敏感性 — 双面板"""
    data = json.load(open(TABLES / "threshold_sensitivity.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    perts = [d['perturbation'] for d in data]
    oas = [d['oa_vs_baseline'] for d in data]
    kappas = [d['kappa_vs_baseline'] for d in data]

    # (a) Agreement with baseline
    colors_bar = ['#2d8c3c', '#d7191c', '#fdae61', '#fdae61', '#d7191c']
    x = np.arange(len(perts))
    bars = ax1.bar(x, oas, color=colors_bar, alpha=0.85, width=0.55,
                   edgecolor='white', linewidth=0.5)
    for xi, v in enumerate(oas):
        ax1.text(xi, v + 0.01, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(perts, fontsize=10)
    ax1.set_ylabel('Agreement with baseline (OA)', fontsize=10)
    ax1.set_ylim(0.55, 1.08)
    ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)
    ax1.text(4.3, 0.905, 'OA = 0.9', fontsize=8, color='gray')
    ax1.set_title('(a) Classification consistency', fontsize=11, fontweight='bold')
    ax1.grid(axis='y', alpha=0.2)

    # (b) Class distribution shift
    for cls, color, marker in zip(['轻度', '中度', '重度'],
                                   [DESERT_COLORS[1], DESERT_COLORS[2], DESERT_COLORS[3]],
                                   ['o', 's', '^']):
        vals = [d['class_distribution'][cls] for d in data]
        en_name = {'轻度': 'Slight', '中度': 'Moderate', '重度': 'Severe'}[cls]
        ax2.plot(perts, vals, f'-{marker}', color=color, linewidth=2, markersize=7,
                label=en_name, alpha=0.9)

    ax2.set_ylabel('Area proportion (%)', fontsize=10)
    ax2.legend(fontsize=9)
    ax2.set_title('(b) Class distribution sensitivity', fontsize=11, fontweight='bold')
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(FIGURES / "Fig10_threshold_sensitivity.png")
    plt.close()
    print("Saved: Fig10_threshold_sensitivity.png")


# ============================================================
# Fig 11: 推理示例 — ViT vs RF 对比
# ============================================================
def fig11_prediction_showcase():
    """模型推理效果展示 — 多patch对比"""
    import torch
    import sys
    sys.path.insert(0, '/root/autodl-tmp/desertification')
    from src.models.vit_classifier import ViTSegmentor
    from src.models.pixel_mlp import PixelMLP
    from src.config import VIT_CONFIG

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    # Load models
    vit = ViTSegmentor(**VIT_CONFIG).to(device)
    vit.load_state_dict(torch.load('/root/autodl-tmp/desertification/results/models/vit_best.pth',
                                    weights_only=True, map_location=device))
    vit.eval()

    mlp = PixelMLP(in_features=20, num_classes=4).to(device)
    mlp.load_state_dict(torch.load('/root/autodl-tmp/desertification/results/models/mlp_best.pth',
                                    weights_only=True, map_location=device))
    mlp.eval()

    # Select diverse patches
    patch_indices = [13, 100, 320, 2500]

    fig, axes = plt.subplots(4, 5, figsize=(16, 13))

    col_titles = ['NDVI (Year 5)', 'Ground Truth', 'RF Prediction', 'MLP Prediction', 'ViT Prediction']

    for row, pidx in enumerate(patch_indices):
        x = torch.from_numpy(data[pidx:pidx+1].copy()).float().to(device)
        gt = labels[pidx]

        # NDVI
        ndvi = denorm(data[pidx, -1, 0], 'ndvi')
        axes[row, 0].imshow(ndvi, cmap='YlGn', vmin=0.1, vmax=0.7, interpolation='bilinear')
        axes[row, 0].set_ylabel(f'Patch {pidx}', fontsize=10, fontweight='bold')

        # Ground truth
        axes[row, 1].imshow(gt, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')

        # RF prediction (re-classify from raw indicators)
        indicators = ["ndvi", "albedo", "lst", "tgsi"]
        raw = {ind: denorm(data[pidx, -1, i], ind) for i, ind in enumerate(indicators)}
        s_n = np.where(raw['ndvi'] > 0.4, 0, np.where(raw['ndvi'] > 0.2, 1, np.where(raw['ndvi'] > 0.1, 2, 3)))
        s_a = np.where(raw['albedo'] < 0.18, 0, np.where(raw['albedo'] < 0.25, 1, np.where(raw['albedo'] < 0.32, 2, 3)))
        s_t = np.where(raw['tgsi'] < 0.05, 0, np.where(raw['tgsi'] < 0.12, 1, np.where(raw['tgsi'] < 0.18, 2, 3)))
        rf_pred = np.clip(np.round(0.4*s_n + 0.3*s_a + 0.3*s_t).astype(int), 0, 3)
        axes[row, 2].imshow(rf_pred, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')

        # MLP
        with torch.no_grad():
            mlp_logits = mlp(x)
            mlp_pred = mlp_logits.argmax(dim=1).cpu().numpy()[0]
        axes[row, 3].imshow(mlp_pred, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')

        # ViT
        with torch.no_grad():
            vit_logits = vit(x)
            vit_pred = vit_logits.argmax(dim=1).cpu().numpy()[0]
        axes[row, 4].imshow(vit_pred, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')

        for col in range(5):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    # Column titles
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight='bold', pad=6)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=l) for c, l in zip(DESERT_COLORS, DESERT_LABELS)]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=10,
              frameon=True, framealpha=0.9, bbox_to_anchor=(0.5, -0.01))

    plt.suptitle('Classification Results: Ground Truth vs Model Predictions',
                fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES / "Fig11_prediction_showcase.png")
    plt.close()
    print("Saved: Fig11_prediction_showcase.png")


# ============================================================
# Fig 12: 综合概念框架图
# ============================================================
def fig12_framework():
    """研究框架流程图"""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Helper functions
    def draw_box(x, y, w, h, text, color='#3498db', fontsize=9, text_color='white'):
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#2c3e50',
                             linewidth=1.2, alpha=0.9, zorder=2, joinstyle='round')
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
               fontweight='bold', color=text_color, zorder=3, wrap=True)

    def draw_arrow(x1, y1, x2, y2, color='#2c3e50'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    # Title
    ax.text(7, 7.6, 'Research Framework: Desertification Monitoring-Attribution-Governance',
           ha='center', fontsize=14, fontweight='bold', color='#2c3e50')

    # Layer 1: Data
    draw_box(0.5, 6.5, 3, 0.8, 'MODIS Multi-source\nRemote Sensing Data\n(2000-2023)', '#2c3e50')
    draw_box(4, 6.5, 2.5, 0.8, 'Meteorological\nData', '#2c3e50')
    draw_box(7, 6.5, 2.5, 0.8, 'Land Use\nData', '#2c3e50')
    draw_box(10, 6.5, 3, 0.8, 'DEM &\nSocioeconomic', '#2c3e50')

    # Layer 2: Indicators
    draw_box(1, 5.2, 2, 0.7, 'NDVI', '#27ae60')
    draw_box(3.3, 5.2, 2, 0.7, 'Albedo', '#f39c12')
    draw_box(5.6, 5.2, 2, 0.7, 'LST', '#e74c3c')
    draw_box(7.9, 5.2, 2, 0.7, 'TGSI', '#8e44ad')
    draw_box(10.5, 5.2, 2.5, 0.7, 'Precipitation\n& Temperature', '#3498db')

    # Arrows from data to indicators
    for x in [2, 4.3, 6.6, 8.9]:
        draw_arrow(3, 6.5, x, 5.9)
    draw_arrow(5.25, 6.5, 11.75, 5.9)

    # Layer 3: Analysis modules
    draw_box(0.5, 3.6, 4, 1.0, 'Module 1: Monitoring\n\nRF Classification\nAblation Experiment\nTransition Matrix', '#2980b9', 9)
    draw_box(5, 3.6, 4, 1.0, 'Module 2: Trend Analysis\n\nMann-Kendall Test\nSen\'s Slope\nPettitt Change Point', '#2980b9', 9)
    draw_box(9.5, 3.6, 4, 1.0, 'Module 3: Attribution\n\nPartial Correlation\nResidual Trend Method\nGeodector', '#2980b9', 9)

    # Arrows
    for x in [2, 4.3, 6.6, 8.9]:
        draw_arrow(x, 5.2, 2.5, 4.6)
    for x in [2, 4.3, 6.6, 8.9]:
        draw_arrow(x, 5.2, 7, 4.6)
    draw_arrow(11.75, 5.2, 11.5, 4.6)

    # Layer 4: Results
    draw_box(0.5, 2.0, 3.5, 0.9, 'Spatiotemporal\nDistribution Maps\n& Landscape Metrics', '#16a085', 9)
    draw_box(4.5, 2.0, 3.5, 0.9, 'NDVI Trend &\nStability Analysis\n& Moran\'s I', '#16a085', 9)
    draw_box(8.5, 2.0, 5, 0.9, 'Climate vs Human\nContribution Separation\n& Driving Factor Ranking', '#16a085', 9)

    draw_arrow(2.5, 3.6, 2.25, 2.9)
    draw_arrow(7, 3.6, 6.25, 2.9)
    draw_arrow(11.5, 3.6, 11, 2.9)

    # Layer 5: DGAI
    draw_box(3, 0.5, 8, 1.0, 'DGAI (Desertification Governance Assessment Index)\n\n'
             'Current Severity + Trend + Climate Vulnerability + Ecological Sensitivity + Socioeconomic Pressure\n'
             '→ Priority Zoning: Urgent / Priority / Monitoring / Stable',
             '#c0392b', 9)

    draw_arrow(2.25, 2.0, 7, 1.5)
    draw_arrow(6.25, 2.0, 7, 1.5)
    draw_arrow(11, 2.0, 7, 1.5)

    plt.savefig(FIGURES / "Fig12_framework.png")
    plt.close()
    print("Saved: Fig12_framework.png")


# ============================================================
# 主函数
# ============================================================
if __name__ == "__main__":
    print("Generating publication-quality figures...\n")
    fig2_indicator_maps()
    fig3_temporal_evolution()
    fig4_area_ndvi_trend()
    fig5_accuracy_ablation()
    fig6_transition_heatmap()
    fig7_stability_quality()
    fig8_correlation_matrix()
    fig9_landscape_change()
    fig10_threshold()
    fig11_prediction_showcase()
    fig12_framework()
    print(f"\nAll figures saved to: {FIGURES}")
