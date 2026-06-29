"""
Fig3 重做: 时空演变图
- Row 1: NDVI (连续, 变化最直观)
- Row 2: 荒漠化综合评分 (连续0-3, 非离散分类)
- Row 3: 与首年的差值 (NDVI变化量, 红蓝色)
- Row 4: 与首年的差值 (荒漠化评分变化, 好转=蓝 退化=红)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.8,
    'axes.unicode_minus': False,
})

PATCHES_DIR = Path("/root/autodl-tmp/patches")
FIGURES = Path("/root/autodl-tmp/desertification/results/figures")

NORM = {
    "ndvi":   {"p1": 0.14176, "p99": 0.76624},
    "albedo": {"p1": 0.12414, "p99": 0.33330},
    "lst":    {"p1": 9.74952, "p99": 25.11080},
    "tgsi":   {"p1": 0.16734, "p99": 0.29967},
}

def denorm(data_norm, indicator):
    p1, p99 = NORM[indicator]["p1"], NORM[indicator]["p99"]
    return data_norm * (p99 - p1) + p1


def compute_severity_score(ndvi, albedo, tgsi):
    """连续荒漠化严重度评分 (0=健康, 3=极重度), 不做四舍五入"""
    # NDVI: 高=好 → 评分低
    s_ndvi = np.clip((0.4 - ndvi) / 0.3, 0, 3)  # 0.4以上=0, 0.1以下=3
    # Albedo: 高=差 → 评分高
    s_alb = np.clip((albedo - 0.18) / 0.14 * 3, 0, 3)
    # TGSI: 高=差 → 评分高
    s_tgsi = np.clip((tgsi - 0.05) / 0.13 * 3, 0, 3)
    score = 0.4 * s_ndvi + 0.3 * s_alb + 0.3 * s_tgsi
    return score


def main():
    data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')

    # 找一个变化大的patch
    # patch 2500: NDVI change +0.1565
    pidx = 2500
    patch = data[pidx]  # (5, 4, 64, 64)

    year_labels = ['Year 1', 'Year 2', 'Year 3', 'Year 4', 'Year 5']

    fig = plt.figure(figsize=(17, 12))
    gs = GridSpec(4, 6, figure=fig, hspace=0.28, wspace=0.08,
                  width_ratios=[1, 1, 1, 1, 1, 0.06])

    # === 准备数据 ===
    ndvi_all = [denorm(patch[t, 0], 'ndvi') for t in range(5)]
    severity_all = []
    for t in range(5):
        nd = denorm(patch[t, 0], 'ndvi')
        al = denorm(patch[t, 1], 'albedo')
        tg = denorm(patch[t, 3], 'tgsi')
        severity_all.append(compute_severity_score(nd, al, tg))

    ndvi_diff = [ndvi_all[t] - ndvi_all[0] for t in range(5)]
    sev_diff = [severity_all[t] - severity_all[0] for t in range(5)]

    # === Row 1: NDVI ===
    for t in range(5):
        ax = fig.add_subplot(gs[0, t])
        im = ax.imshow(ndvi_all[t], cmap='YlGn', vmin=0.10, vmax=0.65,
                       interpolation='bilinear')
        ax.set_title(year_labels[t], fontsize=12, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('NDVI', fontsize=13, fontweight='bold', labelpad=8)
        # 左上角标注均值
        mean_v = ndvi_all[t].mean()
        ax.text(3, 6, f'{mean_v:.3f}', fontsize=8, color='white',
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.2',
                facecolor='black', alpha=0.6))

    cax = fig.add_subplot(gs[0, 5])
    fig.colorbar(im, cax=cax)

    # === Row 2: 荒漠化综合评分 (连续) ===
    # 自定义colormap: 绿→黄→橙→红, 渐变连续
    sev_colors = ['#1a9641', '#66bd63', '#a6d96a', '#d9ef8b',
                  '#fee08b', '#fdae61', '#f46d43', '#d73027']
    sev_cmap = mcolors.LinearSegmentedColormap.from_list('severity', sev_colors, N=256)

    for t in range(5):
        ax = fig.add_subplot(gs[1, t])
        im2 = ax.imshow(severity_all[t], cmap=sev_cmap, vmin=0, vmax=2.5,
                        interpolation='bilinear')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('Severity\nScore', fontsize=13, fontweight='bold', labelpad=8)
        mean_s = severity_all[t].mean()
        ax.text(3, 6, f'{mean_s:.2f}', fontsize=8, color='white',
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.2',
                facecolor='black', alpha=0.6))

    cax2 = fig.add_subplot(gs[1, 5])
    cbar2 = fig.colorbar(im2, cax=cax2, ticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cbar2.ax.set_yticklabels(['0\n(Healthy)', '0.5', '1.0\n(Slight)', '1.5', '2.0\n(Moderate)', '2.5'], fontsize=7)

    # === Row 3: NDVI变化量 (vs Year1) ===
    for t in range(5):
        ax = fig.add_subplot(gs[2, t])
        vmax_d = 0.15
        im3 = ax.imshow(ndvi_diff[t], cmap='RdYlGn', vmin=-vmax_d, vmax=vmax_d,
                        interpolation='bilinear')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('$\Delta$NDVI\n(vs Year 1)', fontsize=13, fontweight='bold', labelpad=8)
        if t > 0:
            mean_d = ndvi_diff[t].mean()
            ax.text(3, 6, f'{mean_d:+.4f}', fontsize=8, color='black',
                    fontweight='bold', bbox=dict(boxstyle='round,pad=0.2',
                    facecolor='white', alpha=0.7))
        else:
            ax.text(32, 32, 'Reference', fontsize=10, ha='center', va='center',
                   color='gray', fontstyle='italic')

    cax3 = fig.add_subplot(gs[2, 5])
    cbar3 = fig.colorbar(im3, cax=cax3)
    cbar3.ax.set_ylabel('Greening ← → Browning', fontsize=8)

    # === Row 4: 荒漠化评分变化 (vs Year1) ===
    for t in range(5):
        ax = fig.add_subplot(gs[3, t])
        vmax_s = 0.8
        # 注意: severity变化为负=好转(绿), 正=退化(红)
        im4 = ax.imshow(sev_diff[t], cmap='RdYlGn_r', vmin=-vmax_s, vmax=vmax_s,
                        interpolation='bilinear')
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_ylabel('$\Delta$Severity\n(vs Year 1)', fontsize=13, fontweight='bold', labelpad=8)
        if t > 0:
            mean_ds = sev_diff[t].mean()
            improved_pct = (sev_diff[t] < -0.1).mean() * 100
            ax.text(3, 6, f'{mean_ds:+.3f}', fontsize=8, color='black',
                    fontweight='bold', bbox=dict(boxstyle='round,pad=0.2',
                    facecolor='white', alpha=0.7))
            ax.text(3, 58, f'{improved_pct:.0f}% improved', fontsize=7, color='#1a9641',
                    fontweight='bold', bbox=dict(boxstyle='round,pad=0.1',
                    facecolor='white', alpha=0.7))
        else:
            ax.text(32, 32, 'Reference', fontsize=10, ha='center', va='center',
                   color='gray', fontstyle='italic')

    cax4 = fig.add_subplot(gs[3, 5])
    cbar4 = fig.colorbar(im4, cax=cax4)
    cbar4.ax.set_ylabel('Improvement ← → Degradation', fontsize=8)

    fig.suptitle('Temporal Evolution of Desertification (5-year Window, Patch #2500)',
                 fontsize=14, fontweight='bold', y=1.0)

    plt.savefig(FIGURES / "Fig3_temporal_evolution_v2.png")
    plt.close()
    print("Saved: Fig3_temporal_evolution_v2.png")

    # ========================================
    # 再做一版: 多patch对比 (3个代表性patch)
    # ========================================
    patch_ids = [2500, 3050, 100]  # 好转明显 / 中度为主 / 混合
    patch_labels = ['Patch A\n(Strong improvement)', 'Patch B\n(Moderate-dominated)', 'Patch C\n(Mixed classes)']

    fig2 = plt.figure(figsize=(17, 13))
    gs2 = GridSpec(3, 6, figure=fig2, hspace=0.3, wspace=0.08,
                   width_ratios=[1, 1, 1, 1, 1, 0.06])

    for row, (pidx, plabel) in enumerate(zip(patch_ids, patch_labels)):
        p = data[pidx]
        ndvi_series = [denorm(p[t, 0], 'ndvi') for t in range(5)]
        sev_series = []
        for t in range(5):
            nd = denorm(p[t, 0], 'ndvi')
            al = denorm(p[t, 1], 'albedo')
            tg = denorm(p[t, 3], 'tgsi')
            sev_series.append(compute_severity_score(nd, al, tg))

        for t in range(5):
            ax = fig2.add_subplot(gs2[row, t])

            # 上半: NDVI
            # 下半: severity change
            # 用severity score连续图
            im = ax.imshow(sev_series[t], cmap=sev_cmap, vmin=0, vmax=2.5,
                          interpolation='bilinear')
            ax.set_xticks([]); ax.set_yticks([])

            if row == 0:
                ax.set_title(year_labels[t], fontsize=12, fontweight='bold')
            if t == 0:
                ax.set_ylabel(plabel, fontsize=10, fontweight='bold', labelpad=8)

            # Annotate mean values
            mean_ndvi = ndvi_series[t].mean()
            mean_sev = sev_series[t].mean()
            ax.text(2, 6, f'NDVI={mean_ndvi:.3f}\nSev={mean_sev:.2f}', fontsize=7,
                   color='white', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.55))

            # Arrow for change direction
            if t > 0:
                delta_sev = sev_series[t].mean() - sev_series[0].mean()
                color = '#1a9641' if delta_sev < 0 else '#d73027'
                symbol = '▼' if delta_sev < 0 else '▲'
                ax.text(55, 6, f'{symbol}{abs(delta_sev):.2f}', fontsize=7,
                       color=color, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7))

    cax_final = fig2.add_axes([0.88, 0.15, 0.015, 0.7])
    cbar_f = fig2.colorbar(im, cax=cax_final, ticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cbar_f.ax.set_yticklabels(['0 (Healthy)', '0.5', '1.0 (Slight)', '1.5',
                                '2.0 (Moderate)', '2.5 (Severe)'], fontsize=8)
    cbar_f.set_label('Desertification Severity Score', fontsize=10)

    fig2.suptitle('Multi-year Desertification Severity Evolution (Representative Patches)',
                  fontsize=14, fontweight='bold', y=0.98)

    plt.savefig(FIGURES / "Fig3_multi_patch_evolution.png")
    plt.close()
    print("Saved: Fig3_multi_patch_evolution.png")


if __name__ == "__main__":
    main()
