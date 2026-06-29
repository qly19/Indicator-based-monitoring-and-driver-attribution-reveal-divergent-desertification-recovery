"""
Fig3 最终版: 3个代表性patch的时空演变
- 好转案例 / 退化案例 / 高空间异质性案例
- 连续荒漠化评分 + 变化量图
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
    "tgsi":   {"p1": 0.16734, "p99": 0.29967},
}

def denorm(d, ind):
    return d * (NORM[ind]['p99'] - NORM[ind]['p1']) + NORM[ind]['p1']

def severity(ndvi, albedo, tgsi):
    s_n = np.clip((0.4 - ndvi) / 0.3, 0, 3)
    s_a = np.clip((albedo - 0.18) / 0.14 * 3, 0, 3)
    s_t = np.clip((tgsi - 0.05) / 0.13 * 3, 0, 3)
    return 0.4 * s_n + 0.3 * s_a + 0.3 * s_t

sev_colors = ['#1a6e1a', '#2d9a2d', '#66bd63', '#a6d96a', '#d9ef8b',
              '#fee08b', '#fdae61', '#f46d43', '#d73027', '#a50026']
sev_cmap = mcolors.LinearSegmentedColormap.from_list('sev', sev_colors, N=256)

div_colors = ['#053061', '#2166ac', '#4393c3', '#92c5de', '#d1e5f0',
              '#f7f7f7', '#fddbc7', '#f4a582', '#d6604d', '#b2182b', '#67001f']
div_cmap = mcolors.LinearSegmentedColormap.from_list('div', div_colors, N=256)


def main():
    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')

    # 三个案例
    cases = [
        ('train', 2716, 'Case A: Significant improvement'),
        ('train', 784,  'Case B: Significant degradation'),
        ('test',  1543, 'Case C: Spatially heterogeneous change'),
    ]

    year_labels = ['Year 1', 'Year 2', 'Year 3', 'Year 4', 'Year 5']

    # ============ 大图: 上半=Severity, 下半=Change ============
    fig = plt.figure(figsize=(18, 16))

    # 6 rows: 3 cases × (severity + change)
    gs = GridSpec(6, 6, figure=fig, hspace=0.15, wspace=0.06,
                  width_ratios=[1, 1, 1, 1, 1, 0.07],
                  height_ratios=[1, 0.8, 0.15, 1, 0.8, 0.15])

    for case_idx, (split, pidx, title) in enumerate(cases):
        data = train_data if split == 'train' else test_data
        p = data[pidx]  # (5, 4, 64, 64)

        sev_maps = []
        for t in range(5):
            nd = denorm(p[t, 0], 'ndvi')
            al = denorm(p[t, 1], 'albedo')
            tg = denorm(p[t, 3], 'tgsi')
            sev_maps.append(severity(nd, al, tg))

        change_maps = [sev_maps[t] - sev_maps[0] for t in range(5)]

        # Row positions
        if case_idx == 0:
            sev_row, chg_row = 0, 1
        elif case_idx == 1:
            sev_row, chg_row = 3, 4
        else:
            # Case C needs its own figure section
            pass

        if case_idx < 2:
            # Severity row
            for t in range(5):
                ax = fig.add_subplot(gs[sev_row, t])
                im_sev = ax.imshow(sev_maps[t], cmap=sev_cmap, vmin=0, vmax=2.2,
                                   interpolation='bilinear')
                ax.set_xticks([]); ax.set_yticks([])
                if case_idx == 0 and t < 5:
                    ax.set_title(year_labels[t], fontsize=12, fontweight='bold')
                if t == 0:
                    ax.set_ylabel(f'{title}\nSeverity', fontsize=9, fontweight='bold', labelpad=5)

                mean_s = sev_maps[t].mean()
                ax.text(2, 5, f'{mean_s:.2f}', fontsize=9, color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.6))

            # Change row
            for t in range(5):
                ax = fig.add_subplot(gs[chg_row, t])
                if t == 0:
                    ax.imshow(np.zeros_like(change_maps[0]), cmap='gray', vmin=0, vmax=1)
                    ax.text(32, 32, 'Baseline', ha='center', va='center', fontsize=11,
                           color='#666', fontstyle='italic', fontweight='bold')
                    ax.set_ylabel('Change\nvs Year 1', fontsize=9, fontweight='bold', labelpad=5)
                else:
                    vmax_c = 0.5
                    im_chg = ax.imshow(change_maps[t], cmap=div_cmap, vmin=-vmax_c, vmax=vmax_c,
                                       interpolation='bilinear')
                    mean_c = change_maps[t].mean()
                    imp_pct = (change_maps[t] < -0.05).mean() * 100
                    deg_pct = (change_maps[t] > 0.05).mean() * 100

                    color = '#1a6e1a' if mean_c < 0 else '#b2182b'
                    ax.text(2, 5, f'$\Delta$={mean_c:+.3f}', fontsize=8, color=color,
                           fontweight='bold', bbox=dict(boxstyle='round,pad=0.1',
                           facecolor='white', alpha=0.8))
                    ax.text(2, 58, f'Imp:{imp_pct:.0f}% Deg:{deg_pct:.0f}%', fontsize=7,
                           color='#333', bbox=dict(boxstyle='round,pad=0.1',
                           facecolor='white', alpha=0.7))
                ax.set_xticks([]); ax.set_yticks([])

    # Colorbars
    cax1 = fig.add_subplot(gs[0, 5])
    cbar1 = fig.colorbar(im_sev, cax=cax1, ticks=[0, 0.5, 1.0, 1.5, 2.0])
    cbar1.ax.set_yticklabels(['0\nHealthy', '0.5', '1.0\nSlight', '1.5', '2.0\nModerate'], fontsize=8)

    cax2 = fig.add_subplot(gs[1, 5])
    cbar2 = fig.colorbar(im_chg, cax=cax2)
    cbar2.ax.set_ylabel('Improvement ← → Degradation', fontsize=8)

    cax3 = fig.add_subplot(gs[3, 5])
    fig.colorbar(im_sev, cax=cax3, ticks=[0, 0.5, 1.0, 1.5, 2.0])

    cax4 = fig.add_subplot(gs[4, 5])
    fig.colorbar(im_chg, cax=cax4)

    fig.suptitle('Desertification Severity Evolution: Representative Cases',
                fontsize=15, fontweight='bold', y=0.98)

    plt.savefig(FIGURES / "Fig3_v3_two_cases.png")
    plt.close()
    print("Saved: Fig3_v3_two_cases.png")

    # ============ 单独做Case C (test 1543) ============
    # 这个patch空间异质性最强,单独做一张更精细的图

    # ============ 综合大图: 3 cases 紧凑排列 ============
    fig2 = plt.figure(figsize=(18, 14))
    gs2 = GridSpec(3, 6, figure=fig2, hspace=0.25, wspace=0.06,
                   width_ratios=[1, 1, 1, 1, 1, 0.07])

    all_cases = [
        ('train', 2716, '(a) Improvement case (Early period)'),
        ('train', 784,  '(b) Degradation case (Early period)'),
        ('test',  1543, '(c) Heterogeneous change (Recent period)'),
    ]

    for row, (split, pidx, title) in enumerate(all_cases):
        data = train_data if split == 'train' else test_data
        p = data[pidx]

        for t in range(5):
            ax = fig2.add_subplot(gs2[row, t])

            nd = denorm(p[t, 0], 'ndvi')
            al = denorm(p[t, 1], 'albedo')
            tg = denorm(p[t, 3], 'tgsi')
            sev = severity(nd, al, tg)

            if t == 0:
                sev_base = sev.copy()

            # 如果不是首年，叠加change箭头
            im = ax.imshow(sev, cmap=sev_cmap, vmin=0, vmax=2.2, interpolation='bilinear')
            ax.set_xticks([]); ax.set_yticks([])

            if row == 0:
                ax.set_title(year_labels[t], fontsize=12, fontweight='bold')
            if t == 0:
                ax.set_ylabel(title, fontsize=9, fontweight='bold', labelpad=5)

            # 数值标注
            mean_s = sev.mean()
            mean_ndvi = nd.mean()

            if t == 0:
                info = f'Sev={mean_s:.2f}\nNDVI={mean_ndvi:.3f}'
                ax.text(2, 4, info, fontsize=7, color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.55),
                       verticalalignment='top')
            else:
                delta_s = mean_s - sev_base.mean()
                delta_n = mean_ndvi - denorm(p[0, 0], 'ndvi').mean()
                color_s = '#1a6e1a' if delta_s < 0 else '#b2182b'
                color_n = '#1a6e1a' if delta_n > 0 else '#b2182b'

                ax.text(2, 4, f'Sev={mean_s:.2f} ({delta_s:+.2f})\nNDVI={mean_ndvi:.3f} ({delta_n:+.3f})',
                       fontsize=7, color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.55),
                       verticalalignment='top')

                # 变化方向箭头
                if abs(delta_s) > 0.05:
                    arrow = '▲' if delta_s > 0 else '▼'
                    ax.text(58, 58, arrow, fontsize=14, color=color_s, fontweight='bold',
                           ha='right', va='bottom')

    cax_f = fig2.add_axes([0.89, 0.12, 0.015, 0.76])
    cbar_f = fig2.colorbar(im, cax=cax_f, ticks=[0, 0.5, 1.0, 1.5, 2.0])
    cbar_f.ax.set_yticklabels(['0 (Healthy)', '0.5', '1.0 (Slight)', '1.5', '2.0 (Moderate)'],
                               fontsize=9)
    cbar_f.set_label('Desertification Severity Score', fontsize=11)

    fig2.suptitle('Temporal Evolution of Desertification Severity (5-year Window)',
                  fontsize=14, fontweight='bold', y=0.98)

    plt.savefig(FIGURES / "Fig3_final.png")
    plt.close()
    print("Saved: Fig3_final.png")


if __name__ == "__main__":
    main()
