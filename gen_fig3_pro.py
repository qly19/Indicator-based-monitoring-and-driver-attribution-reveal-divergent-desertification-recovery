"""
Fig3 专业版: 3个代表性patch的时空演变
- 上排: Severity maps (紧凑色阶)
- 下排: Change maps (diverging, 放大差异)
- 每个case一个大面板, 共3个面板
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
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

# Severity colormap: deep green → yellow-green → yellow → orange → red → dark red
sev_colors = ['#006837', '#1a9850', '#66bd63', '#a6d96a', '#d9ef8b',
              '#fee08b', '#fdae61', '#f46d43', '#d73027', '#a50026']
sev_cmap = mcolors.LinearSegmentedColormap.from_list('sev', sev_colors, N=256)

# Diverging colormap for change: blue (improvement) → white → red (degradation)
div_colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0',
              '#f7f7f7',
              '#fddbc7', '#f4a582', '#d6604d', '#b2182b']
div_cmap = mcolors.LinearSegmentedColormap.from_list('div', div_colors, N=256)


def get_patch_data(train_data, test_data, split, pidx):
    data = train_data if split == 'train' else test_data
    p = data[pidx]
    sev_maps = []
    for t in range(5):
        nd = denorm(p[t, 0], 'ndvi')
        al = denorm(p[t, 1], 'albedo')
        tg = denorm(p[t, 3], 'tgsi')
        sev_maps.append(severity(nd, al, tg))
    return sev_maps


def main():
    train_data = np.load(PATCHES_DIR / "train_data.npy", mmap_mode='r')
    test_data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')

    cases = [
        ('train', 2716, '(a) Improvement case'),
        ('train', 784,  '(b) Degradation case'),
        ('test',  1543, '(c) Heterogeneous change'),
    ]

    year_labels = ['Year 1', 'Year 2', 'Year 3', 'Year 4', 'Year 5']

    # Collect all severity data to determine adaptive color ranges
    all_sevs = []
    case_data = []
    for split, pidx, title in cases:
        sev_maps = get_patch_data(train_data, test_data, split, pidx)
        case_data.append(sev_maps)
        for s in sev_maps:
            all_sevs.append(s)

    # Use tighter color range based on actual data
    all_vals = np.concatenate([s.ravel() for s in all_sevs])
    sev_vmin = max(0, np.percentile(all_vals, 2) - 0.05)
    sev_vmax = np.percentile(all_vals, 98) + 0.05
    print(f"Severity range: {sev_vmin:.2f} - {sev_vmax:.2f}")

    # ============ Main figure ============
    fig = plt.figure(figsize=(16, 15.5))

    # Outer grid: 3 case panels stacked vertically
    outer_gs = GridSpec(3, 1, figure=fig, hspace=0.22,
                        height_ratios=[1, 1, 1])

    for case_idx, (sev_maps, (split, pidx, title)) in enumerate(zip(case_data, cases)):
        change_maps = [sev_maps[t] - sev_maps[0] for t in range(5)]

        # Per-case adaptive change range
        all_changes = np.concatenate([c.ravel() for c in change_maps[1:]])
        chg_absmax = max(0.08, np.percentile(np.abs(all_changes), 98) * 1.1)
        chg_absmax = round(chg_absmax, 2)

        # Inner grid: 2 rows (severity + change) × 6 cols (5 years + colorbar)
        inner_gs = GridSpecFromSubplotSpec(
            2, 6, subplot_spec=outer_gs[case_idx],
            hspace=0.08, wspace=0.05,
            width_ratios=[1, 1, 1, 1, 1, 0.06],
            height_ratios=[1, 1]
        )

        # ---- Severity row ----
        for t in range(5):
            ax = fig.add_subplot(inner_gs[0, t])
            im_sev = ax.imshow(sev_maps[t], cmap=sev_cmap, vmin=sev_vmin, vmax=sev_vmax,
                               interpolation='bilinear')
            ax.set_xticks([]); ax.set_yticks([])

            # Thin border
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color('#666')

            if case_idx == 0:
                ax.set_title(year_labels[t], fontsize=11, fontweight='bold', pad=6)

            if t == 0:
                ax.set_ylabel(f'{title}\nSeverity', fontsize=9, fontweight='bold',
                             labelpad=4, linespacing=1.4)

            # Mean severity annotation
            mean_s = sev_maps[t].mean()
            ax.text(0.04, 0.96, f'{mean_s:.2f}', transform=ax.transAxes,
                   fontsize=9, color='white', fontweight='bold', va='top',
                   bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.55, linewidth=0))

        # Severity colorbar
        cax_s = fig.add_subplot(inner_gs[0, 5])
        cbar_s = fig.colorbar(im_sev, cax=cax_s)
        cbar_s.ax.tick_params(labelsize=7, length=2)
        if case_idx == 0:
            cbar_s.set_label('Severity', fontsize=8, labelpad=2)

        # ---- Change row ----
        for t in range(5):
            ax = fig.add_subplot(inner_gs[1, t])

            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color('#666')

            if t == 0:
                # Baseline - show as gray with text
                ax.imshow(np.full_like(change_maps[0], 0), cmap='gray',
                         vmin=-1, vmax=1)
                ax.text(0.5, 0.5, 'Baseline\n(Year 1)', ha='center', va='center',
                       fontsize=10, color='#555', fontstyle='italic', fontweight='bold',
                       transform=ax.transAxes)
                ax.set_ylabel('Change\nvs Year 1', fontsize=9, fontweight='bold',
                             labelpad=4, linespacing=1.4)
            else:
                im_chg = ax.imshow(change_maps[t], cmap=div_cmap,
                                   vmin=-chg_absmax, vmax=chg_absmax,
                                   interpolation='bilinear')

                mean_c = change_maps[t].mean()
                imp_pct = (change_maps[t] < -0.05).mean() * 100
                deg_pct = (change_maps[t] > 0.05).mean() * 100

                # Mean change label
                color = '#1a6e1a' if mean_c < -0.01 else ('#b2182b' if mean_c > 0.01 else '#333')
                ax.text(0.04, 0.96, f'{mean_c:+.3f}', transform=ax.transAxes,
                       fontsize=9, color=color, fontweight='bold', va='top',
                       bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                                alpha=0.85, linewidth=0))

                # Improvement/degradation percentage
                ax.text(0.04, 0.04, f'Imp {imp_pct:.0f}%  Deg {deg_pct:.0f}%',
                       transform=ax.transAxes, fontsize=6.5, color='#333', va='bottom',
                       bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                                alpha=0.7, linewidth=0))

            ax.set_xticks([]); ax.set_yticks([])

        # Change colorbar
        if 'im_chg' in dir():
            cax_c = fig.add_subplot(inner_gs[1, 5])
            cbar_c = fig.colorbar(im_chg, cax=cax_c)
            cbar_c.ax.tick_params(labelsize=7, length=2)
            if case_idx == 0:
                cbar_c.ax.set_ylabel('Impr. ← 0 → Degr.', fontsize=7, labelpad=2)

    fig.suptitle('Temporal Evolution of Desertification Severity',
                fontsize=14, fontweight='bold', y=0.995)

    plt.savefig(FIGURES / "Fig3_pro.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig3_pro.png")

    # ============ Fig3 alternative: Year1 vs Year5 comparison (compact) ============
    fig2, axes = plt.subplots(3, 4, figsize=(14, 10.5),
                               gridspec_kw={'width_ratios': [1, 1, 1, 0.06],
                                           'hspace': 0.25, 'wspace': 0.08})

    case_titles = ['(a) Improvement', '(b) Degradation', '(c) Heterogeneous']

    for row, (sev_maps, (split, pidx, ttl)) in enumerate(zip(case_data, cases)):
        change = sev_maps[4] - sev_maps[0]
        per_case_absmax = max(0.08, np.percentile(np.abs(change.ravel()), 98) * 1.1)

        # Year 1
        ax = axes[row, 0]
        im1 = ax.imshow(sev_maps[0], cmap=sev_cmap, vmin=sev_vmin, vmax=sev_vmax,
                        interpolation='bilinear')
        ax.set_title('Year 1' if row == 0 else '', fontsize=11, fontweight='bold')
        ax.set_ylabel(case_titles[row], fontsize=10, fontweight='bold')
        ax.text(0.04, 0.96, f'Mean={sev_maps[0].mean():.2f}', transform=ax.transAxes,
               fontsize=8, va='top', color='white', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.55, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])

        # Year 5
        ax = axes[row, 1]
        ax.imshow(sev_maps[4], cmap=sev_cmap, vmin=sev_vmin, vmax=sev_vmax,
                 interpolation='bilinear')
        ax.set_title('Year 5' if row == 0 else '', fontsize=11, fontweight='bold')
        ax.text(0.04, 0.96, f'Mean={sev_maps[4].mean():.2f}', transform=ax.transAxes,
               fontsize=8, va='top', color='white', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.55, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])

        # Change map
        ax = axes[row, 2]
        im_c = ax.imshow(change, cmap=div_cmap, vmin=-per_case_absmax, vmax=per_case_absmax,
                        interpolation='bilinear')
        ax.set_title('Change (Y5 - Y1)' if row == 0 else '', fontsize=11, fontweight='bold')
        mean_c = change.mean()
        color = '#1a6e1a' if mean_c < -0.01 else ('#b2182b' if mean_c > 0.01 else '#333')
        ax.text(0.04, 0.96, f'Mean={mean_c:+.3f}', transform=ax.transAxes,
               fontsize=8, va='top', color=color, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.85, linewidth=0))
        imp_pct = (change < -0.05).mean() * 100
        deg_pct = (change > 0.05).mean() * 100
        ax.text(0.04, 0.04, f'Improved: {imp_pct:.1f}%\nDegraded: {deg_pct:.1f}%',
               transform=ax.transAxes, fontsize=7, va='bottom', color='#333',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='white', alpha=0.7, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])

        # Colorbar for change
        cbar_ax = axes[row, 3]
        if row == 0:
            cb1 = fig2.colorbar(im1, ax=cbar_ax, fraction=1.0, pad=0)
            cbar_ax.set_visible(False)
        elif row == 1:
            cbar_ax.set_visible(False)
        else:
            cb_c = fig2.colorbar(im_c, ax=cbar_ax, fraction=1.0, pad=0)
            cbar_ax.set_visible(False)

    # Manual colorbars
    # Severity colorbar (left side)
    cax_sev = fig2.add_axes([0.125, 0.02, 0.35, 0.015])
    cb_sev = fig2.colorbar(im1, cax=cax_sev, orientation='horizontal')
    cb_sev.set_label('Desertification Severity Score', fontsize=9)
    cb_sev.ax.tick_params(labelsize=8)

    # Change colorbar (right side)
    cax_chg = fig2.add_axes([0.55, 0.02, 0.35, 0.015])
    cb_chg = fig2.colorbar(im_c, cax=cax_chg, orientation='horizontal')
    cb_chg.set_label('Severity Change (Improvement ← 0 → Degradation)', fontsize=9)
    cb_chg.ax.tick_params(labelsize=8)

    fig2.suptitle('Desertification Severity: Year 1 vs Year 5 Comparison',
                  fontsize=13, fontweight='bold', y=0.98)

    plt.savefig(FIGURES / "Fig3_comparison.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig3_comparison.png")


if __name__ == "__main__":
    main()
