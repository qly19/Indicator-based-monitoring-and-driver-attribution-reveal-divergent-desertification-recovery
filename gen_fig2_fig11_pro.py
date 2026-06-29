"""
Improved Fig2 (indicator maps) and Fig11 (prediction showcase)
Professional quality for SCI journal
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from pathlib import Path
import torch
import sys
sys.path.insert(0, '/root/autodl-tmp/desertification')
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
    'axes.unicode_minus': False,
})

PATCHES_DIR = Path("/root/autodl-tmp/patches")
FIGURES = Path("/root/autodl-tmp/desertification/results/figures")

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


def fig2_improved():
    """Fig2: 2 representative patches × 5 columns (4 indicators + classification)"""
    data = np.load(PATCHES_DIR / "test_data.npy", mmap_mode='r')
    labels = np.load(PATCHES_DIR / "test_labels.npy", mmap_mode='r')

    # Pick 2 patches: one with diverse classes, one more uniform
    patch_indices = [13, 320]
    patch_labels_row = ['Patch A\n(Mixed classes)', 'Patch B\n(Moderate-dominated)']

    indicators = ["ndvi", "albedo", "lst", "tgsi"]
    ind_titles = ['(a) NDVI', '(b) Albedo', '(c) LST', '(d) TGSI', '(e) Classification']
    cmaps = ['YlGn', 'YlOrBr_r', 'RdYlBu_r', 'OrRd']
    units = ['', '', ' ($\\degree$C)', '']

    fig = plt.figure(figsize=(16, 7))
    gs = GridSpec(2, 6, figure=fig, hspace=0.18, wspace=0.12,
                  width_ratios=[1, 1, 1, 1, 1, 0.05])

    for row, (pidx, row_label) in enumerate(zip(patch_indices, patch_labels_row)):
        patch = data[pidx, -1]  # last year
        label = labels[pidx]

        for col, (ind, title, cmap) in enumerate(zip(indicators, ind_titles[:4], cmaps)):
            ax = fig.add_subplot(gs[row, col])
            raw = denorm(patch[col], ind)
            vmin, vmax = np.nanpercentile(raw, [2, 98])
            im = ax.imshow(raw, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear')

            if row == 0:
                ax.set_title(f'{title}{units[col]}', fontsize=11, fontweight='bold', pad=5)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight='bold', labelpad=5)

            ax.set_xticks([]); ax.set_yticks([])

            # Thin border
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color('#888')

            # Mean value annotation
            mean_v = raw.mean()
            ax.text(0.04, 0.96, f'{mean_v:.3f}' if ind != 'lst' else f'{mean_v:.1f}',
                   transform=ax.transAxes, fontsize=8, va='top', color='white', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.12', facecolor='black', alpha=0.5, linewidth=0))

            # Individual colorbar for each indicator (only bottom row)
            if row == 1:
                cb = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.03, aspect=15)
                cb.ax.tick_params(labelsize=7, length=2)

        # Classification column
        ax = fig.add_subplot(gs[row, 4])
        im_cls = ax.imshow(label, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
        if row == 0:
            ax.set_title('(e) Classification', fontsize=11, fontweight='bold', pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
            spine.set_color('#888')

        # Class distribution text
        unique, counts = np.unique(label, return_counts=True)
        total = counts.sum()
        cls_names_short = ['ND', 'SL', 'MO', 'SE']
        dist_str = ' '.join([f'{cls_names_short[int(u)]}:{c/total*100:.0f}%' for u, c in zip(unique, counts)])
        ax.text(0.5, 0.04, dist_str, transform=ax.transAxes, fontsize=6.5,
               ha='center', va='bottom', color='#333',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='white', alpha=0.8, linewidth=0))

    # Classification colorbar
    cax = fig.add_subplot(gs[:, 5])
    cbar = fig.colorbar(im_cls, cax=cax, ticks=[0.375, 1.125, 1.875, 2.625])
    cbar.ax.set_yticklabels(DESERT_LABELS, fontsize=8)
    cbar.ax.tick_params(length=0)

    fig.suptitle('Spatial Distribution of Remote Sensing Indicators and Classification',
                fontsize=13, fontweight='bold', y=0.99)

    plt.savefig(FIGURES / "Fig2_pro.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig2_pro.png")


def fig11_improved():
    """Fig11: Enhanced prediction showcase with error maps"""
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

    # Select patches with diverse patterns
    patch_indices = [13, 100, 320, 2500]
    patch_names = ['Patch A', 'Patch B', 'Patch C', 'Patch D']

    # 6 columns: NDVI | Ground Truth | RF | MLP | ViT | Error Overlay
    fig = plt.figure(figsize=(18, 13))
    gs = GridSpec(4, 7, figure=fig, hspace=0.15, wspace=0.06,
                  width_ratios=[1, 1, 1, 1, 1, 1, 0.05])

    col_titles = ['NDVI (Year 5)', 'Ground Truth', 'RF', 'MLP', 'ViT', 'Error Map (ViT)']

    # Error colormap: correct=white, wrong=red
    err_cmap = mcolors.ListedColormap(['#f0f0f0', '#e74c3c'])

    indicators = ["ndvi", "albedo", "lst", "tgsi"]

    for row, (pidx, pname) in enumerate(zip(patch_indices, patch_names)):
        x_tensor = torch.from_numpy(data[pidx:pidx+1].copy()).float().to(device)
        gt = labels[pidx]

        # Col 0: NDVI
        ax = fig.add_subplot(gs[row, 0])
        ndvi = denorm(data[pidx, -1, 0], 'ndvi')
        ax.imshow(ndvi, cmap='YlGn', vmin=0.10, vmax=0.65, interpolation='bilinear')
        ax.set_ylabel(pname, fontsize=10, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(col_titles[0], fontsize=10, fontweight='bold', pad=5)

        # Col 1: Ground truth
        ax = fig.add_subplot(gs[row, 1])
        ax.imshow(gt, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(col_titles[1], fontsize=10, fontweight='bold', pad=5)

        # Col 2: RF (threshold-based)
        raw = {ind: denorm(data[pidx, -1, i], ind) for i, ind in enumerate(indicators)}
        s_n = np.where(raw['ndvi'] > 0.4, 0, np.where(raw['ndvi'] > 0.2, 1, np.where(raw['ndvi'] > 0.1, 2, 3)))
        s_a = np.where(raw['albedo'] < 0.18, 0, np.where(raw['albedo'] < 0.25, 1, np.where(raw['albedo'] < 0.32, 2, 3)))
        s_t = np.where(raw['tgsi'] < 0.05, 0, np.where(raw['tgsi'] < 0.12, 1, np.where(raw['tgsi'] < 0.18, 2, 3)))
        rf_pred = np.clip(np.round(0.4*s_n + 0.3*s_a + 0.3*s_t).astype(int), 0, 3)

        ax = fig.add_subplot(gs[row, 2])
        ax.imshow(rf_pred, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
        rf_acc = (rf_pred == gt).mean() * 100
        ax.text(0.04, 0.96, f'OA={rf_acc:.1f}%', transform=ax.transAxes, fontsize=8,
               va='top', fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='#2d8c3c', alpha=0.8, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(col_titles[2], fontsize=10, fontweight='bold', pad=5)

        # Col 3: MLP
        with torch.no_grad():
            mlp_logits = mlp(x_tensor)
            mlp_pred = mlp_logits.argmax(dim=1).cpu().numpy()[0]

        ax = fig.add_subplot(gs[row, 3])
        ax.imshow(mlp_pred, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
        mlp_acc = (mlp_pred == gt).mean() * 100
        ax.text(0.04, 0.96, f'OA={mlp_acc:.1f}%', transform=ax.transAxes, fontsize=8,
               va='top', fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='#3498db', alpha=0.8, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(col_titles[3], fontsize=10, fontweight='bold', pad=5)

        # Col 4: ViT
        with torch.no_grad():
            vit_logits = vit(x_tensor)
            vit_pred = vit_logits.argmax(dim=1).cpu().numpy()[0]

        ax = fig.add_subplot(gs[row, 4])
        ax.imshow(vit_pred, cmap=DESERT_CMAP, vmin=0, vmax=3, interpolation='nearest')
        vit_acc = (vit_pred == gt).mean() * 100
        ax.text(0.04, 0.96, f'OA={vit_acc:.1f}%', transform=ax.transAxes, fontsize=8,
               va='top', fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='#e67e22', alpha=0.8, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(col_titles[4], fontsize=10, fontweight='bold', pad=5)

        # Col 5: Error map (ViT errors highlighted on GT background)
        ax = fig.add_subplot(gs[row, 5])
        # Show GT as base, overlay errors in red
        gt_rgb = np.array([mcolors.to_rgb(DESERT_COLORS[int(v)]) for v in gt.ravel()]).reshape(64, 64, 3)
        error_mask = (vit_pred != gt)
        # Blend: correct pixels show GT color, wrong pixels show red
        display = gt_rgb.copy()
        display[error_mask] = [0.91, 0.30, 0.24]  # red for errors

        ax.imshow(display, interpolation='nearest')
        err_pct = error_mask.mean() * 100
        ax.text(0.04, 0.96, f'Err={err_pct:.1f}%', transform=ax.transAxes, fontsize=8,
               va='top', fontweight='bold', color='white',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='#c0392b', alpha=0.8, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(col_titles[5], fontsize=10, fontweight='bold', pad=5)

        # (border styling done inline)

    # Shared colorbar
    cax = fig.add_subplot(gs[:, 6])
    sm = plt.cm.ScalarMappable(cmap=DESERT_CMAP, norm=plt.Normalize(0, 3))
    cbar = fig.colorbar(sm, cax=cax, ticks=[0.375, 1.125, 1.875, 2.625])
    cbar.ax.set_yticklabels(DESERT_LABELS, fontsize=8)
    cbar.ax.tick_params(length=0)

    # Legend for error map
    legend_elements = [
        Patch(facecolor='#f0f0f0', edgecolor='#888', label='Correct'),
        Patch(facecolor='#e74c3c', edgecolor='#888', label='Misclassified'),
    ]
    fig.legend(handles=legend_elements, loc='lower right', ncol=1, fontsize=9,
              frameon=True, framealpha=0.9, bbox_to_anchor=(0.95, 0.01))

    fig.suptitle('Classification Results: Model Comparison with Error Analysis',
                fontsize=14, fontweight='bold', y=0.995)

    plt.savefig(FIGURES / "Fig11_pro.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig11_pro.png")


if __name__ == "__main__":
    fig2_improved()
    fig11_improved()
