"""
Fig: ConvLSTM prediction results visualization
- Sample predictions vs ground truth
- Scatter plots per indicator
- Method comparison bar chart
"""
import numpy as np
import json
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
    'axes.linewidth': 0.6,
    'axes.unicode_minus': False,
})

RESULTS = Path("/root/autodl-tmp/desertification/results")
FIGURES = RESULTS / "figures"
PATCHES_DIR = Path("/root/autodl-tmp/patches")

NORM = {
    "ndvi":   {"p1": 0.14176, "p99": 0.76624},
    "albedo": {"p1": 0.12414, "p99": 0.33330},
    "lst":    {"p1": 9.74952, "p99": 25.11080},
    "tgsi":   {"p1": 0.16734, "p99": 0.29967},
}

def denorm(d, ind):
    return d * (NORM[ind]['p99'] - NORM[ind]['p1']) + NORM[ind]['p1']

indicators = ['ndvi', 'albedo', 'lst', 'tgsi']
ind_labels = ['NDVI', 'Albedo', 'LST', 'TGSI']
cmaps = ['YlGn', 'YlOrBr_r', 'RdYlBu_r', 'OrRd']


def main():
    # Load data
    pred_results = json.load(open(RESULTS / "tables" / "prediction_results.json"))
    convlstm_preds = np.load(RESULTS / "convlstm_test_preds.npy")
    targets = np.load(RESULTS / "convlstm_test_targets.npy")
    linear_preds = np.load(RESULTS / "linear_test_preds.npy")

    # ============ Fig A: Method comparison bar chart ============
    fig1, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    methods = ['persistence', 'linear_extrapolation', 'convlstm']
    method_labels = ['Persistence\n(T4→T5)', 'Linear\nExtrapolation', 'ConvLSTM']
    method_colors = ['#95a5a6', '#e67e22', '#2980b9']

    metrics_to_plot = [('mae', 'MAE (normalized)', '(a) Mean Absolute Error'),
                       ('rmse', 'RMSE (normalized)', '(b) Root Mean Squared Error'),
                       ('r2', 'R²', '(c) Coefficient of Determination')]

    for ax, (metric, ylabel, title) in zip(axes, metrics_to_plot):
        x = np.arange(len(indicators))
        width = 0.25

        for mi, (method, mlabel, mcolor) in enumerate(zip(methods, method_labels, method_colors)):
            vals = [pred_results[method][ind][metric] for ind in indicators]
            bars = ax.bar(x + mi * width - width, vals, width, label=mlabel,
                         color=mcolor, alpha=0.85, edgecolor='white', linewidth=0.5)
            for bar, v in zip(bars, vals):
                va = 'bottom'
                offset = 0.002
                if metric == 'r2':
                    va = 'top'
                    offset = -0.015
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                       f'{v:.3f}', ha='center', va=va, fontsize=6.5, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(ind_labels, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        if metric == 'r2':
            ax.set_ylim(0.45, 1.02)
            ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.legend(fontsize=7.5, loc='upper right' if metric != 'r2' else 'lower right')
        ax.grid(axis='y', alpha=0.2)

    plt.suptitle('Prediction Performance: ConvLSTM vs Baselines', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "Fig_prediction_comparison.png", facecolor='white')
    plt.close()
    print("Saved: Fig_prediction_comparison.png")

    # ============ Fig B: Sample spatial predictions ============
    # Show 3 patches × 4 rows: Ground Truth | ConvLSTM | Linear | Error
    sample_indices = [0, 25, 50]
    sample_labels = ['Sample A', 'Sample B', 'Sample C']

    fig2 = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 5, figure=fig2, hspace=0.2, wspace=0.08,
                  width_ratios=[1, 1, 1, 1, 0.05])

    for row, (sidx, slabel) in enumerate(zip(sample_indices, sample_labels)):
        gt = targets[sidx]  # (4, 64, 64) normalized
        cl_pred = convlstm_preds[sidx]
        ln_pred = linear_preds[sidx]

        # Show NDVI channel (most intuitive)
        c = 0  # NDVI
        gt_phys = denorm(gt[c], 'ndvi')
        cl_phys = denorm(cl_pred[c], 'ndvi')
        ln_phys = denorm(ln_pred[c], 'ndvi')

        vmin = min(gt_phys.min(), cl_phys.min(), ln_phys.min()) * 0.95
        vmax = max(gt_phys.max(), cl_phys.max(), ln_phys.max()) * 1.05

        # GT
        ax = fig2.add_subplot(gs[row, 0])
        ax.imshow(gt_phys, cmap='YlGn', vmin=vmin, vmax=vmax, interpolation='bilinear')
        if row == 0: ax.set_title('Ground Truth\n(Year 5 NDVI)', fontsize=10, fontweight='bold')
        ax.set_ylabel(slabel, fontsize=10, fontweight='bold')
        ax.text(0.04, 0.96, f'Mean={gt_phys.mean():.3f}', transform=ax.transAxes, fontsize=8,
               va='top', color='white', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='black', alpha=0.5, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])

        # ConvLSTM
        ax = fig2.add_subplot(gs[row, 1])
        ax.imshow(cl_phys, cmap='YlGn', vmin=vmin, vmax=vmax, interpolation='bilinear')
        if row == 0: ax.set_title('ConvLSTM\nPrediction', fontsize=10, fontweight='bold')
        mae_cl = np.abs(gt_phys - cl_phys).mean()
        ax.text(0.04, 0.96, f'MAE={mae_cl:.4f}', transform=ax.transAxes, fontsize=8,
               va='top', color='white', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='#2980b9', alpha=0.7, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])

        # Linear
        ax = fig2.add_subplot(gs[row, 2])
        ax.imshow(ln_phys, cmap='YlGn', vmin=vmin, vmax=vmax, interpolation='bilinear')
        if row == 0: ax.set_title('Linear\nExtrapolation', fontsize=10, fontweight='bold')
        mae_ln = np.abs(gt_phys - ln_phys).mean()
        ax.text(0.04, 0.96, f'MAE={mae_ln:.4f}', transform=ax.transAxes, fontsize=8,
               va='top', color='white', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.12', facecolor='#e67e22', alpha=0.7, linewidth=0))
        ax.set_xticks([]); ax.set_yticks([])

        # Error map (ConvLSTM)
        ax = fig2.add_subplot(gs[row, 3])
        error = cl_phys - gt_phys
        emax = max(0.05, np.percentile(np.abs(error), 98))
        div_colors = ['#2166ac', '#92c5de', '#f7f7f7', '#f4a582', '#b2182b']
        div_cmap = mcolors.LinearSegmentedColormap.from_list('div', div_colors, N=256)
        im_err = ax.imshow(error, cmap=div_cmap, vmin=-emax, vmax=emax, interpolation='bilinear')
        if row == 0: ax.set_title('ConvLSTM Error\n(Pred - GT)', fontsize=10, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])

    # Colorbar for error
    cax = fig2.add_subplot(gs[:, 4])
    fig2.colorbar(im_err, cax=cax, label='NDVI Error')

    fig2.suptitle('Spatiotemporal Prediction: NDVI (Year 5) Comparison',
                  fontsize=13, fontweight='bold', y=0.995)
    plt.savefig(FIGURES / "Fig_prediction_spatial.png", facecolor='white')
    plt.close()
    print("Saved: Fig_prediction_spatial.png")

    # ============ Fig C: Scatter plots ============
    fig3, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, (ind, label) in zip(axes, zip(indicators, ind_labels)):
        c = indicators.index(ind)
        true_vals = targets[:, c].ravel()[::10]  # subsample for speed
        pred_vals = convlstm_preds[:, c].ravel()[::10]

        ax.scatter(true_vals, pred_vals, s=0.3, alpha=0.15, color='#2980b9', rasterized=True)
        ax.plot([0, 1], [0, 1], 'r--', linewidth=1, alpha=0.7)

        r2 = pred_results['convlstm'][ind]['r2']
        rmse = pred_results['convlstm'][ind]['rmse']
        ax.text(0.05, 0.92, f'R²={r2:.3f}\nRMSE={rmse:.4f}',
               transform=ax.transAxes, fontsize=9, va='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_xlabel(f'True {label}', fontsize=10)
        ax.set_ylabel(f'Predicted {label}', fontsize=10)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.grid(alpha=0.2)

    plt.suptitle('ConvLSTM Prediction: True vs Predicted (Normalized Values)',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "Fig_prediction_scatter.png", facecolor='white')
    plt.close()
    print("Saved: Fig_prediction_scatter.png")


if __name__ == "__main__":
    main()
