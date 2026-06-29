"""Multi-step prediction comparison figure + spatial CV figure."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
})

RESULTS = Path("/root/autodl-tmp/desertification/results")
FIGURES = RESULTS / "figures"


def fig_multistep():
    data = json.load(open(RESULTS / "tables" / "multistep_prediction.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    steps = [1, 2, 3]
    indicators = ['ndvi', 'albedo', 'lst', 'tgsi']
    ind_labels = ['NDVI', 'Albedo', 'LST', 'TGSI']

    # (a) R² by method and step
    convlstm_r2 = [data[f'{s}_step']['overall']['r2'] for s in steps]
    persist_r2 = [data[f'persist_{s}step']['overall']['r2'] for s in steps]

    ax1.plot(steps, convlstm_r2, 'o-', color='#2980b9', linewidth=2.5, markersize=8,
            label='ConvLSTM', zorder=5)
    ax1.plot(steps, persist_r2, 's--', color='#95a5a6', linewidth=2, markersize=7,
            label='Persistence', zorder=4)

    # Per-indicator lines (ConvLSTM only, lighter)
    colors_ind = {'ndvi': '#27ae60', 'albedo': '#f39c12', 'lst': '#e74c3c', 'tgsi': '#8b572a'}
    for ind, label in zip(indicators, ind_labels):
        vals = [data[f'{s}_step'][ind]['r2'] for s in steps]
        ax1.plot(steps, vals, ':', color=colors_ind[ind], linewidth=1.2, alpha=0.6,
                label=f'ConvLSTM-{label}', marker='.', markersize=5)

    ax1.set_xlabel('Prediction Horizon (years ahead)', fontsize=11)
    ax1.set_ylabel('R²', fontsize=11)
    ax1.set_xticks(steps)
    ax1.set_xticklabels(['1 year', '2 years', '3 years'])
    ax1.set_ylim(0.45, 1.0)
    ax1.legend(fontsize=8, ncol=2, loc='lower left')
    ax1.set_title('(a) Prediction accuracy vs horizon', fontsize=12, fontweight='bold')
    ax1.grid(alpha=0.2)

    # Annotate R² values
    for s, r in zip(steps, convlstm_r2):
        ax1.annotate(f'{r:.3f}', (s, r), textcoords='offset points', xytext=(8, 5),
                    fontsize=8, color='#2980b9', fontweight='bold')
    for s, r in zip(steps, persist_r2):
        ax1.annotate(f'{r:.3f}', (s, r), textcoords='offset points', xytext=(8, -12),
                    fontsize=8, color='#95a5a6')

    # (b) Per-indicator MAE comparison at 1-step
    pred_data = json.load(open(RESULTS / "tables" / "prediction_results.json"))
    x = np.arange(len(indicators))
    width = 0.25

    methods = [('persistence', 'Persistence', '#95a5a6'),
               ('linear_extrapolation', 'Linear Extrap.', '#e67e22'),
               ('convlstm', 'ConvLSTM', '#2980b9')]

    for mi, (method, mlabel, mcolor) in enumerate(methods):
        vals = [pred_data[method][ind]['r2'] for ind in indicators]
        bars = ax2.bar(x + mi*width - width, vals, width, label=mlabel,
                      color=mcolor, alpha=0.85, edgecolor='white')
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{v:.3f}', ha='center', fontsize=7, fontweight='bold')

    ax2.set_xticks(x)
    ax2.set_xticklabels(ind_labels, fontsize=10)
    ax2.set_ylabel('R²', fontsize=11)
    ax2.set_ylim(0.45, 1.05)
    ax2.axhline(y=0.9, color='gray', linestyle='--', alpha=0.3)
    ax2.legend(fontsize=9)
    ax2.set_title('(b) Per-indicator R² (1-step prediction)', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.2)

    plt.suptitle('Spatiotemporal Prediction Performance Analysis', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "Fig_multistep_prediction.png", facecolor='white')
    plt.close()
    print("Saved: Fig_multistep_prediction.png")


def fig_spatial_cv():
    data = json.load(open(RESULTS / "tables" / "spatial_cv_results.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # (a) Spatial CV folds
    folds = data['spatial_cv']['folds']
    fold_nums = [f['fold'] for f in folds]
    oas = [f['oa'] * 100 for f in folds]
    kappas = [f['kappa'] for f in folds]

    x = np.arange(len(fold_nums))
    ax1.bar(x - 0.15, oas, 0.3, color='#2980b9', alpha=0.85, label='OA (%)')
    ax1_twin = ax1.twinx()
    ax1_twin.bar(x + 0.15, kappas, 0.3, color='#27ae60', alpha=0.85, label='Kappa')

    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Fold {i}' for i in fold_nums])
    ax1.set_ylabel('OA (%)', fontsize=10, color='#2980b9')
    ax1.set_ylim(99.5, 100.05)
    ax1_twin.set_ylabel('Kappa', fontsize=10, color='#27ae60')
    ax1_twin.set_ylim(0.995, 1.002)

    # Mean line
    mean_oa = data['spatial_cv']['mean_oa'] * 100
    ax1.axhline(y=mean_oa, color='#2980b9', linestyle='--', alpha=0.5)
    ax1.text(4.3, mean_oa, f'Mean={mean_oa:.2f}%', fontsize=8, color='#2980b9', va='bottom')

    ax1.set_title('(a) 5-fold spatial cross-validation (RF)', fontsize=11, fontweight='bold')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    # (b) Cross-period generalization
    cp = data['cross_period']
    scenarios = ['Same period\n(baseline)', 'Early→Recent', 'Recent→Early']
    oa_vals = [cp['same_period_baseline']['oa'] * 100,
               cp['early_to_recent']['oa'] * 100,
               cp['recent_to_early']['oa'] * 100]
    kappa_vals = [cp['same_period_baseline']['kappa'],
                  cp['early_to_recent']['kappa'],
                  cp['recent_to_early']['kappa']]

    colors = ['#27ae60', '#2980b9', '#e67e22']
    bars = ax2.bar(range(3), oa_vals, color=colors, alpha=0.85, width=0.5, edgecolor='white')

    for bar, v, k in zip(bars, oa_vals, kappa_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'OA={v:.2f}%\nKappa={k:.4f}', ha='center', fontsize=8, fontweight='bold')

    ax2.set_xticks(range(3))
    ax2.set_xticklabels(scenarios, fontsize=9)
    ax2.set_ylabel('OA (%)', fontsize=10)
    ax2.set_ylim(99.5, 100.15)
    ax2.set_title('(b) Cross-period generalization (RF)', fontsize=11, fontweight='bold')
    ax2.grid(axis='y', alpha=0.2)

    # Drop annotation
    drop = oa_vals[0] - oa_vals[2]
    ax2.annotate(f'Drop: {drop:.2f}%', xy=(2, oa_vals[2]),
                xytext=(2.3, oa_vals[2] - 0.1), fontsize=9, color='#e67e22',
                arrowprops=dict(arrowstyle='->', color='#e67e22'))

    plt.suptitle('Classification Robustness: Spatial and Temporal Generalization',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES / "Fig_spatial_cv.png", facecolor='white')
    plt.close()
    print("Saved: Fig_spatial_cv.png")


if __name__ == "__main__":
    fig_multistep()
    fig_spatial_cv()
