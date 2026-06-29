"""
DGAI像素级空间分布图
基于逐像素NDVI时间序列 + 气候归因结果，生成空间DGAI地图
"""
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from scipy import stats

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
})

DATA_DIR = Path("/root/autodl-tmp/desertification/data")
RESULTS = Path("/root/autodl-tmp/desertification/results")
FIGURES = RESULTS / "figures"
YEARS = list(range(2000, 2024))

# Region-level climate attribution (from residual trend analysis)
CLIMATE_PCT = {'muus': 20.6, 'horqin': 55.3}


def compute_pixel_dgai(region):
    """Compute DGAI at pixel level using NDVI spatial data."""
    print(f"\n[{region}] Loading NDVI stack...")
    ndvi_dir = DATA_DIR / "raw" / "ndvi" / region

    # Load all years of NDVI MVC
    stack = []
    for y in YEARS:
        d = np.load(ndvi_dir / f"ndvi_{y}.npz")
        stack.append(d['ndvi_mvc'])
    ndvi_stack = np.array(stack)  # (24, H, W)
    T, H, W = ndvi_stack.shape
    print(f"  Shape: {ndvi_stack.shape}")

    # Downsample for computation speed (4x4 block mean)
    factor = 4
    H2, W2 = H // factor, W // factor
    ndvi_ds = ndvi_stack[:, :H2*factor, :W2*factor].reshape(T, H2, factor, W2, factor).mean(axis=(2,4))
    print(f"  Downsampled: {ndvi_ds.shape}")

    years = np.array(YEARS, dtype=float)

    # ---- Component 1: R_severity (recent NDVI) ----
    recent_ndvi = np.mean(ndvi_ds[-3:], axis=0)
    r_severity = np.clip(1.0 - (recent_ndvi - 0.2) / 0.5, 0, 1)

    # ---- Component 2: R_trend (NDVI slope per pixel) ----
    print(f"  Computing pixel-wise trends...")
    slopes = np.zeros((H2, W2))
    for i in range(H2):
        for j in range(W2):
            ts = ndvi_ds[:, i, j]
            if np.isnan(ts).sum() < 5:
                valid = ~np.isnan(ts)
                if valid.sum() > 5:
                    slopes[i, j] = stats.linregress(years[valid], ts[valid]).slope
    r_trend = np.clip(1.0 - (slopes + 0.005) / 0.015, 0, 1)

    # ---- Component 3: V_climate (precip CV - uniform per region) ----
    met_dir = DATA_DIR / "raw" / "meteorology" / region
    precip_series = []
    for y in YEARS:
        d = np.load(met_dir / f"climate_{y}.npz")
        precip_series.append(float(np.nanmean(d['precip'])))
    precip = np.array(precip_series)
    precip_cv = np.std(precip) / np.mean(precip)
    v_climate = np.clip((precip_cv - 0.1) / 0.2, 0, 1)
    v_climate_map = np.full((H2, W2), v_climate)

    # ---- Component 4: V_dependency (climate attribution - uniform per region) ----
    v_dependency = CLIMATE_PCT[region] / 100.0
    v_dependency_map = np.full((H2, W2), v_dependency)

    # ---- Component 5: V_reversal (recent volatility per pixel) ----
    detrended = np.zeros_like(ndvi_ds)
    for i in range(H2):
        for j in range(W2):
            ts = ndvi_ds[:, i, j]
            pred = slopes[i, j] * years + (np.nanmean(ts) - slopes[i, j] * np.nanmean(years))
            detrended[:, i, j] = ts - pred
    recent_vol = np.nanstd(detrended[-5:], axis=0)
    v_reversal = np.clip(recent_vol / 0.05, 0, 1)

    # ---- DGAI weighted sum ----
    weights = {'severity': 0.25, 'trend': 0.15, 'climate_vuln': 0.20,
               'dependency': 0.25, 'reversal': 0.15}

    dgai = (weights['severity'] * r_severity +
            weights['trend'] * r_trend +
            weights['climate_vuln'] * v_climate_map +
            weights['dependency'] * v_dependency_map +
            weights['reversal'] * v_reversal)

    # Priority classification
    priority = np.zeros_like(dgai, dtype=int)
    priority[dgai > 0.65] = 3  # Priority Restoration
    priority[(dgai > 0.45) & (dgai <= 0.65)] = 2  # Active Monitoring
    priority[(dgai > 0.25) & (dgai <= 0.45)] = 1  # Stable Management
    # 0 = Consolidation

    stats_dict = {
        'mean': float(np.nanmean(dgai)),
        'std': float(np.nanstd(dgai)),
        'min': float(np.nanmin(dgai)),
        'max': float(np.nanmax(dgai)),
        'pct_consolidation': float(np.mean(priority == 0) * 100),
        'pct_stable': float(np.mean(priority == 1) * 100),
        'pct_active': float(np.mean(priority == 2) * 100),
        'pct_priority': float(np.mean(priority == 3) * 100),
    }
    print(f"  DGAI: mean={stats_dict['mean']:.3f}, range=[{stats_dict['min']:.3f}, {stats_dict['max']:.3f}]")
    print(f"  Priority zones: Consolidation={stats_dict['pct_consolidation']:.1f}%, "
          f"Stable={stats_dict['pct_stable']:.1f}%, "
          f"Active={stats_dict['pct_active']:.1f}%, "
          f"Priority={stats_dict['pct_priority']:.1f}%")

    return {
        'dgai': dgai,
        'priority': priority,
        'components': {
            'r_severity': r_severity,
            'r_trend': r_trend,
            'v_climate': v_climate_map,
            'v_dependency': v_dependency_map,
            'v_reversal': v_reversal,
        },
        'stats': stats_dict,
    }


def main():
    print("=" * 60)
    print("DGAI Pixel-Level Spatial Distribution")
    print("=" * 60)

    all_results = {}
    spatial_data = {}
    for region in ['muus', 'horqin']:
        data = compute_pixel_dgai(region)
        spatial_data[region] = data
        all_results[region] = data['stats']

    # Save stats
    with open(RESULTS / "tables" / "dgai_spatial_stats.json", 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ---- Figure: 2 rows (regions) × 3 cols (DGAI map, priority map, components) ----
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.25)

    # Custom DGAI colormap (green → yellow → red)
    dgai_cmap = LinearSegmentedColormap.from_list('dgai',
        [(0, '#2ecc71'), (0.25, '#f1c40f'), (0.5, '#e67e22'), (0.75, '#e74c3c'), (1, '#8e44ad')])

    # Priority colormap
    priority_colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    priority_cmap = matplotlib.colors.ListedColormap(priority_colors)
    priority_labels = ['Consolidation', 'Stable Mgmt', 'Active Monitor', 'Priority Restor.']

    region_labels = {'muus': 'Mu Us Sandy Land', 'horqin': 'Horqin Sandy Land'}

    for row, region in enumerate(['muus', 'horqin']):
        data = spatial_data[region]

        # (col 0) DGAI spatial map
        ax = fig.add_subplot(gs[row, 0])
        im = ax.imshow(data['dgai'], cmap=dgai_cmap, vmin=0, vmax=0.8, aspect='auto')
        ax.set_title(f'{region_labels[region]}\nDGAI Spatial Distribution', fontsize=10, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, shrink=0.8, label='DGAI')
        # Annotate mean
        ax.text(0.02, 0.98, f"Mean={data['stats']['mean']:.3f}",
               transform=ax.transAxes, fontsize=9, va='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # (col 1) Priority zones
        ax = fig.add_subplot(gs[row, 1])
        im = ax.imshow(data['priority'], cmap=priority_cmap, vmin=-0.5, vmax=3.5, aspect='auto')
        ax.set_title(f'Governance Priority Zones', fontsize=10, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        cb = plt.colorbar(im, ax=ax, shrink=0.8, ticks=[0, 1, 2, 3])
        cb.set_ticklabels(priority_labels)
        cb.ax.tick_params(labelsize=7)
        # Annotate percentages
        s = data['stats']
        txt = (f"Consolidation: {s['pct_consolidation']:.1f}%\n"
               f"Stable: {s['pct_stable']:.1f}%\n"
               f"Active: {s['pct_active']:.1f}%\n"
               f"Priority: {s['pct_priority']:.1f}%")
        ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=7, va='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # (col 2) Key component: severity vs reversal
        ax = fig.add_subplot(gs[row, 2])
        # Show the dominant vulnerability component
        comp = data['components']
        # Composite: max of severity and reversal risk
        dominant = np.maximum(comp['r_severity'], comp['v_reversal'])
        im = ax.imshow(dominant, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
        ax.set_title(f'Max(Severity, Reversal Risk)', fontsize=10, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, shrink=0.8, label='Score (0-1)')

    # Panel labels
    panels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
    for i, ax in enumerate(fig.axes[:6]):
        if hasattr(ax, 'get_title') and ax.get_title():
            pass  # titles already set

    plt.savefig(FIGURES / "Fig_dgai_spatial.png", facecolor='white', edgecolor='none')
    plt.close()
    print(f"\nSaved: Fig_dgai_spatial.png")


if __name__ == "__main__":
    main()
