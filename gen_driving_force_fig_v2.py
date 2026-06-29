"""驱动力分析可视化 v2 - 基于区域独立NDVI"""
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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

def main():
    results = json.load(open(RESULTS / "tables" / "driving_force_v3.json"))

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    years = np.arange(2000, 2024)
    region_colors = {'muus': '#e67e22', 'horqin': '#2980b9'}
    region_labels = {'muus': 'Mu Us', 'horqin': 'Horqin'}

    # (a) Precipitation trends
    ax = fig.add_subplot(gs[0, 0])
    for region in ['muus', 'horqin']:
        met_dir = DATA_DIR / "raw" / "meteorology" / region
        precip = [float(np.nanmean(np.load(met_dir / f"climate_{y}.npz")['precip'])) for y in years]
        ax.plot(years, precip, 'o-', color=region_colors[region], linewidth=1.5,
               markersize=3, label=region_labels[region], alpha=0.8)
        slope, intercept, _, _, _ = stats.linregress(years, precip)
        ax.plot(years, slope * years + intercept, '--', color=region_colors[region],
               linewidth=1, alpha=0.6)
        mid_y = intercept + slope * 2012
        offset = 30 if region == 'muus' else -30
        ax.text(2012, mid_y + offset,
               f'{slope:+.1f} mm/yr', fontsize=8, color=region_colors[region], fontstyle='italic')

    ax.set_ylabel('Annual Precipitation (mm)', fontsize=10)
    ax.set_title('(a) Precipitation Trend', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # (b) Temperature trends
    ax = fig.add_subplot(gs[0, 1])
    for region in ['muus', 'horqin']:
        met_dir = DATA_DIR / "raw" / "meteorology" / region
        temp = [float(np.nanmean(np.load(met_dir / f"climate_{y}.npz")['tmean'])) for y in years]
        ax.plot(years, temp, 'o-', color=region_colors[region], linewidth=1.5,
               markersize=3, label=region_labels[region], alpha=0.8)
        slope, intercept, _, _, _ = stats.linregress(years, temp)
        ax.plot(years, slope * years + intercept, '--', color=region_colors[region],
               linewidth=1, alpha=0.6)
        ax.text(2012, intercept + slope * 2012 + 0.3,
               f'{slope*10:+.2f} °C/dec', fontsize=8, color=region_colors[region], fontstyle='italic')

    ax.set_ylabel('Annual Mean Temperature (°C)', fontsize=10)
    ax.set_title('(b) Temperature Trend', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # (c) NDVI trends - NOW REGION-SPECIFIC!
    ax = fig.add_subplot(gs[0, 2])
    for region in ['muus', 'horqin']:
        ndvi_dir = DATA_DIR / "raw" / "ndvi" / region
        ndvi = [float(np.nanmean(np.load(ndvi_dir / f"ndvi_{y}.npz")['ndvi_mvc'])) for y in years]
        ax.plot(years, ndvi, 'o-', color=region_colors[region], linewidth=1.5,
               markersize=3, label=region_labels[region], alpha=0.8)
        slope, intercept, _, _, _ = stats.linregress(years, ndvi)
        ax.plot(years, slope * years + intercept, '--', color=region_colors[region],
               linewidth=1, alpha=0.5)
        mid_ndvi = intercept + slope * 2012
        offset = 0.02 if region == 'horqin' else -0.03
        ax.text(2010, mid_ndvi + offset,
               f'{slope:+.4f}/yr', fontsize=8, color=region_colors[region], fontstyle='italic')

    ax.set_ylabel('NDVI (MVC)', fontsize=10)
    ax.set_title('(c) NDVI Temporal Trend', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # (d) & (e) Attribution pie charts
    for i, region in enumerate(['muus', 'horqin']):
        ax = fig.add_subplot(gs[1, i])
        r = results[region]['residual_attribution']
        climate_pct = r['climate_contribution_pct']
        human_pct = r['human_contribution_pct']

        colors = ['#3498db', '#e74c3c']
        wedges, texts, autotexts = ax.pie(
            [climate_pct, human_pct],
            labels=['Climate', 'Human'],
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            pctdistance=0.65,
            wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
            textprops={'fontsize': 11}
        )
        for at in autotexts:
            at.set_fontsize(12)
            at.set_fontweight('bold')

        ax.set_title(f'({"d" if i==0 else "e"}) {region_labels[region]} Attribution',
                    fontsize=11, fontweight='bold')

        # Key stats
        ct = results[region]['climate_trends']
        nt = results[region]['ndvi_trend']
        pc = results[region]['partial_correlations']
        fact = (f"NDVI trend: {nt['slope']:+.4f}/yr\n"
                f"Precip: {ct['precip_slope_mm_yr']:+.1f} mm/yr\n"
                f"R²(climate)={r['climate_r2']:.3f}")
        ax.text(0, -1.35, fact, ha='center', fontsize=8, fontstyle='italic',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # (f) NDVI-Precipitation scatter
    ax = fig.add_subplot(gs[1, 2])
    for region in ['muus', 'horqin']:
        met_dir = DATA_DIR / "raw" / "meteorology" / region
        ndvi_dir = DATA_DIR / "raw" / "ndvi" / region
        precip = [float(np.nanmean(np.load(met_dir / f"climate_{y}.npz")['precip'])) for y in years]
        ndvi = [float(np.nanmean(np.load(ndvi_dir / f"ndvi_{y}.npz")['ndvi_mvc'])) for y in years]
        ax.scatter(precip, ndvi, c=region_colors[region], s=30, alpha=0.7,
                  label=region_labels[region], edgecolors='white', linewidth=0.5)
        # Fit line
        slope, intercept, r, p, _ = stats.linregress(precip, ndvi)
        x_fit = np.linspace(min(precip), max(precip), 100)
        ax.plot(x_fit, slope * x_fit + intercept, '--', color=region_colors[region],
               linewidth=1, alpha=0.6)
        sig = '*' if p < 0.05 else ''
        ax.text(min(precip) + 10, max(ndvi) - 0.02 * (1 if region == 'horqin' else 3),
               f'r={r:.2f}{sig}', fontsize=9, color=region_colors[region])

    ax.set_xlabel('Annual Precipitation (mm)', fontsize=10)
    ax.set_ylabel('NDVI (MVC)', fontsize=10)
    ax.set_title('(f) NDVI-Precipitation Relationship', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    fig.suptitle('Driving Force Analysis: Climate Trends, NDVI Dynamics, and Attribution',
                fontsize=13, fontweight='bold', y=1.0)

    plt.savefig(FIGURES / "Fig_driving_force.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig_driving_force.png")


if __name__ == "__main__":
    main()
