"""驱动力分析可视化"""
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
    results = json.load(open(RESULTS / "tables" / "driving_force_v2.json"))

    # ============ Fig: Climate trends comparison ============
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

    years = np.arange(2000, 2024)
    region_colors = {'muus': '#e67e22', 'horqin': '#2980b9'}
    region_labels = {'muus': 'Mu Us', 'horqin': 'Horqin'}

    # (a) Precipitation trends
    ax = fig.add_subplot(gs[0, 0])
    for region in ['muus', 'horqin']:
        met_dir = DATA_DIR / "raw" / "meteorology" / region
        precip = [float(np.nanmean(np.load(met_dir / f"climate_{y}.npz")['precip'])) for y in years]
        ax.plot(years, precip, 'o-', color=region_colors[region], linewidth=1.5,
               markersize=4, label=region_labels[region], alpha=0.8)
        # Trend line
        slope, intercept, _, _, _ = stats.linregress(years, precip)
        ax.plot(years, slope * years + intercept, '--', color=region_colors[region],
               linewidth=1, alpha=0.6)
        ax.text(2012, intercept + slope * 2012 + (30 if region == 'muus' else -30),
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
               markersize=4, label=region_labels[region], alpha=0.8)
        slope, intercept, _, _, _ = stats.linregress(years, temp)
        ax.plot(years, slope * years + intercept, '--', color=region_colors[region],
               linewidth=1, alpha=0.6)
        ax.text(2012, intercept + slope * 2012 + 0.3,
               f'{slope*10:+.2f} °C/dec', fontsize=8, color=region_colors[region], fontstyle='italic')

    ax.set_ylabel('Annual Mean Temperature (°C)', fontsize=10)
    ax.set_title('(b) Temperature Trend', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # (c) NDVI trend with climate overlay
    ax = fig.add_subplot(gs[0, 2])
    ndvi_years = [2004, 2007, 2010, 2013, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
    ndvi_vals = [0.3956, 0.4044, 0.4098, 0.4134, 0.4167, 0.4435, 0.4651,
                 0.4568, 0.4647, 0.4742, 0.4832, 0.4848]

    ax.plot(ndvi_years, ndvi_vals, 's-', color='#27ae60', linewidth=2, markersize=6,
           label='NDVI (observed)', zorder=5)
    slope, intercept, _, _, _ = stats.linregress(ndvi_years, ndvi_vals)
    ax.plot(ndvi_years, [slope * y + intercept for y in ndvi_years], '--',
           color='#27ae60', linewidth=1, alpha=0.5)
    ax.text(2015, 0.42, f'slope={slope:.4f}/yr', fontsize=9, color='#27ae60', fontstyle='italic')

    ax.set_ylabel('NDVI', fontsize=10)
    ax.set_title('(c) NDVI Temporal Trend', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    # (d) Attribution pie charts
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

        # Key climate fact
        ct = results[region]['climate_trends']
        fact = f"Precip: {ct['precip_slope_mm_yr']:+.1f} mm/yr\nTemp: {ct['temp_slope_c_decade']:+.2f} °C/dec"
        ax.text(0, -1.3, fact, ha='center', fontsize=9, fontstyle='italic',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # (f) DEM comparison
    ax = fig.add_subplot(gs[1, 2])
    dem_data = {}
    for region in ['muus', 'horqin']:
        dem = np.load(DATA_DIR / "raw" / "dem" / region / "dem.npz")
        dem_data[region] = dem['elevation'].ravel()

    bp = ax.boxplot([dem_data['muus'][dem_data['muus'] > 0],
                     dem_data['horqin'][dem_data['horqin'] > 0]],
                    labels=[region_labels[r] for r in ['muus', 'horqin']],
                    patch_artist=True, widths=0.5)
    for patch, color in zip(bp['boxes'], [region_colors['muus'], region_colors['horqin']]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel('Elevation (m)', fontsize=10)
    ax.set_title('(f) Elevation Distribution', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.2)

    # Mean annotations
    for i, region in enumerate(['muus', 'horqin']):
        m = results[region]['dem']['mean_elevation']
        ax.text(i + 1, m, f'Mean={m:.0f}m', ha='center', va='bottom',
               fontsize=9, fontweight='bold', color=region_colors[region])

    fig.suptitle('Driving Force Analysis: Climate Trends and Attribution',
                fontsize=14, fontweight='bold', y=1.0)

    plt.savefig(FIGURES / "Fig_driving_force.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig_driving_force.png")


if __name__ == "__main__":
    main()
