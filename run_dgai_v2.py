"""
DGAI (Desertification Governance Assessment Index) v2
Continuous scoring with normalized components
"""
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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


def main():
    df = json.load(open(RESULTS / "tables" / "driving_force_v3.json"))

    results = {}

    for region in ['muus', 'horqin']:
        # Load NDVI
        ndvi_dir = DATA_DIR / "raw" / "ndvi" / region
        ndvi_mvc = [float(np.nanmean(np.load(ndvi_dir / f"ndvi_{y}.npz")['ndvi_mvc'])) for y in YEARS]
        ndvi_mean = [float(np.nanmean(np.load(ndvi_dir / f"ndvi_{y}.npz")['ndvi_mean'])) for y in YEARS]

        # Load precip
        met_dir = DATA_DIR / "raw" / "meteorology" / region
        precip = [float(np.nanmean(np.load(met_dir / f"climate_{y}.npz")['precip'])) for y in YEARS]

        ndvi = np.array(ndvi_mvc)
        precip = np.array(precip)

        # Component 1: R_severity - Current desertification severity (0-1, higher = worse)
        # Based on recent NDVI (last 3 years average), lower NDVI = more severe
        recent_ndvi = np.mean(ndvi[-3:])
        # Scale: NDVI < 0.2 → severity=1.0; NDVI > 0.7 → severity=0.0
        r_severity = np.clip(1.0 - (recent_ndvi - 0.2) / 0.5, 0, 1)

        # Component 2: R_trend - Trend direction (0-1, higher = worse/declining)
        ndvi_slope = stats.linregress(YEARS, ndvi).slope
        # Scale: slope < -0.005 → 1.0; slope > +0.01 → 0.0
        r_trend = np.clip(1.0 - (ndvi_slope + 0.005) / 0.015, 0, 1)

        # Component 3: V_climate - Climate vulnerability (0-1, higher = more vulnerable)
        # Based on precipitation coefficient of variation
        precip_cv = np.std(precip) / np.mean(precip)
        # Scale: CV > 0.3 → 1.0; CV < 0.1 → 0.0
        v_climate = np.clip((precip_cv - 0.1) / 0.2, 0, 1)

        # Component 4: V_dependency - Climate dependency of improvement (0-1, higher = more dependent)
        # Based on climate contribution percentage from residual trend analysis
        climate_pct = df[region]['residual_attribution']['climate_contribution_pct']
        # Scale: 100% climate → 1.0; 0% climate → 0.0
        v_dependency = climate_pct / 100.0

        # Component 5: V_reversal - Reversal risk (0-1)
        # Based on recent trend instability: std of detrended NDVI residuals
        detrended = ndvi - (ndvi_slope * np.array(YEARS) + stats.linregress(YEARS, ndvi).intercept)
        recent_volatility = np.std(detrended[-5:])
        # Also check if recent trend is decelerating
        slope_recent = stats.linregress(YEARS[-8:], ndvi[-8:]).slope
        slope_early = stats.linregress(YEARS[:8], ndvi[:8]).slope
        deceleration = max(0, slope_early - slope_recent) / max(abs(slope_early), 1e-6)
        v_reversal = np.clip(recent_volatility / 0.05 * 0.5 + deceleration * 0.5, 0, 1)

        # DGAI weighted sum (equal weights for simplicity, w=0.2 each)
        weights = {'severity': 0.25, 'trend': 0.15, 'climate_vuln': 0.20,
                   'dependency': 0.25, 'reversal': 0.15}
        dgai = (weights['severity'] * r_severity +
                weights['trend'] * r_trend +
                weights['climate_vuln'] * v_climate +
                weights['dependency'] * v_dependency +
                weights['reversal'] * v_reversal)

        # Priority classification
        if dgai > 0.65:
            priority = "Priority Restoration"
        elif dgai > 0.45:
            priority = "Active Monitoring"
        elif dgai > 0.25:
            priority = "Stable Management"
        else:
            priority = "Consolidation"

        results[region] = {
            'components': {
                'R_severity': round(float(r_severity), 3),
                'R_trend': round(float(r_trend), 3),
                'V_climate': round(float(v_climate), 3),
                'V_dependency': round(float(v_dependency), 3),
                'V_reversal': round(float(v_reversal), 3),
            },
            'weights': weights,
            'DGAI': round(float(dgai), 3),
            'priority': priority,
            'raw': {
                'recent_ndvi': round(float(recent_ndvi), 4),
                'ndvi_slope': round(float(ndvi_slope), 6),
                'precip_cv': round(float(precip_cv), 4),
                'climate_pct': round(float(climate_pct), 1),
                'recent_volatility': round(float(recent_volatility), 4),
            }
        }

        print(f"\n{'='*40}")
        print(f"{region.upper()}")
        print(f"{'='*40}")
        for k, v in results[region]['components'].items():
            print(f"  {k}: {v:.3f}")
        print(f"  DGAI: {dgai:.3f}")
        print(f"  Priority: {priority}")

    # Save results
    with open(RESULTS / "tables" / "dgai_results.json", 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: dgai_results.json")

    # ---- Figure ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) Radar chart
    ax = fig.add_subplot(121, polar=True)
    categories = ['Severity', 'Trend\n(decline)', 'Climate\nVulnerability',
                  'Climate\nDependency', 'Reversal\nRisk']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    colors = {'muus': '#e67e22', 'horqin': '#2980b9'}
    labels = {'muus': 'Mu Us', 'horqin': 'Horqin'}

    for region in ['muus', 'horqin']:
        values = list(results[region]['components'].values())
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=labels[region],
               color=colors[region], markersize=6)
        ax.fill(angles, values, alpha=0.15, color=colors[region])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=8)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.set_title('(a) DGAI Component Comparison', fontsize=11, fontweight='bold', pad=20)

    # (b) DGAI bar chart with component breakdown
    ax2 = axes[1]
    x = np.arange(2)
    width = 0.6
    bottom = np.zeros(2)

    comp_colors = ['#e74c3c', '#f39c12', '#3498db', '#9b59b6', '#2ecc71']
    comp_names = ['Severity', 'Trend', 'Climate Vuln.', 'Dependency', 'Reversal']

    for i, (comp_key, comp_label) in enumerate(zip(
        ['R_severity', 'R_trend', 'V_climate', 'V_dependency', 'V_reversal'],
        comp_names
    )):
        weight_key = list(results['muus']['weights'].keys())[i]
        vals = []
        for region in ['muus', 'horqin']:
            vals.append(results[region]['components'][comp_key] *
                       results[region]['weights'][weight_key])
        vals = np.array(vals)
        ax2.bar(x, vals, width, bottom=bottom, label=comp_label,
               color=comp_colors[i], alpha=0.85, edgecolor='white', linewidth=0.5)
        bottom += vals

    # Add DGAI total text
    for i, region in enumerate(['muus', 'horqin']):
        dgai_val = results[region]['DGAI']
        ax2.text(i, dgai_val + 0.02, f'DGAI={dgai_val:.3f}\n({results[region]["priority"]})',
                ha='center', fontsize=10, fontweight='bold')

    ax2.set_xticks(x)
    ax2.set_xticklabels(['Mu Us', 'Horqin'], fontsize=11)
    ax2.set_ylabel('DGAI Score', fontsize=10)
    ax2.set_ylim(0, 0.7)
    ax2.legend(fontsize=9, loc='upper left')
    ax2.set_title('(b) DGAI Weighted Composition', fontsize=11, fontweight='bold')
    ax2.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.savefig(FIGURES / "Fig_dgai.png", facecolor='white', edgecolor='none')
    plt.close()
    print("Saved: Fig_dgai.png")


if __name__ == "__main__":
    main()
