#!/usr/bin/env python3
"""
Compute a simplified Desertification Governance Assessment Index (DGAI)
for the Mu Us and Horqin study regions.

DGAI components (all scaled 0-1, higher = more urgent governance need):
  R_current       : Current desertification severity (inverted latest NDVI)
  R_trend         : NDVI improvement trend (inverted; declining trend = urgent)
  R_vulnerability : Climate vulnerability (CV of annual precipitation)
  R_attribution   : Climate dependency (climate contribution %; higher = reversal risk)

DGAI = equal-weight average of the four normalised components.
"""

import json
import pathlib
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = pathlib.Path("/root/autodl-tmp/desertification")
NDVI_DIR = BASE / "data" / "raw" / "ndvi"
MET_DIR = BASE / "data" / "raw" / "meteorology"
DRV_PATH = BASE / "results" / "tables" / "driving_force_v3.json"
OUT_JSON = BASE / "results" / "tables" / "dgai_results.json"
OUT_FIG = BASE / "results" / "figures" / "Fig_dgai.png"

REGIONS = ["muus", "horqin"]
YEARS = list(range(2000, 2024))

# ---------------------------------------------------------------------------
# Helper: area-mean NDVI for a region/year (uses ndvi_mean, masking invalid)
# ---------------------------------------------------------------------------

def load_ndvi_mean(region: str, year: int) -> float:
    path = NDVI_DIR / region / f"ndvi_{year}.npz"
    arr = np.load(path)["ndvi_mean"]
    arr = np.where((arr < -0.3) | (arr > 1.0), np.nan, arr)
    return float(np.nanmean(arr))


def load_precip_mean(region: str, year: int) -> float:
    path = MET_DIR / region / f"climate_{year}.npz"
    arr = np.load(path)["precip"]
    arr = np.where(arr < 0, np.nan, arr)
    return float(np.nanmean(arr))


# ---------------------------------------------------------------------------
# Compute raw metrics per region
# ---------------------------------------------------------------------------

with open(DRV_PATH) as f:
    drv = json.load(f)

raw_metrics = {}

for region in REGIONS:
    # 1) Annual area-mean NDVI series
    ndvi_series = [load_ndvi_mean(region, y) for y in YEARS]
    ndvi_latest = ndvi_series[-1]

    # 2) Linear trend of NDVI (slope via polyfit, per year)
    slope = np.polyfit(YEARS, ndvi_series, 1)[0]

    # 3) Annual area-mean precipitation -> CV
    precip_series = [load_precip_mean(region, y) for y in YEARS]
    precip_cv = float(np.std(precip_series) / np.mean(precip_series))

    # 4) Climate contribution %
    climate_pct = drv[region]["residual_attribution"]["climate_contribution_pct"]

    raw_metrics[region] = {
        "ndvi_latest": round(ndvi_latest, 4),
        "ndvi_trend_per_year": round(slope, 6),
        "precip_cv": round(precip_cv, 4),
        "climate_contribution_pct": climate_pct,
        "ndvi_series": [round(v, 4) for v in ndvi_series],
        "precip_series": [round(v, 2) for v in precip_series],
    }

# ---------------------------------------------------------------------------
# Min-max normalise across the two regions, then invert where needed
# ---------------------------------------------------------------------------

def minmax(values):
    """Min-max scale a list of two values to [0, 1]."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.5, 0.5]
    return [(v - lo) / (hi - lo) for v in values]


# Collect raw values in region order
ndvi_latest_vals = [raw_metrics[r]["ndvi_latest"] for r in REGIONS]
ndvi_trend_vals = [raw_metrics[r]["ndvi_trend_per_year"] for r in REGIONS]
precip_cv_vals = [raw_metrics[r]["precip_cv"] for r in REGIONS]
climate_pct_vals = [raw_metrics[r]["climate_contribution_pct"] for r in REGIONS]

# Normalise (higher normalised = more urgent governance need)
R_current = [1.0 - v for v in minmax(ndvi_latest_vals)]       # lower NDVI -> higher score
R_trend = [1.0 - v for v in minmax(ndvi_trend_vals)]           # weaker improvement -> higher
R_vulnerability = minmax(precip_cv_vals)                        # higher CV -> higher
R_attribution = minmax(climate_pct_vals)                        # higher climate dep -> higher

component_names = ["R_current", "R_trend", "R_vulnerability", "R_attribution"]
component_labels = [
    "Current severity",
    "Trend weakness",
    "Climate vulnerability",
    "Climate dependency",
]

results = {}
for i, region in enumerate(REGIONS):
    comps = {
        "R_current": round(R_current[i], 4),
        "R_trend": round(R_trend[i], 4),
        "R_vulnerability": round(R_vulnerability[i], 4),
        "R_attribution": round(R_attribution[i], 4),
    }
    dgai = round(np.mean(list(comps.values())), 4)
    results[region] = {
        "components": comps,
        "DGAI": dgai,
        "raw": raw_metrics[region],
    }

# ---------------------------------------------------------------------------
# Save JSON
# ---------------------------------------------------------------------------

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"[saved] {OUT_JSON}")

# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------

print("\n" + "=" * 72)
print(f"{'DGAI Summary':^72}")
print("=" * 72)
header = f"{'Component':<24}" + "".join(f"{r:>14}" for r in REGIONS)
print(header)
print("-" * 72)
for cname, clabel in zip(component_names, component_labels):
    vals = "".join(f"{results[r]['components'][cname]:14.4f}" for r in REGIONS)
    print(f"{clabel:<24}{vals}")
print("-" * 72)
dgai_line = "".join(f"{results[r]['DGAI']:14.4f}" for r in REGIONS)
print(f"{'DGAI (mean)' :<24}{dgai_line}")
print("=" * 72)

# ---------------------------------------------------------------------------
# Figure: horizontal grouped bar chart
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.linewidth": 1.0,
})

fig, ax = plt.subplots(figsize=(8, 5))

n_comp = len(component_names)
bar_height = 0.30
y_pos = np.arange(n_comp)

colors = {"muus": "#3B7DD8", "horqin": "#E8733A"}

for idx, region in enumerate(REGIONS):
    vals = [results[region]["components"][c] for c in component_names]
    offset = (idx - 0.5) * bar_height
    bars = ax.barh(
        y_pos + offset,
        vals,
        height=bar_height,
        color=colors[region],
        edgecolor="black",
        linewidth=0.6,
        label=region.capitalize(),
    )
    # Value labels
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_width() + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}",
            va="center",
            fontsize=10,
        )

ax.set_yticks(y_pos)
ax.set_yticklabels(component_labels)
ax.set_xlabel("Normalised score (0 = low urgency, 1 = high urgency)")
ax.set_title("Desertification Governance Assessment Index (DGAI)")
ax.set_xlim(0, 1.25)
ax.legend(loc="lower right", frameon=True, edgecolor="black")

# Add composite DGAI annotation
for idx, region in enumerate(REGIONS):
    dgai_val = results[region]["DGAI"]
    ax.annotate(
        f"DGAI({region.capitalize()}) = {dgai_val:.3f}",
        xy=(0.98, 0.95 - idx * 0.07),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=colors[region],
    )

ax.invert_yaxis()
fig.tight_layout()
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
print(f"[saved] {OUT_FIG}")
plt.close(fig)
