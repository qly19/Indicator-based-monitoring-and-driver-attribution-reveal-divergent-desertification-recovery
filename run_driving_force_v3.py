"""
驱动力归因分析 v3
使用各区域独立的 MODIS NDVI (MOD13A1 MVC) + TerraClimate 气候数据
偏相关分析 + 残差趋势法
"""
import numpy as np
import json
from pathlib import Path
from scipy import stats
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path("/root/autodl-tmp/desertification/data")
RESULTS = Path("/root/autodl-tmp/desertification/results")

YEARS = list(range(2000, 2024))


def load_region_ndvi(region):
    """Load 24-year area-averaged NDVI from MODIS MOD13A1."""
    ndvi_dir = DATA_DIR / "raw" / "ndvi" / region
    ndvi_mvc = []
    ndvi_mean = []
    for year in YEARS:
        d = np.load(ndvi_dir / f"ndvi_{year}.npz")
        ndvi_mvc.append(float(np.nanmean(d['ndvi_mvc'])))
        ndvi_mean.append(float(np.nanmean(d['ndvi_mean'])))
    return np.array(ndvi_mvc), np.array(ndvi_mean)


def load_region_climate(region):
    """Load 24-year area-averaged climate."""
    met_dir = DATA_DIR / "raw" / "meteorology" / region
    precip_arr, temp_arr, aet_arr = [], [], []
    for year in YEARS:
        d = np.load(met_dir / f"climate_{year}.npz")
        precip_arr.append(float(np.nanmean(d['precip'])))
        temp_arr.append(float(np.nanmean(d['tmean'])))
        aet_arr.append(float(np.nanmean(d['aet'])))
    return np.array(precip_arr), np.array(temp_arr), np.array(aet_arr)


def partial_corr(x, y, z):
    """Partial correlation r(x,y|z)."""
    n = len(x)
    if n < 5:
        return np.nan, np.nan
    r_xz = np.corrcoef(x, z)[0, 1]
    r_yz = np.corrcoef(y, z)[0, 1]
    r_xy = np.corrcoef(x, y)[0, 1]
    denom = np.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    if denom < 1e-10:
        return 0, 1
    r = (r_xy - r_xz * r_yz) / denom
    t_stat = r * np.sqrt((n - 3) / (1 - r**2 + 1e-10))
    p = 2 * stats.t.sf(abs(t_stat), n - 3)
    return r, p


def mann_kendall(x):
    """Mann-Kendall trend test."""
    n = len(x)
    s = 0
    for k in range(n - 1):
        for j in range(k + 1, n):
            s += np.sign(x[j] - x[k])
    var_s = n * (n - 1) * (2 * n + 5) / 18
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    p = 2 * stats.norm.sf(abs(z))
    return z, p


def main():
    print("=" * 60)
    print("驱动力归因分析 v3 (区域独立NDVI + 气候数据)")
    print("=" * 60)

    results = {}

    for region in ['muus', 'horqin']:
        print(f"\n{'='*50}")
        print(f"Region: {region}")
        print(f"{'='*50}")

        # Load region-specific data
        ndvi_mvc, ndvi_mean = load_region_ndvi(region)
        precip, temp, aet = load_region_climate(region)
        years = np.array(YEARS)

        # Use MVC NDVI (standard for dryland studies)
        ndvi = ndvi_mvc

        print(f"\n[NDVI Time Series]")
        for i, y in enumerate(YEARS):
            print(f"  {y}: NDVI_mvc={ndvi_mvc[i]:.4f}  NDVI_mean={ndvi_mean[i]:.4f}")

        # ---- Climate trends (full 24 years) ----
        precip_slope, precip_int, precip_r, precip_p, _ = stats.linregress(years, precip)
        temp_slope, temp_int, temp_r, temp_p, _ = stats.linregress(years, temp)
        aet_slope, _, _, aet_p, _ = stats.linregress(years, aet)

        # Mann-Kendall for climate
        mk_precip_z, mk_precip_p = mann_kendall(precip)
        mk_temp_z, mk_temp_p = mann_kendall(temp)

        print(f"\n[Climate Trends 2000-2023]")
        print(f"  Precipitation: {precip_slope:.2f} mm/yr (p={precip_p:.4f}, MK p={mk_precip_p:.4f})")
        print(f"    Mean={precip.mean():.0f} mm, Range={precip.min():.0f}-{precip.max():.0f} mm")
        print(f"  Temperature: {temp_slope*10:.3f} °C/decade (p={temp_p:.4f}, MK p={mk_temp_p:.4f})")
        print(f"    Mean={temp.mean():.1f} °C")
        print(f"  AET: {aet_slope:.2f} mm/yr (p={aet_p:.4f})")

        # ---- NDVI trend ----
        ndvi_slope, ndvi_int, ndvi_r, ndvi_p, _ = stats.linregress(years, ndvi)
        mk_ndvi_z, mk_ndvi_p = mann_kendall(ndvi)

        print(f"\n[NDVI Trend]")
        print(f"  NDVI slope: {ndvi_slope:.6f}/yr (p={ndvi_p:.4f}, MK p={mk_ndvi_p:.4f})")
        print(f"  NDVI range: {ndvi.min():.4f} - {ndvi.max():.4f}")
        print(f"  24-yr change: {ndvi_slope*24:.4f}")

        # ---- Simple correlations ----
        r_np, p_np = pearsonr(ndvi, precip)
        r_nt, p_nt = pearsonr(ndvi, temp)
        r_na, p_na = pearsonr(ndvi, aet)

        print(f"\n[Simple Correlations]")
        print(f"  NDVI-Precip: r={r_np:.3f} (p={p_np:.4f})")
        print(f"  NDVI-Temp:   r={r_nt:.3f} (p={p_nt:.4f})")
        print(f"  NDVI-AET:    r={r_na:.3f} (p={p_na:.4f})")

        # ---- Partial correlations ----
        r_partial_precip, p_partial_precip = partial_corr(ndvi, precip, temp)
        r_partial_temp, p_partial_temp = partial_corr(ndvi, temp, precip)

        print(f"\n[Partial Correlations]")
        print(f"  NDVI-Precip|Temp: r={r_partial_precip:.3f} (p={p_partial_precip:.4f})")
        print(f"  NDVI-Temp|Precip: r={r_partial_temp:.3f} (p={p_partial_temp:.4f})")

        # ---- Residual trend method ----
        # Multiple regression: NDVI = a*precip + b*temp + c
        X = np.column_stack([precip, temp, np.ones(len(years))])
        coefs, _, _, _ = np.linalg.lstsq(X, ndvi, rcond=None)
        predicted = X @ coefs
        residual = ndvi - predicted

        r2_climate = 1 - np.sum(residual**2) / np.sum((ndvi - ndvi.mean())**2)

        obs_trend = stats.linregress(years, ndvi).slope
        climate_trend = stats.linregress(years, predicted).slope
        human_trend = stats.linregress(years, residual).slope

        if abs(obs_trend) > 1e-8:
            climate_pct = abs(climate_trend / obs_trend) * 100
            human_pct = abs(human_trend / obs_trend) * 100
            # Normalize to 100%
            total = climate_pct + human_pct
            climate_pct = climate_pct / total * 100
            human_pct = human_pct / total * 100
        else:
            climate_pct = 50
            human_pct = 50

        # Determine direction
        climate_direction = "促进改善" if climate_trend > 0 else "促进退化"
        human_direction = "促进改善" if human_trend > 0 else "促进退化"

        print(f"\n[Residual Trend Analysis]")
        print(f"  Climate model R² = {r2_climate:.3f}")
        print(f"  Regression coefs: precip={coefs[0]:.6f}, temp={coefs[1]:.6f}")
        print(f"  Observed NDVI trend: {obs_trend:.6f}/yr")
        print(f"  Climate-predicted trend: {climate_trend:.6f}/yr ({climate_direction})")
        print(f"  Human residual trend: {human_trend:.6f}/yr ({human_direction})")
        print(f"  ** Climate contribution: {climate_pct:.1f}% **")
        print(f"  ** Human contribution: {human_pct:.1f}% **")

        # ---- Extended: 3-variable regression (precip + temp + aet) ----
        X3 = np.column_stack([precip, temp, aet, np.ones(len(years))])
        coefs3, _, _, _ = np.linalg.lstsq(X3, ndvi, rcond=None)
        predicted3 = X3 @ coefs3
        residual3 = ndvi - predicted3
        r2_climate3 = 1 - np.sum(residual3**2) / np.sum((ndvi - ndvi.mean())**2)
        climate_trend3 = stats.linregress(years, predicted3).slope
        human_trend3 = stats.linregress(years, residual3).slope

        if abs(obs_trend) > 1e-8:
            climate_pct3 = abs(climate_trend3 / obs_trend) * 100
            human_pct3 = abs(human_trend3 / obs_trend) * 100
            total3 = climate_pct3 + human_pct3
            climate_pct3 = climate_pct3 / total3 * 100
            human_pct3 = human_pct3 / total3 * 100
        else:
            climate_pct3 = 50
            human_pct3 = 50

        print(f"\n[Extended 3-var Residual (precip+temp+aet)]")
        print(f"  R² = {r2_climate3:.3f}")
        print(f"  Climate contribution: {climate_pct3:.1f}%")
        print(f"  Human contribution: {human_pct3:.1f}%")

        # DEM info
        dem_info = {}
        dem_file = DATA_DIR / "raw" / "dem" / region / "dem.npz"
        if dem_file.exists():
            dem = np.load(dem_file)
            dem_info = {
                'mean_elevation': round(float(np.nanmean(dem['elevation'])), 0),
                'mean_slope': round(float(np.nanmean(dem['slope'])), 1),
                'elevation_range': f"{np.nanmin(dem['elevation']):.0f}-{np.nanmax(dem['elevation']):.0f}m",
            }

        results[region] = {
            'ndvi_series': {str(y): round(float(ndvi[i]), 4) for i, y in enumerate(YEARS)},
            'ndvi_trend': {
                'slope': round(ndvi_slope, 6),
                'p_linear': round(ndvi_p, 4),
                'p_mk': round(mk_ndvi_p, 4),
                'change_24yr': round(float(ndvi_slope * 24), 4),
                'mean': round(float(ndvi.mean()), 4),
            },
            'climate_trends': {
                'precip_slope_mm_yr': round(precip_slope, 2),
                'precip_p': round(precip_p, 4),
                'precip_mk_p': round(mk_precip_p, 4),
                'precip_mean': round(float(precip.mean()), 0),
                'temp_slope_c_decade': round(temp_slope * 10, 3),
                'temp_p': round(temp_p, 4),
                'temp_mk_p': round(mk_temp_p, 4),
                'temp_mean': round(float(temp.mean()), 1),
                'aet_slope_mm_yr': round(aet_slope, 2),
                'aet_p': round(aet_p, 4),
            },
            'correlations': {
                'ndvi_precip_r': round(r_np, 3),
                'ndvi_precip_p': round(p_np, 4),
                'ndvi_temp_r': round(r_nt, 3),
                'ndvi_temp_p': round(p_nt, 4),
                'ndvi_aet_r': round(r_na, 3),
                'ndvi_aet_p': round(p_na, 4),
            },
            'partial_correlations': {
                'ndvi_precip_partial_r': round(r_partial_precip, 3),
                'ndvi_precip_partial_p': round(p_partial_precip, 4),
                'ndvi_temp_partial_r': round(r_partial_temp, 3),
                'ndvi_temp_partial_p': round(p_partial_temp, 4),
            },
            'residual_attribution': {
                'climate_r2': round(r2_climate, 3),
                'regression_coef_precip': round(float(coefs[0]), 6),
                'regression_coef_temp': round(float(coefs[1]), 6),
                'obs_trend': round(obs_trend, 6),
                'climate_trend': round(climate_trend, 6),
                'human_trend': round(human_trend, 6),
                'climate_contribution_pct': round(climate_pct, 1),
                'human_contribution_pct': round(human_pct, 1),
            },
            'residual_attribution_3var': {
                'climate_r2': round(r2_climate3, 3),
                'climate_contribution_pct': round(climate_pct3, 1),
                'human_contribution_pct': round(human_pct3, 1),
            },
            'dem': dem_info,
        }

    # ---- Comparative Summary ----
    print(f"\n{'='*60}")
    print("COMPARATIVE SUMMARY")
    print(f"{'='*60}")
    print(f"{'Metric':<35} {'Mu Us':>12} {'Horqin':>12}")
    print("-" * 60)

    m, h = results['muus'], results['horqin']
    rows = [
        ('NDVI trend (/yr)', m['ndvi_trend']['slope'], h['ndvi_trend']['slope']),
        ('NDVI 24yr change', m['ndvi_trend']['change_24yr'], h['ndvi_trend']['change_24yr']),
        ('Precip slope (mm/yr)', m['climate_trends']['precip_slope_mm_yr'], h['climate_trends']['precip_slope_mm_yr']),
        ('Temp slope (°C/dec)', m['climate_trends']['temp_slope_c_decade'], h['climate_trends']['temp_slope_c_decade']),
        ('NDVI-Precip r', m['correlations']['ndvi_precip_r'], h['correlations']['ndvi_precip_r']),
        ('NDVI-Temp r', m['correlations']['ndvi_temp_r'], h['correlations']['ndvi_temp_r']),
        ('Climate R²', m['residual_attribution']['climate_r2'], h['residual_attribution']['climate_r2']),
        ('Climate contrib (%)', m['residual_attribution']['climate_contribution_pct'], h['residual_attribution']['climate_contribution_pct']),
        ('Human contrib (%)', m['residual_attribution']['human_contribution_pct'], h['residual_attribution']['human_contribution_pct']),
    ]
    for label, mv, hv in rows:
        print(f"  {label:<33} {mv:>12} {hv:>12}")

    out_file = RESULTS / "tables" / "driving_force_v3.json"
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_file}")


if __name__ == "__main__":
    main()
