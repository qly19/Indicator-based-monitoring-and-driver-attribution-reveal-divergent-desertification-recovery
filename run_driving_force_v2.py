"""
驱动力归因分析 v2
使用实际patches NDVI + TerraClimate气候数据
计算区域平均的偏相关和残差趋势
"""
import numpy as np
import json
from pathlib import Path
from scipy import stats
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path("/root/autodl-tmp/desertification/data")
PATCHES_DIR = Path("/root/autodl-tmp/patches")
RESULTS = Path("/root/autodl-tmp/desertification/results")

NORM = {
    "ndvi": {"p1": 0.14176, "p99": 0.76624},
}


def load_region_climate(region):
    """Load 24-year area-averaged climate."""
    met_dir = DATA_DIR / "raw" / "meteorology" / region
    years = list(range(2000, 2024))
    precip_mean, temp_mean = [], []
    for year in years:
        d = np.load(met_dir / f"climate_{year}.npz")
        precip_mean.append(float(np.nanmean(d['precip'])))
        temp_mean.append(float(np.nanmean(d['tmean'])))
    return np.array(years), np.array(precip_mean), np.array(temp_mean)


def load_ndvi_from_patches():
    """Extract NDVI time series from patches data.
    Patches span: train=2004-2016, val=2017-2018, test=2019-2023
    Each patch has 5 years of NDVI data.
    """
    # Use area-averaged NDVI per period
    ndvi_by_year = {}

    for split, year_range in [('train', (2004, 2016)), ('val', (2017, 2018)), ('test', (2019, 2023))]:
        data = np.load(PATCHES_DIR / f"{split}_data.npy", mmap_mode='r')
        N, T, C, H, W = data.shape
        # NDVI is channel 0
        for t in range(T):
            # Map relative time to absolute year
            start_year = year_range[0]
            total_span = year_range[1] - year_range[0] + 1
            # T=5 time steps within the window
            year = start_year + int(t * (total_span - 1) / (T - 1))
            ndvi_norm = data[:, t, 0].mean()  # mean across all patches
            ndvi_phys = ndvi_norm * (NORM['ndvi']['p99'] - NORM['ndvi']['p1']) + NORM['ndvi']['p1']
            if year not in ndvi_by_year:
                ndvi_by_year[year] = []
            ndvi_by_year[year].append(float(ndvi_phys))

    # Average if multiple estimates per year
    result = {}
    for year, vals in sorted(ndvi_by_year.items()):
        result[year] = np.mean(vals)

    return result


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
    # t-test
    t_stat = r * np.sqrt((n - 3) / (1 - r**2 + 1e-10))
    p = 2 * stats.t.sf(abs(t_stat), n - 3)
    return r, p


def main():
    print("=" * 60)
    print("驱动力归因分析 v2 (实际NDVI + 气候数据)")
    print("=" * 60)

    # Load NDVI from patches (muus study area)
    ndvi_dict = load_ndvi_from_patches()
    print(f"\nNDVI data: {len(ndvi_dict)} years ({min(ndvi_dict.keys())}-{max(ndvi_dict.keys())})")
    for y, v in sorted(ndvi_dict.items()):
        print(f"  {y}: NDVI = {v:.4f}")

    results = {}

    for region in ['muus', 'horqin']:
        print(f"\n{'='*50}")
        print(f"Region: {region}")
        print(f"{'='*50}")

        years, precip, temp = load_region_climate(region)

        # Climate trends (full 24 years)
        precip_slope, _, _, precip_p, _ = stats.linregress(years, precip)
        temp_slope, _, _, temp_p, _ = stats.linregress(years, temp)

        print(f"\n[Climate Trends 2000-2023]")
        print(f"  Precipitation: {precip_slope:.2f} mm/yr (p={precip_p:.4f}), "
              f"mean={precip.mean():.0f} mm")
        print(f"  Temperature: {temp_slope*10:.3f} °C/decade (p={temp_p:.4f}), "
              f"mean={temp.mean():.1f} °C")
        print(f"  24-yr precip change: {precip_slope*24:.0f} mm")
        print(f"  24-yr temp change: {temp_slope*24:.2f} °C")

        # Align NDVI with climate data (use overlapping years)
        overlap_years = sorted(set(ndvi_dict.keys()) & set(years))
        if len(overlap_years) > 5:
            ndvi_arr = np.array([ndvi_dict[y] for y in overlap_years])
            precip_arr = np.array([precip[list(years).index(y)] for y in overlap_years])
            temp_arr = np.array([temp[list(years).index(y)] for y in overlap_years])
            year_arr = np.array(overlap_years)

            # NDVI trend
            ndvi_slope, _, ndvi_r, ndvi_p, _ = stats.linregress(year_arr, ndvi_arr)
            print(f"\n[NDVI Trend {overlap_years[0]}-{overlap_years[-1]}]")
            print(f"  NDVI slope: {ndvi_slope:.5f}/yr (p={ndvi_p:.4f})")
            print(f"  NDVI range: {ndvi_arr.min():.4f} - {ndvi_arr.max():.4f}")

            # Simple correlations
            r_np, p_np = pearsonr(ndvi_arr, precip_arr)
            r_nt, p_nt = pearsonr(ndvi_arr, temp_arr)
            print(f"\n[Simple Correlations]")
            print(f"  NDVI-Precip: r={r_np:.3f} (p={p_np:.4f})")
            print(f"  NDVI-Temp:   r={r_nt:.3f} (p={p_nt:.4f})")

            # Partial correlations
            r_partial_precip, p_partial_precip = partial_corr(ndvi_arr, precip_arr, temp_arr)
            r_partial_temp, p_partial_temp = partial_corr(ndvi_arr, temp_arr, precip_arr)
            print(f"\n[Partial Correlations]")
            print(f"  NDVI-Precip|Temp: r={r_partial_precip:.3f} (p={p_partial_precip:.4f})")
            print(f"  NDVI-Temp|Precip: r={r_partial_temp:.3f} (p={p_partial_temp:.4f})")

            # Residual trend method
            X = np.column_stack([precip_arr, temp_arr, np.ones(len(year_arr))])
            coefs, _, _, _ = np.linalg.lstsq(X, ndvi_arr, rcond=None)
            predicted = X @ coefs
            residual = ndvi_arr - predicted

            r2_climate = 1 - np.sum(residual**2) / np.sum((ndvi_arr - ndvi_arr.mean())**2)

            obs_trend = stats.linregress(year_arr, ndvi_arr).slope
            climate_trend = stats.linregress(year_arr, predicted).slope
            human_trend = stats.linregress(year_arr, residual).slope

            if abs(obs_trend) > 1e-8:
                climate_pct = (climate_trend / obs_trend) * 100
                human_pct = (human_trend / obs_trend) * 100
            else:
                climate_pct = 50
                human_pct = 50

            print(f"\n[Residual Trend Analysis]")
            print(f"  Climate model R² = {r2_climate:.3f}")
            print(f"  Observed NDVI trend: {obs_trend:.6f}/yr")
            print(f"  Climate-predicted trend: {climate_trend:.6f}/yr")
            print(f"  Human residual trend: {human_trend:.6f}/yr")
            print(f"  ** Climate contribution: {climate_pct:.1f}% **")
            print(f"  ** Human contribution: {human_pct:.1f}% **")

            results[region] = {
                'climate_trends': {
                    'precip_slope_mm_yr': round(precip_slope, 2),
                    'precip_p': round(precip_p, 4),
                    'precip_mean': round(float(precip.mean()), 0),
                    'temp_slope_c_decade': round(temp_slope * 10, 3),
                    'temp_p': round(temp_p, 4),
                    'temp_mean': round(float(temp.mean()), 1),
                },
                'ndvi_trend': {
                    'slope': round(ndvi_slope, 6),
                    'p': round(ndvi_p, 4),
                },
                'correlations': {
                    'ndvi_precip_r': round(r_np, 3),
                    'ndvi_precip_p': round(p_np, 4),
                    'ndvi_temp_r': round(r_nt, 3),
                    'ndvi_temp_p': round(p_nt, 4),
                },
                'partial_correlations': {
                    'ndvi_precip_partial_r': round(r_partial_precip, 3),
                    'ndvi_precip_partial_p': round(p_partial_precip, 4),
                    'ndvi_temp_partial_r': round(r_partial_temp, 3),
                    'ndvi_temp_partial_p': round(p_partial_temp, 4),
                },
                'residual_attribution': {
                    'climate_r2': round(r2_climate, 3),
                    'obs_trend': round(obs_trend, 6),
                    'climate_trend': round(climate_trend, 6),
                    'human_trend': round(human_trend, 6),
                    'climate_contribution_pct': round(climate_pct, 1),
                    'human_contribution_pct': round(human_pct, 1),
                },
                'dem': {
                    'mean_elevation': None,
                    'mean_slope': None,
                },
            }

            # Add DEM info
            dem_file = DATA_DIR / "raw" / "dem" / region / "dem.npz"
            if dem_file.exists():
                dem = np.load(dem_file)
                results[region]['dem'] = {
                    'mean_elevation': round(float(np.nanmean(dem['elevation'])), 0),
                    'mean_slope': round(float(np.nanmean(dem['slope'])), 1),
                    'elevation_range': f"{np.nanmin(dem['elevation']):.0f}-{np.nanmax(dem['elevation']):.0f}m",
                }
        else:
            print(f"  Not enough overlapping NDVI years for {region}")

    # Summary comparison
    print(f"\n{'='*60}")
    print("COMPARATIVE SUMMARY - Driving Force Attribution")
    print(f"{'='*60}")
    print(f"{'Metric':<35} {'Muus':>12} {'Horqin':>12}")
    print("-" * 60)
    for key in ['precip_slope_mm_yr', 'temp_slope_c_decade']:
        m = results['muus']['climate_trends'][key]
        h = results['horqin']['climate_trends'][key]
        print(f"  {key:<33} {m:>12} {h:>12}")
    m = results['muus']['residual_attribution']['climate_contribution_pct']
    h = results['horqin']['residual_attribution']['climate_contribution_pct']
    print(f"  {'Climate contribution (%)':<33} {m:>11}% {h:>11}%")
    m = results['muus']['residual_attribution']['human_contribution_pct']
    h = results['horqin']['residual_attribution']['human_contribution_pct']
    print(f"  {'Human contribution (%)':<33} {m:>11}% {h:>11}%")

    with open(RESULTS / "tables" / "driving_force_v2.json", 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: driving_force_v2.json")


if __name__ == "__main__":
    main()
