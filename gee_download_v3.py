"""
GEE数据下载 v3 - 分块下载大区域
TerraClimate用原始分辨率(~4km), DEM和LandUse用500m分块
"""
import ee
import numpy as np
import requests
import io
import time
from pathlib import Path

ee.Initialize(project='ee-zeqinli00')
print("GEE initialized!")

DATA_DIR = Path("/root/autodl-tmp/desertification/data")

REGIONS = {
    'muus': [107.33, 37.50, 111.50, 39.33],
    'horqin': [118.58, 42.35, 123.50, 45.25],
}


def download_npy(image, bounds, scale):
    """Download EE image as numpy structured array."""
    region = ee.Geometry.Rectangle(bounds)
    url = image.getDownloadURL({
        'scale': scale,
        'region': region,
        'format': 'NPY',
        'crs': 'EPSG:4326',
    })
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    return np.load(io.BytesIO(resp.content), allow_pickle=True)


def structured_to_dict(arr):
    """Convert numpy structured array to dict of float32 arrays."""
    return {name: arr[name].astype(np.float32) for name in arr.dtype.names}


def download_in_tiles(image, bounds, scale, tile_deg=1.0):
    """Download large region by splitting into tiles and stitching."""
    x0, y0, x1, y1 = bounds
    tiles_x = int(np.ceil((x1 - x0) / tile_deg))
    tiles_y = int(np.ceil((y1 - y0) / tile_deg))

    all_rows = []
    for iy in range(tiles_y):
        row_tiles = []
        for ix in range(tiles_x):
            tx0 = x0 + ix * tile_deg
            ty0 = y0 + iy * tile_deg
            tx1 = min(tx0 + tile_deg, x1)
            ty1 = min(ty0 + tile_deg, y1)

            data = download_npy(image, [tx0, ty0, tx1, ty1], scale)
            row_tiles.append(structured_to_dict(data))
            time.sleep(0.3)

        # Stitch horizontally
        bands = list(row_tiles[0].keys())
        row_merged = {}
        for b in bands:
            row_merged[b] = np.concatenate([t[b] for t in row_tiles], axis=1)
        all_rows.append(row_merged)

    # Stitch vertically (note: GEE returns top-to-bottom, so reverse)
    bands = list(all_rows[0].keys())
    result = {}
    for b in bands:
        result[b] = np.concatenate([r[b] for r in all_rows], axis=0)
    return result


# ============================================================
# 1. TerraClimate (native ~4km resolution, no tiling needed)
# ============================================================
def download_climate():
    tc = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE')

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "meteorology" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[Climate] {rname}")

        for year in range(2000, 2024):
            out_file = out_dir / f"climate_{year}.npz"
            if out_file.exists():
                print(f"  {year}: skip")
                continue

            annual = tc.filter(ee.Filter.calendarRange(year, year, 'year'))
            precip = annual.select('pr').sum()
            tmax = annual.select('tmmx').mean().multiply(0.1)
            tmin = annual.select('tmmn').mean().multiply(0.1)
            tmean = tmax.add(tmin).divide(2)
            aet = annual.select('aet').sum().multiply(0.1)

            combined = precip.addBands(tmean).addBands(aet)
            combined = combined.rename(['precip', 'tmean', 'aet'])

            try:
                # TerraClimate native is ~4km, download at 4000m
                data = download_npy(combined, bounds, 4000)
                result = structured_to_dict(data)
                np.savez_compressed(out_file, **result)
                print(f"  {year}: OK {result['precip'].shape}")
            except Exception as e:
                print(f"  {year}: FAILED - {e}")
            time.sleep(0.5)


# ============================================================
# 2. SRTM DEM (30m native, download at 500m with tiles)
# ============================================================
def download_dem():
    srtm = ee.Image('USGS/SRTMGL1_003')
    elev = srtm.select('elevation')
    slope = ee.Terrain.slope(srtm)
    combined = elev.addBands(slope).rename(['elevation', 'slope'])

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "dem" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "dem.npz"
        print(f"\n[DEM] {rname}")

        if out_file.exists():
            print("  skip")
            return

        try:
            result = download_in_tiles(combined, bounds, scale=500, tile_deg=1.0)
            np.savez_compressed(out_file, **result)
            print(f"  OK {result['elevation'].shape}")
        except Exception as e:
            print(f"  FAILED - {e}")


# ============================================================
# 3. MODIS Land Cover (500m, with tiles)
# ============================================================
def download_landuse():
    lc_col = ee.ImageCollection('MODIS/061/MCD12Q1')

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "landuse" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[LandUse] {rname}")

        # Only download a few key years to save time
        key_years = [2001, 2005, 2010, 2015, 2020, 2022]
        for year in key_years:
            out_file = out_dir / f"landcover_{year}.npz"
            if out_file.exists():
                print(f"  {year}: skip")
                continue

            img = lc_col.filter(ee.Filter.calendarRange(year, year, 'year')).first()
            lc_img = img.select('LC_Type1')

            try:
                result = download_in_tiles(lc_img, bounds, scale=500, tile_deg=1.0)
                np.savez_compressed(out_file, **result)
                print(f"  {year}: OK {result['LC_Type1'].shape}")
            except Exception as e:
                print(f"  {year}: FAILED - {e}")
            time.sleep(0.5)


if __name__ == "__main__":
    print("=" * 50)
    print("GEE 数据下载 (分块模式)")
    print("=" * 50)

    download_climate()
    download_dem()
    download_landuse()

    print("\n全部完成!")
