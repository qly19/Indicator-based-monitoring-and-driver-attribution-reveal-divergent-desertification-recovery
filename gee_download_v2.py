"""
GEE数据下载 v2 - 使用 getDownloadURL + requests 下载
解决 sampleRectangle 对大区域的限制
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
SCALE = 500

REGIONS = {
    'muus': [107.33, 37.50, 111.50, 39.33],
    'horqin': [118.58, 42.35, 123.50, 45.25],
}


def download_ee_image(image, region_bounds, scale, filename):
    """Download EE image via getDownloadURL as numpy arrays."""
    region = ee.Geometry.Rectangle(region_bounds)

    url = image.getDownloadURL({
        'scale': scale,
        'region': region,
        'format': 'NPY',
        'crs': 'EPSG:4326',
    })

    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    data = np.load(io.BytesIO(resp.content), allow_pickle=True)

    # Structured array -> dict of arrays
    result = {}
    for name in data.dtype.names:
        result[name] = data[name].astype(np.float32)

    np.savez_compressed(filename, **result)
    shape = result[list(result.keys())[0]].shape
    print(f"    Saved {filename.name} {shape}")
    return result


def download_climate():
    """TerraClimate: precipitation + temperature, 2000-2023"""
    tc = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE')

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "meteorology" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[Climate] {rname}")

        for year in range(2000, 2024):
            out_file = out_dir / f"climate_{year}.npz"
            if out_file.exists():
                print(f"  {year}: skip (exists)")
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
                download_ee_image(combined, bounds, SCALE, out_file)
                print(f"  {year}: OK")
            except Exception as e:
                print(f"  {year}: FAILED - {e}")

            time.sleep(1)


def download_dem():
    """SRTM: elevation + slope"""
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
            print("  skip (exists)")
            continue

        try:
            download_ee_image(combined, bounds, SCALE, out_file)
            print("  OK")
        except Exception as e:
            print(f"  FAILED - {e}")


def download_landuse():
    """MODIS MCD12Q1 land cover, 2001-2022"""
    lc_col = ee.ImageCollection('MODIS/061/MCD12Q1')

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "landuse" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[LandUse] {rname}")

        for year in range(2001, 2023):
            out_file = out_dir / f"landcover_{year}.npz"
            if out_file.exists():
                print(f"  {year}: skip (exists)")
                continue

            img = lc_col.filter(ee.Filter.calendarRange(year, year, 'year')).first()
            lc_img = img.select('LC_Type1')

            try:
                download_ee_image(lc_img, bounds, SCALE, out_file)
                print(f"  {year}: OK")
            except Exception as e:
                print(f"  {year}: FAILED - {e}")

            time.sleep(0.5)


if __name__ == "__main__":
    print("=" * 50)
    print("开始下载 GEE 数据")
    print("=" * 50)

    print("\n>>> 1/3 TerraClimate 气象数据")
    download_climate()

    print("\n>>> 2/3 SRTM DEM")
    download_dem()

    print("\n>>> 3/3 MODIS 土地利用")
    download_landuse()

    print("\n" + "=" * 50)
    print("全部完成!")
