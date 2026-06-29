"""
GEE数据下载脚本 - 下载所有补充实验需要的数据
包括: TerraClimate(降水+温度), SRTM DEM, MCD12Q1土地利用
"""
import ee
import numpy as np
import os
from pathlib import Path
import time

# ============ 配置 ============
PROJECT = 'ee-zeqinli00'  # 你的项目ID
DATA_DIR = Path("/root/autodl-tmp/desertification/data")

REGIONS = {
    'muus': {
        'bounds': [107.33, 37.50, 111.50, 39.33],
        'name': '毛乌素沙地',
    },
    'horqin': {
        'bounds': [118.58, 42.35, 123.50, 45.25],
        'name': '科尔沁沙地',
    },
}

YEARS = range(2000, 2024)
SCALE = 500  # meters, match MODIS resolution


def init_ee():
    ee.Initialize(project=PROJECT)
    print(f"GEE initialized with project: {PROJECT}")


def download_image_as_numpy(image, region, scale, bands=None):
    """Download a single EE image as numpy array."""
    if bands:
        image = image.select(bands)

    # Get the image as a numpy array
    pixels = image.sampleRectangle(region=region, defaultValue=0)
    result = {}
    for band in (bands or image.bandNames().getInfo()):
        arr = np.array(pixels.get(band).getInfo())
        result[band] = arr
    return result


def download_terraclimate(region_name, bounds):
    """Download TerraClimate annual precipitation and temperature."""
    out_dir = DATA_DIR / "raw" / "meteorology" / region_name
    out_dir.mkdir(parents=True, exist_ok=True)

    region = ee.Geometry.Rectangle(bounds)
    tc = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE')

    for year in YEARS:
        out_file = out_dir / f"climate_{year}.npz"
        if out_file.exists():
            print(f"  {region_name} {year}: already exists, skipping")
            continue

        annual = tc.filter(ee.Filter.calendarRange(year, year, 'year'))

        # Annual precipitation (sum of monthly, unit: mm)
        precip = annual.select('pr').sum()
        # Annual mean temperature: (tmmx + tmmn) / 2, scale factor 0.1
        tmax = annual.select('tmmx').mean().multiply(0.1)
        tmin = annual.select('tmmn').mean().multiply(0.1)
        tmean = tmax.add(tmin).divide(2)
        # Actual evapotranspiration (mm)
        aet = annual.select('aet').sum().multiply(0.1)
        # Climate water deficit (mm)
        cwd = annual.select('def').sum().multiply(0.1)

        combined = precip.addBands(tmean).addBands(tmax).addBands(tmin).addBands(aet).addBands(cwd)
        combined = combined.rename(['precip', 'tmean', 'tmax', 'tmin', 'aet', 'cwd'])

        try:
            data = download_image_as_numpy(
                combined.reproject(crs='EPSG:4326', scale=SCALE),
                region, SCALE,
                bands=['precip', 'tmean', 'tmax', 'tmin', 'aet', 'cwd']
            )
            np.savez_compressed(out_file, **data)
            print(f"  {region_name} {year}: saved ({data['precip'].shape})")
        except Exception as e:
            print(f"  {region_name} {year}: FAILED - {e}")
            # If sampleRectangle fails (too large), use getDownloadURL
            try:
                _download_large_image(combined, region, SCALE, out_file,
                                      ['precip', 'tmean', 'tmax', 'tmin', 'aet', 'cwd'])
            except Exception as e2:
                print(f"  {region_name} {year}: retry also FAILED - {e2}")

        time.sleep(0.5)  # Rate limiting


def _download_large_image(image, region, scale, out_file, bands):
    """Fallback: download via getDownloadURL for large regions."""
    import requests, zipfile, io, rasterio

    url = image.select(bands).getDownloadURL({
        'scale': scale,
        'region': region,
        'format': 'GEO_TIFF',
        'crs': 'EPSG:4326',
    })
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()

    # Parse GeoTIFF
    with rasterio.open(io.BytesIO(resp.content)) as src:
        data = {}
        for i, band in enumerate(bands):
            data[band] = src.read(i + 1).astype(np.float32)

    np.savez_compressed(out_file, **data)
    print(f"  (via download) saved ({data[bands[0]].shape})")


def download_dem(region_name, bounds):
    """Download SRTM DEM (elevation + slope)."""
    out_dir = DATA_DIR / "raw" / "dem" / region_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "dem.npz"

    if out_file.exists():
        print(f"  {region_name} DEM: already exists, skipping")
        return

    region = ee.Geometry.Rectangle(bounds)
    srtm = ee.Image('USGS/SRTMGL1_003')
    elevation = srtm.select('elevation')
    slope = ee.Terrain.slope(srtm)
    aspect = ee.Terrain.aspect(srtm)

    combined = elevation.addBands(slope).addBands(aspect)
    combined = combined.rename(['elevation', 'slope', 'aspect'])

    try:
        data = download_image_as_numpy(
            combined.reproject(crs='EPSG:4326', scale=SCALE),
            region, SCALE,
            bands=['elevation', 'slope', 'aspect']
        )
        np.savez_compressed(out_file, **data)
        print(f"  {region_name} DEM: saved ({data['elevation'].shape})")
    except Exception as e:
        print(f"  {region_name} DEM: sampleRectangle failed ({e}), trying download...")
        _download_large_image(combined, region, SCALE, out_file,
                              ['elevation', 'slope', 'aspect'])


def download_landuse(region_name, bounds):
    """Download MODIS MCD12Q1 land cover (2001-2022)."""
    out_dir = DATA_DIR / "raw" / "landuse" / region_name
    out_dir.mkdir(parents=True, exist_ok=True)

    region = ee.Geometry.Rectangle(bounds)
    lc = ee.ImageCollection('MODIS/061/MCD12Q1')

    for year in range(2001, 2023):
        out_file = out_dir / f"landcover_{year}.npz"
        if out_file.exists():
            print(f"  {region_name} LC {year}: already exists, skipping")
            continue

        img = lc.filter(ee.Filter.calendarRange(year, year, 'year')).first()
        # LC_Type1 = IGBP classification
        lc_img = img.select('LC_Type1')

        try:
            data = download_image_as_numpy(
                lc_img.reproject(crs='EPSG:4326', scale=SCALE),
                region, SCALE,
                bands=['LC_Type1']
            )
            np.savez_compressed(out_file, **data)
            print(f"  {region_name} LC {year}: saved ({data['LC_Type1'].shape})")
        except Exception as e:
            print(f"  {region_name} LC {year}: FAILED - {e}")

        time.sleep(0.3)


def main():
    init_ee()

    for region_name, cfg in REGIONS.items():
        bounds = cfg['bounds']
        print(f"\n{'='*50}")
        print(f"下载 {cfg['name']} ({region_name}) 数据")
        print(f"{'='*50}")

        print("\n[1/3] TerraClimate 气象数据 (2000-2023)...")
        download_terraclimate(region_name, bounds)

        print(f"\n[2/3] SRTM DEM...")
        download_dem(region_name, bounds)

        print(f"\n[3/3] MODIS 土地利用 (2001-2022)...")
        download_landuse(region_name, bounds)

    print("\n" + "=" * 50)
    print("全部下载完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
