"""
Download MODIS NDVI annual composites (MOD13A1) for each region separately from GEE.
Uses Maximum Value Composite (MVC) for growing season (May-Oct).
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
    return {name: arr[name].astype(np.float32) for name in arr.dtype.names}


def download_ndvi():
    """Download MODIS NDVI (MOD13A1, 500m, 16-day) annual MVC for each region."""
    mod13 = ee.ImageCollection('MODIS/061/MOD13A1')

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "ndvi" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[NDVI] {rname}")

        for year in range(2000, 2024):
            out_file = out_dir / f"ndvi_{year}.npz"
            if out_file.exists():
                print(f"  {year}: skip")
                continue

            # Growing season MVC (May-Oct) - standard for dryland studies
            annual = mod13.filter(
                ee.Filter.date(f'{year}-05-01', f'{year}-10-31')
            )

            # NDVI band, scale factor 0.0001
            ndvi_mvc = annual.select('NDVI').max().multiply(0.0001)
            # Also get mean for robustness
            ndvi_mean = annual.select('NDVI').mean().multiply(0.0001)

            combined = ndvi_mvc.addBands(ndvi_mean).rename(['ndvi_mvc', 'ndvi_mean'])

            try:
                region_geom = ee.Geometry.Rectangle(bounds)
                url = combined.getDownloadURL({
                    'scale': 500,
                    'region': region_geom,
                    'format': 'NPY',
                    'crs': 'EPSG:4326',
                })
                resp = requests.get(url, timeout=300)
                resp.raise_for_status()
                data = np.load(io.BytesIO(resp.content), allow_pickle=True)
                result = structured_to_dict(data)
                np.savez_compressed(out_file, **result)
                print(f"  {year}: OK {result['ndvi_mvc'].shape}")
            except Exception as e:
                print(f"  {year}: FAILED - {e}")
            time.sleep(0.5)


def download_ndvi_lowres():
    """Fallback: download at 4km (same as climate) if 500m is too large."""
    mod13 = ee.ImageCollection('MODIS/061/MOD13A1')

    for rname, bounds in REGIONS.items():
        out_dir = DATA_DIR / "raw" / "ndvi" / rname
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[NDVI-4km] {rname}")

        for year in range(2000, 2024):
            out_file = out_dir / f"ndvi_{year}.npz"
            if out_file.exists():
                print(f"  {year}: skip")
                continue

            annual = mod13.filter(
                ee.Filter.date(f'{year}-05-01', f'{year}-10-31')
            )

            ndvi_mvc = annual.select('NDVI').max().multiply(0.0001)
            ndvi_mean = annual.select('NDVI').mean().multiply(0.0001)
            combined = ndvi_mvc.addBands(ndvi_mean).rename(['ndvi_mvc', 'ndvi_mean'])

            try:
                region_geom = ee.Geometry.Rectangle(bounds)
                url = combined.getDownloadURL({
                    'scale': 4000,
                    'region': region_geom,
                    'format': 'NPY',
                    'crs': 'EPSG:4326',
                })
                resp = requests.get(url, timeout=300)
                resp.raise_for_status()
                data = np.load(io.BytesIO(resp.content), allow_pickle=True)
                result = structured_to_dict(data)
                np.savez_compressed(out_file, **result)
                print(f"  {year}: OK {result['ndvi_mvc'].shape}")
            except Exception as e:
                print(f"  {year}: FAILED - {e}")
            time.sleep(0.5)


if __name__ == "__main__":
    print("=" * 50)
    print("MODIS NDVI Download (region-specific)")
    print("=" * 50)

    try:
        download_ndvi()
    except Exception as e:
        print(f"\n500m download failed: {e}")
        print("Falling back to 4km resolution...")
        download_ndvi_lowres()

    print("\nDone!")
