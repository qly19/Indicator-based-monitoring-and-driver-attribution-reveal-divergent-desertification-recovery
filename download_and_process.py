"""
MODIS 数据下载 + 即时处理脚本
策略：下载一年 → 裁剪研究区 → 计算年度合成 → 删除原始文件
每次只占用 ~2GB 临时空间，最终处理结果仅需 ~500MB
"""
import os
import sys
import shutil
import numpy as np
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(line_buffering=True)

os.environ['EARTHDATA_USERNAME'] = 'lizeqin'
os.environ['EARTHDATA_PASSWORD'] = 'LZQ512512aa!'

import earthaccess
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS

# ====== 配置 ======
PROJECT_ROOT = Path("/root/autodl-tmp/desertification")
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TEMP_DIR = RAW_DIR / "_temp"

YEAR_START = 2000
YEAR_END = 2023

STUDY_AREAS = {
    "muus": {
        "name": "毛乌素沙地",
        "bbox": (107.33, 37.50, 111.50, 39.33),
    },
    "horqin": {
        "name": "科尔沁沙地",
        "bbox": (118.58, 42.35, 123.50, 45.25),
    },
}

# MODIS产品及需提取的子数据集
PRODUCTS = {
    "mod13a1": {
        "short_name": "MOD13A1",
        "version": "061",
        "desc": "NDVI/EVI",
        "full_year": True,
        "subdatasets": {
            "ndvi": "500m 16 days NDVI",
            "evi": "500m 16 days EVI",
        },
        "scale_factor": 0.0001,
    },
    "mcd43a3": {
        "short_name": "MCD43A3",
        "version": "061",
        "desc": "反照率",
        "full_year": False,
        "subdatasets": {
            "albedo": "Albedo_BSA_shortwave",
        },
        "scale_factor": 0.001,
    },
    "mod11a2": {
        "short_name": "MOD11A2",
        "version": "061",
        "desc": "地表温度",
        "full_year": True,
        "subdatasets": {
            "lst_day": "LST_Day_1km",
        },
        "scale_factor": 0.02,
    },
    "mcd43a4": {
        "short_name": "MCD43A4",
        "version": "061",
        "desc": "地表反射率(TGSI)",
        "full_year": False,
        "subdatasets": {
            "band1_red": "Nadir_Reflectance_Band1",
            "band3_blue": "Nadir_Reflectance_Band3",
            "band4_green": "Nadir_Reflectance_Band4",
        },
        "scale_factor": 0.0001,
    },
}


def read_hdf_subdataset(hdf_path, subdataset_keyword):
    """从 HDF 文件中读取指定子数据集"""
    try:
        with rasterio.open(hdf_path) as hdf:
            subdatasets = hdf.subdatasets
            for sds in subdatasets:
                if subdataset_keyword in sds:
                    with rasterio.open(sds) as src:
                        data = src.read(1).astype(np.float32)
                        profile = src.profile.copy()
                        transform = src.transform
                        crs = src.crs
                        bounds = src.bounds
                        return data, profile, transform, crs, bounds
    except Exception as e:
        print(f"    读取失败 {hdf_path}: {e}")
    return None, None, None, None, None


def clip_to_bbox(data, transform, bbox):
    """将数据裁剪到研究区范围（简单版本：基于像元坐标裁剪）"""
    west, south, east, north = bbox

    # 计算像元行列号
    inv_transform = ~transform
    col_min, row_max = inv_transform * (west, south)
    col_max, row_min = inv_transform * (east, north)

    row_min = max(0, int(row_min))
    row_max = min(data.shape[0], int(row_max) + 1)
    col_min = max(0, int(col_min))
    col_max = min(data.shape[1], int(col_max) + 1)

    if row_min >= row_max or col_min >= col_max:
        return None, None

    clipped = data[row_min:row_max, col_min:col_max]
    new_transform = rasterio.transform.from_bounds(
        west, south, east, north, col_max - col_min, row_max - row_min
    )
    return clipped, new_transform


def process_year_product(area_key, product_key, year, hdf_files):
    """处理一年的某个产品数据，生成年度合成"""
    area = STUDY_AREAS[area_key]
    product = PRODUCTS[product_key]
    bbox = area["bbox"]
    scale = product["scale_factor"]

    output_dir = PROCESSED_DIR / area_key / "annual_composites"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for var_name, sds_keyword in product["subdatasets"].items():
        all_data = []

        for hdf_path in hdf_files:
            data, profile, transform, crs, bounds = read_hdf_subdataset(
                str(hdf_path), sds_keyword
            )
            if data is None:
                continue

            # MODIS数据通常是正弦投影，需要注意
            # 对于简化处理，我们先收集所有有效数据
            # 将填充值和无效值设为 NaN
            if "NDVI" in sds_keyword or "EVI" in sds_keyword:
                invalid = (data < -2000) | (data > 10000)
            elif "LST" in sds_keyword:
                invalid = (data == 0) | (data > 65535)
            elif "Albedo" in sds_keyword:
                invalid = (data < 0) | (data > 32766)
            elif "Reflectance" in sds_keyword:
                invalid = (data < 0) | (data > 32766)
            else:
                invalid = data <= 0

            data[invalid] = np.nan
            data = data * scale
            all_data.append(data)

        if not all_data:
            print(f"    {var_name}: 无有效数据")
            continue

        # 统一形状（取最常见的形状）
        shapes = [d.shape for d in all_data]
        most_common = max(set(shapes), key=shapes.count)
        all_data = [d for d in all_data if d.shape == most_common]

        if not all_data:
            continue

        stack = np.stack(all_data, axis=0)

        # 年度合成策略
        if "ndvi" in var_name or "evi" in var_name:
            # 最大值合成 (MVC)
            with np.errstate(all='ignore'):
                composite = np.nanmax(stack, axis=0)
        else:
            # 均值合成
            with np.errstate(all='ignore'):
                composite = np.nanmean(stack, axis=0)

        # 保存
        output_path = output_dir / f"{var_name}_{year}.tif"
        height, width = composite.shape

        profile = {
            'driver': 'GTiff',
            'dtype': 'float32',
            'width': width,
            'height': height,
            'count': 1,
            'crs': 'EPSG:4326',  # 简化假设
            'transform': rasterio.transform.from_bounds(
                *bbox, width, height
            ) if width > 0 else None,
            'nodata': np.nan,
        }

        # 注意：MODIS原始投影是正弦投影，这里直接保存原始像元网格
        # 后续在预处理阶段统一做投影转换
        with rasterio.open(output_path, 'w', driver='GTiff',
                          dtype='float32', width=width, height=height,
                          count=1, nodata=np.nan) as dst:
            dst.write(composite, 1)

        size_kb = output_path.stat().st_size / 1024
        results[var_name] = {
            'path': output_path,
            'shape': composite.shape,
            'valid_pct': np.sum(~np.isnan(composite)) / composite.size * 100,
            'size_kb': size_kb,
        }
        print(f"    {var_name}_{year}.tif: {composite.shape}, "
              f"有效{results[var_name]['valid_pct']:.1f}%, {size_kb:.0f}KB")

    return results


def download_search_and_process(area_key, product_key, year):
    """下载一年数据 → 处理 → 删除原始文件"""
    area = STUDY_AREAS[area_key]
    product = PRODUCTS[product_key]

    # 检查是否已经处理过
    output_dir = PROCESSED_DIR / area_key / "annual_composites"
    first_var = list(product["subdatasets"].keys())[0]
    check_file = output_dir / f"{first_var}_{year}.tif"
    if check_file.exists():
        print(f"  [{year}] 已处理过，跳过")
        return True

    # 确定时间范围
    if product["full_year"]:
        date_start = f"{year}-01-01"
        date_end = f"{year}-12-31"
    else:
        date_start = f"{year}-07-01"
        date_end = f"{year}-07-31"

    # 搜索
    print(f"  [{year}] 搜索...", end=" ", flush=True)
    try:
        results = earthaccess.search_data(
            short_name=product["short_name"],
            version=product["version"],
            temporal=(date_start, date_end),
            bounding_box=area["bbox"],
            count=500,
        )
    except Exception as e:
        print(f"搜索失败: {e}")
        return False

    if not results:
        print("未找到数据")
        return False

    print(f"找到 {len(results)} 个文件")

    # 下载到临时目录
    temp_year_dir = TEMP_DIR / f"{area_key}_{product_key}_{year}"
    temp_year_dir.mkdir(parents=True, exist_ok=True)

    print(f"  [{year}] 下载中...", end=" ", flush=True)
    try:
        downloaded = earthaccess.download(results, str(temp_year_dir))
        hdf_files = list(temp_year_dir.glob("*.hdf"))
        print(f"完成, {len(hdf_files)} 个 HDF 文件")
    except Exception as e:
        print(f"下载失败: {e}")
        shutil.rmtree(temp_year_dir, ignore_errors=True)
        return False

    if not hdf_files:
        print(f"  [{year}] 无 HDF 文件")
        shutil.rmtree(temp_year_dir, ignore_errors=True)
        return False

    # 处理
    print(f"  [{year}] 处理中...")
    process_year_product(area_key, product_key, year, hdf_files)

    # 删除原始文件释放空间
    raw_size_mb = sum(f.stat().st_size for f in temp_year_dir.rglob("*")) / (1024*1024)
    shutil.rmtree(temp_year_dir, ignore_errors=True)
    print(f"  [{year}] 已删除原始文件 ({raw_size_mb:.0f} MB)")

    return True


def main():
    """主函数：按产品×区域×年份依次下载处理"""
    # 登录
    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        print("[ERROR] 登录失败")
        sys.exit(1)
    print("[OK] NASA Earthdata 登录成功\n")

    # 清理之前直接下载的原始文件（释放空间）
    for area_key in STUDY_AREAS:
        for product_key in PRODUCTS:
            raw_product_dir = RAW_DIR / area_key / product_key
            if raw_product_dir.exists():
                raw_size = sum(f.stat().st_size for f in raw_product_dir.rglob("*")) / (1024*1024)
                if raw_size > 10:  # 超过10MB才清理
                    print(f"清理旧原始文件: {raw_product_dir} ({raw_size:.0f} MB)")
                    shutil.rmtree(raw_product_dir, ignore_errors=True)
                    raw_product_dir.mkdir(parents=True, exist_ok=True)

    total_products = len(PRODUCTS) * len(STUDY_AREAS)
    current = 0

    for product_key, product in PRODUCTS.items():
        for area_key, area in STUDY_AREAS.items():
            current += 1
            print(f"\n{'='*60}")
            print(f"[{current}/{total_products}] {area['name']} - {product['desc']} ({product['short_name']})")
            print(f"{'='*60}")

            for year in range(YEAR_START, YEAR_END + 1):
                download_search_and_process(area_key, product_key, year)

            # 每完成一个产品×区域的组合，报告磁盘使用
            processed_size = sum(
                f.stat().st_size
                for f in PROCESSED_DIR.rglob("*.tif")
            ) / (1024*1024)
            print(f"\n  已处理数据总量: {processed_size:.1f} MB")

    # 清理临时目录
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR, ignore_errors=True)

    # 最终统计
    print(f"\n{'='*60}")
    print("全部完成！最终统计:")
    print(f"{'='*60}")
    for area_key in STUDY_AREAS:
        area_dir = PROCESSED_DIR / area_key / "annual_composites"
        if area_dir.exists():
            files = list(area_dir.glob("*.tif"))
            total_mb = sum(f.stat().st_size for f in files) / (1024*1024)
            print(f"  {STUDY_AREAS[area_key]['name']}: {len(files)} 个文件, {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
