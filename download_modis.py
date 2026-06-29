"""
MODIS 数据自动下载脚本
使用 earthaccess 库从 NASA Earthdata 下载 MODIS 产品

使用方法:
  python download_modis.py --username YOUR_USERNAME --password YOUR_PASSWORD

或者先设置环境变量:
  export EARTHDATA_USERNAME=YOUR_USERNAME
  export EARTHDATA_PASSWORD=YOUR_PASSWORD
  python download_modis.py
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

try:
    import earthaccess
except ImportError:
    print("请先安装 earthaccess: pip install earthaccess")
    sys.exit(1)

# 项目配置
PROJECT_ROOT = Path("/root/autodl-tmp/desertification")
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# 研究区范围
STUDY_AREAS = {
    "muus": {
        "name": "毛乌素沙地",
        "bbox": (107.33, 37.50, 111.50, 39.33),  # (west, south, east, north)
    },
    "horqin": {
        "name": "科尔沁沙地",
        "bbox": (118.58, 42.35, 123.50, 45.25),
    },
}

# MODIS 产品列表
PRODUCTS = [
    {
        "key": "mod13a1",
        "short_name": "MOD13A1",
        "version": "061",
        "desc": "NDVI/EVI 植被指数",
        "full_year": True,
    },
    {
        "key": "mcd43a3",
        "short_name": "MCD43A3",
        "version": "061",
        "desc": "地表反照率",
        "full_year": False,  # 仅7月
    },
    {
        "key": "mod11a2",
        "short_name": "MOD11A2",
        "version": "061",
        "desc": "地表温度 LST",
        "full_year": True,
    },
    {
        "key": "mcd43a4",
        "short_name": "MCD43A4",
        "version": "061",
        "desc": "地表反射率 (TGSI)",
        "full_year": False,  # 仅7月
    },
]


def login(username=None, password=None):
    """登录 NASA Earthdata"""
    # 优先使用传入的参数，其次使用环境变量
    u = username or os.environ.get("EARTHDATA_USERNAME", "")
    p = password or os.environ.get("EARTHDATA_PASSWORD", "")
    if u and p:
        os.environ["EARTHDATA_USERNAME"] = u
        os.environ["EARTHDATA_PASSWORD"] = p

    auth = earthaccess.login(strategy="environment")
    if auth.authenticated:
        print("[OK] NASA Earthdata 登录成功")
        return auth

    print("[ERROR] 登录失败！请检查用户名和密码")
    sys.exit(1)


def search_and_download(product, area_key, area_info, year_start=2000, year_end=2023):
    """搜索并下载指定产品的数据"""
    short_name = product["short_name"]
    desc = product["desc"]
    bbox = area_info["bbox"]
    area_name = area_info["name"]
    output_dir = RAW_DIR / area_key / product["key"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # 按年下载，避免单次搜索结果过多
    for year in range(year_start, year_end + 1):
        if product["full_year"]:
            date_start = f"{year}-01-01"
            date_end = f"{year}-12-31"
        else:
            # 仅下载7月数据
            date_start = f"{year}-07-01"
            date_end = f"{year}-07-31"

        year_dir = output_dir / str(year)
        year_dir.mkdir(exist_ok=True)

        # 检查是否已下载过
        existing = list(year_dir.glob("*.hdf")) + list(year_dir.glob("*.nc")) + list(year_dir.glob("*.tif"))
        if len(existing) > 0:
            print(f"  [{year}] 已有 {len(existing)} 个文件，跳过")
            continue

        print(f"  [{year}] 搜索 {short_name} ({area_name})...", end=" ", flush=True)

        try:
            results = earthaccess.search_data(
                short_name=short_name,
                version=product["version"],
                temporal=(date_start, date_end),
                bounding_box=bbox,
                count=500,
            )
            n = len(results)
            if n == 0:
                print("未找到数据")
                continue

            print(f"找到 {n} 个文件，开始下载...")
            earthaccess.download(results, str(year_dir))
            downloaded = list(year_dir.glob("*"))
            print(f"  [{year}] 下载完成: {len(downloaded)} 个文件")

        except Exception as e:
            print(f"出错: {e}")
            continue


def download_all(username=None, password=None, areas=None, products_filter=None,
                 year_start=2000, year_end=2023):
    """下载所有数据"""
    login(username, password)

    if areas is None:
        areas = list(STUDY_AREAS.keys())
    if products_filter is None:
        products_filter = [p["key"] for p in PRODUCTS]

    total = len(areas) * len(products_filter)
    current = 0

    for area_key in areas:
        area_info = STUDY_AREAS[area_key]
        for product in PRODUCTS:
            if product["key"] not in products_filter:
                continue
            current += 1
            print(f"\n{'='*60}")
            print(f"[{current}/{total}] {area_info['name']} - {product['desc']} ({product['short_name']})")
            print(f"{'='*60}")
            search_and_download(product, area_key, area_info, year_start, year_end)

    print(f"\n{'='*60}")
    print("全部下载任务完成！")
    print(f"数据目录: {RAW_DIR}")
    print(f"{'='*60}")

    # 统计下载结果
    print("\n下载统计:")
    for area_key in areas:
        area_name = STUDY_AREAS[area_key]["name"]
        for product in PRODUCTS:
            if product["key"] not in products_filter:
                continue
            d = RAW_DIR / area_key / product["key"]
            files = list(d.rglob("*.hdf")) + list(d.rglob("*.nc")) + list(d.rglob("*.tif"))
            total_size_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
            print(f"  {area_name}/{product['key']}: {len(files)} 文件, {total_size_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description="MODIS 数据自动下载")
    parser.add_argument("--username", "-u", help="NASA Earthdata 用户名")
    parser.add_argument("--password", "-p", help="NASA Earthdata 密码")
    parser.add_argument("--area", "-a", choices=["muus", "horqin", "all"], default="all",
                        help="研究区选择 (默认: all)")
    parser.add_argument("--product", choices=["mod13a1", "mcd43a3", "mod11a2", "mcd43a4", "all"],
                        default="all", help="MODIS 产品选择 (默认: all)")
    parser.add_argument("--year-start", type=int, default=2000, help="起始年份 (默认: 2000)")
    parser.add_argument("--year-end", type=int, default=2023, help="结束年份 (默认: 2023)")
    parser.add_argument("--test", action="store_true",
                        help="测试模式: 仅下载 2020 年毛乌素 MOD13A1，验证连接是否正常")

    args = parser.parse_args()

    if args.test:
        print("=== 测试模式：下载 2020 年毛乌素 MOD13A1 ===")
        download_all(
            username=args.username,
            password=args.password,
            areas=["muus"],
            products_filter=["mod13a1"],
            year_start=2020,
            year_end=2020,
        )
        return

    areas = None if args.area == "all" else [args.area]
    products_filter = None if args.product == "all" else [args.product]

    download_all(
        username=args.username,
        password=args.password,
        areas=areas,
        products_filter=products_filter,
        year_start=args.year_start,
        year_end=args.year_end,
    )


if __name__ == "__main__":
    main()
