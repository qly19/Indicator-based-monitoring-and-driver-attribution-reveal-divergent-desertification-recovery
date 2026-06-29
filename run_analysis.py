"""
一键运行论文核心分析（实验1+实验2）
生成论文需要的图表和统计数据

需要的数据:
  data/processed/muus/annual_composites/muus_{year}.npy     (4, 413, 930)
  data/processed/muus/labels/muus_{year}_label.npy          (413, 930)
  data/processed/horqin/annual_composites/horqin_{year}.npy (4, 653, 1096)
  data/processed/horqin/labels/horqin_{year}_label.npy      (653, 1096)
"""
import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.analysis.desertification_stats import compute_area_stats, compute_change_matrix
from src.analysis.trend_analysis import compute_pixel_trends, summarize_trends
from src.visualization.maps import (
    plot_desert_maps_6periods, plot_area_trend,
    plot_trend_map, plot_four_indicators
)

PROJECT = Path("/root/autodl-tmp/desertification")
PROCESSED = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

AREAS = {
    "muus": {"name": "毛乌素沙地", "pixel_area": 0.25},
    "horqin": {"name": "科尔沁沙地", "pixel_area": 0.25},
}
YEARS = list(range(2000, 2024))


def check_data():
    """检查数据是否存在"""
    missing = []
    for area_key in AREAS:
        comp_dir = PROCESSED / area_key / "annual_composites"
        label_dir = PROCESSED / area_key / "labels"
        for year in YEARS:
            if not (comp_dir / f"{area_key}_{year}.npy").exists():
                missing.append(f"{area_key}/annual_composites/{area_key}_{year}.npy")
            if not (label_dir / f"{area_key}_{year}_label.npy").exists():
                missing.append(f"{area_key}/labels/{area_key}_{year}_label.npy")
    return missing


def run_experiment1():
    """实验1: 荒漠化面积统计与时空变化"""
    print("\n" + "=" * 60)
    print("实验1: 荒漠化面积统计与时空变化")
    print("=" * 60)

    all_stats = {}
    for area_key, area_info in AREAS.items():
        print(f"\n--- {area_info['name']} ---")
        labels_dir = PROCESSED / area_key / "labels"
        stats = compute_area_stats(labels_dir, area_key, YEARS, area_info["pixel_area"])
        all_stats[area_key] = stats

        # 转移矩阵
        compute_change_matrix(labels_dir, area_key, 2000, 2023)

    # 保存统计表
    with open(TABLES / "area_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    print(f"\n面积统计已保存: {TABLES / 'area_stats.json'}")

    # Fig.3: 六期荒漠化分布图
    print("\n生成图表...")
    for area_key, area_info in AREAS.items():
        labels_dir = PROCESSED / area_key / "labels"
        plot_desert_maps_6periods(
            labels_dir, area_key, area_info["name"],
            FIGURES / f"fig3_desert_maps_{area_key}.png"
        )

    # Fig.4: 面积变化趋势线
    plot_area_trend(
        all_stats["muus"], all_stats["horqin"],
        FIGURES / "fig4_area_trend.png"
    )

    # Fig.2: 四指标示例图（取2020年）
    for area_key, area_info in AREAS.items():
        comp_file = PROCESSED / area_key / "annual_composites" / f"{area_key}_2020.npy"
        if comp_file.exists():
            composite = np.load(comp_file)
            plot_four_indicators(
                composite, area_info["name"], 2020,
                FIGURES / f"fig2_indicators_{area_key}_2020.png"
            )

    return all_stats


def run_experiment2():
    """实验2: 逐像元趋势分析"""
    print("\n" + "=" * 60)
    print("实验2: NDVI 逐像元趋势分析 (Mann-Kendall)")
    print("=" * 60)

    all_trend_stats = {}

    for area_key, area_info in AREAS.items():
        print(f"\n--- {area_info['name']} ---")
        comp_dir = PROCESSED / area_key / "annual_composites"

        # 加载24年NDVI数据 (通道0)
        ndvi_series = []
        for year in YEARS:
            comp = np.load(comp_dir / f"{area_key}_{year}.npy")
            ndvi_series.append(comp[0])  # 通道0 = NDVI

        ndvi_stack = np.stack(ndvi_series, axis=0)  # (24, H, W)
        print(f"  NDVI 时间序列: {ndvi_stack.shape}")

        # 趋势分析
        print("  计算 Mann-Kendall 趋势...")
        trend_results = compute_pixel_trends(ndvi_stack)

        # 统计
        stats = summarize_trends(trend_results["trend_map"],
                                  trend_results["slope_map"],
                                  area_info["name"])
        all_trend_stats[area_key] = stats

        # 保存中间结果
        np.savez_compressed(
            RESULTS / "predictions" / f"trend_{area_key}.npz",
            **trend_results
        )
        print(f"  趋势结果已保存: trend_{area_key}.npz")

        # Fig.5: 趋势图
        plot_trend_map(
            trend_results, area_info["name"],
            FIGURES / f"fig5_trend_{area_key}.png"
        )

    # 保存统计
    with open(TABLES / "trend_stats.json", "w") as f:
        json.dump(all_trend_stats, f, indent=2, ensure_ascii=False)

    return all_trend_stats


def generate_paper_text(area_stats, trend_stats):
    """根据实验结果生成论文文字"""
    print("\n" + "=" * 60)
    print("论文结果文字（可直接复制到论文中）")
    print("=" * 60)

    for area_key, area_info in AREAS.items():
        name = area_info["name"]
        stats = area_stats[area_key]

        if len(stats) < 2:
            continue

        # 起止年份对比
        s0 = stats[0]
        s_end = stats[-1]
        year0 = s0["year"]
        year_end = s_end["year"]

        # 轻度变化（好转指标）
        light_change = s_end["class_1_pct"] - s0["class_1_pct"]
        moderate_change = s_end["class_2_pct"] - s0["class_2_pct"]
        severe_change = s_end["class_3_pct"] - s0["class_3_pct"]

        print(f"\n--- {name} ---")
        print(f"{year0}-{year_end}年间，{name}荒漠化格局发生了显著变化。")
        print(f"轻度荒漠化面积占比从{s0['class_1_pct']:.1f}%"
              f"{'增加' if light_change > 0 else '减少'}至{s_end['class_1_pct']:.1f}%"
              f"（变化{light_change:+.1f}个百分点），")
        print(f"中度荒漠化从{s0['class_2_pct']:.1f}%"
              f"{'增加' if moderate_change > 0 else '减少'}至{s_end['class_2_pct']:.1f}%"
              f"（变化{moderate_change:+.1f}个百分点），")
        print(f"重度荒漠化从{s0['class_3_pct']:.1f}%"
              f"{'增加' if severe_change > 0 else '减少'}至{s_end['class_3_pct']:.1f}%"
              f"（变化{severe_change:+.1f}个百分点）。")

        if area_key in trend_stats:
            ts = trend_stats[area_key]
            print(f"\nMann-Kendall趋势检验表明，{ts['sig_improve_pct']:.1f}%的像元呈显著好转趋势"
                  f"（p<0.05），{ts['sig_degrade_pct']:.1f}%呈显著恶化趋势，"
                  f"其余{100-ts['sig_improve_pct']-ts['sig_degrade_pct']:.1f}%无显著变化趋势。"
                  f"NDVI年均变化速率（Sen's slope）为{ts['mean_slope']:.6f}/年。")


def main():
    # 检查数据
    print("检查数据...")
    missing = check_data()
    if missing:
        print(f"\n[错误] 缺少 {len(missing)} 个数据文件！")
        print("请上传以下目录到服务器:")
        print("  /Volumes/WD_BLACK/.../muus/annual_composites/ → data/processed/muus/annual_composites/")
        print("  /Volumes/WD_BLACK/.../muus/labels/            → data/processed/muus/labels/")
        print("  /Volumes/WD_BLACK/.../horqin/annual_composites/→ data/processed/horqin/annual_composites/")
        print("  /Volumes/WD_BLACK/.../horqin/labels/          → data/processed/horqin/labels/")
        print(f"\n前5个缺失文件: {missing[:5]}")
        sys.exit(1)

    print("数据检查通过！\n")

    # 实验1
    area_stats = run_experiment1()

    # 实验2
    trend_stats = run_experiment2()

    # 生成论文文字
    generate_paper_text(area_stats, trend_stats)

    print(f"\n{'='*60}")
    print("全部分析完成！")
    print(f"图表保存在: {FIGURES}")
    print(f"数据保存在: {TABLES}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
