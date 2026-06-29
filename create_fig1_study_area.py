#!/usr/bin/env python3
"""
Create Fig1: Study area location map for desertification paper.
Pure matplotlib approach with embedded China boundary coordinates.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, ConnectionPatch, FancyArrowPatch
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe
import numpy as np

# Font settings
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 9
plt.rcParams['axes.linewidth'] = 0.6
plt.rcParams['mathtext.fontset'] = 'dejavuserif'

# Study area coordinates
muus = {'lon': [107.33, 111.50], 'lat': [37.50, 39.33]}
horqin = {'lon': [118.58, 123.50], 'lat': [42.35, 45.25]}

# ============================================================
# Simplified China boundary outline (mainland + Hainan)
# These are approximate vertices tracing China's national border
# ============================================================
china_mainland = np.array([
    # Southwest - starting from western Xinjiang going south
    [73.6, 39.4], [74.8, 37.1], [76.0, 35.8], [77.8, 35.4],
    [78.7, 34.3], [78.9, 33.4], [79.3, 32.5], [79.1, 31.0],
    [80.2, 30.7], [81.0, 30.4], [82.5, 29.7], [84.0, 28.6],
    [85.6, 28.2], [87.0, 27.8], [88.1, 27.9], [89.0, 28.3],
    [90.4, 28.1], [92.0, 27.7], [93.0, 28.0], [94.5, 28.6],
    [95.5, 29.1], [96.2, 28.5], [97.3, 28.0], [97.8, 27.6],
    [98.4, 27.5], [98.7, 25.9], [98.2, 24.1], [97.6, 23.9],
    [98.7, 23.2], [99.0, 22.0], [99.4, 21.5], [100.1, 21.2],
    [101.1, 21.8], [101.8, 22.4], [102.2, 22.4], [103.0, 22.4],
    [104.0, 22.7], [105.6, 23.1], [106.1, 22.9], [106.6, 22.2],
    [107.0, 21.6], [107.6, 21.6], [108.1, 21.5], [108.5, 21.0],
    # South coast
    [109.1, 20.6], [109.7, 21.4], [110.3, 20.8], [110.5, 20.1],
    [111.0, 20.7], [111.8, 21.5], [112.5, 21.8], [113.0, 22.1],
    [113.5, 22.2], [114.1, 22.5], [114.3, 22.6],
    # Southeast coast
    [115.0, 22.8], [115.5, 23.0], [116.0, 23.2], [116.6, 23.7],
    [117.2, 23.6], [118.0, 24.5], [118.4, 24.5], [119.0, 25.3],
    [119.5, 25.5], [120.0, 26.2], [119.9, 27.0], [120.5, 27.5],
    [121.0, 28.0], [121.5, 29.0], [122.0, 29.5], [122.2, 30.0],
    [122.0, 30.8], [121.7, 31.0], [121.4, 31.5], [121.2, 31.8],
    # East coast
    [121.8, 32.0], [121.0, 32.5], [120.6, 33.2], [120.3, 33.8],
    [120.0, 34.3], [119.7, 34.8], [119.2, 34.8], [119.4, 35.1],
    [119.8, 35.5], [120.2, 36.0], [120.7, 36.6], [121.3, 36.8],
    [121.8, 37.0], [122.3, 37.4], [122.6, 37.1], [122.5, 37.4],
    # Shandong peninsula
    [122.2, 37.5], [121.8, 37.6], [121.2, 37.6], [120.7, 37.8],
    [120.3, 38.0], [119.8, 38.3], [119.5, 38.2],
    # Bohai
    [118.8, 38.1], [118.0, 38.3], [117.7, 38.0], [117.5, 37.8],
    [117.7, 37.4], [117.4, 37.0], [117.0, 36.6],
    [116.6, 36.8], [116.0, 36.3], [115.5, 36.0], [115.3, 36.6],
    [114.8, 37.0], [114.3, 37.6], [113.6, 38.2], [113.0, 39.0],
    # Hebei coast / Bohai
    [117.6, 38.2], [117.8, 38.7], [117.5, 39.0],
    [118.0, 39.2], [118.8, 39.6], [119.3, 39.5], [119.7, 39.3],
    # Liaodong
    [120.0, 39.6], [120.5, 40.0], [120.8, 40.1], [121.0, 40.0],
    [121.2, 39.6], [121.5, 39.4], [121.7, 39.3], [122.0, 39.6],
    [121.6, 40.0], [121.2, 40.5], [121.0, 40.8],
    # Northeast coast
    [121.5, 41.0], [122.0, 40.8], [122.5, 40.6], [122.8, 40.5],
    [123.2, 40.0], [123.7, 39.8], [124.3, 40.0], [124.5, 40.1],
    [124.9, 40.5], [125.5, 40.8],
    # North Korea border / Yalu river
    [126.0, 41.0], [126.5, 41.3], [127.0, 41.5], [127.5, 41.5],
    [128.0, 41.4], [128.3, 41.6], [128.8, 42.0],
    # Russia/DPRK tripoint and northeast
    [129.5, 42.4], [129.9, 42.7], [130.5, 42.5], [130.6, 42.7],
    [131.0, 43.0], [131.3, 43.4], [131.0, 44.0], [131.5, 44.5],
    [131.5, 44.9], [131.2, 45.2], [133.0, 45.1], [133.5, 45.4],
    [134.0, 46.3], [134.5, 47.0], [134.8, 47.7], [134.2, 48.4],
    [133.5, 48.1], [132.5, 47.7], [131.0, 47.7],
    [130.5, 48.6], [130.2, 48.9], [129.5, 49.4],
    [128.7, 49.6], [127.5, 49.8], [127.5, 50.2],
    [126.9, 51.3], [126.0, 51.5], [125.0, 53.2],
    [123.6, 53.5], [122.0, 53.3],
    # Northeast to northwest border
    [121.0, 53.0], [120.0, 52.6],
    [120.5, 52.0], [120.1, 51.5], [119.2, 50.1],
    [117.8, 49.5], [116.7, 49.8],
    [115.5, 48.0], [116.0, 47.0], [116.6, 46.8],
    [117.4, 46.6], [117.8, 47.0], [118.5, 47.9],
    [119.9, 46.7], [119.7, 46.0], [118.9, 45.4],
    [117.5, 44.5], [116.2, 43.9], [115.3, 43.0],
    [114.5, 42.3], [113.5, 42.0], [112.5, 42.2],
    [111.5, 43.4], [111.0, 43.3], [110.5, 42.8],
    [110.0, 42.6],
    # Mongolia border
    [109.3, 42.5], [108.8, 42.4], [107.5, 42.4],
    [106.8, 42.1], [105.0, 41.6], [104.5, 41.9],
    [103.5, 41.9], [102.0, 42.2], [100.8, 42.6],
    [99.5, 42.6], [97.2, 42.8], [96.4, 42.7],
    [95.9, 43.2], [95.4, 44.3], [94.7, 44.3],
    [93.5, 44.9], [92.0, 45.0], [91.0, 45.2],
    [90.7, 45.7], [91.0, 46.6], [90.9, 47.9],
    [90.0, 47.7], [89.0, 48.0], [88.0, 48.6],
    [87.3, 49.1],
    # Kazakhstan/Russia border
    [86.8, 49.1], [85.8, 48.5], [85.5, 47.1],
    [83.0, 47.2], [82.5, 45.5], [82.0, 45.5],
    [80.1, 45.0], [80.0, 44.8], [80.4, 43.0],
    [80.2, 42.2], [79.9, 42.0],
    # Western border
    [78.5, 41.5], [76.9, 41.0], [76.0, 40.5], [75.5, 40.5],
    [74.8, 40.0], [73.6, 39.4],
])

# Hainan Island
hainan = np.array([
    [110.0, 20.0], [110.3, 19.2], [110.7, 18.6], [110.3, 18.2],
    [109.5, 18.2], [108.7, 18.5], [108.6, 19.3], [109.1, 19.7],
    [109.6, 19.9], [110.0, 20.0],
])

# Taiwan
taiwan = np.array([
    [121.5, 25.3], [121.8, 24.5], [121.5, 23.5], [121.0, 23.0],
    [120.5, 22.5], [120.2, 22.8], [120.3, 23.5], [120.7, 24.5],
    [121.0, 25.0], [121.5, 25.3],
])

# South China Sea islands indicator (nine-dash line box)
scs_box = np.array([
    [108.0, 20.0], [108.0, 16.5], [110.0, 12.0],
    [113.0, 6.0], [116.0, 5.0], [118.0, 8.0],
    [117.0, 12.0], [116.0, 16.0], [115.0, 17.0],
    [113.0, 18.0], [110.0, 20.0],
])

# ============================================================
# Create figure
# ============================================================
fig = plt.figure(figsize=(7.5, 5.5), dpi=300)

# Background color for ocean
fig.patch.set_facecolor('white')

# === Main map of China ===
ax_main = fig.add_axes([0.06, 0.06, 0.58, 0.90])
ax_main.set_xlim(72, 137)
ax_main.set_ylim(16, 55)
ax_main.set_aspect('equal')

# Ocean background
ax_main.set_facecolor('#dce9f5')

# Fill China with land color
ax_main.fill(china_mainland[:, 0], china_mainland[:, 1], facecolor='#f0efe7',
             edgecolor='#333333', linewidth=0.8, zorder=2)
ax_main.fill(hainan[:, 0], hainan[:, 1], facecolor='#f0efe7',
             edgecolor='#333333', linewidth=0.8, zorder=2)
ax_main.fill(taiwan[:, 0], taiwan[:, 1], facecolor='#f0efe7',
             edgecolor='#333333', linewidth=0.8, zorder=2)

# South China Sea inset box (small box in lower right of main map)
scs_inset_x = [126, 135, 135, 126, 126]
scs_inset_y = [16.5, 16.5, 27, 27, 16.5]
ax_main.plot(scs_inset_x, scs_inset_y, 'k-', linewidth=0.5, zorder=4)
# Nine-dash line simplified
ndl_lons = [112, 112, 115, 117, 117, 115, 112, 110, 109]
ndl_lats = [20.5, 17, 14, 10, 7, 5, 8, 12, 16]
for i in range(len(ndl_lons) - 1):
    mid_lon = (ndl_lons[i] + ndl_lons[i+1]) / 2
    mid_lat = (ndl_lats[i] + ndl_lats[i+1]) / 2
    # Scale to SCS inset box
    sx = 126 + (mid_lon - 105) / (120 - 105) * 9
    sy = 16.5 + (mid_lat - 3) / (22 - 3) * 10.5
    ax_main.plot(sx, sy, 'k-', marker='|', markersize=2, linewidth=0, zorder=4)

# Neighboring countries - light gray fill (simplified outlines)
# Mongolia (simplified)
mongolia = np.array([
    [87.8, 49.2], [90.0, 50.3], [92.5, 50.8], [95.0, 50.0],
    [97.4, 50.8], [98.2, 50.4], [98.0, 49.7], [100.2, 49.3],
    [102.3, 49.0], [105.0, 50.3], [107.0, 49.8], [108.5, 49.3],
    [110.5, 49.2], [112.0, 49.5], [114.0, 50.0], [115.6, 48.0],
    [116.7, 49.8], [117.8, 49.5], [119.2, 50.1], [120.1, 51.5],
    [120.5, 52.0], [120.0, 52.6], [117.5, 54.0], [115.0, 53.5],
    [112.0, 52.0], [110.0, 51.5], [108.0, 50.0], [105.0, 51.0],
    [102.0, 51.5], [100.0, 52.0], [97.0, 51.0], [95.0, 51.5],
    [92.0, 51.0], [89.0, 50.5], [87.8, 49.2]
])
ax_main.fill(mongolia[:, 0], mongolia[:, 1], facecolor='#e8e8e0',
             edgecolor='#999999', linewidth=0.3, zorder=1)

# Grid lines
for lon in np.arange(75, 140, 10):
    ax_main.axvline(lon, color='gray', linewidth=0.2, linestyle='--', alpha=0.5, zorder=1)
for lat in np.arange(20, 55, 5):
    ax_main.axhline(lat, color='gray', linewidth=0.2, linestyle='--', alpha=0.5, zorder=1)

# Tick labels
ax_main.set_xticks(np.arange(80, 140, 10))
ax_main.set_xticklabels([f'{x}\u00b0E' for x in np.arange(80, 140, 10)], fontsize=7)
ax_main.set_yticks(np.arange(20, 55, 5))
ax_main.set_yticklabels([f'{y}\u00b0N' for y in np.arange(20, 55, 5)], fontsize=7)
ax_main.tick_params(length=3, width=0.5, direction='out')

# Draw study area rectangles on main map
for area, color, name in [(muus, '#e63946', 'Mu Us\nSandy Land'),
                           (horqin, '#2a9d8f', 'Horqin\nSandy Land')]:
    lon0, lon1 = area['lon']
    lat0, lat1 = area['lat']
    rect = Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0,
                      linewidth=2.0, edgecolor=color, facecolor=color, alpha=0.25, zorder=5)
    ax_main.add_patch(rect)
    rect_b = Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0,
                        linewidth=2.0, edgecolor=color, facecolor='none', zorder=6)
    ax_main.add_patch(rect_b)

# Labels on main map - positioned below each rectangle
ax_main.text(109.4, 36.2, 'Mu Us\nSandy Land', fontsize=6.5, fontweight='bold',
             color='#e63946', ha='center', va='top', zorder=7,
             path_effects=[pe.withStroke(linewidth=2, foreground='white')])
ax_main.text(121.0, 46.0, 'Horqin\nSandy Land', fontsize=6.5, fontweight='bold',
             color='#2a9d8f', ha='center', va='bottom', zorder=7,
             path_effects=[pe.withStroke(linewidth=2, foreground='white')])

# "CHINA" label
ax_main.text(100, 34, 'CHINA', fontsize=16, fontweight='bold', color='#888888',
             ha='center', va='center', zorder=3, alpha=0.35, fontstyle='italic')

# Scale bar
scale_lon, scale_lat = 76, 19
ax_main.plot([scale_lon, scale_lon + 10], [scale_lat, scale_lat], 'k-',
             linewidth=1.5, zorder=7)
ax_main.plot([scale_lon, scale_lon], [scale_lat - 0.4, scale_lat + 0.4], 'k-',
             linewidth=1, zorder=7)
ax_main.plot([scale_lon + 10, scale_lon + 10], [scale_lat - 0.4, scale_lat + 0.4], 'k-',
             linewidth=1, zorder=7)
# At ~35N, 10 degrees longitude ~ 910 km
ax_main.text(scale_lon + 5, scale_lat - 1.2, '1000 km', fontsize=5.5, ha='center', zorder=7)

# North arrow
arrow_x, arrow_y = 134, 53
ax_main.annotate('N', xy=(arrow_x, arrow_y + 0.3), fontsize=9, fontweight='bold',
                 ha='center', va='bottom', zorder=7)
ax_main.annotate('', xy=(arrow_x, arrow_y), xytext=(arrow_x, arrow_y - 3),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.5), zorder=7)

# Some major rivers (simplified Yellow River and Yangtze)
yellow_river = np.array([
    [96.0, 35.0], [98.0, 34.0], [100.0, 34.5], [101.0, 35.5],
    [103.0, 36.0], [104.0, 36.5], [105.0, 37.0], [106.0, 37.5],
    [107.0, 38.0], [108.0, 38.5], [109.5, 40.0], [110.5, 40.5],
    [111.0, 40.0], [111.5, 39.0], [112.0, 38.0], [113.0, 37.0],
    [114.0, 36.5], [115.0, 36.0], [116.0, 35.5], [117.0, 35.0],
    [118.0, 37.5], [119.0, 37.5],
])
ax_main.plot(yellow_river[:, 0], yellow_river[:, 1], color='#7fb3d8',
             linewidth=0.8, zorder=2.5, alpha=0.7)

yangtze = np.array([
    [92.0, 33.5], [94.0, 33.0], [96.0, 33.5], [98.0, 32.0],
    [99.0, 29.0], [100.5, 27.0], [102.0, 27.0], [103.0, 28.5],
    [104.5, 29.0], [106.0, 29.5], [107.5, 30.0], [108.5, 30.5],
    [110.0, 30.5], [111.5, 30.3], [113.0, 30.5], [114.5, 30.5],
    [116.0, 30.0], [117.5, 30.5], [118.5, 31.0], [119.5, 31.5],
    [120.5, 31.5], [121.5, 31.3],
])
ax_main.plot(yangtze[:, 0], yangtze[:, 1], color='#7fb3d8',
             linewidth=0.8, zorder=2.5, alpha=0.7)

# River labels
ax_main.text(115.5, 37.0, 'Yellow R.', fontsize=5, color='#5a9bc7',
             fontstyle='italic', rotation=-5, zorder=3,
             path_effects=[pe.withStroke(linewidth=1, foreground='white')])
ax_main.text(113.0, 29.0, 'Yangtze R.', fontsize=5, color='#5a9bc7',
             fontstyle='italic', rotation=-3, zorder=3,
             path_effects=[pe.withStroke(linewidth=1, foreground='white')])

# Beijing marker
ax_main.plot(116.4, 39.9, 'k*', markersize=6, zorder=7)
ax_main.text(115.0, 40.8, 'Beijing', fontsize=5.5, ha='center', zorder=7,
             path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])

# === Inset 1: Mu Us Sandy Land ===
ax_muus = fig.add_axes([0.61, 0.52, 0.37, 0.44])
ax_muus.set_xlim(106.0, 112.5)
ax_muus.set_ylim(36.5, 40.5)
ax_muus.set_aspect('equal')
ax_muus.set_facecolor('#f5f4ee')

# Province boundaries in Mu Us area (simplified)
# Inner Mongolia / Shaanxi border (Great Wall line area)
ax_muus.plot([107.0, 108.0, 109.0, 110.0, 111.0, 111.5],
             [39.2, 39.0, 39.0, 39.0, 39.3, 39.5],
             color='#bbbbbb', linewidth=0.6, linestyle='-', zorder=2)
# Shaanxi / Ningxia border
ax_muus.plot([106.5, 107.0, 107.5, 107.3, 106.7],
             [39.5, 39.2, 38.5, 37.5, 37.0],
             color='#bbbbbb', linewidth=0.6, linestyle='-', zorder=2)
# Shaanxi / Gansu border
ax_muus.plot([106.5, 107.0, 107.5, 108.0, 108.5, 109.0],
             [37.5, 37.0, 36.5, 36.5, 36.8, 37.0],
             color='#bbbbbb', linewidth=0.6, linestyle='-', zorder=2)
# Shanxi border
ax_muus.plot([110.5, 111.0, 111.5, 112.0, 112.5],
             [39.5, 39.0, 38.5, 38.0, 37.5],
             color='#bbbbbb', linewidth=0.6, linestyle='-', zorder=2)

# Yellow River through the region
muus_yr = np.array([
    [106.5, 37.5], [107.0, 38.0], [107.5, 38.5], [108.0, 39.0],
    [108.5, 39.5], [109.0, 39.8], [109.5, 40.0], [110.0, 40.2],
    [110.5, 40.0], [111.0, 39.5], [111.5, 39.0], [112.0, 38.5],
    [112.5, 38.0],
])
ax_muus.plot(muus_yr[:, 0], muus_yr[:, 1], color='#5a9bc7', linewidth=1.2,
             zorder=3, alpha=0.8)
ax_muus.text(108.0, 39.6, 'Yellow River', fontsize=5, color='#5a9bc7',
             fontstyle='italic', rotation=50, zorder=4,
             path_effects=[pe.withStroke(linewidth=1.2, foreground='white')])

# Study area rectangle
rect = Rectangle((muus['lon'][0], muus['lat'][0]),
                  muus['lon'][1] - muus['lon'][0],
                  muus['lat'][1] - muus['lat'][0],
                  linewidth=2.2, edgecolor='#e63946', facecolor='#e63946',
                  alpha=0.15, zorder=5)
ax_muus.add_patch(rect)
rect_b = Rectangle((muus['lon'][0], muus['lat'][0]),
                    muus['lon'][1] - muus['lon'][0],
                    muus['lat'][1] - muus['lat'][0],
                    linewidth=2.2, edgecolor='#e63946', facecolor='none', zorder=6)
ax_muus.add_patch(rect_b)

# Sandy land fill pattern (stippled)
np.random.seed(42)
n_dots = 300
sx = np.random.uniform(muus['lon'][0], muus['lon'][1], n_dots)
sy = np.random.uniform(muus['lat'][0], muus['lat'][1], n_dots)
ax_muus.scatter(sx, sy, s=0.3, c='#d4a574', alpha=0.5, zorder=4, edgecolors='none')

# Province labels
ax_muus.text(109.5, 40.2, 'Inner Mongolia', fontsize=7, color='#555555',
             ha='center', fontstyle='italic',
             path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)
ax_muus.text(108.5, 36.8, 'Shaanxi', fontsize=7, color='#555555',
             ha='center', fontstyle='italic',
             path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)
ax_muus.text(106.5, 38.5, 'Ningxia', fontsize=6, color='#555555',
             ha='center', fontstyle='italic',
             path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)
ax_muus.text(112.0, 37.5, 'Shanxi', fontsize=6, color='#555555',
             ha='center', fontstyle='italic',
             path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)

# Grid
ax_muus.set_xticks([107, 108, 109, 110, 111, 112])
ax_muus.set_xticklabels([f'{x}\u00b0E' for x in [107, 108, 109, 110, 111, 112]], fontsize=6)
ax_muus.set_yticks([37, 38, 39, 40])
ax_muus.set_yticklabels([f'{y}\u00b0N' for y in [37, 38, 39, 40]], fontsize=6)
ax_muus.tick_params(length=2, width=0.4, direction='out')
for lon in [107, 108, 109, 110, 111, 112]:
    ax_muus.axvline(lon, color='gray', linewidth=0.15, linestyle='--', alpha=0.4)
for lat in [37, 38, 39, 40]:
    ax_muus.axhline(lat, color='gray', linewidth=0.15, linestyle='--', alpha=0.4)

ax_muus.set_title('(a) Mu Us Sandy Land', fontsize=8.5, fontweight='bold', pad=4,
                   color='#e63946', loc='left')

# Coordinate annotation
ax_muus.text(0.97, 0.03,
             f'{muus["lon"][0]}\u2013{muus["lon"][1]}\u00b0E\n'
             f'{muus["lat"][0]}\u2013{muus["lat"][1]}\u00b0N',
             transform=ax_muus.transAxes, fontsize=5.5, ha='right', va='bottom',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85,
                       edgecolor='#cccccc', linewidth=0.5), zorder=8)

for spine in ax_muus.spines.values():
    spine.set_edgecolor('#e63946')
    spine.set_linewidth(1.5)

# === Inset 2: Horqin Sandy Land ===
ax_horqin = fig.add_axes([0.61, 0.04, 0.37, 0.44])
ax_horqin.set_xlim(117.0, 124.5)
ax_horqin.set_ylim(41.5, 46.0)
ax_horqin.set_aspect('equal')
ax_horqin.set_facecolor('#f5f4ee')

# Province boundaries in Horqin area
# Inner Mongolia / Jilin border
ax_horqin.plot([122.0, 122.5, 123.0, 123.5, 124.0, 124.5],
               [43.5, 43.8, 44.0, 44.0, 44.0, 43.5],
               color='#bbbbbb', linewidth=0.6, zorder=2)
# Inner Mongolia / Liaoning border
ax_horqin.plot([119.0, 119.5, 120.0, 120.5, 121.0, 121.5, 122.0],
               [42.5, 42.5, 42.2, 42.0, 42.5, 43.0, 43.5],
               color='#bbbbbb', linewidth=0.6, zorder=2)
# Inner Mongolia / Heilongjiang
ax_horqin.plot([119.5, 120.0, 121.0, 122.0, 123.0, 124.0],
               [46.0, 45.5, 45.5, 45.0, 45.0, 45.5],
               color='#bbbbbb', linewidth=0.6, zorder=2)

# Xiliao River
ax_horqin.plot([117.5, 118.5, 119.5, 120.0, 120.5, 121.0, 121.5, 122.0, 122.5, 123.0],
               [43.0, 43.0, 43.2, 43.5, 43.5, 43.5, 44.0, 44.0, 43.5, 43.0],
               color='#5a9bc7', linewidth=1.0, zorder=3, alpha=0.8)
ax_horqin.text(119.5, 43.6, 'Xiliao River', fontsize=5, color='#5a9bc7',
               fontstyle='italic', rotation=-5, zorder=4,
               path_effects=[pe.withStroke(linewidth=1.2, foreground='white')])

# Study area rectangle
rect = Rectangle((horqin['lon'][0], horqin['lat'][0]),
                  horqin['lon'][1] - horqin['lon'][0],
                  horqin['lat'][1] - horqin['lat'][0],
                  linewidth=2.2, edgecolor='#2a9d8f', facecolor='#2a9d8f',
                  alpha=0.15, zorder=5)
ax_horqin.add_patch(rect)
rect_b = Rectangle((horqin['lon'][0], horqin['lat'][0]),
                    horqin['lon'][1] - horqin['lon'][0],
                    horqin['lat'][1] - horqin['lat'][0],
                    linewidth=2.2, edgecolor='#2a9d8f', facecolor='none', zorder=6)
ax_horqin.add_patch(rect_b)

# Sandy land dots
np.random.seed(123)
n_dots = 400
sx = np.random.uniform(horqin['lon'][0], horqin['lon'][1], n_dots)
sy = np.random.uniform(horqin['lat'][0], horqin['lat'][1], n_dots)
ax_horqin.scatter(sx, sy, s=0.3, c='#d4a574', alpha=0.5, zorder=4, edgecolors='none')

# Province labels
ax_horqin.text(120.5, 45.5, 'Inner Mongolia', fontsize=7, color='#555555',
               ha='center', fontstyle='italic',
               path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)
ax_horqin.text(123.5, 42.5, 'Jilin', fontsize=7, color='#555555',
               ha='center', fontstyle='italic',
               path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)
ax_horqin.text(118.5, 42.0, 'Liaoning', fontsize=7, color='#555555',
               ha='center', fontstyle='italic',
               path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)
ax_horqin.text(122.0, 45.5, 'Heilongjiang', fontsize=5.5, color='#555555',
               ha='center', fontstyle='italic',
               path_effects=[pe.withStroke(linewidth=1.5, foreground='white')], zorder=7)

# Grid
ax_horqin.set_xticks([118, 119, 120, 121, 122, 123, 124])
ax_horqin.set_xticklabels([f'{x}\u00b0E' for x in [118, 119, 120, 121, 122, 123, 124]], fontsize=6)
ax_horqin.set_yticks([42, 43, 44, 45])
ax_horqin.set_yticklabels([f'{y}\u00b0N' for y in [42, 43, 44, 45]], fontsize=6)
ax_horqin.tick_params(length=2, width=0.4, direction='out')
for lon in [118, 119, 120, 121, 122, 123, 124]:
    ax_horqin.axvline(lon, color='gray', linewidth=0.15, linestyle='--', alpha=0.4)
for lat in [42, 43, 44, 45]:
    ax_horqin.axhline(lat, color='gray', linewidth=0.15, linestyle='--', alpha=0.4)

ax_horqin.set_title('(b) Horqin Sandy Land', fontsize=8.5, fontweight='bold', pad=4,
                     color='#2a9d8f', loc='left')

ax_horqin.text(0.97, 0.03,
               f'{horqin["lon"][0]}\u2013{horqin["lon"][1]}\u00b0E\n'
               f'{horqin["lat"][0]}\u2013{horqin["lat"][1]}\u00b0N',
               transform=ax_horqin.transAxes, fontsize=5.5, ha='right', va='bottom',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85,
                         edgecolor='#cccccc', linewidth=0.5), zorder=8)

for spine in ax_horqin.spines.values():
    spine.set_edgecolor('#2a9d8f')
    spine.set_linewidth(1.5)

# === Connection lines ===
# Mu Us - connect right side of rectangle to left side of inset
con1 = ConnectionPatch(xyA=(muus['lon'][1], muus['lat'][1]), coordsA=ax_main.transData,
                       xyB=(0, 0.88), coordsB=ax_muus.transAxes,
                       color='#e63946', linewidth=0.8, linestyle='--', alpha=0.6)
fig.add_artist(con1)
con2 = ConnectionPatch(xyA=(muus['lon'][1], muus['lat'][0]), coordsA=ax_main.transData,
                       xyB=(0, 0.12), coordsB=ax_muus.transAxes,
                       color='#e63946', linewidth=0.8, linestyle='--', alpha=0.6)
fig.add_artist(con2)

# Horqin - connect left side of rectangle to left side of inset
con3 = ConnectionPatch(xyA=(horqin['lon'][1], horqin['lat'][0]), coordsA=ax_main.transData,
                       xyB=(0.5, 0), coordsB=ax_horqin.transAxes,
                       color='#2a9d8f', linewidth=0.8, linestyle='--', alpha=0.6)
fig.add_artist(con3)
con4 = ConnectionPatch(xyA=(horqin['lon'][1], horqin['lat'][1]), coordsA=ax_main.transData,
                       xyB=(0, 0.88), coordsB=ax_horqin.transAxes,
                       color='#2a9d8f', linewidth=0.8, linestyle='--', alpha=0.6)
fig.add_artist(con4)

# Legend
legend_elements = [
    mpatches.Patch(facecolor='#e63946', alpha=0.25, edgecolor='#e63946',
                   linewidth=1.5, label='Mu Us Sandy Land'),
    mpatches.Patch(facecolor='#2a9d8f', alpha=0.25, edgecolor='#2a9d8f',
                   linewidth=1.5, label='Horqin Sandy Land'),
]
leg = ax_main.legend(handles=legend_elements, loc='lower left', fontsize=5.5,
                     framealpha=0.95, edgecolor='#cccccc', fancybox=False,
                     borderpad=0.4, handlelength=1.2, labelspacing=0.3)
leg.get_frame().set_linewidth(0.5)

# Save
outpath = '/root/autodl-tmp/desertification/results/figures/Fig1_study_area.png'
fig.savefig(outpath, dpi=300, bbox_inches='tight', facecolor='white', pad_inches=0.1)
print(f'Figure saved to {outpath}')
plt.close()
