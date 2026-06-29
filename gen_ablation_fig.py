"""生成消融实验和模型对比的论文图"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# 尝试中文字体
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
except:
    pass
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

FIGURES = Path("/root/autodl-tmp/desertification/results/figures")

# Load data
ablation = json.load(open(FIGURES.parent / "tables" / "ablation_results.json"))
comparison = json.load(open(FIGURES.parent / "tables" / "model_comparison.json"))

# ===== Fig A: Ablation bar chart =====
fig, ax = plt.subplots(figsize=(14, 6))

# Group by type
single = [r for r in ablation if len(r['indicators']) == 1]
double = [r for r in ablation if len(r['indicators']) == 2]
triple = [r for r in ablation if len(r['indicators']) == 3]
full = [r for r in ablation if len(r['indicators']) == 4]

groups = single + double + triple + full
names = [r['name'] for r in groups]
oas = [r['oa'] * 100 for r in groups]
kappas = [r['kappa'] for r in groups]

x = np.arange(len(names))
width = 0.35

bars1 = ax.bar(x - width/2, oas, width, label='OA (%)', color='#2d8c3c', alpha=0.8)
ax2 = ax.twinx()
bars2 = ax2.bar(x + width/2, kappas, width, label='Kappa', color='#d64541', alpha=0.8)

ax.set_ylabel('OA (%)', fontsize=12)
ax2.set_ylabel('Kappa', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
ax.set_ylim(50, 105)
ax2.set_ylim(0, 1.1)

# Group separators
for pos in [3.5, 9.5, 13.5]:
    ax.axvline(x=pos, color='gray', linestyle='--', alpha=0.3)

ax.text(1.5, 103, 'Single', ha='center', fontsize=10, fontstyle='italic', color='gray')
ax.text(6.5, 103, 'Double', ha='center', fontsize=10, fontstyle='italic', color='gray')
ax.text(11.5, 103, 'Triple', ha='center', fontsize=10, fontstyle='italic', color='gray')
ax.text(14, 103, 'All', ha='center', fontsize=10, fontstyle='italic', color='gray')

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=10)

ax.set_title('Indicator Ablation Experiment', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES / "fig_ablation.png")
plt.close()
print(f"Saved: {FIGURES / 'fig_ablation.png'}")

# ===== Fig B: Model comparison with per-class F1 =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

models = ['RF', 'MLP', 'ViT']
oas = [comparison[m]['oa'] * 100 for m in models]
kappas = [comparison[m]['kappa'] for m in models]

colors = ['#2d8c3c', '#3498db', '#e67e22']
x = np.arange(len(models))

# Overall metrics
ax1.bar(x - 0.2, oas, 0.35, label='OA (%)', color=colors, alpha=0.8)
ax1_twin = ax1.twinx()
ax1_twin.bar(x + 0.2, kappas, 0.35, label='Kappa', color=colors, alpha=0.4, hatch='//')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=12)
ax1.set_ylabel('OA (%)', fontsize=12)
ax1_twin.set_ylabel('Kappa', fontsize=12)
ax1.set_ylim(85, 101)
ax1_twin.set_ylim(0.7, 1.05)
ax1.set_title('(a) Overall Accuracy', fontsize=13, fontweight='bold')

for i, (oa, kap) in enumerate(zip(oas, kappas)):
    ax1.text(i - 0.2, oa + 0.3, f'{oa:.1f}%', ha='center', fontsize=9)
    ax1_twin.text(i + 0.2, kap + 0.005, f'{kap:.3f}', ha='center', fontsize=9)

# Per-class F1
classes = ['Slight', 'Moderate', 'Severe']
class_keys = ['轻度', '中度', '重度']
x2 = np.arange(len(classes))
width = 0.25

for i, (model, color) in enumerate(zip(models, colors)):
    f1s = [comparison[model]['per_class'][ck]['f1'] for ck in class_keys]
    ax2.bar(x2 + i * width - width, f1s, width, label=model, color=color, alpha=0.8)

ax2.set_xticks(x2)
ax2.set_xticklabels(classes, fontsize=12)
ax2.set_ylabel('F1 Score', fontsize=12)
ax2.set_ylim(0.6, 1.05)
ax2.legend(fontsize=10)
ax2.set_title('(b) Per-class F1 Score', fontsize=13, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES / "fig_model_comparison.png")
plt.close()
print(f"Saved: {FIGURES / 'fig_model_comparison.png'}")

# ===== Fig C: Feature importance pie chart =====
fig, ax = plt.subplots(figsize=(6, 6))
imp = comparison['RF'].get('feature_importance_by_indicator',
                           {'NDVI': 0.2879, 'Albedo': 0.4330, 'LST': 0.0484, 'TGSI': 0.2308})
labels = list(imp.keys())
sizes = list(imp.values())
colors_pie = ['#2d8c3c', '#f5d76e', '#d64541', '#3498db']
explode = (0, 0.05, 0, 0)

wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                                   autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
for autotext in autotexts:
    autotext.set_fontweight('bold')
ax.set_title('RF Feature Importance by Indicator', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURES / "fig_feature_importance.png")
plt.close()
print(f"Saved: {FIGURES / 'fig_feature_importance.png'}")
