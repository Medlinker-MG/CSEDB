import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# Set seaborn style for better aesthetics - matching bootstrap style
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.2)
plt.rcParams["font.family"] = ["Arial", "sans-serif"]
plt.rcParams["axes.spines.left"] = True
plt.rcParams["axes.spines.bottom"] = True
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#fafafa"

# Set PDF output
plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Data preparation
np.random.seed(0)
models = [f'M{i+1}' for i in range(5)]
mf1_doc = [0.582, 0.601, 0.609, 0.651, 0.660] # MF1 scores: M1-M7 (M2 is R1 model, others are human doctors)
mf1_baseline = 0.625 # Human consensus baseline MF1 score
df = pd.DataFrame({'model': models,
                   'MF1_doc': mf1_doc})

# Calculate difference relative to baseline
df['delta'] = df['MF1_doc'] - mf1_baseline
df = df.sort_values('delta')  # Sort by difference, ascending

# Create figure
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor("white")
ax.set_facecolor("#fafafa")

# Define colors: R1 in orange-red, others in blue-gray
colors = []
for i, model in enumerate(df['model']):
    if model == 'M2':  # R1 model
        colors.append('#ff7f0e')  # Orange-red
    else:
        colors.append('#607d8b')  # Blue-gray

# Create horizontal bar chart
y_positions = np.arange(len(df))
bars = ax.barh(y_positions, df['delta'], 
               color=colors, 
               alpha=0.8, 
               edgecolor='white', 
               linewidth=1.5,
               height=0.6)

# Add vertical baseline (blue dashed line)
ax.axvline(x=0, color='#1f77b4', linestyle='--', linewidth=2.5, 
           alpha=0.8, label=f'Human Consensus Baseline: {mf1_baseline:.3f}')

# Add value labels on each bar
for i, (bar, delta, mf1) in enumerate(zip(bars, df['delta'], df['MF1_doc'])):
    # Label position: positive values on right, negative values on left
    if delta >= 0:
        x_pos = delta + 0.002
        ha = 'left'
    else:
        x_pos = delta - 0.002
        ha = 'right'
    
    # Add delta value
    ax.text(x_pos, bar.get_y() + bar.get_height()/2,
            f'{delta:+.3f}',
            ha=ha, va='center',
            fontsize=10, fontweight='bold', color='#2c3e50')
    
    # Add original MF1 value on the left side of bars
    ax.text(-0.15, bar.get_y() + bar.get_height()/2,
            f'{mf1:.3f}',
            ha='right', va='center',
            fontsize=9, color='#2c3e50')

# Customize axes
ax.set_yticks(y_positions)
ax.set_yticklabels([f'{model} ({"R1 Model" if model == "M2" else "Human Doctor"})' for model in df['model']], 
                   fontsize=11, color='#2c3e50')

# Set x-axis
ax.set_xlabel('Performance Change (Relative to Human Consensus Baseline)', fontsize=14, fontweight='600', color='#2c3e50', labelpad=15)
ax.set_ylabel('Models', fontsize=14, fontweight='600', color='#2c3e50', labelpad=15)

# Set title
ax.set_title('R1 Model vs Human Doctors Performance Comparison\n(Macro-F1 Score Difference from Human Consensus Baseline)', 
             fontsize=16, fontweight='600', pad=25, color='#1a1a1a')

# Add grid
ax.grid(True, axis='x', alpha=0.3, color='#d5d5d5')
ax.set_axisbelow(True)

# Beautify axes
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#d5d5d5")
ax.spines["bottom"].set_color("#d5d5d5")
ax.spines["left"].set_linewidth(1)
ax.spines["bottom"].set_linewidth(1)

# Set x-axis tick style
ax.tick_params(axis="x", labelsize=11, colors="#2c3e50")
ax.tick_params(axis="y", labelsize=11, colors="#2c3e50")

# Set x-axis range to make bars appear shorter
ax.set_xlim(-0.2, 0.15)

# Add legend
legend_elements = [
    Rectangle((0, 0), 1, 1, facecolor='#ff7f0e', alpha=0.8, edgecolor='white', label='R1 Model'),
    Rectangle((0, 0), 1, 1, facecolor='#607d8b', alpha=0.8, edgecolor='white', label='Human Doctors'),
    Line2D([0], [0], color='#1f77b4', linestyle='--', linewidth=2.5, 
               alpha=0.8, label=f'Human Consensus Baseline: {mf1_baseline:.3f}')
]

legend = ax.legend(handles=legend_elements, 
                  loc='lower right',
                  frameon=True,
                  fancybox=False,
                  shadow=False,
                  fontsize=11,
                  title_fontsize=12)

# Beautify legend
legend.get_frame().set_facecolor("#ffffff")
legend.get_frame().set_alpha(1.0)
legend.get_frame().set_edgecolor("#e0e0e0")
legend.get_frame().set_linewidth(1)

# Add explanatory text
ax.text(0.02, 0.98, 
        'Left values: Original MF1 scores\nBar values: Difference from human consensus baseline (+: better, -: worse)', 
        transform=ax.transAxes, fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#e0e0e0'),
        color='#2c3e50')

# Adjust layout
plt.tight_layout()

# Save as vector graphics (PDF and PNG)
plt.savefig('./img/model_performance_comparison.pdf', dpi=300, bbox_inches='tight')
plt.savefig('./img/model_performance_comparison.png', dpi=300, bbox_inches='tight')

plt.show()

print("Charts saved as:")
print("- ./img/model_performance_comparison.pdf (vector)")
print("- ./img/model_performance_comparison.png (raster)")