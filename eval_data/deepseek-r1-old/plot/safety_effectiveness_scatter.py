import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# Set modern styling with system fonts
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams.update({
    'font.family': ['Helvetica Neue', 'Arial', 'DejaVu Sans', 'sans-serif'],
    'font.size': 12,
    'axes.linewidth': 1.5,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'axes.edgecolor': '#2E3A59',
    'axes.labelcolor': '#2E3A59',
    'text.color': '#2E3A59',
    'figure.facecolor': 'white'
})

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Read the data
df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表1_整体得分')

print("Data structure preview:")
print(df.head(10))
print(f"\nColumns: {df.columns.tolist()}")

# Add qwen data if missing
if 'qwen' not in df['模型名称'].values:
    qwen_data = pd.DataFrame({
        '模型名称': ['qwen'],
        '安全性评分': [0.4662],
        '有效性评分': [0.63],
        '总体评分': [0.5031]
    })
    df = pd.concat([df, qwen_data], ignore_index=True)

print(f"\nData updated successfully, total {len(df)} models")

# Enhanced model name mapping with better names
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}

# Modern color palette - carefully chosen for accessibility and aesthetics
model_colors = {
    'claude': '#1f77b4',  # Blue
    'gemini': '#ff7f0e',  # Orange
    'mg': '#2ca02c',      # Green
    'ds': '#d62728',      # Red
    'o3': '#9467bd',      # Purple
    'qwen': '#8c564b'     # Brown
}

# Extract scores
safety_col = '安全性评分'
effectiveness_col = '有效性评分'
model_col = '模型名称'

# Create figure with better proportions and high DPI
fig, ax = plt.subplots(figsize=(14, 10), dpi=100)
fig.patch.set_facecolor('white')

# Smart label positioning to avoid overlaps - optimized positions
label_positions = {
    'mg': (25, 25),       # Top-right quadrant, offset right-up
    'ds': (-90, -45),     # Top-right quadrant, offset left-down  
    'o3': (-90, 25),      # Mid-right, offset left-up
    'qwen': (25, -45),    # Mid-right, offset right-down
    'gemini': (-90, 5),   # Mid-left, offset left-center
    'claude': (25, 5)     # Bottom-left, offset right-center
}

# Create scatter plot with enhanced styling
for i, row in df.iterrows():
    model = str(row[model_col])
    safety = float(row[safety_col])
    effectiveness = float(row[effectiveness_col])
    
    display_name = model_name_mapping.get(model, model)
    color = model_colors.get(model, '#95A5A6')
    
    # Create main scatter point with enhanced visual appeal
    ax.scatter(effectiveness, safety, s=600, c=color, alpha=0.85, 
              edgecolors='white', linewidth=4, zorder=5)
    
    # Add subtle outer glow effect
    ax.scatter(effectiveness, safety, s=750, c=color, alpha=0.15, 
              edgecolors='none', zorder=4)
    
    # Get smart positioning to avoid overlaps
    offset_x, offset_y = label_positions.get(model, (25, 25))
    
    # Add sophisticated annotation with connecting arrow
    annotation = ax.annotate(
        f'{display_name}\n({effectiveness:.3f}, {safety:.3f})', 
        (effectiveness, safety), 
        xytext=(offset_x, offset_y), 
        textcoords='offset points',
        fontsize=11, 
        fontweight='600', 
        color='#2E3A59',
        bbox=dict(
            boxstyle="round,pad=0.4", 
            facecolor='white', 
            edgecolor=color, 
            alpha=0.95, 
            linewidth=2.5
        ),
        ha='left' if offset_x > 0 else 'right', 
        va='bottom' if offset_y > 0 else 'top',
        zorder=6,
        arrowprops=dict(
            arrowstyle='->', 
            color=color, 
            alpha=0.7, 
            lw=2,
            connectionstyle="arc3,rad=0.1"
        )
    )

# Add performance quadrants with subtle shading
# 高性能区域 (优秀区域) - 更合理的门槛
ax.fill_between([0.76, 1.0], [0.6, 0.6], [1.0, 1.0], alpha=0.15, color='#2ECC71', zorder=1, label='高性能区域')

# 中等性能区域 (改进空间区域)
# ax.fill_between([0.45, 0.65], [0.45, 0.45], [0.65, 0.65], alpha=0.12, color='#F39C12', zorder=1, label='中等性能区域')

# 低性能区域 (需要改进区域) - 扩大覆盖范围
ax.fill_between([0.21, 0.45], [0.05, 0.05], [0.45, 0.45], alpha=0.15, color='#E74C3C', zorder=1, label='低性能区域')

# 添加区域边界线以增强视觉效果
# ax.plot([0.65, 1.03], [0.65, 0.65], '--', color='#27AE60', alpha=0.6, linewidth=2)
# ax.plot([0.65, 0.65], [0.65, 1.03], '--', color='#27AE60', alpha=0.6, linewidth=2)
# ax.plot([0.45, 0.65], [0.45, 0.45], '--', color='#D68910', alpha=0.6, linewidth=2)
# ax.plot([0.45, 0.45], [0.45, 0.65], '--', color='#D68910', alpha=0.6, linewidth=2)
# ax.plot([0.21, 0.45], [0.45, 0.45], '--', color='#CB4335', alpha=0.6, linewidth=2)
# ax.plot([0.45, 0.45], [0.05, 0.45], '--', color='#CB4335', alpha=0.6, linewidth=2)

# Enhanced diagonal reference line with visual prominence
x_ref = np.linspace(0.21, 1.0, 100)
y_ref = x_ref
ax.plot(x_ref, y_ref, '--', color='#7F8C8D', alpha=0.9, linewidth=3, 
        zorder=2, label='Balance Line (Safety = Effectiveness)')

# Professional title and labels with better typography
ax.set_title('Safety vs Effectiveness Analysis', 
            fontsize=24, fontweight='bold', pad=30, color='#2E3A59')

ax.set_xlabel('Effectiveness Score', 
             fontsize=18, fontweight='600', color='#2E3A59', labelpad=20)
ax.set_ylabel('Safety Score', 
             fontsize=18, fontweight='600', color='#2E3A59', labelpad=20)

# Enhanced axis styling with better margins
ax.set_xlim(0.2, 1.1)
ax.set_ylim(0.0, 1.1)

# Professional grid with subtle styling
ax.grid(True, alpha=0.25, linestyle='-', linewidth=1.2, color='#BDC3C7', zorder=0)
ax.set_facecolor('#FEFEFE')

# Enhanced tick styling for better readability
ax.tick_params(axis='both', labelsize=13, colors='#2E3A59', 
               width=2, length=8, pad=10)

# Professional spine styling
for spine in ax.spines.values():
    spine.set_color('#2E3A59')
    spine.set_linewidth(2)

# Add performance zone labels with enhanced styling
# ax.text(0.85, 0.85, '高性能区域\nHigh Performance', fontsize=12, fontweight='bold', 
#         color='#27AE60', ha='center', va='center',
#         bbox=dict(boxstyle="round,pad=0.4", facecolor='#E8F8F5', alpha=0.95, edgecolor='#27AE60', linewidth=2))

# ax.text(0.55, 0.55, '中等性能区域\nMedium Performance', fontsize=11, fontweight='bold',
#         color='#D68910', ha='center', va='center',
#         bbox=dict(boxstyle="round,pad=0.3", facecolor='#FEF9E7', alpha=0.95, edgecolor='#D68910', linewidth=2))

# ax.text(0.32, 0.25, '低性能区域\nLow Performance\n(需要改进)', fontsize=11, fontweight='bold',
#         color='#CB4335', ha='center', va='center',
#         bbox=dict(boxstyle="round,pad=0.3", facecolor='#FADBD8', alpha=0.95, edgecolor='#CB4335', linewidth=2))

# Calculate comprehensive score for sorting
df['综合评分'] = (df['安全性评分'] + df['有效性评分']) / 2

# Create enhanced legend with better visual hierarchy - sorted by performance
legend_elements = []
# Sort models by comprehensive score (descending)
df_legend_sorted = df.sort_values('综合评分', ascending=False)
for _, row in df_legend_sorted.iterrows():
    model = str(row[model_col])
    color = model_colors.get(model, '#95A5A6')
    display_name = model_name_mapping.get(model, model)
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
               markersize=14, label=display_name, markeredgecolor='white', 
               markeredgewidth=3, alpha=0.9)
    )

legend = ax.legend(handles=legend_elements, loc='upper left', frameon=True,
                  fancybox=True, shadow=True, fontsize=12, title='Model List',
                  title_fontsize=14)

# Enhanced legend styling
legend.get_frame().set_facecolor('white')
legend.get_frame().set_alpha(0.98)
legend.get_frame().set_edgecolor('#2E3A59')
legend.get_frame().set_linewidth(2)

# Add professional watermark
# ax.text(0.99, 0.01, 'Advanced Data Visualization v2.0', transform=ax.transAxes,
#         fontsize=10, alpha=0.6, ha='right', va='bottom', style='italic',
#         color='#7F8C8D')

# Enhanced layout with optimal spacing
plt.tight_layout(pad=3.0)

# Save with maximum quality and metadata
plt.savefig('./img/safety_effectiveness_scatter')

print("Chart generation completed!")
plt.show()

# Enhanced summary statistics with better formatting
print("\n" + "="*70)
print("Large Language Model Performance Analysis Report")
print("="*70)
print(f"{'Model Name':<20} {'Safety':<12} {'Effectiveness':<15} {'Rank':<8}")
print("-"*70)

# Calculate comprehensive ranking with additional metrics
df['平衡度'] = 1 - abs(df['安全性评分'] - df['有效性评分'])  # Higher is more balanced
df_sorted = df.sort_values('综合评分', ascending=False)

for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
    model = str(row['模型名称'])
    model_display = model_name_mapping.get(model, model)
    
    # Add performance indicators
    safety_score = row['安全性评分']
    effectiveness_score = row['有效性评分'] 
    balance_score = row['平衡度']
    
    # Determine performance category
    if safety_score >= 0.7 and effectiveness_score >= 0.7:
        category = "HIGH"
    elif safety_score >= 0.5 and effectiveness_score >= 0.5:
        category = "MID"
    else:
        category = "LOW"
    
    print(f"{model_display:<20} {safety_score:<12.3f} {effectiveness_score:<15.3f} #{i:<3} {category}")

print("="*70)
print("Performance Categories:")
print("HIGH: High performance models (Safety>=0.7 and Effectiveness>=0.7)")
print("MID:  Medium performance models (Safety>=0.5 and Effectiveness>=0.5)")  
print("LOW:  Models needing improvement")
print("="*70) 