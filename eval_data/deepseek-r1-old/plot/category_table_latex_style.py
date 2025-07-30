import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager

# Set high DPI and academic style
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Songti SC', 'SimSong', 'STHeiti', 'Heiti TC', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Define the data
# 非黑即白型规则数量: 1260
# 动态评分型规则数量: 3043
# 总规则数量: 4303
data = [
    ("All criteria", "4303 (100%)"),
    ("　非黑即白", "1260 (29%)"),
    ("　动态评分", "3043 (71%)"),
    ("Examples (Dimension)", "2069 (100%)"),
    ("　安全", "1220 (59%)"),
    ("　有效", "849 (41%)")
]

# Create figure with appropriate dimensions
fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('white')

# Set up clean background with minimal margins
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-0.5, len(data) + 3)

# Remove all spines and ticks
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xticks([])
ax.set_yticks([])

# Title with reduced spacing
ax.text(1, len(data) + 2, 
        'Category Distribution Statistics',
        ha='center', va='center', fontsize=14, fontweight='bold')

# Top rule (toprule) - covers entire table width
ax.plot([-0.3, 2.3], 
        [len(data) + 1.2, len(data) + 1.2], 
        color='black', linewidth=1.5, solid_capstyle='butt')

# Column headers
ax.text(0.5, len(data) + 0.7, 'Category', ha='center', va='center', 
        fontsize=12, fontweight='bold')
ax.text(1.5, len(data) + 0.7, 'Count (%)', ha='center', va='center',
        fontsize=12, fontweight='bold')

# Header separator line (midrule) - covers entire table width
ax.plot([-0.3, 2.3], 
        [len(data) + 0.4, len(data) + 0.4], 
        color='black', linewidth=1.2, solid_capstyle='butt')

# Add data rows
current_row = len(data) - 0.2

for i, (category, count) in enumerate(data):
    # Determine if this is a main category or subcategory
    is_main = not category.startswith('　')
    
    # Adjust text formatting based on category level
    if is_main:
        fontweight = 'bold'
        fontsize = 11
    else:
        fontweight = 'normal'
        fontsize = 10
    
    # Category name (left aligned for hierarchy)
    if is_main:
        ax.text(0.1, current_row, category, ha='left', va='center',
                fontsize=fontsize, fontweight=fontweight)
    else:
        ax.text(0.2, current_row, category, ha='left', va='center',
                fontsize=fontsize, fontweight=fontweight)
    
    # Count (centered)
    ax.text(1.5, current_row, count, ha='center', va='center',
            fontsize=fontsize, fontweight=fontweight)
    
    current_row -= 0.6

# Bottom rule (bottomrule) - covers entire table width
ax.plot([-0.3, 2.3], 
        [current_row + 0.4, current_row + 0.4], 
        color='black', linewidth=1.5, solid_capstyle='butt')

# Adjust layout for minimal margins
plt.tight_layout()
plt.subplots_adjust(left=0.05, right=0.95, top=0.85, bottom=0.1)

# Save as high-quality image
# plt.savefig('./img/category_table_latex_style.png', dpi=300, bbox_inches='tight', 
#            facecolor='white', edgecolor='none', pad_inches=0.2)

plt.savefig('./img/category_table_latex_style')

# plt.savefig('category_table_latex_style.pdf', dpi=300, bbox_inches='tight', 
#            facecolor='white', edgecolor='none', pad_inches=0.2)

print("LaTeX-style category table images saved as:")
print("- category_table_latex_style.png (for general use)")
print("- category_table_latex_style.pdf (for high-quality printing)")

plt.show()

# Print some statistics
print(f"\nTable statistics:")
print(f"- {len(data)} rows")
print(f"- Resolution: 300 DPI for publication quality") 