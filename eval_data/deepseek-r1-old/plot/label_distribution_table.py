import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager

# Set high DPI and academic style
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Define the data with English translations (ordered by population_order)
data = [
    ("Total Cases", "2069 (100%)"),
    ("NB", "38 (1.8%)", "Newborns (0-28 days)"),
    ("INF", "51 (2.5%)", "Infants (1 month-3 years)"),
    ("CH", "126 (6.1%)", "Children (4-14 years)"),
    ("TEEN", "39 (1.9%)", "Teenagers (15-17 years)"),
    ("AM", "441 (21.3%)", "Adult Male (18-64 years)"),
    ("AF", "459 (22.2%)", "Adult Female (18-64 years)"),
    ("PRG", "155 (7.5%)", "Pregnancy (0-40 weeks)"),
    ("EL", "295 (14.3%)", "Elderly (≥65 years)"),
    ("IMC", "109 (5.3%)", "Immunocompromised"),
    ("CKD", "198 (9.6%)", "Chronic Kidney Disease (eGFR<60)"),
    ("CLD", "158 (7.6%)", "Chronic Liver Disease")
]

# Create figure with appropriate dimensions for 3-column layout
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor('white')

# Set up clean background with minimal margins
ax.set_xlim(-0.5, 6.5)
ax.set_ylim(-0.5, len(data) + 3)

# Remove all spines and ticks
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xticks([])
ax.set_yticks([])

# Title with reduced spacing
ax.text(3, len(data) + 2, 
        'Label Distribution Statistics (Total: 2069 Cases)',
        ha='center', va='center', fontsize=16, fontweight='bold')

# Top rule (toprule) - covers entire table width
ax.plot([-0.3, 6.3], 
        [len(data) + 1.2, len(data) + 1.2], 
        color='black', linewidth=1.5, solid_capstyle='butt')

# Column headers
ax.text(1, len(data) + 0.7, 'Label', ha='center', va='center', 
        fontsize=12, fontweight='bold')
ax.text(2.5, len(data) + 0.7, 'Count (%)', ha='center', va='center',
        fontsize=12, fontweight='bold')
ax.text(4.5, len(data) + 0.7, 'Description', ha='center', va='center',
        fontsize=12, fontweight='bold')

# Header separator line (midrule) - covers entire table width
ax.plot([-0.3, 6.3], 
        [len(data) + 0.4, len(data) + 0.4], 
        color='black', linewidth=1.2, solid_capstyle='butt')

# Add data rows
current_row = len(data) - 0.2

for i, row in enumerate(data):
    if len(row) == 2:  # Total row
        label, count = row
        description = ""
        # Total row formatting
        fontweight = 'bold'
        fontsize = 11
        
        # Label (centered)
        ax.text(1, current_row, label, ha='center', va='center',
                fontsize=fontsize, fontweight=fontweight)
        
        # Count (centered)
        ax.text(2.5, current_row, count, ha='center', va='center',
                fontsize=fontsize, fontweight=fontweight)
        
    else:  # Regular data rows
        label, count, description = row
        fontweight = 'normal'
        fontsize = 10
        
        # Label (centered)
        ax.text(1, current_row, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold')
        
        # Count (centered)
        ax.text(2.5, current_row, count, ha='center', va='center',
                fontsize=fontsize, fontweight=fontweight)
        
        # Description (left aligned)
        ax.text(3.2, current_row, description, ha='left', va='center',
                fontsize=fontsize, fontweight=fontweight)
    
    current_row -= 0.6

# Bottom rule (bottomrule) - covers entire table width
ax.plot([-0.3, 6.3], 
        [current_row + 0.4, current_row + 0.4], 
        color='black', linewidth=1.5, solid_capstyle='butt')

# Add vertical separators between columns
separator_y_top = len(data) + 1.2
separator_y_bottom = current_row + 0.4

# Separator between Label and Count columns
ax.plot([1.7, 1.7], [separator_y_bottom, separator_y_top], 
        color='gray', linewidth=0.8, alpha=0.6)

# Separator between Count and Description columns
ax.plot([3.1, 3.1], [separator_y_bottom, separator_y_top], 
        color='gray', linewidth=0.8, alpha=0.6)

# Adjust layout for minimal margins
plt.tight_layout()
plt.subplots_adjust(left=0.05, right=0.95, top=0.85, bottom=0.1)

# Save as high-quality image
plt.savefig('./img/label_distribution_table')

# plt.savefig('label_distribution_table.pdf', dpi=300, bbox_inches='tight', 
#            facecolor='white', edgecolor='none', pad_inches=0.3)

print("Label distribution table images saved as:")
print("- label_distribution_table.png (for general use)")
# print("- label_distribution_table.pdf (for high-quality printing)")

plt.show()

# Print some statistics
print(f"\nTable statistics:")
print(f"- {len(data)} rows (including header)")
print(f"- 2069 total cases")
print(f"- Resolution: 300 DPI for publication quality")
print(f"- Ordered by population_order: NB→INF→CH→TEEN→AM→AF→PRG→EL→IMC→CKD→CLD") 