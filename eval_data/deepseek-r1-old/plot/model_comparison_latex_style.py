import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager

# Set high DPI and academic style
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Read the Excel file
df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表2_门类得分')

# Define model name mapping and grouping
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}


# Model order for presentation (removed grouping)
model_order = ['Deepseek-R1-0528', 'Qwen3-235B-A22B', 'MG', 'Claude-3.7-Sonnet(20250219)', 'Gemini-2.5-Pro(20250506)', 'o3(20250416)']

# Get models and gates
models = sorted(df['模型名称'].unique())
gates = sorted(df['门名称'].unique())

# Create pivot table
pivot_df = df.pivot(index='模型名称', columns='门名称', values='评分')
pivot_df = pivot_df.reindex(models)
pivot_df = pivot_df.reindex(gates, axis=1)

# Map model names 
pivot_df.index = [model_name_mapping.get(model, model) for model in pivot_df.index]

# Create simplified column names
simplified_gates = []
for gate in gates:
    if gate.startswith('E-'):
        simplified_gates.append(gate.split(' ')[0])
    elif gate.startswith('S-'):
        simplified_gates.append(gate.split(' ')[0])
    else:
        simplified_gates.append(gate)

pivot_df.columns = simplified_gates

# Calculate how many columns each model has maximum value in
max_counts = {}
for model in pivot_df.index:
    count = 0
    for col in pivot_df.columns:
        model_value = pivot_df.loc[model, col]
        col_max = pivot_df[col].max()
        if abs(model_value - col_max) < 1e-10:
            count += 1
    max_counts[model] = count

# Sort models by number of maximum values (descending)
sorted_models = sorted(pivot_df.index, key=lambda x: max_counts[x], reverse=True)
pivot_df = pivot_df.reindex(sorted_models)

print(f"\nModel ranking by number of maximum values:")
for model in sorted_models:
    print(f"{model}: {max_counts[model]} maximum values")

# Clean column names
clean_columns = []
for col in pivot_df.columns:
    if col.startswith('E-'):
        gate_num = col.split('-')[1]
        clean_columns.append(f'E{gate_num}')
    elif col.startswith('S-'):
        gate_num = col.split('-')[1] 
        clean_columns.append(f'S{gate_num}')
    else:
        clean_columns.append(col)

# Find E and S gate indices
e_indices = [i for i, col in enumerate(clean_columns) if col.startswith('E')]
s_indices = [i for i, col in enumerate(clean_columns) if col.startswith('S')]

# Create figure with tighter dimensions
fig, ax = plt.subplots(figsize=(20, 8))
fig.patch.set_facecolor('white')

# Set up clean background with minimal margins
ax.set_xlim(-3.2, len(clean_columns) - 0.2)
ax.set_ylim(-1, len(pivot_df.index) + 2.5)

# Remove all spines and ticks
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xticks([])
ax.set_yticks([])

# Title with reduced spacing
ax.text(len(clean_columns)/2 - 0.75, len(pivot_df.index) + 1.8, 
        'Model Performance Comparison Across Safety and Effectiveness Gates',
        ha='center', va='center', fontsize=13, fontweight='bold')

# Top rule (toprule) - covers entire table width
ax.plot([-3.2, len(clean_columns) - 0.2], 
        [len(pivot_df.index) + 1.2, len(pivot_df.index) + 1.2], 
        color='black', linewidth=1.5, solid_capstyle='butt')

# Category headers
if e_indices:
    e_center = (min(e_indices) + max(e_indices)) / 2
    ax.text(e_center, len(pivot_df.index) + 0.8, 'Effectiveness Gates', 
           ha='center', va='center', fontsize=11, fontweight='bold')

if s_indices:
    s_center = (min(s_indices) + max(s_indices)) / 2
    ax.text(s_center, len(pivot_df.index) + 0.8, 'Safety Gates', 
           ha='center', va='center', fontsize=11, fontweight='bold')

# Category separator lines (cmidrule)
if e_indices:
    e_start = min(e_indices) - 0.4
    e_end = max(e_indices) + 0.4
    ax.plot([e_start, e_end], [len(pivot_df.index) + 0.6, len(pivot_df.index) + 0.6], 
            color='black', linewidth=1, solid_capstyle='butt')

if s_indices:
    s_start = min(s_indices) - 0.4
    s_end = max(s_indices) + 0.4
    ax.plot([s_start, s_end], [len(pivot_df.index) + 0.6, len(pivot_df.index) + 0.6], 
            color='black', linewidth=1, solid_capstyle='butt')

# Column headers - Model header aligned with other column headers
ax.text(-2.5, len(pivot_df.index) + 0.3, 'Model', ha='center', va='center', 
        fontsize=11, fontweight='bold')

for j, col in enumerate(clean_columns):
    ax.text(j, len(pivot_df.index) + 0.3, col, ha='center', va='center',
            fontsize=10, fontweight='bold')

# Header separator line (midrule) - covers entire table width
ax.plot([-3.2, len(clean_columns) - 0.2], 
        [len(pivot_df.index) + 0.1, len(pivot_df.index) + 0.1], 
        color='black', linewidth=1.2, solid_capstyle='butt')

# Add data rows (simplified without grouping) - start closer to header
current_row = len(pivot_df.index) - 0.4

# Find maximum values for each column
column_maxs = []
for j in range(len(clean_columns)):
    column_maxs.append(pivot_df.iloc[:, j].max())

for model_idx, (model, row) in enumerate(pivot_df.iterrows()):
    # Model name with more spacing from data columns
    display_model = str(model)
    if len(display_model) > 25:
        fontsize_model = 9
    else:
        fontsize_model = 10
        
    ax.text(-2.5, current_row, display_model, ha='center', va='center',
            fontsize=fontsize_model, fontweight='normal')
    
    # Data values
    for j, value in enumerate(row):
        # Check if maximum in column - use small tolerance for floating point comparison
        is_max = abs(value - column_maxs[j]) < 1e-10
        
        if is_max:
            ax.text(j, current_row, f'$\\mathbf{{{value:.2f}}}$', ha='center', va='center',
                   fontsize=10, color='black')
        else:
            ax.text(j, current_row, f'{value:.2f}', ha='center', va='center',
                   fontsize=10, fontweight='normal')
    
    current_row -= 0.9

# Bottom rule (bottomrule) - covers entire table width
ax.plot([-3.2, len(clean_columns) - 0.2], 
        [current_row + 0.2, current_row + 0.2], 
        color='black', linewidth=1.5, solid_capstyle='butt')

# Adjust layout for minimal margins
plt.tight_layout()
plt.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.05)

# Save as high-quality image
plt.savefig('./img/model_comparison_latex_style')

print("LaTeX-style table images saved as:")
print("- model_comparison_latex_style.png (for general use)")
print("- model_comparison_latex_style.pdf (for high-quality printing)")

plt.show()

# Print some statistics
print(f"\nTable statistics:")
print(f"- {len(pivot_df)} models × {len(clean_columns)} gates")
print(f"- {len(e_indices)} Effectiveness gates")
print(f"- {len(s_indices)} Safety gates")
print(f"- Resolution: 300 DPI for publication quality") 