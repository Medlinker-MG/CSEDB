import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

# Set seaborn style for better aesthetics
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.2)
plt.rcParams['font.family'] = ['Arial', 'sans-serif']
plt.rcParams['axes.spines.left'] = True
plt.rcParams['axes.spines.bottom'] = True
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#fafafa'

# Read the Excel file
df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表8_科室权重得分')

# Convert 评分 column to numeric
df['评分'] = pd.to_numeric(df['评分'])

# Define the department order as specified (same as in department_radar_charts.py)
department_order = ["CV", "RS", "NE", "GI", "HEP", "REN", "ENDO", "IMM", "HEM", "DER", "PED", "OBG", "PSY", "OPH", "ORL", "DENT", "MSK", "ID", "PHARM", "IMG", "LAB", "INT", "REHAB", "RT", "ONC", "THBS"]

# Define model name mapping
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}

# Create English mapping for weight categories - Weight 5 is highest importance
weight_mapping = {
    '权重1': 'Weight 1 (Lowest)',
    '权重2': 'Weight 2 (Low)', 
    '权重3': 'Weight 3 (Medium)',
    '权重4': 'Weight 4 (High)',
    '权重5': 'Weight 5 (Highest)'
}
df['Weight_Category_EN'] = df['权重类别'].map(weight_mapping)

# Define specific model order as requested
model_order = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']

# Filter to only include models that exist in the data
models = [model for model in model_order if model in df['模型名称'].unique()]

# Define fixed color mapping consistent with other plot files
model_color_mapping = {
    'claude': '#1f77b4',  # Blue
    'gemini': '#ff7f0e',  # Orange
    'mg': '#2ca02c',      # Green
    'ds': '#d62728',      # Red
    'o3': '#9467bd',      # Purple
    'qwen': '#8c564b'     # Brown
}

# Create color map for models present in data
model_color_map = {model: model_color_mapping[model] for model in models if model in model_color_mapping}

# Create figure with subplots - updated for 5 weight categories with compact spacing
fig, axes = plt.subplots(5, 1, figsize=(20, 24))
fig.patch.set_facecolor('white')
fig.suptitle('Model Performance by Medical Department and Weight Category', 
             fontsize=22, fontweight='600', y=0.98, color='#1a1a1a')

# Weight categories in order of importance (highest to lowest)
weight_categories = ['Weight 5 (Highest)', 'Weight 4 (High)', 'Weight 3 (Medium)', 'Weight 2 (Low)', 'Weight 1 (Lowest)']

for idx, weight_cat in enumerate(weight_categories):
    ax = axes[idx]
    
    # Filter data for current weight category
    subset = df[df['Weight_Category_EN'] == weight_cat]
    
    if subset.empty:
        ax.text(0.5, 0.5, f'No data for {weight_cat}', ha='center', va='center', 
                transform=ax.transAxes, fontsize=16)
        ax.set_title(weight_cat, fontsize=16, fontweight='bold', pad=20)
        continue
    
    # Create position mapping for each department following the specified order
    # Get unique departments from current subset data
    departments_in_data = subset['科室名称'].unique().tolist()
    # Filter department_order to only include departments that exist in the current subset
    # and preserve the specified order
    departments = [dept for dept in department_order if dept in departments_in_data]
    # Add any departments from data that aren't in the specified order (just in case)
    for dept in departments_in_data:
        if dept not in departments:
            departments.append(dept)
    
    # Calculate bar positions manually for proper sorting within each department
    bar_width = 0.13
    num_models = len(subset['模型名称'].unique())
    
    for dept_idx, dept in enumerate(departments):
        dept_data = subset[subset['科室名称'] == dept].copy()
        
        # Create x positions for bars within this department
        base_x = dept_idx
        x_positions = [base_x + (i - (num_models-1)/2) * bar_width for i in range(len(models))]
        
        # Plot bars for this department following the specified model order
        for i, model in enumerate(models):
            model_row = dept_data[dept_data['模型名称'] == model]
            if not model_row.empty:
                score = model_row['评分'].values[0]
                color = model_color_map[model]
                
                ax.bar(x_positions[i], score, width=bar_width, 
                      color=color, alpha=0.9, edgecolor='white', linewidth=1.2)
    
    # Set x-axis ticks and labels
    ax.set_xticks(range(len(departments)))
    ax.set_xticklabels(departments)
    
    # Customize the subplot with modern styling - compact padding
    ax.set_title(weight_cat, 
                fontsize=16, fontweight='600', pad=15, color='#1a1a1a')
    ax.set_xlabel('Medical Departments', fontsize=14, fontweight='500', color='#2c3e50', labelpad=8)
    ax.set_ylabel('Performance Score', fontsize=14, fontweight='500', color='#2c3e50', labelpad=8)
    ax.set_ylim(0, 1.05)
    
    # Style axis labels
    ax.tick_params(axis='y', labelsize=12, colors='#2c3e50')
    
    # Enhance background (no grid)
    ax.set_facecolor('#fafafa')
    ax.grid(False)  # Remove grid lines
    ax.set_axisbelow(True)
    
    # Style the axes with more elegant lines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#d5d5d5')
    ax.spines['bottom'].set_color('#d5d5d5')
    ax.spines['left'].set_linewidth(1)
    ax.spines['bottom'].set_linewidth(1)
    
    # Rotate x-axis labels for better readability and prevent overlap
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9, color='#2c3e50')
    
    # Remove individual legends (we'll create a combined one)
    if ax.get_legend():
        ax.get_legend().remove()

# Create a combined legend in the top right with mapped model names
legend_elements = [Patch(facecolor=model_color_map[model], alpha=0.8, 
                         label=model_name_mapping.get(model, model)) 
                   for model in models if model in df['模型名称'].values]

# Position legend in top right corner of the figure with compact styling
legend = fig.legend(handles=legend_elements, 
                   bbox_to_anchor=(0.96, 0.96),  # Closer to edge
                   loc='upper right',
                   fontsize=9,  # Compact font size for legend items
                   title='AI Models',
                   title_fontsize=10,  # Compact title font size
                   frameon=True,
                   fancybox=False,
                   shadow=False,
                   borderpad=0.4)  # Minimal padding

# Style the legend with cleaner design
legend.get_frame().set_facecolor('#ffffff')
legend.get_frame().set_alpha(1.0)
legend.get_frame().set_edgecolor('#e0e0e0')
legend.get_frame().set_linewidth(1)
legend.get_title().set_color('#2c3e50')
legend.get_title().set_fontweight('600')

# Style legend text
for text in legend.get_texts():
    text.set_color('#2c3e50')

# Adjust layout to be more compact
plt.tight_layout()
plt.subplots_adjust(top=0.94, right=0.80, left=0.08, bottom=0.04, hspace=0.45)

# Ensure no value labels are displayed on bars

# Save the figure with higher quality
plt.savefig('./img/department_weight_chart_seaborn.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none', pad_inches=0.2)

# Show the plot
plt.show()

# Print summary statistics
print("=" * 50)
print("VISUALIZATION SUMMARY")
print("=" * 50)
# Get departments following the specified order
all_departments_in_data = df['科室名称'].unique().tolist()
ordered_departments = [dept for dept in department_order if dept in all_departments_in_data]
print(f"📊 Total Departments: {len(ordered_departments)} (ordered: {', '.join(ordered_departments)})")
print(f"🤖 Total Models: {len(models)}")
print(f"⚖️  Weight Categories: {len(weight_categories)}")

print("\n📈 Data Distribution:")
for weight_cat in weight_categories:
    filtered_df = df[df['Weight_Category_EN'] == weight_cat]
    if len(filtered_df) > 0:
        departments_in_filtered_data = filtered_df['科室名称'].unique().tolist()
        # Count departments following the specified order
        count = len([dept for dept in department_order if dept in departments_in_filtered_data])
    else:
        count = 0
    print(f"   {weight_cat}: {count} departments")

print("\n🎨 Color Mapping:")
for model, color in model_color_map.items():
    mapped_name = model_name_mapping.get(model, model)
    print(f"   {mapped_name}: {color}")

print("\n💡 Chart Features:")
print("   • Clean seaborn styling with subtle grid")
print("   • Legend positioned in top-right corner with increased margin")
print("   • 30° rotated department labels for readability")
print("   • Consistent 0-1.1 y-axis range across all subplots")
print("=" * 50) 