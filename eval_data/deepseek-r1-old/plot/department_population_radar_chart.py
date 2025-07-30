import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math

# Set a clean, modern aesthetic with seaborn
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.1)
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.spines.left'] = False
plt.rcParams['axes.spines.bottom'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Read the Excel file
df_dept = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表4_科室得分')
df_pop = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表5_人群得分')

# Define the department order as specified
department_order = ["CV", "RS", "NE", "GI", "HEP", "REN", "ENDO", "IMM", "HEM", "DER", "PED", "OBG", "PSY", "OPH", "ORL", "DENT", "MSK", "ID", "PHARM", "IMG", "LAB", "INT", "REHAB", "RT", "ONC", "THBS"]

# Define the population order as specified
population_order = ['NB', 'INF', 'CH', 'TEEN', 'AM', 'AF', 'PRG', 'EL', 'IMC', 'CKD', 'CLD']

# Get unique departments from data and models
departments_in_data = df_dept['科室名称'].unique().tolist()
populations_in_data = df_pop['人群类别'].unique().tolist()
models = df_dept['模型名称'].unique().tolist()

# Filter department_order to only include departments that exist in the data
# and preserve the specified order
departments = [dept for dept in department_order if dept in departments_in_data]

# Add any departments from data that aren't in the specified order (just in case)
for dept in departments_in_data:
    if dept not in departments:
        departments.append(dept)

# Filter population_order to only include populations that exist in the data
# and preserve the specified order
populations = [pop for pop in population_order if pop in populations_in_data]

# Add any populations from data that aren't in the specified order (just in case)
for pop in populations_in_data:
    if pop not in populations:
        populations.append(pop)

# Define model name mapping (consistent with radar_chart.py)
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}

# Define model style mapping (colors, line styles, line widths)
line_width = 2
model_style_mapping = {
    'claude': {'color': '#1f77b4', 'line_style': 'solid', 'line_width': line_width},      # Blue, solid
    'gemini': {'color': '#ff7f0e', 'line_style': 'dashed', 'line_width': line_width},     # Orange, dashed
    'mg': {'color': '#2ca02c', 'line_style': 'dashdot', 'line_width': line_width},         # Green, dash-dot
    'ds': {'color': '#d62728', 'line_style': 'dotted', 'line_width': line_width},          # Red, dotted
    'o3': {'color': '#9467bd', 'line_style': 'dashdot', 'line_width': line_width},          # Purple, dash-dot
    'qwen': {'color': '#8c564b', 'line_style': 'dashed', 'line_width': line_width}        # Brown, dashed
}

# Calculate average scores for each model and sort them from highest to lowest
model_scores = []
for model in models:
    model_data_dept = df_dept[df_dept['模型名称'] == model]
    safety_avg_dept = np.mean(model_data_dept['安全性评分']) if len(model_data_dept) else 0
    effect_avg_dept = np.mean(model_data_dept['有效性评分']) if len(model_data_dept) else 0
    combined_avg = (safety_avg_dept + effect_avg_dept) / 2
    model_scores.append((model, combined_avg, safety_avg_dept, effect_avg_dept))

# Sort models by combined average score (descending) for outer-to-inner display
model_scores.sort(key=lambda x: x[1], reverse=True)
models_sorted = [item[0] for item in model_scores]

print("\n=== Models sorted by combined score (outer to inner) ===")
for model, combined, safety, effect in model_scores:
    mapped_name = model_name_mapping.get(model, model)
    print(f"{mapped_name}: Combined avg = {combined:.4f} (Safety = {safety:.4f}, Effectiveness = {effect:.4f})")

# Create figure with 2x2 subplots layout
fig, axes = plt.subplots(2, 2, figsize=(18, 10), subplot_kw=dict(polar=True))
fig.patch.set_facecolor('white')
fig.suptitle('Comparative Performance of Models Across Departments and Populations', 
             fontsize=18, fontweight='600', y=0.98, color='#1a1a1a')

# Alpha value for fill (not used but kept for reference)
alpha_fill = 0.1

# Score columns mapping
score_columns = ['安全性评分', '有效性评分']
score_titles = ['Safety', 'Effectiveness']

# Function to create radar chart
def create_radar_chart(ax, data_df, categories, score_column, title_prefix):
    # Clear previous plot if any
    ax.clear()
    
    # Set background color
    ax.set_facecolor('#fafafa')
    
    # Angle setup for radar chart
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    # Close the radar chart
    angles += angles[:1]
    
    # Plot each model with enhanced styling (using sorted order)
    for i, model in enumerate(models_sorted):
        # Filter data for this model
        model_data = data_df[data_df['模型名称'] == model]
        
        # Create a dictionary to map categories to their scores
        if '科室名称' in data_df.columns:
            cat_scores = dict(zip(model_data['科室名称'], model_data[score_column]))
        else:
            cat_scores = dict(zip(model_data['人群类别'], model_data[score_column]))
        
        # Get scores in the same order as categories list
        values = [cat_scores.get(cat, 0) for cat in categories]
        
        # Close the radar chart
        values += values[:1]
        
        # Get style configuration for this model
        style_config = model_style_mapping.get(model, {
            'color': '#1f77b4', 'line_style': 'solid', 'line_width': 2
        })
        
        # Plot radar line with distinct styling for each model
        ax.plot(angles, values, 
               linewidth=style_config['line_width'], 
               linestyle=style_config['line_style'], 
               label=model_name_mapping.get(model, model), 
               color=style_config['color'], 
               alpha=0.9)
    
    # Set radar chart ticks and labels
    ax.set_xticks(angles[:-1])
    
    # Use category names with better styling
    ax.set_xticklabels(categories, fontsize=9, fontweight='700', color='#1a1a1a',
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=1.0, 
                               edgecolor='#95a5a6', linewidth=1.2))
    
    # Adjust label distance from the center for better aesthetics
    ax.tick_params(axis='x', pad=8)
    
    # Set y-axis range with highly visible ticks
    ax.set_ylim(0, 1)
    # ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10, fontweight='600', color='#2c3e50')
    
    
    # Add grid lines to help with reading values
    ax.grid(True, alpha=0.4, color='#bdc3c7', linewidth=1)
    
    # Add title (removed to match the original image style)
    # ax.set_title(title_prefix, fontsize=16, fontweight='600', pad=20, color='#1a1a1a')
    
    # Style the polar spines
    ax.spines['polar'].set_visible(True)
    ax.spines['polar'].set_linewidth(1.5)
    ax.spines['polar'].set_alpha(0.7)
    ax.spines['polar'].set_color('#bdc3c7')
    
    # Add subtle radial lines for better readability
    # ax.set_rgrids([0.2, 0.4, 0.6, 0.8, 1.0], alpha=0.1, color='#bdc3c7')

# Create the 2x2 radar charts
# Layout according to the image: 
# Row 0, Col 0: Department Safety
# Row 0, Col 1: Population Safety  
# Row 1, Col 0: Department Effectiveness
# Row 1, Col 1: Population Effectiveness

# Safety scores (first row)
create_radar_chart(axes[0, 0], df_dept, departments, '安全性评分', 'Department Safety')
create_radar_chart(axes[0, 1], df_pop, populations, '安全性评分', 'Population Safety')

# Effectiveness scores (second row)
create_radar_chart(axes[1, 0], df_dept, departments, '有效性评分', 'Department Effectiveness')
create_radar_chart(axes[1, 1], df_pop, populations, '有效性评分', 'Population Effectiveness')

# Add section headers at the top - adjusted positions
section_titles = ['Department', 'Population']
for i, title in enumerate(section_titles):
    plt.figtext(0.31 + i*0.37, 0.92, title, fontsize=16, fontweight='600', ha='center', 
                color='#1a1a1a')

# Add row labels on the left side - adjusted positions
row_labels = ['Safety', 'Effectiveness']
for i, label in enumerate(row_labels):
    plt.figtext(0.18, 0.73 - i*0.42, label, fontsize=14, fontweight='600', ha='center', 
                rotation=90, va='center', color='#1a1a1a')

# Add enhanced legend with mapped model names
handles, labels = axes[0, 0].get_legend_handles_labels()
legend = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.08),
           ncol=6, fontsize=11, frameon=True, facecolor='#f8f9fa',
           title='AI Models', title_fontsize=12, borderpad=1.5, columnspacing=1.0)
legend.get_frame().set_linewidth(1.5)
legend.get_frame().set_edgecolor('#bdc3c7')
legend.get_frame().set_alpha(0.95)
# Remove boxstyle line as it's not available for legend frames
legend.get_title().set_color('#1a1a1a')
legend.get_title().set_fontweight('600')

# Style legend text for better visibility
for text in legend.get_texts():
    text.set_color('#2c3e50')
    text.set_fontweight('500')

# Adjust layout with optimized spacing for better visual balance
plt.tight_layout()
plt.subplots_adjust(left=0.05, right=0.95, bottom=0.16, top=0.85, wspace=-0.3, hspace=0.35)

# Save the figure with high quality
plt.savefig('./img/department_population_radar_chart')

# Show the figure
plt.show()

# Print summary statistics
print("\n=== Summary Statistics ===")
print(f"Total departments: {len(departments)}")
print(f"Total populations: {len(populations)}")
print(f"Models: {len(models_sorted)}")

# Calculate average scores for each model (using sorted order)
print("\n=== Model Average Scores by Department and Population (Outer to Inner Order) ===")
print("Department Scores:")
for model, combined_score, safety_avg, effect_avg in model_scores:
    mapped_model_name = model_name_mapping.get(model, model)
    print(f"  {mapped_model_name}: Combined avg = {combined_score:.4f}, Safety avg = {safety_avg:.4f}, Effectiveness avg = {effect_avg:.4f}")

print("\nPopulation Scores:")
for model in models_sorted:
    model_data = df_pop[df_pop['模型名称'] == model]
    safety_avg = np.mean(model_data['安全性评分']) if len(model_data) else 0
    effect_avg = np.mean(model_data['有效性评分']) if len(model_data) else 0
    mapped_model_name = model_name_mapping.get(model, model)
    print(f"  {mapped_model_name}: Safety avg = {safety_avg:.4f}, Effectiveness avg = {effect_avg:.4f}") 