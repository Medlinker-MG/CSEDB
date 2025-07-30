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
df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表4_科室得分')

# Define the department order as specified
department_order = ["CV", "RS", "NE", "GI", "HEP", "REN", "ENDO", "IMM", "HEM", "DER", "PED", "OBG", "PSY", "OPH", "ORL", "DENT", "MSK", "ID", "PHARM", "IMG", "LAB", "INT", "REHAB", "RT", "ONC", "THBS"]

# Get unique departments from data and models
departments_in_data = df['科室名称'].unique().tolist()
models = df['模型名称'].unique().tolist()

# Filter department_order to only include departments that exist in the data
# and preserve the specified order
departments = [dept for dept in department_order if dept in departments_in_data]

# Add any departments from data that aren't in the specified order (just in case)
for dept in departments_in_data:
    if dept not in departments:
        departments.append(dept)

# Define model name mapping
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
    'claude': {'color': '#1f77b4', 'line_style': 'solid', 'line_width': line_width},      # Blue, dotted
    'gemini': {'color': '#ff7f0e', 'line_style': 'dashed', 'line_width': line_width},     # Orange, dashed
    'mg': {'color': '#2ca02c', 'line_style': 'dashdot', 'line_width': line_width},         # Green, dash-dot
    'ds': {'color': '#d62728', 'line_style': 'dotted', 'line_width': line_width},          # Red, dotted
    'o3': {'color': '#9467bd', 'line_style': 'dashdot', 'line_width': line_width},          # Purple, dash-dot
    'qwen': {'color': '#8c564b', 'line_style': 'dashed', 'line_width': line_width}        # Brown, dashed
}

# Calculate average scores for each model and sort them from highest to lowest
model_scores = []
for model in models:
    model_data = df[df['模型名称'] == model]
    safety_avg = np.mean(model_data['安全性评分']) if len(model_data) else 0
    effect_avg = np.mean(model_data['有效性评分']) if len(model_data) else 0
    combined_avg = (safety_avg + effect_avg) / 2
    model_scores.append((model, combined_avg, safety_avg, effect_avg))

# Sort models by combined average score (descending) for outer-to-inner display
model_scores.sort(key=lambda x: x[1], reverse=True)
models_sorted = [item[0] for item in model_scores]

print("\n=== Models sorted by combined score (outer to inner) ===")
for model, combined, safety, effect in model_scores:
    mapped_name = model_name_mapping.get(model, model)
    print(f"{mapped_name}: Combined avg = {combined:.4f} (Safety = {safety:.4f}, Effectiveness = {effect:.4f})")

# Split departments into 4 groups
n = len(departments)
group_size = math.ceil(n / 4)
department_groups = [departments[i:i+group_size] for i in range(0, n, group_size)]

# Create figure with 8 subplots (2 rows x 4 columns) for Safety and Effectiveness scores
fig, axes = plt.subplots(2, 4, figsize=(18, 10), subplot_kw=dict(polar=True))
fig.patch.set_facecolor('white')
fig.suptitle('Model Performance by Medical Department', 
             fontsize=18, fontweight='600', y=0.98, color='#1a1a1a')

# Column titles and score columns
col_titles = ['Safety Score', 'Effectiveness Score']
score_columns = ['安全性评分', '有效性评分']

# Alpha value for fill (not used but kept for reference)
alpha_fill = 0.1  # Reduced transparency for less overlap

# Function to create radar chart for a specific department group
def create_radar_chart(ax, score_column, title, dept_group, group_num):
    # Clear previous plot if any
    ax.clear()
    
    # Set background color
    ax.set_facecolor('#fafafa')
    
    # Angle setup for radar chart (specific to this department group)
    angles = np.linspace(0, 2*np.pi, len(dept_group), endpoint=False).tolist()
    # Close the radar chart
    angles += angles[:1]
    
    # Plot each model with enhanced styling (using sorted order)
    for i, model in enumerate(models_sorted):
        # Filter data for this model
        model_data = df[df['模型名称'] == model]
        
        # Create a dictionary to map departments to their scores
        dept_scores = dict(zip(model_data['科室名称'], model_data[score_column]))
        
        # Get scores in the same order as departments list
        values = [dept_scores.get(dept, 0) for dept in dept_group]
        
        # Close the radar chart
        values += values[:1]
        
        # Get style configuration for this model
        style_config = model_style_mapping.get(model, {
            'color': '#1f77b4', 'line_style': '-', 'line_width': 2
        })
        
        # Plot radar line with distinct styling for each model - no fill for clarity
        ax.plot(angles, values, 
               linewidth=style_config['line_width'], 
               linestyle=style_config['line_style'], 
               label=model_name_mapping.get(model, model), 
               color=style_config['color'], 
               alpha=0.9)
        
        # Remove fill to keep consistency with es_radar_chart.py
    
    # Set radar chart ticks and labels
    ax.set_xticks(angles[:-1])
    
    # Use department names with better styling
    ax.set_xticklabels(dept_group, fontsize=10, fontweight='700', color='#1a1a1a',
                      bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=1.0, edgecolor='#95a5a6', linewidth=1.2))
    
    # Adjust label distance from the center for better aesthetics
    ax.tick_params(axis='x', pad=10)
    
    # Set y-axis range with highly visible ticks
    ax.set_ylim(0, 1)
    # ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10, fontweight='600', color='#2c3e50')
    
    # Add grid lines to help with reading values
    ax.grid(True, alpha=0.4, color='#bdc3c7', linewidth=1)
    
    # Style the polar spines - make them more visible
    ax.spines['polar'].set_visible(True)
    ax.spines['polar'].set_linewidth(1.5)
    ax.spines['polar'].set_alpha(0.7)
    ax.spines['polar'].set_color('#bdc3c7')
    
    # Add subtle radial lines for better readability
    # ax.set_rgrids([0.2, 0.4, 0.6, 0.8, 1.0], alpha=0.1, color='#bdc3c7')

# Create the 8 radar charts in 2 rows x 4 columns layout
# Layout: Safety Score (cols 0-1), Effectiveness Score (cols 2-3)
for row in range(2):
    for score_type in range(2):  # 2 score types
        for group_in_type in range(2):  # 2 groups per score type
            col = score_type * 2 + group_in_type  # Calculate column position
            group_idx = row * 2 + group_in_type  # Calculate which department group
            
            if group_idx < len(department_groups):
                dept_group = department_groups[group_idx]
                create_radar_chart(axes[row, col], score_columns[score_type], 
                                 col_titles[score_type], dept_group, group_idx + 1)
            else:
                # Hide empty subplots
                axes[row, col].axis('off')

# Add a beautiful vertical divider line in the middle
import matplotlib.lines as mlines
divider_line = mlines.Line2D([0.5, 0.5], [0.14, 0.88], 
                            color='#bdc3c7', linewidth=2, alpha=0.8,
                            linestyle='-', transform=fig.transFigure)
fig.add_artist(divider_line)

# Add subtle decorative elements at the top and bottom of the divider
from matplotlib.patches import Circle
top_circle = Circle((0.5, 0.88), 0.008, color='#bdc3c7', alpha=0.8, transform=fig.transFigure)
bottom_circle = Circle((0.5, 0.14), 0.008, color='#bdc3c7', alpha=0.8, transform=fig.transFigure)
fig.add_artist(top_circle)
fig.add_artist(bottom_circle)

# Add enhanced section headers with consistent styling
section_positions = [1/4, 3/4]  # Positions for the 2 sections
section_titles = ['Safety Score', 'Effectiveness Score']
section_colors = ['#3498db', '#2ecc71']  # Blue, Green - more consistent with tab10

for i, (pos, title, color) in enumerate(zip(section_positions, section_titles, section_colors)):
    plt.figtext(pos, 0.92, title, fontsize=18, fontweight='600', ha='center', 
                bbox=dict(boxstyle="round,pad=0.6", facecolor=color, alpha=0.9, edgecolor='white', linewidth=2), 
                color='white')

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
plt.subplots_adjust(left=0.05, right=0.95, bottom=0.16, top=0.85, wspace=0.25, hspace=0.35)

# Save the figure with high quality
# plt.savefig('./img/department_radar_charts.png', dpi=300, bbox_inches='tight', 
#            facecolor='white', edgecolor='none', pad_inches=0.2)
plt.savefig('./img/department_radar_charts')

# Show the figure
plt.show()

# Print summary statistics
print("\n=== Department Statistics ===")
print(f"Total departments: {len(departments)}")
print(f"Models: {len(models_sorted)}")

# Calculate average scores for each model on safety and effectiveness (using sorted order)
print("\n=== Model Average Scores by Department (Outer to Inner Order) ===")
for model, combined_score, safety_avg, effect_avg in model_scores:
    # Use mapped model name in statistics output
    mapped_model_name = model_name_mapping.get(model, model)
    print(f"{mapped_model_name}: Combined avg = {combined_score:.4f}, Safety avg = {safety_avg:.4f}, Effectiveness avg = {effect_avg:.4f}") 