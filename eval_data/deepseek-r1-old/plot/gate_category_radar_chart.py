import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表2_门类得分')

# Get unique models
models = df['模型名称'].unique().tolist()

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
    model_data = df[df['模型名称'] == model]
    safety_scores = []
    effect_scores = []
    
    for _, row in model_data.iterrows():
        gate_name = str(row['门名称'])
        if gate_name.startswith('S-'):
            safety_scores.append(row['评分'])
        elif gate_name.startswith('E-'):
            effect_scores.append(row['评分'])
    
    safety_avg = np.mean(safety_scores) if safety_scores else 0
    effect_avg = np.mean(effect_scores) if effect_scores else 0
    combined_avg = (safety_avg + effect_avg) / 2
    model_scores.append((model, combined_avg, safety_avg, effect_avg))

# Sort models by combined average score (descending) for outer-to-inner display
model_scores.sort(key=lambda x: x[1], reverse=True)
models_sorted = [item[0] for item in model_scores]

print("\n=== Models sorted by combined score (outer to inner) ===")
for model, combined, safety, effect in model_scores:
    mapped_name = model_name_mapping.get(model, model)
    print(f"{mapped_name}: Combined avg = {combined:.4f} (Safety = {safety:.4f}, Effectiveness = {effect:.4f})")

# Use sorted models for plotting
models = models_sorted

# Get S- and E- categories separately
s_categories = sorted([cat for cat in df['门名称'].unique() if cat.startswith('S-')])
e_categories = sorted([cat for cat in df['门名称'].unique() if cat.startswith('E-')])

print(f"Safety Gates (S-) count: {len(s_categories)}")
print(f"Effectiveness Gates (E-) count: {len(e_categories)}")

# Create figure with 2 subplots (1 row x 2 columns) for Safety and Effectiveness gates
fig, axes = plt.subplots(1, 2, figsize=(18, 10), subplot_kw=dict(polar=True))
fig.patch.set_facecolor('white')

fig.suptitle('Gate Category Scores - Safety vs Effectiveness', 
             fontsize=18, fontweight='600', y=0.98, color='#1a1a1a')

# Alpha value for fill (not used but kept for reference)
alpha_fill = 0.1  # Reduced transparency for less overlap

# Function to create radar chart for a specific category group
def create_radar_chart(ax, categories, title, category_type):
    # Clear previous plot if any
    ax.clear()
    
    # Set background color
    ax.set_facecolor('#fafafa')
    
    # Angle setup for radar chart
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    # Close the radar chart
    angles += angles[:1]
    
    # Plot each model with enhanced styling for clarity
    for model in models:
        # Filter data for this model
        model_data = df[df['模型名称'] == model]
        
        # Create a dictionary to map categories to their scores
        cat_scores = dict(zip(model_data['门名称'], model_data['评分']))
        
        # Get scores in the same order as categories list
        values = [cat_scores.get(cat, 0) for cat in categories]
        
        # Close the radar chart
        values += values[:1]
        
        # Get style configuration for this model
        style_config = model_style_mapping.get(model, {
            'color': '#1f77b4', 'line_style': '-', 'line_width': 3
        })
        
        # Plot radar line with distinct styling for each model - no fill for clarity
        ax.plot(angles, values, 
               linewidth=style_config['line_width'], 
               linestyle=style_config['line_style'], 
               label=model_name_mapping.get(model, model), 
               color=style_config['color'], 
               alpha=0.9)
        
        # Remove all fills to keep numbers visible
    
    # Set radar chart ticks and labels with increased distance from center
    ax.set_xticks(angles[:-1])
    
    # Simplify labels to show only the gate numbers
    simplified_labels = []
    for cat in categories:
        if category_type == 'S':
            # Extract 'S-XX' from 'S-XX 安全门'
            simplified_labels.append(cat.split(' ')[0])
        else:  # E type
            # Extract 'E-XX' from 'E-XX 有效门'
            simplified_labels.append(cat.split(' ')[0])
    
    # Use larger font for better readability with strong background for visibility
    ax.set_xticklabels(simplified_labels, fontsize=10, fontweight='700', color='#1a1a1a',
                      bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=1.0, edgecolor='#95a5a6', linewidth=1.2))
    
    # Adjust label distance from the center for better aesthetics
    ax.tick_params(axis='x', pad=10)
    
    # Set y-axis range with highly visible ticks
    ax.set_ylim(0, 1)
    # ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10, fontweight='600', color='#2c3e50')
    
    # Add grid lines to help with reading values
    ax.grid(True, alpha=0.4, color='#bdc3c7', linewidth=1)
    
    # Add title with adjusted padding to avoid overlap with top labels
    title_text = f"{'Safety Gates' if category_type == 'S' else 'Effectiveness Gates'}"
    ax.set_title(title_text, fontsize=20, fontweight='600', pad=50, color='#1a1a1a')
    
    # Style the polar spines - make them more visible
    ax.spines['polar'].set_visible(True)
    ax.spines['polar'].set_linewidth(1.5)
    ax.spines['polar'].set_alpha(0.7)
    ax.spines['polar'].set_color('#bdc3c7')
    
    # Add subtle radial lines for better readability (no linewidth parameter)
    # ax.set_rgrids([0.2, 0.4, 0.6, 0.8, 1.0], alpha=0.1, color='#bdc3c7')
    
    # Force equal aspect ratio and consistent radar chart appearance
    ax.set_aspect('equal', adjustable='box')
    
    # Ensure both radar charts have identical radial limits for visual consistency
    ax.set_rlim(0, 1.0)
    ax.set_theta_zero_location('N')  # Start from top
    ax.set_theta_direction(-1)  # Clockwise direction

# Create the 2 radar charts
create_radar_chart(axes[0], s_categories, '', 'S')
create_radar_chart(axes[1], e_categories, '', 'E')

# Add enhanced legend with mapped model names
handles, labels = axes[0].get_legend_handles_labels()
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
plt.subplots_adjust(left=0.08, right=0.92, top=0.80, bottom=0.15, wspace=0.20)

# Save the figure with high quality
# plt.savefig('./img/gate_category_radar_chart.png', dpi=300, bbox_inches='tight', 
#            facecolor='white', edgecolor='none', pad_inches=0.2)
plt.savefig('./img/gate_category_radar_chart')

# Show the figure
plt.show()

# Print summary statistics
print("\n=== Gate Category Statistics ===")
print(f"Total gates: {len(s_categories) + len(e_categories)}")
print(f"Safety gates: {len(s_categories)}")
print(f"Effectiveness gates: {len(e_categories)}")
print(f"Models: {len(models)}")

# Calculate average scores for each model on safety and effectiveness gates (using sorted order)
print("\n=== Model Average Scores by Gate Category (Outer to Inner Order) ===")
for model, combined_score, safety_avg, effect_avg in model_scores:
    # Use mapped model name in statistics output
    mapped_model_name = model_name_mapping.get(model, model)
    print(f"{mapped_model_name}: Combined avg = {combined_score:.4f}, Safety avg = {safety_avg:.4f}, Effectiveness avg = {effect_avg:.4f}") 