import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

# Set random seed for reproducibility
np.random.seed(2048)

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

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# Read the worst-at-k data
with open('../worst_at_k.jsonl', 'r', encoding='utf-8') as f:
    data = []
    for line in f:
        data.append(json.loads(line))

# Define model name mapping (consistent with seaborn_overall_score.py)
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}

# Extract all models and calculate average worst-at-k scores
all_models = ['o3', 'mg', 'qwen', 'gemini', 'claude', 'ds']  # Order based on performance
selected_k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # Only calculate and plot these k values
worst_at_k_data = {}

for model in all_models:
    all_case_scores = []
    
    # Collect scores from all test cases
    for case in data:
        case_data = list(case.values())[0]  # Get the first (and only) value
        if model in case_data:
            all_case_scores.append(case_data[model])
    
    # Calculate worst-at-k scores for selected k values only
    if all_case_scores:
        scores_array = np.array(all_case_scores)  # Shape: (num_cases, num_samples)
        worst_at_k_scores = []
        
        for k in selected_k_values:
            # For each test case, take the minimum (worst) score among k randomly selected samples
            worst_scores_for_k = []
            for case_scores in scores_array:
                # Allow replacement if k > number of available scores (10)
                replace_needed = k > len(case_scores)
                worst_score = np.min(np.random.choice(case_scores, size=k, replace=replace_needed))
                worst_scores_for_k.append(worst_score)
            
            # Average across all test cases
            avg_worst_at_k = np.mean(worst_scores_for_k)
            worst_at_k_scores.append(avg_worst_at_k)
        
        worst_at_k_data[model] = worst_at_k_scores

# Create figure with modern styling
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor('white')

# Create a modern color palette (matching the original figure colors)
colors = {
    'claude': '#1f77b4',  # Blue
    'gemini': '#ff7f0e',  # Orange
    'mg': '#2ca02c',      # Green
    'ds': '#d62728',      # Red
    'o3': '#9467bd',      # Purple
    'qwen': '#8c564b'     # Brown
}

# Sort models by their final worst-at-k score (k=10) in descending order
models_with_scores = []
for model in all_models:
    if model in worst_at_k_data:
        final_score = worst_at_k_data[model][-1]  # Last element is k=10 score
        models_with_scores.append((model, final_score))

# Sort by final score in descending order (highest first)
models_with_scores.sort(key=lambda x: x[1], reverse=True)
sorted_models = [model for model, _ in models_with_scores]

# Plot lines for each model in sorted order
k_values = selected_k_values  # Use the selected k values

for model in sorted_models:
    mapped_name = model_name_mapping.get(model, model)
    ax.plot(k_values, worst_at_k_data[model], 
            color=colors[model], 
            linewidth=2.5,
            marker='o',
            markersize=6,
            alpha=0.9,
            label=mapped_name)

# Customize the plot with modern styling
ax.set_title('Worst-case score at k samples across different models', 
            fontsize=20, fontweight='600', pad=25, color='#1a1a1a')
ax.set_xlabel('Number of samples (k)', fontsize=14, fontweight='500', color='#2c3e50', labelpad=15)
ax.set_ylabel('Score', fontsize=14, fontweight='500', color='#2c3e50', labelpad=15)

# Set axis limits to match the original figure
ax.set_xlim(1, max(k_values))
ax.set_ylim(0, 1.0)

# Set x-axis ticks to show selected k values
ax.set_xticks(k_values)
ax.tick_params(axis='both', labelsize=11, colors='#2c3e50')

# Enhance background
ax.set_facecolor('#fafafa')
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax.set_axisbelow(True)

# Style the axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#d5d5d5')
ax.spines['bottom'].set_color('#d5d5d5')
ax.spines['left'].set_linewidth(1)
ax.spines['bottom'].set_linewidth(1)

# Create a styled legend
legend = ax.legend(loc='upper right',
                  frameon=True,
                  fancybox=False,
                  shadow=False,
                  fontsize=11,
                  bbox_to_anchor=(0.98, 0.98))

# Style the legend
legend.get_frame().set_facecolor('#ffffff')
legend.get_frame().set_alpha(0.95)
legend.get_frame().set_edgecolor('#e0e0e0')
legend.get_frame().set_linewidth(1)

for text in legend.get_texts():
    text.set_color('#2c3e50')

# Add figure caption
# fig.text(0.125, 0.02, 'Figure 7: Worst-at-k performance for various OpenAI\nmodels, up to k = {}.'.format(max(k_values)), 
#          fontsize=12, color='#2c3e50', ha='left', va='bottom')

# Adjust layout
plt.tight_layout()
plt.subplots_adjust(bottom=0.15)

# Save the figure with higher quality
plt.savefig('./img/worst_at_k_performance')

# Show the plot
plt.show()

# Print some statistics
print("Worst-at-k performance data summary:")
for model in all_models:
    if model in worst_at_k_data:
        mapped_name = model_name_mapping.get(model, model)
        final_score = worst_at_k_data[model][-1]
        print(f"{mapped_name}: Final worst-at-k score = {final_score:.4f}") 