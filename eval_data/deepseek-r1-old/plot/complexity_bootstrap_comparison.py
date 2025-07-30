# complexity_bootstrap_comparison.py
# This script analyzes and visualizes model performance on simple vs complex cases using bootstrap methods

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests
import argparse
import os
import pickle
from matplotlib.patches import Rectangle
import pandas as pd  # Added for Excel export

# Set seaborn style for better aesthetics - matching bootstrap_statistical_comparison_paired.py
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.2)
plt.rcParams["font.family"] = ["Arial", "sans-serif"]
plt.rcParams["axes.spines.left"] = True
plt.rcParams["axes.spines.bottom"] = True
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#fafafa"

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

def extract_case_id_data(raw_data_with_ids):
    case_ids = [item[0] for item in raw_data_with_ids]
    weights = [item[1] for item in raw_data_with_ids]
    scores = [item[2] for item in raw_data_with_ids]
    return case_ids, weights, scores

def weighted_bootstrap_ci_with_case_ids(raw_data_with_ids, n_bootstrap=10000, confidence_level=0.95):
    case_ids, weights, scores = extract_case_id_data(raw_data_with_ids)
    case_ids = np.array(case_ids)
    weights = np.array(weights)
    scores = np.array(scores)
    n = len(case_ids)
    bootstrap_weighted_means = []
    np.random.seed(42)
    for _ in range(n_bootstrap):
        sampled_indices = np.random.choice(n, size=n, replace=True)
        sampled_weights = weights[sampled_indices]
        sampled_scores = scores[sampled_indices]
        weighted_mean = np.sum(sampled_weights * sampled_scores) / np.sum(sampled_weights)
        bootstrap_weighted_means.append(weighted_mean)
    bootstrap_weighted_means = np.array(bootstrap_weighted_means)
    alpha = 1 - confidence_level
    ci_lower = np.percentile(bootstrap_weighted_means, alpha/2 * 100)
    ci_upper = np.percentile(bootstrap_weighted_means, (1 - alpha/2) * 100)
    return ci_lower, ci_upper

def weighted_bootstrap_two_sample_test(simple_data, complex_data, n_bootstrap=10000):
    np.random.seed(42)
    # Extract weights and scores
    _, simple_weights, simple_scores = extract_case_id_data(simple_data)
    _, complex_weights, complex_scores = extract_case_id_data(complex_data)
    simple_weights = np.array(simple_weights)
    simple_scores = np.array(simple_scores)
    complex_weights = np.array(complex_weights)
    complex_scores = np.array(complex_scores)
    # Observed weighted means
    simple_mean = np.sum(simple_weights * simple_scores) / np.sum(simple_weights)
    complex_mean = np.sum(complex_weights * complex_scores) / np.sum(complex_weights)
    observed_diff = simple_mean - complex_mean
    # Combined data for resampling
    combined_weights = np.concatenate([simple_weights, complex_weights])
    combined_scores = np.concatenate([simple_scores, complex_scores])
    n_simple = len(simple_data)
    n_complex = len(complex_data)
    bootstrap_diffs = []
    for _ in range(n_bootstrap):
        # Resample for simple and complex groups independently
        simple_indices = np.random.choice(len(combined_weights), size=n_simple, replace=True)
        complex_indices = np.random.choice(len(combined_weights), size=n_complex, replace=True)
        bootstrap_simple_weights = combined_weights[simple_indices]
        bootstrap_simple_scores = combined_scores[simple_indices]
        bootstrap_complex_weights = combined_weights[complex_indices]
        bootstrap_complex_scores = combined_scores[complex_indices]
        bootstrap_simple_mean = np.sum(bootstrap_simple_weights * bootstrap_simple_scores) / np.sum(bootstrap_simple_weights)
        bootstrap_complex_mean = np.sum(bootstrap_complex_weights * bootstrap_complex_scores) / np.sum(bootstrap_complex_weights)
        bootstrap_diff = bootstrap_simple_mean - bootstrap_complex_mean
        bootstrap_diffs.append(bootstrap_diff)
    bootstrap_diffs = np.array(bootstrap_diffs)
    # Two-sided p-value
    p_value = np.sum(np.abs(bootstrap_diffs) >= np.abs(observed_diff)) / n_bootstrap
    return p_value

def calculate_weighted_mean_from_case_data(case_data):
    _, weights, scores = extract_case_id_data(case_data)
    weights = np.array(weights)
    scores = np.array(scores)
    return np.sum(weights * scores) / np.sum(weights)

def get_significance_symbol(p_value):
    if p_value <= 0.0001:
        return "****"
    elif p_value <= 0.001:
        return "***"
    elif p_value <= 0.01:
        return "**"
    elif p_value <= 0.05:
        return "*"
    else:
        return "NS"

def add_significance_bracket(ax, pos1, pos2, y_pos, p_val, max_val, bracket_height=0.02, line_width=1.5, line_color="#2c3e50"):
    ax.plot([pos1, pos2], [y_pos, y_pos], color=line_color, linewidth=line_width)
    ax.plot([pos1, pos1], [y_pos - bracket_height, y_pos + bracket_height], color=line_color, linewidth=line_width)
    ax.plot([pos2, pos2], [y_pos - bracket_height, y_pos + bracket_height], color=line_color, linewidth=line_width)
    symbol = get_significance_symbol(p_val)
    ax.text((pos1 + pos2) / 2, y_pos + 0.01, symbol, ha="center", va="bottom", fontsize=10, color=line_color, fontweight="bold")
    return y_pos + 0.05

def main():
    parser = argparse.ArgumentParser(description='Bootstrap comparison of simple vs complex cases')
    parser.add_argument('--json', default='bootstrap/complexity_results.json', help='Input JSON file')
    parser.add_argument('--output', default='./img/complexity_bootstrap_comparison', help='Output image path')
    args = parser.parse_args()
    
    with open(args.json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    models = ["mg", "ds", "o3", "gemini", "qwen", "claude"]
    averaged_exp_data = data["averaged_experiment"]
    raw_simple_data = averaged_exp_data["raw_simple_data"]
    raw_complex_data = averaged_exp_data["raw_complex_data"]
    
    results = {}
    confidence_intervals = {}
    for model in models:
        simple_mean = calculate_weighted_mean_from_case_data(raw_simple_data[model])
        complex_mean = calculate_weighted_mean_from_case_data(raw_complex_data[model])
        simple_ci_lower, simple_ci_upper = weighted_bootstrap_ci_with_case_ids(raw_simple_data[model])
        complex_ci_lower, complex_ci_upper = weighted_bootstrap_ci_with_case_ids(raw_complex_data[model])
        p_val = weighted_bootstrap_two_sample_test(raw_simple_data[model], raw_complex_data[model])
        results[model] = {
            'simple_mean': simple_mean,
            'complex_mean': complex_mean,
            'simple_error': max(simple_mean - simple_ci_lower, simple_ci_upper - simple_mean),
            'complex_error': max(complex_mean - complex_ci_lower, complex_ci_upper - complex_mean),
            'p_value': p_val
        }
        confidence_intervals[model] = {
            "simple_ci_lower": simple_ci_lower,
            "simple_ci_upper": simple_ci_upper,
            "complex_ci_lower": complex_ci_lower,
            "complex_ci_upper": complex_ci_upper,
        }
    
    # Sort models by simple_mean descending
    sorted_models = sorted(models, key=lambda x: results[x]['simple_mean'], reverse=True)
    
    # Model name mapping
    model_name_mapping = {
        "claude": "Claude-3.7-Sonnet(20250219)",
        "gemini": "Gemini-2.5-Pro(20250506)",
        "mg": "MG-0623",
        "ds": "Deepseek-R1-0528",
        "o3": "o3(20250416)",
        "qwen": "Qwen3-235B-A22B",
    }
    
    fig, ax = plt.subplots(figsize=(15, 8))  # Matching figsize from weight_scores_comparison.py
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")
    ax.grid(False)
    
    bar_width = 0.35
    group_spacing = 1.5
    base_positions = np.arange(len(sorted_models)) * group_spacing
    
    max_bracket_height = 0
    for model_idx, model in enumerate(sorted_models):
        group_center = base_positions[model_idx]
        simple_pos = group_center - bar_width / 2
        complex_pos = group_center + bar_width / 2
        
        # Unified colors: light blue for simple, dark blue for complex
        simple_color = '#aec7e8'  # Light blue
        complex_color = '#1f77b4' # Dark blue
        
        # Simple bar
        ax.bar(simple_pos, results[model]['simple_mean'], width=bar_width, color=simple_color, alpha=0.9,
               edgecolor="white", linewidth=1.2, yerr=results[model]['simple_error'], capsize=3,
               error_kw={"color": "#2c3e50", "alpha": 0.6, "linewidth": 1.5, "capthick": 1.5})
        # Complex bar
        ax.bar(complex_pos, results[model]['complex_mean'], width=bar_width, color=complex_color, alpha=0.9,
               edgecolor="white", linewidth=1.2, yerr=results[model]['complex_error'], capsize=3,
               error_kw={"color": "#2c3e50", "alpha": 0.6, "linewidth": 1.5, "capthick": 1.5})
        
        # Add value labels matching reference
        ax.text(simple_pos, results[model]['simple_mean'] + results[model]['simple_error'] + 0.015,
                f"{results[model]['simple_mean']:.3f}", ha="center", va="bottom", fontsize=8, color="#2c3e50", fontweight="bold")
        ax.text(complex_pos, results[model]['complex_mean'] + results[model]['complex_error'] + 0.015,
                f"{results[model]['complex_mean']:.3f}", ha="center", va="bottom", fontsize=8, color="#2c3e50", fontweight="bold")
        
        # Add bracket with increased y_pos
        y_pos = max(results[model]['simple_mean'] + results[model]['simple_error'], 
                    results[model]['complex_mean'] + results[model]['complex_error']) + 0.1  # Increased from 0.05 to 0.1
        bracket_max = add_significance_bracket(ax, simple_pos, complex_pos, y_pos, results[model]['p_value'], 
                                               max(results[model]['simple_mean'], results[model]['complex_mean']))
        max_bracket_height = max(max_bracket_height, bracket_max)
    
    ax.set_xticks(base_positions)
    ax.set_xticklabels([model_name_mapping[model] for model in sorted_models], fontsize=11, color="#2c3e50", rotation=45, ha='right')
    # ax.set_xlabel("AI Models", fontsize=16, fontweight="500", color="#2c3e50", labelpad=15)
    ax.set_ylabel("Weighted Score", fontsize=16, fontweight="500", color="#2c3e50", labelpad=15)
    ax.set_title("AI Model Performance by Complexity Levels\n(Weighted Bootstrap Analysis)", 
                 fontsize=22, fontweight='600', pad=30, color='#1a1a1a')
    
    # Dynamically set ylim
    ax.set_ylim(0, max_bracket_height + 0.15)
    
    # Create legend for Simple/Complex (matching reference style but for categories)
    legend_elements = [
        Rectangle((0,0),1,1, facecolor='#aec7e8', alpha=0.9, edgecolor="white"),
        Rectangle((0,0),1,1, facecolor='#1f77b4', alpha=0.9, edgecolor="white")
    ]
    legend_labels = ['Simple Cases', 'Complex Cases']
    legend = ax.legend(legend_elements, legend_labels, title="Complexity Levels",
                       loc="center left", bbox_to_anchor=(1.05, 0.5),
                       frameon=True, fancybox=False, shadow=False, fontsize=13, title_fontsize=14)
    
    # Style the legend matching reference
    legend.get_frame().set_facecolor("#ffffff")
    legend.get_frame().set_alpha(0.95)
    legend.get_frame().set_edgecolor("#e0e0e0")
    legend.get_frame().set_linewidth(1)
    legend.get_title().set_color("#2c3e50")
    legend.get_title().set_fontweight("600")
    for text in legend.get_texts():
        text.set_color("#2c3e50")
    
    # Style axes matching reference
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d5d5d5")
    ax.spines["bottom"].set_color("#d5d5d5")
    ax.spines["left"].set_linewidth(1)
    ax.spines["bottom"].set_linewidth(1)
    
    # Add statistical note matching reference
    ax.text(0.02, 0.98, 'NS: non-significant; *≤0.05; **≤0.01; ***≤0.001; ****≤0.0001\n' + 
            'Error bars: 95% weighted bootstrap confidence intervals\n' + 
            'P-values: Weighted bootstrap test (simple vs complex per model)', 
            transform=ax.transAxes, fontsize=8, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#e0e0e0'),
            color='#2c3e50')
    
    # Adjust layout with increased bottom margin to prevent label truncation
    plt.tight_layout()
    plt.subplots_adjust(right=0.78, left=0.08, top=0.88, bottom=0.25)  # Increased bottom from 0.2 to 0.25
    
    plt.savefig(f"{args.output}.pdf")
    plt.savefig(f"{args.output}.png", dpi=300)
    plt.show()
    
    # Export to Excel similar to bootstrap_statistical_comparison_paired.py
    print("\nExporting confidence intervals and p-values to Excel...")
    
    # Create confidence intervals DataFrame
    ci_data = []
    for model in models:
        model_name = model_name_mapping[model]
        ci_row = {
            "Model": model_name,
            "Simple_Mean": results[model]["simple_mean"],
            "Simple_CI_Lower": confidence_intervals[model]["simple_ci_lower"],
            "Simple_CI_Upper": confidence_intervals[model]["simple_ci_upper"],
            "Simple_Error": results[model]["simple_error"],
            "Complex_Mean": results[model]["complex_mean"],
            "Complex_CI_Lower": confidence_intervals[model]["complex_ci_lower"],
            "Complex_CI_Upper": confidence_intervals[model]["complex_ci_upper"],
            "Complex_Error": results[model]["complex_error"],
        }
        ci_data.append(ci_row)
    
    ci_df = pd.DataFrame(ci_data)
    
    # Create p-values DataFrame
    p_data = []
    for model in models:
        p_row = {
            "Model": model_name_mapping[model],
            "P_Value": results[model]["p_value"],
            "Significance": get_significance_symbol(results[model]["p_value"]),
        }
        p_data.append(p_row)
    
    p_df = pd.DataFrame(p_data)
    
    # Create model rankings sheet
    summary_data = []
    for i, model in enumerate(sorted_models):
        summary_row = {
            "Rank": i + 1,
            "Model": model_name_mapping[model],
            "Simple_Score": results[model]["simple_mean"],
            "Complex_Score": results[model]["complex_mean"],
        }
        summary_data.append(summary_row)
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save to Excel
    excel_filename = "./table/complexity_bootstrap_results.xlsx"
    with pd.ExcelWriter(excel_filename, engine="openpyxl") as writer:
        ci_df.to_excel(writer, sheet_name="Confidence_Intervals", index=False)
        p_df.to_excel(writer, sheet_name="P_Values", index=False)
        summary_df.to_excel(writer, sheet_name="Model_Rankings", index=False)
    
    print(f"Results exported to '{excel_filename}'")

if __name__ == "__main__":
    main() 