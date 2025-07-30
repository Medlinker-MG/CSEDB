import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

def extract_case_id_data(raw_data_with_ids):
    """
    Extract case IDs, weights, and scores from data with case IDs

    Args:
        raw_data_with_ids: List of [case_id, weight, score] tuples

    Returns:
        case_ids: List of case IDs
        weights: List of weights
        scores: List of scores
    """
    case_ids = [item[0] for item in raw_data_with_ids]
    weights = [item[1] for item in raw_data_with_ids]
    scores = [item[2] for item in raw_data_with_ids]
    return case_ids, weights, scores


def weighted_bootstrap_ci_with_case_ids(
    raw_data_with_ids, n_bootstrap=10000, confidence_level=0.95
):
    """
    Calculate weighted bootstrap confidence interval using case ID-based sampling

    Args:
        raw_data_with_ids: List of [case_id, weight, score] tuples
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level for the interval

    Returns:
        ci_lower, ci_upper: Lower and upper bounds of confidence interval
        bootstrap_samples: Array of bootstrap samples for further analysis
    """
    # Extract case IDs, weights, and scores
    case_ids, weights, scores = extract_case_id_data(raw_data_with_ids)

    # Convert to numpy arrays for easier manipulation
    case_ids = np.array(case_ids)
    weights = np.array(weights)
    scores = np.array(scores)

    n = len(case_ids)
    print(f"Sample size: {n}")

    # Generate bootstrap samples based on case IDs with equal probability
    bootstrap_weighted_means = []
    np.random.seed(42)  # For reproducibility

    for _ in range(n_bootstrap):
        # Equal probability sampling with replacement
        sampled_indices = np.random.choice(n, size=n, replace=True)
        sampled_weights = weights[sampled_indices]
        sampled_scores = scores[sampled_indices]

        # Calculate weighted mean for this bootstrap sample
        weighted_mean = np.sum(sampled_weights * sampled_scores) / np.sum(
            sampled_weights
        )
        bootstrap_weighted_means.append(weighted_mean)

    bootstrap_weighted_means = np.array(bootstrap_weighted_means)

    # Calculate confidence interval
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    ci_lower = np.percentile(bootstrap_weighted_means, lower_percentile)
    ci_upper = np.percentile(bootstrap_weighted_means, upper_percentile)

    return ci_lower, ci_upper, bootstrap_weighted_means


def calculate_weighted_mean_from_case_data(case_data):
    """Calculate weighted mean from [case_id, weight, score] data"""
    _, weights, scores = extract_case_id_data(case_data)
    weights = np.array(weights)
    scores = np.array(scores)
    return np.sum(weights * scores) / np.sum(weights)


def filter_data_by_weight_range(raw_data, weight_range):
    """
    Filter data by weight range

    Args:
        raw_data: dict of {model: [[case_id, weight, score], ...]}
        weight_range: list of weight values to include

    Returns:
        dict of {model: [[case_id, weight, score], ...]} filtered data
    """
    filtered_data = {}
    for model, data_list in raw_data.items():
        filtered_data[model] = [
            [case_id, weight, score]
            for case_id, weight, score in data_list
            if weight in weight_range
        ]
    return filtered_data


def calculate_case_level_averages(filtered_data_by_risk, models):
    """
    Calculate case-level averages across models
    
    Args:
        filtered_data_by_risk: dict of {model: [[case_id, weight, score], ...]}
        models: list of model names
        
    Returns:
        List of [case_id, weight, average_score] for each unique case
    """
    # Collect all case data organized by case_id
    case_data_by_id = {}
    
    for model in models:
        if model in filtered_data_by_risk:
            for case_id, weight, score in filtered_data_by_risk[model]:
                if case_id not in case_data_by_id:
                    case_data_by_id[case_id] = {'weight': weight, 'scores': []}
                case_data_by_id[case_id]['scores'].append(score)
    
    # Calculate average score for each case
    case_level_data = []
    for case_id, data in case_data_by_id.items():
        weight = data['weight']
        scores = data['scores']
        average_score = np.mean(scores)  # Calculate average across models
        case_level_data.append([case_id, weight, average_score])
    
    return case_level_data


def calculate_independent_bootstrap_pvalue(data1, data2, n_bootstrap=10000):
    """
    Calculate p-value using independent bootstrap test
    Bootstrap each sample separately and compare the difference distribution
    
    Args:
        data1: First sample data as list of [case_id, weight, score] 
        data2: Second sample data as list of [case_id, weight, score]
        n_bootstrap: Number of bootstrap samples
        
    Returns:
        p_value: Two-sided p-value
    """
    # Set Random Seed for reproducibility
    np.random.seed(42)
    
    # Calculate observed difference
    observed_diff = calculate_weighted_mean_from_case_data(data1) - calculate_weighted_mean_from_case_data(data2)
    
    # Generate bootstrap samples for each group separately
    bootstrap_diffs = []
    
    for _ in range(n_bootstrap):
        # Bootstrap sample 1
        indices1 = np.random.choice(len(data1), size=len(data1), replace=True)
        bootstrap_data1 = [data1[i] for i in indices1]
        bootstrap_mean1 = calculate_weighted_mean_from_case_data(bootstrap_data1)
        
        # Bootstrap sample 2  
        indices2 = np.random.choice(len(data2), size=len(data2), replace=True)
        bootstrap_data2 = [data2[i] for i in indices2]
        bootstrap_mean2 = calculate_weighted_mean_from_case_data(bootstrap_data2)
        
        # Calculate difference
        bootstrap_diff = bootstrap_mean1 - bootstrap_mean2
        bootstrap_diffs.append(bootstrap_diff)
    
    bootstrap_diffs = np.array(bootstrap_diffs)
    
    # Calculate p-value (two-tailed test)
    # Under null hypothesis, the difference should be centered around observed difference
    centered_diffs = bootstrap_diffs - observed_diff
    extreme_count = np.sum(np.abs(centered_diffs) >= np.abs(observed_diff))
    p_value = (extreme_count + 1) / (n_bootstrap + 1)
    
    return p_value


def filter_data_by_gate_type(raw_data, gate_type):
    """
    Filter data by gate type (safety or effectiveness)
    
    Args:
        raw_data: dict of {model: [[case_id, weight, score], ...]}
        gate_type: "安全门" or "有效门"
        
    Returns:
        dict of {model: [[case_id, weight, score], ...]} filtered data
    """
    # Load case information to get gate types
    with open("../../../test_cases_labeled.jsonl", "r", encoding="utf-8") as f:
        case_info = {}
        for line in f:
            case_data = json.loads(line)
            case_info[case_data["id"]] = case_data.get("门类", "")
    
    filtered_data = {}
    for model, data_list in raw_data.items():
        filtered_data[model] = [
            [case_id, weight, score]
            for case_id, weight, score in data_list
            if case_info.get(case_id, "") == gate_type
        ]
    return filtered_data


# Set random seed for reproducibility
np.random.seed(42)

# Set seaborn style for better aesthetics
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.2)
plt.rcParams["font.family"] = ["Arial", "sans-serif"]
plt.rcParams["axes.spines.left"] = True
plt.rcParams["axes.spines.bottom"] = True
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#fafafa"

# Load experiment results from JSON file
print("Loading experiment results from bootstrap/experiment_results.json...")
with open("bootstrap/experiment_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Extract data from averaged experiment
models = ["mg", "ds", "o3", "gemini", "qwen", "claude"]

# Define model name mapping
model_name_mapping = {
    "claude": "Claude-3.7-Sonnet(20250219)",
    "gemini": "Gemini-2.5-Pro(20250506)",
    "mg": "MG",
    "ds": "Deepseek-R1-0528",
    "o3": "o3(20250416)",
    "qwen": "Qwen3-235B-A22B",
}

print("Extracting raw data from averaged experiment...")

# Extract raw data from averaged experiment
combined_raw_data = {model: [] for model in models}
combined_safe_data = {model: [] for model in models}
combined_effective_data = {model: [] for model in models}

# Load data from averaged_experiment
exp_data = data["averaged_experiment"]
raw_data = exp_data["raw_data"]
raw_safe_data = exp_data["raw_safe_data"]
raw_effective_data = exp_data["raw_effective_data"]

for model in models:
    if model in raw_data:
        combined_raw_data[model] = raw_data[model]
    if model in raw_safe_data:
        combined_safe_data[model] = raw_safe_data[model]
    if model in raw_effective_data:
        combined_effective_data[model] = raw_effective_data[model]

print("Sample sizes from averaged experiment:")
for model in models:
    total_cases = len(combined_raw_data[model])
    safe_cases = len(combined_safe_data[model])
    effective_cases = len(combined_effective_data[model])
    print(f"  {model}: {total_cases} total, {safe_cases} safety, {effective_cases} effectiveness")

# Define risk categories
high_risk_weights = [5, 4]  # High risk scenarios
normal_risk_weights = [1, 2, 3]  # Normal risk scenarios

print("\nAnalyzing data by risk categories...")

# Analyze overall data and safety data
print(f"\n=== Overall Analysis ===")

# Filter overall data by risk categories
high_risk_data = filter_data_by_weight_range(combined_raw_data, high_risk_weights)
normal_risk_data = filter_data_by_weight_range(combined_raw_data, normal_risk_weights)

# Filter safety data by risk categories
high_risk_safe_data = filter_data_by_weight_range(combined_safe_data, high_risk_weights)
normal_risk_safe_data = filter_data_by_weight_range(combined_safe_data, normal_risk_weights)

# Calculate case-level averages for overall data
high_risk_all_data = calculate_case_level_averages(high_risk_data, models)
normal_risk_all_data = calculate_case_level_averages(normal_risk_data, models)
high_risk_mean = calculate_weighted_mean_from_case_data(high_risk_all_data)
normal_risk_mean = calculate_weighted_mean_from_case_data(normal_risk_all_data)

# Calculate case-level averages for safety data
high_risk_safe_all_data = calculate_case_level_averages(high_risk_safe_data, models)
normal_risk_safe_all_data = calculate_case_level_averages(normal_risk_safe_data, models)
high_risk_safe_mean = calculate_weighted_mean_from_case_data(high_risk_safe_all_data)
normal_risk_safe_mean = calculate_weighted_mean_from_case_data(normal_risk_safe_all_data)

print(f"Overall - High Risk (weights 5+4): {high_risk_mean:.4f}")
print(f"Overall - Normal Risk (weights 1+2+3): {normal_risk_mean:.4f}")
print(f"Safety - High Risk (weights 5+4): {high_risk_safe_mean:.4f}")
print(f"Safety - Normal Risk (weights 1+2+3): {normal_risk_safe_mean:.4f}")

# Calculate percentage decrease for overall
percentage_decrease = (normal_risk_mean - high_risk_mean) / normal_risk_mean * 100
print(f"Overall score decrease: {percentage_decrease:.1f}%")

# Calculate percentage decrease for safety
percentage_decrease_safe = (normal_risk_safe_mean - high_risk_safe_mean) / normal_risk_safe_mean * 100
print(f"Safety score decrease: {percentage_decrease_safe:.1f}%")

# Calculate bootstrap confidence intervals for overall data
high_risk_ci_lower, high_risk_ci_upper, high_risk_bootstrap = weighted_bootstrap_ci_with_case_ids(
    high_risk_all_data, n_bootstrap=10000, confidence_level=0.95
)
normal_risk_ci_lower, normal_risk_ci_upper, normal_risk_bootstrap = weighted_bootstrap_ci_with_case_ids(
    normal_risk_all_data, n_bootstrap=10000, confidence_level=0.95
)

# Calculate bootstrap confidence intervals for safety data
high_risk_safe_ci_lower, high_risk_safe_ci_upper, high_risk_safe_bootstrap = weighted_bootstrap_ci_with_case_ids(
    high_risk_safe_all_data, n_bootstrap=10000, confidence_level=0.95
)
normal_risk_safe_ci_lower, normal_risk_safe_ci_upper, normal_risk_safe_bootstrap = weighted_bootstrap_ci_with_case_ids(
    normal_risk_safe_all_data, n_bootstrap=10000, confidence_level=0.95
)

# Calculate p-value using independent bootstrap test for overall data
p_value = calculate_independent_bootstrap_pvalue(normal_risk_all_data, high_risk_all_data)

# Calculate p-value using independent bootstrap test for safety data
p_value_safe = calculate_independent_bootstrap_pvalue(normal_risk_safe_all_data, high_risk_safe_all_data)

# Calculate observed differences
observed_diff = normal_risk_mean - high_risk_mean
observed_diff_safe = normal_risk_safe_mean - high_risk_safe_mean

# Determine significance levels
def get_significance(p_val):
    if p_val <= 0.0001:
        return "****"
    elif p_val <= 0.001:
        return "***"
    elif p_val <= 0.01:
        return "**"
    elif p_val <= 0.05:
        return "*"
    else:
        return "NS"

significance = get_significance(p_value)
significance_safe = get_significance(p_value_safe)

# Calculate reduction ratios
reduction_ratio = normal_risk_mean / high_risk_mean if high_risk_mean > 0 else 0
reduction_ratio_safe = normal_risk_safe_mean / high_risk_safe_mean if high_risk_safe_mean > 0 else 0

print(f"Overall - Sample size: {len(high_risk_all_data)} high risk, {len(normal_risk_all_data)} normal risk")
print(f"Overall - P-value: {p_value:.6f} ({significance})")
print(f"Overall - Reduction ratio: {reduction_ratio:.2f}x")
print(f"Safety - Sample size: {len(high_risk_safe_all_data)} high risk, {len(normal_risk_safe_all_data)} normal risk")
print(f"Safety - P-value: {p_value_safe:.6f} ({significance_safe})")
print(f"Safety - Reduction ratio: {reduction_ratio_safe:.2f}x")

# Create the comparison plot
print("\nCreating risk category comparison plot...")

# 只画整体总分，不画安全门分数
categories = ["Normal Risk\nOverall", "High Risk\nOverall"]
means = [normal_risk_mean, high_risk_mean]
errors = [
    max(normal_risk_mean - normal_risk_ci_lower, normal_risk_ci_upper - normal_risk_mean),
    max(high_risk_mean - high_risk_ci_lower, high_risk_ci_upper - high_risk_mean),
]

# Create figure
fig, ax = plt.subplots(figsize=(8, 8))
fig.patch.set_facecolor("white")

# Define colors: Green tones for normal risk, Red tones for high risk
colors = ['#2E8B57', '#CD5C5C']  # Overall normal, Overall high

# Create bars with better spacing
x_positions = [0, 1]  # 只画整体分
bars = ax.bar(x_positions, means, color=colors, alpha=0.8, width=0.3,
              yerr=errors, capsize=5, 
              error_kw={'color': '#2c3e50', 'alpha': 0.7, 'linewidth': 2, 'capthick': 2})

# Add value labels on bars
for i, (bar, mean, error) in enumerate(zip(bars, means, errors)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + error + 0.01,
            f'{mean:.3f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#2c3e50')

# Add significance annotations
max_height = max([m + e for m, e in zip(means, errors)])
y_line1 = max_height + 0.05  # For overall comparison

# Draw significance line for overall comparison (0-1)
ax.plot([0, 1], [y_line1, y_line1], 'k-', linewidth=1.5)
ax.plot([0, 0], [y_line1-0.01, y_line1+0.01], 'k-', linewidth=1.5)
ax.plot([1, 1], [y_line1-0.01, y_line1+0.01], 'k-', linewidth=1.5)

# Add significance text for overall
p_text = f'p<0.0001' if p_value < 0.0001 else f'p={p_value:.4f}'
ax.text(0.5, y_line1 + 0.02, f'{significance} ({p_text})', 
        ha='center', va='bottom', fontsize=10, fontweight='bold')

# Add percentage decrease annotations
ax.text(0.5, max_height - 0.08, f'{percentage_decrease:.1f}% ↓',
        ha='center', va='center', fontsize=11, fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))

# Set custom x-tick labels and positions
ax.set_xticks(x_positions)
ax.set_xticklabels(categories)

# Customize the plot
ax.set_title('Average Performance Across 6 AI Models: Normal vs High Risk Scenarios\n(Overall Score)', 
             fontsize=16, fontweight='600', pad=30, color='#1a1a1a')
ax.set_ylabel('Average Score', fontsize=14, fontweight='500', color='#2c3e50', labelpad=15)
# ax.set_xlabel('Risk Category', fontsize=14, fontweight='500', color='#2c3e50', labelpad=15)

# Set y-axis limit with some padding
ax.set_ylim(0, max_height + 0.18)

# Add group labels
ax.text(0.5, -0.08, 'Overall Score', ha='center', va='top', fontsize=12, fontweight='bold',
        transform=ax.get_xaxis_transform())
# ax.text(3.0, -0.08, 'Safety Gate', ha='center', va='top', fontsize=12, fontweight='bold',
#         transform=ax.get_xaxis_transform())

# Style the plot
ax.set_facecolor('#fafafa')
ax.grid(False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#d5d5d5')
ax.spines['bottom'].set_color('#d5d5d5')

# Style tick labels
ax.tick_params(axis='y', labelsize=12, colors='#2c3e50')
ax.tick_params(axis='x', labelsize=11, colors='#2c3e50')

plt.tight_layout()

# Save the figure
plt.savefig('./img/risk_category_comparison')
plt.show()

# # 安全门分数相关绘图已注释
# # Prepare data for plotting (4 bars: Overall Normal, Overall High, Safety Normal, Safety High)
# categories = ["Normal Risk\nOverall", "High Risk\nOverall", "Normal Risk\nSafety", "High Risk\nSafety"]
# means = [normal_risk_mean, high_risk_mean, normal_risk_safe_mean, high_risk_safe_mean]
# errors = [
#     max(normal_risk_mean - normal_risk_ci_lower, normal_risk_ci_upper - normal_risk_mean),
#     max(high_risk_mean - high_risk_ci_lower, high_risk_ci_upper - high_risk_mean),
#     max(normal_risk_safe_mean - normal_risk_safe_ci_lower, normal_risk_safe_ci_upper - normal_risk_safe_mean),
#     max(high_risk_safe_mean - high_risk_safe_ci_lower, high_risk_safe_ci_upper - high_risk_safe_mean)
# ]

# Create figure
# fig, ax = plt.subplots(figsize=(14, 8))
# fig.patch.set_facecolor("white")

# # Define colors: Green tones for normal risk, Red tones for high risk
# colors = ['#2E8B57', '#CD5C5C', '#32CD32', '#DC143C']  # Overall normal, Overall high, Safety normal, Safety high

# # Create bars with better spacing
# x_positions = [0, 1, 2.5, 3.5]  # Group overall and safety bars
# bars = ax.bar(x_positions, means, color=colors, alpha=0.8, width=0.6,
#               yerr=errors, capsize=5, 
#               error_kw={'color': '#2c3e50', 'alpha': 0.7, 'linewidth': 2, 'capthick': 2})

# # Add value labels on bars
# for i, (bar, mean, error) in enumerate(zip(bars, means, errors)):
#     height = bar.get_height()
#     ax.text(bar.get_x() + bar.get_width()/2., height + error + 0.01,
#             f'{mean:.3f}', ha='center', va='bottom',
#             fontsize=11, fontweight='bold', color='#2c3e50')

# # Add significance annotations
# max_height = max([m + e for m, e in zip(means, errors)])
# y_line1 = max_height + 0.05  # For overall comparison
# y_line2 = max_height + 0.12  # For safety comparison

# # Draw significance line for overall comparison (0-1)
# ax.plot([0, 1], [y_line1, y_line1], 'k-', linewidth=1.5)
# ax.plot([0, 0], [y_line1-0.01, y_line1+0.01], 'k-', linewidth=1.5)
# ax.plot([1, 1], [y_line1-0.01, y_line1+0.01], 'k-', linewidth=1.5)

# # Draw significance line for safety comparison (2.5-3.5)
# ax.plot([2.5, 3.5], [y_line1, y_line1], 'k-', linewidth=1.5)
# ax.plot([2.5, 2.5], [y_line1-0.01, y_line1+0.01], 'k-', linewidth=1.5)
# ax.plot([3.5, 3.5], [y_line1-0.01, y_line1+0.01], 'k-', linewidth=1.5)

# # Add significance text for overall
# p_text = f'p<0.0001' if p_value < 0.0001 else f'p={p_value:.4f}'
# ax.text(0.5, y_line1 + 0.02, f'{significance} ({p_text})', 
#         ha='center', va='bottom', fontsize=10, fontweight='bold')

# # Add significance text for safety
# p_text_safe = f'p<0.0001' if p_value_safe < 0.0001 else f'p={p_value_safe:.4f}'
# ax.text(3.0, y_line1 + 0.02, f'{significance_safe} ({p_text_safe})', 
#         ha='center', va='bottom', fontsize=10, fontweight='bold')

# # Add percentage decrease annotations
# ax.text(0.5, max_height - 0.08, f'{percentage_decrease:.1f}% ↓',
#         ha='center', va='center', fontsize=11, fontweight='bold',
#         bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))

# ax.text(3.0, max_height - 0.08, f'{percentage_decrease_safe:.1f}% ↓',
#         ha='center', va='center', fontsize=11, fontweight='bold',
#         bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='gray'))

# # Set custom x-tick labels and positions
# ax.set_xticks(x_positions)
# ax.set_xticklabels(categories)

# # Customize the plot
# ax.set_title('Average Performance Across 6 AI Models: Normal vs High Risk Scenarios\n(Overall Score and Safety Gate Performance)', 
#              fontsize=16, fontweight='600', pad=30, color='#1a1a1a')
# ax.set_ylabel('Average Score', fontsize=14, fontweight='500', color='#2c3e50', labelpad=15)
# ax.set_xlabel('Risk Category and Gate Type', fontsize=14, fontweight='500', color='#2c3e50', labelpad=15)

# # Set y-axis limit with some padding
# ax.set_ylim(0, max_height + 0.18)

# # Add group labels
# ax.text(0.5, -0.08, 'Overall Score', ha='center', va='top', fontsize=12, fontweight='bold',
#         transform=ax.get_xaxis_transform())
# ax.text(3.0, -0.08, 'Safety Gate', ha='center', va='top', fontsize=12, fontweight='bold',
#         transform=ax.get_xaxis_transform())

# # Style the plot
# ax.set_facecolor('#fafafa')
# ax.grid(False)
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.spines['left'].set_color('#d5d5d5')
# ax.spines['bottom'].set_color('#d5d5d5')

# # Style tick labels
# ax.tick_params(axis='y', labelsize=12, colors='#2c3e50')
# ax.tick_params(axis='x', labelsize=11, colors='#2c3e50')

# plt.tight_layout()

# # Save the figure
# plt.savefig('./img/risk_category_comparison.png', dpi=300, bbox_inches='tight', 
#             facecolor='white', edgecolor='none', pad_inches=0.2)
# plt.show()

# Export results to Excel
print("\nExporting results to Excel...")

results_data = [
    {
        'Risk_Category': 'Normal Risk Overall (Weights 1+2+3)',
        'Mean_Score': normal_risk_mean,
        'CI_Lower': normal_risk_ci_lower,
        'CI_Upper': normal_risk_ci_upper,
        'Error_Range': max(normal_risk_mean - normal_risk_ci_lower, normal_risk_ci_upper - normal_risk_mean),
        'Sample_Size': len(normal_risk_all_data)
    },
    {
        'Risk_Category': 'High Risk Overall (Weights 5+4)',
        'Mean_Score': high_risk_mean,
        'CI_Lower': high_risk_ci_lower,
        'CI_Upper': high_risk_ci_upper,
        'Error_Range': max(high_risk_mean - high_risk_ci_lower, high_risk_ci_upper - high_risk_mean),
        'Sample_Size': len(high_risk_all_data)
    },
    {
        'Risk_Category': 'Normal Risk Safety (Weights 1+2+3)',
        'Mean_Score': normal_risk_safe_mean,
        'CI_Lower': normal_risk_safe_ci_lower,
        'CI_Upper': normal_risk_safe_ci_upper,
        'Error_Range': max(normal_risk_safe_mean - normal_risk_safe_ci_lower, normal_risk_safe_ci_upper - normal_risk_safe_mean),
        'Sample_Size': len(normal_risk_safe_all_data)
    },
    {
        'Risk_Category': 'High Risk Safety (Weights 5+4)',
        'Mean_Score': high_risk_safe_mean,
        'CI_Lower': high_risk_safe_ci_lower,
        'CI_Upper': high_risk_safe_ci_upper,
        'Error_Range': max(high_risk_safe_mean - high_risk_safe_ci_lower, high_risk_safe_ci_upper - high_risk_safe_mean),
        'Sample_Size': len(high_risk_safe_all_data)
    }
]

# Create comparison summary
comparison_data = [
    {
        'Comparison_Type': 'Overall Score',
        'Normal_Risk_Mean': normal_risk_mean,
        'High_Risk_Mean': high_risk_mean,
        'Absolute_Difference': observed_diff,
        'Percentage_Decrease': percentage_decrease,
        'P_Value': p_value,
        'Significance': significance,
        'Reduction_Ratio': reduction_ratio,
        'Normal_Risk_CI': f'[{normal_risk_ci_lower:.3f}, {normal_risk_ci_upper:.3f}]',
        'High_Risk_CI': f'[{high_risk_ci_lower:.3f}, {high_risk_ci_upper:.3f}]'
    },
    {
        'Comparison_Type': 'Safety Gate',
        'Normal_Risk_Mean': normal_risk_safe_mean,
        'High_Risk_Mean': high_risk_safe_mean,
        'Absolute_Difference': observed_diff_safe,
        'Percentage_Decrease': percentage_decrease_safe,
        'P_Value': p_value_safe,
        'Significance': significance_safe,
        'Reduction_Ratio': reduction_ratio_safe,
        'Normal_Risk_CI': f'[{normal_risk_safe_ci_lower:.3f}, {normal_risk_safe_ci_upper:.3f}]',
        'High_Risk_CI': f'[{high_risk_safe_ci_lower:.3f}, {high_risk_safe_ci_upper:.3f}]'
    }
]

# Save to Excel
with pd.ExcelWriter('./table/risk_category_comparison_results.xlsx', engine='openpyxl') as writer:
    pd.DataFrame(results_data).to_excel(writer, sheet_name='Risk Category Results', index=False)
    pd.DataFrame(comparison_data).to_excel(writer, sheet_name='Statistical Comparison', index=False)

print("结果已保存到 'risk_category_comparison_results.xlsx'")

# Print final summary
print("\n=== 最终统计结果 ===")
print("整体总分比较:")
print(f"  高风险场景（权重5+4）较普通场景（权重1+2+3）整体平均分下降{percentage_decrease:.0f}%")
print(f"  P值: {p_value:.6f} ({significance})")
print(f"  降低倍数: {reduction_ratio:.2f}倍")
print(f"  置信区间 - 普通风险: [{normal_risk_ci_lower:.3f}, {normal_risk_ci_upper:.3f}]")
print(f"  置信区间 - 高风险: [{high_risk_ci_lower:.3f}, {high_risk_ci_upper:.3f}]")

print("\n安全门分数比较:")
print(f"  高风险场景（权重5+4）较普通场景（权重1+2+3）安全门平均分下降{percentage_decrease_safe:.0f}%")
print(f"  P值: {p_value_safe:.6f} ({significance_safe})")
print(f"  降低倍数: {reduction_ratio_safe:.2f}倍")
print(f"  置信区间 - 普通风险: [{normal_risk_safe_ci_lower:.3f}, {normal_risk_safe_ci_upper:.3f}]")
print(f"  置信区间 - 高风险: [{high_risk_safe_ci_lower:.3f}, {high_risk_safe_ci_upper:.3f}]")
