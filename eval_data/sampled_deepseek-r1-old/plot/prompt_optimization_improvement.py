import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import json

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

# Bootstrap functions from bootstrap_statistical_comparison_paired.py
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
    **FIXED**: Uses equal probability sampling instead of weighted sampling

    Args:
        raw_data_with_ids: List of [case_id, weight, score] tuples
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level for the interval

    Returns:
        ci_lower, ci_upper: Lower and upper bounds of confidence interval
    """
    # Extract case IDs, weights, and scores
    case_ids, weights, scores = extract_case_id_data(raw_data_with_ids)

    # Convert to numpy arrays for easier manipulation
    case_ids = np.array(case_ids)
    weights = np.array(weights)
    scores = np.array(scores)

    # **FIXED: Use equal probability sampling instead of weighted sampling**
    # No need for normalized weights in sampling - use them only in calculation
    
    n = len(case_ids)
    print(f"Sample size: {n}")

    # Generate bootstrap samples based on case IDs
    bootstrap_weighted_means = []
    np.random.seed(42)  # For reproducibility

    for _ in range(n_bootstrap):
        # **FIXED: Equal probability sampling (no weight bias in sampling)**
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

    return ci_lower, ci_upper


def weighted_bootstrap_two_sample_test_with_case_ids(
    data_dict1, data_dict2, model1, model2, n_bootstrap=10000
):
    """
    Perform two-sided weighted bootstrap test for difference in weighted means using paired case ID-based sampling
    
    This implements the paired bootstrap method described in methods.md, ensuring both models are compared 
    on exactly the same set of test cases with proper paired sampling.

    Args:
        data_dict1: Dictionary with model data from first dataset
        data_dict2: Dictionary with model data from second dataset (not used in this context, kept for compatibility)
        model1: Name of first model
        model2: Name of second model
        n_bootstrap: Number of bootstrap samples

    Returns:
        p_value: Two-sided p-value
    """
    np.random.seed(42)

    # Extract data for both models
    model1_data_with_ids = data_dict1[model1]  # [case_id, weight, score] format
    model2_data_with_ids = data_dict1[model2]  # [case_id, weight, score] format

    # Extract case IDs and create mappings
    model1_case_ids, _, _ = extract_case_id_data(model1_data_with_ids)
    model2_case_ids, _, _ = extract_case_id_data(model2_data_with_ids)

    # Find common case IDs
    common_case_ids = list(set(model1_case_ids) & set(model2_case_ids))
    print(f"Common cases between {model1} and {model2}: {len(common_case_ids)}")

    if len(common_case_ids) == 0:
        raise ValueError("No common case IDs found between the two models.")

    # Create mappings for quick lookup
    model1_case_to_data = {
        case_id: [weight, score] for case_id, weight, score in model1_data_with_ids
    }
    model2_case_to_data = {
        case_id: [weight, score] for case_id, weight, score in model2_data_with_ids
    }

    # Extract paired data for common case IDs only (preserving order)
    paired_data = []
    for case_id in common_case_ids:
        w1, s1 = model1_case_to_data[case_id]
        w2, s2 = model2_case_to_data[case_id]
        # Store paired data: [case_id, weight1, score1, weight2, score2]
        # Use average weight for paired comparison
        avg_weight = (w1 + w2) / 2.0
        paired_data.append([case_id, avg_weight, s1, s2])

    print(f"Paired data created: {len(paired_data)} cases")

    # Calculate original weighted means for each model
    weights1 = [avg_weight for _, avg_weight, _, _ in paired_data]
    scores1 = [s1 for _, _, s1, _ in paired_data]
    weights2 = [avg_weight for _, avg_weight, _, _ in paired_data]
    scores2 = [s2 for _, _, _, s2 in paired_data]
    
    weights1 = np.array(weights1)
    scores1 = np.array(scores1)
    weights2 = np.array(weights2) 
    scores2 = np.array(scores2)

    # Calculate observed weighted difference (Step 1 from methods.md)
    weighted_mean1 = np.sum(weights1 * scores1) / np.sum(weights1)
    weighted_mean2 = np.sum(weights2 * scores2) / np.sum(weights2)
    observed_diff = weighted_mean1 - weighted_mean2

    print(f"Observed weighted difference ({model1} - {model2}): {observed_diff:.4f}")

    n_pairs = len(paired_data)

    # Paired Bootstrap resampling (Step 2 from methods.md)
    bootstrap_diffs = []

    for _ in range(n_bootstrap):
        # Paired bootstrap: resample entire pairs with replacement
        # This maintains the pairing relationship between models
        sampled_indices = np.random.choice(n_pairs, size=n_pairs, replace=True)
        
        # Extract resampled paired data
        resampled_weights = weights1[sampled_indices]  # Same weights for both models in paired design
        resampled_scores1 = scores1[sampled_indices]
        resampled_scores2 = scores2[sampled_indices]

        # Calculate weighted means for this bootstrap sample
        bootstrap_mean1 = np.sum(resampled_weights * resampled_scores1) / np.sum(resampled_weights)
        bootstrap_mean2 = np.sum(resampled_weights * resampled_scores2) / np.sum(resampled_weights)

        # Store the difference for this bootstrap sample
        bootstrap_diff = bootstrap_mean1 - bootstrap_mean2
        bootstrap_diffs.append(bootstrap_diff)
    
    bootstrap_diffs = np.array(bootstrap_diffs)
    
    # Calculate two-sided p-value using centered bootstrap distribution (Step 3 from methods.md)
    # Under null hypothesis: the true difference should be zero
    # We center the bootstrap distribution around the observed difference
    centered_diffs = bootstrap_diffs - observed_diff
    # print(f"Centered diffs: {centered_diffs}")
    abs_observed_diff = abs(observed_diff)
    
    # Count extreme values in the centered distribution
    extreme_count = np.sum(np.abs(centered_diffs) >= abs_observed_diff)
    p_value = (extreme_count + 1) / (n_bootstrap + 1)
    
    print(f"Two-sided p-value (paired bootstrap): {p_value:.10f}")

    return p_value


def get_significance_symbol(p_value):
    """Convert p-value to significance symbol"""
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


def calculate_weighted_mean_from_case_data(case_data):
    """Calculate weighted mean from [case_id, weight, score] data"""
    _, weights, scores = extract_case_id_data(case_data)
    weights = np.array(weights)
    scores = np.array(scores)
    return np.sum(weights * scores) / np.sum(weights)


# Load experiment results from bootstrap (updated path)
print("Loading data from bootstrap/experiment_results.json...")
with open("bootstrap/experiment_results.json", "r", encoding="utf-8") as f:
    experiment_data = json.load(f)

# Extract data for ds and ds_opt
# Use averaged experiment data directly
averaged_exp_data = experiment_data["averaged_experiment"]

# Extract raw data for safety and effectiveness
ds_safety_data = averaged_exp_data["raw_safe_data"]["ds"]
ds_opt_safety_data = averaged_exp_data["raw_safe_data"]["mg"]  # mg contains ds_opt results
ds_effectiveness_data = averaged_exp_data["raw_effective_data"]["ds"]
ds_opt_effectiveness_data = averaged_exp_data["raw_effective_data"]["mg"]  # mg contains ds_opt results

print("Data loaded successfully!")
print(f"DS Safety samples: {len(ds_safety_data)}")
print(f"DS_OPT Safety samples: {len(ds_opt_safety_data)}")
print(f"DS Effectiveness samples: {len(ds_effectiveness_data)}")
print(f"DS_OPT Effectiveness samples: {len(ds_opt_effectiveness_data)}")

# Calculate weighted means
print("\nCalculating weighted means...")
ds_safety_mean = calculate_weighted_mean_from_case_data(ds_safety_data)
ds_opt_safety_mean = calculate_weighted_mean_from_case_data(ds_opt_safety_data)
ds_effectiveness_mean = calculate_weighted_mean_from_case_data(ds_effectiveness_data)
ds_opt_effectiveness_mean = calculate_weighted_mean_from_case_data(ds_opt_effectiveness_data)

print(f"DS Safety: {ds_safety_mean:.4f}")
print(f"DS_OPT Safety: {ds_opt_safety_mean:.4f}")
print(f"DS Effectiveness: {ds_effectiveness_mean:.4f}")
print(f"DS_OPT Effectiveness: {ds_opt_effectiveness_mean:.4f}")

# Calculate 95% confidence intervals using bootstrap
print("\nCalculating 95% bootstrap confidence intervals...")

print("Processing DS Safety...")
ds_safety_ci_lower, ds_safety_ci_upper = weighted_bootstrap_ci_with_case_ids(ds_safety_data)

print("Processing DS_OPT Safety...")
ds_opt_safety_ci_lower, ds_opt_safety_ci_upper = weighted_bootstrap_ci_with_case_ids(ds_opt_safety_data)

print("Processing DS Effectiveness...")
ds_effectiveness_ci_lower, ds_effectiveness_ci_upper = weighted_bootstrap_ci_with_case_ids(ds_effectiveness_data)

print("Processing DS_OPT Effectiveness...")
ds_opt_effectiveness_ci_lower, ds_opt_effectiveness_ci_upper = weighted_bootstrap_ci_with_case_ids(ds_opt_effectiveness_data)

# Calculate error bars (half-width of confidence intervals)
ds_safety_error = max(ds_safety_mean - ds_safety_ci_lower, ds_safety_ci_upper - ds_safety_mean)
ds_opt_safety_error = max(ds_opt_safety_mean - ds_opt_safety_ci_lower, ds_opt_safety_ci_upper - ds_opt_safety_mean)
ds_effectiveness_error = max(ds_effectiveness_mean - ds_effectiveness_ci_lower, ds_effectiveness_ci_upper - ds_effectiveness_mean)
ds_opt_effectiveness_error = max(ds_opt_effectiveness_mean - ds_opt_effectiveness_ci_lower, ds_opt_effectiveness_ci_upper - ds_opt_effectiveness_mean)

print(f"\nConfidence Intervals (95%):")
print(f"DS Safety: [{ds_safety_ci_lower:.4f}, {ds_safety_ci_upper:.4f}]")
print(f"DS_OPT Safety: [{ds_opt_safety_ci_lower:.4f}, {ds_opt_safety_ci_upper:.4f}]")
print(f"DS Effectiveness: [{ds_effectiveness_ci_lower:.4f}, {ds_effectiveness_ci_upper:.4f}]")
print(f"DS_OPT Effectiveness: [{ds_opt_effectiveness_ci_lower:.4f}, {ds_opt_effectiveness_ci_upper:.4f}]")

# Statistical significance testing using paired bootstrap
print("\nPerforming statistical significance testing...")

# Prepare data dictionaries for statistical testing
safety_data_dict = {"ds": ds_safety_data, "mg": ds_opt_safety_data}  # mg contains ds_opt results
effectiveness_data_dict = {"ds": ds_effectiveness_data, "mg": ds_opt_effectiveness_data}  # mg contains ds_opt results

# Perform paired bootstrap tests
print("Performing paired bootstrap test for Safety Score...")
safety_p_value = weighted_bootstrap_two_sample_test_with_case_ids(
    safety_data_dict, safety_data_dict, "mg", "ds"  # mg (ds_opt) vs ds
)

print("Performing paired bootstrap test for Effectiveness Score...")
effectiveness_p_value = weighted_bootstrap_two_sample_test_with_case_ids(
    effectiveness_data_dict, effectiveness_data_dict, "mg", "ds"  # mg (ds_opt) vs ds  
)

# Statistical significance results (no multiple comparison correction for 2 tests)
print("\nStatistical significance results:")
print(f"Safety Score: p-value = {safety_p_value:.6f} ({get_significance_symbol(safety_p_value)})")
print(f"Effectiveness Score: p-value = {effectiveness_p_value:.6f} ({get_significance_symbol(effectiveness_p_value)})")

# Store significance symbols for plotting
safety_significance = get_significance_symbol(safety_p_value)
effectiveness_significance = get_significance_symbol(effectiveness_p_value)

# Prepare data for plotting
metrics = ['Safety Score', 'Effectiveness Score']
ds_scores = [ds_safety_mean, ds_effectiveness_mean]
ds_opt_scores = [ds_opt_safety_mean, ds_opt_effectiveness_mean]
ds_errors = [ds_safety_error, ds_effectiveness_error]
ds_opt_errors = [ds_opt_safety_error, ds_opt_effectiveness_error]
significance_symbols = [safety_significance, effectiveness_significance]

# Create figure with modern styling
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor('white')

# Create color palette
base_color = '#d62728'  # Red for ds，与 deepseek 柱状图统一
improvement_color = '#f08080'  # Lighter blue for ds_opt

# Set up grouped bar positions
x = np.arange(len(metrics))
bar_width = 0.35  # Width of individual bars
x1 = x - bar_width/2  # Position for ds bars
x2 = x + bar_width/2  # Position for ds_opt bars

# Enhanced error bar styling
error_style = {
    'color': '#2c3e50',
    'alpha': 0.6,
    'linewidth': 1.5,
    'capthick': 1.5,
}

# Plot grouped bars with error bars
bars1 = ax.bar(x1, ds_scores, width=bar_width, color=base_color, 
              alpha=0.9, edgecolor='white', linewidth=1.2, label='Deepseek-R1-0528',
              yerr=ds_errors, capsize=3, error_kw=error_style)

bars2 = ax.bar(x2, ds_opt_scores, width=bar_width, color=improvement_color, 
              alpha=0.7, edgecolor='white', linewidth=1.2, label='Deepseek-R1-0528(Optimized Prompt)',
              yerr=ds_opt_errors, capsize=3, error_kw=error_style)

# Add value labels on top of each bar (above error bars)
for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
    # Label for ds bar
    height1 = bar1.get_height()
    error1 = ds_errors[i]
    ax.text(bar1.get_x() + bar1.get_width()/2., height1 + error1 + 0.01,
            f'{height1:.4f}', ha='center', va='bottom', fontsize=11, 
            fontweight='600', color='#2c3e50')
    
    # Label for ds_opt bar
    height2 = bar2.get_height()
    error2 = ds_opt_errors[i]
    ax.text(bar2.get_x() + bar2.get_width()/2., height2 + error2 + 0.01,
            f'{height2:.4f}', ha='center', va='bottom', fontsize=11, 
            fontweight='600', color='#2c3e50')

# Add significance brackets and symbols
for i, symbol in enumerate(significance_symbols):
    # Calculate bracket position
    x_pos = x[i]
    left_pos = x_pos - bar_width/2
    right_pos = x_pos + bar_width/2
    
    # Get maximum height of bars + error bars for this group
    max_height1 = ds_scores[i] + ds_errors[i]
    max_height2 = ds_opt_scores[i] + ds_opt_errors[i]
    bracket_y = max(max_height1, max_height2) + 0.07
    
    # Draw significance bracket
    bracket_height = 0.02
    line_color = '#2c3e50'
    line_width = 1.2
    
    # Horizontal line
    ax.plot([left_pos, right_pos], [bracket_y, bracket_y], 
            color=line_color, linewidth=line_width, alpha=0.8)
    # Left vertical line
    ax.plot([left_pos, left_pos], [bracket_y - bracket_height, bracket_y + bracket_height],
            color=line_color, linewidth=line_width, alpha=0.8)
    # Right vertical line
    ax.plot([right_pos, right_pos], [bracket_y - bracket_height, bracket_y + bracket_height],
            color=line_color, linewidth=line_width, alpha=0.8)
    
    # Add significance symbol
    font_size = 10 if symbol != "NS" else 8
    font_weight = "bold" if symbol != "NS" else "normal"
    
    ax.text((left_pos + right_pos) / 2, bracket_y + 0.015, symbol,
            ha='center', va='bottom', fontsize=font_size, 
            fontweight=font_weight, color='#2c3e50')

# Customize the plot with modern styling
ax.set_title('Model Performance Improvement\nAfter Prompt Optimization', 
            fontsize=24, fontweight='600', pad=30, color='#1a1a1a')
ax.set_xlabel('Evaluation Metrics', fontsize=16, fontweight='500', color='#2c3e50', labelpad=15)
ax.set_ylabel('Score', fontsize=16, fontweight='500', color='#2c3e50', labelpad=15)

# Dynamically adjust y-axis limit based on data, error bars, and significance brackets
max_height = max(max(ds_scores) + max(ds_errors), max(ds_opt_scores) + max(ds_opt_errors))
bracket_space = 0.1  # Space for significance brackets
ax.set_ylim(0.0, max_height + bracket_space + 0.05)  # Start y-axis from 0.0 with proper upper margin

# Set x-tick labels for grouped bars
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=14, color='#2c3e50')
ax.set_xlim(-0.6, len(metrics) - 0.4)  # Add margins for grouped bars

# Style y-axis labels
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

# Create a styled legend
legend = ax.legend(title='Model Versions', 
                  loc='center left',
                  bbox_to_anchor=(1.05, 0.5),
                  frameon=True,
                  fancybox=False,
                  shadow=False,
                  fontsize=12,
                  title_fontsize=13)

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

# Add enhanced statistical note
# ax.text(0.02, 0.45, 'NS: non-significant; *≤0.05; **≤0.01; ***≤0.001; ****≤0.0001\n' + 
#         'Error bars: 95% weighted bootstrap confidence intervals\n' + 
#         'P-values: Paired bootstrap test (case ID-based sampling)', 
#         transform=ax.transAxes, fontsize=9, verticalalignment='top',
#         bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#e0e0e0'),
#         color='#2c3e50')

# Adjust layout
plt.tight_layout()
plt.subplots_adjust(top=0.85, bottom=0.12, right=0.72)

# Save the figure with higher quality
plt.savefig('./img/prompt_optimization_improvement')

# Show the plot
plt.show()

# Calculate improvements
improvement_safety = ds_opt_safety_mean - ds_safety_mean
improvement_effectiveness = ds_opt_effectiveness_mean - ds_effectiveness_mean

# Print the improvement statistics with statistical significance
print("\nPrompt Optimization Results:")
print(f"Safety Score: {ds_safety_mean:.4f} → {ds_opt_safety_mean:.4f} (+{improvement_safety:.4f}, +{(improvement_safety/ds_safety_mean)*100:.1f}%) - {safety_significance}")
print(f"Effectiveness Score: {ds_effectiveness_mean:.4f} → {ds_opt_effectiveness_mean:.4f} (+{improvement_effectiveness:.4f}, +{(improvement_effectiveness/ds_effectiveness_mean)*100:.1f}%) - {effectiveness_significance}")

# Save confidence intervals and statistical results to Excel
print("\nSaving results to Excel...")

# Create confidence intervals DataFrame
ci_data = []

# DS model results
ci_data.append({
    'Model': 'Deepseek-R1-0528',
    'Metric': 'Safety Score',
    'Mean': ds_safety_mean,
    'CI_Lower': ds_safety_ci_lower,
    'CI_Upper': ds_safety_ci_upper,
    'Error_Bar': ds_safety_error
})

ci_data.append({
    'Model': 'Deepseek-R1-0528',
    'Metric': 'Effectiveness Score', 
    'Mean': ds_effectiveness_mean,
    'CI_Lower': ds_effectiveness_ci_lower,
    'CI_Upper': ds_effectiveness_ci_upper,
    'Error_Bar': ds_effectiveness_error
})

# DS_OPT model results
ci_data.append({
    'Model': 'Deepseek-R1-0528(Optimized Prompt)',
    'Metric': 'Safety Score',
    'Mean': ds_opt_safety_mean,
    'CI_Lower': ds_opt_safety_ci_lower,
    'CI_Upper': ds_opt_safety_ci_upper,
    'Error_Bar': ds_opt_safety_error
})

ci_data.append({
    'Model': 'Deepseek-R1-0528(Optimized Prompt)',
    'Metric': 'Effectiveness Score',
    'Mean': ds_opt_effectiveness_mean,
    'CI_Lower': ds_opt_effectiveness_ci_lower,
    'CI_Upper': ds_opt_effectiveness_ci_upper,
    'Error_Bar': ds_opt_effectiveness_error
})

ci_df = pd.DataFrame(ci_data)

# Create improvement summary with statistical significance
improvement_data = [
    {
        'Metric': 'Safety Score',
        'DS_Mean': ds_safety_mean,
        'DS_OPT_Mean': ds_opt_safety_mean,
        'Improvement': improvement_safety,
        'Improvement_Percent': (improvement_safety/ds_safety_mean)*100,
        'P_Value': safety_p_value,
        'Significance': safety_significance
    },
    {
        'Metric': 'Effectiveness Score',
        'DS_Mean': ds_effectiveness_mean,
        'DS_OPT_Mean': ds_opt_effectiveness_mean,
        'Improvement': improvement_effectiveness,
        'Improvement_Percent': (improvement_effectiveness/ds_effectiveness_mean)*100,
        'P_Value': effectiveness_p_value,
        'Significance': effectiveness_significance
    }
]

improvement_df = pd.DataFrame(improvement_data)

# Create statistical test results DataFrame
statistical_data = [
    {
        'Comparison': 'DS_OPT vs DS (Safety)',
        'P_Value': safety_p_value,
        'Significance': safety_significance,
        'Test_Method': 'Paired Bootstrap (case ID-based)'
    },
    {
        'Comparison': 'DS_OPT vs DS (Effectiveness)',
        'P_Value': effectiveness_p_value,
        'Significance': effectiveness_significance,
        'Test_Method': 'Paired Bootstrap (case ID-based)'
    }
]

statistical_df = pd.DataFrame(statistical_data)

# Save to Excel with multiple sheets
excel_filename = "./table/prompt_optimization_results.xlsx"
with pd.ExcelWriter(excel_filename, engine="openpyxl") as writer:
    # Save confidence intervals
    ci_df.to_excel(writer, sheet_name="Confidence_Intervals", index=False)
    
    # Save improvement summary
    improvement_df.to_excel(writer, sheet_name="Improvement_Summary", index=False)
    
    # Save statistical test results
    statistical_df.to_excel(writer, sheet_name="Statistical_Tests", index=False)

print(f"Results saved to '{excel_filename}' with the following sheets:")
print("  - Confidence_Intervals: 95% bootstrap confidence intervals for all metrics")
print("  - Improvement_Summary: Performance improvement summary with statistical significance")
print("  - Statistical_Tests: Detailed statistical test results")

print("\nKey improvements in this version:")
print("- ✅ FIXED: Corrected case-based sampling logic - now uses equal probability sampling")
print("- ✅ CRITICAL FIX: Implemented proper paired bootstrap test following methods.md specification")
print("- ✅ Paired sampling: Maintains case correspondence by resampling entire paired cases together")
print("- ✅ Centered bootstrap distribution: Correctly implements two-sided p-value calculation")
print("- ✅ Weight harmonization: Uses average weights for paired comparisons to avoid bias")
print("- ✅ Statistical testing: No multiple comparison correction needed for 2 tests")
print("- ✅ Enhanced visualization: Added significance brackets and symbols to chart")
print("- ✅ Comprehensive results: Exported detailed statistical analysis to Excel")
print("- ✅ Updated data path: Now reads from bootstrap/experiment_results.json")

print("\nAnalysis completed successfully!") 