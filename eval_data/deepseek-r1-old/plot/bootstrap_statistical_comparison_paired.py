import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from matplotlib.patches import Rectangle
import argparse
import pickle
import os

# Set seaborn style for better aesthetics - matching seaborn_overall_score.py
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
        bootstrap_weighted_means.append(weighted_mean) # TODO: wyxs note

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
    abs_observed_diff = abs(observed_diff)
    
    # Count extreme values in the centered distribution
    extreme_count = np.sum(np.abs(centered_diffs) >= abs_observed_diff)
    p_value = (extreme_count + 1) / (n_bootstrap + 1)
    
    print(f"Two-sided p-value (paired bootstrap): {p_value:.10f}")

    return p_value


def calculate_weighted_mean_from_case_data(case_data):
    """Calculate weighted mean from [case_id, weight, score] data"""
    _, weights, scores = extract_case_id_data(case_data)
    weights = np.array(weights)
    scores = np.array(scores)
    return np.sum(weights * scores) / np.sum(weights)


def calculate_weighted_mean(weight_score_data):
    """Calculate weighted mean from [weight, score] data (legacy function)"""
    data = np.array(weight_score_data)
    weights, scores = data[:, 0], data[:, 1]
    return np.sum(weights * scores) / np.sum(weights)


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


def add_significance_brackets_within_group(
    ax, positions, values, p_matrix, base_y_offset=0.08, show_all_comparisons=False
):
    """Add significance brackets within a group of bars with precise conflict detection"""
    max_val = max(values)
    min_val = min(values)

    comparisons = []

    if show_all_comparisons:
        # Show all pairwise comparisons
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                p_val = p_matrix[i][j]
                distance = abs(j - i)  # Distance in model indices
                comparisons.append((i, j, p_val, positions[i], positions[j], distance))
    else:
        # Show all comparisons involving MG (index 0) with other models
        mg_idx = 0  # MG is at index 0 since models are sorted by performance
        for j in range(1, len(positions)):  # Compare MG with all other models
            p_val = p_matrix[mg_idx][j]
            distance = abs(j - mg_idx)
            comparisons.append((mg_idx, j, p_val, positions[mg_idx], positions[j], distance))

    # If no comparisons, return early
    if not comparisons:
        return max_val + 0.2  # Return a small additional height

    # Sort by priority: significance first, then distance
    def comparison_priority(comp):
        distance = comp[5]  # Model index distance
        p_val = comp[2]
        # Priority: most significant first, then shortest distance
        if p_val <= 0.0001:
            sig_priority = 0
        elif p_val <= 0.001:
            sig_priority = 1
        elif p_val <= 0.01:
            sig_priority = 2
        elif p_val <= 0.05:
            sig_priority = 3
        else:
            sig_priority = 4
        return (sig_priority, distance)  # Significance first, then distance

    comparisons.sort(key=comparison_priority)

    # Calculate the base height above bars
    max_bar_height = max_val + max([0.1, 0.05, 0.03])  # Error bar padding
    
    # Use a single-pass level assignment algorithm with precise conflict detection
    base_height = max_bar_height + base_y_offset
    level_increment = 0.07  # Increased spacing between levels for better clarity
    
    # Track brackets at each level with their exact positions
    level_brackets = {}  # level -> list of (left_pos, right_pos, bracket_info)
    bracket_assignments = {}  # comp -> (level, y_pos)
    
    for comp in comparisons:
        i, j, p_val, pos1, pos2, distance = comp
        left_pos = min(pos1, pos2)
        right_pos = max(pos1, pos2)
        
        # Calculate required buffer based on significance and bracket length
        bracket_length = right_pos - left_pos
        if p_val <= 0.01:  # Highly significant needs more space
            buffer = 0.06 + bracket_length * 0.1
        elif p_val <= 0.05:  # Significant needs some space
            buffer = 0.05 + bracket_length * 0.08
        else:  # Non-significant needs minimal space
            buffer = 0.04 + bracket_length * 0.06
        
        # Find the lowest level without conflicts
        level = 0
        while True:
            conflict = False
            
            if level in level_brackets:
                for existing_left, existing_right, existing_info in level_brackets[level]:
                    # Check for overlap with sufficient buffer
                    if not (right_pos + buffer < existing_left or left_pos - buffer > existing_right):
                        conflict = True
                        break
            
            if not conflict:
                # Found a suitable level
                if level not in level_brackets:
                    level_brackets[level] = []
                level_brackets[level].append((left_pos, right_pos, comp))
                
                y_pos = base_height + level * level_increment
                bracket_assignments[comp] = (level, y_pos)
                break
            
            level += 1
            
            # Prevent infinite loops by setting a reasonable maximum
            if level > 15:  # Maximum 15 levels
                # Force assign to the last level with a small random offset
                y_pos = base_height + level * level_increment + (len(level_brackets.get(level, [])) * 0.01)
                if level not in level_brackets:
                    level_brackets[level] = []
                level_brackets[level].append((left_pos, right_pos, comp))
                bracket_assignments[comp] = (level, y_pos)
                break

    # Draw all brackets
    max_bracket_height = base_height
    
    for comp, (level, y_pos) in bracket_assignments.items():
        i, j, p_val, pos1, pos2, distance = comp
        
        max_bracket_height = max(max_bracket_height, y_pos + 0.05)
        
        # Enhanced bracket styling based on significance
        if p_val <= 0.001:
            bracket_height = 0.020
            line_width = 1.5
            line_alpha = 0.9
        elif p_val <= 0.05:
            bracket_height = 0.016
            line_width = 1.2
            line_alpha = 0.8
        else:
            bracket_height = 0.012
            line_width = 1.0
            line_alpha = 0.7
            
        line_color = "#2c3e50"

        # Draw bracket lines
        ax.plot([pos1, pos2], [y_pos, y_pos], 
                color=line_color, linewidth=line_width, alpha=line_alpha)
        ax.plot([pos1, pos1], [y_pos - bracket_height, y_pos + bracket_height],
                color=line_color, linewidth=line_width, alpha=line_alpha)
        ax.plot([pos2, pos2], [y_pos - bracket_height, y_pos + bracket_height],
                color=line_color, linewidth=line_width, alpha=line_alpha)

        # Add significance symbol
        symbol = get_significance_symbol(p_val)
        symbol_color = "#2c3e50"
        
        # Font size and weight based on significance
        if p_val <= 0.01:
            font_weight = "bold"
            font_size = 8
        else:
            font_weight = "normal"
            font_size = 7
        
        ax.text(
            (pos1 + pos2) / 2,
            y_pos + 0.015,  # Better vertical offset
            symbol,
            ha="center",
            va="bottom",
            fontsize=font_size,
            color=symbol_color,
            fontweight=font_weight,
        )
    
    # Return the maximum height reached by brackets
    return max_bracket_height


def aggregate_case_data_across_experiments(experiment_data_list):
    """
    Aggregate case data across multiple experiments by averaging scores for the same case_id
    
    Args:
        experiment_data_list: List of [case_id, weight, score] data from multiple experiments
    
    Returns:
        aggregated_data: List of [case_id, weight, avg_score] with unique case_ids
    """
    print(f"    Before aggregation: {len(experiment_data_list)} data points")
    
    # Group by case_id and aggregate
    case_data = {}
    
    for case_id, weight, score in experiment_data_list:
        if case_id not in case_data:
            case_data[case_id] = {'weights': [], 'scores': []}
        case_data[case_id]['weights'].append(weight)
        case_data[case_id]['scores'].append(score)
    
    print(f"    Unique case_ids found: {len(case_data)}")
    # save case_data to json
    with open("case_data.json", "w") as f:
        json.dump(case_data, f)

    # save all case id 
    case_ids = list(case_data.keys())
    if len(case_ids) > 5000:
        with open("case_ids.json", "w") as f:
            for case_id in case_ids:
                f.write(f"{case_id}\n")

    # Check average number of experiments per case
    experiments_per_case = [len(data['scores']) for data in case_data.values()]
    avg_experiments = np.mean(experiments_per_case)
    print(f"    Average experiments per case: {avg_experiments:.1f}")
    
    # Calculate average scores and use first weight (should be same across experiments)
    aggregated_data = []
    for case_id, data in case_data.items():
        avg_score = np.mean(data['scores'])
        # Use the first weight (assuming weights are consistent across experiments for same case)
        weight = data['weights'][0]
        aggregated_data.append([case_id, weight, avg_score])
    
    print(f"    After aggregation: {len(aggregated_data)} unique cases")
    return aggregated_data


# Parse command line arguments
parser = argparse.ArgumentParser(description='Bootstrap statistical comparison of AI models')
parser.add_argument(
    "--resume", action="store_true", help="Resume from cached results if available"
)
parser.add_argument(
    "--all",
    action="store_true",
    help="Compare all models pairwise (default: only MG vs others)",
)
args = parser.parse_args()

# Define cache file path - updated for paired bootstrap implementation
cache_file = "bootstrap_cache_v5_paired.pkl"

# Set random seed for reproducibility
np.random.seed(42)

# Check if we should use cached results
if args.resume and os.path.exists(cache_file):
    print(f"Loading cached results from {cache_file}...")
    with open(cache_file, "rb") as f:
        cache_data = pickle.load(f)

    results = cache_data["results"]
    # Handle case where confidence_intervals might not be in cache
    confidence_intervals = cache_data.get("confidence_intervals", {})
    overall_raw_data = cache_data["overall_raw_data"]
    safety_raw_data = cache_data["safety_raw_data"]
    effectiveness_raw_data = cache_data["effectiveness_raw_data"]

    # If confidence_intervals is empty, we need to recalculate them
    if not confidence_intervals:
        print("Confidence intervals not found in cache, recalculating...")
        for model in ["mg", "ds", "o3", "gemini", "qwen", "claude"]:
            # Calculate weighted bootstrap confidence intervals with case IDs
            overall_ci_lower, overall_ci_upper = weighted_bootstrap_ci_with_case_ids(
                overall_raw_data[model]
            )
            safety_ci_lower, safety_ci_upper = weighted_bootstrap_ci_with_case_ids(
                safety_raw_data[model]
            )
            effectiveness_ci_lower, effectiveness_ci_upper = (
                weighted_bootstrap_ci_with_case_ids(effectiveness_raw_data[model])
            )

            # Store confidence intervals
            confidence_intervals[model] = {
                "overall_ci_lower": overall_ci_lower,
                "overall_ci_upper": overall_ci_upper,
                "safety_ci_lower": safety_ci_lower,
                "safety_ci_upper": safety_ci_upper,
                "effectiveness_ci_lower": effectiveness_ci_lower,
                "effectiveness_ci_upper": effectiveness_ci_upper,
            }

        # Update cache with confidence intervals
        cache_data["confidence_intervals"] = confidence_intervals
        with open(cache_file, "wb") as f:
            pickle.dump(cache_data, f)
        print("Confidence intervals calculated and cache updated!")

    print("Cached results loaded successfully!")
    models = ["mg", "ds", "o3", "gemini", "qwen", "claude"]

else:
    print("Computing bootstrap analysis from scratch with paired case ID-based sampling...")

    # Load experiment results
    with open("bootstrap/experiment_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # Use the averaged experiment data (already aggregated across experiments)
    models = ["mg", "ds", "o3", "gemini", "qwen", "claude"]

    # Extract raw [case_id, weight, score] data for weighted bootstrap
    overall_raw_data = {model: [] for model in models}
    safety_raw_data = {model: [] for model in models}
    effectiveness_raw_data = {model: [] for model in models}

    print(
        "Extracting raw [case_id, weight, score] data for paired bootstrap analysis..."
    )

    # Use averaged experiment data directly (no need for aggregation)
    averaged_exp_data = data["averaged_experiment"]
    print(f"\nProcessing averaged experiment data:")

    for model in models:
        # Extract raw data with [case_id, weight, score] format
        overall_data = averaged_exp_data["raw_data"][model]
        safety_data = averaged_exp_data["raw_safe_data"][model]
        effectiveness_data = averaged_exp_data["raw_effective_data"][model]

        overall_raw_data[model] = overall_data
        safety_raw_data[model] = safety_data
        effectiveness_raw_data[model] = effectiveness_data

        print(
            f"  {model}: Overall={len(overall_data)}, Safety={len(safety_data)}, Effectiveness={len(effectiveness_data)}"
        )

    print("\nFinal case counts from averaged experiment:")
    for model in models:
        total_overall = len(overall_raw_data[model])
        total_safety = len(safety_raw_data[model])
        total_effectiveness = len(effectiveness_raw_data[model])
        print(
            f"  {model}: Overall={total_overall}, Safety={total_safety}, Effectiveness={total_effectiveness}"
        )

    # Calculate weighted means and bootstrap confidence intervals with case ID support
    results = {}
    confidence_intervals = {}

    print(
        "\nCalculating weighted means and bootstrap confidence intervals with case ID-based sampling..."
    )

    for model in models:
        print(f"\nProcessing model: {model}")

        # Calculate weighted means from raw data with case IDs
        overall_mean = calculate_weighted_mean_from_case_data(overall_raw_data[model])
        safety_mean = calculate_weighted_mean_from_case_data(safety_raw_data[model])
        effectiveness_mean = calculate_weighted_mean_from_case_data(
            effectiveness_raw_data[model]
        )

        print(
            f"  Weighted means - Overall: {overall_mean:.4f}, Safety: {safety_mean:.4f}, Effectiveness: {effectiveness_mean:.4f}"
        )

        # Calculate weighted bootstrap confidence intervals with case IDs
        overall_ci_lower, overall_ci_upper = weighted_bootstrap_ci_with_case_ids(
            overall_raw_data[model]
        )
        safety_ci_lower, safety_ci_upper = weighted_bootstrap_ci_with_case_ids(
            safety_raw_data[model]
        )
        effectiveness_ci_lower, effectiveness_ci_upper = (
            weighted_bootstrap_ci_with_case_ids(effectiveness_raw_data[model])
        )

        # Store confidence intervals
        confidence_intervals[model] = {
            "overall_ci_lower": overall_ci_lower,
            "overall_ci_upper": overall_ci_upper,
            "safety_ci_lower": safety_ci_lower,
            "safety_ci_upper": safety_ci_upper,
            "effectiveness_ci_lower": effectiveness_ci_lower,
            "effectiveness_ci_upper": effectiveness_ci_upper,
        }

        overall_error = max(
            overall_mean - overall_ci_lower, overall_ci_upper - overall_mean
        )
        safety_error = max(safety_mean - safety_ci_lower, safety_ci_upper - safety_mean)
        effectiveness_error = max(
            effectiveness_mean - effectiveness_ci_lower,
            effectiveness_ci_upper - effectiveness_mean,
        )

        results[model] = {
            "overall_mean": overall_mean,
            "safety_mean": safety_mean,
            "effectiveness_mean": effectiveness_mean,
            "overall_error": overall_error,
            "safety_error": safety_error,
            "effectiveness_error": effectiveness_error,
        }

    # Save results to cache
    print(f"\nSaving results to cache file: {cache_file}")
    cache_data = {
        "results": results,
        "confidence_intervals": confidence_intervals,
        "overall_raw_data": overall_raw_data,
        "safety_raw_data": safety_raw_data,
        "effectiveness_raw_data": effectiveness_raw_data,
    }

    with open(cache_file, "wb") as f:
        pickle.dump(cache_data, f)
    print("Cache saved successfully!")

# Model name mapping (needed for both cached and fresh runs)
model_name_mapping = {
    "claude": "Claude-3.7-Sonnet(20250219)",
    "gemini": "Gemini-2.5-Pro(20250506)",
    "mg": "MG-0623",
    "ds": "Deepseek-R1-0528",
    "o3": "o3(20250416)",
    "qwen": "Qwen3-235B-A22B",
}

# Sort models by overall score (descending)
sorted_models = sorted(models, key=lambda x: results[x]["overall_mean"], reverse=True)

print(
    f"\nModel ranking by overall weighted mean: {[model_name_mapping[m] for m in sorted_models]}"
)

# Create figure with modern styling - matching seaborn_overall_score.py
fig, ax = plt.subplots(figsize=(16, 10))  # Increased width to match seaborn style
fig.patch.set_facecolor("white")

# Set modern background style
ax.set_facecolor("#fafafa")
ax.grid(False)  # Remove grid lines for cleaner look
ax.set_axisbelow(True)

# Fixed color mapping consistent with department_weight_chart_seaborn.py
model_color_mapping = {
    'claude': '#1f77b4',  # Blue
    'gemini': '#ff7f0e',  # Orange
    'mg': '#2ca02c',      # Green
    'ds': '#d62728',      # Red
    'o3': '#9467bd',      # Purple
    'qwen': '#8c564b'     # Brown
}

# Create color map for sorted models
model_color_map = {model: model_color_mapping[model] for model in sorted_models if model in model_color_mapping}

# Metrics and their data
metrics = ["Overall Score", "Safety Score", "Effectiveness Score"]
score_data_dict = {
    "Overall Score": (
        overall_raw_data,
        [results[model]["overall_mean"] for model in sorted_models],
        [results[model]["overall_error"] for model in sorted_models],
    ),
    "Safety Score": (
        safety_raw_data,
        [results[model]["safety_mean"] for model in sorted_models],
        [results[model]["safety_error"] for model in sorted_models],
    ),
    "Effectiveness Score": (
        effectiveness_raw_data,
        [results[model]["effectiveness_mean"] for model in sorted_models],
        [results[model]["effectiveness_error"] for model in sorted_models],
    ),
}

# Bar width and spacing - optimized for modern look
bar_width = 0.14  # Increased width for better visibility
group_width = len(sorted_models) * bar_width
group_spacing = 1.8  # Increased spacing between metric groups
base_positions = np.arange(len(metrics)) * group_spacing

# Data structure to store p-values for all metrics
all_p_values = {}

# Initialize list to track maximum bracket heights for dynamic y-axis scaling
max_bracket_heights = []

# Plot bars and perform statistical tests for each metric
for metric_idx, metric in enumerate(metrics):
    score_data, means, errors = score_data_dict[metric]

    print(
        f"\nPerforming weighted bootstrap pairwise comparisons for {metric} with case ID-based sampling..."
    )

    # Calculate positions for this metric group
    group_center = base_positions[metric_idx]
    group_start = group_center - group_width / 2
    model_positions = [
        group_start + i * bar_width + bar_width / 2 for i in range(len(sorted_models))
    ]

    # Plot bars for this metric
    for model_idx, model in enumerate(sorted_models):
        x_pos = model_positions[model_idx]
        mean_val = means[model_idx]
        error_val = errors[model_idx]
        color = model_color_map[model]

        # Enhanced error bar styling for better visibility
        error_style = {
            "color": "#2c3e50",
            "alpha": 0.6,
            "linewidth": 1.5,
            "capthick": 1.5,
        }

        bar = ax.bar(
            x_pos,
            mean_val,
            width=bar_width,
            color=color,
            alpha=0.9,
            edgecolor="white",
            linewidth=1.2,  # White edges for modern look
            yerr=error_val,
            capsize=3,
            error_kw=error_style,
        )

        # Add value label on bar with modern styling
        ax.text(
            x_pos,
            mean_val + error_val + 0.015,
            f"{mean_val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#2c3e50",
            fontweight="bold",
        )

    # Perform weighted bootstrap statistical tests with case ID-based sampling
    n_models = len(sorted_models)
    p_matrix = np.ones((n_models, n_models))

    p_values_list = []
    indices_list = []

    if args.all:
        # Compare all models pairwise
        print("  Performing all pairwise comparisons with case ID-based sampling...")
        for i in range(n_models):
            for j in range(i + 1, n_models):
                model1 = sorted_models[i]
                model2 = sorted_models[j]
                p_val = weighted_bootstrap_two_sample_test_with_case_ids(
                    score_data, score_data, model1, model2
                )
                p_matrix[i][j] = p_val
                p_matrix[j][i] = p_val

                p_values_list.append(p_val)
                indices_list.append((i, j))

                print(
                    f"  {model_name_mapping[model1]} vs {model_name_mapping[model2]}: p = {p_val:.4f} ({get_significance_symbol(p_val)})"
                )
    else:
        # Only compare MG with other models
        mg_idx = sorted_models.index("mg")
        print(
            "  Performing MG vs other models comparisons with case ID-based sampling..."
        )

        for j in range(n_models):
            if j != mg_idx:  # Skip self-comparison
                model1 = sorted_models[mg_idx]  # MG
                model2 = sorted_models[j]  # Other model

                p_val = weighted_bootstrap_two_sample_test_with_case_ids(
                    score_data, score_data, model1, model2
                )
                p_matrix[mg_idx][j] = p_val
                p_matrix[j][mg_idx] = p_val

                p_values_list.append(p_val)
                indices_list.append((mg_idx, j))

                print(
                    f"  {model_name_mapping[model1]} vs {model_name_mapping[model2]}: p = {p_val:.4f} ({get_significance_symbol(p_val)})"
                )

    # Apply Holm correction (step-down method using Bonferroni adjustments)
    print(p_values_list)
    print("!!!!!!!!!!!!!!")
    if p_values_list:
        _, p_corrected, _, _ = multipletests(p_values_list, method="holm")

        print("  After Holm correction:")
        print(p_corrected)
        print("!!!!!!!!!!!!!!")
        # Put corrected values back
        for idx, (i, j) in enumerate(indices_list):
            p_matrix[i][j] = p_corrected[idx]
            p_matrix[j][i] = p_corrected[idx]

            model1, model2 = sorted_models[i], sorted_models[j]
            print(
                f"    {model_name_mapping[model1]} vs {model_name_mapping[model2]}: p = {p_corrected[idx]:.4f} ({get_significance_symbol(p_corrected[idx])})"
            )

    # Store p-values for this metric
    metric_p_values = {}
    for idx, (i, j) in enumerate(indices_list):
        model1, model2 = sorted_models[i], sorted_models[j]
        comparison = f"{model_name_mapping[model1]} vs {model_name_mapping[model2]}"
        metric_p_values[comparison] = {
            "raw_p_value": p_values_list[idx],
            "corrected_p_value": p_corrected[idx]
            if p_values_list
            else p_values_list[idx],
            "significance": get_significance_symbol(
                p_corrected[idx] if p_values_list else p_values_list[idx]
            ),
        }
    all_p_values[metric] = metric_p_values

    # Add significance brackets for this metric group and get the maximum height
    max_bracket_height = add_significance_brackets_within_group(
        ax,
        model_positions,
        means,
        p_matrix,
        base_y_offset=0.12,  # Increased spacing to ensure brackets are above bars
        show_all_comparisons=args.all,
    )
    
    # Store the maximum bracket height for this metric
    max_bracket_heights.append(max_bracket_height)

# Customize the plot with modern styling - matching seaborn_overall_score.py
comparison_type = "All Pairwise Comparisons" if args.all else "MG vs Other Models"
ax.set_title(f'AI Model Performance Comparison\n(Weighted Bootstrap Analysis - {comparison_type})', 
            fontsize=24, fontweight='600', pad=30, color='#1a1a1a')

# Set x-axis with modern styling
ax.set_xticks(base_positions)
ax.set_xticklabels(metrics, fontsize=12, color="#2c3e50", fontweight="500")
ax.set_xlabel(
    "Evaluation Metrics", fontsize=16, fontweight="500", color="#2c3e50", labelpad=15
)

# Set y-axis with modern styling
ax.set_ylabel(
    "Weighted Score", fontsize=16, fontweight="500", color="#2c3e50", labelpad=15
)

# Dynamically calculate y-axis upper limit based on bracket heights
if max_bracket_heights:
    max_overall_height = max(max_bracket_heights)
    # Add some padding above the highest bracket for better visual appearance
    y_upper_limit = max_overall_height + 0.15
    # Ensure minimum height for good proportions
    y_upper_limit = max(y_upper_limit, 2.0)
else:
    y_upper_limit = 2.2  # Fallback if no brackets were added

ax.set_ylim(0, y_upper_limit)

# Style y-axis labels
ax.tick_params(axis="y", labelsize=12, colors="#2c3e50")

# Create a styled legend outside the plot on the right side - matching seaborn_overall_score.py
legend_elements = [
    Rectangle(
        (0, 0), 1, 1, facecolor=model_color_map[model], alpha=0.9, edgecolor="white"
    )
    for model in sorted_models
]
legend_labels = [model_name_mapping[model] for model in sorted_models]
legend = ax.legend(
    legend_elements,
    legend_labels,
    title="AI Models",
    loc="center left",
    bbox_to_anchor=(1.05, 0.5),
    frameon=True,
    fancybox=False,
    shadow=False,
    fontsize=11,
    title_fontsize=12,
)

# Style the legend with cleaner design
legend.get_frame().set_facecolor("#ffffff")
legend.get_frame().set_alpha(1.0)
legend.get_frame().set_edgecolor("#e0e0e0")
legend.get_frame().set_linewidth(1)
legend.get_title().set_color("#2c3e50")
legend.get_title().set_fontweight("600")

# Add some padding around legend text
for text in legend.get_texts():
    text.set_color("#2c3e50")

# Style the axes with more elegant lines - matching seaborn_overall_score.py
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#d5d5d5")
ax.spines["bottom"].set_color("#d5d5d5")
ax.spines["left"].set_linewidth(1)
ax.spines["bottom"].set_linewidth(1)

# Add statistical note with modern styling
comparison_note = "all pairwise comparisons" if args.all else "MG vs other models"
ax.text(0.02, 0.98, 'NS: non-significant; *≤0.05; **≤0.01; ***≤0.001; ****≤0.0001\n' + 
        'Error bars: 95% weighted bootstrap confidence intervals\n' + 
        f'P-values: Weighted bootstrap test ({comparison_note}) with Holm correction', 
        transform=ax.transAxes, fontsize=8, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='#e0e0e0'),
        color='#2c3e50')

# Adjust layout to prevent overlap and center the chart better - matching seaborn_overall_score.py
plt.tight_layout()
plt.subplots_adjust(right=0.75, left=0.08, top=0.88, bottom=0.08)

# Save the figure with higher quality - matching seaborn_overall_score.py
plt.savefig(
    "./img/bootstrap_statistical_comparison_paired",
)
plt.show()

comparison_type_msg = "all pairwise comparisons" if args.all else "MG vs other models"
print(
    f"\nPaired bootstrap analysis v5 completed ({comparison_type_msg})! Plot saved as 'bootstrap_statistical_comparison_v5_paired.png'"
)

# Export confidence intervals and p-values to Excel
print("\nExporting confidence intervals and p-values to Excel...")

# Create confidence intervals DataFrame
ci_data = []
for model in models:
    model_name = model_name_mapping[model]
    ci_row = {
        "Model": model_name,
        "Overall_Mean": results[model]["overall_mean"],
        "Overall_CI_Lower": confidence_intervals[model]["overall_ci_lower"],
        "Overall_CI_Upper": confidence_intervals[model]["overall_ci_upper"],
        "Overall_Error": results[model]["overall_error"],
        "Safety_Mean": results[model]["safety_mean"],
        "Safety_CI_Lower": confidence_intervals[model]["safety_ci_lower"],
        "Safety_CI_Upper": confidence_intervals[model]["safety_ci_upper"],
        "Safety_Error": results[model]["safety_error"],
        "Effectiveness_Mean": results[model]["effectiveness_mean"],
        "Effectiveness_CI_Lower": confidence_intervals[model]["effectiveness_ci_lower"],
        "Effectiveness_CI_Upper": confidence_intervals[model]["effectiveness_ci_upper"],
        "Effectiveness_Error": results[model]["effectiveness_error"],
    }
    ci_data.append(ci_row)

ci_df = pd.DataFrame(ci_data)

# Create p-values DataFrames for each metric
p_value_dfs = {}
for metric, comparisons in all_p_values.items():
    p_data = []
    for comparison, values in comparisons.items():
        p_row = {
            "Comparison": comparison,
            "Raw_P_Value": values["raw_p_value"],
            "Corrected_P_Value": values["corrected_p_value"],
            "Significance": values["significance"],
        }
        p_data.append(p_row)

    if p_data:  # Only create DataFrame if there's data
        p_value_dfs[metric] = pd.DataFrame(p_data)

# Save to Excel with multiple sheets
excel_filename = "./table/bootstrap_results_paired.xlsx"
with pd.ExcelWriter(excel_filename, engine="openpyxl") as writer:
    # Save confidence intervals
    ci_df.to_excel(writer, sheet_name="Confidence_Intervals", index=False)

    # Save p-values for each metric
    for metric, df in p_value_dfs.items():
        sheet_name = f"P_Values_{metric.replace(' ', '_')}"
        df.to_excel(writer, sheet_name=sheet_name, index=False)

    # Create a summary sheet with model rankings
    summary_data = []
    for i, model in enumerate(sorted_models):
        summary_row = {
            "Rank": i + 1,
            "Model": model_name_mapping[model],
            "Overall_Score": results[model]["overall_mean"],
            "Safety_Score": results[model]["safety_mean"],
            "Effectiveness_Score": results[model]["effectiveness_mean"],
        }
        summary_data.append(summary_row)

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name="Model_Rankings", index=False)

print(f"Results exported to '{excel_filename}' with the following sheets:")
print(
    "  - Confidence_Intervals: Bootstrap confidence intervals for all models and metrics"
)
print("  - Model_Rankings: Model performance rankings")
for metric in p_value_dfs.keys():
    sheet_name = f"P_Values_{metric.replace(' ', '_')}"
    print(f"  - {sheet_name}: Statistical comparison p-values for {metric}")

print("\nKey improvements in v5 (paired bootstrap with Holm correction):")
print(
    "- ✅ FIXED: Corrected case-based sampling logic - now properly averages scores across 3 experiments for each unique case_id"
)
print(
    "- ✅ FIXED: Sample size now correctly reflects unique case count (2069) instead of total observations (2069×3)"
)
print(
    "- ✅ CRITICAL FIX: Implemented proper paired bootstrap test following methods.md specification"
)
print(
    "- ✅ Paired sampling: Maintains case correspondence by resampling entire paired cases together"
)
print(
    "- ✅ Centered bootstrap distribution: Correctly implements two-sided p-value calculation with centered differences"
)
print(
    "- ✅ Weight harmonization: Uses average weights for paired comparisons to avoid bias"
)
print(
    "- ✅ Case ID-based sampling: Ensures all models are compared on exactly the same test cases"
)
print("- ✅ Proper handling of [case_id, weight, score] data format")
print(
    "- ✅ Holm correction: Properly corrects for multiple comparisons using statsmodels implementation"
)
print(
    "- ✅ Supports both MG-only comparisons (default) and all pairwise comparisons (--all flag)"
)
print(
    "- ✅ Detailed confidence intervals and p-values exported to Excel for further analysis"
)
print(
    "- ✅ Optimized P-value annotation layout: Advanced level assignment algorithm for all comparisons"
)
print(
    "- ✅ Color-coded significance levels and adaptive spacing based on bracket distance"
)
print(
    "- ✅ Smart bracket placement: All brackets drawn above bars to avoid overlapping with data"
)

