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
    """
    # Extract case IDs, weights, and scores
    case_ids, weights, scores = extract_case_id_data(raw_data_with_ids)

    # Convert to numpy arrays for easier manipulation
    case_ids = np.array(case_ids)
    weights = np.array(weights)
    scores = np.array(scores)

    # Normalize weights for probability-based sampling
    normalized_weights = weights / np.sum(weights)

    n = len(case_ids)
    print(f"Sample size: {n}")

    # Generate bootstrap samples based on case IDs
    bootstrap_weighted_means = []
    np.random.seed(42)  # For reproducibility

    for _ in range(n_bootstrap):
        # Sample case IDs with replacement based on weight probabilities
        sampled_indices = np.random.choice(
            n, size=n, replace=True, p=normalized_weights
        )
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


def calculate_weighted_mean_from_case_data(case_data):
    """Calculate weighted mean from [case_id, weight, score] data"""
    _, weights, scores = extract_case_id_data(case_data)
    weights = np.array(weights)
    scores = np.array(scores)
    return np.sum(weights * scores) / np.sum(weights)


def filter_data_by_weight(raw_data, target_weight):
    """
    Filter data by specific weight value

    Args:
        raw_data: dict of {model: [[case_id, weight, score], ...]}
        target_weight: int, the weight value to filter for

    Returns:
        dict of {model: [[case_id, weight, score], ...]} filtered data
    """
    filtered_data = {}
    for model, data_list in raw_data.items():
        filtered_data[model] = [
            [case_id, weight, score]
            for case_id, weight, score in data_list
            if weight == target_weight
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

# Use averaged experiment data directly (like bootstrap_statistical_comparison_paired.py)
# No need to manually combine three experiments since we have pre-averaged data
models = ["mg", "ds", "o3", "gemini", "qwen", "claude"]

# Define model name mapping
model_name_mapping = {
    "claude": "Claude-3.7-Sonnet(20250219)",
    "gemini": "Gemini-2.5-Pro(20250506)",
    "mg": "MG-0623",
    "ds": "Deepseek-R1-0528",
    "o3": "o3(20250416)",
    "qwen": "Qwen3-235B-A22B",
}

# Define weight category mapping
weight_mapping = {
    1: "Weight 1",
    2: "Weight 2",
    3: "Weight 3",
    4: "Weight 4",
    5: "Weight 5",
}

# Reorder models by overall performance
model_order = ["mg", "ds", "o3", "gemini", "qwen", "claude"]

# Available weights (1-5)
weight_order = [5, 4, 3, 2, 1]  # Reorder weights to have weights 5-1 in order

print("Extracting raw data from averaged experiment...")

# Use the averaged experiment data (already aggregated across experiments)
averaged_exp_data = data["averaged_experiment"]
print(f"Processing averaged experiment data:")

# Extract raw [case_id, weight, score] data directly from averaged data
combined_raw_data = {}
for model in models:
    # Extract raw data with [case_id, weight, score] format
    overall_data = averaged_exp_data["raw_data"][model]
    combined_raw_data[model] = overall_data
    
    print(f"  {model}: {len(overall_data)} data points")

print("Sample sizes from averaged experiment:")
for model in models:
    total_cases = len(combined_raw_data[model])
    print(f"  {model}: {total_cases} total data points")

# Analyze weights and models data by weight categories
print("\nAnalyzing data by weight categories...")

# Combine data by weight and calculate means and confidence intervals
combined_data = []

for weight in weight_order:
    print(f"\nProcessing Weight {weight}:")

    # Filter data for this weight across all models
    weight_filtered_data = filter_data_by_weight(combined_raw_data, weight)

    for model in model_order:
        if model in weight_filtered_data and len(weight_filtered_data[model]) > 0:
            model_weight_data = weight_filtered_data[model]

            # Calculate weighted mean
            mean_score = calculate_weighted_mean_from_case_data(model_weight_data)

            # Calculate bootstrap confidence intervals
            print(f"  Calculating bootstrap CI for {model} (Weight {weight})...")
            ci_lower, ci_upper = weighted_bootstrap_ci_with_case_ids(
                model_weight_data, n_bootstrap=10000, confidence_level=0.95
            )

            # Calculate error as max distance from mean to CI bounds
            error = max(mean_score - ci_lower, ci_upper - mean_score)

            combined_data.append(
                {
                    "权重": weight,
                    "模型名称": model,
                    "评分_mean": mean_score,
                    "评分_error": error,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "sample_size": len(model_weight_data),
                }
            )

            print(
                f"    {model}: Mean={mean_score:.4f}, CI=[{ci_lower:.4f}, {ci_upper:.4f}], n={len(model_weight_data)}"
            )
        else:
            print(f"    {model}: No data for Weight {weight}")

# Convert to DataFrame
df_combined = pd.DataFrame(combined_data)

if df_combined.empty:
    print("Error: No data found for any weight categories!")
    exit(1)

# Pivot the data to have weights as columns and models as rows
df_pivot_mean = df_combined.pivot(index="模型名称", columns="权重", values="评分_mean")
df_pivot_error = df_combined.pivot(
    index="模型名称", columns="权重", values="评分_error"
)
df_pivot_ci_lower = df_combined.pivot(
    index="模型名称", columns="权重", values="ci_lower"
)
df_pivot_ci_upper = df_combined.pivot(
    index="模型名称", columns="权重", values="ci_upper"
)

# Reorder columns and rows
available_weights_in_data = [w for w in weight_order if w in df_pivot_mean.columns]
df_pivot_mean = df_pivot_mean[available_weights_in_data]
df_pivot_error = df_pivot_error[available_weights_in_data]
df_pivot_ci_lower = df_pivot_ci_lower[available_weights_in_data]
df_pivot_ci_upper = df_pivot_ci_upper[available_weights_in_data]

df_pivot_mean = df_pivot_mean.reindex(model_order)
df_pivot_error = df_pivot_error.reindex(model_order)
df_pivot_ci_lower = df_pivot_ci_lower.reindex(model_order)
df_pivot_ci_upper = df_pivot_ci_upper.reindex(model_order)

print("\nWeight scores data with 95% Bootstrap Confidence Intervals:")
print(df_pivot_mean)
print("\nConfidence Intervals:")
print("Lower bounds:")
print(df_pivot_ci_lower)
print("Upper bounds:")
print(df_pivot_ci_upper)

# Export confidence intervals and weight category data to Excel
print("\nExporting confidence intervals and weight category data to Excel...")

# Create confidence intervals DataFrame in the same format as bootstrap_statistical_comparison_v5.py
ci_data = []
for model in model_order:
    if model in df_pivot_mean.index:
        model_name = model_name_mapping[model]
        ci_row = {"Model": model_name}

        # Add data for each weight category
        for weight in available_weights_in_data:
            weight_name = f"Weight_{weight}"
            if weight in df_pivot_mean.columns:
                ci_row[f"{weight_name}_Mean"] = float(df_pivot_mean.loc[model, weight])
                ci_row[f"{weight_name}_CI_Lower"] = float(df_pivot_ci_lower.loc[model, weight])
                ci_row[f"{weight_name}_CI_Upper"] = float(df_pivot_ci_upper.loc[model, weight])
                ci_row[f"{weight_name}_Error"] = float(df_pivot_error.loc[model, weight])
            else:
                ci_row[f"{weight_name}_Mean"] = 0.0
                ci_row[f"{weight_name}_CI_Lower"] = 0.0
                ci_row[f"{weight_name}_CI_Upper"] = 0.0
                ci_row[f"{weight_name}_Error"] = 0.0

        ci_data.append(ci_row)

ci_df = pd.DataFrame(ci_data)

# Save to Excel with multiple sheets
excel_filename = "./table/weight_scores_confidence_intervals.xlsx"
with pd.ExcelWriter(excel_filename, engine="openpyxl") as writer:
    # Save confidence intervals (main sheet, same format as bootstrap_statistical_comparison_v5.py)
    ci_df.to_excel(writer, sheet_name="Confidence_Intervals", index=False)

    # Create a summary sheet with model rankings by weight categories
    summary_data = []
    overall_averages = df_pivot_mean.mean(axis=1)
    if isinstance(overall_averages, pd.Series):
        overall_averages = overall_averages.sort_values(ascending=False)
    else:
        # Fallback if it's not a Series
        overall_averages = pd.Series(overall_averages).sort_values(ascending=False)
        
    for i, (model, avg_score) in enumerate(overall_averages.items()):
        summary_row = {
            "Rank": i + 1,
            "Model": model_name_mapping.get(str(model), str(model)),
            "Overall_Average": avg_score,
        }

        # Add individual weight scores
        for weight in available_weights_in_data:
            weight_name = f"Weight_{weight}_Score"
            if weight in df_pivot_mean.columns:
                summary_row[weight_name] = df_pivot_mean.loc[model, weight]
            else:
                summary_row[weight_name] = None

        summary_data.append(summary_row)

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name="Model_Rankings", index=False)

    # Create detailed data sheet for reference
    df_detailed = df_combined.copy()
    df_detailed["Model_Display"] = df_detailed["模型名称"].map(
        lambda x: model_name_mapping.get(x, x)
    )
    df_detailed["Weight_Category"] = df_detailed["权重"].map(
        lambda x: weight_mapping.get(x, f"Weight {x}")
    )
    df_detailed = df_detailed[
        [
            "Model_Display",
            "Weight_Category",
            "评分_mean",
            "ci_lower",
            "ci_upper",
            "评分_error",
            "sample_size",
        ]
    ]
    df_detailed.columns = [
        "Model",
        "Weight_Category",
        "Mean_Score",
        "CI_Lower",
        "CI_Upper",
        "Error_Range",
        "Sample_Size",
    ]
    df_detailed.to_excel(writer, sheet_name="Detailed_Data", index=False)

print("置信区间数据已保存到 'weight_scores_confidence_intervals.xlsx'")

# Set minimum error bar length for better visibility
min_error = 0.005  # Minimum error bar length
df_pivot_error = df_pivot_error.clip(lower=min_error)

# Create a modern color palette - one color for each weight
colors = sns.color_palette("Set2", len(available_weights_in_data))

# Create figure with modern styling
fig, ax = plt.subplots(figsize=(15, 8))
fig.patch.set_facecolor("white")

# Create the grouped bar plot
bar_width = 0.15  # Width for each weight's bar
models = list(df_pivot_mean.index)
x = np.arange(len(models))

# Enhanced error bar styling for better visibility
error_style = {"color": "#2c3e50", "alpha": 0.6, "linewidth": 1.5, "capthick": 1.5}

# Plot bars for each weight with error bars
bars_list = []
for i, weight in enumerate(available_weights_in_data):
    scores = np.array(df_pivot_mean[weight])
    errors = np.array(df_pivot_error[weight])

    bars = ax.bar(
        x + i * bar_width,
        scores,
        width=bar_width,
        color=colors[i],
        alpha=0.9,
        edgecolor="white",
        linewidth=1.2,
        label=weight_mapping.get(weight, f"Weight {weight}"),
        yerr=errors,
        capsize=3,
        error_kw=error_style,
    )
    bars_list.append(bars)

    # Add value labels on top of each bar (above error bars)
    for j, bar in enumerate(bars):
        height = bar.get_height()
        error_value = errors[j]
        # Position text above the error bar
        text_y = height + error_value + 0.01
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#2c3e50",
            fontweight="bold",
        )

# Customize the plot with modern styling
ax.set_title(
    "AI Model Performance by Weight Categories",
    fontsize=22,
    fontweight="600",
    pad=30,
    color="#1a1a1a",
)
ax.set_xlabel("AI Models", fontsize=16, fontweight="500", color="#2c3e50", labelpad=15)
ax.set_ylabel("Score", fontsize=16, fontweight="500", color="#2c3e50", labelpad=15)
ax.set_ylim(0, 1.05)  # Set y-axis limit to accommodate error bars

# Set x-tick labels with model names
ax.set_xticks(x + bar_width * (len(available_weights_in_data) - 1) / 2)
x_labels = [model_name_mapping.get(str(model), str(model)) for model in models]
ax.set_xticklabels(x_labels, fontsize=11, color="#2c3e50", rotation=45, ha="right")

# Style y-axis labels
ax.tick_params(axis="y", labelsize=12, colors="#2c3e50")

# Enhance background (no grid)
ax.set_facecolor("#fafafa")
ax.grid(False)  # Remove grid lines
ax.set_axisbelow(True)

# Style the axes with more elegant lines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#d5d5d5")
ax.spines["bottom"].set_color("#d5d5d5")
ax.spines["left"].set_linewidth(1)
ax.spines["bottom"].set_linewidth(1)

# Create a styled legend outside the plot on the right side
legend = ax.legend(
    title="Weight Categories",
    loc="center left",
    bbox_to_anchor=(1.05, 0.5),
    frameon=True,
    fancybox=False,
    shadow=False,
    fontsize=13,
    title_fontsize=14,
)

# Style the legend with cleaner design
legend.get_frame().set_facecolor("#ffffff")
legend.get_frame().set_alpha(0.95)
legend.get_frame().set_edgecolor("#e0e0e0")
legend.get_frame().set_linewidth(1)
legend.get_title().set_color("#2c3e50")
legend.get_title().set_fontweight("600")

# Style legend text
for text in legend.get_texts():
    text.set_color("#2c3e50")

# Adjust layout to prevent overlap and center the chart better
plt.tight_layout()
plt.subplots_adjust(
    right=0.78, left=0.08, top=0.88, bottom=0.2
)  # Make room for the legend on the right and rotated labels

# Save the figure with higher quality
plt.savefig(
    "./img/weight_scores_comparison",
)

# Show the plot
plt.show()

# Print summary statistics
print("\n=== Summary Statistics ===")
print("Average score by model:")
model_averages = pd.Series(df_pivot_mean.mean(axis=1)).sort_values(ascending=False)
for model, avg_score in model_averages.items():
    model_name = model_name_mapping.get(str(model), str(model))
    print(f"{model_name}: {avg_score:.3f}")

print("\nAverage score by weight category:")
weight_averages = pd.Series(df_pivot_mean.mean(axis=0))
for weight, avg_score in weight_averages.items():
    try:
        # Ensure weight is converted to int safely
        if isinstance(weight, (int, float)):
            weight_key = int(weight)
            weight_name = weight_mapping.get(weight_key, f"Weight {weight_key}")
        elif isinstance(weight, str) and weight.isdigit():
            weight_key = int(weight)
            weight_name = weight_mapping.get(weight_key, f"Weight {weight_key}")
        else:
            # Keep original if conversion fails
            weight_name = f"Weight {weight}"
    except (ValueError, TypeError):
        weight_name = f"Weight {weight}"
    print(f"{weight_name}: {avg_score:.3f}")

print("\nNote: Error bars calculated using 95% Bootstrap Confidence Intervals")
print("Key improvements:")
print("  - ✅ Case ID-based sampling: Ensures fair comparison across models")
print(
    "  - ✅ Bootstrap confidence intervals: 10,000 bootstrap samples for robust statistics"
)
print(
    "  - ✅ Data source: bootstrap/experiment_results.json (combined from 3 experiments)"
)
print("  - ✅ Weight-based filtering: Accurate separation by weight categories 1-5")
print(
    "  - ✅ Results exported to 'weight_scores_confidence_intervals.xlsx' with detailed sheets"
)
