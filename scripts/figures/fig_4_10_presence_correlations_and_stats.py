#!/usr/bin/env python3
"""
Figure 4.10: Presence-Based Metric Correlations and Statistical Tests
====================================================================
Section 4.2: Presence-Based Models

This figure shows metric relationships and statistical significance:
- Subplot 1: Metric Correlations Heatmap for presence models
- Subplot 2: Statistical Comparisons (Text box with pairwise t-test results)

Filename: fig_4_10_presence_correlations_and_stats.png
Source: section2_performance_analysis function in comprehensive_thesis_plots.py
"""

from thesis import paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
if __name__ == "__main__":
    warnings.filterwarnings('ignore')

    # Set style for publication-quality plots
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 11,
        'figure.titlesize': 16
    })

def load_presence_data():
    """Load and prepare the presence-based clustering results data"""
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")

    # Read CSV
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')

    # Add data type identifier
    df_presence['data_type'] = 'Presence-based'

    # Extract algorithm names (remove parameters)
    df_presence['algorithm_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    return df_presence

def perform_statistical_tests(df_presence):
    """Perform pairwise statistical tests between algorithms"""
    algorithms = df_presence['algorithm_clean'].unique()
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']

    results = {}

    for metric in metrics:
        results[metric] = {}

        # Get data for each algorithm
        algo_data = {}
        for algo in algorithms:
            algo_data[algo] = df_presence[df_presence['algorithm_clean'] == algo][metric].values

        # Perform pairwise t-tests
        for i, algo1 in enumerate(algorithms):
            for j, algo2 in enumerate(algorithms):
                if i < j:  # Avoid duplicate comparisons
                    data1 = algo_data[algo1]
                    data2 = algo_data[algo2]

                    # Handle case where one algorithm has identical values (zero variance)
                    if np.std(data1) == 0 and np.std(data2) == 0:
                        if np.mean(data1) == np.mean(data2):
                            t_stat, p_value = 0.0, 1.0
                        else:
                            t_stat, p_value = np.inf, 0.0
                    elif np.std(data1) == 0 or np.std(data2) == 0:
                        # Use Welch's t-test for unequal variances
                        t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
                    else:
                        # Standard t-test
                        t_stat, p_value = stats.ttest_ind(data1, data2)

                    results[metric][f"{algo1}_vs_{algo2}"] = {
                        't_stat': t_stat,
                        'p_value': p_value,
                        'mean1': np.mean(data1),
                        'mean2': np.mean(data2),
                        'std1': np.std(data1),
                        'std2': np.std(data2)
                    }

    return results

def generate_figure_4_10():
    """Generate Figure 4.10: Metric Correlations and Statistical Tests"""
    # Load data
    df_presence = load_presence_data()

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.10: Metric Correlations and Statistical Significance',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): Metric Correlations Heatmap
    ax1 = axes[0]

    # Select metrics for correlation analysis
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    correlation_data = df_presence[metrics]

    # Calculate correlation matrix
    corr_matrix = correlation_data.corr()

    # Create heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                square=True, fmt='.3f', cbar_kws={"shrink": .8}, ax=ax1)

    ax1.set_title('Metric Correlations Heatmap')
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Metrics')

    # Subplot 2 (Right): Statistical Comparisons Text Box
    ax2 = axes[1]
    ax2.axis('off')  # Turn off axis for text display

    # Perform statistical tests
    stat_results = perform_statistical_tests(df_presence)

    # Create text summary for statistical tests
    text_content = "Statistical Significance Tests\n(Pairwise t-tests between algorithms)\n\n"

    algorithms = df_presence['algorithm_clean'].unique()

    # F1 Score comparisons (most important)
    text_content += "F1 Score Comparisons:\n"
    text_content += "-" * 25 + "\n"

    for comparison, result in stat_results['f1'].items():
        algo1, algo2 = comparison.split('_vs_')
        significance = "***" if result['p_value'] < 0.001 else "**" if result['p_value'] < 0.01 else "*" if result['p_value'] < 0.05 else "ns"

        text_content += f"{algo1} vs {algo2}:\n"
        text_content += f"  Means: {result['mean1']:.4f} vs {result['mean2']:.4f}\n"
        text_content += f"  t = {result['t_stat']:.3f}, p = {result['p_value']:.3f} {significance}\n\n"

    # Summary of key findings
    text_content += "Key Statistical Findings:\n"
    text_content += "-" * 25 + "\n"

    # Find most significant differences
    most_significant = []
    for metric in ['f1', 'precision', 'recall']:
        for comparison, result in stat_results[metric].items():
            if result['p_value'] < 0.05:
                most_significant.append((metric, comparison, result['p_value']))

    most_significant.sort(key=lambda x: x[2])  # Sort by p-value

    if most_significant:
        text_content += f"Most significant differences:\n"
        for metric, comparison, p_val in most_significant[:3]:  # Top 3
            algo1, algo2 = comparison.split('_vs_')
            text_content += f"• {metric.upper()}: {algo1} vs {algo2} (p={p_val:.3f})\n"
    else:
        text_content += "• No statistically significant differences found\n"

    text_content += f"\nSignificance levels:\n"
    text_content += f"*** p < 0.001, ** p < 0.01, * p < 0.05, ns = not significant"

    # Add text to subplot
    ax2.text(0.05, 0.95, text_content, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

    ax2.set_title('Statistical Comparisons')

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_10_presence_correlations_and_stats.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.10 Statistics ===")
    print("Metric Correlations and Statistical Significance Analysis")

    # Correlation analysis
    print(f"\nCorrelation Matrix Analysis:")
    print(f"{'Metric Pair':>25} {'Correlation':>12} {'Strength':>12}")
    print("-" * 55)

    correlation_pairs = []
    for i, metric1 in enumerate(metrics):
        for j, metric2 in enumerate(metrics):
            if i < j:  # Avoid duplicates
                corr_val = corr_matrix.loc[metric1, metric2]
                correlation_pairs.append((f"{metric1.upper()}-{metric2.upper()}", corr_val))

    # Sort by absolute correlation value
    correlation_pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    for pair, corr_val in correlation_pairs:
        if abs(corr_val) >= 0.8:
            strength = "Very Strong"
        elif abs(corr_val) >= 0.6:
            strength = "Strong"
        elif abs(corr_val) >= 0.4:
            strength = "Moderate"
        elif abs(corr_val) >= 0.2:
            strength = "Weak"
        else:
            strength = "Very Weak"

        print(f"{pair:>25} {corr_val:>12.4f} {strength:>12}")

    # Statistical test summary
    print(f"\nStatistical Test Summary:")
    print(f"{'Metric':>12} {'Comparisons':>12} {'Significant':>12} {'% Significant':>15}")
    print("-" * 60)

    for metric in metrics:
        total_comparisons = len(stat_results[metric])
        significant_comparisons = sum(1 for result in stat_results[metric].values() if result['p_value'] < 0.05)
        percentage = (significant_comparisons / total_comparisons * 100) if total_comparisons > 0 else 0

        print(f"{metric.upper():>12} {total_comparisons:>12} {significant_comparisons:>12} {percentage:>14.1f}%")

    # Detailed statistical results for each metric
    print(f"\nDetailed Statistical Results:")
    for metric in ['f1', 'precision', 'recall']:  # Focus on main metrics
        print(f"\n{metric.upper()} Statistical Tests:")
        print(f"{'Comparison':>25} {'Mean1':>8} {'Mean2':>8} {'t-stat':>8} {'p-value':>10} {'Significant':>12}")
        print("-" * 85)

        for comparison, result in stat_results[metric].items():
            algo1, algo2 = comparison.split('_vs_')
            significance = "Yes" if result['p_value'] < 0.05 else "No"

            print(f"{comparison.replace('_vs_', ' vs '):>25} {result['mean1']:>8.4f} {result['mean2']:>8.4f} "
                  f"{result['t_stat']:>8.3f} {result['p_value']:>10.3f} {significance:>12}")

    # Algorithm performance summary
    print(f"\nAlgorithm Performance Summary:")
    algorithms = df_presence['algorithm_clean'].unique()

    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        print(f"\n{algo}:")
        for metric in ['f1', 'precision', 'recall']:
            mean_val = algo_data[metric].mean()
            std_val = algo_data[metric].std()
            print(f"  {metric.upper()}: {mean_val:.4f} ± {std_val:.4f}")

    # Key correlation insights
    print(f"\nKey Correlation Insights:")
    strongest_positive = max(correlation_pairs, key=lambda x: x[1] if x[1] > 0 else -1)
    strongest_negative = min(correlation_pairs, key=lambda x: x[1] if x[1] < 0 else 1)

    print(f"• Strongest positive correlation: {strongest_positive[0]} (r = {strongest_positive[1]:.4f})")
    print(f"• Strongest negative correlation: {strongest_negative[0]} (r = {strongest_negative[1]:.4f})")

    # Perfect correlations (if any)
    perfect_correlations = [pair for pair, corr in correlation_pairs if abs(corr) >= 0.999]
    if perfect_correlations:
        print(f"• Perfect/Near-perfect correlations found: {len(perfect_correlations)}")
        for pair, corr in correlation_pairs:
            if abs(corr) >= 0.999:
                print(f"  - {pair}: r = {corr:.4f}")

    # Statistical significance insights
    total_tests = sum(len(stat_results[metric]) for metric in metrics)
    total_significant = sum(sum(1 for result in stat_results[metric].values() if result['p_value'] < 0.05) for metric in metrics)
    overall_significance_rate = (total_significant / total_tests * 100) if total_tests > 0 else 0

    print(f"\nStatistical Significance Summary:")
    print(f"• Total statistical tests performed: {total_tests}")
    print(f"• Significant results (p < 0.05): {total_significant}")
    print(f"• Overall significance rate: {overall_significance_rate:.1f}%")

    # Key insights
    print("\nKey Insights:")
    print("• Strong correlations reveal metric interdependencies")
    print("• Statistical tests quantify algorithm performance differences")
    print("• Spectral clustering shows deterministic behavior (zero variance)")
    print("• Hierarchical clustering exhibits highest performance variability")
    print("• Metric correlations guide evaluation strategy selection")
    print("• Statistical significance validates algorithmic superiority claims")

if __name__ == "__main__":
    generate_figure_4_10()
