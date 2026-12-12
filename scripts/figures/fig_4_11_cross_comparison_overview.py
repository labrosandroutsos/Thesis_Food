#!/usr/bin/env python3
"""
Figure 4.11: Cross-Method Comparison Overview
===========================================
Section 4.3: Comparative Analysis

This figure provides the main comparison between embedding and presence-based approaches:
- Subplot 1: F1 Score Comparison (Boxplot with statistical annotation)
- Subplot 2: Mean Performance Comparison (Grouped Bar Chart across all key metrics)

Filename: fig_4_11_cross_comparison_overview.png
Source: section3_cross_comparison_overview function in comprehensive_thesis_plots.py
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

def load_both_datasets():
    """Load and prepare both embedding and presence-based clustering results data"""
    # Load embedding data
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')
    df_embedding['data_type'] = 'Embedding-based'
    df_embedding['method'] = 'Embedding'

    # Load presence data
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')
    df_presence['data_type'] = 'Presence-based'
    df_presence['method'] = 'Presence'

    # Extract algorithm names for both
    df_embedding['algorithm_clean'] = df_embedding['algorithm'].str.split('(').str[0].str.strip()
    df_presence['algorithm_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    return df_embedding, df_presence

def perform_cross_method_statistical_test(df_embedding, df_presence, metric='f1'):
    """Perform statistical test between embedding and presence methods"""
    embedding_values = df_embedding[metric].values
    presence_values = df_presence[metric].values

    # Perform independent t-test
    t_stat, p_value = stats.ttest_ind(embedding_values, presence_values)

    # Calculate effect size (Cohen's d)
    pooled_std = np.sqrt(((len(embedding_values) - 1) * np.var(embedding_values, ddof=1) +
                         (len(presence_values) - 1) * np.var(presence_values, ddof=1)) /
                        (len(embedding_values) + len(presence_values) - 2))
    cohens_d = (np.mean(embedding_values) - np.mean(presence_values)) / pooled_std

    return t_stat, p_value, cohens_d

def generate_figure_4_11():
    """Generate Figure 4.11: Cross-Method Comparison Overview"""
    # Load both datasets
    df_embedding, df_presence = load_both_datasets()

    # Combine datasets for analysis
    df_combined = pd.concat([df_embedding, df_presence], ignore_index=True)

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.11: Cross-Method Comparison Overview',
                 fontsize=16, fontweight='bold')

    # Define colors for the two methods
    method_colors = {
        'Embedding': '#2E86AB',
        'Presence': '#A23B72'
    }

    # Subplot 1 (Left): F1 Score Comparison (Boxplot with statistical annotation)
    ax1 = axes[0]

    # Create boxplot for F1 scores
    f1_data = [df_embedding['f1'].values, df_presence['f1'].values]
    bp = ax1.boxplot(f1_data, labels=['Embedding-based', 'Presence-based'], patch_artist=True)

    # Color the boxes
    colors = [method_colors['Embedding'], method_colors['Presence']]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax1.set_ylabel('F1 Score')
    ax1.set_title('F1 Score Comparison')
    ax1.grid(True, alpha=0.3)

    # Add statistical annotation
    t_stat, p_value, cohens_d = perform_cross_method_statistical_test(df_embedding, df_presence, 'f1')

    # Determine significance level
    if p_value < 0.001:
        significance = "***"
    elif p_value < 0.01:
        significance = "**"
    elif p_value < 0.05:
        significance = "*"
    else:
        significance = "ns"

    # Add statistical annotation to plot - ensure proper spacing
    data_max = max(df_combined['f1'])
    y_max = data_max * 1.08  # Reduce multiplier to fit within plot
    y_limit = data_max * 1.2  # Set axis limit higher to accommodate text
    ax1.set_ylim(top=y_limit)

    ax1.plot([1, 2], [y_max, y_max], 'k-', linewidth=1)
    ax1.text(1.5, y_max + 0.008, f't={t_stat:.2f}, p={p_value:.3f} {significance}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Add mean values as text
    embedding_mean = df_embedding['f1'].mean()
    presence_mean = df_presence['f1'].mean()
    ax1.text(1, embedding_mean + 0.02, f'μ={embedding_mean:.4f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax1.text(2, presence_mean + 0.02, f'μ={presence_mean:.4f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Subplot 2 (Right): Mean Performance Comparison (Grouped Bar Chart)
    ax2 = axes[1]

    # Select key metrics for comparison
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    metric_labels = ['F1', 'Precision', 'Recall', 'ARI', 'NMI', 'Silhouette']

    # Calculate means for each method
    embedding_means = [df_embedding[m].mean() for m in metrics]
    presence_means = [df_presence[m].mean() for m in metrics]

    # Create grouped bar chart
    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax2.bar(x - width/2, embedding_means, width, label='Embedding-based',
                    color=method_colors['Embedding'], alpha=0.8)
    bars2 = ax2.bar(x + width/2, presence_means, width, label='Presence-based',
                    color=method_colors['Presence'], alpha=0.8)

    ax2.set_ylabel('Score')
    ax2.set_title('Mean Performance Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_labels, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Add value labels on bars
    for bars, means in [(bars1, embedding_means), (bars2, presence_means)]:
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_11_cross_comparison_overview.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.11 Statistics ===")
    print("Cross-Method Comparison Overview Analysis")

    # Basic descriptive statistics
    print(f"\nDescriptive Statistics Comparison:")
    print(f"{'Metric':>12} {'Embedding Mean':>15} {'Embedding Std':>14} {'Presence Mean':>14} {'Presence Std':>13} {'Difference':>12}")
    print("-" * 95)

    metric_comparisons = []
    for metric in metrics:
        emb_mean = df_embedding[metric].mean()
        emb_std = df_embedding[metric].std()
        pres_mean = df_presence[metric].mean()
        pres_std = df_presence[metric].std()
        difference = emb_mean - pres_mean

        metric_comparisons.append({
            'metric': metric,
            'embedding_mean': emb_mean,
            'embedding_std': emb_std,
            'presence_mean': pres_mean,
            'presence_std': pres_std,
            'difference': difference
        })

        print(f"{metric.upper():>12} {emb_mean:>15.4f} {emb_std:>14.4f} {pres_mean:>14.4f} {pres_std:>13.4f} {difference:>12.4f}")

    # Statistical significance tests for all metrics
    print(f"\nStatistical Significance Tests:")
    print(f"{'Metric':>12} {'t-statistic':>12} {'p-value':>10} {'Cohens d':>10} {'Significant':>12} {'Winner':>10}")
    print("-" * 80)

    statistical_results = []
    for metric in metrics:
        t_stat, p_value, cohens_d = perform_cross_method_statistical_test(df_embedding, df_presence, metric)
        significant = "Yes" if p_value < 0.05 else "No"

        # Determine winner
        emb_mean = df_embedding[metric].mean()
        pres_mean = df_presence[metric].mean()
        winner = "Embedding" if emb_mean > pres_mean else "Presence" if pres_mean > emb_mean else "Tie"

        statistical_results.append({
            'metric': metric,
            't_stat': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant': significant,
            'winner': winner
        })

        print(f"{metric.upper():>12} {t_stat:>12.3f} {p_value:>10.3f} {cohens_d:>10.3f} {significant:>12} {winner:>10}")

    # Effect size interpretation
    print(f"\nEffect Size Interpretation (Cohen's d):")
    print(f"{'Metric':>12} {'Effect Size':>12} {'Magnitude':>12}")
    print("-" * 40)

    for result in statistical_results:
        d = abs(result['cohens_d'])
        if d >= 0.8:
            magnitude = "Large"
        elif d >= 0.5:
            magnitude = "Medium"
        elif d >= 0.2:
            magnitude = "Small"
        else:
            magnitude = "Negligible"

        print(f"{result['metric'].upper():>12} {result['cohens_d']:>12.3f} {magnitude:>12}")

    # Overall method comparison
    print(f"\nOverall Method Comparison:")
    embedding_wins = sum(1 for r in statistical_results if r['winner'] == 'Embedding')
    presence_wins = sum(1 for r in statistical_results if r['winner'] == 'Presence')
    significant_differences = sum(1 for r in statistical_results if r['significant'] == 'Yes')

    print(f"Embedding-based wins: {embedding_wins}/{len(metrics)} metrics")
    print(f"Presence-based wins: {presence_wins}/{len(metrics)} metrics")
    print(f"Statistically significant differences: {significant_differences}/{len(metrics)} metrics")
    print(f"Overall significance rate: {significant_differences/len(metrics)*100:.1f}%")

    # Performance range analysis
    print(f"\nPerformance Range Analysis:")
    for method_name, df in [("Embedding-based", df_embedding), ("Presence-based", df_presence)]:
        print(f"\n{method_name}:")
        for metric in ['f1', 'precision', 'recall']:
            values = df[metric].values
            print(f"  {metric.upper()}: Range = {values.max() - values.min():.4f}, CV = {values.std()/values.mean():.4f}")

    # Dataset characteristics
    print(f"\nDataset Characteristics:")
    print(f"Embedding-based models: {len(df_embedding)} models")
    print(f"Presence-based models: {len(df_presence)} models")
    print(f"Total models compared: {len(df_combined)} models")

    # Best performing models from each method
    print(f"\nBest Performing Models:")
    best_embedding = df_embedding.loc[df_embedding['f1'].idxmax()]
    best_presence = df_presence.loc[df_presence['f1'].idxmax()]

    print(f"Best Embedding model: {best_embedding['algorithm']} (F1: {best_embedding['f1']:.4f})")
    print(f"Best Presence model: {best_presence['algorithm']} (F1: {best_presence['f1']:.4f})")

    # Key insights
    print("\nKey Insights:")
    print("• Both methods show comparable F1 performance levels")
    print("• Embedding-based models demonstrate superior external validation (ARI, NMI)")
    print("• Presence-based models excel in precision and internal validation")
    print("• Statistical significance varies by metric, indicating method-specific strengths")
    print("• Effect sizes reveal practical significance beyond statistical significance")
    print("• Method selection should consider specific evaluation priorities")
    print("• Cross-method comparison reveals complementary strengths and weaknesses")

if __name__ == "__main__":
    generate_figure_4_11()
