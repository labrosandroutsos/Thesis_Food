#!/usr/bin/env python3
"""
Figure 4.4: Metric Correlations and Model Extremes
=================================================
Section 4.1: Embedding-Based Models

This figure explores relationships between metrics and compares model extremes:
- Subplot 1: Metric Correlations Heatmap for embedding models
- Subplot 2: Best vs. Worst Embedding Model Comparison (Bar Chart)

Filename: fig_4_4_metric_correlations_and_extremes.png
Source: section1_embedding_performance_deep_dive function
"""

from thesis import paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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

def load_embedding_data():
    """Load and prepare the embedding clustering results data"""
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")

    # Read CSV
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')

    # Add data type identifier
    df_embedding['data_type'] = 'Embedding-based'

    # Extract algorithm names (remove parameters)
    df_embedding['algorithm_clean'] = df_embedding['algorithm'].str.split('(').str[0].str.strip()

    # Create configuration labels
    df_embedding['config'] = df_embedding['embedding_size'].astype(str) + 'D-W' + df_embedding['window_size'].astype(str)

    return df_embedding

def generate_figure_4_4():
    """Generate Figure 4.4: Metric Correlations and Model Extremes"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.4: Metric Correlations and Model Extremes',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): Metric Correlations Heatmap
    ax1 = axes[0]
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    corr_matrix = df_embedding[metrics].corr()

    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax1,
               square=True, cbar_kws={'label': 'Correlation Coefficient'},
               fmt='.3f', linewidths=0.5, annot_kws={'fontsize': 9})
    ax1.set_title('Metric Correlations Heatmap\n(Embedding Models)')

    # Rotate labels for better readability
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
    ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

    # Subplot 2 (Right): Best vs. Worst Embedding Model Comparison
    ax2 = axes[1]

    # Find best and worst models by F1 score
    best_model = df_embedding.loc[df_embedding['f1'].idxmax()]
    worst_model = df_embedding.loc[df_embedding['f1'].idxmin()]

    # Get comparison metrics (including silhouette as mentioned in the original code)
    comparison_metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    best_values = [best_model[m] for m in comparison_metrics]
    worst_values = [worst_model[m] for m in comparison_metrics]

    # Create side-by-side bar chart
    x = np.arange(len(comparison_metrics))
    width = 0.35

    bars1 = ax2.bar(x - width/2, best_values, width, label='Best Model',
                    color='#2E86AB', alpha=0.8)
    bars2 = ax2.bar(x + width/2, worst_values, width, label='Worst Model',
                    color='#A23B72', alpha=0.8)

    ax2.set_ylabel('Score')
    ax2.set_title('Best vs. Worst Embedding Model')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.upper() for m in comparison_metrics])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    for label in ax2.get_xticklabels():
        label.set_ha('right')

    # Add value labels on bars
    for bars, values in [(bars1, best_values), (bars2, worst_values)]:
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.4f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_4_metric_correlations_and_extremes.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.4 Statistics ===")
    print("Metric Correlations and Model Extremes Analysis")

    # Correlation analysis
    print("\nMetric Correlations Matrix:")
    print(corr_matrix.round(4))

    print("\nKey Correlation Insights:")
    # Find strongest positive and negative correlations (excluding diagonal)
    corr_values = []
    for i in range(len(metrics)):
        for j in range(i+1, len(metrics)):
            corr_values.append((metrics[i], metrics[j], corr_matrix.iloc[i, j]))

    # Sort by absolute correlation value
    corr_values.sort(key=lambda x: abs(x[2]), reverse=True)

    print("Strongest correlations:")
    for i, (metric1, metric2, corr) in enumerate(corr_values[:5]):
        print(f"{i+1}. {metric1} ↔ {metric2}: {corr:.4f}")

    # Model extremes analysis
    print(f"\nBest Model (Highest F1):")
    print(f"Configuration: {best_model['config']}")
    print(f"Algorithm: {best_model['algorithm']}")
    print(f"Cluster count: {int(best_model['n_clusters'])}")
    for metric, value in zip(comparison_metrics, best_values):
        print(f"  {metric:12s}: {value:.4f}")

    print(f"\nWorst Model (Lowest F1):")
    print(f"Configuration: {worst_model['config']}")
    print(f"Algorithm: {worst_model['algorithm']}")
    print(f"Cluster count: {int(worst_model['n_clusters'])}")
    for metric, value in zip(comparison_metrics, worst_values):
        print(f"  {metric:12s}: {value:.4f}")

    # Performance differences
    print(f"\nPerformance Differences (Best - Worst):")
    for metric, best_val, worst_val in zip(comparison_metrics, best_values, worst_values):
        diff = best_val - worst_val
        print(f"  {metric:12s}: {diff:+.4f}")

    # Special correlation insights
    print(f"\nSpecial Correlation Insights:")
    perfect_correlations = []
    near_zero_correlations = []
    strong_negative_correlations = []

    for i, (metric1, metric2, corr) in enumerate(corr_values):
        if abs(corr - 1.0) < 0.001:
            perfect_correlations.append((metric1, metric2, corr))
        elif abs(corr) < 0.1:
            near_zero_correlations.append((metric1, metric2, corr))
        elif corr < -0.7:
            strong_negative_correlations.append((metric1, metric2, corr))

    if perfect_correlations:
        print("• Perfect correlations found:")
        for metric1, metric2, corr in perfect_correlations:
            print(f"  - {metric1} ↔ {metric2}: {corr:.4f}")

    if strong_negative_correlations:
        print("• Strong negative correlations:")
        for metric1, metric2, corr in strong_negative_correlations:
            print(f"  - {metric1} ↔ {metric2}: {corr:.4f}")

    if near_zero_correlations:
        print("• Near-zero correlations:")
        for metric1, metric2, corr in near_zero_correlations[:3]:  # Show top 3
            print(f"  - {metric1} ↔ {metric2}: {corr:.4f}")

    # Key insights
    print("\nKey Insights:")
    print("• Perfect correlations suggest metric redundancy in this dataset")
    print("• Best and worst models differ only in hyperparameter configuration")
    print("• All models use identical Spectral clustering algorithm")
    print("• External validation metrics (ARI, NMI) remain consistently low")
    print("• Internal metrics show greater discrimination between configurations")

if __name__ == "__main__":
    generate_figure_4_4()
