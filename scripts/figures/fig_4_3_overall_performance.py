#!/usr/bin/env python3
"""
Figure 4.3: Overall Performance
==============================
Section 4.1: Embedding-Based Models

This figure provides a high-level overview of performance:
- Subplot 1: Mean Performance Across All Metrics (Bar Chart)
- Subplot 2: F1 Distribution by Configuration (Boxplot)

Filename: fig_4_3_overall_performance.png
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

def generate_figure_4_3():
    """Generate Figure 4.3: Overall Performance"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.3: Overall Performance',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): Mean Performance Across All Metrics (Bar Chart)
    ax1 = axes[0]
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    metric_means = [df_embedding[m].mean() for m in metrics]
    metric_stds = [df_embedding[m].std() for m in metrics]

    # Create color palette for metrics
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8A9B0F', '#6A994E']

    bars = ax1.bar(metrics, metric_means, yerr=metric_stds, capsize=5,
                   color=colors, alpha=0.8)
    ax1.set_ylabel('Score')
    ax1.set_title('Mean Performance Across All Metrics')
    ax1.tick_params(axis='x', rotation=45)
    for label in ax1.get_xticklabels():
        label.set_ha('right')
    ax1.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, mean, std in zip(bars, metric_means, metric_stds):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                f'{mean:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Subplot 2 (Right): F1 Distribution by Configuration (Boxplot)
    ax2 = axes[1]

    # Get unique configurations and prepare data
    configs = sorted(df_embedding['config'].unique())
    f1_by_config = [df_embedding[df_embedding['config'] == config]['f1'].values
                    for config in configs]

    # Create boxplot
    bp = ax2.boxplot(f1_by_config, labels=configs, patch_artist=True)

    # Color the boxes with distinct colors
    config_colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8A9B0F']
    for patch, color in zip(bp['boxes'], config_colors[:len(bp['boxes'])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.set_xlabel('Configuration')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('F1 Distribution by Configuration')
    ax2.tick_params(axis='x', rotation=45)
    for label in ax2.get_xticklabels():
        label.set_ha('right')
    ax2.grid(True, alpha=0.3)

    # Add mean value annotations
    for i, config in enumerate(configs):
        config_data = df_embedding[df_embedding['config'] == config]['f1']
        mean_val = config_data.mean()
        ax2.text(i+1, mean_val + 0.002, f'{mean_val:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=9)

        # Add sample size annotation
        n_samples = len(config_data)
        ax2.text(i+1, mean_val - 0.004, f'n={n_samples}',
                ha='center', va='top', fontsize=8, style='italic')

    # Set consistent y-axis limits for better comparison
    y_min = df_embedding['f1'].min() - 0.01
    y_max = df_embedding['f1'].max() + 0.01
    ax2.set_ylim(y_min, y_max)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_3_overall_performance.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.3 Statistics ===")
    print("Overall Performance Analysis")

    # Metrics analysis
    print("\nMean Performance Across All Metrics:")
    for metric, mean, std in zip(metrics, metric_means, metric_stds):
        print(f"{metric:12s}: {mean:.4f} (±{std:.4f})")

    # Configuration analysis
    print(f"\nF1 Distribution by Configuration:")
    config_stats = []
    for config in configs:
        config_data = df_embedding[df_embedding['config'] == config]['f1']
        stats = {
            'config': config,
            'mean': config_data.mean(),
            'std': config_data.std(),
            'min': config_data.min(),
            'max': config_data.max(),
            'count': len(config_data)
        }
        config_stats.append(stats)
        print(f"{config:8s}: Mean={stats['mean']:.4f}, Std={stats['std']:.4f}, "
              f"Range=[{stats['min']:.4f}, {stats['max']:.4f}], N={stats['count']}")

    # Performance ranking by metric
    print(f"\nMetric Rankings (from highest to lowest):")
    metric_ranking = sorted(zip(metrics, metric_means), key=lambda x: x[1], reverse=True)
    for i, (metric, mean) in enumerate(metric_ranking):
        print(f"{i+1}. {metric:12s}: {mean:.4f}")

    # Configuration ranking
    print(f"\nConfiguration Rankings (by F1 score):")
    config_ranking = sorted(config_stats, key=lambda x: x['mean'], reverse=True)
    for i, stats in enumerate(config_ranking):
        print(f"{i+1}. {stats['config']:8s}: F1={stats['mean']:.4f} (N={stats['count']})")

    # Statistical insights
    print(f"\nStatistical Insights:")
    best_metric = max(zip(metrics, metric_means), key=lambda x: x[1])
    worst_metric = min(zip(metrics, metric_means), key=lambda x: x[1])
    print(f"• Highest performing metric: {best_metric[0]} ({best_metric[1]:.4f})")
    print(f"• Lowest performing metric: {worst_metric[0]} ({worst_metric[1]:.4f})")
    print(f"• Metric performance range: {best_metric[1] - worst_metric[1]:.4f}")

    best_config = max(config_stats, key=lambda x: x['mean'])
    worst_config = min(config_stats, key=lambda x: x['mean'])
    print(f"• Best configuration: {best_config['config']} (F1: {best_config['mean']:.4f})")
    print(f"• Worst configuration: {worst_config['config']} (F1: {worst_config['mean']:.4f})")
    print(f"• Configuration F1 range: {best_config['mean'] - worst_config['mean']:.4f}")

    # Key insights
    print("\nKey Insights:")
    print("• Silhouette score is the highest performing metric (internal clustering quality)")
    print("• ARI and NMI scores are extremely low (poor external validation)")
    print("• F1, Precision, and Recall show reasonable clustering performance")
    print("• 50D configurations (W7, W10) consistently outperform 100D configurations")
    print("• Zero variance within configurations suggests deterministic results")

if __name__ == "__main__":
    generate_figure_4_3()
