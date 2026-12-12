#!/usr/bin/env python3
"""
Figure 4.1: Top Model Performance and Overall Metrics
====================================================
Section 4.1: Clustering Performance of Embedding-Based Models

This figure provides a high-level overview of the embedding models' success with:
- Subplot 1 (Left): Top 10 Embedding Models F1-scores bar chart
- Subplot 2 (Right): Mean Performance Across All Metrics bar chart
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

    return df_embedding

def generate_figure_4_1():
    """Generate Figure 4.1: Top Model Performance and Overall Metrics"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.1: Top Model Performance and Overall Metrics',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): Top 10 Embedding Models F1-scores
    ax1 = axes[0]
    top_10 = df_embedding.nlargest(10, 'f1')
    x_pos = range(len(top_10))
    bars = ax1.bar(x_pos, top_10['f1'], color='#2E86AB', alpha=0.8)
    ax1.set_xlabel('Model Rank')
    ax1.set_ylabel('F1 Score')
    ax1.set_title('Top 10 Embedding Models')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f'{i+1}' for i in x_pos])
    ax1.grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, top_10['f1'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.0005,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=8)

    # Subplot 2 (Right): Mean Performance Across All Metrics
    ax2 = axes[1]
    metrics = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    metric_means = [df_embedding[m].mean() for m in metrics]
    metric_stds = [df_embedding[m].std() for m in metrics]

    bars2 = ax2.bar(metrics, metric_means, yerr=metric_stds, capsize=5,
                   color='#2E86AB', alpha=0.8)
    ax2.set_ylabel('Score')
    ax2.set_title('Mean Performance Across All Metrics')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, mean in zip(bars2, metric_means):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{mean:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(paths.write("figures/Figure_4_1_Top_Model_Performance_and_Overall_Metrics.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

    # Print some statistics for reference
    print("\n=== Figure 4.1 Statistics ===")
    print(f"Total number of embedding models: {len(df_embedding)}")
    print(f"Best F1 score: {df_embedding['f1'].max():.4f}")
    print(f"Mean F1 score: {df_embedding['f1'].mean():.4f}")
    print(f"Standard deviation F1: {df_embedding['f1'].std():.4f}")

    print("\nTop 10 Models:")
    for i, (idx, row) in enumerate(top_10.iterrows()):
        print(f"{i+1:2d}. {row['algorithm']} (Size:{row['embedding_size']}, Window:{row['window_size']}) - F1: {row['f1']:.4f}")

    print(f"\nMetric Means:")
    for metric, mean in zip(metrics, metric_means):
        print(f"{metric:12s}: {mean:.4f}")

if __name__ == "__main__":
    generate_figure_4_1()
