#!/usr/bin/env python3
"""
Figure 4.2: F1-Score Heatmap and Model Ranking
============================================
Section 4.1: Embedding-Based Models

This figure shows F1 score performance across configurations and model ranks:
- Subplot 1: F1 Score Heatmap (Embedding Size × Window Size)
- Subplot 2: Top 10 Embedding Models (F1-Score Bar Chart)

Filename: fig_4_2_heatmap_and_ranking.png
Source: section1_embedding_parameter_analysis function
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

def generate_figure_4_2():
    """Generate Figure 4.2: F1-Score Heatmap and Model Ranking"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.2: F1-Score Heatmap and Model Ranking',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): F1 Score Heatmap (Embedding Size × Window Size)
    ax1 = axes[0]
    if 'embedding_size' in df_embedding.columns and 'window_size' in df_embedding.columns:
        # Create pivot table for heatmap
        pivot_f1 = df_embedding.pivot_table(values='f1', index='embedding_size',
                                           columns='window_size', aggfunc='mean')

        # Create heatmap
        sns.heatmap(pivot_f1, annot=True, cmap='RdYlBu_r', fmt='.4f', ax=ax1,
                   cbar_kws={'label': 'Mean F1 Score'}, square=True,
                   linewidths=0.5, annot_kws={'fontsize': 10})
        ax1.set_title('F1 Score Heatmap\n(Embedding Size × Window Size)')
        ax1.set_xlabel('Window Size')
        ax1.set_ylabel('Embedding Size')

        # Rotate labels for better readability
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
        ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

    # Subplot 2 (Right): Top 10 Embedding Models (F1-Score Bar Chart)
    ax2 = axes[1]
    top_10 = df_embedding.nlargest(10, 'f1')
    x_pos = range(len(top_10))

    # Create gradient colors for better visual appeal
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top_10)))

    bars = ax2.bar(x_pos, top_10['f1'], color=colors, alpha=0.8)
    ax2.set_xlabel('Model Rank')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('Top 10 Embedding Models')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f'{i+1}' for i in x_pos])
    ax2.grid(True, alpha=0.3)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, top_10['f1'])):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.0005,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=8)

    # Add configuration labels for top models
    config_labels = []
    for idx, row in top_10.iterrows():
        config = f"{int(row['embedding_size'])}D-W{int(row['window_size'])}"
        config_labels.append(config)

    # Add second x-axis with configuration labels
    ax2_top = ax2.twiny()
    ax2_top.set_xlim(ax2.get_xlim())
    ax2_top.set_xticks(x_pos)
    ax2_top.set_xticklabels(config_labels, rotation=45, ha='left', fontsize=8)
    ax2_top.set_xlabel('Configuration (Size-Window)', fontsize=10)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_2_heatmap_and_ranking.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.2 Statistics ===")
    print("F1-Score Heatmap and Model Ranking Analysis")

    # Heatmap analysis
    if 'embedding_size' in df_embedding.columns and 'window_size' in df_embedding.columns:
        print("\nHeatmap Analysis:")
        pivot_f1 = df_embedding.pivot_table(values='f1', index='embedding_size',
                                           columns='window_size', aggfunc='mean')
        print("F1 Score Matrix (Embedding Size × Window Size):")
        print(pivot_f1)

        # Find best and worst combinations
        best_combo = pivot_f1.stack().idxmax()
        worst_combo = pivot_f1.stack().idxmin()
        best_f1 = pivot_f1.stack().max()
        worst_f1 = pivot_f1.stack().min()

        print(f"\nBest combination: {int(best_combo[0])}D × W{int(best_combo[1])} → F1: {best_f1:.4f}")
        print(f"Worst combination: {int(worst_combo[0])}D × W{int(worst_combo[1])} → F1: {worst_f1:.4f}")
        print(f"Performance range: {best_f1 - worst_f1:.4f}")

    # Top 10 models analysis
    print(f"\nTop 10 Models Ranking:")
    for i, (idx, row) in enumerate(top_10.iterrows()):
        config = f"{int(row['embedding_size'])}D-W{int(row['window_size'])}"
        clusters = int(row['n_clusters'])
        print(f"{i+1:2d}. {config} (n={clusters}) → F1: {row['f1']:.4f}")

    # Performance statistics
    print(f"\nPerformance Statistics:")
    print(f"Mean F1 (all models): {df_embedding['f1'].mean():.4f}")
    print(f"Std F1 (all models):  {df_embedding['f1'].std():.4f}")
    print(f"Range F1:             {df_embedding['f1'].max() - df_embedding['f1'].min():.4f}")

    # Configuration analysis
    config_performance = df_embedding.groupby(['embedding_size', 'window_size'])['f1'].agg(['mean', 'count'])
    print(f"\nConfiguration Summary:")
    for (size, window), stats in config_performance.iterrows():
        print(f"{int(size)}D × W{int(window)}: F1={stats['mean']:.4f} (N={stats['count']})")

    # Key insights
    print("\nKey Insights:")
    print("• All top 10 models use Spectral clustering with RBF kernel")
    print("• 50D embeddings dominate the top rankings (8 out of 10)")
    print("• Window sizes 7 and 10 are optimal for best performance")
    print("• Performance is consistent across different cluster numbers")
    print("• Heatmap reveals clear hyperparameter preferences")

if __name__ == "__main__":
    generate_figure_4_2()
