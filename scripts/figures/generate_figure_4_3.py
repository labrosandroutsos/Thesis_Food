#!/usr/bin/env python3
"""
Figure 4.3: Influence of Word2Vec Hyperparameters
===============================================
Section 4.1: Clustering Performance of Embedding-Based Models

This figure shows the impact of key hyperparameters on model performance with:
- Subplot 1 (Left): F1 Performance by Embedding Size (boxplot)
- Subplot 2 (Right): F1 Performance by Window Size (boxplot)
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

def generate_figure_4_3():
    """Generate Figure 4.3: Influence of Word2Vec Hyperparameters"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Figure 4.3: Influence of Word2Vec Hyperparameters',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): F1 Performance by Embedding Size
    ax1 = axes[0]
    if 'embedding_size' in df_embedding.columns:
        sizes = sorted(df_embedding['embedding_size'].unique())
        f1_by_size = [df_embedding[df_embedding['embedding_size'] == size]['f1'].values
                      for size in sizes]

        bp1 = ax1.boxplot(f1_by_size, labels=sizes, patch_artist=True)

        # Color the boxes
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        for patch, color in zip(bp1['boxes'], colors[:len(bp1['boxes'])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax1.set_xlabel('Embedding Size')
        ax1.set_ylabel('F1 Score')
        ax1.set_title('F1 Performance by Embedding Size')
        ax1.grid(True, alpha=0.3)

        # Add statistical annotations
        for i, size in enumerate(sizes):
            size_data = df_embedding[df_embedding['embedding_size'] == size]['f1']
            mean_val = size_data.mean()
            ax1.text(i+1, mean_val + 0.001, f'{mean_val:.4f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Subplot 2 (Right): F1 Performance by Window Size
    ax2 = axes[1]
    if 'window_size' in df_embedding.columns:
        windows = sorted(df_embedding['window_size'].unique())
        f1_by_window = [df_embedding[df_embedding['window_size'] == w]['f1'].values
                        for w in windows]

        bp2 = ax2.boxplot(f1_by_window, labels=windows, patch_artist=True)

        # Color the boxes
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8A9B0F']
        for patch, color in zip(bp2['boxes'], colors[:len(bp2['boxes'])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax2.set_xlabel('Window Size')
        ax2.set_ylabel('F1 Score')
        ax2.set_title('F1 Performance by Window Size')
        ax2.grid(True, alpha=0.3)

        # Add statistical annotations
        for i, window in enumerate(windows):
            window_data = df_embedding[df_embedding['window_size'] == window]['f1']
            mean_val = window_data.mean()
            ax2.text(i+1, mean_val + 0.001, f'{mean_val:.4f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=9)

    plt.tight_layout()
    plt.savefig(paths.write("figures/Figure_4_3_Influence_of_Word2Vec_Hyperparameters.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.3 Statistics ===")

    if 'embedding_size' in df_embedding.columns:
        print("\nF1 Performance by Embedding Size:")
        for size in sorted(df_embedding['embedding_size'].unique()):
            size_data = df_embedding[df_embedding['embedding_size'] == size]['f1']
            print(f"Size {size:3d}: Mean={size_data.mean():.4f}, Std={size_data.std():.4f}, "
                  f"Min={size_data.min():.4f}, Max={size_data.max():.4f}, N={len(size_data)}")

    if 'window_size' in df_embedding.columns:
        print("\nF1 Performance by Window Size:")
        for window in sorted(df_embedding['window_size'].unique()):
            window_data = df_embedding[df_embedding['window_size'] == window]['f1']
            print(f"Window {window:2d}: Mean={window_data.mean():.4f}, Std={window_data.std():.4f}, "
                  f"Min={window_data.min():.4f}, Max={window_data.max():.4f}, N={len(window_data)}")

    # Statistical analysis
    if 'embedding_size' in df_embedding.columns and 'window_size' in df_embedding.columns:
        print("\nBest Performing Combinations:")
        best_configs = df_embedding.nlargest(5, 'f1')[['embedding_size', 'window_size', 'f1', 'n_clusters']]
        for i, (idx, row) in enumerate(best_configs.iterrows()):
            print(f"{i+1}. Size:{row['embedding_size']:3d}, Window:{row['window_size']:2d}, "
                  f"Clusters:{row['n_clusters']:2d} → F1: {row['f1']:.4f}")

        print("\nWorst Performing Combinations:")
        worst_configs = df_embedding.nsmallest(5, 'f1')[['embedding_size', 'window_size', 'f1', 'n_clusters']]
        for i, (idx, row) in enumerate(worst_configs.iterrows()):
            print(f"{i+1}. Size:{row['embedding_size']:3d}, Window:{row['window_size']:2d}, "
                  f"Clusters:{row['n_clusters']:2d} → F1: {row['f1']:.4f}")

    # Hyperparameter analysis
    print("\nHyperparameter Impact Analysis:")
    if 'embedding_size' in df_embedding.columns:
        size_range = df_embedding.groupby('embedding_size')['f1'].mean()
        print(f"Embedding Size Impact: {size_range.max() - size_range.min():.4f} "
              f"(Range: {size_range.min():.4f} to {size_range.max():.4f})")

    if 'window_size' in df_embedding.columns:
        window_range = df_embedding.groupby('window_size')['f1'].mean()
        print(f"Window Size Impact: {window_range.max() - window_range.min():.4f} "
              f"(Range: {window_range.min():.4f} to {window_range.max():.4f})")

if __name__ == "__main__":
    generate_figure_4_3()
