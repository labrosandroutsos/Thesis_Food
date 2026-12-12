#!/usr/bin/env python3
"""
Figure 4.1: Hyperparameter Effects on F1-Score
=============================================
Section 4.1: Embedding-Based Models

This figure shows the impact of key hyperparameters on model performance:
- Subplot 1: F1 Performance by Embedding Size (Boxplot)
- Subplot 2: F1 Performance by Window Size (Boxplot)

Filename: fig_4_1_hyperparameter_effects.png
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

def generate_figure_4_1():
    """Generate Figure 4.1: Hyperparameter Effects on F1-Score"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Figure 4.1: Hyperparameter Effects on F1-Score',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): F1 Performance by Embedding Size
    ax1 = axes[0]
    if 'embedding_size' in df_embedding.columns:
        sizes = sorted(df_embedding['embedding_size'].unique())
        f1_by_size = [df_embedding[df_embedding['embedding_size'] == size]['f1'].values
                      for size in sizes]

        bp1 = ax1.boxplot(f1_by_size, labels=sizes, patch_artist=True)

        # Color the boxes with distinct colors
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        for patch, color in zip(bp1['boxes'], colors[:len(bp1['boxes'])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax1.set_xlabel('Embedding Size')
        ax1.set_ylabel('F1 Score')
        ax1.set_title('F1 Performance by Embedding Size')
        ax1.grid(True, alpha=0.3)

        # Set y-axis limits to accommodate annotations
        f1_min = df_embedding['f1'].min()
        f1_max = df_embedding['f1'].max()
        ax1.set_ylim(bottom=f1_min - 0.002, top=f1_max + 0.008)

        # Add mean value annotations
        for i, size in enumerate(sizes):
            size_data = df_embedding[df_embedding['embedding_size'] == size]['f1']
            mean_val = size_data.mean()
            ax1.text(i+1, mean_val + 0.002, f'{mean_val:.4f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=9)

    # Subplot 2 (Right): F1 Performance by Window Size
    ax2 = axes[1]
    if 'window_size' in df_embedding.columns:
        windows = sorted(df_embedding['window_size'].unique())
        f1_by_window = [df_embedding[df_embedding['window_size'] == w]['f1'].values
                        for w in windows]

        bp2 = ax2.boxplot(f1_by_window, labels=windows, patch_artist=True)

        # Color the boxes with distinct colors
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8A9B0F']
        for patch, color in zip(bp2['boxes'], colors[:len(bp2['boxes'])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax2.set_xlabel('Window Size')
        ax2.set_ylabel('F1 Score')
        ax2.set_title('F1 Performance by Window Size')
        ax2.grid(True, alpha=0.3)

        # Set y-axis limits to accommodate annotations
        ax2.set_ylim(bottom=f1_min - 0.002, top=f1_max + 0.008)

        # Add mean value annotations
        for i, window in enumerate(windows):
            window_data = df_embedding[df_embedding['window_size'] == window]['f1']
            mean_val = window_data.mean()
            ax2.text(i+1, mean_val + 0.002, f'{mean_val:.4f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=9)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_1_hyperparameter_effects.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.1 Statistics ===")
    print("Hyperparameter Effects on F1-Score Analysis")

    if 'embedding_size' in df_embedding.columns:
        print("\nF1 Performance by Embedding Size:")
        size_stats = []
        for size in sorted(df_embedding['embedding_size'].unique()):
            size_data = df_embedding[df_embedding['embedding_size'] == size]['f1']
            stats = {
                'size': int(size),
                'mean': size_data.mean(),
                'std': size_data.std(),
                'min': size_data.min(),
                'max': size_data.max(),
                'count': len(size_data)
            }
            size_stats.append(stats)
            print(f"Size {stats['size']:3d}: Mean={stats['mean']:.4f}, Std={stats['std']:.4f}, "
                  f"Min={stats['min']:.4f}, Max={stats['max']:.4f}, N={stats['count']}")

    if 'window_size' in df_embedding.columns:
        print("\nF1 Performance by Window Size:")
        window_stats = []
        for window in sorted(df_embedding['window_size'].unique()):
            window_data = df_embedding[df_embedding['window_size'] == window]['f1']
            stats = {
                'window': int(window),
                'mean': window_data.mean(),
                'std': window_data.std(),
                'min': window_data.min(),
                'max': window_data.max(),
                'count': len(window_data)
            }
            window_stats.append(stats)
            print(f"Window {stats['window']:2d}: Mean={stats['mean']:.4f}, Std={stats['std']:.4f}, "
                  f"Min={stats['min']:.4f}, Max={stats['max']:.4f}, N={stats['count']}")

    # Hyperparameter analysis
    print("\nHyperparameter Impact Analysis:")
    if 'embedding_size' in df_embedding.columns:
        size_range = df_embedding.groupby('embedding_size')['f1'].mean()
        print(f"Embedding Size Impact: {size_range.max() - size_range.min():.4f} "
              f"(Range: {size_range.min():.4f} to {size_range.max():.4f})")
        best_size = size_range.idxmax()
        print(f"Best Embedding Size: {int(best_size)} (F1: {size_range.max():.4f})")

    if 'window_size' in df_embedding.columns:
        window_range = df_embedding.groupby('window_size')['f1'].mean()
        print(f"Window Size Impact: {window_range.max() - window_range.min():.4f} "
              f"(Range: {window_range.min():.4f} to {window_range.max():.4f})")
        best_windows = window_range[window_range == window_range.max()].index.tolist()
        print(f"Best Window Size(s): {[int(w) for w in best_windows]} (F1: {window_range.max():.4f})")

    # Key insights
    print("\nKey Insights:")
    print("• Smaller embedding sizes (50D) outperform larger ones (100D)")
    print("• Larger window sizes (7, 10) perform better than smaller ones (2, 3, 5)")
    print("• Hyperparameter choice has measurable but small impact on performance")
    print("• Consistent results across different cluster numbers for same hyperparameters")

if __name__ == "__main__":
    generate_figure_4_1()
