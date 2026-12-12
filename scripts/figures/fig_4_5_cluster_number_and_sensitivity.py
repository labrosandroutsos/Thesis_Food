#!/usr/bin/env python3
"""
Figure 4.5: Influence of Cluster Number and Parameter Sensitivity
===============================================================
Section 4.1: Embedding-Based Models

This figure analyzes the influence of cluster count and parameter sensitivity:
- Subplot 1: F1 vs Number of Clusters (Error Bar Plot)
- Subplot 2: Parameter Sensitivity Scatter Plot

Filename: fig_4_5_cluster_number_and_sensitivity.png
Source: section1_embedding_parameter_analysis and section1_embedding_performance_deep_dive functions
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

def generate_figure_4_5():
    """Generate Figure 4.5: Influence of Cluster Number and Parameter Sensitivity"""
    # Load data
    df_embedding = load_embedding_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.5: Influence of Cluster Number and Parameter Sensitivity',
                 fontsize=16, fontweight='bold')

    # Subplot 1 (Left): F1 vs Number of Clusters (Error Bar Plot)
    ax1 = axes[0]
    cluster_analysis = df_embedding.groupby('n_clusters')['f1'].agg(['mean', 'std', 'count']).reset_index()

    # Create error bar plot
    ax1.errorbar(cluster_analysis['n_clusters'], cluster_analysis['mean'],
                yerr=cluster_analysis['std'], marker='o', linewidth=2,
                markersize=8, capsize=5, color='#2E86AB', markerfacecolor='#2E86AB',
                markeredgecolor='white', markeredgewidth=2)
    ax1.set_xlabel('Number of Clusters')
    ax1.set_ylabel('Mean F1 Score')
    ax1.set_title('F1 vs Number of Clusters')
    ax1.grid(True, alpha=0.3)

    # Add value labels on points - position them within the plot area
    y_max = cluster_analysis['mean'].max() + cluster_analysis['std'].max()
    ax1.set_ylim(bottom=cluster_analysis['mean'].min() - 0.002,
                 top=y_max + 0.008)  # Add extra space at top

    for i, row in cluster_analysis.iterrows():
        ax1.text(row['n_clusters'], row['mean'] + row['std'] + 0.003,
                f'{row["mean"]:.4f}\n(n={int(row["count"])})',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Set x-axis to show all cluster numbers
    ax1.set_xticks(cluster_analysis['n_clusters'])

    # Subplot 2 (Right): Parameter Sensitivity Scatter Plot
    ax2 = axes[1]
    if 'embedding_size' in df_embedding.columns and 'window_size' in df_embedding.columns:
        # Calculate coefficient of variation for each parameter combination
        param_sensitivity = df_embedding.groupby(['embedding_size', 'window_size'])['f1'].agg(['mean', 'std']).reset_index()

        # Handle division by zero for coefficient of variation
        param_sensitivity['cv'] = param_sensitivity['std'] / param_sensitivity['mean']
        param_sensitivity['cv'] = param_sensitivity['cv'].fillna(0)  # Replace NaN with 0

        # Create scatter plot
        scatter = ax2.scatter(param_sensitivity['embedding_size'], param_sensitivity['window_size'],
                             c=param_sensitivity['cv'], s=param_sensitivity['mean']*1000,
                             cmap='RdYlBu_r', alpha=0.7, edgecolors='black', linewidth=1)

        ax2.set_xlabel('Embedding Size')
        ax2.set_ylabel('Window Size')
        ax2.set_title('Parameter Sensitivity\n(Color=CV, Size=Mean F1)')

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax2, label='Coefficient of Variation')

        # Add annotations for each point
        for i, row in param_sensitivity.iterrows():
            ax2.text(row['embedding_size'], row['window_size'] + 0.3,
                    f'{row["mean"]:.4f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

        # Set axis limits and ticks
        ax2.set_xlim(40, 110)
        ax2.set_ylim(1, 11)
        ax2.set_xticks(param_sensitivity['embedding_size'].unique())
        ax2.set_yticks(param_sensitivity['window_size'].unique())
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_5_cluster_number_and_sensitivity.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.5 Statistics ===")
    print("Influence of Cluster Number and Parameter Sensitivity Analysis")

    # Cluster number analysis
    print(f"\nF1 vs Number of Clusters Analysis:")
    print(f"{'Clusters':>8} {'Mean F1':>8} {'Std F1':>8} {'Count':>6} {'CV':>8}")
    print("-" * 45)
    for i, row in cluster_analysis.iterrows():
        cv = (row['std'] / row['mean']) if row['mean'] != 0 else 0
        print(f"{int(row['n_clusters']):>8} {row['mean']:>8.4f} {row['std']:>8.4f} "
              f"{int(row['count']):>6} {cv:>8.4f}")

    # Statistical tests for cluster number effect
    print(f"\nCluster Number Effect Analysis:")
    f1_range = cluster_analysis['mean'].max() - cluster_analysis['mean'].min()
    print(f"F1 performance range across cluster numbers: {f1_range:.6f}")
    best_cluster_count = cluster_analysis.loc[cluster_analysis['mean'].idxmax(), 'n_clusters']
    worst_cluster_count = cluster_analysis.loc[cluster_analysis['mean'].idxmin(), 'n_clusters']
    print(f"Best cluster count: {int(best_cluster_count)} (F1: {cluster_analysis['mean'].max():.4f})")
    print(f"Worst cluster count: {int(worst_cluster_count)} (F1: {cluster_analysis['mean'].min():.4f})")

    # Parameter sensitivity analysis
    if 'embedding_size' in df_embedding.columns and 'window_size' in df_embedding.columns:
        print(f"\nParameter Sensitivity Analysis:")
        print(f"{'Config':>10} {'Mean F1':>8} {'Std F1':>8} {'CV':>8} {'Sensitivity':>12}")
        print("-" * 55)

        for i, row in param_sensitivity.iterrows():
            config = f"{int(row['embedding_size'])}D-W{int(row['window_size'])}"
            sensitivity = "High" if row['cv'] > 0.01 else "Low"
            print(f"{config:>10} {row['mean']:>8.4f} {row['std']:>8.4f} "
                  f"{row['cv']:>8.4f} {sensitivity:>12}")

        # Overall sensitivity insights
        avg_cv = param_sensitivity['cv'].mean()
        max_cv = param_sensitivity['cv'].max()
        min_cv = param_sensitivity['cv'].min()

        print(f"\nSensitivity Summary:")
        print(f"Average CV across configurations: {avg_cv:.6f}")
        print(f"Maximum CV: {max_cv:.6f}")
        print(f"Minimum CV: {min_cv:.6f}")
        print(f"CV range: {max_cv - min_cv:.6f}")

        # Most and least sensitive configurations
        most_sensitive = param_sensitivity.loc[param_sensitivity['cv'].idxmax()]
        least_sensitive = param_sensitivity.loc[param_sensitivity['cv'].idxmin()]

        print(f"\nMost sensitive configuration: {int(most_sensitive['embedding_size'])}D-W{int(most_sensitive['window_size'])} (CV: {most_sensitive['cv']:.6f})")
        print(f"Least sensitive configuration: {int(least_sensitive['embedding_size'])}D-W{int(least_sensitive['window_size'])} (CV: {least_sensitive['cv']:.6f})")

    # Key insights
    print("\nKey Insights:")
    print("• Cluster number has minimal impact on F1 performance")
    print("• All coefficient of variation values are extremely low (near zero)")
    print("• This suggests deterministic behavior rather than stochastic variation")
    print("• Parameter configurations show consistent performance across cluster numbers")
    print("• The lack of sensitivity may indicate overfitting or insufficient variance")
    print("• Results suggest robust optimization but potentially limited generalizability")

if __name__ == "__main__":
    generate_figure_4_5()
