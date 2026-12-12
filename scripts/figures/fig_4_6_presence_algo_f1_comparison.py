#!/usr/bin/env python3
"""
Figure 4.6: Presence-Based Algorithm F1 Performance Comparison
============================================================
Section 4.2: Presence-Based Models

This figure compares F1-score performance of different algorithms on presence-based data:
- Subplot 1: F1 Scores by Algorithm (Boxplot)
- Subplot 2: Best Performance by Algorithm (Bar Chart showing max F1)

Filename: fig_4_6_presence_algo_f1_comparison.png
Source: section2_figure1_algorithm_comparison function in uniform_thesis_plots.py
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

def generate_figure_4_6():
    """Generate Figure 4.6: Presence-Based Algorithm F1 Performance Comparison"""
    # Load data
    df_presence = load_presence_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.6: Presence-Based Algorithm F1 Performance Comparison',
                 fontsize=16, fontweight='bold')

    # Get unique algorithms
    algorithms = df_presence['algorithm_clean'].unique()

    # Define colors for different algorithm types
    algorithm_colors = {
        'Spectral': '#2E86AB',
        'Hierarchical': '#A23B72',
        'K-means++': '#F18F01'
    }

    # Subplot 1 (Left): F1 Scores by Algorithm (Boxplot)
    ax1 = axes[0]
    f1_by_algo = [df_presence[df_presence['algorithm_clean'] == algo]['f1'].values
                  for algo in algorithms]

    bp1 = ax1.boxplot(f1_by_algo, labels=algorithms, patch_artist=True)

    # Color the boxes based on algorithm type
    for patch, algo in zip(bp1['boxes'], algorithms):
        if 'Spectral' in algo:
            patch.set_facecolor(algorithm_colors['Spectral'])
        elif 'Hierarchical' in algo:
            patch.set_facecolor(algorithm_colors['Hierarchical'])
        elif 'K-means' in algo:
            patch.set_facecolor(algorithm_colors['K-means++'])
        else:
            patch.set_facecolor('#95A5A6')  # Default gray
        patch.set_alpha(0.7)

    ax1.set_ylabel('F1 Score')
    ax1.set_title('F1 Scores by Algorithm')
    ax1.tick_params(axis='x', rotation=45)
    for label in ax1.get_xticklabels():
        label.set_ha('right')
    ax1.grid(True, alpha=0.3)

    # Set y-axis limits to provide space for annotations
    f1_max = df_presence['f1'].max()
    ax1.set_ylim(bottom=df_presence['f1'].min() - 0.01, top=f1_max + 0.05)

    # Add statistical annotations
    for i, algo in enumerate(algorithms):
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]['f1']
        median_f1 = algo_data.median()
        ax1.text(i+1, median_f1 + 0.02, f'{median_f1:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Subplot 2 (Right): Best Performance by Algorithm (Bar Chart)
    ax2 = axes[1]
    max_f1_by_algo = df_presence.groupby('algorithm_clean')['f1'].max().sort_values(ascending=False)

    # Create bar chart
    bars = ax2.bar(range(len(max_f1_by_algo)), max_f1_by_algo.values,
                   color=[algorithm_colors.get('Spectral' if 'Spectral' in algo else
                                             'Hierarchical' if 'Hierarchical' in algo else
                                             'K-means++' if 'K-means' in algo else 'Other', '#95A5A6')
                          for algo in max_f1_by_algo.index],
                   alpha=0.8)

    ax2.set_ylabel('Maximum F1 Score')
    ax2.set_title('Best Performance by Algorithm')
    ax2.set_xticks(range(len(max_f1_by_algo)))
    ax2.set_xticklabels(max_f1_by_algo.index, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)

    # Set y-axis limits to provide space for annotations
    max_f1_value = max_f1_by_algo.max()
    ax2.set_ylim(bottom=0, top=max_f1_value + 0.05)

    # Add value labels on bars
    for i, (bar, f1) in enumerate(zip(bars, max_f1_by_algo.values)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{f1:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Add algorithm type legend
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.7, label=algo_type)
                      for algo_type, color in algorithm_colors.items()]
    ax2.legend(handles=legend_elements, loc='best')

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_6_presence_algo_f1_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.6 Statistics ===")
    print("Presence-Based Algorithm F1 Performance Comparison")

    # Algorithm performance summary
    print(f"\nAlgorithm Performance Summary:")
    print(f"{'Algorithm':>15} {'Count':>6} {'Mean F1':>8} {'Std F1':>8} {'Min F1':>8} {'Max F1':>8}")
    print("-" * 70)

    algo_stats = []
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]['f1']
        stats = {
            'algorithm': algo,
            'count': len(algo_data),
            'mean': algo_data.mean(),
            'std': algo_data.std(),
            'min': algo_data.min(),
            'max': algo_data.max()
        }
        algo_stats.append(stats)
        print(f"{algo:>15} {stats['count']:>6} {stats['mean']:>8.4f} {stats['std']:>8.4f} "
              f"{stats['min']:>8.4f} {stats['max']:>8.4f}")

    # Best and worst performing algorithms
    best_algo = max(algo_stats, key=lambda x: x['max'])
    worst_algo = min(algo_stats, key=lambda x: x['max'])

    print(f"\nBest performing algorithm: {best_algo['algorithm']} (Max F1: {best_algo['max']:.4f})")
    print(f"Worst performing algorithm: {worst_algo['algorithm']} (Max F1: {worst_algo['max']:.4f})")

    # Algorithm type analysis
    print(f"\nAlgorithm Type Analysis:")
    spectral_data = df_presence[df_presence['algorithm_clean'].str.contains('Spectral', na=False)]['f1']
    hierarchical_data = df_presence[df_presence['algorithm_clean'].str.contains('Hierarchical', na=False)]['f1']
    kmeans_data = df_presence[df_presence['algorithm_clean'].str.contains('K-means', na=False)]['f1']

    print(f"Spectral clustering: Mean F1 = {spectral_data.mean():.4f}, Max F1 = {spectral_data.max():.4f}")
    print(f"Hierarchical clustering: Mean F1 = {hierarchical_data.mean():.4f}, Max F1 = {hierarchical_data.max():.4f}")
    print(f"K-means++ clustering: Mean F1 = {kmeans_data.mean():.4f}, Max F1 = {kmeans_data.max():.4f}")

    # Performance range analysis
    overall_f1_range = df_presence['f1'].max() - df_presence['f1'].min()
    print(f"\nOverall F1 performance range: {overall_f1_range:.4f}")
    print(f"Overall mean F1: {df_presence['f1'].mean():.4f}")
    print(f"Overall std F1: {df_presence['f1'].std():.4f}")

    # Top 5 models
    print(f"\nTop 5 Presence-Based Models:")
    top_5 = df_presence.nlargest(5, 'f1')[['algorithm', 'n_clusters', 'f1']]
    for i, (_, row) in enumerate(top_5.iterrows(), 1):
        print(f"{i}. {row['algorithm']} (F1: {row['f1']:.4f})")

    # Algorithm diversity
    print(f"\nAlgorithm Diversity:")
    print(f"Total algorithms tested: {len(algorithms)}")
    print(f"Spectral variants: {len([a for a in algorithms if 'Spectral' in a])}")
    print(f"Hierarchical variants: {len([a for a in algorithms if 'Hierarchical' in a])}")
    print(f"K-means variants: {len([a for a in algorithms if 'K-means' in a])}")

    # Key insights
    print("\nKey Insights:")
    print("• Spectral clustering shows consistent but moderate performance")
    print("• Hierarchical clustering dominates the top performance positions")
    print("• K-means++ shows competitive but not superior performance")
    print("• Performance varies significantly within algorithm families")
    print("• Linkage criteria have substantial impact on hierarchical clustering")
    print("• Cluster number choice affects performance across all algorithms")

if __name__ == "__main__":
    generate_figure_4_6()
