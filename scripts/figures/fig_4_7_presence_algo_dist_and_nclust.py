#!/usr/bin/env python3
"""
Figure 4.7: Presence-Based Algorithm Distribution and Cluster Sensitivity
======================================================================
Section 4.2: Presence-Based Models

This figure analyzes algorithm representation and cluster number sensitivity:
- Subplot 1: Algorithm Representation in Top 20 (Bar Chart)
- Subplot 2: F1 vs Cluster Number by Algorithm (Line Plot)

Filename: fig_4_7_presence_algo_dist_and_nclust.png
Source: section2_presence_algorithm_comparison function in comprehensive_thesis_plots.py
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

def generate_figure_4_7():
    """Generate Figure 4.7: Presence-Based Algorithm Distribution and Cluster Sensitivity"""
    # Load data
    df_presence = load_presence_data()

    # Create figure with two subplots side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Figure 4.7: Algorithm Distribution and Cluster Number Sensitivity',
                 fontsize=16, fontweight='bold')

    # Get unique algorithms
    algorithms = df_presence['algorithm_clean'].unique()

    # Define colors for different algorithm types
    algorithm_colors = {
        'Spectral': '#2E86AB',
        'Hierarchical': '#A23B72',
        'K-means++': '#F18F01'
    }

    # Subplot 1 (Left): Algorithm Representation in Top 20 (Bar Chart)
    ax1 = axes[0]

    # Since we have 21 models total, we'll use all of them (or top 20 if more existed)
    top_models = df_presence.nlargest(20, 'f1') if len(df_presence) >= 20 else df_presence
    algo_counts = top_models['algorithm_clean'].value_counts()

    # Create bar chart
    bars = ax1.bar(algo_counts.index, algo_counts.values,
                   color=[algorithm_colors.get('Spectral' if 'Spectral' in algo else
                                             'Hierarchical' if 'Hierarchical' in algo else
                                             'K-means++' if 'K-means' in algo else 'Other', '#95A5A6')
                          for algo in algo_counts.index],
                   alpha=0.8)

    ax1.set_ylabel('Number of Models')
    ax1.set_title(f'Algorithm Representation in Top {len(top_models)}')
    ax1.tick_params(axis='x', rotation=45)
    for label in ax1.get_xticklabels():
        label.set_ha('right')
    ax1.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, count in zip(bars, algo_counts.values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Add percentage labels
    total_models = len(top_models)
    for i, (bar, count) in enumerate(zip(bars, algo_counts.values)):
        percentage = (count / total_models) * 100
        ax1.text(bar.get_x() + bar.get_width()/2., height/2,
                f'{percentage:.1f}%', ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')

    # Subplot 2 (Right): F1 vs Cluster Number by Algorithm (Line Plot)
    ax2 = axes[1]

    # Plot F1 vs cluster number for each algorithm
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        if len(algo_data) > 1:  # Only plot if there are multiple data points
            cluster_perf = algo_data.groupby('n_clusters')['f1'].mean()
            color = algorithm_colors.get('Spectral' if 'Spectral' in algo else
                                       'Hierarchical' if 'Hierarchical' in algo else
                                       'K-means++' if 'K-means' in algo else 'Other', '#95A5A6')
            ax2.plot(cluster_perf.index, cluster_perf.values, marker='o',
                    label=algo, linewidth=2, markersize=6, color=color)

            # Add value annotations
            for x, y in zip(cluster_perf.index, cluster_perf.values):
                ax2.annotate(f'{y:.3f}', (x, y), textcoords="offset points",
                           xytext=(0,10), ha='center', fontsize=8)

    ax2.set_xlabel('Number of Clusters')
    ax2.set_ylabel('Mean F1 Score')
    ax2.set_title('F1 vs Cluster Number by Algorithm')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Set y-axis limits to accommodate annotations
    f1_max = df_presence['f1'].max()
    f1_min = df_presence['f1'].min()
    ax2.set_ylim(bottom=f1_min - 0.01, top=f1_max + 0.04)

    # Set x-axis to show all cluster numbers
    all_clusters = sorted(df_presence['n_clusters'].unique())
    ax2.set_xticks(all_clusters)
    ax2.set_xlim(min(all_clusters) - 1, max(all_clusters) + 1)

    plt.tight_layout()
    plt.savefig(paths.write("figures/fig_4_7_presence_algo_dist_and_nclust.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print detailed statistics for reference
    print("\n=== Figure 4.7 Statistics ===")
    print("Algorithm Distribution and Cluster Number Sensitivity Analysis")

    # Algorithm representation analysis
    print(f"\nAlgorithm Representation in Top {len(top_models)} Models:")
    print(f"{'Algorithm':>15} {'Count':>6} {'Percentage':>11} {'Rank Range':>12}")
    print("-" * 55)

    for algo, count in algo_counts.items():
        percentage = (count / total_models) * 100
        algo_models = top_models[top_models['algorithm_clean'] == algo]
        ranks = [list(top_models.index).index(idx) + 1 for idx in algo_models.index]
        rank_range = f"{min(ranks)}-{max(ranks)}" if len(ranks) > 1 else f"{ranks[0]}"
        print(f"{algo:>15} {count:>6} {percentage:>10.1f}% {rank_range:>12}")

    # Cluster number sensitivity analysis
    print(f"\nCluster Number Sensitivity Analysis:")
    print(f"{'Algorithm':>15} {'Clusters':>10} {'F1 Range':>10} {'Sensitivity':>12}")
    print("-" * 55)

    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        if len(algo_data) > 1:
            f1_values = algo_data['f1'].values
            f1_range = f1_values.max() - f1_values.min()
            clusters = sorted(algo_data['n_clusters'].unique())
            cluster_range = f"{min(clusters)}-{max(clusters)}"
            sensitivity = "High" if f1_range > 0.05 else "Medium" if f1_range > 0.01 else "Low"
            print(f"{algo:>15} {cluster_range:>10} {f1_range:>10.4f} {sensitivity:>12}")
        else:
            print(f"{algo:>15} {'Single':>10} {'N/A':>10} {'N/A':>12}")

    # Detailed cluster analysis per algorithm
    print(f"\nDetailed Cluster Analysis:")
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        print(f"\n{algo}:")
        if len(algo_data) > 1:
            cluster_analysis = algo_data.groupby('n_clusters')['f1'].agg(['mean', 'count']).reset_index()
            print(f"  {'Clusters':>8} {'Mean F1':>8} {'Count':>6}")
            print("  " + "-" * 25)
            for _, row in cluster_analysis.iterrows():
                print(f"  {int(row['n_clusters']):>8} {row['mean']:>8.4f} {int(row['count']):>6}")
        else:
            single_model = algo_data.iloc[0]
            print(f"  Single model: {int(single_model['n_clusters'])} clusters, F1 = {single_model['f1']:.4f}")

    # Algorithm dominance analysis
    print(f"\nAlgorithm Dominance Analysis:")
    spectral_dominance = len(top_models[top_models['algorithm_clean'] == 'Spectral'])
    hierarchical_dominance = len(top_models[top_models['algorithm_clean'] == 'Hierarchical'])
    kmeans_dominance = len(top_models[top_models['algorithm_clean'] == 'K-means++'])

    print(f"Spectral clustering: {spectral_dominance}/{total_models} models ({spectral_dominance/total_models*100:.1f}%)")
    print(f"Hierarchical clustering: {hierarchical_dominance}/{total_models} models ({hierarchical_dominance/total_models*100:.1f}%)")
    print(f"K-means++ clustering: {kmeans_dominance}/{total_models} models ({kmeans_dominance/total_models*100:.1f}%)")

    # Performance consistency analysis
    print(f"\nPerformance Consistency Analysis:")
    for algo in algorithms:
        algo_data = df_presence[df_presence['algorithm_clean'] == algo]
        cv = algo_data['f1'].std() / algo_data['f1'].mean() if algo_data['f1'].mean() != 0 else 0
        print(f"{algo}: CV = {cv:.4f}, Std = {algo_data['f1'].std():.4f}")

    # Key insights
    print("\nKey Insights:")
    print("• Hierarchical clustering shows the highest representation in top models")
    print("• Spectral clustering achieves perfect consistency across cluster numbers")
    print("• K-means++ has limited representation but shows moderate sensitivity")
    print("• Cluster number choice has minimal impact on most algorithms")
    print("• Algorithm choice is more critical than cluster number optimization")
    print("• Presence-based data favors hierarchical and spectral approaches")

if __name__ == "__main__":
    generate_figure_4_7()
